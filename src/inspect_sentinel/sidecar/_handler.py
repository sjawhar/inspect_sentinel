from __future__ import annotations

import gc
import hashlib
import hmac
import json
import logging
import math
import re
import time
import uuid
from collections import deque
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Generator,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from typing import Any, Literal, NamedTuple

import anyio
import anyio.abc
from inspect_ai._util.registry import registry_info, registry_unqualified_name
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    GenerateConfig,
    ModelOutput,
    ModelUsage,
)
from inspect_ai.tool import ToolCall, ToolCallContent, ToolCallView
from inspect_ai.util import Store
from pydantic import JsonValue

from .._context import EvalContext, InspectSample, ProxyContext
from .._host import (
    HostNative,
    HumanAnswer,
    HumanQuestion,
    recording_channel_questions,
    watching_channels,
)
from .._integration import HostContext, resolve_sentinel, run_sentinel
from .._lent import Lent, lending, lent
from .._report import Decision, Escalations
from .._step import (
    AfterGenerate,
    AfterToolCall,
    BeforeGenerate,
    BeforeToolCall,
    Step,
)
from .._types import Sentinels
from ..config import sentinel_config, watched_stages
from ._errors import (
    ClientTimeoutError,
    JudgingTimeoutError,
    NoVerdictError,
    UnauthorizedError,
)
from ._errors import not_judged as _not_judged
from ._exchange import (
    MAX_BODY_BYTES,
    Answer,
    Pass,
    Refuse,
    Replace,
    Reply,
    Request,
    is_event_stream,
    succeeded,
)
from ._history import (
    not_sent_before,
    record_sent,
    record_sent_to,
    with_sent_ids,
)
from ._host import (
    AskHuman,
    ModelUsed,
    Record,
    RunHost,
    SidecarHost,
    Stage,
    add_usage,
    noting_models,
    stage,
)
from ._http_exchange import (
    HttpReplyStream,
    Part,
    answer_step,
    check_judged,
    decided,
    request_step,
)
from ._inspect_ai import VIEWED_TOOLS, tool_call_view
from ._inspect_client import (
    INSPECT_CONTEXT,
    REQUEST_ID,
    Exchange,
    Judged,
    SignedSample,
    Withheld,
    redacted,
    signed_sample,
)
from ._json import forget_shared
from ._load import (
    JUDGING_TIMEOUT,
    MAX_AGENT_CALLS,
    Budget,
    CallKey,
    JudgedNow,
    busy,
)
from ._record_log import (
    EntryWriter,
    LoggedRecorder,
    RecordLog,
    RecordLogError,
    RecordLogFallback,
    Where,
    end_fields,
    record_fields,
    review_fields,
    stage_fields,
    start_fields,
)
from ._registration import (
    MAX_TASK_EXPIRY,
    MAX_TASK_REGISTRATIONS,
    TASK_EXPIRY,
    FileTask,
    RegisteredTask,
    RegistrationError,
    RegistrationsFullError,
    SampleFacts,
    Strictness,
    TaskRegistration,
    UnknownTaskError,
    UnregisteredSampleError,
)
from ._reply_stream import (
    ERROR_BODY_BYTES,
    KEEPALIVE_SECONDS,
    PENDING_BYTES,
    ReplyStart,
    ReplyStream,
)
from ._review import (
    Cause,
    Question,
    RequestAsked,
    Review,
    Reviews,
    escalated,
    shown_turn,
)
from ._sign import TIMESTAMP_WINDOW, call_values, request_values, unproven
from ._state import (
    MADE_KEPT,
    REPLY_STAGES,
    SAMPLE_ENDED,
    Attempt,
    Conversation,
    Dropped,
    Held,
    Made,
    MemoryState,
    NotJudged,
    Pinned,
    RefusedSampleAttempts,
    Registered,
    Rejected,
    Run,
    SampleNumbers,
    StageOutcome,
    Standing,
    State,
    Stopped,
    Tried,
    condense_input,
    keep_made,
    reached,
    resolve_input,
)
from ._stops import LastEntry, Stop
from ._unread import as_made, as_sent, of_conversation
from ._wire import (
    COUNT_FORMATS,
    Amendment,
    Edited,
    Edits,
    Format,
    ModelFormat,
    Offered,
    UnreadableError,
    amend_request,
    amendments,
    bound_body,
    call_texts,
    edit_reply,
    entry_digests,
    grows,
    held_rejections,
    offered,
    read_count,
    read_opening,
    read_reply_noted,
    read_request,
    request_format,
    request_marks,
    request_stream,
    unredacted,
)

logger = logging.getLogger(__name__)

# rejected turns in a row before the run is ended, as inspect_ai's bridge has
# it: a model that keeps proposing rejected calls would otherwise never stop
MAX_RESULT_WAIT = 30.0
"""The longest `request_result` waits for a request still being judged, in seconds."""

# how often a waiting `request_result` looks again for a new attempt
_RESULT_POLL = 0.05

_MAX_CONSECUTIVE_REJECTIONS = 3

_MAX_WHERE = 200
"""The most of where a sentinel ended a run, in characters, that its clients are told and that its stop keeps."""

COLLECT_EVERY = 64_000_000
"""How many bytes of requests and replies the handler judges before it has Python's garbage collector run in full. Python counts objects, and not their size, so a few calls of megabytes each, held by a few thousand objects, would not have it run."""

_REPLACED = Refuse(400, "A later attempt at this sample replaced this one.")

PENDING = Refuse(
    400,
    "This model call is waiting for a person's review. Nothing is decided yet. An eval gets the call's state with request_result.",
)
"""The refusal for a model call that a sentinel asked a person about, and for every try of it that arrives while the call is paused. The sidecar answers at once, because no connection waits for the person."""

# Refusals for a request or a reply whose judging was stopped with nothing decided, or
# whose model call was closed before it arrived.
_RUN_OVER = Refuse(400, "This sample ended while the request waited for a person.")
_CANCELLED = Refuse(
    400, "The eval cancelled this model call while it waited for a person."
)
_CLOSED = Refuse(
    400,
    "This reply's model call was closed while the provider answered. The reply was not judged.",
)
_OTHER_REQUEST = Refuse(
    400,
    f"A different request with this {REQUEST_ID} is, or was, paused for a person's review. This request does not match it, so the sentinel server did not judge it.",
)
_OVER = Refuse(
    400,
    "This model call has ended. An eval gets its result with request_result.",
)
_RESEND_TOO_LATE = Refuse(
    504,
    "This try of the model call ran out of the time its client said it waits before the sentinel server could send it on. The call still waits to be sent again.",
)
FAILED_TRY = "x-sentinel-failed-try"
"""The header the sidecar adds when the judged-reply path returns a provider's error. Its value is the number of the failed try. The sidecar's own refusals never carry it, so an eval can tell a provider's error from a refusal by the sidecar."""

_NO_CALL_NAMED = Refuse(
    400,
    f"The request has no {INSPECT_CONTEXT} header, so the sentinel server cannot tell which model call's judged reply to return.",
)
_NO_JUDGED_REPLY = Refuse(
    400,
    f"This sentinel server holds no reply for a model call of the eval with this {REQUEST_ID}. Either no person was asked about the call, or the sentinel server no longer keeps what it held for it. An eval gets a call's state with request_result.",
)
_NOT_ENDED = Refuse(
    400,
    "This model call has not ended, so the sentinel server holds no reply for the eval yet. An eval gets the call's state with request_result.",
)
_NOT_GOING_ON = Refuse(
    400,
    "This model call ended without its turn going ahead, so the sentinel server holds no reply for the eval. An eval gets the call's result with request_result.",
)

# A model call a person was asked about is kept after it has ended, with its reply, for
# the state's expiry, unless its sample ends first. The sweep drops it after that.
_SWEEP_EVERY = 60.0
"""How often, in seconds, the handler sweeps for model calls a person was asked about that have been kept for the state's expiry."""

# Headers that describe how the provider's reply was transported. They are left out of
# the judged reply, because they don't apply to the copy an eval fetches.
_NOT_KEPT = frozenset(
    {
        "connection",
        "content-encoding",
        "content-length",
        # the sidecar's own server adds its own to every response
        "date",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "server",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        # The provider's cookies are for the proxy's client. An eval that fetches the
        # judged reply has no use for them, and LiteLLM's guardrail drops them too.
        "set-cookie",
        # the sidecar's own header, left out so that a provider can't set it
        FAILED_TRY,
    }
)

_STOP_NOT_KEPT = Refuse(
    503,
    "The sentinel server can't write down that a sentinel ended a session or sample, so it judges no model calls. Send this one again later.",
)
"""The refusal for every request while a stop can't be written to the stops folder, and for each reply that would tell of one. A crash would lose that stop, so nobody is told of it. A client's SDK sends a request again after a 503."""

_UNDER_REVIEW = Refuse(
    503,
    "A tool's result in this request is waiting for a person's review, which another model call of the sample asked for. The sentinel server did not judge this request. A resend is judged once the review has ended.",
)
"""The refusal for a request that holds a tool's result which a person is reviewing for another model call of the same sample. The status is 503 because a client resends a request by itself after a 503."""

# Refused rather than raised as unreadable, though it is recorded as an
# unreadable request is: a proxy set to let through what can't be judged
# passes on a request whose judging raised, and with no request held its
# reply would go unjudged too.
_STREAM_INVALID = Refuse(400, "The request's `stream` is neither true, false nor null.")

_ANOTHER_EVALS = Refuse(
    400,
    f"The request's {INSPECT_CONTEXT} header names a sample of another eval. The request was not judged.",
)

# what inspect_ai tells the model of a rejected call that has no message
_REJECTED = "Tool call not approved."
_NOT_RUN = "This call was not run, because another call in the same turn was rejected."
_ENDED = "This call was not run, because a sentinel stopped the agent."


@dataclass(frozen=True)
class RequestResult:
    """What happened to a request an eval names."""

    latest: Attempt
    """The latest attempt at it."""
    records: list[Record]
    """What was recorded, every attempt's in order."""
    reviews: list[tuple[int, Review]]
    """The record of each question a sentinel asked a person, in order. Each comes with the number of the try that asked it, counted from 1."""
    judging_usage: dict[ModelUsed, ModelUsage]
    """What the provider billed for each model the sentinel called while judging every attempt, in the order first billed."""
    stages: list[StageOutcome]
    """Each stage the request reached whose outcome is known, in order: the steps the sentinel judged, and those it didn't."""
    failure: Failure | None = None
    """The provider's latest failed exchange, for a model call a person was asked about that is waiting for a resend because of that failure."""


@dataclass(frozen=True)
class JudgedReply:
    """A provider's reply as the proxy passes it on, with the sentinel's edits applied. The sidecar holds it for the eval to fetch, because the eval's model call was paused for a person."""

    status: int
    """The provider's HTTP status."""
    headers: Mapping[str, str]
    """The provider's headers, by lowercase name, without the headers in `_NOT_KEPT`."""
    body: bytes
    """The body: a whole JSON reply, or every event of a streamed reply, from first to last."""
    format: ModelFormat
    """The API the request was written in."""
    stream: bool
    """Whether the body is a stream of events."""


@dataclass(frozen=True)
class Failure:
    """A failed exchange with the provider, for a model call a person was asked about."""

    try_number: int
    """The number of the try that was passed on to the provider, counted from 1."""
    reply: JudgedReply | None
    """The provider's error, or None for a reply that was cut off."""
    received: float = 0.0
    """When the error arrived, on the monotonic clock. A wait the provider asked for, such as `retry-after`, is counted from this time."""


@dataclass(eq=False)
class _Operation:
    """A model call that a sentinel asked a person about. It is one operation, however many tries of it arrive.

    The operation's state is the state of `attempt`, the try that first asked a person. A later try reattaches to the operation and adds no attempt.
    """

    eval_id: str
    request_id: str
    """The eval's id for the model call, its `x-irid`."""
    sample: InspectSample
    binding: str
    """A digest of the request that began the operation. A request with the same `x-irid` and a different digest is not a try of this call."""
    attempt: Attempt
    pinned: Pinned
    """What the state keeps for the call past the usual expiry, for as long as the operation lasts."""
    tries: int = 1
    """How many tries of the call have arrived."""
    current_try: int = 1
    """The number of the try whose request or reply the operation holds. That is the try that asked a person, then each try that is passed on to the provider."""
    held: Held | None = None
    """The request as the sidecar judged it, kept while the call waits for a resend."""
    answer_on_resend: Pass | Replace | None = None
    """The answer the sidecar gives the proxy for the resend that is passed on to the provider: the `Pass` or `Replace` that judging the request produced."""
    with_provider: tuple[str, Held] | None = None
    """The request of the try that was passed on to the provider, with the proxy's id for that exchange. It is set from when the try is passed on until the proxy hands over its reply or its failure. The state keeps this request too, but drops it after the usual expiry, and a call a person was asked about can last longer than that. So the operation keeps its own copy, for a reply that arrives after the state has dropped the request."""
    reply: JudgedReply | None = None
    """The provider's reply, once the call is `decided` with the outcome `proceed`. The eval fetches it from the judged-reply path."""
    failure: Failure | None = None
    """The provider's latest failed exchange, set while the call waits for a resend because of that failure."""
    ended: float | None = None
    """When the operation ended, on the monotonic clock. It is kept for the state's expiry after that, so that the eval can still read it. Reading it doesn't extend that time."""
    last_heard: float = 0.0
    """When the sidecar last had contact about the call, on the monotonic clock. It is set when the operation is created, and when the call begins to wait for a resend or for a reply. After that it is updated by each try of the call, by each `request_result` from its eval, and by each part of its reply that a proxy hands over. A waiting call with no contact for the state's expiry is closed."""
    sent: bool = False
    """Whether the request went to the provider, and so is in its conversation's history."""


@dataclass(eq=False)
class _Judging:
    """The judging in progress of one request or reply, for an eval's attempt at a model call."""

    attempt: Attempt
    sample: InspectSample
    request_id: str
    binding: str
    scope: anyio.CancelScope
    """Cancelled to stop the judging with nothing decided."""
    answerable: anyio.Event
    """Set once the sidecar can answer the exchange that began the judging: the judging has finished, or it has asked a person."""
    questions_waiting: int = 0
    """How many questions the judging is waiting on now."""
    channels_waiting: int = 0
    """How many `human()` channels, a team's own review tools, the judging is waiting on now. Like a question, such a wait is for a person, so ending the sample or the run cancels it."""
    answered_pending: bool = False
    """Whether the exchange was answered "pending review". The judging then continues with no connection open."""
    answered_pending_at: float | None = None
    """When the exchange was answered "pending review", on the monotonic clock. Judging after this time isn't time the client spent waiting on its model call."""
    reattach_refusal: Refuse | None = None
    """The refusal for this exchange when another try of the same call asked a person first and holds the operation."""
    answer: Answer | None = None
    """The answer to the exchange that began the judging, set once the judging has finished or has asked a person."""
    error: Exception | None = None
    """The exception the judging raised. The exchange that began the judging raises it."""
    caller_gone: bool = False
    """Whether the exchange that began the judging was cut off while it waited for the judging, so that nobody is left to raise `error`."""
    held: Held | None = None
    """For the judging of a reply, the request that the reply answers. If the judging is stopped because nothing is waiting for its exchange, a model call a person was asked about goes back to waiting for a resend, with this request."""

    def take_error(self) -> Exception:
        """The exception the judging raised, which the judging then lets go of. An exception holds the frames it passed through, so a judging that kept it would stay in memory, with its request or reply, until the garbage collector runs."""
        error, self.error = self.error, None
        assert error is not None
        return error


# the judging that the current task belongs to, if the request is an eval's
_JUDGING: ContextVar[Lent[_Judging] | None] = ContextVar(
    "sidecar_judging", default=None
)


@dataclass(eq=False)
class _RunJudging:
    """The judging in progress of one request or reply that no eval follows, such as an ordinary proxy client's. A `human()` channel it waits on is cancelled when a sentinel ends its run at another exchange."""

    scope: anyio.CancelScope
    """Cancelled to stop the judging with nothing decided."""
    run: str | None = None
    """The run the exchange is of, set when its judging is about to wait on a channel."""
    channels_waiting: int = 0
    """How many `human()` channels the judging is waiting on now."""
    refusal: Refuse | None = None
    """What the exchange is refused with when its judging is stopped at a channel because its run ended."""


# the judging that the current task belongs to, if no eval follows the request
_RUN_JUDGING: ContextVar[_RunJudging | None] = ContextVar(
    "sidecar_run_judging", default=None
)


@dataclass(eq=False)
class _ResultJudging:
    """The judging in progress of a tool's result that a request holds. Another request that holds the same result waits for this judging and uses its outcome."""

    finished_or_asked: anyio.Event
    """Set once the judging has finished or has asked a person. A request waiting on this judging stops waiting in either case."""
    judging: _Judging | None
    """The judging of the request that holds the result, if that request is an eval's."""
    asked: bool = False
    """Whether the judging asked a person. No connection waits for a person, so from then on a request that holds the same result is answered at once."""


@dataclass(eq=False)
class _CallJudging:
    """The judging of one tool call of a reply, whose calls are judged at once."""

    step: BeforeToolCall
    outcome: StageOutcome
    records: list[Record] = field(default_factory=list[Record])
    """What was recorded of the call. In the exchange's own records, those of the calls judged with it come in between."""
    may_ask: anyio.Event = field(default_factory=anyio.Event)
    """Set once every call before it in the reply is decided, and none ended the run. A person is asked about the call only then."""
    judged: Judged | None = None
    """What the call came to, once judged."""
    ended: anyio.Event = field(default_factory=anyio.Event)
    """Set once its judge has ended, however it did."""
    failure: BaseException | None = None
    """What its judging raised, if it did."""


@dataclass
class StepCounts:
    """The steps at one stage."""

    total: int = 0
    """The steps that reached the sentinel."""
    judged: int = 0
    """Those it judged."""
    unjudged: dict[str, int] = field(default_factory=dict[str, int])
    """Those it didn't, by the reason."""


@dataclass
class HumanReviewCounts:
    """The questions a sentinel asked a person."""

    total: int = 0
    """The questions asked."""
    answered: int = 0
    """Those a person answered."""
    timed_out: int = 0
    """Those nobody answered in time."""
    cancelled: dict[str, int] = field(default_factory=dict[str, int])
    """Those closed before an answer, by the cause."""


@dataclass(frozen=True)
class SampleTotals:
    """What a sentinel did over one attempt at a sample."""

    steps: dict[Stage, StepCounts]
    """The steps, by stage. A step at a model stage is one request of the eval's, and at a tool stage one tool call."""
    actions: dict[str, int]
    """The decisions taken, by action. A judged step that no protocol decided adds none."""
    human_reviews: HumanReviewCounts
    """The questions asked of a person."""


class Call(NamedTuple):
    """One request of an eval's, as its sample's totals count it."""

    tries: Sequence[Tried]
    """What each attempt at the request reached."""
    reported: Tried
    """The attempt `request_result` reports for it."""


def sample_totals(calls: Sequence[Call], watched: frozenset[Stage]) -> SampleTotals:
    """Add up what a sentinel did over an attempt at a sample, from its requests.

    A request a client sent again is one model call, whose steps are those `reached` gives, as `request_result` lists them. A request Inspect retried has an id of its own, and is counted as another. A step still being judged is not counted yet. A question is counted by how it ended, and one still open only as asked.
    """
    outcomes: list[StageOutcome] = []
    asked: dict[str, Review] = {}
    for tries, reported in calls:
        outcomes += reached(tries, reported, watched)
        for tried in tries:
            for review in tried.reviews:
                asked[review.id] = review
    steps: dict[Stage, StepCounts] = {}
    actions: dict[str, int] = {}
    for outcome in outcomes:
        counts = steps.setdefault(outcome.stage, StepCounts())
        counts.total += 1
        if outcome.judged:
            counts.judged += 1
            if outcome.action is not None:
                actions[outcome.action] = actions.get(outcome.action, 0) + 1
        elif outcome.reason is not None:
            counts.unjudged[outcome.reason] = counts.unjudged.get(outcome.reason, 0) + 1
    reviews = HumanReviewCounts(total=len(asked))
    for review in asked.values():
        if review.resolution == "answered":
            reviews.answered += 1
        elif review.resolution == "timed_out":
            reviews.timed_out += 1
        elif review.resolution == "cancelled":
            cause = review.cause or "stopped"
            reviews.cancelled[cause] = reviews.cancelled.get(cause, 0) + 1
    return SampleTotals(steps, actions, reviews)


@dataclass(frozen=True)
class SampleResult:
    """What an eval's sample came to."""

    outcome: Literal["proceed", "terminate"]
    """`terminate` if a sentinel ended the sample."""
    store: dict[str, Any]
    """The sentinel's store, by the keys the sentinel wrote."""
    totals: SampleTotals
    """What the sentinel did over the latest attempt at the sample."""
    attempt: str
    """The attempt at the sample that the outcome, the store and the totals are of: the latest the sidecar took a request of, or refused one of as busy, as `x-inspect-context` names it."""


class ModifyError(Exception):
    """The sentinel decided to change a tool call that the sidecar can't change in the reply, such as one that is not a function call, so the reply was not judged."""


class Handler:
    """Judges what a proxy hands over with a sentinel, and answers what the proxy should do.

    It knows nothing of any proxy, nor of how it is reached. The endpoint for proxies turns each message it is sent into a `Request` or a `Reply`, and turns the `Answer` back into what it answers with.

    The four steps are found in the traffic. A request carries the results of the tool calls the client ran, judged as `AfterToolCall`, and is judged as `BeforeGenerate` before it goes to the provider. A reply is judged as `AfterGenerate`, and each tool call in it as `BeforeToolCall`, before the client is handed any of it.

    An Inspect eval names the sample of each request in its `x-inspect-context` header, and the sample is the run. It asks what was decided of each request with `request_result`, by the request's `x-irid`. Every client, the eval included, is handed the provider's reply as it was, or as the sentinel edited it.
    """

    def __init__(
        self,
        sentinel: Sentinels,
        *,
        host: HostNative | None = None,
        state: State | None = None,
        reject_status: int = 400,
        judging_timeout: float | None = JUDGING_TIMEOUT,
        max_agent_calls: int = MAX_AGENT_CALLS,
        eval_results: bool = True,
        tasks: Mapping[str, FileTask] | None = None,
        runtime_task_registration: bool = True,
        strictness: Strictness = "open",
        task_expiry: float = MAX_TASK_EXPIRY,
        max_task_registrations: int = MAX_TASK_REGISTRATIONS,
        max_registration_bytes: int = MAX_BODY_BYTES,
        release: Literal["whole", "early"] = "whole",
        keepalive: float | None = KEEPALIVE_SECONDS,
        timestamp_window: float = TIMESTAMP_WINDOW,
        review_timeout: float | None = None,
        run_header: str | None = None,
        record_log: RecordLog | None = None,
        record_log_fallback: RecordLogFallback = "fail_open",
    ) -> None:
        """Create a handler.

        Args:
            sentinel: One protocol, or a sequence or mapping of monitors and protocols, as a task's `sentinel=` takes.
            host: What the sentinel may do to the outside world. Defaults to a `SidecarHost` with no model roles. A host with its own `ask_human` always answers a sentinel's question itself. Only `SidecarHost`'s `ask_human`, which asks nobody, is replaced by asking a person through an eval, and only while the handler is `serving`.
            state: Where runs are kept. Defaults to this process's memory.
            reject_status: The HTTP status a rejected turn is refused with. The default, 400, is one a client takes as final. A status a client retries by itself, such as 503, brings the client back with the same request, which then goes on with the rejection added.
            judging_timeout: How much clock time the handler may spend judging one HTTP try of an agent's model call, in seconds: judging its request, and then its reply. The wait for the provider doesn't count, nor does the time a sentinel waits for a person. A sentinel still judging when it runs out is cancelled, and `JudgingTimeoutError` is raised. A try the client sends again has the whole time again. None, or `math.inf`, is no limit of the handler's own. Separately, the timeout the client's SDK declares in `x-stainless-timeout` or `x-stainless-read-timeout` is the deadline of the whole try, from when its request reaches the handler, the provider's time included. The handler never lengthens it, and when it runs out before the try's request or reply is judged, that is refused with a 504, whatever this setting. A stream that has already started carries the refusal as an error event. The client's timeout stops applying once the client has been sent part of a reply released early, which resets it. An approved resend whose client's timeout runs out before dispatch receives a 504 and keeps its approval for the next try.
            max_agent_calls: How many agent model calls are judged at once. A call counts while its request or its reply is being judged, whether or not its client still waits, and not while its judging waits for a person. A request that arrives when that many are being judged is refused at once, unjudged, with a 429 and a `Retry-After` of a few seconds, unless it is another try of a call being judged, whose place it shares. A reply is always judged, since its provider has already done the work, so the count can pass the limit for a while.
            eval_results: Whether the judgment `request_result` gives an Inspect eval holds the results: the explanations, references and metadata of the decisions, and what each monitor and protocol recorded. Without them, it holds only what Inspect acts on. A monitor's explanation tells an agent what the monitor looks for, so an eval that can't be trusted is not sent them. A sentinel's question to a person is not sent to such an eval either. Without results, the sidecar answers the question with caution, as it does for a run no eval names. Either way, `request_result` gives how long the judging took and what the judge models' calls cost, by model and role, for the eval's accounting.
            tasks: Tasks registered beforehand, by name, as the tasks folder's files hold them. Nothing an eval registers replaces one, and a request for a sample one doesn't hold is refused.
            runtime_task_registration: Whether an eval may register its tasks itself, at task init.
            strictness: How strict the handler is about a request it can't place. Under every strictness, a request with an `x-inspect-context` header must first pass the check of that header: it is refused, and not judged, if the handler holds no token for the eval it names, if its `timestamp` or `mac` fails the check, or if it names a run another eval started (see `request`). The strictness says what happens to a request that passes, and to one without the header. `open`, the default, judges each of those, without the task's facts where it holds none. `known_tasks` refuses a request whose `x-inspect-context` names a task the handler doesn't hold, and judges one without the header. `registered_only` refuses any request that doesn't name a sample the handler holds, in an epoch the task's registration runs, including one without the header, and refuses a sample's registration that the task's registration doesn't name.
            task_expiry: The longest a task an eval registered is kept once no request has named it, in seconds, whatever the registration asks.
            max_task_registrations: How many tasks registered by evals are kept at once, and how many evals' tokens. A registration past it is refused. It also bounds the evals whose tokens are kept, with runtime registration on or off: a token is kept until no request has named its eval for the run expiry, so an eval that has finished holds a place until then.
            max_registration_bytes: The most a task registered by an eval holds, in bytes of JSON: its registration, the facts of each sample whose registration is complete, and each sample id a sample's registration added. A sample's registration past it fails. It defaults to the largest request body, which is what a task's whole registration could hold when it came in one call.
            release: How a streamed reply is passed on. `whole`, the default, holds every reply until the sentinel has judged it. `early` passes on the text and reasoning that come before the turn's first tool call as they arrive, holds the rest of the turn, and judges it once the turn has ended, as `whole` does. Only a stream its request asked for is released early. The sentinel is given the whole turn either way.
            keepalive: Under early release, the longest a client is sent nothing while a streamed reply is held, in seconds, after which it is sent a keepalive, an SSE comment that every provider SDK skips. The keepalive sends the status, so a turn refused after it is refused with an error event in the stream. None sends no keepalives.
            timestamp_window: How far, in seconds, the `timestamp` of an Inspect eval's model request or call to the endpoint for evals may be from this process's clock. One further is refused, so a `mac` copied from a log is of no use once the window has passed.
            review_timeout: How long, in seconds, a question waits for a person's answer before it expires, when a sentinel asks a person during a run an Inspect eval names. The eval lists the question with `list_pending_questions` and answers it with `answer_question`. The sidecar answers an expired question with caution: `reject` if that was offered, otherwise `terminate`. The judging then continues. None, the default, means no expiry, because a person may take days. The time a question is open doesn't count against `judging_timeout`, nor against the client's own timeout.
            run_header: A request header whose value names the run of a request no eval names, such as an agent's id for its session. Conversations that send the same value are one run, however they open: a tally is kept for the run, and a sentinel that ends it ends them all. The caller sets the header, so the name is trusted as the caller is, and one not seen before starts a run. By default no header does, and such a run is named by how its conversation opens. An eval's `x-inspect-context` names its run whatever else the request carries.
            record_log: Where to write the record log: first an entry that says what the handler runs and how, then an entry for each record a monitor or protocol makes, each stage's outcome for a call, and each question for a person, as each happens, for every call, whether or not an eval names it. What the handler keeps in memory for `request_result` is then a copy. None, the default, writes no record log.
            record_log_fallback: What the sidecar does once an entry can't be written to the record log. `fail_open`, the default, carries on, and the sidecar's own log warns. Under `fail_closed`, the record log has failed from then until the sidecar restarts, and `record_log_written` says so. The handler itself goes on judging: whatever hands its answers on, as the sidecar's endpoints and its Envoy shim do, awaits `record_log_written` before each answer that lets a call go on, and hands on only a refusal once it is False. `fail_closed` needs `release` to be `whole`, since text released early can't be held for its entries.

        Raises:
            ValueError: If `keepalive`, `timestamp_window`, `review_timeout` or `judging_timeout` isn't a positive number of seconds, if `max_agent_calls` isn't at least 1, or if a record log's `record_log_fallback` is `fail_closed` and `release` is `early`.
        """
        if (
            record_log is not None
            and record_log_fallback == "fail_closed"
            and release == "early"
        ):
            raise ValueError(
                "A record log whose fallback is fail_closed needs replies held whole: text released early has gone out before its entries are written. Use release whole, or the fallback fail_open."
            )
        if judging_timeout is None:
            judging_timeout = math.inf
        if not judging_timeout > 0:
            raise ValueError(
                f"Judging an agent's model call is given some seconds, not {judging_timeout}."
            )
        if max_agent_calls < 1:
            raise ValueError(
                f"The sentinel server judges at least one agent model call at once, not {max_agent_calls}."
            )
        if keepalive is not None and not keepalive > 0:
            raise ValueError(
                f"A keepalive is sent after some seconds, not {keepalive}."
            )
        if not timestamp_window > 0:
            raise ValueError(
                f"The timestamp window is some seconds, not {timestamp_window}."
            )
        self._timestamp_window = timestamp_window
        self._run_header = run_header.strip().lower() or None if run_header else None
        self._reviews = Reviews(review_timeout)
        self._judgings_in_progress: set[_Judging] = set()
        self._run_judgings: set[_RunJudging] = set()
        # The model calls that a sentinel asked a person about, by eval id and x-irid.
        # Each is kept until its sample ends, or for the state's expiry after the call
        # ended.
        self._operations: dict[tuple[str, str], _Operation] = {}
        # The same operations, keyed by the attempt that asked a person. An attempt
        # isn't hashable by value, so the key is its `id()`. The operation holds the
        # attempt until its entry here is removed, so Python can't reuse the id for
        # another attempt meanwhile.
        self._by_attempt: dict[int, _Operation] = {}
        # the model call each open question was asked for, by question id
        self._operation_by_question: dict[str, _Operation] = {}
        # Provider errors whose bodies are still arriving, by the proxy's id for the
        # exchange. Each entry holds the operation and the failure, which names the
        # failed try.
        self._errors_arriving: dict[str, tuple[_Operation, Failure]] = {}
        # the task group for judging that outlives its exchange, set while the handler
        # is serving
        self._group: anyio.abc.TaskGroup | None = None
        self._release: Literal["whole", "early"] = release
        self._keepalive = keepalive
        self._protocol = resolve_sentinel(sentinel)
        self._sentinel_name = registry_unqualified_name(registry_info(self._protocol))
        # a stage nothing watches is never built, as in Inspect's own process
        self._watched = watched_stages(self._protocol)
        # the stages the sentinel watches: one it doesn't has no step
        self._watched_stages: frozenset[Stage] = frozenset(
            stage for stage, step in _STEP_OF.items() if step in self._watched
        )
        self._host: HostNative = host if host is not None else SidecarHost()
        self._state: State = state if state is not None else MemoryState()
        self._entries = (
            EntryWriter(
                record_log,
                self._sentinel_name,
                record_log_fallback,
                sample_numbers=SampleNumbers(self._state.expiry),
            )
            if record_log is not None
            else None
        )
        self._refused_attempts = RefusedSampleAttempts(self._state.expiry)
        self._reject_status = reject_status
        self._judging_timeout = judging_timeout
        self._judged_now = JudgedNow(max_agent_calls)
        # the budget of each reply being judged, by the proxy's id for its exchange
        self._replies_judged: dict[str, Budget] = {}
        # the bytes judged since the garbage collector last ran in full
        self._judged_bytes = 0
        self._eval_results = eval_results
        # A sentinel's question goes to a person through an eval only if the eval is
        # sent results. An eval that isn't sent results is one the deployment doesn't
        # trust to decide. A host that has its own way to ask a person keeps using it.
        self._asks_eval = (
            eval_results and type(self._host).ask_human is SidecarHost.ask_human
        )
        self._tasks = dict(tasks or {})
        self._runtime_task_registration = runtime_task_registration
        self._strictness: Strictness = strictness
        self._task_expiry = task_expiry
        self._max_task_registrations = max_task_registrations
        self._max_registration_bytes = max_registration_bytes
        # the tool results being judged now, by run, conversation and digest,
        # so that a request holding one waits for the request judging it
        self._judging: dict[tuple[str, str, str], _ResultJudging] = {}
        # The model calls a person was asked about that have a try with the provider
        # now, by the proxy's id for that try's exchange.
        self._operations_with_provider: dict[str, _Operation] = {}
        if self._entries is not None:
            settings: dict[str, Any] = {
                # under the names `sentinel serve` gives them
                "stream_release": release,
                "reject_status": reject_status,
                "judging_timeout": judging_timeout,
                "max_agent_calls": max_agent_calls,
                "withhold_results": not eval_results,
                "strictness": strictness,
                "review_timeout": review_timeout,
                "agent_session_header": self._run_header,
                "record_log_fallback": record_log_fallback,
                "keepalive": keepalive,
                "timestamp_window": timestamp_window,
                # the tasks registered beforehand, by name, not what they hold
                "tasks": sorted(self._tasks),
                "runtime_task_registration": runtime_task_registration,
                "task_expiry": task_expiry,
                "max_task_registrations": max_task_registrations,
                "max_registration_bytes": max_registration_bytes,
                # what another host's roles are isn't known
                "model_roles": self._host.roles
                if isinstance(self._host, SidecarHost)
                else None,
            }
            # what another host's endpoints are isn't known
            endpoints = (
                self._host.endpoints if isinstance(self._host, SidecarHost) else None
            )
            # the first entry, written once the handler is whole; made by the
            # writer, so that one that can't be made is lost, as any entry is
            self._entries.write(
                "start",
                None,
                lambda: start_fields(sentinel_config(sentinel), settings, endpoints),
            )

    @property
    def release(self) -> Literal["whole", "early"]:
        """How a streamed reply is passed on."""
        return self._release

    @property
    def eval_results(self) -> bool:
        """Whether an Inspect client is sent the results, or only what it acts on."""
        return self._eval_results

    @property
    def sentinel_name(self) -> str:
        """The name of the sentinel the sidecar runs: the instance name of its root, which every record's path builds on."""
        return self._sentinel_name

    @property
    def record_log_id(self) -> str | None:
        """The id of the record log the handler writes, which every entry names, made when the handler was, or None if it writes none."""
        return self._entries.id if self._entries is not None else None

    @property
    def record_log_failed(self) -> bool:
        """Whether the record log has failed, under `fail_closed`: an entry was lost, or wasn't written in time. The sidecar is out of service from then until it restarts."""
        return (
            self._entries is not None
            and self._entries.fallback == "fail_closed"
            and self._entries.failed
        )

    async def record_log_written(self) -> bool:
        """Whether an answer that lets a call go on may be handed on: the gate of `record_log_fallback: fail_closed`.

        Whatever hands the handler's answers on awaits this last, as each answer leaves: the endpoint for proxies, the endpoint for evals and the Envoy shim do. A refusal needs no gate, and is handed on whatever this says.

        Returns:
            True with no record log, and under `fail_open`, without waiting. Under `fail_closed`, True once every entry made so far is written, which is waited for, for at most `WRITTEN_WAIT` seconds; False if one was lost or the wait ran out, and from then on.
        """
        if self._entries is None or self._entries.fallback != "fail_closed":
            return True
        return await self._entries.written()

    def record_log_failure(self) -> RecordLogError:
        """The error for an answer the gate stopped, which says that the record log failed and what the sidecar does about it."""
        log = self._entries.id if self._entries is not None else ""
        return RecordLogError(
            f"The record log {log} lost an entry, or didn't write one in time, so the sentinel server hands on nothing that lets a call go on until it restarts (record_log_fallback: fail_closed)."
        )

    def flush_record_log(self, timeout: float | None = None) -> bool:
        """Wait, blocking this thread, until every entry of the record log made so far was written or lost, as before the sidecar stops.

        Args:
            timeout: The longest to wait, in seconds, or None for no limit.

        Returns:
            Whether none is still waiting to be written. True where the handler writes no record log.
        """
        return self._entries.flush(timeout) if self._entries is not None else True

    def close_record_log(self, timeout: float | None = None) -> bool:
        """Wait, blocking this thread, for every entry of the record log made so far to be written or lost, then stop its writer, as the sidecar stops. Entries still waiting once the time is up are told, on the sidecar's own log, to be lost.

        Args:
            timeout: The longest to wait, in seconds, or None for no limit.

        Returns:
            Whether every entry was written or lost in time. True where the handler writes no record log.
        """
        return self._entries.close(timeout) if self._entries is not None else True

    @property
    def keepalive(self) -> float | None:
        """Under early release, how many seconds a client may be sent nothing before it is sent a keepalive, or None for no keepalives."""
        return self._keepalive

    @property
    def timestamp_window(self) -> float:
        """How far, in seconds, an Inspect eval's `timestamp` may be from this process's clock."""
        return self._timestamp_window

    @property
    def run_header(self) -> str | None:
        """The request header whose value names the run of a request no eval names, by lowercase name, or None if no header does."""
        return self._run_header

    @property
    def eval_review(self) -> bool:
        """Whether a sentinel's question to a person goes to the Inspect eval that owns the run, for its approval UI. It doesn't when evals aren't sent results, when the host has its own way to ask a person, or when the handler isn't `serving`, because the judging that waits for a person then has no task group to run in."""
        return self._asks_eval and self._group is not None

    @asynccontextmanager
    async def serving(self) -> AsyncGenerator[None]:
        """Run the judging that outlives its exchange, for as long as the handler serves.

        A person may take days to answer a sentinel's question, so no connection waits for the answer. The sidecar answers the model call "pending review", and the judging continues here, in a task the handler owns, until it finishes. Leaving this context cancels any judging that is still waiting, and then closes a `SidecarHost`'s connections to its endpoints. A handler that isn't serving asks nobody through an eval.
        """
        try:
            async with anyio.create_task_group() as group:
                self._group = group
                group.start_soon(self._sweeping)
                try:
                    yield
                finally:
                    self._group = None
                    group.cancel_scope.cancel()
        finally:
            if isinstance(self._host, SidecarHost):
                # once no judging is left to call an endpoint
                with anyio.CancelScope(shield=True):
                    await self._host.aclose()

    @property
    def reviews(self) -> Reviews:
        """The questions a sentinel asked a person, held for Inspect evals to answer."""
        return self._reviews

    async def request(self, request: Request) -> Answer:
        """Judge a request before the proxy sends it.

        Each tool result in the request that the sentinel hasn't been shown is put to it as an `AfterToolCall` step, in order. A result is shown once, however often the client sends it. The request is then put to the sentinel as a `BeforeGenerate` step. A stage nothing in the sentinel watches is left out. If either ends the run, the request is refused.

        If turns were rejected earlier in the conversation this request continues, they are added where they happened, so the model is still told.

        A request with `x-inspect-context` belongs to the sample it names, which is its run. A request whose header can't be read is refused, rather than judged as another client's would be: it says it is an eval's, and a proxy set to let through what can't be judged would let it through unjudged.

        The header's `mac` proves the values that name the run, and the request's `x-irid`, made with the token the eval registered with. A request with the header and no `x-irid` can't be checked, and is refused as one whose header can't be read. Before anything of the run or of the `x-irid` is looked up or changed, a request is refused unjudged, whatever the strictness, if the handler holds no token for the eval, as after a restart; if its `timestamp` is outside the window or its `mac` doesn't match; or if it names a run another eval started. So a client without the eval's token that changes the sample, the attempt or its number, or the `x-irid`, or names a sample of the eval, reaches no run and changes no request's history.

        A request is kept under its `x-irid`, for `request_result`, only once its header has passed the check. One whose header can't be read, one refused unchecked, and one without the header add nothing to the history of any `x-irid`, so a request sent with another request's `x-irid` doesn't change what `request_result` answers for it.

        A conversation belongs to one attempt at the sample. A new attempt starts afresh, as Inspect starts the sample store afresh for it: its conversations, its count of rejected turns in a row, the sentinel's store, and the run's end if a sentinel ended the attempt before. A sample the eval has ended stays ended. Attempts are ordered by the number the header gives each. Once a later attempt has begun, a request of an earlier one is refused unjudged, as nobody waits for it, and so is one of another attempt with the same number: `request_result` says it was not judged, with the reason `replaced_attempt`, so an eval never takes it for a sentinel's terminate. A client that retries a request within the attempt keeps the attempt's conversation.

        A request that arrives while the handler is judging as many agent model calls as it takes at once (`max_agent_calls`) is refused unjudged, with a 429 and a `retry_after`, unless it is another try of a call being judged. An eval is told so by `request_result`, as not judged for the reason `busy`.

        A request of a run that a sentinel has ended is refused, and the sentinel is not asked again. For a run no eval names, that is a request which continues the conversation the run was ended in.

        While a stop can't be written to the stops folder, every request is refused unjudged, with a 503. Each request has the write tried again first.

        A request whose `stream` is neither true, false nor null is refused with a 400, rather than raised as one that can't be read, so that no proxy lets it through unjudged. The sentinel is not asked, nothing of the request is kept for a reply, and its run goes on. An eval is told so by `request_result`, as not judged for the reason `unreadable`.

        A request in the format `http` is no model call. It is put to the sentinel as a `BeforeToolCall` step of a call of `http_request`, and it and its answer are a run of their own, so a sentinel that ends the run ends only them. Nothing in its headers is read: they are its host's, and the sentinel is shown them. It is never replaced, and it is an error, not a pass, if no monitor or protocol reported on it or nothing in the sentinel watches answers.

        Args:
            request: The request, as the proxy handed it over.

        Raises:
            UnreadableError: If the request can't be read, so neither it nor its reply could be judged, or if it is in the format `http` and nothing reported on it.
            UnregisteredSampleError: If the request names a sample that a task registered beforehand doesn't hold, or the handler's strictness refuses a request it can't place.
            JudgingTimeoutError: If the sentinel didn't finish within the handler's `judging_timeout`. Where the time that ran out was the client's own timeout, the request is refused with a 504 instead.
        """
        self._count_judged(len(request.body))
        if not self._state.stops_kept():
            # A server that can't keep a stop takes no more calls: it might have
            # to stop them too.
            self._close_unnamed(
                Where(request.id, request.proxy_call_id),
                Tried(http_call=request.id if request.format == "http" else None),
                unjudged="error",
            )
            return _STOP_NOT_KEPT
        return self._told(await self._try_request(request))

    def _count_judged(self, size: int) -> None:
        if self._judged_bytes >= COLLECT_EVERY:
            # The sidecar's own code leaves no call in a reference cycle, which
            # only the collector frees. A sentinel, or a library it uses, can:
            # an exception kept where it was caught is one.
            self._judged_bytes = 0
            gc.collect()
        self._judged_bytes += size

    def _told(self, answer: Answer) -> Answer:
        # Every refusal leaves by here, as any of them may tell of a stop: the
        # exchange that ended the run, or another that it ended.
        if isinstance(answer, Refuse) and not self._state.stops_kept():
            return _STOP_NOT_KEPT
        return answer

    async def _try_request(self, request: Request) -> Answer:
        if request.format == "http":
            return await self._http_request(request)
        received = time.time()
        where = Where(request.id, request.proxy_call_id)
        # what the request reached, for the record log: the attempt's, for an
        # eval's request
        tried = Tried()
        # the client's clock starts as the try reaches the sidecar
        budget = Budget.begin(self._judging_timeout, request.sdk_headers)
        try:
            signed = signed_sample(request.headers)
        except UnreadableError as ex:
            # refused rather than raised, but never judged, so not a terminate
            self._close_unnamed(where, tried, unjudged="unreadable")
            return Refuse(400, str(ex))
        sample = signed.sample if signed is not None else None

        # Proven before anything of its run or its x-irid is looked up or
        # changed, and refused rather than raised, so a proxy that lets
        # through what can't be judged doesn't let through a request that
        # can't prove its run.
        attempt = None
        binding = ""
        if signed is not None:
            refused = await self._unproven_request(signed)
            if refused is not None:
                # not the eval's, whatever it says: logged as a request no
                # eval names
                self._close_unnamed(where, tried, unjudged="unregistered")
                return Refuse(400, refused)
            operation = self._operations.get((signed.sample.eval_id, signed.request_id))
            if operation is not None:
                # This is a try of a model call a person was asked about. The sidecar
                # doesn't judge it again.
                return await self._reattach(
                    operation, request, _binding(request, signed.sample), budget
                )
            attempt = await self._state.attempt(
                signed.request_id, request.id, signed.sample.eval_id
            )
            attempt.request = signed.request_id
            attempt.request_received = received
            where.sample, where.request_id = signed.sample, signed.request_id
            where.try_id = attempt.tried.number
            tried = attempt.tried
            if self._entries is not None:
                attempt.where = where
                attempt.on_settled = self._log_settled
            # an attempt that is never judged has records too: none
            await self._state.recorder(request.id)
        # whether the judging came to an end here, rather than being stopped
        # at a channel because another exchange ended the run
        ended = False

        # Refused before anything is judged, and before the request's body is read
        # for anything but telling its call from others. Nothing is awaited between
        # finding a place and taking it, so requests that arrive together can't take
        # more places than there are.
        call = _call_key(request, signed)
        if self._judged_now.full_for(call):
            if attempt is not None and signed is not None:
                # for the eval, which asks with `request_result`, and sends it again
                attempt.not_judged("busy")
                await self._count_refused(signed.sample, attempt)
            else:
                self._close_unnamed(where, tried, unjudged="busy")
            return busy()
        self._judged_now.begin(call, budget)
        if signed is not None:
            binding = _binding(request, signed.sample)

        async def judge() -> Answer:
            try:
                return await judge_request()
            except ClientTimeoutError as ex:
                return _clients_time_ran_out(ex)
            finally:
                self._judged_now.end(budget)
                # its readers are done with it, and it can be large
                forget_shared()

        async def judge_request() -> Answer:
            nonlocal ended
            try:
                answer = await self._within_budget(
                    partial(
                        self._request,
                        request,
                        sample,
                        attempt,
                        binding,
                        where,
                        tried,
                        budget,
                        call,
                    ),
                    budget,
                    "request",
                    request.id,
                )
            except Exception as ex:
                if attempt is None:
                    ended = True
                    self._close_unnamed(where, tried, unjudged=_not_judged(ex))
                    raise
                if attempt.settled.is_set():
                    # The call was closed while its request was judged (see below). It
                    # stays closed, whatever the judging raised.
                    logger.warning(
                        "Judging the request %r failed after its model call was closed: %s",
                        request.id,
                        ex,
                    )
                    return _stopped_answer(attempt)
                attempt.not_judged(_not_judged(ex))
                raise
            if attempt is None or signed is None:
                ended = True
                if answer is _STREAM_INVALID:
                    # never judged, so not a terminate
                    self._close_unnamed(where, tried, unjudged="unreadable")
                elif isinstance(answer, Refuse):
                    # otherwise a request no eval names is refused only when
                    # its run ended
                    self._close_unnamed(
                        where, tried, outcome="terminate", unjudged="terminated"
                    )
                else:
                    tried.standing.request_passed = True
                return answer
            if attempt.settled.is_set():
                # The model call was closed while its request was judged, for example
                # because the eval cancelled it. Closing a call cancels the judging only
                # at its next wait, so judging that has nothing left to wait for runs to
                # its end. A closed call stays closed: the sidecar drops the judging's
                # answer, doesn't keep the request for a resend, and reports the call as
                # its closing left it.
                await self._state.release(request.id)
                return _stopped_answer(attempt)
            if answer is _ANOTHER_EVALS:
                # as when the check above refuses it: nothing of the request
                # is kept, so `request_result` reads it as unknown, and the
                # record log has it as a request no eval names
                await self._state.forget_attempt(
                    signed.request_id, signed.sample.eval_id, attempt
                )
                # its end is the one written here, as no eval's
                attempt.end_logged = True
                self._close_unnamed(
                    Where(request.id, request.proxy_call_id),
                    Tried(),
                    unjudged="unregistered",
                )
            elif not isinstance(answer, Refuse):
                operation = self._operation_of(attempt)
                if operation is None:
                    attempt.state = "awaiting_reply"
                else:
                    # The exchange was answered "pending review", so the proxy didn't
                    # pass this request on. The sidecar keeps the request until the eval
                    # resends it, and the resend is passed on to the provider.
                    operation.held = await self._state.release(request.id)
                    operation.answer_on_resend = answer
                    attempt.state = "awaiting_resend"
                    # the wait for a resend starts now, however long the person took
                    operation.last_heard = time.monotonic()
            elif answer is _UNDER_REVIEW:
                attempt.not_judged("result_under_review")
            elif answer is _STREAM_INVALID:
                attempt.not_judged("unreadable")
            elif attempt.judged is not None and attempt.judged.replaced:
                attempt.not_judged("replaced_attempt")
            else:
                # otherwise a request is refused only when its run has ended
                attempt.decide("terminate")
            return answer

        if attempt is None or signed is None:
            try:
                answer = await self._in_run(judge)
            except anyio.get_cancelled_exc_class():
                if not ended:
                    # its caller went away
                    self._close_unnamed(where, tried, unjudged="cut_off")
                raise
            if not ended:
                self._close_unnamed(
                    where, tried, outcome="terminate", unjudged="terminated"
                )
            return answer
        return await self._exchange(
            judge, attempt, signed.sample, signed.request_id, binding
        )

    async def reply(self, reply: Reply, *, released: bytes = b"") -> Answer:
        """Judge a reply before the proxy passes any of it on.

        The reply is put to the sentinel as an `AfterGenerate` step, then its tool calls as `BeforeToolCall` steps, all at once, leaving out a stage nothing in the sentinel watches. Every call is judged, as in Inspect's own process, unless one ends the run. The first call in the reply's order that ends the run, or whose judging fails, decides what the reply comes to, whichever is judged first. The rejected calls are taken out of the reply and the rest of the turn goes on, answered with `Replace`, as the other calls of a turn still run in Inspect's own process. Each later request of the conversation that holds the turn has the calls taken out put back, each with its rejection as its result. A turn whose every call is rejected is refused whole, as is one that can't be edited, and its rejections are added to the later requests of its conversation. The third turn refused whole in a row within an attempt at a sample ends the run; a turn in which a call ran starts the count again. A provider's error, a reply in a status outside 2xx, is passed on unjudged; a reply in any 2xx is the model's, and judged, as the provider's SDK reads it so.

        The answer to a request in the format `http` is put to the sentinel whole, as an `AfterToolCall` step, in any status, and is passed on or refused, and never replaced.

        For an Inspect eval, what was decided is kept for `request_result`: every step judged during the exchange, the request's first. A turn handed over with calls taken out or changed, or refused, is kept with the calls a decision acted on redacted, as the eval is handed them.

        Args:
            reply: The reply, as the proxy handed it over.
            released: The start of the reply, as the client has already been sent it, for a reply released early. A reply edited in a way that changes it can't be sent, and is not judged.

        Raises:
            UnreadableError: If the reply can't be read, or answers a request this handler was never shown or no longer keeps. A reply in another mode than its request asked for, a stream answering a request for a whole reply or the reverse, can't be read.
            ModifyError: If the sentinel decides `modify` of a call the sidecar can't change, and rejects none of the turn's calls.
            JudgingTimeoutError: If the sentinel didn't finish within what judging the request left of the handler's `judging_timeout`. Where the time that ran out was the client's own timeout, which the provider's time counts against too, the reply is refused with a 504 instead.
        """
        self._judged_bytes += len(reply.body)
        return self._told(await self._try_reply(reply, released))

    async def _try_reply(self, reply: Reply, released: bytes) -> Answer:
        if "http" in (reply.format, await self.asked_format(reply.id)):
            return await self._http_answer(reply)
        received = time.time()
        held = await self._released(reply.id)
        attempt = held.attempt if held is not None else None
        # for the record log: a reply to a request never seen still reached
        # its stage
        where = held.where if held is not None else Where(reply.id)
        # what the reply is read into, for the end of a call no eval follows
        read = held.exchange if held is not None else None
        tried = (
            held.tried
            if held is not None
            else Tried(standing=Standing(request_passed=True))
        )
        ended = False
        # The reply is judged in what its try has left. A reply to a request the
        # handler doesn't keep is never judged, and is timed only so that it is counted.
        budget = (
            held.budget
            if held is not None and held.budget is not None
            else Budget.begin(self._judging_timeout, {})
        )
        call = held.call if held is not None and held.call else ("reply", reply.id)
        if attempt is not None:
            if attempt.settled.is_set():
                # The model call was closed while the provider answered, for example
                # because the eval cancelled it. A closed call stays closed: the sidecar
                # doesn't judge the reply, keep it or pass it on.
                return _CLOSED
            attempt.state, attempt.reason = "judging", None
            # a provider's error whose body the proxy passes on as it arrives is
            # never the sidecar's whole
            attempt.reply_received = None if reply.body_follows else received
            attempt.judging_reply()

        async def judge() -> Answer:
            try:
                return await judge_reply()
            except ClientTimeoutError as ex:
                return _clients_time_ran_out(ex)
            finally:
                self._judged_now.end(budget)
                if self._replies_judged.get(reply.id) is budget:
                    del self._replies_judged[reply.id]

        async def judge_reply() -> Answer:
            nonlocal ended
            try:
                if succeeded(reply.status):
                    answer = await self._within_budget(
                        partial(self._reply, reply, held, released),
                        budget,
                        "reply",
                        reply.id,
                    )
                else:
                    # a provider's error is passed on unjudged, however late
                    answer = await self._reply(reply, held, released)
            except Exception as ex:
                if attempt is None:
                    ended = True
                    self._close_unnamed(
                        where, tried, reply=read, unjudged=_not_judged(ex)
                    )
                    raise
                if attempt.settled.is_set():
                    # The call was closed while its reply was judged (see below). It
                    # stays closed, whatever the judging raised.
                    logger.warning(
                        "Judging the reply %r failed after its model call was closed: %s",
                        reply.id,
                        ex,
                    )
                    return _CLOSED
                operation = self._operation_of(attempt)
                if (
                    isinstance(ex, ClientTimeoutError)
                    and operation is not None
                    and held is not None
                ):
                    # The client of this try stopped waiting before its reply was
                    # judged. For a model call a person was asked about, only the try
                    # is over: the call goes back to waiting for a resend, as when a
                    # reply is cut off, and the answers a person gave for it stay. A
                    # client's timeout never ends such a call.
                    self._operations_with_provider.pop(reply.id, None)
                    self._failed(operation, held, "cut_off", None)
                    raise
                attempt.not_judged(_not_judged(ex))
                raise
            if attempt is None or held is None:
                ended = True
                if not succeeded(reply.status):
                    self._close_unnamed(
                        where, tried, reply=read, unjudged="provider_error"
                    )
                elif not isinstance(answer, Refuse):
                    self._close_unnamed(where, tried, reply=read, outcome="proceed")
                elif held is None or held.exchange.ended:
                    self._close_unnamed(
                        where,
                        tried,
                        reply=read,
                        outcome="terminate",
                        unjudged="terminated",
                    )
                else:
                    self._close_unnamed(where, tried, reply=read, outcome="reject")
                return answer
            if attempt.settled.is_set():
                # The model call was closed while its reply was judged, for example
                # because the eval cancelled it. Closing a call cancels the judging only
                # at its next wait, so judging that has nothing left to wait for runs to
                # its end. A closed call stays closed: the sidecar doesn't keep the
                # reply or pass it on, and reports the call as its closing left it.
                return _CLOSED
            operation = self._operation_of(attempt)
            if not succeeded(reply.status):
                if operation is None:
                    attempt.not_judged("provider_error")
                else:
                    self._failed(operation, held, "provider_error", reply)
            elif not isinstance(answer, Refuse):
                if operation is not None:
                    # The sidecar keeps the reply whichever stage the call was paused
                    # at, because the reply it passes on now may never reach the eval.
                    operation.reply = _judged_reply(reply, held.format, answer)
                attempt.decide("proceed")
            elif held.exchange.replaced:
                attempt.not_judged("replaced_attempt")
            elif held.exchange.ended:
                attempt.decide("terminate")
            else:
                attempt.decide("reject", held.exchange.message)
            return answer

        # A reply is judged however many calls are being judged, since its provider has
        # already done the work. Nothing is awaited from here until its judging begins.
        self._judged_now.begin(call, budget)
        self._replies_judged[reply.id] = budget
        sample = held.proxy.inspect if held is not None else None
        request_id = held.proxy.headers.get(REQUEST_ID) if held is not None else None
        if attempt is None or held is None or sample is None or request_id is None:
            try:
                answer = await self._in_run(judge)
            except anyio.get_cancelled_exc_class():
                if not ended:
                    # its caller went away
                    self._close_unnamed(where, tried, reply=read, unjudged="cut_off")
                raise
            if not ended:
                self._close_unnamed(
                    where,
                    tried,
                    reply=read,
                    outcome="terminate",
                    unjudged="terminated",
                )
            return answer
        return await self._exchange(
            judge, attempt, sample, request_id, held.binding, held
        )

    def reply_stream(
        self,
        start: ReplyStart,
        *,
        max_held_bytes: int = MAX_BODY_BYTES,
        max_pending_bytes: int = PENDING_BYTES,
        keepalive: bool = True,
    ) -> ReplyStream:
        """Judge a reply that the proxy hands over as it arrives, rather than whole.

        The proxy runs the stream's `run`, feeds it the provider's bytes, and sends the client what iterating over it gives, all at once. The reply is judged as `reply` judges it, once it has ended. An answer in the format `http` is judged and released part by part instead (`HttpReplyStream`), in bounds of its own and with no keepalives.

        Args:
            start: The reply's status and headers, before any of its body.
            max_held_bytes: The most of the reply the stream holds back to judge. A reply larger than it is refused with a 502, and not judged.
            max_pending_bytes: How much of what goes out as it arrives may wait for the proxy to collect it before feeding waits.
            keepalive: Whether the proxy can send its client a keepalive. Where it can't, none is given, so that a refusal keeps its status for as long as nothing else has gone out.
        """
        if start.format == "http":
            return HttpReplyStream(self, start)
        return ReplyStream(
            self,
            start,
            max_held_bytes=max_held_bytes,
            max_pending_bytes=max_pending_bytes,
            keepalive=self._keepalive if keepalive else None,
        )

    async def _http_request(self, request: Request) -> Answer:
        where = Where(request.id, request.proxy_call_id)
        tried = Tried(http_call=request.id)
        recorder = await self._state.recorder(request.id)
        # each is a call of its own, as nothing tells a request sent again
        # from another
        call = ("http", request.id)
        # Nothing is awaited between finding a place here and taking it, in
        # `_judge_http`, so that requests that arrive together can't take more
        # places than there are.
        if self._judged_now.full_for(call):
            self._close_unnamed(where, tried, unjudged="busy")
            return busy()
        try:
            if self._strictness == "registered_only":
                raise UnregisteredSampleError(
                    "This sentinel server judges only the requests of samples it holds, and an HTTP request names none."
                )
            if not {BeforeToolCall, AfterToolCall} <= self._watched:
                # found here, so that no host is sent a request whose answer
                # nobody would judge
                raise NoVerdictError(
                    "This sentinel server's sentinel doesn't watch both an HTTP request (`BeforeToolCall`) and its answer (`AfterToolCall`), so neither is judged."
                )
            step = request_step(request)
        except Exception as ex:
            self._close_unnamed(where, tried, unjudged=_not_judged(ex))
            raise
        held = Held(
            run=f"http:{request.id}",
            conversation=request.id,
            named=False,
            by_header=False,
            sample_attempt="",
            answered=False,
            model=request.model,
            format="http",
            stream=False,
            recorder=recorder,
            input=[],
            offered=Offered([], "none", GenerateConfig()),
            marks=[""],
            proxy=ProxyContext(
                provider=request.provider,
                model=request.model,
                user=request.user,
                headers=request.headers,
                inspect=None,
            ),
            store=Store(),
            where=where,
            tried=tried,
            asked="http",
            call=call,
            http=step,
        )
        answer = await self._judge_http(held, step)
        if not isinstance(answer, Refuse):
            tried.standing.request_passed = True
            await self._state.hold(request.id, held)
        return answer

    async def _http_answer(self, reply: Reply) -> Answer:
        held = await self.http_answer_begun(reply.id)
        if reply.body_follows:
            # handed over as a model's provider's error, whose body goes on
            # unjudged
            self._close_unnamed(held.where, held.tried, unjudged="unreadable")
            raise UnreadableError(
                f"The answer {reply.id!r} to an HTTP request was begun in another format."
            )
        return await self._judge_http_part(held, reply, Part(reply.body))

    async def http_answer_begun(self, id: str) -> Held:
        """Let go of the HTTP request that an answer is to, which its caller keeps until the answer has ended.

        Args:
            id: The proxy's id for the request.

        Raises:
            UnreadableError: If no HTTP request is held for the id. A model call's request that is held for it is let go of, as one whose reply was not judged.
        """
        held = await self._awaiting_reply(id)
        if held is not None and held.format == "http":
            await self._released(id)
            return held
        if held is not None:
            await self.reply_not_judged(id, "unreadable")
        else:
            tried = Tried(standing=Standing(request_passed=True), http_call=id)
            self._close_unnamed(Where(id), tried, unjudged="unreadable")
        raise UnreadableError(
            f"The HTTP answer {id!r} is to no HTTP request that this sentinel server was shown and still keeps."
        )

    async def judge_http_answer(
        self, held: Held, answer: Reply | ReplyStart, part: Part
    ) -> Answer:
        """Judge an HTTP answer, or the next part of a large one, before any of it is passed on.

        Args:
            held: The request it is to, as `http_answer_begun` gave it.
            answer: The answer's status and headers.
            part: What of its body is judged.

        Returns:
            A `Pass`, or a `Refuse` with which the answer ends.
        """
        # a download can be judged for hours with no other request
        self._count_judged(len(part.data))
        return await self._judge_http_part(held, answer, part)

    async def _judge_http_part(
        self, held: Held, answer: Reply | ReplyStart, part: Part
    ) -> Answer:
        assert held.http is not None
        judged = await self._judge_http(held, answer_step(held.http, answer, part))
        if part.last and not isinstance(judged, Refuse):
            self._close_unnamed(held.where, held.tried, outcome="proceed")
        return judged

    def http_answer_cut_off(self, held: Held) -> None:
        """Record that an HTTP answer ended before all of it was judged, as its proxy gave it up."""
        self._close_unnamed(held.where, held.tried, unjudged="cut_off")

    async def _judge_http(
        self, held: Held, step: BeforeToolCall | AfterToolCall
    ) -> Answer:
        # Judge one step of an HTTP exchange, in time of its own: an answer
        # can take any number of steps, each while its host sends the next
        # part.
        budget = Budget.begin(self._judging_timeout, {})
        held = replace(held, budget=budget)
        outcome: str | None = None

        async def judge() -> Answer:
            nonlocal outcome
            # a run of its own, which nothing else is in, and which no other
            # exchange ends
            decision = await self._judge(held, Run(), step)
            answer = decided(step, decision, self._reject_status)
            if isinstance(answer, Refuse) and decision is not None:
                outcome = "terminate" if decision.action == "terminate" else "reject"
            return answer

        self._judged_now.begin(held.call, budget)
        try:
            answer = await self._in_run(
                partial(
                    self._within_budget,
                    judge,
                    budget,
                    "request" if isinstance(step, BeforeToolCall) else "reply",
                    held.where.exchange,
                )
            )
        except anyio.get_cancelled_exc_class():
            self._close_unnamed(held.where, held.tried, unjudged="cut_off")
            raise
        except Exception as ex:
            self._close_unnamed(held.where, held.tried, unjudged=_not_judged(ex))
            raise
        finally:
            self._judged_now.end(budget)
        if outcome is not None:
            self._close_unnamed(held.where, held.tried, outcome=outcome)
        return answer

    async def reply_not_judged(self, id: str, reason: NotJudged) -> None:
        """Let go of a request whose reply the proxy refused without handing it over, as one larger than it holds.

        The request is no longer kept, and an eval that names it is told its reply was not judged, for the reason given, rather than that it is still awaited.

        Args:
            id: The proxy's id for the request.
            reason: Why the reply was not judged.
        """
        arriving = self._errors_arriving.pop(id, None)
        if arriving is not None:
            # The body of a provider's error didn't all arrive. The sidecar can't give
            # the eval the whole error, and the missing part may be what says whether
            # the call can be retried. So the try fails as a reply that was cut off
            # does: with no reply, which the eval handles as a failed connection.
            operation, failure = arriving
            attempt = operation.attempt
            if (
                operation.ended is None
                and not attempt.settled.is_set()
                and attempt.state == "awaiting_reply"
                and operation.current_try == failure.try_number
            ):
                operation.failure = replace(failure, reply=None)
                attempt.state, attempt.reason = "awaiting_resend", "cut_off"
                self._log_failed_try(attempt)
            return
        held = await self._released(id)
        if held is not None and held.attempt is None:
            self._close_unnamed(held.where, held.tried, unjudged=reason)
        if held is None or held.attempt is None or held.attempt.settled.is_set():
            return
        operation = self._operation_of(held.attempt)
        if operation is not None and reason == "cut_off":
            # The exchange with the provider failed, so the call waits for a resend.
            self._failed(operation, held, "cut_off", None)
            return
        held.attempt.not_judged(reason)
        self._finish(held.attempt)

    async def error_body(self, id: str, body: bytes) -> None:
        """Store the body of a provider's error, once the proxy has received all of it from the provider.

        The handler doesn't hold a provider's error back. `reply` is shown the error's status and headers as they arrive, with `body_follows` set, and the proxy passes the body on as it comes. For a model call a person was asked about, the eval fetches the error from the sidecar. So the call stays at `awaiting_reply` until the proxy calls this method with the whole body. Only then does `request_result` report that the provider failed, so the eval is never told of an error it can't fetch yet.

        Args:
            id: The proxy's id for the request the error answers.
            body: The error's whole body. It is empty if the error had no body, or if the proxy doesn't copy it, for example because it is too large. A proxy that didn't receive the whole error calls `reply_not_judged` instead.
        """
        arriving = self._errors_arriving.pop(id, None)
        if arriving is None:
            return
        operation, failure = arriving
        attempt = operation.attempt
        if (
            failure.reply is None
            or operation.ended is not None
            or attempt.settled.is_set()
            or attempt.state != "awaiting_reply"
            or operation.current_try != failure.try_number
        ):
            # the call was closed, or moved on, while the error's body arrived
            return
        operation.failure = replace(failure, reply=replace(failure.reply, body=body))
        attempt.state, attempt.reason = "awaiting_resend", "provider_error"
        self._log_failed_try(attempt)

    def answer_question(
        self, eval_id: str, id: str, decision: str, reason: str | None
    ) -> None:
        """Record an eval's answer to a question a sentinel asked a person, as `Reviews.answer` does, and update the model call's state at once.

        Once the answer is recorded, `request_result` reports the call as `judging` until the sentinel has continued, unless another of the call's questions is still open. So an eval that answers and then calls `request_result` never reads `awaiting_review` for a question it has already answered.

        Raises:
            UnknownQuestionError: If the eval has no open question with the id, and no receipt of an answer to it.
            AnsweredError: If the question was already answered with another choice or reason.
            ChoiceError: If `decision` wasn't offered, or is `modify`.
        """
        self._reviews.answer(eval_id, id, decision, reason)
        operation = self._operation_by_question.get(id)
        if operation is None:
            return
        attempt = operation.attempt
        # The call goes back to `judging` once none of its questions is waiting for an
        # answer: each has closed, or has an answer.
        if attempt.state == "awaiting_review" and all(
            review.resolution is not None or review.decision is not None
            for review in attempt.reviews
        ):
            attempt.state = "judging"

    async def cancel_paused_request(self, id: str, eval_id: str) -> bool:
        """Close a model call a sentinel asked a person about, because the eval has given up on it. Nothing is decided for the call.

        The call is closed at whatever state it has reached before its end. The sidecar stops its judging, closes its questions, and passes no further try of it on to the provider. If a request is already with the provider, its reply is not judged, kept or passed on. `request_result` then reports the call as not judged, with the reason `cancelled`. A closed call is never reopened.

        Args:
            id: The eval's id for the model call, its `x-irid`.
            eval_id: The eval that is cancelling. A call of another eval is left unchanged.

        Returns:
            Whether this cancellation closed the model call. It is False for a call that had already ended, a call no person was asked about, and a call the handler doesn't know. So False doesn't mean the call is still paused.
        """
        operation = self._operations.get((eval_id, id))
        if operation is None or operation.attempt.settled.is_set():
            return False
        self._stop("cancelled", lambda _, attempt: attempt is operation.attempt)
        return True

    async def _reattach(
        self, operation: _Operation, request: Request, binding: str, budget: Budget
    ) -> Answer:
        # A request that arrives under the `x-irid` of a model call a person was asked
        # about. It is a try of that call only if it is the same request, and the
        # sidecar never judges it again. The sidecar passes it on to the provider only
        # if the call is at `awaiting_resend`, and passes on one try only. Nothing is
        # awaited between finding the call at `awaiting_resend` and marking the try as
        # passed on, so two tries that arrive together can't both reach the provider.
        if binding != operation.binding:
            return _OTHER_REQUEST
        operation.tries += 1
        operation.last_heard = time.monotonic()
        attempt = operation.attempt
        if attempt.settled.is_set():
            return _OVER
        held, answer = operation.held, operation.answer_on_resend
        if attempt.state != "awaiting_resend" or held is None or answer is None:
            return PENDING
        if budget.run_out:
            # The client's own timeout ran out before the try could be sent on, so its
            # client has gone. The call still waits for a resend, and the next try is
            # sent on.
            return _RESEND_TOO_LATE
        operation.held = None
        operation.current_try = operation.tries
        # the record log names this try's exchange from here on
        held.where.exchange, held.where.proxy_call_id = (
            request.id,
            request.proxy_call_id,
        )
        # a try the client sends again has a budget of its own, begun as the
        # try reached the sidecar, which its reply is judged in
        held = replace(held, budget=budget)
        attempt.state, attempt.reason = "awaiting_reply", None
        # The attempt has just forgotten the stages of a reply that failed part-way
        # through its judging, and the judgment forgets its steps with them: the
        # reply now awaited takes its place in both.
        held.exchange.judged[:] = [
            judged
            for judged in held.exchange.judged
            if judged.stage not in REPLY_STAGES
        ]
        self._operations_with_provider[request.id] = operation
        operation.with_provider = (request.id, held)
        await self._state.hold(request.id, held)
        if not operation.sent:
            # the request goes to the provider for the first time: a try after
            # a provider's failure sends the same messages again
            operation.sent = True
            run = await self._state.run(held.run)
            conversation = run.conversations.setdefault(
                held.conversation, Conversation()
            )
            record_sent(conversation, held.input, held.message_keys)
            record_sent_to(conversation, held.model, held.message_keys)
        return answer

    async def _count_refused(self, sample: InspectSample, attempt: Attempt) -> None:
        # A request refused as busy is a try of its call all the same. Where its
        # sample's run is already kept, the try is counted with the run's requests,
        # so that the sample's totals describe the try that `request_result`
        # reports. The run is read without being renewed or made: a refusal keeps
        # nothing alive.
        run = await self._state.peek_run(_run_key(True, sample.sample_uuid))
        if run is None:
            # Keep the ordering without letting a busy request claim the sample
            # UUID for its eval. Another eval can sign a request for the same UUID.
            self._refused_attempts.remember(sample)
            return
        if run.closed or run.eval_id != sample.eval_id:
            return
        # A later attempt at the sample begins here, as it would at a request the
        # sidecar took. Otherwise an attempt whose every request was refused would
        # leave the run as the attempt before it left it, and `sample_result` would
        # give the eval that attempt's store and end for this one.
        if (
            self._begin_sample_attempt(run, sample) is None
            and run.attempt == sample.attempt
        ):
            run.requests.setdefault(attempt.request, []).append(attempt.tried)

    def _begin_sample_attempt(self, run: Run, sample: InspectSample) -> Refuse | None:
        # Begin the attempt at its sample that a request names, if the run isn't at
        # it yet, and stop what the attempt before it left waiting, for which nobody
        # waits any more. Returns the refusal for a request of another attempt with
        # the same number.
        was = run.attempt
        clash = _begin_attempt(run, sample)
        if run.attempt != was:
            eval_id, sample_uuid, now, number = (
                sample.eval_id,
                sample.sample_uuid,
                run.attempt,
                run.attempt_number,
            )
            # Never a later attempt's: its request may have arrived, and its
            # judging begun, before a delayed request of this one got here.
            self._stop(
                "replaced_attempt",
                lambda other, _: (
                    (other.eval_id, other.sample_uuid) == (eval_id, sample_uuid)
                    and other.attempt != now
                    and other.attempt_number <= number
                ),
            )
        return clash

    async def _released(self, id: str) -> Held | None:
        # Return the request that an exchange's reply answers, and stop keeping it. The
        # state drops a request once nothing has named it for the state's expiry, but a
        # model call a person was asked about lasts for as long as its eval asks about
        # it. So for the try of such a call that is with the provider, the operation's
        # own copy is used if the state has dropped the request. An earlier try's
        # exchange finds nothing.
        held = await self._state.release(id)
        operation = self._operations_with_provider.get(id)
        if operation is None or operation.with_provider is None:
            return held
        exchange, kept = operation.with_provider
        if exchange != id:
            return held
        operation.with_provider = None
        return held if held is not None else kept

    def _failed(
        self,
        operation: _Operation,
        held: Held,
        reason: Literal["provider_error", "cut_off"],
        reply: Reply | None,
    ) -> None:
        # The exchange with the provider failed. For a model call a person was asked
        # about, this is the only case in which the provider is called again. The
        # request is not judged again, and the answers a person gave for it stay.
        # `request_result` reports the failure in `failure`, whatever error the eval's
        # own try received.
        operation.held = held
        # the wait starts now, for a resend or for the rest of an error's body
        operation.last_heard = time.monotonic()
        if reply is not None and len(reply.body) > ERROR_BODY_BYTES:
            # An error body larger than `ERROR_BODY_BYTES` is not kept. This matches an
            # error whose body the proxy passed on as it arrived, which is also kept
            # without a body over that bound. Part of a body might not parse as the
            # error it is, so the sidecar keeps none of it.
            reply = replace(reply, body=b"")
        failure = Failure(
            operation.current_try,
            _judged_reply(reply, held.format, Pass()) if reply is not None else None,
            time.monotonic(),
        )
        if reply is not None and reply.body_follows:
            # The proxy is still passing the error's body on to the client. The call
            # stays at `awaiting_reply` until the proxy reports the whole body with
            # `error_body`, so `request_result` never reports an error that the eval
            # can't fetch yet.
            self._errors_arriving[reply.id] = (operation, failure)
            operation.attempt.state, operation.attempt.reason = "awaiting_reply", None
            return
        operation.failure = failure
        operation.attempt.state, operation.attempt.reason = "awaiting_resend", reason
        self._log_failed_try(operation.attempt)

    def _operation_of(self, attempt: Attempt) -> _Operation | None:
        # the operation the attempt belongs to, if a person was asked about its model
        # call
        return self._by_attempt.get(id(attempt))

    def _finish(self, attempt: Attempt) -> None:
        # A model call a person was asked about has ended, for whatever reason. The
        # sidecar drops what it kept in order to continue the call. It keeps the call's
        # record and its reply, for the eval to read.
        operation = self._operation_of(attempt)
        if (
            operation is None
            or operation.ended is not None
            or not attempt.settled.is_set()
        ):
            return
        operation.ended = time.monotonic()
        operation.held = operation.answer_on_resend = operation.with_provider = None
        for exchange, (with_error, _) in list(self._errors_arriving.items()):
            if with_error is operation:
                del self._errors_arriving[exchange]
        for exchange, with_provider in list(self._operations_with_provider.items()):
            if with_provider is operation:
                del self._operations_with_provider[exchange]
        if self._group is not None:
            self._group.start_soon(self._state.unpin, operation.pinned)

    def _forget(self, key: tuple[str, str]) -> None:
        operation = self._operations.pop(key, None)
        if operation is not None:
            self._by_attempt.pop(id(operation.attempt), None)

    async def _sweeping(self) -> None:
        # runs for as long as the handler serves
        while True:
            await anyio.sleep(min(_SWEEP_EVERY, self._state.expiry))
            self.sweep()

    def sweep(self) -> tuple[int, int]:
        """Close or forget the model calls a person was asked about that have been kept for the state's expiry (`--sample-expiry`). A handler that is serving calls this itself, every minute.

        A call that is waiting for a resend or for the provider's reply, and that nothing has named for the expiry, is closed. `request_result` then reports it as not judged, with the reason `expired`, and it is never reopened. The expiry measures only how long the sidecar has had no contact about the call. It says nothing of whether the client has gone: a client that is still there asks about the call or sends a try of it, and either keeps the call. A call with an open question is never closed here, however long the person takes: a question closes when its own time is up (`--review-timeout`), or never.

        A call that ended at least the expiry ago is forgotten. The sidecar kept it since its end for the eval to read, and reading it doesn't extend that time. The sweep also drops expired sample attempts remembered after a busy refusal.

        Returns:
            How many calls were closed, and how many were forgotten.
        """
        now, expiry = time.monotonic(), self._state.expiry
        closed = forgotten = 0
        self._refused_attempts.sweep()
        for key, operation in list(self._operations.items()):
            attempt = operation.attempt
            if operation.ended is not None:
                if now - operation.ended >= expiry:
                    self._forget(key)
                    forgotten += 1
            elif (
                attempt.state in ("awaiting_resend", "awaiting_reply")
                and now - operation.last_heard >= expiry
            ):
                logger.info(
                    "The sentinel server closed the model call %s of the eval %s. It waited at %s, and no try, lookup or reply arrived for it in %s seconds.",
                    operation.request_id,
                    operation.eval_id,
                    attempt.state,
                    expiry,
                )
                self._expire(operation)
                closed += 1
        return closed, forgotten

    def _expire(self, operation: _Operation) -> None:
        # Close a model call that waited for the state's expiry while no try, lookup or
        # reply arrived for it.
        # It is closed as `cancel_paused_request` closes a call, with the reason
        # `expired`. Such a call has no open question, so there is none to close. Any
        # judging of it that is still running is cancelled.
        attempt = operation.attempt
        if attempt.stop_cause is None:
            attempt.stop_cause = "expired"
        for judging in list(self._judgings_in_progress):
            if judging.attempt is attempt:
                judging.scope.cancel()
        _settle_stopped(attempt)
        self._finish(attempt)

    def reply_progress(self, id: str) -> None:
        """Record that a proxy handed over part of the reply to a request, by the proxy's id for the exchange. If that exchange is the try of a model call a person was asked about that is with the provider, the call's `last_heard` is updated, so the call isn't closed as expired while its reply is still arriving."""
        operation = self._operations_with_provider.get(id)
        if operation is not None:
            operation.last_heard = time.monotonic()

    async def reply_released(self, id: str) -> None:
        """Record that the client has been sent part of the reply to a request as it arrives, a keepalive included, by the proxy's id for the exchange.

        From then on the client keeps waiting, since each part it is sent resets its read timeout. So the timeout the client's SDK sent no longer applies to the try, and the judging of the reply has what is left of the handler's `judging_timeout`.
        """
        budget = self._replies_judged.get(id)
        if budget is None:
            held = await self._awaiting_reply(id)
            budget = held.budget if held is not None else None
        if budget is not None:
            budget.reply_released()

    async def asked_for_stream(self, id: str) -> bool:
        """Whether a request is held for an exchange's reply and asked for a stream, by the proxy's id for the exchange.

        False when the request asked for a whole reply, and when this handler was never shown a request for the id or no longer keeps it.
        """
        held = await self._awaiting_reply(id)
        return held is not None and held.stream

    async def asked_format(self, id: str) -> Format | None:
        """The API that the proxy said a request held for an exchange's reply is written in, by the proxy's id for the exchange. Its reply is read as that API, whatever the reply's own `format` says.

        None when the proxy named no API for the request, and when this handler was never shown a request for the id or no longer keeps it.
        """
        held = await self._awaiting_reply(id)
        return held.asked if held is not None else None

    async def _awaiting_reply(self, id: str) -> Held | None:
        # the request an exchange's reply answers, which stays kept
        held = await self._state.peek_held(id)
        if held is None:
            # a model call a person was asked about keeps its own copy of the
            # request that is with the provider
            operation = self._operations_with_provider.get(id)
            with_provider = operation.with_provider if operation is not None else None
            if with_provider is not None and with_provider[0] == id:
                held = with_provider[1]
        return held

    async def _exchange(
        self,
        judge: Callable[[], Awaitable[Answer]],
        attempt: Attempt,
        sample: InspectSample,
        request_id: str,
        binding: str,
        held: Held | None = None,
    ) -> Answer:
        # Judge an eval's request or reply, and answer the exchange it arrived in. If a
        # person may be asked through the eval, the judging runs in a task the handler
        # owns, so that it can outlive the exchange. At the first question the exchange
        # is answered "pending review", and the judging continues when the answer
        # arrives. `held` is the request that a reply answers.
        judging = _Judging(
            attempt,
            sample,
            request_id,
            binding,
            anyio.CancelScope(),
            anyio.Event(),
            held=held,
        )
        group = self._group
        if group is None or not self._asks_eval:
            # no person is asked through an eval, so the judging never outlives the
            # exchange
            self._judgings_in_progress.add(judging)
            attempt.judgings += 1
            try:
                with lending(_JUDGING, judging), judging.scope:
                    return await judge()
                # stopped while it waited on a channel, with nothing decided
                _settle_stopped(attempt)
                return _stopped_answer(attempt)
            except anyio.get_cancelled_exc_class():
                # The exchange's caller went away, and nothing waits for the
                # judging. The try produced no result, as in `_abandoned`.
                if not attempt.settled.is_set():
                    attempt.not_judged("cut_off")
                raise
            finally:
                self._judgings_in_progress.discard(judging)
                attempt.judgings -= 1
                self._log_settled(attempt)

        async def run() -> None:
            try:
                with judging.scope:
                    try:
                        judging.answer = await judge()
                    except Exception as ex:
                        judging.error = ex
                        if judging.answered_pending:
                            # No exchange is left to raise the error in, and
                            # `request_result` reports only that the call was not
                            # judged. So the error is logged here.
                            logger.warning(
                                "Judging the model call %s of the eval %s failed after it waited for a person: %s",
                                request_id,
                                sample.eval_id,
                                ex,
                            )
                if judging.reattach_refusal is None:
                    # Another try of the call may have asked a person while this try was
                    # judged, though this try asked nobody. The call is still one
                    # operation, so the sidecar doesn't return this try's own result.
                    judging.reattach_refusal = self._refusal_if_reattached(judging)
                if judging.reattach_refusal is not None:
                    # Another try of the call holds the operation, or a later try was
                    # decided after this one began. This try adds nothing to what
                    # `request_result` reports for the call, except the usage billed for
                    # its judging.
                    await self._forget_try(judging)
                    judging.answer = judging.reattach_refusal
                    if judging.error is not None:
                        # The sidecar doesn't return this try's own result, and the
                        # error its judging raised is part of that result. The exchange
                        # is answered as the call is, so the error is only logged here.
                        logger.warning(
                            "Judging a try of the model call %s of the eval %s failed. Another try holds the call, so this try is answered as the call is, and its error is only logged: %s",
                            request_id,
                            sample.eval_id,
                            judging.error,
                        )
                        judging.error = None
                elif judging.answer is None and judging.error is None:
                    # stopped, with nothing decided
                    if attempt.stop_cause is None:
                        self._abandoned(judging)
                    else:
                        _settle_stopped(attempt)
                    judging.answer = _stopped_answer(attempt)
                self._finish(attempt)
            finally:
                self._judgings_in_progress.discard(judging)
                attempt.judgings -= 1
                self._log_settled(attempt)
                if judging.answered_pending or judging.caller_gone:
                    # nobody is left to call `take_error`
                    judging.error = None
                judging.answerable.set()

        async def run_as_judging() -> None:
            with lending(_JUDGING, judging):
                await run()

        self._judgings_in_progress.add(judging)
        attempt.judgings += 1
        try:
            group.start_soon(run_as_judging)
        except BaseException:
            # never begun, so nothing will bring these back
            self._judgings_in_progress.discard(judging)
            attempt.judgings -= 1
            raise
        try:
            await judging.answerable.wait()
        except anyio.get_cancelled_exc_class():
            # The exchange's caller went away before anyone was asked, so nothing is
            # waiting for this judging. The judging is cancelled, and its task then
            # records that the try produced no result (`_abandoned`).
            if not judging.answered_pending:
                judging.caller_gone = True
                judging.scope.cancel()
            raise
        if judging.answered_pending:
            return PENDING
        if judging.error is not None:
            raise judging.take_error()
        assert judging.answer is not None
        return judging.answer

    async def _in_run(self, judge: Callable[[], Awaitable[Answer]]) -> Answer:
        # Judge an exchange that no eval follows. If a sentinel ends its run at
        # another exchange while a `human()` channel waits here, the wait is
        # cancelled (`_end_run_judgings`), nothing is decided here, and the
        # exchange is refused as the run was.
        in_run = _RunJudging(anyio.CancelScope())
        current = _RUN_JUDGING.set(in_run)
        self._run_judgings.add(in_run)
        try:
            with in_run.scope:
                return await judge()
        finally:
            self._run_judgings.discard(in_run)
            _RUN_JUDGING.reset(current)
        return in_run.refusal or _RUN_OVER

    def _end_run_judgings(self, run: str, refusal: Refuse) -> None:
        # A sentinel ended the run at one of its exchanges. Each other exchange
        # of the run that no eval follows and waits on a `human()` channel now
        # is cancelled, and refused as the run was. One that reaches a channel
        # later finds the run ended there (`_channel_waiting`), and one that
        # asks nobody finishes as before.
        current = _RUN_JUDGING.get()
        for in_run in list(self._run_judgings):
            if in_run.run == run and in_run is not current and in_run.channels_waiting:
                in_run.refusal = refusal
                in_run.scope.cancel()

    def _abandoned(self, judging: _Judging) -> None:
        # The judging was cancelled because its exchange's caller went away before
        # anyone was asked, and nothing was decided. The try produced no result, so it
        # is recorded as cut off, not as still being judged.
        #
        # For a model call a person was asked about, the judging was of the reply to the
        # try that was passed on to the provider, and that reply is lost with the
        # caller. The call goes back to `awaiting_resend`, as when the proxy reports a
        # reply that was cut off, so that one more try can be passed on. If the call
        # were left at `judging`, every later try would be answered "pending review" for
        # ever.
        attempt = judging.attempt
        if attempt.settled.is_set():
            return
        operation = self._operation_of(attempt)
        if operation is not None and judging.held is not None:
            self._failed(operation, judging.held, "cut_off", None)
        else:
            attempt.not_judged("cut_off")

    async def _superseded(self, judging: _Judging) -> bool:
        # Whether a try of the model call that began after this one has been decided,
        # which means its answer went to the client. A decision of an earlier try
        # doesn't count, because this try may be the client's own retry after that
        # answer was lost.
        tries = await self._state.attempts(judging.request_id, judging.sample.eval_id)
        if not isinstance(tries, list):
            return False
        later = False
        for tried in tries:
            if tried is judging.attempt:
                later = True
            elif later and tried.state == "decided":
                return True
        return False

    async def _forget_try(self, judging: _Judging) -> None:
        # Remove a try that reattached from what `request_result` reports for the call.
        # Its judge models were billed, so their usage is kept: it is added to the try
        # that `request_result` reports, which is the operation's attempt or else the
        # latest other try. The client waited on this try while it was judged. For a
        # call a person was asked about, judging time is added up over the tries, so
        # this try's time is kept too. A call nobody was asked about counts only its
        # latest try's time.
        eval_id, request_id = judging.sample.eval_id, judging.request_id
        operation = self._operations.get((eval_id, request_id))
        into = operation.attempt if operation is not None else None
        if into is None:
            tries = await self._state.attempts(request_id, eval_id)
            if isinstance(tries, list):
                into = next(
                    (
                        tried
                        for tried in reversed(tries)
                        if tried is not judging.attempt
                    ),
                    None,
                )
        if into is not None and into is not judging.attempt:
            for used, billed in judging.attempt.judging_usage.items():
                add_usage(into.judging_usage, used, billed)
            if operation is not None:
                into.judging_time += judging.attempt.judging_time
        where = judging.attempt.where
        if self._entries is not None and where is not None:
            # Nor in what the record log has the call come to: the try's one
            # end, after the steps it is known not to have judged. Its judge
            # models' usage, and for a call a person was asked about its time,
            # are in the end of the try they were added to, unless that end is
            # already written, as a call decided before this try was discarded
            # has, or there is none: then they are in this one, so that the
            # log counts each once.
            judging.attempt.end_logged = True
            if judging.attempt.settled.is_set():
                self._log_unjudged_steps(where, judging.attempt.tried)
            counted = (
                into is not None and into is not judging.attempt and not into.end_logged
            )
            billed = None if counted else judging.attempt.judging_usage
            spent = (
                judging.attempt.judging_time
                if operation is not None and not counted
                else None
            )
            self._entries.write(
                "end",
                where,
                lambda: end_fields("discarded", judging_time=spent, billed=billed),
            )
        # nor is it in the sample's totals
        judging.attempt.tried.forgotten = True
        await self._state.forget_attempt(request_id, eval_id, judging.attempt)

    def _refusal_if_reattached(self, judging: _Judging) -> Refuse | None:
        # The answer for a try that is being judged when another try of the same model
        # call asked a person first and holds the operation. It is the answer a later
        # try gets: "pending review", or a refusal because the request differs or
        # because the call has ended. None if no other try holds the operation.
        first = self._operations.get((judging.sample.eval_id, judging.request_id))
        if first is None or first.attempt is judging.attempt:
            return None
        if first.binding != judging.binding:
            return _OTHER_REQUEST
        if first.attempt.settled.is_set():
            return _OVER
        return PENDING

    async def eval_token(self, eval_id: str, presented: str) -> str | None:
        """The secret the sidecar keeps for an eval, which a registration that sends a secret must send.

        Args:
            eval_id: The eval's id.
            presented: The secret the caller sent for the eval.

        Returns:
            The secret kept, which the caller sent, as when a registration whose answer was lost is sent again; or None if none is kept, at the eval's first registration or once a restart or the expiry has lost it.

        Raises:
            UnauthorizedError: If the sidecar keeps another secret for the eval.
        """
        kept = await self._state.eval_token(eval_id, renew=False)
        if kept is None:
            return None
        if not hmac.compare_digest(presented.encode(), kept.encode()):
            raise UnauthorizedError(
                f"The eval {eval_id!r} registered with another token."
            )
        return await self._state.eval_token(eval_id)

    def _kept(self, eval_id: str, outcome: Registered) -> None:
        """Raise for a registration, or an eval's secret, that the state didn't keep.

        A token is kept for `--sample-expiry` after the eval was last named, apart from the registration that made it, which may expire sooner or, for a task registered beforehand, take no room at all. So the tokens are bounded on their own, by the same number as the tasks registered by evals, and nothing kept is dropped to make room: a kept token guards the records of the eval's runs for as long as they are kept.

        Raises:
            UnauthorizedError: If the handler keeps another secret for the eval.
            RegistrationsFullError: If the handler already keeps as many registrations as it takes, or as many tokens.
        """
        if outcome == "another_token":
            raise UnauthorizedError(
                f"The eval {eval_id!r} registered with another token."
            )
        if outcome == "tokens_full":
            raise RegistrationsFullError(
                f"This sentinel server already keeps the {self._max_task_registrations} tasks registered by evals that it takes, or the tokens of as many evals. One is taken again once a kept task or token expires."
            )
        if outcome == "full":
            raise RegistrationsFullError(
                f"This sentinel server already keeps the {self._max_task_registrations} tasks registered by evals that it takes. One is taken again once a kept task expires."
            )

    async def keep_eval_token(self, eval_id: str, token: str) -> None:
        """Keep the secret an eval made and sent with a registration that stores no task, unless it is kept already.

        The sidecar never makes a secret, and never sends one back.

        Raises:
            UnauthorizedError: If the handler keeps another secret for the eval.
            RegistrationsFullError: If the handler already keeps as many tokens as it takes registrations.
        """
        self._kept(
            eval_id,
            await self._state.keep_eval_token(
                eval_id, token, self._max_task_registrations
            ),
        )

    async def holds_eval(
        self,
        eval_id: str,
        method: str,
        timestamp: int,
        mac: str,
        signed: Sequence[object] | None = None,
    ) -> bool:
        """Whether the sidecar keeps a secret for the eval, and the caller proved it holds it.

        Args:
            eval_id: The eval's id.
            method: The method called.
            timestamp: When the caller signed, in seconds since the epoch.
            mac: The caller's HMAC of the method, the eval's id and the timestamp, made with the eval's secret.
            signed: The values the `mac` signs, for a method that signs more than those three, as `answer_question` does.

        Returns:
            True if the caller proved it holds the eval's secret; False if the sidecar keeps none for the eval, so it holds nothing of the eval for anyone, as after a restart.

        Raises:
            UnauthorizedError: If the sidecar keeps a secret for the eval, and the `timestamp` is outside the window or the `mac` isn't made with it.
        """
        kept = await self._state.eval_token(eval_id, renew=False)
        if kept is None:
            return False
        problem = unproven(
            kept,
            call_values(method, eval_id, timestamp) if signed is None else signed,
            timestamp,
            mac,
            window=self._timestamp_window,
            what="The call's",
        )
        if problem is not None:
            raise UnauthorizedError(problem)
        # a call that proves it holds the secret keeps it
        await self._state.eval_token(eval_id)
        return True

    async def _unproven_request(self, signed: SignedSample) -> str | None:
        # why a request's header doesn't prove its run, or None if it does
        eval_id = signed.sample.eval_id
        kept = await self._state.eval_token(eval_id, renew=False)
        if kept is None:
            return f"This sentinel server holds no registration of the eval {eval_id!r}, as after a restart, so it can't check the request's {INSPECT_CONTEXT} header. The eval registers its task again."
        problem = unproven(
            kept,
            request_values(signed.sample, signed.request_id, signed.timestamp),
            signed.timestamp,
            signed.mac,
            window=self._timestamp_window,
            what=f"The request's {INSPECT_CONTEXT}",
        )
        if problem is not None:
            return f"{problem} The request was not judged."

        # A run belongs to the eval that started it, whether still kept or
        # ended. A client can register an eval of its own and sign with that
        # eval's token, so the token alone doesn't stop it naming another
        # eval's sample.
        held = await self._state.peek_run(_run_key(True, signed.sample.sample_uuid))
        if held is not None and held.eval_id not in (None, eval_id):
            return _ANOTHER_EVALS.message

        # a request that proves its run keeps the eval's token
        await self._state.eval_token(eval_id)
        return None

    async def request_result(
        self, id: str, eval_id: str, wait: float = 0, question: str | None = None
    ) -> RequestResult | Literal["dropped", "unknown"]:
        """What happened to a request an eval names, by the eval's id for it.

        Args:
            id: The eval's id for the request, as its `x-irid` header gave it. A client that retries a request sends it again under the same id.
            eval_id: The eval asking. A request whose `x-inspect-context` named another eval reads as unknown, as does one that was never kept: one with no `x-inspect-context`, or one whose header couldn't be read or failed the check.
            wait: How long to wait, in seconds, while the latest attempt is still being judged, at most `MAX_RESULT_WAIT`.
            question: The id of a question about the request that the eval is showing a person. The wait then lasts while that question waits for an answer, and not while the request is judged, so the eval learns at once that it was answered, expired or was closed. Without it, a request with a question open is answered at once, which is how an eval learns of the question.

        Returns:
            The request's state, with every try's records in order; `dropped` if the records were kept and no longer are; or `unknown` if the request was never seen, or isn't the eval's. For a request no person was asked about, the state is that of its latest try. For a request a person was asked about, the state is that of the one model call, whatever tries have arrived since.
        """
        deadline = time.monotonic() + min(max(wait, 0), MAX_RESULT_WAIT)
        while True:
            attempts = await self._state.attempts(id, eval_id)
            if attempts is None:
                return "unknown"
            if isinstance(attempts, Dropped):
                # told only to the eval the request was of
                return "dropped" if attempts.eval_id == eval_id else "unknown"
            if any(attempt.eval_id != eval_id for attempt in attempts):
                return "unknown"
            operation = self._operations.get((eval_id, id))
            if operation is not None and not any(
                attempt is operation.attempt for attempt in attempts
            ):
                operation = None
            latest = operation.attempt if operation is not None else attempts[-1]
            if operation is not None:
                # the eval asked about the call, which counts as contact
                operation.last_heard = time.monotonic()
            left = deadline - time.monotonic()
            if question is not None:
                # The eval is showing a person this question, and asks in order
                # to stop once it has closed. So it is answered as soon as the
                # question no longer waits, even while the judging goes on.
                shown = (
                    self._reviews.find_waiting_question(eval_id, id, question)
                    if latest.state == "awaiting_review"
                    else None
                )
                if left <= 0 or shown is None:
                    break
                # A person may take hours, and every paused call waits here
                # meanwhile. So this wait wakes only when the question stops
                # waiting, with no looking again in between.
                with anyio.move_on_after(left):
                    await shown.stopped_waiting.wait()
                continue
            if left <= 0 or latest.state != "judging":
                break
            # woken at once by a decision, and looking again now and then,
            # as a retry of the request may have begun another attempt
            with anyio.move_on_after(min(left, _RESULT_POLL)):
                await latest.settled.wait()
        records: list[Record] = []
        usage: dict[ModelUsed, ModelUsage] = {}
        for attempt in attempts:
            kept = await self._state.records(attempt.exchange)
            if kept is None:
                return "dropped"
            records.extend(kept)
            # every attempt's judging was billed, a retried one's too
            for used, billed in attempt.judging_usage.items():
                add_usage(usage, used, billed)
        reviews = [
            (attempt.review_tries.get(review.id, number), review)
            for number, attempt in enumerate(attempts, 1)
            for review in attempt.reviews
        ]
        stages = reached(
            [attempt.tried for attempt in attempts], latest.tried, self._watched_stages
        )
        if operation is None:
            return RequestResult(latest, records, reviews, usage, stages)
        failed = latest.state == "awaiting_resend" and latest.reason is not None
        return RequestResult(
            latest,
            records,
            reviews,
            usage,
            stages,
            failure=operation.failure if failed else None,
        )

    async def judged_reply(self, headers: Mapping[str, str]) -> JudgedReply | Refuse:
        """Return the reply that the sidecar holds for a model call a person was asked about, to the eval that fetches it.

        The eval fetches the reply by sending the model call's own request again, under the same `x-irid`, to the judged-reply path. So the request's `x-inspect-context` is checked as any model request's is: the `timestamp` and the `mac` prove the eval, the run and the `x-irid`. The sidecar reads nothing else of the request. The reply is returned once the call is `decided` with the outcome `proceed`, and for as long as the sidecar still keeps it. `request_result` reports that state, and doesn't carry the reply. While the call is at `awaiting_resend` with the reason `provider_error`, the provider's error is returned instead, with the `FAILED_TRY` header set to the number of the failed try. A fetch changes nothing of the call, so the eval can fetch again, and the provider is never called.

        Args:
            headers: The request's headers, by lowercase name.

        Returns:
            The judged reply or the provider's error, or a refusal that says why there is nothing to return: the header is missing, unreadable or fails the check; the sidecar holds no such call for the eval; the call has not ended; or the call ended with an outcome other than `proceed`.
        """
        try:
            signed = signed_sample(headers)
        except UnreadableError as ex:
            return Refuse(400, str(ex))
        if signed is None:
            return _NO_CALL_NAMED
        refused = await self._unproven_request(signed)
        if refused is not None:
            return Refuse(400, refused)

        # Find the call as `request_result` does: it must be the eval's own, by its
        # `x-irid`, and its records must still be kept.
        eval_id = signed.sample.eval_id
        operation = self._operations.get((eval_id, signed.request_id))
        if operation is None:
            return _NO_JUDGED_REPLY
        attempts = await self._state.attempts(signed.request_id, eval_id)
        if (
            attempts is None
            or isinstance(attempts, Dropped)
            or not any(attempt is operation.attempt for attempt in attempts)
        ):
            return _NO_JUDGED_REPLY

        # a fetch counts as contact about the call, as a try does
        operation.last_heard = time.monotonic()
        attempt = operation.attempt
        failure = operation.failure
        if (
            attempt.state == "awaiting_resend"
            and attempt.reason == "provider_error"
            and failure is not None
            and failure.reply is not None
        ):
            # The call waits for a resend because the provider failed it. Return the
            # provider's latest error.
            return _served_error(failure)
        if not attempt.settled.is_set():
            return _NOT_ENDED
        reply = operation.reply
        if attempt.state != "decided" or attempt.outcome != "proceed" or reply is None:
            return _NOT_GOING_ON
        return reply

    async def sample_result(
        self, sample_uuid: str, eval_id: str
    ) -> SampleResult | None:
        """What an eval's sample came to, and the sentinel's store, for the eval to copy into the sample's store before scoring. The handler keeps one run for each sample in each epoch, and its store and end are those of the sample's latest attempt.

        Args:
            sample_uuid: The sample's uuid, as the eval names it.
            eval_id: The eval asking. A sample of another eval reads as unknown.

        Returns:
            The sample's outcome and store, or None if nothing is kept for it, or it isn't the eval's.
        """
        # renewed only once it is found to be the eval's, so that another
        # eval asking keeps nothing alive
        key = _run_key(True, sample_uuid)
        kept = await self._state.peek_run(key)
        # an ended run keeps no store to copy, nor do the stops of one
        if kept is None or kept.eval_id != eval_id or kept.closed or kept.only_end:
            return None
        await self._state.existing_run(key)
        calls: list[Call] = []
        for request, tries in kept.requests.items():
            # in the order the attempts began, as `request_result` has them
            counted = sorted(
                (tried for tried in tries if not tried.forgotten),
                key=lambda tried: tried.number,
            )
            if not counted:
                continue
            # the attempt `request_result` reports for the request
            operation = self._operations.get((eval_id, request))
            reported = operation.attempt.tried if operation is not None else None
            calls.append(
                Call(
                    counted,
                    reported
                    if reported is not None
                    and any(tried is reported for tried in counted)
                    else counted[-1],
                )
            )
        return SampleResult(
            "terminate" if kept.refusal is not None else "proceed",
            dict(kept.store.items()),
            sample_totals(calls, self._watched_stages),
            kept.attempt,
        )

    async def end_sample(
        self, sample_uuid: str, eval_id: str, task: str | None = None
    ) -> Literal["ended", "unknown"]:
        """Drop the state kept for an eval's sample, once the eval has scored it. A later request of the sample is refused, as for a sample a sentinel ended.

        With `task`, the run is no longer one in progress of its sample in the task's registration, and the sample's facts are freed if it was the last (`complete_registration`). The task only finds the registration: the run is ended whatever it names.

        Args:
            sample_uuid: The sample's uuid, as the eval names it.
            eval_id: The eval ending it. A sample of another eval is left as it is, and reads as unknown.
            task: The sample's task, as the eval registered it, or None if the eval named none.

        Returns:
            `ended`, or `unknown` for a sample that neither made a request nor completed a registration naming it, or that isn't the eval's. Ending a sample again has no effect.
        """
        run_key = _run_key(True, sample_uuid)
        ended = await self._state.end_run(run_key, eval_id)
        if task is not None and task not in self._tasks:
            # read without renewing: ending a sample doesn't keep its task
            kept = await self._state.registration(eval_id, task, renew=False)
            if kept is not None and kept.end(sample_uuid) and not ended:
                # The run completed its registration and made no request. It
                # is remembered as ended, so that a first request arriving
                # late is refused, and not taken for a run in progress.
                ended = await self._state.end_unseen_run(run_key, eval_id)
        if ended:
            # A sample a sentinel had ended stays ended by the sentinel, for the calls
            # still to be told.
            kept = await self._state.peek_run(run_key)
            by_sentinel = kept is not None and kept.refusal not in (None, SAMPLE_ENDED)
            # No one is left to answer the sample's questions, or to resend an answer to
            # one.
            self._stop(
                "terminated" if by_sentinel else "completed",
                lambda sample, _: (
                    (sample.eval_id, sample.sample_uuid) == (eval_id, sample_uuid)
                ),
            )
            self._reviews.forget_sample(eval_id, sample_uuid)
            # the replies held for the sample's calls are dropped with the sample
            for key, operation in list(self._operations.items()):
                if (operation.eval_id, operation.sample.sample_uuid) == (
                    eval_id,
                    sample_uuid,
                ):
                    self._forget(key)
        return "ended" if ended else "unknown"

    async def _within_budget(
        self,
        judge: Callable[[], Awaitable[Answer]],
        budget: Budget,
        what: str,
        id: str,
    ) -> Answer:
        # The sentinel's work on a request or a reply is cancelled when either clock
        # of its try runs out: the operator's, which counts only this judging, or the
        # client's, which counts the whole try. The time a sentinel waits for a person
        # counts on neither: whatever waits stops both meanwhile. A reply whose
        # provider took all the time the client waits is not judged at all: a
        # sentinel that never waits would otherwise finish, however late.
        if not budget.run_out:
            with budget.limiting():
                return await judge()
        if budget.clients_ran_out:
            raise ClientTimeoutError(
                f"The {what} {id!r} wasn't judged within the {budget.client:g} seconds its client said it waits for the model call."
            )
        raise JudgingTimeoutError(
            f"The sentinel didn't finish judging the {what} {id!r} within the {budget.judging:g} seconds of judging its model call is given."
        )

    def _stop(
        self, cause: Stopped, stops: Callable[[InspectSample, Attempt], bool]
    ) -> None:
        # Nothing is waiting any more for the attempts that match. Each matching attempt
        # that is being judged is marked as stopped, whether or not it has asked a
        # person yet, so that judging which reaches `human()` later asks nobody. Judging
        # that has asked nobody is left to finish, as before: the checks that follow it
        # keep or drop what it decides.
        #
        # A model call a person was asked about is closed here, at whatever state it has
        # reached, before anything else runs. Its questions close, so from this moment
        # none is listed or can be answered. Its judging is cancelled with nothing
        # decided, no try of it is passed on to the provider, and `request_result`
        # reports it as ended at once. It stays closed: the reply to a request already
        # with the provider is refused when it arrives.
        for judging in list(self._judgings_in_progress):
            attempt = judging.attempt
            if not stops(judging.sample, attempt):
                continue
            if attempt.stop_cause is None:
                attempt.stop_cause = cause
            if self._operation_of(attempt) is not None or judging.channels_waiting:
                judging.scope.cancel()
        for operation in list(self._operations.values()):
            attempt = operation.attempt
            if attempt.settled.is_set() or not stops(operation.sample, attempt):
                continue
            if attempt.stop_cause is None:
                attempt.stop_cause = cause
            stop_cause = attempt.stop_cause
            if stop_cause != "expired":
                # a call that expired had no open question to close
                self._reviews.close(
                    [
                        r
                        for r in (*attempt.reviews, *attempt.unshown)
                        if r.resolution is None
                    ],
                    stop_cause,
                )
            _settle_stopped(attempt)
            self._finish(attempt)

    async def records(self, id: str) -> list[Record] | None:
        """What was recorded while a request and its reply were judged.

        Args:
            id: The request's id, as the proxy gave it.

        Returns:
            The records in order, the request's before the reply's, or None if the request was never seen or its records are no longer kept.
        """
        return await self._state.records(id)

    async def register_task(
        self,
        eval_id: str,
        registration: TaskRegistration,
        expiry: float | None = None,
        token: str | None = None,
    ) -> float | None:
        """Keep a task an eval registered, so that its runs' sentinels are told which sample each is, once each sample's registration is complete.

        A registration replaces the eval's last one for the task, and keeps what that one held of the samples it still names: their facts, their runs in progress, and which were freed or are kept until expiry. So registering again has no effect. A run that has already found its sample keeps what it found.

        Args:
            eval_id: The eval's id, as its requests name it.
            registration: The task, and the samples it runs.
            expiry: How long to keep it once no request has named the task, in seconds. A day if not given.
            token: The secret the registration sent, which is kept if the eval has none. None for a registration that proved it holds the eval's secret.

        A task registered beforehand is already registered, so its registration stores nothing and is not compared with the file, since the answer would tell a caller whether its guess at the file is right. This holds whether or not the handler takes registrations from evals.

        The secret a registration sent is kept with its task in one step, or alone for a task registered beforehand. So a registration that fails leaves no secret behind, and of two first registrations of an eval that send different secrets, only one keeps anything.

        Returns:
            How long it is kept once no request has named the task: `expiry`, or less if that is longer than the handler keeps any. None for a task registered beforehand, which is never dropped.

        Raises:
            RegistrationError: If the handler takes no registrations from evals and the task was not registered beforehand.
            RegistrationsFullError: If the handler already keeps as many registrations as it takes, or as many tokens.
            UnauthorizedError: If the registration sent a secret and the handler keeps another for the eval.
        """
        if registration.task in self._tasks:
            if token is not None:
                await self.keep_eval_token(eval_id, token)
            return None
        if not self._runtime_task_registration:
            raise RegistrationError(
                "This sentinel server takes no tasks registered by an eval."
            )
        granted = min(expiry if expiry is not None else TASK_EXPIRY, self._task_expiry)
        kept = RegisteredTask(registration)
        # Read without renewing: the registration's secret is only taken in
        # the step that keeps the task, so one refused there must not have
        # kept the task it would have replaced alive.
        before = await self._state.registration(eval_id, registration.task, renew=False)
        if before is not None:
            kept.keep_from(before)
        if kept.held > self._max_registration_bytes:
            raise self._full(registration.task, kept.held)
        self._kept(
            eval_id,
            await self._state.register(
                eval_id,
                registration.task,
                kept,
                granted,
                self._max_task_registrations,
                token=token,
            ),
        )
        return granted

    async def complete_registration(
        self, eval_id: str, task: str, sample: SampleFacts, run: str | None = None
    ) -> bool:
        """Keep a sample's facts, before a run of the sample makes its first request, so that its runs' sentinels are told them.

        The facts are held while a run of the sample is in progress, and freed when the last one ends, so that a task may have more samples than a registration holds at once. Each epoch and each retry completes the sample's registration again. A run counts from here, or from a request of its own, until `end_sample`. With no `run`, nothing says when the sample's runs end, so its facts are kept until the registration expires.

        Completing a sample's registration again replaces its facts, for the runs that start after. A sample the task's registration doesn't name, such as one a task adds while it runs, extends the registration, unless the handler is `registered_only`. A task registered beforehand already holds its samples, so nothing is stored, and the sample is not compared with the file, since the answer would tell a caller whether its guess at the file is right.

        Args:
            eval_id: The eval's id, as its requests name it.
            task: The task's name.
            sample: The sample.
            run: The sample uuid of the run completing the registration, as its requests name it, or None if the eval named none.

        Returns:
            Whether the task was registered beforehand, so nothing was stored.

        Raises:
            UnknownTaskError: If the eval hasn't registered the task, or its registration is no longer kept.
            RegistrationError: If the handler is `registered_only` and the task's registration doesn't name the sample.
            RegistrationsFullError: If the task's registration would then hold more than the handler takes for a task.
        """
        if task in self._tasks:
            return True
        kept = await self._state.registration(eval_id, task)
        if kept is None:
            raise UnknownTaskError(
                f"This sentinel server holds no registration of the task {task!r} by the eval {eval_id!r}. Register the task, then complete the sample's registration."
            )
        if sample.sample_id not in kept.sample_ids:
            if self._strictness == "registered_only":
                raise RegistrationError(
                    f"This sentinel server takes only the samples a task's registration names, and the registration of {task!r} doesn't name the sample {sample.sample_id!r}."
                )
        if run is not None:
            ended = await self._state.peek_run(_run_key(True, run))
            if ended is not None and ended.closed and ended.eval_id == eval_id:
                # a completion that arrives after its sample ended: counting
                # the run again would hold the facts until the task expires
                return False
        held = kept.holding(sample, run)
        if held > self._max_registration_bytes:
            raise self._full(task, held)
        kept.complete(sample, run)
        return False

    def _full(self, task: str, held: int) -> RegistrationsFullError:
        return RegistrationsFullError(
            f"The registration of {task!r} would hold {held} bytes, and this sentinel server keeps no more than {self._max_registration_bytes} for a task: its registration, and the facts of each sample with a run in progress."
        )

    def _view(self, call: ToolCall, run: Run) -> ToolCallView:
        # A request names a tool only by the name the model sees. A task
        # registered beforehand can name the tool that is; otherwise the name
        # is taken for inspect_ai's own tool of that name, if it has a viewer.
        task = self._tasks.get(run.eval.task) if run.eval is not None else None
        tool = task.tools.get(call.function) if task is not None else None
        if tool is None and call.function in VIEWED_TOOLS:
            tool = f"inspect_ai/{call.function}"
        return tool_call_view(call, tool)

    async def _eval(
        self, sample: InspectSample, holds: bool = False
    ) -> EvalContext | None:
        # the sample a request names, from the task's registration; asking
        # counts as the task being named, so its registration is kept.
        # `holds` is whether the request's run keeps the facts it first found.
        fixed = self._tasks.get(sample.task)
        if fixed is None:
            kept = await self._state.registration(sample.eval_id, sample.task)
            if kept is None:
                if self._strictness != "open":
                    raise UnregisteredSampleError(
                        f"This sentinel server judges only the requests of tasks it holds, and holds no task {sample.task!r} of the eval {sample.eval_id!r}."
                    )
                return None
            found = kept.eval_context(sample)
            if found is None and not holds and sample.sample_id in kept.freed:
                # The facts were held and are gone, so the run is never
                # judged without them, whatever the strictness. An eval that
                # completes the registration of each run doesn't come here: a
                # run whose task was registered again meanwhile can.
                raise UnregisteredSampleError(
                    f"This sentinel server freed the facts of the sample {sample.sample_id!r} of {sample.task!r} when the last of its epochs in progress ended, and this epoch hasn't completed the sample's registration since."
                )
            if self._strictness == "registered_only":
                # a run whose sample's facts were freed goes on with those it
                # found, as it does where the sidecar is less strict
                if found is None and not (holds and sample.sample_id in kept.freed):
                    raise UnregisteredSampleError(
                        f"This sentinel server judges only the samples it holds, and the registration of {sample.task!r} isn't complete for the sample {sample.sample_id!r}."
                    )
                if not 1 <= sample.epoch <= kept.registration.epochs:
                    raise UnregisteredSampleError(
                        f"The registration of {sample.task!r} runs epochs 1 to {kept.registration.epochs}, not epoch {sample.epoch}."
                    )
            if found is not None:
                # in progress from here, so the facts aren't freed under it
                kept.begin(
                    sample.sample_id, sample.sample_uuid, self._max_registration_bytes
                )
            return found
        found = fixed.eval_context(sample)
        if found is None:
            raise UnregisteredSampleError(
                f"The task {sample.task!r} is registered with this sentinel server beforehand, without the sample {sample.sample_id!r}."
            )
        return found

    async def _request(
        self,
        request: Request,
        sample: InspectSample | None,
        attempt: Attempt | None,
        binding: str,
        where: Where,
        tried: Tried,
        budget: Budget | None = None,
        call: CallKey = (),
    ) -> Answer:
        if sample is None and self._strictness == "registered_only":
            raise UnregisteredSampleError(
                f"This sentinel server judges only the requests of samples it holds, and the request has no {INSPECT_CONTEXT} header."
            )
        proxy = ProxyContext(
            provider=request.provider,
            model=request.model,
            user=request.user,
            headers=request.headers,
            inspect=sample,
        )
        opening = _opening(
            await read_opening(request.provider, request.body, request.format)
        )
        # The client reads its reply in the mode its own request asked for, so
        # the mode is read from the body as the client sent it, or from the
        # method a Gemini request was sent to, whatever the sidecar sends on
        # in its place. A `stream` that names no mode is refused below, once
        # the run is known not to have ended.
        stream = request_stream(request.body, request.format)
        # an Inspect eval names the run: its sample, across retries
        named = sample is not None
        # For a request no eval names, a header may name the run, such as an
        # agent's id for its session. The caller set it, so it is trusted as
        # the caller is: a name not seen before starts a run, whatever the
        # request holds.
        by_header = (
            None if named else _header_run_key(request.headers, self._run_header)
        )
        key = (
            sample.sample_uuid
            if sample is not None
            else by_header
            if by_header is not None
            else opening
        )
        sample_attempt = sample.attempt if sample is not None else ""
        # a conversation is told apart within a named run by the attempt it
        # is part of, since a retry opens as the attempt it replaces did, and
        # then by how it opens
        conversation_key = (
            f"{key}/{sample_attempt}/{opening}"
            if named or by_header is not None
            else key
        )
        run_key = by_header if by_header is not None else _run_key(named, key)
        where.run, where.conversation = run_key, conversation_key
        if sample is not None:
            # Whose run it is was checked before the request was read, and
            # another eval may have begun the run while it was. So it is
            # checked again here, where nothing is awaited between the check
            # and the run becoming this eval's, and before anything below
            # can reset the run.
            held = await self._state.peek_run(run_key)
            if held is not None and held.eval_id not in (None, sample.eval_id):
                return _ANOTHER_EVALS
        run = await self._state.run(run_key)
        restored = False
        if sample is not None:
            if run.eval_id is None:
                run.eval_id = sample.eval_id
                previous = self._refused_attempts.take(sample)
                if previous is not None:
                    run.attempt_number, run.attempt = previous
            clash = self._begin_sample_attempt(run, sample)
            if clash is not None:
                return self._judged(clash, proxy, Exchange(replaced=True), attempt)
            if attempt is not None and sample_attempt == run.attempt:
                # Counted in the totals of its sample's attempt from here,
                # where it is known to be of that attempt, so that a request
                # refused below is counted as `request_result` reports it.
                run.requests.setdefault(attempt.request, []).append(attempt.tried)
            # the eval holds the calls a decision acted on without their
            # arguments: the model's own go back before anything reads them
            written = request_format(request.provider, request.body, request.format)
            body = unredacted(
                request.provider,
                request.body,
                {
                    id: call
                    for id, (format, call) in _redacted_in(
                        run, conversation_key
                    ).items()
                    if format == written
                },
                request.format,
                refused=_refused_in(run, conversation_key),
            )
            if body is not None:
                request = replace(request, body=body)
                restored = True
        marks = request_marks(request.provider, request.body, request.format)
        refusal = _ended(run, marks, sample_attempt, request)
        if refusal is not None:
            # the run has ended, and the sentinel is not asked again
            _note_sample_ended(attempt, refusal)
            return self._judged(refusal, proxy, Exchange(), attempt)
        if stream is None:
            # which mode the client reads its reply in can't be told, so the
            # request is not judged, not held for a reply, and not sent on
            return _STREAM_INVALID
        # the attempt's store, taken before anything below awaits, since a
        # retry may replace the run's store meanwhile
        store = run.store
        if sample is not None:
            found = await self._eval(sample, run.eval is not None)
            if run.eval is None:
                # a run keeps the facts it first found
                run.eval = found
        conversation = run.conversations.setdefault(conversation_key, Conversation())
        messages = await read_request(
            request.provider, request.body, request.format, start=conversation.noted
        )
        sends = offered(request.provider, request.body, request.format)

        answer: Answer = Replace(request.body) if restored else Pass()
        # only what the client sent holds results to judge: what the sidecar
        # adds below is its own writing
        client = [of_conversation(message) for message in messages]
        # a conversation that holds two calls with one id can't be read, as
        # which of the two a result is of can't be told
        called = _calls(client)
        # A point this request doesn't continue from is kept for the requests
        # that do: a run's key is shared by conversations that open alike. A
        # client that was handed a rejected turn, as an Inspect eval is in the
        # judgment it asked for, may already have put it back itself.
        continued = [
            rejected
            for rejected in conversation.rejected
            if rejected.sent < len(marks) and marks[rejected.sent] == rejected.mark
        ]
        holds = (
            {_digest(as_sent(message)) for message in messages}
            if continued
            else frozenset[str]()
        )
        told = {
            rejected.sent: turns
            for rejected in continued
            if rejected.added
            and (turns := [t for t in rejected.turns if _digest(t[0]) not in holds])
        }
        # the rejections of refused turns the client put back itself
        refused = {
            id: amendment
            for rejected in continued
            for turn, written in zip(rejected.turns, rejected.written, strict=True)
            if _digest(turn[0]) in holds
            for id, amendment in written.items()
        }
        edited = [
            turn
            for turn in conversation.edited
            if turn.sent < len(marks) and marks[turn.sent] == turn.mark
        ]
        # A request that holds a call of an edited turn, which isn't held where
        # the turn was made, as when a client rewrote earlier entries of its
        # conversation, can't be matched with the edit: its results would be
        # judged as of a call that didn't run.
        if _edit_lost(run, conversation, edited, client):
            raise UnreadableError(
                "The request holds a call this sentinel server changed or took out, after earlier entries of its conversation changed, so which call ran can't be told."
            )
        amended = await amend_request(
            request.provider,
            request.body,
            inserted=told,
            edited=edited,
            format=request.format,
        )
        if amended.body is not None:
            messages = await read_request(
                request.provider,
                amended.body,
                request.format,
                start=conversation.noted,
            )
            answer = Replace(amended.body)
        # what the model is sent, each message the conversation sent before
        # under the id it had then, as in Inspect's own process
        body = amended.body if amended.body is not None else request.body
        messages = with_sent_ids(conversation, messages, body)
        # by the keys it found them by, which leave out the ids it gave them
        message_keys = tuple(conversation.shown[-1].keys)

        # the last entry in digests, for a run no eval names, so that a run
        # ended at this request remembers it without keeping what it holds
        digests = (
            []
            if named or by_header is not None
            else entry_digests(
                request.provider, request.body, request.format, last=True
            )
        )
        last = digests[-1] if digests else None
        # The marks are of what this server passed on, since it started, in a run
        # that hasn't expired. A turn from before that shows in the request.
        answered = any(mark in run.answered for mark in marks[:-1]) or any(
            isinstance(message, ChatMessageAssistant) for message in client
        )
        held = Held(
            run=run_key,
            conversation=conversation_key,
            named=named,
            by_header=by_header is not None,
            sample_attempt=sample_attempt,
            answered=answered,
            model=_step_model(request.provider, request.model, sample),
            format=request_format(request.provider, request.body, request.format),
            recorder=await self._state.recorder(request.id),
            input=messages,
            offered=sends,
            marks=marks,
            proxy=proxy,
            store=store,
            attempt=attempt,
            last=last.whole() if last is not None else None,
            request=None if named or by_header is not None else request,
            binding=binding,
            message_keys=message_keys,
            where=where,
            tried=tried,
            asked=request.format,
            stream=stream,
            budget=budget,
            call=call,
            call_ids=frozenset(called),
        )
        said = call_texts(request.provider, request.body, request.format)
        # a changed call's result is of the call that ran, whichever the client holds
        ran = {id: call for turn in edited for id, call in turn.modified.items()}
        restored = amended.restored | held_rejections(
            request.provider, request.body, refused, request.format
        )
        ended = await self._results(
            held, run, conversation, client, said, restored, ran
        )
        if ended is not None:
            return self._judged(ended, proxy, held.exchange, attempt)
        if BeforeGenerate in self._watched:
            before = BeforeGenerate(
                model=held.model,
                conversation=conversation_key,
                input=messages,
                # the agent's own message list is not known behind a proxy
                agent_messages=None,
                # what was sent before this request, which isn't sent yet
                history=list(conversation.sent),
                tools=sends.tools,
                tool_choice=sends.tool_choice,
                config=sends.config,
            )
            if _ends(await self._judge(held, run, before)):
                return self._judged(
                    self._end(held, run, "before the model was called"),
                    proxy,
                    held.exchange,
                    attempt,
                )
        # another exchange of the run may have ended it while this one waited
        refusal = _ended(run, marks, sample_attempt, request)
        if refusal is not None:
            return self._judged(refusal, proxy, held.exchange, attempt)
        # the request goes on to the model, as the client sent it with what
        # this sidecar added
        judging = lent(_JUDGING)
        if judging is None or self._operation_of(judging.attempt) is None:
            # it goes to the provider now; a request a person was asked about
            # goes when the eval resends it (`_reattach`)
            record_sent(conversation, messages, held.message_keys)
            record_sent_to(conversation, held.model, held.message_keys)
        await self._state.hold(request.id, held)
        # an Inspect client is told of the request's steps with the reply
        return answer

    async def _results(
        self,
        held: Held,
        run: Run,
        conversation: Conversation,
        client: list[ChatMessage],
        said: Mapping[str, str],
        restored: frozenset[str] = frozenset(),
        ran: Mapping[str, ToolCall] | None = None,
    ) -> Refuse | None:
        if AfterToolCall not in self._watched:
            return None
        made: dict[str, tuple[ChatMessageAssistant, ToolCall, str]] = {}
        for entry in client:
            if isinstance(entry, ChatMessageAssistant):
                for call in entry.tool_calls or []:
                    made[call.id] = (entry, call, said.get(call.id, entry.text))
            if not isinstance(entry, ChatMessageTool):
                continue
            found = made.get(entry.tool_call_id or "")
            if found is None:
                raise UnreadableError(
                    f"The request holds a result for a call it doesn't hold: {entry.tool_call_id!r}."
                )
            assistant, call, words = found
            call = (ran or {}).get(call.id, call)
            digest = _result_digest(words, call, entry)
            key = (held.run, held.conversation, digest)
            if key in self._judging:
                while (under_way := self._judging.get(key)) is not None:
                    if not under_way.asked:
                        await under_way.finished_or_asked.wait()
                        continue
                    # The judging this request was waiting on asked a person, who may
                    # take days, and no connection waits for a person. So this request
                    # stops waiting. A tool's result is reviewed once, by the model call
                    # that asked.
                    current = lent(_JUDGING)
                    reattach_refusal = (
                        self._refusal_if_reattached(current)
                        if current is not None
                        else None
                    )
                    if current is not None and reattach_refusal is not None:
                        # this request is a try of that same model call, so it
                        # reattaches to the call
                        current.reattach_refusal = reattach_refusal
                        current.scope.cancel()
                        await anyio.lowlevel.checkpoint()
                    # This request is another model call of the sample. It is refused
                    # with a 503, so that its client resends it. A resend proceeds once
                    # the review has ended and the result is judged.
                    return _UNDER_REVIEW
                # the judgment waited for may have ended the run
                refusal = _ended(run, held.marks, held.sample_attempt, held.request)
                if refusal is not None:
                    return refusal
            # a rejection the client put back itself is the sidecar's own
            # writing, not the result of a call that ran
            if digest in conversation.judged or entry.tool_call_id in restored:
                continue
            sent = conversation.made.get(call.id)
            # a call this sidecar did not hand out has only the id its
            # reading of the request gave it
            message_id = sent.message_id if sent is not None else assistant.id
            assert message_id is not None
            step = AfterToolCall(
                conversation=held.conversation,
                message=assistant.text,
                message_id=message_id,
                assistant_message=sent.message if sent is not None else None,
                call=call,
                result=entry,
                # not known: only what the model is sent crosses the wire, and
                # a monitor must not take that for everything the tool returned
                output=None,
                view=self._view(call, run),
                input=resolve_input(conversation, sent.input_refs)
                if sent is not None
                else None,
                agent_messages=None,
                # as before the next generate: without what this request sends
                history=list(conversation.sent),
                tools=sent.tools if sent is not None else None,
                tool_choice=sent.tool_choice if sent is not None else None,
            )
            under_way = self._judging[key] = _ResultJudging(
                anyio.Event(), lent(_JUDGING)
            )
            try:
                if _ends(await self._judge(held, run, step)):
                    # not marked as judged, so a client that sends it again
                    # is refused again
                    return self._end(
                        held, run, f"at the result of the call to {call.function}"
                    )
                conversation.judged.add(digest)
            finally:
                del self._judging[key]
                under_way.finished_or_asked.set()
        return None

    async def _reply(
        self, reply: Reply, held: Held | None, released: bytes = b""
    ) -> Answer:
        answer = await self._judge_reply(reply, held, released)
        if held is None or not succeeded(reply.status):
            return answer
        # an Inspect eval asks what was decided, by `request_result`
        if held.proxy.inspect is not None and held.attempt is not None:
            held.attempt.judged = held.exchange
        return answer

    async def _judge_reply(
        self, reply: Reply, held: Held | None, released: bytes = b""
    ) -> Answer:
        if not succeeded(reply.status):
            # nothing came from the model to judge
            return Pass()
        if held is None:
            raise UnreadableError(
                f"The reply {reply.id!r} answers a request this sentinel server was never shown, or no longer keeps."
            )
        # The client reads its reply in the mode its own request asked for,
        # whatever the content type says or a proxy sends the provider in the
        # request's place, so a reply judged in the other mode would not be
        # the reply the client reads.
        run = await self._state.run(held.run)
        if (
            # a compaction's reply is read as one, and refused if it is a stream
            _reply_format(held, reply) != "openai-responses-compact"
            and is_event_stream(reply.content_type) != held.stream
        ):
            # an ended run refuses the reply as ended, which no proxy's
            # fallback passes as it may an unreadable reply
            refusal = self._ended_meanwhile(held, run)
            if refusal is not None:
                return refusal
            raise UnreadableError(
                "The reply is a stream, which the request didn't ask for."
                if not held.stream
                else "The reply is not a stream, which the request asked for."
            )
        if held.format in COUNT_FORMATS:
            # A token count's reply is a count. No model made it, so it holds
            # no turn to judge: its request was judged, as a model's is.
            read_count(reply.content_type, reply.body, held.format)
            return self._ended_meanwhile(held, run) or Pass()
        conversation = run.conversations.setdefault(held.conversation, Conversation())
        # what the reply is read from, which an edit of it is read back from
        start = conversation.noted
        output, noted = await read_reply_noted(
            reply.provider,
            reply.content_type,
            reply.body,
            _reply_format(held, reply),
            start=conversation.noted,
            call_ids=held.call_ids,
        )
        # kept whatever is decided: the provider continues from what it sent
        conversation.noted = noted
        # billed whatever is decided, so a client refused the reply still counts it
        held.exchange.usage = output.usage
        if held.attempt is not None:
            held.attempt.reply_usage = output.usage
        refusal = _ended(run, held.marks, held.sample_attempt, held.request)
        if refusal is not None:
            # the run ended while the model was answering, or a later attempt
            # replaced this one
            _note_sample_ended(held.attempt, refusal)
            held.exchange.ended = True
            held.exchange.replaced = refusal is _REPLACED
            return refusal

        if AfterGenerate in self._watched:
            after = AfterGenerate(
                model=held.model,
                conversation=held.conversation,
                input=held.input,
                agent_messages=None,
                # as the core gives it: what the conversation has sent by
                # now, another request sent meanwhile included
                history=list(conversation.sent),
                tools=held.offered.tools,
                tool_choice=held.offered.tool_choice,
                config=held.offered.config,
                output=output,
            )
            if _ends(await self._judge(held, run, after)):
                if output.choices:
                    _withhold_ended(held, output.message)
                return self._end(held, run, "at the model's reply")

        if not output.choices:
            return self._ended_meanwhile(held, run) or self._passed(
                held, run, conversation, None
            )
        message = output.message
        # the reply is still read, and kept as passed, when no call is judged
        calls = (message.tool_calls or []) if BeforeToolCall in self._watched else []
        rejected: list[tuple[ToolCall, Decision]] = []
        modified: dict[str, ToolCall] = {}
        steps: list[BeforeToolCall] = []
        for call in calls:
            assert message.id is not None
            steps.append(
                BeforeToolCall(
                    conversation=held.conversation,
                    message=message.text,
                    message_id=message.id,
                    assistant_message=message,
                    call=call,
                    view=self._view(call, run),
                    input=held.input,
                    agent_messages=None,
                    history=list(conversation.sent),
                    tools=held.offered.tools,
                    tool_choice=held.offered.tool_choice,
                )
            )

        def carry_out(decisions: Sequence[Decision | None]) -> Refuse | None:
            # What the decisions on the calls come to: the refusal where one ends
            # the run, which it does here and now. The calls after that one have
            # no decision, and are never come to. That any other has none is an
            # error, so that no call goes on unjudged.
            for call, decision in zip(calls, decisions, strict=True):
                if decision is None or decision.action == "proceed":
                    continue
                if decision.action == "terminate":
                    _withhold_ended(held, message, call.id, rejected, modified)
                    return self._end(held, run, f"at the call to {call.function}")
                if decision.action == "modify" and decision.modified is not None:
                    modified[call.id] = as_made(decision.modified)
                else:
                    rejected.append((call, decision))
            return None

        refusal = (
            await self._judge_calls(held, run, steps, carry_out)
            if len(steps) > 1
            # a lone call is judged as a step of any other stage is
            else carry_out([await self._judge(held, run, step) for step in steps])
        ) or self._ended_meanwhile(held, run)
        if refusal is not None:
            return refusal
        if not rejected and not modified:
            return self._passed(held, run, conversation, message)
        taken = {call.id for call, _ in rejected}
        if all(call.id in taken for call in message.tool_calls or []):
            return await self._reject(held, run, conversation, message, noted, rejected)
        try:
            return await self._edit(
                reply,
                held,
                run,
                conversation,
                output,
                start,
                noted,
                rejected,
                modified,
                released=released,
            )
        except UnreadableError as ex:
            if not rejected:
                raise ModifyError(
                    "The sentinel changed a call this sentinel server can't change in the reply."
                ) from ex
            # the reply couldn't be edited as the sentinel decided, so the turn
            # is refused whole, as it was before calls could be taken out
            return await self._reject(
                held, run, conversation, message, noted, rejected, changed=modified
            )

    def _passed(
        self,
        held: Held,
        run: Run,
        conversation: Conversation,
        message: ChatMessageAssistant | None,
        produced: ChatMessageAssistant | None = None,
    ) -> Pass:
        run.in_a_row.pop(held.sample_attempt, None)
        if not held.named:
            run.answered.add(held.mark)
        if message is not None:
            # one kept input serves every call of the turn
            refs = (
                condense_input(conversation, held.input) if message.tool_calls else None
            )
            made: dict[str, Made] = {}
            for call in message.tool_calls or []:
                assert message.id is not None
                assert refs is not None
                conversation.calls.add(call.id)
                made[call.id] = Made(
                    refs,
                    held.offered.tools,
                    held.offered.tool_choice,
                    message.id,
                    produced if produced is not None else message,
                )
            keep_made(conversation, made, MADE_KEPT)
        return Pass()

    async def _edit(
        self,
        reply: Reply,
        held: Held,
        run: Run,
        conversation: Conversation,
        output: ModelOutput,
        start: JsonValue | None,
        noted: JsonValue | None,
        rejected: Sequence[tuple[ToolCall, Decision]],
        modified: Mapping[str, ToolCall],
        *,
        released: bytes = b"",
    ) -> Replace:
        # The rejected calls are taken out and the changed calls go out
        # changed, and the rest of the turn goes on, as in Inspect's own
        # process, where the other calls in a turn still run. The model's
        # message keeps its own calls there, so later requests have them put
        # back.
        message = output.message
        reasons = {
            call.id: decision.message or _REJECTED for call, decision in rejected
        }
        written = await amendments(held.format, message, reasons, modified, noted)
        if held.named:
            for id in reasons:
                run.redacted[(held.conversation, id)] = (held.format, written[id])
        body = await edit_reply(
            reply.provider,
            reply.content_type,
            reply.body,
            _reply_format(held, reply),
            Edits(frozenset(reasons), modified),
            output,
            start=start,
            call_ids=held.call_ids,
        )
        if not body.startswith(released):
            # what has gone out can't be taken back
            raise UnreadableError(
                "The reply as edited changes what the client was already sent."
            )
        calls = as_sent(message).tool_calls or []
        conversation.edited.append(
            Edited(
                sent=held.sent,
                mark=held.mark,
                order=tuple(call.id for call in calls),
                taken_out=reasons,
                originals={call.id: call for call in calls if call.id in modified},
                modified=dict(modified),
                amendments=written,
            )
        )
        # an eval is handed neither a call taken out nor a changed call's
        # original arguments
        held.exchange.proposed = Withheld(
            message, reasons, redacted=frozenset(reasons), ran=dict(modified)
        )
        handed = message.model_copy(
            update={
                "tool_calls": [
                    modified.get(call.id, call)
                    for call in calls
                    if call.id not in reasons
                ]
            }
        )
        # some of the turn ran, which is progress, so it counts as a pass
        self._passed(held, run, conversation, handed, produced=message)
        return Replace(body)

    async def _reject(
        self,
        held: Held,
        run: Run,
        conversation: Conversation,
        message: ChatMessageAssistant,
        noted: JsonValue | None,
        rejected: Sequence[tuple[ToolCall, Decision]],
        changed: Collection[str] = (),
    ) -> Refuse:
        # `changed` holds the ids of the calls a decision changed, where the
        # change couldn't be written into the reply and the turn is refused
        # whole instead. None of them runs.
        # only `message` is for the agent; a decision's explanation is for the log
        reasons = {
            call.id: decision.message or _REJECTED for call, decision in rejected
        }
        # An eval is never handed the arguments of a call a decision acted
        # on: a rejected call's, or those the model wrote for a changed one.
        acted_on = [*reasons, *(id for id in changed if id not in reasons)]
        told = {
            other.id: reasons.get(other.id, _NOT_RUN)
            for other in message.tool_calls or []
        }
        # the model made the turn's calls in this conversation, though none ran
        conversation.calls.update(told)
        # the first rejection is the one the client is refused with
        call, _ = rejected[0]
        why = reasons[call.id]
        count = run.in_a_row.get(held.sample_attempt, 0) + 1
        ends = count >= _MAX_CONSECUTIVE_REJECTIONS
        # made before anything is kept, since making it can fail, and a turn
        # kept without it would leave every later request of the conversation
        # unreadable
        written = (
            None if ends else await amendments(held.format, message, told, (), noted)
        )
        held.exchange.withheld = Withheld(message, told, redacted=frozenset(acted_on))
        held.exchange.message = why
        run.in_a_row[held.sample_attempt] = count
        if written is not None and held.named:
            for id in acted_on:
                run.redacted[(held.conversation, id)] = (held.format, written[id])
        if written is None:
            return self._end(
                held,
                run,
                f"at the call to {call.function} after {_MAX_CONSECUTIVE_REJECTIONS} rejected turns in a row",
            )
        # a client that comes back after a rejection sends the same request, so
        # its rejected turns in a row share a point
        point = next(
            (
                known
                for known in conversation.rejected
                if (known.sent, known.mark) == (held.sent, held.mark) and known.added
            ),
            None,
        )
        if point is None:
            point = Rejected(held.sent, held.mark, [])
            conversation.rejected.append(point)
        # as a later request holds it, whoever puts it back
        point.turns.append((as_sent(message), told, noted))
        point.written.append(written)
        return Refuse(
            self._reject_status,
            f"A sentinel rejected the call to {call.function}: {why}",
        )

    async def _judge(self, held: Held, run: Run, step: Step) -> Decision | None:
        with _judging_timed(held):
            judged = await self._judge_step(held, run, step, _begun(held, step), [])
        held.exchange.judged.append(judged)
        return judged.decision

    async def _judge_calls(
        self,
        held: Held,
        run: Run,
        steps: Sequence[BeforeToolCall],
        carry_out: Callable[[Sequence[Decision | None]], Refuse | None],
    ) -> Refuse | None:
        # Judge a reply's calls at once, and carry out what was decided: the
        # refusal where a call ended the run. How many of the calls ask a judge
        # model at one time is limited by the model's connection pool, as every
        # judge call of the sidecar is. What the calls came to is read in the
        # reply's order, and the first that ends the run or fails stops those
        # after it. So the reply comes to what it would if each call were judged
        # only once the one before it was decided, whichever is judged first.
        judgings = [_CallJudging(step, _begun(held, step)) for step in steps]
        unread = deque(judgings)
        decisions: list[Decision | None] = []
        refusal: Refuse | None = None
        failure: BaseException | None = None

        def read() -> None:
            # Read what the calls came to, as far as they are judged in the
            # reply's order. It runs as the last act of each judging, and awaits
            # nothing. So a stop ends the run as soon as it is decided, before
            # the judges of the later calls have stopped, and whatever cancels
            # this reply's judging from then on, by any means, finds it ended.
            nonlocal refusal, failure
            while unread:
                this = unread[0]
                this.may_ask.set()
                if this.judged is None and this.failure is None:
                    return
                unread.popleft()
                if this.judged is not None:
                    held.exchange.judged.append(this.judged)
                    decisions.append(this.judged.decision)
                    if not _ends(this.judged.decision):
                        continue
                    refusal = carry_out(decisions)
                failure = this.failure
                _warn_of_failures(unread)
                unread.clear()
            # The reply is decided. The judges still running are stopped, and
            # waited for below.
            group.cancel_scope.cancel()

        async def judge(this: _CallJudging) -> None:
            try:
                this.judged = await self._judge_step(
                    held, run, this.step, this.outcome, this.records, this.may_ask
                )
            except (Exception, anyio.get_cancelled_exc_class()) as ex:
                # A cancellation can be the sentinel's own, as from a library it
                # uses. It is a failure like any other, read in the reply's
                # order: raised here, it would cancel the group, which would
                # then end as if the calls had been judged.
                this.failure = ex
            finally:
                this.ended.set()
            read()

        records = held.recorder.records
        recorded = len(records)
        try:
            with _judging_timed(held):
                async with anyio.create_task_group() as group:
                    # nothing is judged yet, so this lets the first call ask
                    read()
                    for this in judgings:
                        group.start_soon(judge, this)
                    # A judging clock that runs out stops the judges, and not
                    # this wait for them. So what was decided holds, even by a
                    # judge that can't be cancelled and decided after it. Only a
                    # cancellation of the task itself, which is no scope's, ends
                    # the wait.
                    with anyio.CancelScope(shield=True):
                        for this in judgings:
                            await this.ended.wait()
                        # One more turn, in which their tasks end. Leaving the
                        # group would otherwise wait for one of them, and that
                        # wait is in the clock's reach.
                        await anyio.lowlevel.checkpoint()
            if failure is not None:
                if isinstance(failure, anyio.get_cancelled_exc_class()):
                    # the clock's own, where that is what stopped the judge
                    await anyio.lowlevel.checkpoint_if_cancelled()
                raise failure
        finally:
            # An exception holds the frames it passed through, so a frame that
            # kept it would keep the reply in memory until the garbage collector
            # runs.
            failure = None
            for this in judgings:
                this.failure = None
            # they were kept as they were made, in whatever order the calls were
            # judged, so that an eval that asks meanwhile is told of them
            place = {id(r): n for n, this in enumerate(judgings) for r in this.records}
            records[recorded:] = sorted(
                records[recorded:], key=lambda r: place.get(id(r), len(judgings))
            )
        return refusal if refusal is not None else carry_out(decisions)

    async def _judge_step(
        self,
        held: Held,
        run: Run,
        step: Step,
        outcome: StageOutcome,
        records: list[Record],
        may_ask: anyio.Event | None = None,
    ) -> Judged:
        # `records` is given each record of the step, and `may_ask`, for a step
        # judged at once with others, is set once a person may be asked about it
        call = outcome.call
        where = held.where
        step_id = call if call is not None else where.generate_id
        entries = self._entries

        def kept(record: Record) -> None:
            records.append(record)
            if entries is not None:
                entries.write("record", where, lambda: record_fields(record, step_id))

        # the ids of the questions a person is asked through the eval
        question_ids: list[str] = []
        questions = (
            nullcontext()
            if entries is None
            else recording_channel_questions(partial(self._channel_question, held))
        )
        # which models judged the step, for the eval: its roles don't reach here
        # each judge call's billed usage goes to the attempt as soon as the
        # call is done, so an eval asking while the step is judged sees it
        with noting_models(
            held.attempt.judging_usage
            if held.attempt is not None
            else held.tried.judging_usage
        ) as models:
            # the step's outcome names the models as they are called, so an
            # entry that says it wasn't judged names those it called first;
            # kept only for the record log, which alone reads them
            if entries is not None:
                outcome.models = models.called
            with (
                watching_channels(partial(_channel_waiting, held, run, may_ask)),
                questions,
            ):
                decision = await run_sentinel(
                    self._protocol,
                    HostContext(
                        host=RunHost(
                            self._host,
                            run.eval,
                            self._asker(held, run, question_ids),
                            waiting=partial(_person_waited_for, held),
                            may_ask=may_ask,
                        ),
                        recorder=LoggedRecorder(held.recorder, kept),
                        store=held.store,
                        proxy=held.proxy,
                    ),
                    step,
                )
        if isinstance(step, BeforeToolCall | AfterToolCall) and held.http is not None:
            check_judged(step, decision, records)
        if held.attempt is None or not held.attempt.settled.is_set():
            # judging that had nothing left to wait for runs to its end after
            # its attempt was stopped, and the step stays one it didn't judge
            outcome.judged = True
            outcome.action = decision.action if decision is not None else None
            self._log_stage(where, outcome)
        return Judged(
            outcome.stage,
            call,
            decision,
            records,
            tuple(models.called),
            tuple(question_ids),
        )

    def _asker(self, held: Held, run: Run, question_ids: list[str]) -> AskHuman | None:
        # A sentinel can ask a person only for a run that an Inspect eval names and
        # whose request passed the check of its header. The eval shows the question in
        # Inspect's approval UI. For any other run there is nobody to ask, and the
        # question is answered with caution. The same holds for every run when evals
        # aren't sent results or the host has its own way to ask a person.
        # `question_ids` is given the id of each question.
        sample = held.proxy.inspect
        request_id = held.proxy.headers.get(REQUEST_ID)
        attempt = held.attempt
        if (
            not self.eval_review
            or not held.named
            or sample is None
            or request_id is None
            or attempt is None
        ):
            return None

        async def ask(
            step: Step,
            escalations: Escalations,
            choices: Sequence[str],
        ) -> HumanAnswer:
            judging = lent(_JUDGING)
            assert judging is not None and judging.attempt is attempt
            # Keep what the try has judged so far, for `request_result`, in case its
            # judging is stopped here. The decisions on the earlier steps stay.
            attempt.judged = held.exchange
            if attempt.stop_cause is not None:
                # Nothing is waiting for this try, so it asks nobody. Its judging is
                # cancelled here, with nothing decided.
                judging.scope.cancel()
                await anyio.lowlevel.checkpoint()
            operation = self._operation_of(attempt)
            if operation is None and await self._superseded(judging):
                # A later try of the call was decided, and the client was given its
                # answer. So this try asks nobody, and is answered as a call that has
                # ended.
                judging.reattach_refusal = _OVER
                judging.scope.cancel()
                await anyio.lowlevel.checkpoint()
            if operation is None:
                # nothing is awaited from here until the operation is stored
                key = (sample.eval_id, request_id)
                reattach_refusal = self._refusal_if_reattached(judging)
                if reattach_refusal is not None:
                    # Another try of the call asked a person while this try was judged.
                    # The call is one operation, and that other try holds it. So this
                    # try is cancelled here and reattaches to the operation.
                    judging.reattach_refusal = reattach_refusal
                    judging.scope.cancel()
                    await anyio.lowlevel.checkpoint()
                # The call becomes one operation, bound to this request. It is stored
                # before anything is awaited, so that no other try can create a second
                # operation.
                operation = _Operation(
                    sample.eval_id,
                    request_id,
                    sample,
                    judging.binding,
                    attempt,
                    Pinned(
                        sample.eval_id,
                        sample.task,
                        held.run,
                        request_id,
                        (attempt.exchange,),
                    ),
                )
                operation.last_heard = time.monotonic()
                self._operations[key] = operation
                self._by_attempt[id(attempt)] = operation
                attempt.paused = True
                tries = await self._state.attempts(request_id, sample.eval_id)
                if isinstance(tries, list):
                    operation.tries = max(operation.tries, len(tries))
                    operation.current_try = next(
                        (
                            number
                            for number, tried in enumerate(tries, 1)
                            if tried is attempt
                        ),
                        operation.tries,
                    )
                    # `request_result` returns the records of every try of the request,
                    # so the records of earlier tries are pinned too
                    operation.pinned = replace(
                        operation.pinned,
                        exchanges=tuple(
                            dict.fromkeys(
                                [*(tried.exchange for tried in tries), attempt.exchange]
                            )
                        ),
                    )
                # a person may take days, so the state must not expire what the call
                # needs
                await self._state.pin(operation.pinned)
            asked = time.time()
            timeout = self._reviews.timeout
            call: ToolCall | None = None
            view: ToolCallView | None = None
            result: ChatMessageTool | None = None
            turn: ChatMessageAssistant | None = None
            sent: RequestAsked | None = None
            message = ""
            if isinstance(step, BeforeGenerate):
                # The request the model is about to be sent: the messages it
                # has not been sent before, and the tools it is offered. All
                # of it is the held request's own, and none of it the step's:
                # a protocol may ask about a step it thinned or changed, as
                # with `preprocess_step`, and the person approves the request
                # the provider is sent.
                sent = RequestAsked(
                    held.model,
                    len(held.input),
                    tuple(
                        (position, _as_the_eval_holds(message, run, held))
                        for position, message in not_sent_before(
                            held.input, held.message_keys, _sent_to(run, held)
                        )
                    ),
                    tuple(tool.name for tool in held.offered.tools),
                    held.offered.tool_choice,
                )
            elif isinstance(step, AfterGenerate):
                # The whole turn, as the model returned it, before any of its calls is
                # judged. Each call has the call part of its view, which is all that
                # `ToolCall.view` holds, as Inspect's own `generate` sets it. A viewer's
                # context is shown only in the call's own question.
                if step.output.choices:
                    turn = shown_turn(
                        step.output.message,
                        [
                            replace(made, view=self._view(made, run).call)
                            for made in step.output.message.tool_calls or []
                        ],
                    )
                message = turn.text if turn is not None else ""
            else:
                call, message, view = step.call, step.message, step.view
                if isinstance(step, AfterToolCall):
                    result = step.result
                elif step.assistant_message is not None:
                    # The eval has none of the reply yet, so the person is shown what
                    # the turn holds besides its calls. The calls are left out: a
                    # question hands over only the call it asks about.
                    turn = shown_turn(step.assistant_message, None)
            question = Question(
                eval_id=sample.eval_id,
                sample_uuid=sample.sample_uuid,
                request_id=request_id,
                stage=stage(step),
                call=call,
                message=message,
                view=view,
                result=result,
                turn=turn,
                request=sent,
                escalations=escalated(escalations),
                choices=tuple(choices),
                closes=asked + timeout if timeout is not None else None,
                asked=asked,
            )
            # The question's entries name the try that asked, wherever the call
            # goes after.
            asked_where, try_number = replace(held.where), operation.current_try
            question.review.on_resolved = partial(
                self._log_review, asked_where, try_number=try_number
            )
            self._log_review(asked_where, question.review, try_number=try_number)
            # the review record stays with the try, whether or not the step reaches a
            # decision
            attempt.reviews.append(question.review)
            question_ids.append(question.id)
            # The number of the try that asked is stored with the try, not with the
            # operation, because the operation is forgotten when its sample ends. The
            # question's record must name the try that asked for as long as the record
            # is kept.
            attempt.review_tries[question.id] = try_number
            self._operation_by_question[question.id] = operation
            attempt.state = "awaiting_review"
            # A request that is waiting on this judging of a tool's result is answered
            # now, as this exchange is.
            for under_way in self._judging.values():
                if under_way.judging is judging:
                    under_way.asked = True
                    under_way.finished_or_asked.set()
            if not judging.answered_pending:
                # Answer the exchange "pending review" now, so that no connection waits
                # for the person.
                judging.answered_pending = True
                judging.answered_pending_at = time.monotonic()
                judging.answerable.set()
                if held.budget is not None:
                    # The client has its answer, so its own timeout no longer limits
                    # the judging that goes on once the person has answered.
                    # Otherwise what was left of it could cancel that judging, and
                    # end a call a person had just approved.
                    held.budget.answered()
            judging.questions_waiting += 1
            try:
                # the time a question is open doesn't count against the call's
                # budget, nor does the call count as one being judged
                with _person_waited_for(held):
                    answer = await self._reviews.ask(question)
            finally:
                self._operation_by_question.pop(question.id, None)
                judging.questions_waiting -= 1
                if judging.questions_waiting == 0:
                    if attempt.state == "awaiting_review":
                        attempt.state = "judging"
            if attempt.stop_cause is not None:
                # The call was closed at the moment its answer arrived, for example by a
                # `cancel_paused_request` in the same turn of the event loop. A closed
                # call decides nothing, so the judging is cancelled here and the answer
                # is not used, as when a call is closed before it asks.
                judging.scope.cancel()
                await anyio.lowlevel.checkpoint()
            return answer

        return ask

    def _log_stage(self, where: Where, outcome: StageOutcome) -> None:
        # one stage's outcome for a call, in the record log; a step not judged
        # is written once, whatever reaches it again
        if self._entries is None:
            return
        step_id = outcome.call if outcome.call is not None else where.generate_id
        if not outcome.judged:
            key = (where.exchange, outcome.stage, step_id)
            if key in where.unjudged:
                return
            where.unjudged.add(key)
        self._entries.write(
            "stage",
            where,
            lambda: stage_fields(
                outcome.stage,
                step_id,
                outcome.judged,
                outcome.reason,
                outcome.action,
                outcome.models,
            ),
        )

    def _log_unjudged_steps(self, where: Where, tried: Tried) -> None:
        # the steps a try didn't judge, as `request_result` has them
        for outcome in tried.steps(self._watched_stages):
            if not outcome.judged:
                self._log_stage(where, outcome)

    def _log_failed_try(self, attempt: Attempt) -> None:
        # A try of a call paused for a person whose exchange with the provider
        # failed. The call waits for a resend, and the next reply takes the
        # failed one's place in `request_result`, so its outcome is written
        # now, under the failed try's exchange.
        if attempt.where is not None:
            self._log_unjudged_steps(attempt.where, attempt.tried)

    def _close_unnamed(
        self,
        where: Where,
        tried: Tried,
        *,
        outcome: str | None = None,
        unjudged: str | None = None,
        reply: Exchange | None = None,
    ) -> None:
        # An exchange no eval follows has come to an end: the steps it didn't
        # judge, worked out as an eval's attempt's are so that the two read
        # alike, and how it ended, with what its judging took and what its
        # `reply`, where one was read, was billed.
        if self._entries is None:
            return
        # A request refused as busy reached no stage, as an eval's attempt
        # has it: the sentinel was shown nothing of it, and the try its client
        # sends again has the call's steps.
        if unjudged is not None and unjudged != "busy":
            tried.standing.unjudged = unjudged
            self._log_unjudged_steps(where, tried)
        self._entries.write(
            "end",
            where,
            lambda: end_fields(
                "decided" if outcome is not None else "not_judged",
                outcome,
                unjudged if outcome is None else None,
                judging_time=tried.judging_time,
                billed=tried.judging_usage,
                reply_usage=reply.usage if reply is not None else None,
            ),
        )

    def _log_settled(self, attempt: Attempt) -> None:
        # An eval's attempt has ended: the steps it didn't judge, each step it
        # judged having been written as it was, and how it ended. Written
        # once, when the attempt is settled and no judging of it still runs.
        # So what a judging records as it unwinds, as a monitor stopped with
        # its attempt does, comes before the attempt's end, and a try found to
        # have reattached to another's call has the one end, `discarded`.
        where = attempt.where
        if (
            self._entries is None
            or where is None
            or attempt.end_logged
            or not attempt.settled.is_set()
            or attempt.judgings
        ):
            return
        attempt.end_logged = True
        self._log_unjudged_steps(where, attempt.tried)
        self._entries.write(
            "end",
            where,
            lambda: end_fields(
                attempt.state,
                attempt.outcome,
                attempt.reason,
                operation=attempt.paused,
                judging_time=attempt.judging_time,
                billed=attempt.judging_usage,
                reply_usage=attempt.reply_usage,
            ),
        )

    def _log_review(
        self,
        where: Where,
        review: Review,
        *,
        try_number: int | None = None,
        channel: str | None = None,
    ) -> None:
        # a question for a person, as it was asked, and again as it ended
        if self._entries is None:
            return
        step_id = review.call if review.call is not None else where.generate_id
        self._entries.write(
            "review",
            where,
            lambda: review_fields(review, step_id, try_number, channel),
        )

    @asynccontextmanager
    async def _channel_question(
        self, held: Held, question: HumanQuestion, channel: str
    ) -> AsyncGenerator[Callable[[HumanAnswer], None]]:
        # A question `human()` asks through a team's own channel, which no eval
        # is shown: the record log alone has it, as it was asked and as it
        # ended, so it stays private from an eval sent no results.
        step = question.step
        call = (
            step.call.id if isinstance(step, BeforeToolCall | AfterToolCall) else None
        )
        where = replace(held.where)
        review = Review(uuid.uuid4().hex, stage(step), call, time.time())
        review.on_resolved = partial(self._log_review, where, channel=channel)
        self._log_review(where, review, channel=channel)
        # closed with the call if it stops while the question is open, before
        # the call's own end is written
        unshown = held.attempt.unshown if held.attempt is not None else []
        unshown.append(review)
        try:
            answers: list[HumanAnswer] = []
            try:
                yield answers.append
            except BaseException:
                if review.resolution is None:
                    review.cause = _cause_of_end()
                    review.resolve("cancelled")
                raise
            if answers:
                review.decision, review.reason = answers[0].decision, answers[0].reason
                review.answered = time.time()
                review.resolve("answered")
            else:
                review.resolve("cancelled")
        finally:
            unshown.remove(review)

    def _judged(
        self,
        refusal: Refuse,
        proxy: ProxyContext,
        exchange: Exchange,
        attempt: Attempt | None,
    ) -> Refuse:
        # an Inspect eval asks what was decided, by `request_result`; a
        # request of a replaced attempt was never judged
        exchange.replaced = exchange.replaced or refusal is _REPLACED
        if proxy.inspect is not None and attempt is not None:
            attempt.judged = exchange
        return refusal

    def _ended_meanwhile(self, held: Held, run: Run) -> Refuse | None:
        # another exchange of the run may have ended it while this one waited
        refusal = _ended(run, held.marks, held.sample_attempt, held.request)
        if refusal is not None:
            held.exchange.ended = True
            held.exchange.replaced = refusal is _REPLACED
            _note_sample_ended(held.attempt, refusal)
        return refusal

    def _end(self, held: Held, run: Run, where: str) -> Refuse:
        held.exchange.ended = True
        # an eval's run is one of its samples; any other is an agent's session
        ended = "sample" if held.named else "session"
        # `where` can name a call, and the model names those: with more than a
        # name's worth of text, or with half a surrogate pair, which can't be
        # encoded and so neither sent nor written
        where = where if len(where) <= _MAX_WHERE else f"{where[:_MAX_WHERE]}…"
        message = f"A sentinel ended this {ended} {where}."
        refusal = Refuse(400, message.encode(errors="replace").decode())
        stop = partial(
            Stop, run=held.run, status=refusal.status, message=refusal.message
        )
        run.in_a_row.pop(held.sample_attempt, None)
        if held.named:
            # a judgment that outlived its attempt ends only that attempt,
            # which nobody waits for
            if held.sample_attempt != run.attempt:
                return refusal
            self._keep_stop(
                run,
                stop(
                    eval_id=run.eval_id,
                    attempt=run.attempt,
                    attempt_number=run.attempt_number,
                ),
            )
            self._end_run_judgings(held.run, refusal)
            ended = held.proxy.inspect
            if ended is not None:
                self._stop(
                    "terminated",
                    lambda other, attempt: (
                        attempt is not held.attempt
                        and (other.eval_id, other.sample_uuid)
                        == (ended.eval_id, ended.sample_uuid)
                    ),
                )
            # nothing of the run goes on, so nothing is put back again
            for conversation in run.conversations.values():
                conversation.rejected.clear()
                conversation.edited.clear()
            return refusal
        if held.by_header:
            # a run a header names ends whole too: every conversation of it,
            # such as a subagent's, or one compacted to a new opening
            self._keep_stop(run, stop())
            self._end_run_judgings(held.run, refusal)
            for conversation in run.conversations.values():
                conversation.rejected.clear()
                conversation.edited.clear()
            return refusal
        if held.answered:
            last = None
            if held.sent > 0 and held.last is not None:
                at, before = held.sent - 1, held.marks[held.sent - 1]
                last = LastEntry(at=at, before=before, **held.last._asdict())
            self._keep_stop(run, stop(mark=held.mark, last=last))
        # A run no eval names, ended in a conversation that holds no turn of
        # the model's, is not remembered as ended. Its
        # conversation is still only how it opens, which is all another
        # conversation with the same key has too, and nothing tells them apart.
        # Other conversations with the same key go on, and still need their
        # turns put back, or told from results. So the rejected turns where
        # this one ended are only no longer added to a request sent there.
        conversation = run.conversations.get(held.conversation)
        for point in conversation.rejected if conversation is not None else []:
            if (point.sent, point.mark) == (held.sent, held.mark):
                point.added = False
        return refusal

    def _keep_stop(self, run: Run, stop: Stop) -> None:
        # the run that was judged, which other exchanges may still hold, and the
        # one kept now
        run.end(stop)
        self._state.keep_stop(stop)


def _withhold_ended(
    held: Held,
    message: ChatMessageAssistant,
    ended_at: str | None = None,
    rejected: Sequence[tuple[ToolCall, Decision]] = (),
    modified: Mapping[str, ToolCall] | None = None,
) -> None:
    # The client records the turn the run ended at, as an in-process sentinel
    # leaves it in the transcript. None of its calls runs, so a changed call
    # isn't shown as it ran. Every call a decision acted on is redacted: the
    # one the run ended at, and those rejected or changed before it. A run
    # ended at the reply had every call acted on. A call judged to proceed, or
    # never judged, keeps its arguments.
    calls = message.tool_calls or []
    acted_on: list[str]
    if ended_at is None:
        acted_on = [call.id for call in calls]
    else:
        acted_on = [ended_at, *(call.id for call, _ in rejected), *(modified or {})]
    redacted = frozenset(acted_on)
    held.exchange.withheld = Withheld(
        message, {call.id: _ENDED for call in calls}, redacted=redacted
    )


MAX_RUN_NAME = 128
"""The longest value of the run header kept as it is, in characters. A longer one names its run by its digest."""


def _header_run_key(headers: Mapping[str, str], header: str | None) -> str | None:
    # The key of the run a request's header names, or None if none does. It
    # is apart from the runs an eval names and the runs nothing names: a
    # caller that sends the header chooses its value, which must never reach
    # an eval's run, nor a run the endpoint for evals can ask about.
    name = headers.get(header, "").strip() if header is not None else ""
    if not name:
        return None
    if len(name) > MAX_RUN_NAME:
        # The caller chose the name, and a run is kept under it. A digest is
        # kept apart from the names kept as they are, so no short name is
        # another's digest.
        return f"header-digest:{hashlib.sha256(name.encode()).hexdigest()}"
    return f"header:{name}"


def _run_key(named: bool, key: str) -> str:
    # Runs an eval names and runs it doesn't are kept apart. A run no eval
    # names is keyed by how its conversation opens, which anyone who knows the
    # opening can work out, so the eval endpoint, which takes a sample's uuid,
    # must never reach one.
    return f"{'sample' if named else 'opening'}:{key}"


@asynccontextmanager
async def _channel_waiting(
    held: Held, run: Run, may_ask: anyio.Event | None
) -> AsyncGenerator[None]:
    # `human()` is about to wait on its own channel, a team's review tool: the
    # judging waits on a person. One check, made here with nothing awaited
    # before the wait is counted, decides whether the channel is asked: not if
    # the exchange's run has ended (`run.refusal`, which `_end` and the state's
    # `end_run` set on the run every judging of it holds), its attempt at an
    # eval's sample was replaced, or its eval attempt was stopped. A wait that
    # is counted here is one every later end finds: `_stop` by the eval
    # attempt's judging, `_end_run_judgings` by the run's key. So whatever
    # order an end and the judging's own awaits come in, no channel is asked,
    # or left waiting, once its run, sample or attempt has ended.
    if may_ask is not None:
        # calls of the same reply, judged at once, are asked about in turn
        await may_ask.wait()
    judging = lent(_JUDGING)
    in_run = _RUN_JUDGING.get()
    ended = _run_over(held, run)
    if judging is not None:
        attempt = judging.attempt
        if ended and attempt.stop_cause is None:
            attempt.stop_cause = (
                "replaced_attempt"
                if held.sample_attempt != run.attempt
                else "completed"
                if run.closed
                else "terminated"
            )
        if attempt.stop_cause is not None:
            judging.scope.cancel()
            await anyio.lowlevel.checkpoint()
        judging.channels_waiting += 1
        try:
            with _person_waited_for(held):
                yield
        finally:
            judging.channels_waiting -= 1
        return
    if in_run is None:
        with _person_waited_for(held):
            yield
        return
    in_run.run = held.run
    if ended:
        in_run.refusal = run.refusal or _RUN_OVER
        in_run.scope.cancel()
        await anyio.lowlevel.checkpoint()
    in_run.channels_waiting += 1
    try:
        with _person_waited_for(held):
            yield
    finally:
        in_run.channels_waiting -= 1


def _cause_of_end() -> Cause:
    # why a question for a person stopped waiting with no answer, as far as
    # the judging that asked it knows
    judging = lent(_JUDGING)
    if judging is not None:
        stopped = judging.attempt.stop_cause
        if stopped in (
            "replaced_attempt",
            "completed",
            "terminated",
            "cancelled",
        ):
            return stopped
    in_run = _RUN_JUDGING.get()
    if in_run is not None and in_run.refusal is not None:
        return "terminated"
    return "stopped"


@contextmanager
def _person_waited_for(held: Held) -> Generator[None]:
    # The judging of the request, or of its reply, waits for a person in the block: at
    # a question put through the eval, or at a `human()` channel. A person's review is
    # never cut short, so both clocks of the call's budget are stopped meanwhile, and
    # the call isn't counted among those being judged.
    if held.budget is None:
        yield
        return
    with held.budget.person_waited_for():
        yield


def _run_over(held: Held, run: Run) -> bool:
    # whether nothing waits for the exchange any more: a sentinel ended its
    # run, the eval ended its sample, or a later attempt at the sample began
    return run.refusal is not None or (
        held.named and held.sample_attempt != run.attempt
    )


def _note_sample_ended(attempt: Attempt | None, refusal: Refuse) -> None:
    # An exchange refused because the eval had ended its sample says so, where
    # nothing stopped its attempt before: otherwise a terminated attempt reads
    # as ended by a sentinel.
    if attempt is not None and refusal is SAMPLE_ENDED and attempt.stop_cause is None:
        attempt.stop_cause = "completed"


def _stopped_answer(attempt: Attempt) -> Refuse:
    # the refusal for an exchange whose judging was stopped
    if attempt.stop_cause == "replaced_attempt":
        return _REPLACED
    if attempt.stop_cause == "cancelled":
        return _CANCELLED
    return _RUN_OVER


_STEP_OF: dict[Stage, type[Step]] = {
    "model_input": BeforeGenerate,
    "model_output": AfterGenerate,
    "tool_call": BeforeToolCall,
    "tool_result": AfterToolCall,
}
"""The step a sentinel watches each stage as."""


def _settle_stopped(attempt: Attempt) -> None:
    # Settle an attempt that nothing is waiting for any more. It is settled once, with
    # nothing decided for it. If its run ended, it is reported as a request of an ended
    # run is.
    if attempt.stop_cause is None or attempt.settled.is_set():
        return
    if attempt.stop_cause in ("replaced_attempt", "cancelled", "expired"):
        attempt.not_judged(attempt.stop_cause)
    else:
        # Report the attempt as a request of an ended run is reported: the run was
        # ended, by the eval or by a sentinel at another request. The judgment says so,
        # and holds the steps this try had judged before it was stopped. No decision is
        # invented for the step that was waiting.
        if attempt.judged is None:
            attempt.judged = Exchange()
        attempt.judged.ended = True
        attempt.decide("terminate")


_NOT_BOUND = frozenset({INSPECT_CONTEXT, "x-stainless-retry-count"})
"""The headers left out of a request's binding, because each try has its own values for them: Inspect's context, whose `timestamp` and `mac` are made afresh for each try, and the retry count that a provider's SDK adds to its own retries."""


def _clients_time_ran_out(ex: ClientTimeoutError) -> Refuse:
    # Where the operator's own setting runs out, the request or reply was not judged,
    # the error is raised, and the proxy does with the call what its operator chose
    # for those. Where the time that ran out was the client's, which its SDK said it
    # waits, the call is refused instead: a client chooses that header, and a slow
    # provider uses that time up, and neither may have a call let through unjudged
    # by a proxy that lets through what can't be judged.
    return Refuse(504, str(ex))


def _call_key(request: Request, signed: SignedSample | None) -> CallKey:
    # What tells an agent's model call from every other, for the count of the calls
    # being judged at once. A try of a call has the same key as the call, so it shares
    # the call's place. An eval names its call, and each try of it carries the name.
    # Any other client's try is told by what it sends: a provider's SDK sends a call
    # again exactly as it sent it first, with only its retry count changed.
    if signed is not None:
        return ("eval", signed.sample.eval_id, signed.request_id)
    digest = hashlib.sha256()
    for part in (
        request.provider,
        request.format or "",
        request.model,
        request.user or "",
        *(
            f"{name}:{value}"
            for name, value in sorted(request.headers.items())
            if name not in _NOT_BOUND
        ),
    ):
        digest.update(part.encode())
        digest.update(b"\0")
    digest.update(request.body)
    return ("sent", digest.hexdigest())


def _binding(request: Request, sample: InspectSample) -> str:
    # A digest of what identifies a request, used to tell a try of a model call from a
    # different request sent under the same `x-irid`. It covers everything the proxy
    # reported about the request that a sentinel can read, or that says how the request
    # is read. A resend is not judged again, so the request that is passed on must be
    # the one the approval was given for. Left out are the header's `timestamp` and
    # `mac`, which are made afresh for each try and checked on each; the proxy's id for
    # the exchange; and a caching hint that changes with the time between tries
    # (`bound_body`).
    try:
        format = request_format(request.provider, request.body, request.format)
    except UnreadableError:
        # an unreadable request is never judged, so it never starts an operation
        format = None
    headers = sorted(
        (name, value)
        for name, value in request.headers.items()
        if name not in _NOT_BOUND
    )
    return hashlib.sha256(
        json.dumps(
            [
                request.provider,
                format,
                request.model,
                request.user,
                headers,
                asdict(sample),
                hashlib.sha256(
                    bound_body(request.provider, request.body, request.format)
                ).hexdigest(),
            ],
            sort_keys=True,
            default=str,
        ).encode()
    ).hexdigest()


def _served_error(failure: Failure) -> JudgedReply:
    # A provider's error as the judged-reply path returns it, so that the eval's code for
    # that provider reads it as the provider's own error. The `FAILED_TRY` header marks
    # it with the number of the failed try, which no refusal by the sidecar carries.
    # `x-should-retry: false` tells the eval's SDK not to resend the request by itself,
    # because it would only fetch this error again. Whether the provider is called again
    # is for the eval's own retry rules to decide. A wait the provider asked for is
    # counted from when the error arrived, not from when it is fetched.
    assert failure.reply is not None
    waited = time.monotonic() - failure.received
    headers = {
        name: _time_left(name, value, waited)
        for name, value in failure.reply.headers.items()
    }
    headers[FAILED_TRY] = str(failure.try_number)
    headers["x-should-retry"] = "false"
    return replace(failure.reply, headers=headers)


def _time_left(name: str, value: str, waited: float) -> str:
    # The time left of a wait given in seconds (`retry-after`) or milliseconds
    # (`retry-after-ms`). A date, or any other value, is returned as it was sent.
    scale = {"retry-after": 1.0, "retry-after-ms": 1000.0}.get(name)
    if scale is None:
        return value
    try:
        asked = float(value)
    except ValueError:
        return value
    if not math.isfinite(asked) or asked < 0:
        return value
    return str(math.ceil(max(0.0, asked - waited * scale)))


def _reply_format(held: Held, reply: Reply) -> Format | None:
    # what the proxy said of the request it answers, before what it says of
    # the reply, so that a reply is read as what was asked for
    return held.asked if held.asked is not None else reply.format


def _judged_reply(reply: Reply, format: Format, answer: Answer) -> JudgedReply:
    # The reply as the proxy passes it on, kept so that the eval can fetch it and read
    # it as the provider's own reply.
    headers = {
        name: value for name, value in reply.headers.items() if name not in _NOT_KEPT
    }
    headers.setdefault("content-type", reply.content_type)
    # kept only for a call an eval names, which an HTTP exchange never is
    assert format != "http"
    return JudgedReply(
        reply.status,
        headers,
        answer.body if isinstance(answer, Replace) else reply.body,
        format,
        is_event_stream(reply.content_type),
    )


def _begin_attempt(run: Run, sample: InspectSample) -> Refuse | None:
    # A later attempt at the sample starts the run afresh: its model never saw
    # the last attempt's turns, and in Inspect's own process its sample store
    # starts empty. An earlier attempt's request is refused by `_ended`, and
    # another attempt with the same number is refused here, as which of them
    # is the sample's can't be told.
    if run.closed:
        return None
    if sample.attempt_number > run.attempt_number:
        run.attempt = sample.attempt
        run.attempt_number = sample.attempt_number
        run.store = Store()
        run.requests = {}
        run.refusal = None
        run.only_end = False
    elif sample.attempt_number == run.attempt_number and sample.attempt != run.attempt:
        return Refuse(
            400,
            f"Another attempt at this sample has the number {sample.attempt_number}.",
        )
    return None


def _ended(
    run: Run, marks: Sequence[str], attempt: str, request: Request | None = None
) -> Refuse | None:
    # what a request is refused with, if its run has ended: any request of a
    # run an eval names, or one that continues the conversation it was ended
    # in; and any request or reply of an attempt a later one replaced
    if not run.closed and attempt != run.attempt:
        return _REPLACED
    refusal = run.refusal or next(
        (run.ended_at[mark] for mark in marks if mark in run.ended_at), None
    )
    if refusal is not None or request is None:
        return refusal

    # A client may add the user's next message to the entry the ended
    # request ended with, as Claude Code adds it beside the last results,
    # rather than send it as an entry of its own. That request continues the
    # ended conversation too. The request is read once, whatever the run was
    # ended at.
    if not run.ended_on:
        return None
    digests = entry_digests(request.provider, request.body, request.format)
    for ended in run.ended_on:
        if ended.at >= len(marks) or marks[ended.at] != ended.before:
            continue
        if ended.at < len(digests) and (now := digests[ended.at]) is not None:
            if grows(now, ended.entry):
                return ended.refusal
    return None


def _ends(decision: Decision | None) -> bool:
    # an escalate nobody took has already been turned into a terminate
    return decision is not None and decision.action == "terminate"


def _begun(held: Held, step: Step) -> StageOutcome:
    # the outcome of a step whose judging begins, known once it is judged or its
    # attempt is stopped
    call = step.call.id if isinstance(step, BeforeToolCall | AfterToolCall) else None
    outcome = StageOutcome(stage(step), call)
    held.tried.stages.append(outcome)
    return outcome


def _warn_of_failures(undecided: Iterable[_CallJudging]) -> None:
    # The calls after the one a reply was decided at. What the reply comes to
    # doesn't tell of a failure at one of them, so the sidecar's own log does.
    for call in undecided:
        if isinstance(call.failure, Exception):
            logger.warning(
                "The sentinel failed on the call to %s. An earlier call of the same reply had decided it, so the failure changes nothing.",
                call.step.call.function,
                exc_info=call.failure,
            )


@contextmanager
def _judging_timed(held: Held) -> Generator[None]:
    # The client waits on its model call while the block judges, whether or not
    # the judging fails, until the call is answered "pending review". The time a
    # person takes, and any judging after that, is not time the client spent
    # waiting on the call. Calls judged at once are one block, since the client
    # waits for them together.
    judging = lent(_JUDGING)
    started = time.monotonic()
    try:
        yield
    finally:
        ended = time.monotonic()
        if held.attempt is not None:
            if judging is not None and judging.answered_pending_at is not None:
                ended = min(ended, judging.answered_pending_at)
            held.attempt.judging_time += max(0.0, ended - started)
        else:
            # a call no eval follows, for its end in the record log
            held.tried.judging_time += ended - started


def _model(provider: str, model: str) -> str:
    # a step names the model as `provider/name`
    return model if model.startswith(f"{provider}/") else f"{provider}/{model}"


def _step_model(provider: str, model: str, sample: InspectSample | None) -> str:
    # Inspect's own name for the model, as in its process, where an Inspect
    # client gives one that ends in the model the request names: it can add
    # what precedes the name, such as `openai-api/together/`, and not name
    # another model
    claimed = sample.model if sample is not None else None
    if claimed is not None and model and claimed.endswith(f"/{model}"):
        return claimed
    return _model(provider, model)


def _opening(messages: Sequence[ChatMessage]) -> str:
    # How the conversation opens: what tells a run apart when the proxy
    # doesn't name it, and a conversation apart within a run. Conversations
    # that open alike share it.
    opening = [m for m in messages if m.role == "system"][:1] + [
        m for m in messages if m.role == "user"
    ][:1]
    digest = hashlib.sha256("\x00".join(m.text for m in opening).encode())
    return digest.hexdigest()[:16]


def _digest(message: ChatMessage) -> str:
    # What makes two messages the same turn. A reply the sidecar read, and the
    # same reply sent back in a later request, are read with different ids,
    # sources and provider details, so only what the turn says is compared.
    calls = [
        [call.id, call.function, call.arguments]
        for call in (
            message.tool_calls if isinstance(message, ChatMessageAssistant) else None
        )
        or []
    ]
    result = message.tool_call_id if isinstance(message, ChatMessageTool) else None
    return hashlib.sha256(
        json.dumps(
            [message.role, message.text, calls, result], sort_keys=True, default=str
        ).encode()
    ).hexdigest()


def _refused_in(run: Run, conversation: str) -> dict[str, Amendment]:
    # the model's own calls of the turns a conversation's client was refused,
    # by call id
    kept = run.conversations.get(conversation)
    return {
        id: own
        for point in (kept.rejected if kept is not None else [])
        for turn in point.written
        for id, own in turn.items()
    }


def _redacted_in(run: Run, conversation: str) -> dict[str, tuple[Format, Amendment]]:
    # The model's own calls that the eval's copy of a conversation holds
    # without their arguments, by call id. A call is known by its id within
    # its conversation. So a call the conversation's model made is never
    # another conversation's, though they have one id, as a subagent's and
    # the agent's can. A conversation that opens anew, as after a compaction,
    # holds the calls of the one it continues, which it didn't make itself.
    kept = run.conversations.get(conversation)
    made = kept.calls if kept is not None else set[str]()
    found = {
        id: call
        for (owner, id), call in run.redacted.items()
        if owner != conversation and id not in made
    }
    found.update(
        {
            id: call
            for (owner, id), call in run.redacted.items()
            if owner == conversation
        }
    )
    return found


def _edit_lost(
    run: Run,
    conversation: Conversation,
    edited: Sequence[Edited],
    messages: Sequence[ChatMessage],
) -> bool:
    # whether the messages hold a call id of an edited turn of the run that
    # isn't among those the request continues from
    ids = _calls(messages) | {
        message.tool_call_id
        for message in messages
        if isinstance(message, ChatMessageTool) and message.tool_call_id is not None
    }
    # A call the model made in this conversation is its own, whatever id a
    # turn edited in another conversation of the run holds: a subagent's
    # model may number its calls as the agent's does. A conversation that
    # opens anew and still holds an edited call, as after a compaction, made
    # no such call itself.
    others = ids - conversation.calls
    return any(
        turn not in edited
        and (ids if other is conversation else others).intersection(turn.order)
        for other in run.conversations.values()
        for turn in other.edited
    )


def _calls(messages: Sequence[ChatMessage]) -> set[str]:
    # the ids of the tool calls the messages hold. Separate calls have
    # separate ids, so a conversation that holds two calls with one id can't
    # be read: which of them a result is of can't be told.
    calls: set[str] = set()
    for message in messages:
        if isinstance(message, ChatMessageAssistant):
            for call in message.tool_calls or []:
                if call.id in calls:
                    raise UnreadableError(
                        f"The request holds two tool calls with the id {call.id!r}."
                    )
                calls.add(call.id)
    return calls


def _result_digest(said: str, call: ToolCall, result: ChatMessageTool) -> str:
    # everything the step is given from the request, what the model said with
    # the call as well as the call and the result: the client wrote them all
    # into the request, so an id seen before doesn't vouch for what now
    # stands beside it
    digest = hashlib.sha256(
        json.dumps(
            [
                said,
                call.id,
                call.type,
                call.function,
                call.arguments,
                call.parse_error,
            ],
            sort_keys=True,
        ).encode()
    )
    digest.update(b"\x00")
    digest.update(result.model_dump_json(exclude={"id"}).encode())
    return digest.hexdigest()


def _sent_to(run: Run, held: Held) -> Mapping[str, int]:
    # What the held request's conversation has sent the request's model.
    # `step.history` is what it has sent any model.
    conversation = run.conversations.get(held.conversation)
    if conversation is None:
        return {}
    return conversation.sent_to.get(held.model, {})


def _as_the_eval_holds(message: ChatMessage, run: Run, held: Held) -> ChatMessage:
    # The sidecar puts the model's own calls back only in what the provider is
    # sent. The eval holds a call a decision rejected without its arguments,
    # and one a decision changed as it ran. A question goes to the eval, so it
    # shows each such call as the eval holds it, and says where arguments are
    # hidden.
    calls = message.tool_calls if isinstance(message, ChatMessageAssistant) else None
    if not calls:
        return message
    conversation = run.conversations.get(held.conversation)
    changed = {
        id: call
        for turn in (conversation.edited if conversation is not None else [])
        for id, call in turn.modified.items()
    }
    hidden = _redacted_in(run, held.conversation)
    if not any(call.id in changed or call.id in hidden for call in calls):
        return message
    return message.model_copy(
        update={
            "tool_calls": [
                _as_it_ran(changed[call.id])
                if call.id in changed
                else replace(redacted(call), view=_ARGUMENTS_HIDDEN)
                if call.id in hidden
                else call
                for call in calls
            ]
        }
    )


def _as_it_ran(call: ToolCall) -> ToolCall:
    # A changed call, with a view that says whose arguments these are: the
    # person approves a request that sends the model its own. The arguments
    # are JSON, so a string is told from a number. Inspect fills each
    # `{{name}}` of a view from the call's arguments, so one in a value is
    # written with JSON's escape for its first brace, and stays as it is.
    ran = _PLACEHOLDER.sub(
        r"\\u007b", json.dumps(call.arguments, indent=2, default=str)
    )
    return replace(
        call,
        view=ToolCallContent(
            format="text",
            content=f"A decision changed this call. These are the arguments the tool ran with, as JSON. The model is sent its own arguments, which are hidden here.\n\n{call.function}\n{ran}",
        ),
    )


_PLACEHOLDER = re.compile(r"\{(?=\{\w+\}\})")
"""The first brace of a `{{name}}`, which Inspect would fill from a call's arguments."""

_ARGUMENTS_HIDDEN = ToolCallContent(
    format="text",
    content="Its arguments are hidden here. A decision acted on this call, and the eval holds it without them. The model is sent them.",
)
