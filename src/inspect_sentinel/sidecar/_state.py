from __future__ import annotations

import dataclasses
import hmac
import itertools
import json
import math
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Generic, Literal, Protocol, TypeAlias, TypeVar, cast

import anyio
from inspect_ai.model import ChatMessage, ChatMessageAssistant, ModelUsage
from inspect_ai.tool import ToolChoice, ToolInfo
from inspect_ai.util import Store
from pydantic import BaseModel, JsonValue

from .._context import EvalContext, InspectSample, ProxyContext
from .._step import BeforeToolCall
from ._exchange import Refuse, Request
from ._host import ListRecorder, ModelUsed, Record, Stage
from ._inspect_client import Exchange
from ._load import Budget, CallKey
from ._record_log import Where
from ._registration import RegisteredTask
from ._review import Review
from ._stops import Stop, StopsFolder
from ._wire import Amendment, Edited, Format, Offered, Turn, WholeEntry

V = TypeVar("V")

MADE_KEPT = 64
"""How many tool calls a conversation keeps what the model was sent for. A call's result is judged without it once it is dropped."""

POOL_CHECK_MIN = 1024
"""A pool is checked for its size alone only once it holds more than twice the greater of this and the number of messages it held at its last check."""

POOL_ID_SCAN = 4
"""How many of the pool's latest messages under one id a message is compared with. A message that matches none is added, which is always safe: it costs a copy, never a wrong match."""

RUN_EXPIRY = 24 * 60 * 60
"""How long a run's state is kept once no request has named it, in seconds."""

DROPPED_IDS = 1_000_000
"""How many ids of requests whose records were dropped are kept, so that a request can be told apart from one never seen."""

Registered: TypeAlias = Literal["kept", "full", "tokens_full", "another_token"]
"""What became of a registration, or of an eval's secret alone. `kept`; `full` if it would be one registration more than are kept at once; `tokens_full` if it would be one eval's secret more than are kept at once; or `another_token` if the eval's secret is kept and isn't the one sent. Nothing is kept or changed unless it is `kept`."""

NotJudged: TypeAlias = Literal[
    "unreadable",
    "unregistered",
    "judging_timeout",
    "client_timeout",
    "error",
    "provider_error",
    "cut_off",
    "replaced_attempt",
    "cancelled",
    "result_under_review",
    "expired",
    "busy",
]
"""Why a request or its reply was not judged."""

Stopped: TypeAlias = Literal[
    "replaced_attempt", "completed", "terminated", "cancelled", "expired"
]
"""Why nobody waits for an attempt at a request any longer: a later attempt at its sample began, the eval ended its sample, a sentinel ended its run, the eval cancelled the request while it was paused for a person, or the request expired. A request expires when it has waited to be resent, or waited for its reply, for as long as the sidecar keeps a run that no request names."""

Outcome: TypeAlias = Literal["proceed", "reject", "terminate"]
"""What an exchange came to."""


@dataclass
class StageOutcome:
    """What became of one stage of a request an eval names: a step, which the sentinel judged or didn't."""

    stage: Stage
    """The stage of the step."""

    call: str | None = None
    """The id of the tool call, at a tool stage."""

    judged: bool = False
    """Whether the sentinel judged the step. An attempt keeps a step it began with this False until it is judged."""

    reason: str | None = None
    """Why the step wasn't judged, in what `steps` gives. An attempt doesn't keep it: it is worked out from where the attempt stands, so it can't differ from that."""

    action: str | None = None
    """The action of the step's decision, where it was judged and a protocol decided."""

    models: list[ModelUsed] = field(default_factory=list[ModelUsed])
    """The models the step's monitors and protocols called, each once, in the order first called: as many as had been called by the time it is read, whether or not the step was judged. Kept only for a handler that writes a record log, which alone reads it."""


REPLY_STAGES = frozenset[Stage]({"model_output", "tool_call"})
"""The stages of a reply. The others are a request's."""


@dataclass
class Standing:
    """Where an attempt stands, as far as its steps go. The attempt keeps it up to date as its state changes."""

    unjudged: str | None = None
    """Why a step the attempt began, or the stage it had reached, wasn't judged: the reason the attempt was not judged for, or failed with its provider for, or `completed` where the eval ended its sample, or `terminated` where a sentinel's `terminate` or three rejected turns in a row had ended its sample or session. Only the stages that weren't judged take it: an attempt whose own `terminate` ended its sample holds `terminated` even where it judged every stage it reached."""

    request_passed: bool = False
    """Whether the attempt's request was passed on to the provider, so that what it reaches next is its reply."""

    failed: str | None = None
    """Why the attempt's last exchange with its provider failed, while no reply has been awaited since. A reply that failed is why its stage wasn't judged, whatever closes the attempt afterwards."""


@dataclass
class Tried:
    """What one attempt at a request reached, for the request's stages and its sample's totals. It holds little, since a sample's run keeps it for longer than the attempt's records are kept. The lists are the attempt's own, so they hold what it has reached by now."""

    stages: list[StageOutcome] = field(default_factory=list[StageOutcome])
    """Each step the attempt began, in order: judged, or begun and not judged."""
    reviews: list[Review] = field(default_factory=list[Review])
    """The record of each question a sentinel asked a person during the attempt."""
    standing: Standing = field(default_factory=Standing)
    number: int = 0
    """Where the attempt comes among the attempts at its request, in the order `State.attempts` lists them. The state gives it as it begins the attempt, so `request_result` and a sample's totals order a request's attempts alike."""
    forgotten: bool = False
    """Whether the attempt was taken out of what `request_result` reports for the request, as a try that reattached to a paused model call is."""
    judging_time: float = 0.0
    """For a call no eval follows, how long the sentinel took to judge it, in seconds, for the record log. An eval's attempt keeps its own, `Attempt.judging_time`."""
    judging_usage: dict[ModelUsed, ModelUsage] = field(
        default_factory=dict[ModelUsed, ModelUsage]
    )
    """For a call no eval follows, what the provider billed for each model the sentinel called while it judged the call, for the record log. An eval's attempt keeps its own, `Attempt.judging_usage`."""
    http_call: str | None = None
    """For an HTTP exchange that is no model call, the id of the call its steps are of. Its request is at the stage `tool_call` and its answer at `tool_result`, where a model call's are at `model_input` and `model_output`."""

    def steps(self, watched: frozenset[Stage]) -> list[StageOutcome]:
        """The steps of the attempt whose outcome is known, in order: those the sentinel judged, and those its judging stopped short of, which are several where a reply's calls were being judged at once.

        A step the attempt began and didn't judge wasn't judged for the reason the attempt stands at. Where the attempt began none, the stage it had reached wasn't: its request's, or its reply's once the request was passed on. A step still being judged is left out.

        Args:
            watched: The stages the sentinel watches. A stage it doesn't has no step.
        """
        why = self.standing.unjudged
        steps = [
            stage if stage.judged else replace(stage, reason=why)
            for stage in self.stages
            if stage.judged or why is not None
        ]
        if why is not None and all(stage.judged for stage in self.stages):
            stages: tuple[Stage, Stage] = (
                ("model_input", "model_output")
                if self.http_call is None
                else ("tool_call", "tool_result")
            )
            reached = stages[1 if self.standing.request_passed else 0]
            if reached in watched and not any(
                stage.stage == reached for stage in self.stages
            ):
                steps.append(StageOutcome(reached, self.http_call, reason=why))
        return steps


def reached(
    tries: Sequence[Tried], reported: Tried, watched: frozenset[Stage]
) -> list[StageOutcome]:
    """The steps of one request an eval names whose outcome is known, in order.

    A client that sends the request again starts another attempt, and the request is one model call all the same. Its steps are those of the attempt `request_result` reports, as its `state` and its `judgment` are. One thing is carried over from the attempts that began before that one: a tool result is judged once for its conversation, so an attempt that sent it again didn't judge it again, and it stays a step of the request.

    Args:
        tries: The attempts at the request.
        reported: The one that is reported.
        watched: The stages the sentinel watches.
    """
    began = {stage.call for stage in reported.stages if stage.stage == "tool_result"}
    before = {
        stage.call: stage
        for tried in sorted(tries, key=lambda tried: tried.number)
        if tried.number < reported.number
        for stage in tried.stages
        if stage.judged and stage.stage == "tool_result" and stage.call not in began
    }
    return [*before.values(), *reported.steps(watched)]


@dataclass(frozen=True)
class Dropped:
    """A request whose attempts were kept and no longer are."""

    eval_id: str | None
    """The eval its latest attempt's `x-inspect-context` named, the only one told it was dropped."""


@dataclass
class Attempt:
    """One attempt at a request an eval names, from the request to its reply."""

    exchange: str
    """The proxy's id for the exchange, under which its records are kept."""

    eval_id: str
    """The eval the request's `x-inspect-context` named, and proved with its `mac`: the only one `request_result` answers for it."""

    state: Literal[
        "judging",
        "awaiting_review",
        "awaiting_resend",
        "awaiting_reply",
        "decided",
        "not_judged",
    ] = "judging"
    """The attempt's state. `awaiting_review` and `awaiting_resend` occur only for a model call that a sentinel asked a person about. `awaiting_review`: a question is open. `awaiting_resend`: the provider still has to be called, and it is called when the eval resends the request."""

    reason: NotJudged | None = None
    """Why the attempt was not judged, when it wasn't. With `awaiting_resend`, it says why the last exchange with the provider failed, if one did: `provider_error` or `cut_off`."""

    outcome: Outcome | None = None
    """What the attempt came to, once decided."""

    message: str | None = None
    """What the model is told, for a rejection."""

    judged: Exchange | None = None
    """What was decided during the attempt, for an Inspect eval, from which `request_result` writes its judgment."""

    request: str = ""
    """The eval's id for the request the attempt is at."""

    tried: Tried = field(default_factory=Tried)
    """What the attempt reached: its steps, its questions and where it stands. `request_result` reads the request's stages from it, and its sample's run keeps it for the totals."""

    request_received: float | None = None
    """When the proxy handed the sidecar the attempt's request, in seconds since the epoch."""

    reply_received: float | None = None
    """When the proxy handed the sidecar the attempt's reply, the whole of it for a stream, in seconds since the epoch. None for an attempt whose reply never came whole."""

    judging_time: float = 0.0
    """How long the sentinel spent judging the attempt's request and reply, in seconds, while the client waited on the model call."""

    judging_usage: dict[ModelUsed, ModelUsage] = field(
        default_factory=dict[ModelUsed, ModelUsage]
    )
    """What the provider billed for each model the sentinel called while judging the attempt, in the order first billed. A reply from inspect_ai's cache and a call that failed weren't billed, so a model with only those has no entry. Kept for an attempt whose reply never came too, since its request was judged and billed."""
    reply_usage: ModelUsage | None = None
    """What the provider billed for the latest reply of the attempt the sidecar read, for the record log: kept as soon as it is read, so that one whose judging then failed or stopped still counts it."""

    settled: anyio.Event = field(default_factory=anyio.Event)
    """Set once the attempt is decided or not judged, for a `request_result` that waits."""

    stop_cause: Stopped | None = None
    """Why nobody waits for the attempt any longer, once that is the case. After it is set, judging that reaches a question asks nobody. An attempt that is waiting on a person when it is set is stopped with no decision."""

    review_tries: dict[str, int] = field(default_factory=dict[str, int])
    """For each of `reviews`, by the question's id: the number of the try at which the question was asked, counted from 1. A later try of a paused model call reuses this attempt and adds none, so the try number can't be worked out from the attempt's position among the request's attempts."""

    unshown: list[Review] = field(
        default_factory=list[Review], repr=False, compare=False
    )
    """The questions of the attempt that `request_result` doesn't report: those asked through a team's own channel. They are closed with the attempt, as its own questions are, so the record log never has one open after the call's end."""

    where: Where | None = field(default=None, repr=False, compare=False)
    """The call, as the record log's entries name it, where the handler writes a record log."""

    on_settled: Callable[[Attempt], None] | None = field(
        default=None, repr=False, compare=False
    )
    """Called once, when the attempt is first decided or not judged, as the handler writes the record log's entries for the steps it didn't judge and for how the attempt ended. It and `where` belong to this process, and a state that keeps attempts elsewhere doesn't keep them."""

    end_logged: bool = field(default=False, repr=False, compare=False)
    """Whether the record log has the attempt's `end` entry, which it has once."""

    judgings: int = field(default=0, repr=False, compare=False)
    """How many judgings of the attempt run now, in this process. Its `end` entry waits for them."""

    paused: bool = field(default=False, repr=False, compare=False)
    """Whether the attempt is one a person was asked about, the try `request_result` reports for its call whatever tries came after. Kept here for its `end` entry, which may be written once the sample has ended and the handler has let the call go."""

    @property
    def stages(self) -> list[StageOutcome]:
        """Each step the attempt began, in order: judged, or begun and not judged."""
        return self.tried.stages

    @property
    def reviews(self) -> list[Review]:
        """The record of each question that a sentinel asked a person during the attempt, in the order asked."""
        return self.tried.reviews

    def __post_init__(self) -> None:
        # An attempt built as one that already stands somewhere, as a state
        # that keeps attempts elsewhere builds one, stands there from the
        # start: its request was passed on if it has a reply.
        if self.reply_received is not None:
            self.tried.standing.request_passed = True
        self._stand(None)

    def __setattr__(self, name: str, value: object) -> None:
        # Where the attempt stands is kept beside its steps, in what outlasts
        # it, and follows its state from here alone. So a step the attempt
        # didn't judge can't be given a reason other than the attempt's own,
        # whichever way the attempt came to it.
        object.__setattr__(self, name, value)
        if name in _STANDS_BY and "tried" in self.__dict__:
            self._stand(name)

    def _stand(self, changed: str | None) -> None:
        standing = self.tried.standing
        if self.state == "awaiting_reply":
            standing.request_passed = True
            standing.failed = None
            if changed == "state":
                # the reply now awaited takes the place of one before it
                self.judging_reply()
                object.__setattr__(self, "reply_received", None)
        elif (self.state == "awaiting_resend" and self.reason is not None) or (
            self.state == "not_judged" and self.reason == "provider_error"
        ):
            # The last exchange with the provider failed, so the request had
            # been passed on. An attempt closed as cut off says neither: its
            # caller may have gone before the request was.
            standing.failed = self.reason
            standing.request_passed = True
        unjudged = self._unjudged()
        standing.unjudged = (
            (standing.failed or unjudged) if unjudged is not None else None
        )

    def _unjudged(self) -> str | None:
        if self.state == "not_judged":
            # A request refused as busy reached no stage: the sentinel was
            # shown nothing of it, and it was not sent on. It is sent again,
            # and that try's steps are the call's.
            return None if self.reason == "busy" else self.reason
        if self.state == "awaiting_resend":
            # None unless the last exchange with the provider failed
            return self.reason
        if self.state == "decided" and self.outcome == "terminate":
            # its run was ended, by its own decision or before it was judged
            ended = self.stop_cause in ("completed", "terminated")
            return self.stop_cause if ended else "terminated"
        return None

    def decide(self, outcome: Outcome, message: str | None = None) -> None:
        """Mark the attempt decided. A decided attempt has no `reason`, so this clears one left by an earlier state, such as a provider failure that the attempt waited after."""
        self.state, self.outcome, self.message = "decided", outcome, message
        self.reason = None
        self._settle()

    def not_judged(self, reason: NotJudged) -> None:
        """Mark the attempt as one that judging ended without a decision for."""
        self.state, self.reason = "not_judged", reason
        self._settle()

    def _settle(self) -> None:
        first = not self.settled.is_set()
        self.settled.set()
        if first and self.on_settled is not None:
            self.on_settled(self)

    def judging_reply(self) -> None:
        """Forget the steps of an earlier reply to the attempt, as another is awaited or judged. A model call a person was asked about is sent to the provider again after a failure, and the new reply's steps take the place of the failed one's. In place, since the sample's totals read the list."""
        self.stages[:] = [s for s in self.stages if s.stage not in REPLY_STAGES]


SAMPLE_ENDED = Refuse(400, "This sample has ended.")
"""What each later request or reply of a sample the eval ended is refused with, where no sentinel had ended it first."""


_STANDS_BY = frozenset({"state", "reason", "outcome", "stop_cause"})
"""The attributes of an `Attempt` that say where it stands."""


@dataclass
class Rejected:
    """The turns rejected in a row at one point of a client's conversation.

    The client's own conversation never holds them, so they are added to every later request that continues from that point. A model that stopped being told would see itself change course for no reason, and propose the rejected call again.
    """

    sent: int
    """How many entries the client had sent when the turns were rejected."""

    mark: str
    """The mark of those entries."""

    turns: list[Turn]
    """Each rejected turn."""

    written: list[Mapping[str, Amendment]] = field(
        default_factory=list[Mapping[str, Amendment]]
    )
    """For each rejected turn, its calls and their rejections as inspect_ai writes them in the conversation's format, by call id, so that a client that put the turn back itself can be told from one that ran its calls."""

    added: bool = True
    """Whether the turns are added to the requests that continue from the point. A run no eval names that was ended at the point, but isn't remembered as ended there, may next be sent the same request as a fresh start, so they stop being added. They are kept, so that a client that put a turn back itself is still told from one that ran its calls."""


def condense_input(
    conversation: Conversation, input: Sequence[ChatMessage]
) -> list[tuple[int, int]]:
    """Put a request's messages in the conversation's message pool, and return where they are, as inspect_ai's log condenses a model call's input.

    The request is kept as ranges of positions in `Conversation.pool` (`ModelEvent.input_refs` in inspect_ai's log): usually one range, since a request repeats the one before it with messages added. A message shares a pool entry only where it is the same as one of the latest entries under its id, so `resolve_input()` gives back exactly what the model was sent. A message that matches none is added, so the pool can hold a message more than once. One with no id always is: the sidecar's readers give every message an id, so there is no lookup by content, as inspect_ai's pool has.

    Args:
        conversation: The conversation.
        input: The messages the request sent the model.
    """
    return _ranges([_pooled(conversation, message) for message in input])


def resolve_input(
    conversation: Conversation, refs: Sequence[tuple[int, int]]
) -> list[ChatMessage]:
    """The messages a request sent the model, from the refs `condense_input` gave for it."""
    return [message for start, end in refs for message in conversation.pool[start:end]]


def _pooled(conversation: Conversation, message: ChatMessage) -> int:
    # as inspect_ai's MessagePoolIndex: look in the message's id bucket, by
    # identity, then by pydantic's cheap ==, confirmed by `_same`. Only the
    # latest few under the id are looked at, so a client whose messages never
    # match can't make each lookup scan every copy before it.
    if message.id is not None:
        for position in reversed(
            conversation.pool_ids.get(message.id, ())[-POOL_ID_SCAN:]
        ):
            stored = conversation.pool[position]
            if stored is message or (stored == message and _same(stored, message)):
                return position
    conversation.pool.append(message)
    position = len(conversation.pool) - 1
    if message.id is not None:
        conversation.pool_ids.setdefault(message.id, []).append(position)
    return position


def _ranges(positions: Sequence[int]) -> list[tuple[int, int]]:
    # contiguous positions as (start, end) ranges, end exclusive, as
    # inspect_ai's log writes `input_refs`
    ranges: list[tuple[int, int]] = []
    for position in positions:
        if ranges and ranges[-1][1] == position:
            ranges[-1] = (ranges[-1][0], position + 1)
        else:
            ranges.append((position, position + 1))
    return ranges


def _same(a: object, b: object) -> bool:
    # Whether two values serialize to the same JSON. inspect_ai's strict_eq
    # tells 0 from 0.0 and True from 1, which == conflates, but compares
    # dicts by lookup, so it takes {"y": 1, "x": 2} for {"x": 2, "y": 1}.
    # The model was sent the keys in order, so this compares them in order.
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, BaseModel):
        b = cast(BaseModel, b)
        # which fields were set decides what exclude_unset writes, and extras
        # aren't in vars
        return (
            a.model_fields_set == b.model_fields_set
            and _same(vars(a), vars(b))
            and _same(a.__pydantic_extra__, b.__pydantic_extra__)
        )
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return _same(vars(a), vars(b))
    if isinstance(a, dict):
        b = cast(dict[object, object], b)
        a = cast(dict[object, object], a)
        return len(a) == len(b) and all(
            _same(ka, kb) and _same(va, vb)
            for (ka, va), (kb, vb) in zip(a.items(), b.items(), strict=True)
        )
    if isinstance(a, list | tuple):
        b = cast(Sequence[object], b)
        a = cast(Sequence[object], a)
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        b = cast(float, b)
        return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    return a == b


def keep_made(conversation: Conversation, made: Mapping[str, Made], kept: int) -> None:
    """Keep what each of a turn's tool calls was made from, drop the oldest calls past `kept`, and let go of pool messages no kept call names.

    A call whose id the conversation already holds replaces the earlier call's entry, as when a model uses the same call id every turn. That counts as a dropped call, as eviction does, so the pool is still checked, and the new entry takes its place as the latest, so it isn't the next to be dropped.

    Args:
        conversation: The conversation.
        made: What each call of the turn was made from, by call id.
        kept: How many calls to keep, `MADE_KEPT`.
    """
    for call, entry in made.items():
        if conversation.made.pop(call, None) is not None:
            conversation.calls_dropped += 1
        conversation.made[call] = entry
    while len(conversation.made) > kept:
        del conversation.made[next(iter(conversation.made))]
        conversation.calls_dropped += 1
    _trim_pool(conversation, kept)


def _trim_pool(conversation: Conversation, kept: int) -> None:
    # Drop the pool's messages that no kept call names any more, once the pool
    # has doubled since it was last checked, or an eighth of `kept` calls have
    # been dropped or replaced since. A call's request stops being named when
    # the call is dropped past `MADE_KEPT`. Most of a request's messages are
    # named by later calls too, but a message read with a made-up id, such as a
    # Responses `web_search_call` or `code_interpreter_call` without an item id,
    # is new at every read, so it would otherwise pile up a copy per request.
    # Counting dropped calls catches a pool that holds few such messages but
    # large ones, which its size in messages wouldn't, and an eighth keeps a
    # conversation whose messages never match to about an eighth more than its
    # kept calls' requests. The kept calls' refs are renumbered to the trimmed
    # pool.
    grown = len(conversation.pool) > 2 * max(conversation.pool_checked, POOL_CHECK_MIN)
    if not grown and conversation.calls_dropped < max(1, kept // 8):
        return
    # calls of one turn share one list of refs, read once
    shared = {
        id(made.input_refs): made.input_refs for made in conversation.made.values()
    }
    used = sorted(
        {
            position
            for refs in shared.values()
            for start, end in refs
            for position in range(start, end)
        }
    )
    if len(used) < len(conversation.pool):
        moved = {old: new for new, old in enumerate(used)}
        conversation.pool = [conversation.pool[position] for position in used]
        conversation.pool_ids = {}
        for position, message in enumerate(conversation.pool):
            if message.id is not None:
                conversation.pool_ids.setdefault(message.id, []).append(position)
        # calls of one turn share their refs, and go on sharing them
        renumbered: dict[int, list[tuple[int, int]]] = {}
        for call, made in list(conversation.made.items()):
            refs = renumbered.get(id(made.input_refs))
            if refs is None:
                refs = renumbered[id(made.input_refs)] = _ranges(
                    [
                        moved[position]
                        for start, end in made.input_refs
                        for position in range(start, end)
                    ]
                )
            conversation.made[call] = replace(made, input_refs=refs)
    conversation.pool_checked = len(conversation.pool)
    conversation.calls_dropped = 0


@dataclass(frozen=True)
class Made:
    """What the model was sent for the generate that made a tool call."""

    input_refs: list[tuple[int, int]]
    """What the model was sent, as ranges of positions in `Conversation.pool` (`condense_input`). The call's result step is given it as its `input`."""
    tools: list[ToolInfo]
    tool_choice: ToolChoice
    message_id: str
    """The id the reply holding the call was given, so the call's two steps share it."""

    message: ChatMessageAssistant
    """The reply holding the call as the model returned it, before any edit: the call's two steps share it."""


@dataclass(frozen=True)
class Sent:
    """What one request of a conversation sent the model, which a later request is matched against."""

    keys: list[str]
    """A digest of what the model was sent of each of the request's messages."""

    ids: list[str | None]
    """The id each of the request's messages was given, which a message of a later request matched to it keeps."""


@dataclass
class Conversation:
    """One conversation within a run."""

    rejected: list[Rejected] = field(default_factory=list[Rejected])
    """The points at which turns were rejected."""

    edited: list[Edited] = field(default_factory=list[Edited])
    """The turns the client was handed with calls taken out. Each is kept for as long as the conversation is: it says what the model is told in every later request that holds the turn."""

    noted: JsonValue | None = None
    """What inspect_ai's converters noted while reading the conversation's replies, which reading the next one needs."""

    judged: set[str] = field(default_factory=set[str])
    """Digests of the tool results in the conversation the sentinel has been shown and let go on."""

    calls: set[str] = field(default_factory=set[str])
    """The id of every tool call the model made in the conversation. A call is known by its id within its conversation, so these tell a call of its own from another conversation's with the same id."""

    made: dict[str, Made] = field(default_factory=dict[str, Made])
    """For the latest tool calls the client was handed, by call id, what the model was sent for the generate that made each, as refs into `pool`. The oldest are dropped past `MADE_KEPT`, and `keep_made` then lets go of messages no kept call names."""

    pool: list[ChatMessage] = field(default_factory=list[ChatMessage])
    """The messages that the requests which made tool calls sent the model, in the order first kept: what `Made.input_refs` name. A message a later request sends again shares its entry, as in inspect_ai's message pool, and one no kept call names any more is dropped (`keep_made`)."""

    pool_ids: dict[str, list[int]] = field(default_factory=dict[str, list[int]])
    """Positions in `pool`, by message id: where `condense_input` looks for a message already kept."""

    pool_checked: int = 0
    """How many messages `pool` held when it was last checked for messages no kept call names."""

    calls_dropped: int = 0
    """How many calls have been dropped from `made`, or replaced in it, since the pool was last checked."""

    sent: list[ChatMessage] = field(default_factory=list[ChatMessage])
    """Every message the conversation's requests sent the model, in the order first sent, each once: a step's `history`. Messages a compaction dropped from later requests are kept."""

    recent: list[Sent] = field(default_factory=list[Sent])
    """What each of the conversation's latest requests sent the model, latest last, which a later request is matched against."""

    shown: list[Sent] = field(default_factory=list[Sent])
    """What each of the conversation's latest judged requests held, latest last, with the id the sentinel saw each message under. A later request's messages take their ids from these (`with_sent_ids`). A request is here from when it is judged, and in `recent` only once it goes to the provider."""

    sent_to: dict[str, Counter[str]] = field(default_factory=dict[str, Counter[str]])
    """For each model, by what a message says (`sent_keys`), the most copies of it that any one of the conversation's requests sent that model. What a question before a generate goes by, since `sent` holds what any model was sent. Like `sent`, it counts a request once it goes to the provider, not when it is judged: one a person approved counts when the eval's resend is passed on."""


@dataclass
class Run:
    """What the sidecar keeps for one run."""

    store: Store = field(default_factory=Store)
    """The sentinel's store. For a run an eval names, it is the latest attempt's: a new attempt at the sample starts it afresh, as Inspect starts the sample store afresh."""

    requests: dict[str, list[Tried]] = field(default_factory=dict[str, list[Tried]])
    """For a run an eval names, each request of the latest attempt at the sample, by the eval's id for it, with what each attempt at the request reached, in order. The sample's totals are counted from it, and a new attempt at the sample starts it afresh, as it does the store. It is kept with the run, so the totals outlast the window a request's records are kept for."""

    attempt: str = ""
    """For a run an eval names, the attempt at the sample that the store and the run's end are of."""

    attempt_number: int = 0
    """That attempt's number. A request of an attempt with a lower one is refused unjudged, as nobody waits for it."""

    closed: bool = False
    """Whether the eval ended the sample, once it was scored. No later attempt starts the run again."""

    only_end: bool = False
    """Whether the run is known only by the stops kept of it. Its store and requests are gone, so its eval is told that nothing is kept, rather than given an empty store to score. A later attempt starts the run again."""

    conversations: dict[str, Conversation] = field(
        default_factory=dict[str, Conversation]
    )
    """The run's conversations, by key."""

    in_a_row: dict[str, int] = field(default_factory=dict[str, int])
    """Rejected turns since a reply last passed, by the attempt an eval names, or `""`. A new attempt at a sample starts its own count, as its model never saw the earlier attempt's turns."""

    refusal: Refuse | None = None
    """What every later request is refused with, once a sentinel has ended a run an eval names, or the eval has ended its sample. A sentinel's end is the attempt's, as the store is."""

    answered: set[str] = field(default_factory=set[str])
    """For a run no eval names: the marks of the requests whose replies were passed on."""

    ended_at: dict[str, Refuse] = field(default_factory=dict[str, Refuse])
    """For a run no eval names: the marks of the requests the run was ended at, each with what a request that continues from it is refused with."""

    ended_on: list["EndedOn"] = field(default_factory=list["EndedOn"])
    """For a run no eval names: the last entry of each request the run was ended at, in digests. A request that continues from it with blocks added to that entry, as a client adds the user's next message to the one that holds the last results, is refused as well."""

    eval: EvalContext | None = None
    """The sample the run is, as its task was registered when the run first found it. A registration made later doesn't reach it."""

    eval_id: str | None = None
    """For a run an eval names, the eval, the only one the endpoint for evals answers for the run."""

    redacted: dict[tuple[str, str], tuple[Format, Amendment]] = field(
        default_factory=dict[tuple[str, str], tuple[Format, Amendment]]
    )
    """For a run an eval names, the model's own calls that a decision acted on, by the conversation each was made in and its call id, each in the format its request was written in. The eval holds each with its id and function only, and each later request has the model's own call put back."""

    def end(self, stop: Stop) -> None:
        """End the run, or the conversation of it that the stop is of. A stop that it already has changes nothing."""
        refusal = Refuse(stop.status, stop.message)
        if stop.mark is not None:
            if stop.mark in self.ended_at:
                return
            self.ended_at[stop.mark] = refusal
            if (last := stop.last) is not None:
                entry = WholeEntry(last.fields, last.size, last.blocks)
                self.ended_on.append(EndedOn(last.at, last.before, entry, refusal))
        elif stop.attempt_number >= self.attempt_number:
            # a stop of an earlier attempt at the sample ends nothing of a later
            self.refusal, self.eval_id = refusal, stop.eval_id
            self.attempt, self.attempt_number = stop.attempt, stop.attempt_number


@dataclass(frozen=True)
class EndedOn:
    """For a run no eval names, the entry that a request the run was ended at ends with."""

    at: int
    """How many entries come before it."""
    before: str
    """The mark of those entries."""
    entry: WholeEntry
    """The entry, as its mark was taken of it, in digests."""
    refusal: Refuse
    """What a request that adds to it is refused with."""


@dataclass(frozen=True)
class Held:
    """A request that went on to the provider, kept until its reply is handed over."""

    run: str
    conversation: str
    named: bool
    """Whether an eval named the run."""
    by_header: bool
    """Whether a request header named the run, as the handler's `run_header` says. A sentinel that ends such a run ends every conversation in it."""
    sample_attempt: str
    """The attempt at the sample an eval names, or `""`."""
    answered: bool
    """Whether the request holds a turn of the model's: it continues one whose reply was passed on, or has an assistant's turn from before the server started or the run expired."""
    model: str
    format: Format
    """The API the request is written in, which later requests of the conversation are too."""
    stream: bool
    """Whether the request asked for its reply as a stream, which is how its client reads the reply, whatever the reply's content type says."""
    recorder: ListRecorder
    input: list[ChatMessage]
    """What the model was sent."""
    offered: Offered
    marks: list[str]
    """The request's marks, for each count of the entries the client sent, before anything was added."""
    proxy: ProxyContext
    """What the proxy said about the request."""
    store: Store
    """The sentinel's store as the request found it, its attempt's, so that a judgment that outlives its attempt writes nowhere a later attempt reads."""
    attempt: Attempt | None = None
    """The attempt at the request, for an eval that names its requests."""
    exchange: Exchange = field(default_factory=Exchange)
    """What was decided so far during the exchange, for an Inspect eval's judgment of it."""
    last: WholeEntry | None = None
    """For a run no eval names, the last entry the client sent, as its mark was taken of it, in digests, or None for a request with none, or whose last entry nothing can be added to."""
    request: Request | None = None
    """For a run no eval names, the request as the client sent it, so that a run ended meanwhile by another exchange refuses its reply when it continues the ended conversation with blocks added to its last entry."""
    binding: str = ""
    """For an eval's request, a digest that identifies the request. A request sent again under the same `x-irid` must have the same digest to count as a try of the same model call."""
    message_keys: tuple[str, ...] = ()
    """Each of the request's messages as the model is sent it (`sent_keys`): what a question before a generate compares, and what `Conversation.sent_to` counts once the request goes to the provider."""
    where: Where = field(default_factory=lambda: Where(""))
    """The call, as the record log's entries name it. For a model call paused for a person, it moves to each try the proxy passes on."""
    tried: Tried = field(default_factory=Tried)
    """The steps the request and its reply reached: the attempt's, for an eval's request, and the exchange's own otherwise, from which the record log's entries for the steps it didn't judge are written."""
    asked: Format | None = None
    """The API the proxy said the request is written in, which its reply is read as, whatever the reply's own `format` says: a compaction's reply is read as a compaction only when the request was one."""
    budget: Budget | None = None
    """The clock time left to the HTTP try that carried the request, which the judging of its reply is held to. None for a request kept by code that times nothing."""
    call: CallKey = ()
    """What tells the request's model call from every other, for the count of the calls being judged at once: a try of the same call has the same."""
    call_ids: frozenset[str] = frozenset()
    """The ids of the calls in the request as the client sent it. A Gemini reply's call without an id is given one that none of them has, as the client's next request gives it."""
    http: BeforeToolCall | None = None
    """For an HTTP exchange that is no model call, the step its request was judged as, whose call its answer is the result of. None for a model call."""

    @property
    def sent(self) -> int:
        """How many entries the client sent, before anything was added."""
        return len(self.marks) - 1

    @property
    def mark(self) -> str:
        """The mark of those entries."""
        return self.marks[-1]


@dataclass(frozen=True)
class Pinned:
    """The state that the sidecar must keep for a model call paused for a person, for however long the person takes."""

    eval_id: str
    """The eval, whose token is kept."""

    task: str
    """The eval's task, whose registration is kept."""

    run: str
    """The key of the call's run."""

    request: str
    """The request's `x-irid`. The request's attempts are kept."""

    exchanges: tuple[str, ...]
    """The proxy's ids for the exchanges of every attempt at the request. Their records are kept, because `request_result` reads them all, including those of tries before the one that asked the person."""


class State(Protocol):
    """Where the sidecar keeps runs, the requests awaiting a reply, and what was recorded for each request.

    A sidecar that runs as several processes needs them to share this, and a run that outlasts a restart needs it kept, of which only the stops are (`keep_stop`). Only the in-memory implementation exists, which hands back the objects it keeps, so the handler changes them in place. A shared implementation would also need a way to write them back.
    """

    @property
    def expiry(self) -> float:
        """How long a run is kept once nothing has named it, in seconds. The handler keeps a model call paused for a person for the same time, both while the call waits and no request names it, and after the call has ended."""
        ...

    async def run(self, key: str) -> Run:
        """The run's state, made new if none is kept. A run its eval ended is not made again: an ended run is handed back, whose `refusal` refuses every request of it."""
        ...

    def keep_stop(self, stop: Stop) -> None:
        """End the run now kept under the stop's key, which is another than the one judged if that expired meanwhile, and keep the stop for good, so that the run stays ended once its state has expired and after a restart, where the state is set up to. Nothing comes between a stop and its keeping, so this is not async."""
        ...

    def stops_kept(self) -> bool:
        """Whether every stop is kept where a crash can't lose it, once any that isn't has been tried again. No request or reply is answered with a stop until it is."""
        ...

    async def hold(self, id: str, held: Held) -> None:
        """Keep a request until its reply is handed over."""
        ...

    async def pin(self, pinned: Pinned) -> None:
        """Keep what `pinned` names past its expiry, until `unpin`. One `unpin` undoes one `pin`, so two paused calls can pin the same eval or run."""
        ...

    async def unpin(self, pinned: Pinned) -> None:
        """Undo one `pin`. Once nothing pins an entry, its expiry is counted again from now."""
        ...

    async def release(self, id: str) -> Held | None:
        """The request a reply answers, no longer kept, or None if it isn't."""
        ...

    async def peek_held(self, id: str) -> Held | None:
        """The request a reply will answer, still kept, or None if it isn't. Asking doesn't count as the request being named."""
        ...

    async def recorder(self, id: str) -> ListRecorder:
        """Where what is recorded for a request and its reply is kept, made new if none is kept."""
        ...

    async def records(self, id: str) -> list[Record] | None:
        """What was recorded for a request and its reply, or None if nothing is kept for it."""
        ...

    async def register(
        self,
        eval_id: str,
        task: str,
        facts: RegisteredTask,
        expiry: float,
        limit: int,
        *,
        token: str | None = None,
    ) -> Registered:
        """Keep a task an eval registered, in place of any it registered before, and with it the eval's secret if the registration sent one.

        The task and the secret are kept together or not at all, in one step that nothing else comes between. Were they two steps, two first registrations of an eval that sent different secrets could each keep something: one its secret, the other its task. An implementation that several processes share must keep them together too, as in one transaction.

        Args:
            eval_id: The eval's id.
            task: The task's name.
            facts: The task, the samples it runs, and those whose registration is complete.
            expiry: How long to keep it once no request has named it, in seconds.
            limit: How many registrations are kept at once, and how many evals' secrets.
            token: The secret the registration sent, which is kept if the eval has none. None for a registration that proved it holds the eval's secret.

        Returns:
            What became of it. Nothing is kept or changed unless it is `kept`.
        """
        ...

    async def registration(
        self, eval_id: str, task: str, *, renew: bool = True
    ) -> RegisteredTask | None:
        """A task an eval registered, or None if none is kept.

        Args:
            eval_id: The eval's id.
            task: The task's name.
            renew: Whether asking counts as the task being named, so it is kept for its expiry from now. False for a registration that reads the task it would replace before `register` has taken its secret, so that one refused there keeps nothing alive.
        """
        ...

    async def existing_run(self, key: str) -> Run | None:
        """The run's state, or None if none is kept. Asking counts as the run being named, so the run is kept for its expiry from now."""
        ...

    async def peek_run(self, key: str) -> Run | None:
        """The run's state, kept or ended, or None if neither is kept, renewing nothing.

        Every check of which eval a run belongs to reads the run this way first, and renews it only once the check passes. So a caller refused for naming another eval's run keeps nothing of it alive, whether the run is still kept or its eval ended it.
        """
        ...

    async def end_run(self, key: str, eval_id: str | None = None) -> bool:
        """Drop a run's state, and remember that it ended. A request or reply of the run still being judged finds it ended too.

        Args:
            key: The run's key.
            eval_id: The eval ending it, if an eval is: a run of another eval is left as it is.

        Returns:
            Whether the run was known, and the eval's if one was given: kept, or ended before.
        """
        ...

    async def end_unseen_run(self, key: str, eval_id: str) -> bool:
        """Remember that an eval's run ended before any request of it came, for as long as an ended run is remembered. A request of it that arrives late finds it ended.

        Args:
            key: The run's key.
            eval_id: The eval ending it.

        Returns:
            Whether it is remembered as ended: not if a run is kept or was ended under the key, which is left as it is.
        """
        ...

    async def attempt(self, request: str, exchange: str, eval_id: str) -> Attempt:
        """Begin a new attempt at a request an eval names, once its header has passed the check.

        Args:
            request: The eval's id for the request. A client that retries the request sends it again under the same id.
            exchange: The proxy's id for this attempt's exchange.
            eval_id: The eval the request's header named and proved.

        Returns:
            The attempt, with `tried.number` greater than that of every attempt the request has had, those no longer kept included, so that it orders the attempts as `attempts` lists them and after any a sample's run still counts.
        """
        ...

    async def forget_attempt(
        self, request: str, eval_id: str, attempt: Attempt
    ) -> None:
        """Keep an attempt at a request no longer, as if it had never begun, for a request refused before it was judged for naming another eval's run."""
        ...

    async def attempts(
        self, request: str, eval_id: str
    ) -> list[Attempt] | Dropped | None:
        """The attempts at a request of an eval in order, `Dropped` if they were kept and no longer are, or None if the eval's request was never seen.

        A request is kept under its eval and its id together. So another eval, which proves its own token and may send any id, never adds to an eval's request.
        """
        ...

    async def eval_token(self, eval_id: str, *, renew: bool = True) -> str | None:
        """The secret an eval proves its calls to the endpoint for evals and its model requests with, or None if none is kept.

        Args:
            eval_id: The eval's id.
            renew: Whether asking counts as the eval being named, so the secret is kept for its expiry from now. False to check a caller's proof first, so that one who can't prove it keeps nothing alive.
        """
        ...

    async def keep_eval_token(self, eval_id: str, token: str, limit: int) -> Registered:
        """Keep the secret an eval proves its calls and requests with, for as long as a run is kept once no call names the eval, for a registration that stores no task.

        One step, as `register` is: the check that the eval has no other secret, the check that there is room, and the keeping.

        Args:
            eval_id: The eval's id.
            token: The secret the registration sent.
            limit: How many evals' secrets are kept at once.

        Returns:
            `kept` if it is kept now or was already, which keeps it for its expiry from now; `tokens_full`; or `another_token`, which renews nothing.
        """
        ...


class MemoryState:
    """State kept in this process, and lost when it stops, but for the stops where a folder is given for them."""

    def __init__(
        self, expiry: float = RUN_EXPIRY, stops: StopsFolder | None = None
    ) -> None:
        """Create the state.

        Args:
            expiry: How long a run is kept once no request has named it, in seconds. A request still awaiting its reply, and what was recorded for a request, are kept as long.
            stops: The folder that stops are kept in, and that those of earlier servers were read from. Those stops never expire. None keeps a stop for as long as the rest of its run.
        """
        self._run_expiry = expiry
        self._stops_folder = stops
        self._stops: dict[str, list[Stop]] = {}
        for stop in stops.stops if stops is not None else ():
            self._stops.setdefault(stop.run, []).append(stop)
        self._runs = _Expiring[Run](expiry)
        self._held = _Expiring[Held](expiry)
        self._recorders = _Expiring[ListRecorder](expiry)
        # what is left of a run its eval ended: only that it ended
        self._ended = _Expiring[Run](expiry)
        # a request's id outlives its attempts, so the eval can be told they
        # were dropped and not that the request was never seen
        self._dropped = _Expiring[Dropped](expiry, limit=DROPPED_IDS)
        # numbers the attempts in the order they are begun
        self._attempts_begun = itertools.count(1)
        self._attempts = _Expiring[list[Attempt]](
            expiry,
            dropped=lambda key, attempts: self._dropped.put(
                key, Dropped(attempts[-1].eval_id if attempts else None)
            ),
        )
        # each registration has an expiry of its own, and there are few, so
        # they are swept whole
        self._tasks: dict[tuple[str, str], tuple[float, float, RegisteredTask]] = {}
        self._pinned_tasks: Counter[tuple[str, str]] = Counter()
        self._tokens = _Expiring[str](expiry)

    @property
    def expiry(self) -> float:
        return self._run_expiry

    async def run(self, key: str) -> Run:
        run = self._runs.get(key) or self._ended.get(key) or self._stopped(key)
        if run is None:
            run = Run()
            self._runs.put(key, run)
        return run

    def _stopped(self, key: str) -> Run | None:
        # a run that has expired, or that an earlier server had, as its stops
        # leave it
        stops = self._stops.get(key)
        if stops is None:
            return None
        run = _run_of(stops)
        self._runs.put(key, run)
        return run

    def keep_stop(self, stop: Stop) -> None:
        run = self._runs.peek(stop.run)
        if run is not None:
            run.end(stop)
        if self._stops_folder is not None:
            self._stops.setdefault(stop.run, []).append(stop)
            self._stops_folder.keep(stop)
        elif run is None and self._ended.get(stop.run) is None:
            # The run expired while it was judged. One that its eval ended is
            # kept as that end alone, for as long again.
            self._runs.put(stop.run, _run_of([stop]))

    def stops_kept(self) -> bool:
        return self._stops_folder is None or self._stops_folder.kept()

    async def hold(self, id: str, held: Held) -> None:
        self._held.put(id, held)

    async def release(self, id: str) -> Held | None:
        return self._held.pop(id)

    async def peek_held(self, id: str) -> Held | None:
        return self._held.peek(id)

    async def pin(self, pinned: Pinned) -> None:
        self._runs.pin(pinned.run)
        self._tokens.pin(pinned.eval_id)
        self._attempts.pin(_eval_key(pinned.request, pinned.eval_id))
        for exchange in pinned.exchanges:
            self._recorders.pin(exchange)
        self._pinned_tasks[(pinned.eval_id, pinned.task)] += 1

    async def unpin(self, pinned: Pinned) -> None:
        self._runs.unpin(pinned.run)
        self._tokens.unpin(pinned.eval_id)
        self._attempts.unpin(_eval_key(pinned.request, pinned.eval_id))
        for exchange in pinned.exchanges:
            self._recorders.unpin(exchange)
        task = (pinned.eval_id, pinned.task)
        self._pinned_tasks[task] -= 1
        if self._pinned_tasks[task] <= 0:
            del self._pinned_tasks[task]
            kept = self._tasks.get(task)
            if kept is not None:
                # no longer pinned, so its expiry is counted again from now
                self._tasks[task] = (time.monotonic(), kept[1], kept[2])

    async def recorder(self, id: str) -> ListRecorder:
        recorder = self._recorders.get(id)
        if recorder is None:
            recorder = ListRecorder()
            self._recorders.put(id, recorder)
        return recorder

    async def records(self, id: str) -> list[Record] | None:
        recorder = self._recorders.get(id)
        return recorder.records if recorder is not None else None

    async def register(
        self,
        eval_id: str,
        task: str,
        facts: RegisteredTask,
        expiry: float,
        limit: int,
        *,
        token: str | None = None,
    ) -> Registered:
        # Nothing is awaited from the first check to the last write, so
        # nothing comes between them.
        self._expire_tasks()
        refused = self._token_refused(eval_id, token, limit)
        if refused is not None:
            return refused
        if (eval_id, task) not in self._tasks and len(self._tasks) >= limit:
            return "full"
        self._tasks[(eval_id, task)] = (time.monotonic(), expiry, facts)
        if token is not None:
            self._tokens.put(eval_id, token)
        return "kept"

    async def registration(
        self, eval_id: str, task: str, *, renew: bool = True
    ) -> RegisteredTask | None:
        self._expire_tasks()
        kept = self._tasks.get((eval_id, task))
        if kept is None:
            return None
        _, expiry, facts = kept
        if renew:
            self._tasks[(eval_id, task)] = (time.monotonic(), expiry, facts)
        return facts

    async def existing_run(self, key: str) -> Run | None:
        return self._runs.get(key)

    async def peek_run(self, key: str) -> Run | None:
        return self._runs.peek(key) or self._ended.peek(key) or self._stopped(key)

    async def end_run(self, key: str, eval_id: str | None = None) -> bool:
        # a run never seen is left as it is, rather than refused from then
        # on; and another eval ending the run keeps nothing alive
        kept = await self.peek_run(key)
        if kept is None or eval_id not in (None, kept.eval_id):
            return False
        run = self._runs.pop(key)
        if run is None:
            # ended before: ending it again renews what is left of it
            self._ended.get(key)
            return True
        run.closed = True
        if run.refusal is None:
            # held by any request or reply of the run still being judged
            run.refusal = SAMPLE_ENDED
        if self._ended.get(key) is None:
            self._ended.put(
                key, Run(refusal=run.refusal, closed=True, eval_id=run.eval_id)
            )
        return True

    async def end_unseen_run(self, key: str, eval_id: str) -> bool:
        if await self.peek_run(key) is not None:
            return False
        ended = Run(refusal=SAMPLE_ENDED, closed=True, eval_id=eval_id)
        self._ended.put(key, ended)
        return True

    async def attempt(self, request: str, exchange: str, eval_id: str) -> Attempt:
        key = _eval_key(request, eval_id)
        attempts = self._attempts.get(key)
        if attempts is None:
            attempts = list[Attempt]()
            self._attempts.put(key, attempts)
        attempt = Attempt(exchange, eval_id)
        # Its place among the request's attempts, as `attempts` lists them.
        # Counted over every attempt this state begins, so that an attempt
        # begun after the request's earlier ones were forgotten, which its
        # sample's run still counts, comes after them too.
        attempt.tried.number = next(self._attempts_begun)
        attempts.append(attempt)
        return attempt

    async def forget_attempt(
        self, request: str, eval_id: str, attempt: Attempt
    ) -> None:
        key = _eval_key(request, eval_id)
        attempts = self._attempts.peek(key)
        if attempts is None:
            return
        # by identity, as two attempts may hold the same values
        attempts[:] = [kept for kept in attempts if kept is not attempt]
        if not attempts:
            self._attempts.pop(key)
        # an eval waiting on the attempt looks again, and finds it gone
        attempt.settled.set()

    async def attempts(
        self, request: str, eval_id: str
    ) -> list[Attempt] | Dropped | None:
        key = _eval_key(request, eval_id)
        attempts = self._attempts.get(key)
        if attempts is not None:
            return attempts
        return self._dropped.get(key)

    async def eval_token(self, eval_id: str, *, renew: bool = True) -> str | None:
        return self._tokens.get(eval_id) if renew else self._tokens.peek(eval_id)

    async def keep_eval_token(self, eval_id: str, token: str, limit: int) -> Registered:
        refused = self._token_refused(eval_id, token, limit)
        if refused is not None:
            return refused
        self._tokens.put(eval_id, token)
        return "kept"

    def _token_refused(
        self, eval_id: str, token: str | None, limit: int
    ) -> Registered | None:
        # why a registration's secret can't be kept, or None if it can, or
        # the registration sent none; read without renewing, so a caller
        # with another secret keeps nothing alive
        if token is None:
            return None
        kept = self._tokens.peek(eval_id)
        if kept is None:
            return "tokens_full" if self._tokens.count() >= limit else None
        if not hmac.compare_digest(token.encode(), kept.encode()):
            return "another_token"
        return None

    def _expire_tasks(self) -> None:
        now = time.monotonic()
        for key, (used, expiry, _) in list(self._tasks.items()):
            if now - used >= expiry and key not in self._pinned_tasks:
                del self._tasks[key]


def _run_of(stops: Sequence[Stop]) -> Run:
    run = Run(only_end=True)
    for stop in stops:
        # in whatever order the servers' files have them
        run.end(stop)
    return run


def _eval_key(id: str, eval_id: str) -> str:
    # An ID is scoped to its eval, even if either string contains a separator.
    return json.dumps([eval_id, id])


class RefusedSampleAttempts:
    """The latest authenticated attempt seen before an eval's sample has a run."""

    def __init__(self, expiry: float) -> None:
        self._attempts = _Expiring[tuple[int, str]](expiry)

    def remember(self, sample: InspectSample) -> None:
        """Keep the first ID at the highest number for this eval and sample. Another refusal of that same attempt renews its expiry."""
        key = _eval_key(sample.sample_uuid, sample.eval_id)
        previous = self._attempts.peek(key)
        seen = (sample.attempt_number, sample.attempt)
        if previous is None or seen == previous or sample.attempt_number > previous[0]:
            self._attempts.put(key, seen)

    def sweep(self) -> int:
        """Drop what has expired, for a handler whose requests no longer come here, and return how many attempts are still remembered."""
        return self._attempts.count()

    def take(self, sample: InspectSample) -> tuple[int, str] | None:
        """Transfer the remembered ordering to the run when this eval claims it."""
        return self._attempts.pop(_eval_key(sample.sample_uuid, sample.eval_id))


class SampleNumbers:
    """How many entries of the record log each sample has had, and each run no eval names, so that a reader can tell whose entry is missing. A count is dropped once no entry has been about its sample for as long as a run is kept, so that a long-running sidecar doesn't keep one for every sample it ever saw; a sample written about after that is counted afresh, from 1, and each count says the log's number for the entry it began at."""

    def __init__(self, expiry: float) -> None:
        self._counts = _Expiring[tuple[int, int]](expiry)

    def next(self, eval_id: str | None, sample: str, sequence: int) -> tuple[int, int]:
        """Count one more entry about a sample.

        Args:
            eval_id: The eval that names the sample, or None for a run no eval names.
            sample: The sample's `sample_uuid`, or the run's key where no eval names it.
            sequence: The entry's number in the log.

        Returns:
            The entry's number among the sample's entries in its count, from 1, and the log's number for the entry the count began at.
        """
        key = json.dumps([eval_id, sample])
        counted = self._counts.get(key)
        number, began = (
            (1, sequence) if counted is None else (counted[0] + 1, counted[1])
        )
        self._counts.put(key, (number, began))
        return number, began


class _Expiring(Generic[V]):
    # oldest use first, so what has expired is always at the front
    def __init__(
        self,
        expiry: float,
        *,
        limit: int | None = None,
        dropped: Callable[[str, V], None] | None = None,
    ) -> None:
        self._expiry = expiry
        self._limit = limit
        self._dropped = dropped
        self._kept: OrderedDict[str, tuple[float, V]] = OrderedDict()
        self._pinned: Counter[str] = Counter()

    def pin(self, key: str) -> None:
        # A pinned entry is kept past its expiry. It stays pinned until it has
        # been unpinned as many times as it was pinned.
        self._pinned[key] += 1

    def unpin(self, key: str) -> None:
        self._pinned[key] -= 1
        if self._pinned[key] <= 0:
            del self._pinned[key]
            kept = self._kept.get(key)
            if kept is not None:
                # no longer pinned, so its expiry is counted again from now
                self.put(key, kept[1])

    def get(self, key: str) -> V | None:
        self.sweep()
        kept = self._kept.get(key)
        if kept is None:
            return None
        self.put(key, kept[1])
        return kept[1]

    def peek(self, key: str) -> V | None:
        # what `get` gives, without counting as a use
        self.sweep()
        kept = self._kept.get(key)
        return kept[1] if kept is not None else None

    def put(self, key: str, value: V) -> None:
        # swept here too: what is only ever put, such as a request whose reply
        # never comes, would otherwise be kept for good
        self.sweep()
        self._kept[key] = (time.monotonic(), value)
        self._kept.move_to_end(key)
        if self._limit is not None and len(self._kept) > self._limit:
            self._kept.popitem(last=False)

    def pop(self, key: str) -> V | None:
        self.sweep()
        kept = self._kept.pop(key, None)
        return kept[1] if kept is not None else None

    def count(self) -> int:
        self.sweep()
        return len(self._kept)

    def sweep(self) -> None:
        now = time.monotonic()
        # The loop looks at each entry at most once, because a pinned entry is
        # moved to the back.
        for _ in range(len(self._kept)):
            key, (used, value) = next(iter(self._kept.items()))
            if now - used < self._expiry:
                return
            if key in self._pinned:
                # A pinned entry is kept. It is marked as used now and moved
                # to the back, so that the loop goes on to the entries after it.
                self._kept[key] = (now, value)
                self._kept.move_to_end(key)
                continue
            self._kept.pop(key)
            if self._dropped is not None:
                self._dropped(key, value)
