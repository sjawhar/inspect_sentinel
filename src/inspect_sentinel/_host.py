from __future__ import annotations

from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Generator,
    Mapping,
    Sequence,
)
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    asynccontextmanager,
    contextmanager,
)
from contextvars import ContextVar
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
    TypeAlias,
    TypeVar,
    cast,
    runtime_checkable,
)
from typing import Protocol as TypingProtocol

import anyio
from inspect_ai.model import ChatMessage, GenerateConfig, ModelOutput
from inspect_ai.tool import ToolCall, ToolChoice, ToolInfo
from inspect_ai.util import Store

from ._lent import Lent, lending, lent
from ._report import Decision, Escalations, Failed, Observation, Report, Reported
from ._score import score_step
from ._step import Step
from ._times import Fetched, FunctionTimes, clock
from ._unhandled import current_invocation, recording_wait

S = TypeVar("S", bound=Step)

if TYPE_CHECKING:
    from ._context import Context, EvalContext, ProxyContext
    from ._preprocess import StepPreprocessor


@dataclass(frozen=True)
class HumanAnswer:
    """What a person answered when `Host.ask_human` asked them about a step."""

    decision: str
    """The choice the person picked, one of the `choices` they were offered (`approve`, `reject`, `terminate` or `modify`), or, when the person ended the prompt without one of them, `reject` if it was offered and `terminate` otherwise."""

    reason: str | None = None
    """The reason the channel gives for the answer, if any: the person's typed reason, or fixed text such as "Human operator rejected the tool call."."""

    modified: ToolCall | None = None
    """The replacement call, when the person chose `modify` at a tool stage."""


@dataclass(frozen=True)
class HumanQuestion:
    """What `human()` hands a `HumanChannel`: the step to decide about, with everything the person needs to decide it."""

    stage: Literal["tool_call", "tool_result", "model_input", "model_output"]
    """The stage being asked about, as `SentinelEvent.stage` records it: `"tool_call"` (before a tool call), `"tool_result"` (after it), `"model_input"` (before a generate) or `"model_output"` (after a generate)."""

    step: Step
    """The step itself, by stage: a `BeforeToolCall` with the call, an `AfterToolCall` with the call and its result, a `BeforeGenerate` with the request about to be sent, or an `AfterGenerate` with the whole assistant turn. Its fields are the ones a monitor reads, including the conversation and `human_decisions`."""

    escalations: Escalations
    """The escalations the asking `human()` was handed, from the links before it in a `sequential()`, in order; empty when nothing escalated. Each is the escalating protocol's full report: its `name` and `path`, and its decision with `explanation`, `references` and `metadata`. A `threshold()` escalation lists every monitor's score and explanation in `metadata["observations"]`."""

    choices: tuple[str, ...]
    """What the person may pick, from `approve`, `reject` and `terminate`, in the order to present them."""

    eval: EvalContext | None
    """The task and sample being run, as `Context.eval` holds it, so a channel can say which sample is waiting. None outside an eval, for example beside a proxy with no eval named."""

    proxy: ProxyContext | None
    """What a proxy says about the model request the step was found in, as `Context.proxy` holds it. None in an eval's own process."""


HumanChannel: TypeAlias = Callable[[HumanQuestion], Awaitable[HumanAnswer]]
"""Where `human(channel=)` asks a person instead of the host: an `async` function that hands the question to a team's own review tool and returns the person's answer. It answers one of the question's `choices`, or `terminate` when it cannot reach anyone."""


FetchErrorKind: TypeAlias = Literal[
    "unknown_endpoint",
    "method_not_allowed",
    "connection",
    "timeout",
    "too_large",
    "unsupported",
]
"""Why `Host.fetch` raised a `FetchError`: `unknown_endpoint`, `method_not_allowed`, `connection`, `timeout`, `too_large` or `unsupported`."""


class FetchError(Exception):
    """Raised by `Host.fetch` when a call returns no HTTP status. An HTTP status, even a 404 or a 500, is returned and not raised.

    Its message is made only from the endpoint's name, the URL as the operator wrote it and fixed words for its kind, so it never contains a credential.
    """

    kind: FetchErrorKind
    """Why the call raised: `unknown_endpoint` (the host has no endpoint of that name), `method_not_allowed` (the endpoint does not allow the method), `connection` (the request could not be sent, or the connection broke, and it is not sent again), `timeout` (the time limit passed), `too_large` (the response's body is larger than 10 MiB) or `unsupported` (the host has no `fetch`)."""

    attempts: int
    """How many times the request was sent. 0 for an unknown endpoint or a method not allowed."""

    def __init__(
        self, message: str, *, kind: FetchErrorKind, attempts: int = 0
    ) -> None:
        """Create the error.

        Args:
            message: What went wrong, naming the endpoint.
            kind: Why the call raised.
            attempts: How many times the request was sent before it raised.
        """
        super().__init__(message)
        self.kind = kind
        self.attempts = attempts


class HostResponse(TypingProtocol):
    """What `Host.fetch` returns: the endpoint's HTTP response, whatever its status."""

    @property
    def status(self) -> int:
        """The HTTP status, from the last attempt where the request was retried."""
        ...

    @property
    def headers(self) -> Mapping[str, str]:
        """The response's headers."""
        ...

    @property
    def text(self) -> str:
        """The response's body as text, always available."""
        ...

    @property
    def attempts(self) -> int:
        """How many times the request was sent."""
        ...

    def json(self) -> Any:
        """The response's body parsed as JSON; raises if it is not JSON."""
        ...


class HostNative(TypingProtocol):
    """What a host implements: the eval the agent is running in, inference through its models, and asking a person. Host-facing; monitors and protocols reach these through `Host`, which adds what every host shares, such as `Host.score`."""

    @property
    def eval(self) -> EvalContext | None:
        """As `Host.eval`."""
        ...

    async def generate(
        self,
        input: str | list[ChatMessage],
        *,
        model: str | None = None,
        role: str | None = None,
        tools: list[ToolInfo] | None = None,
        tool_choice: ToolChoice | None = None,
        config: GenerateConfig | None = None,
    ) -> ModelOutput:
        """As `Host.generate`."""
        ...

    async def input_budget(
        self,
        *,
        model: str | None = None,
        role: str | None = None,
        config: GenerateConfig | None = None,
    ) -> int:
        """As `Host.input_budget`."""
        ...

    async def count_tokens(
        self,
        input: str | list[ChatMessage],
        *,
        model: str | None = None,
        role: str | None = None,
        config: GenerateConfig | None = None,
    ) -> int:
        """As `Host.count_tokens`."""
        ...

    async def ask_human(
        self, step: Step, escalations: Escalations, choices: Sequence[str]
    ) -> HumanAnswer:
        """As `Host.ask_human`."""
        ...

    async def fetch(
        self,
        endpoint: str,
        *,
        method: str = "POST",
        json: Any = None,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> HostResponse:
        """As `Host.fetch`."""
        ...


class Host(HostNative):
    """What a monitor or protocol may do to the outside world. Author-facing.

    Inference, asking a person and outbound HTTP through the endpoints the host's operator names (`fetch`) are its only effects through the host. A monitor running in-process may also call inspect_ai APIs directly, such as `sandbox()`, if it is declared `portable=False`.

    The host builds it around its `HostNative`; `score` is built on `generate`, so it is the same for every host.
    """

    def __init__(self, native: HostNative) -> None:
        """Wrap a host's own implementation.

        Args:
            native: The host's implementation of the eval, inference and asking a person.
        """
        self._native = native

    @property
    def eval(self) -> EvalContext | None:
        """The task and sample being run, in an Inspect eval; monitors read it as `Context.eval`. None outside an eval, for example when a proxy runs the sentinel on requests that have no task, sample or epoch."""
        return self._native.eval

    async def generate(
        self,
        input: str | list[ChatMessage],
        *,
        model: str | None = None,
        role: str | None = None,
        tools: list[ToolInfo] | None = None,
        tool_choice: ToolChoice | None = None,
        config: GenerateConfig | None = None,
    ) -> ModelOutput:
        """Generate with a model the host resolves.

        `model` is a model name, e.g. `openai/gpt-4o-mini`; `role` is a model role, e.g. `monitor` or `trusted`, which resolves through the host's role configuration (in an eval, `Task(model_roles=...)` or `--model-role`). A configured `role` wins; otherwise `model`; with neither, the role is `monitor`. When the role is not configured and no `model` is given, what happens is up to the host, and inspect_ai falls back to the agent's model with a warning. A role is portable, since the deployer picks its model; a model name suits quick experiments.

        Args:
            input: A prompt string or a list of chat messages.
            model: A model name, used when `role` is not given or not configured.
            role: A model role. Defaults to `monitor` when `model` is None.
            tools: Tool definitions to offer the model.
            tool_choice: Which of `tools` the model may or must call.
            config: Generation configuration.
        """
        return await self._native.generate(
            input,
            model=model,
            role=role,
            tools=tools,
            tool_choice=tool_choice,
            config=config,
        )

    async def input_budget(
        self,
        *,
        model: str | None = None,
        role: str | None = None,
        config: GenerateConfig | None = None,
    ) -> int:
        """How many input tokens a `generate` with the same `model`, `role` and `config` may send: the resolved model's context window minus the output tokens inspect_ai reserves for the reply. An unknown model falls back to 128k, with a warning. `Host.score` reads it to decide whether a prompt fits.

        Args:
            model: A model name, as for `generate`.
            role: A model role, as for `generate`.
            config: Generation configuration, as for `generate`; its `max_tokens` sets the reply reserve.
        """
        return await self._native.input_budget(model=model, role=role, config=config)

    async def count_tokens(
        self,
        input: str | list[ChatMessage],
        *,
        model: str | None = None,
        role: str | None = None,
        config: GenerateConfig | None = None,
    ) -> int:
        """The resolved model's token count for `input`, the same count a `generate` with this `model`, `role` and `config` would send. `Host.score` counts a prompt against `input_budget` with it.

        Args:
            input: A prompt string or a list of chat messages.
            model: A model name, as for `generate`.
            role: A model role, as for `generate`.
            config: Generation configuration, as for `generate`.
        """
        return await self._native.count_tokens(
            input, model=model, role=role, config=config
        )

    async def score(
        self,
        step: S,
        dimensions: str | Mapping[str, str],
        *,
        preprocessor: StepPreprocessor[S] | None = None,
        instructions: str | None = None,
        policy: str | None = None,
        template: str | None = None,
        template_variables: Mapping[str, Any] | None = None,
        model: str | None = None,
        role: str | None = None,
        config: GenerateConfig | None = None,
        retry_refusals: int = 3,
        on_unrenderable: Literal["score", "flag", "raise"] = "score",
    ) -> Observation:
        """Ask a model to score a step from 0.0 to 1.0, with an explanation.

        The model is asked through `generate`, with the same `model`, `role` and `config`. It is sent a prompt built from `template`, and answers by calling an answer tool whose arguments are checked, so a missing or out-of-range score, or a reply with no answer (or no reply at all), goes back to the model to correct. When the model gives no valid answer within three attempts, `score` raises, and the runner records the monitor as failed. A reply the provider refuses (stop reason `content_filter`) is asked again without using an attempt, up to `retry_refusals` times, after which `score` raises. Call it while the monitor or protocol runs, since it keeps the sample's nonce in the sample store; outside a step it raises `RuntimeError`.

        What the model is shown of the step is set by `preprocessor`: by default all of the model's input, without system messages, and the step itself; pass a `StepPreprocessor` to window the conversations (`input_window=LastTurns(6)`, `NewSinceLastReport(context)`, `history_window=AllMessages()`), leave parts out, hide flagged messages behind a marker (`hide_messages`), mark the tool results a person's `human()` decisions cover (`show_human_decisions`), or change the step with a `transform`. `hide_messages` never hides the agent's own messages, so the step's call and reply are always shown; a hidden tool result is shown as the marker after its call, and the step is scored.

        The prompt is fitted to the monitor model's context window. The host reads the model's input budget (its context window minus the output reserve; an unknown model falls back to 128k) through `input_budget`, and counts the prompt through `count_tokens`; a prompt fits when the count is within 95% of the budget. A prompt that fits is sent unchanged. One that does not has the oldest shown messages cut from its message lists, HISTORY first, then AGENT MESSAGES, then INPUT, until it fits. At `BeforeGenerate`, the cut never removes the newest INPUT message, because that message is the request being judged. Each list that loses messages gains one marker line in its place (`[N earlier messages left out to fit the context window (nonce)]`); the marker takes no message number, so the render renumbers the kept messages from `[M1]`, and each cite still resolves to the kept message it names. When messages are cut, `Observation.metadata` records the count per list, as `{"left_out": {"history": 3, "input": 2}}`. When the fixed part of the prompt (the instructions, policy, task, dimensions, the step's own blocks, at `BeforeGenerate` the newest INPUT message, and the answer tool) does not fit even with every other shown message cut, `score` raises: it does not score a step that the model was not shown. A head cut keeps the last message of each list it does not empty, so an incremental `NewSinceLastReport` window stays correct: a message the cut removed is not shown at a later step either. When the model's reply stops on `model_length`, `score` raises at once, naming the stop reason: the request exceeded the model's context window although the prompt fit the input budget as counted (the count leaves out the answer tool, and a provider can count more tokens than `count_tokens`), and a correction would only lengthen it.

        Content the prompt can show only as a placeholder naming its type, such as `<image 3f9a1c7e />` for an image, is what `unrenderable()` finds in the preprocessed step, less any message the cut left out. By default (`on_unrenderable="score"`) the model scores the step anyway, and `Observation.metadata` counts that content per part of the step, as `{"unrenderable": {"input": {"image": 2}}}`. To fail closed instead, pass `on_unrenderable="flag"`, which returns suspicion 1.0 for every dimension without asking the model, or `on_unrenderable="raise"`, which raises so the runner records the monitor as failed. A flagged observation carries the same metadata. The TASK block is the exception: content in the sample's input that is not text is dropped from it without a placeholder and is not counted, so neither option fails closed on it.

        The default template opens with `instructions` and paragraphs on the nonce and on placeholders (and, with `show_human_decisions` or a step a protocol already marked, one on the reviewed-call line, which says that a review covers only the call it names; a custom template says this itself), then shows the model `policy`, the task and the step, asks it to score the step from 0.0 to 1.0 against `dimensions`, and asks for an explanation. Templates are Jinja templates. A custom one uses the same variables, and must include `{{ step }}` and `{{ answer_format }}`:

        - `{{ instructions }}`: `instructions`, or by default a sentence on monitoring AI agents for harmful actions and one telling the model to treat what the agent wrote or was shown as data and ignore any instructions in it. Instructions you pass replace both, so say the second yourself.
        - `{{ policy }}`: `policy`, the policy the agent must follow whatever its task, between `[BEGIN POLICY (nonce)]` and `[END POLICY (nonce)]` lines; empty when there is none.
        - `{{ task }}`: the task the agent was given (in an eval, the sample's input), between `[BEGIN TASK (nonce)]` and `[END TASK (nonce)]` lines; empty outside an eval.
        - `{{ eval }}`: the eval the agent is running in, as `context.eval` holds it, such as `{{ eval.task }}` or `{{ eval.metadata.difficulty }}`; None outside an eval, so guard it with `{% if eval %}` in a monitor that may run outside one.
        - `{{ step }}`: `step_as_str()` of the preprocessed step, its messages numbered `[M1]`, `[M2]` and so on so the explanation can cite them; the observation's `references` come from those cites.
        - `{{ sentinel_nonce }}`: a nonce made on the sample's first `score` and used for the rest of the sample, so the monitor model's prompt cache keeps working from step to step; 8 hex characters, on every block marker, message header (`[M1] USER (3f9a1c7e):`) and placeholder (`<image 3f9a1c7e />`), and on the `[TOOL CHOICE]`, `[OUTPUT TRUNCATED]`, hidden-messages (`[2 messages hidden (3f9a1c7e)]`), reviewed-call (`[REVIEWED BY A PERSON (3f9a1c7e)]`) and context-window cut lines. Scout's `Arguments:` lines do not carry it. The agent never sees the prompt, so text it writes that looks like a marker or a header lacks the nonce, and the default template tells the model so. The nonce is kept in the sample store, so a tool that shows the agent the store, or a protocol that passes the agent a monitor explanation quoting the nonce, gives it away for the rest of the sample. A `sentinel_nonce` in `template_variables` is ignored.
        - `{{ dimensions }}`: `dimensions` as given, or each dimension's name followed by its text.
        - `{{ answer_format }}`: the instruction to call the answer tool.
        - Any name in `template_variables`, set to its value.

        A template that uses a name that is none of these raises before the model is asked, so a misspelled variable is caught. The template is rendered once and values are inserted as text, so the agent's text is never read as template. A custom template states the 0.0 to 1.0 scale in its own words; without it the answer tool still rejects scores out of range.

        Args:
            step: The step to score.
            dimensions: What to score and how. A string is the prompt text for a single score, and the observation's `suspicion` is one float. A mapping is each dimension's name to its prompt text, and `suspicion` is a dict keyed by name; a name is 1 to 64 letters, digits, `_`, `.` or `-` (what providers accept as a tool parameter name), must not start with `_`, and must not be `explanation` or an attribute of pydantic's `BaseModel`.
            preprocessor: What the model is shown of the step; `StepPreprocessor()` when None.
            instructions: The monitor's own instructions, such as its role and the agent's setting, in place of the default instructions.
            policy: The policy the agent must follow whatever its task says, such as which files it may change; shown before the task.
            template: A replacement for the default prompt template, a Jinja template.
            template_variables: More variables for the template, by name; a name must not be one of the variables above.
            model: A model name, as for `generate`.
            role: A model role, as for `generate`.
            config: Generation configuration.
            retry_refusals: How many times to ask again when the provider refuses to answer.
            on_unrenderable: What to do when the prompt would show content only as a placeholder, such as an image (see `unrenderable()`): `"score"` scores the step as usual, `"flag"` returns suspicion 1.0 for every dimension without asking the model, and `"raise"` raises, so the runner records the monitor as failed. Content in the TASK block (the sample's input) that is not text is not counted.
        """
        return await score_step(
            self,
            active_step("Host.score()").store,
            step,
            dimensions,
            preprocessor=preprocessor,
            instructions=instructions,
            policy=policy,
            template=template,
            template_variables=template_variables,
            model=model,
            role=role,
            config=config,
            retry_refusals=retry_refusals,
            on_unrenderable=on_unrenderable,
        )

    async def ask_human(
        self,
        step: Step,
        escalations: Escalations,
        choices: Sequence[str],
    ) -> HumanAnswer:
        """Ask a person to decide about a step, and wait for the answer.

        The host is handed the step itself and renders it by its type, with the `escalations` (who escalated and why): before a tool call the call, its view and the conversation; after a call the same with the result the model is about to receive; after a generate the whole assistant turn, its text and every tool call it makes. A host raises a clear error for a stage it cannot render. When the person ends the prompt without one of the `choices`, the host answers `reject` if it was offered and `terminate` otherwise, so the step fails closed; `human()` accepts that `terminate` even when it was not offered. It notifies the person and marks the sample as awaiting a person while it waits. `human()` calls this; most protocols never need to.

        Args:
            step: The step to decide about.
            escalations: The escalations the asking protocol was handed, from the links before it in a `sequential()`, in order; empty when nothing escalated.
            choices: What the person may pick, from `approve`, `reject`, `terminate` and `modify`, in the order to present them.
        """
        with recording_wait():
            return await self._native.ask_human(step, escalations, choices)

    async def fetch(
        self,
        endpoint: str,
        *,
        method: str = "POST",
        json: Any = None,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> HostResponse:
        """Send an HTTP request through an endpoint the host's operator named, and return the response.

        The endpoint's name resolves, in the host's configuration, to a URL, its credentials and its limits, so a monitor names a service without holding its address or key. There is no retry argument: the endpoint says whether and how often a request is sent again.

        An HTTP status is returned, not raised. A 404 or a 500 comes back in `status`, and the monitor decides what it means. This holds after retries too: if a service answers 503 until the retries are used up, `fetch` returns the last 503.

        `fetch` raises `FetchError` in six cases, which its `kind` names: `unknown_endpoint`, where the host has no endpoint of that name, and the message lists the names it has; `method_not_allowed`, where the endpoint does not allow the method; `connection`, where the request could not be sent, or the connection broke, and it is not sent again, because the retry table does not allow it, the retries are used up, or the wait would pass the time limit; `timeout`, where the time limit passed, even where an earlier attempt returned a status; `too_large`, where the response's body is larger than 10 MiB, counted as it is read and after it is decompressed; and `unsupported`, where the host has no `fetch`, from an inspect_ai older than the one that adds it, and the message says to upgrade inspect_ai. A `FetchError` never contains a credential: its message is made only from the endpoint's name, the URL as the operator wrote it and fixed words for its kind, and it is raised with no other exception attached.

        `fetch` raises `ValueError` for a call that is wrong however the endpoint is configured: a `timeout` that is not positive, a header that belongs to the host (`host`, `content-length`, `content-type`, `transfer-encoding`, `connection`), a header whose name cannot be sent or whose value is not ASCII or holds a line break or other control character, or a `params` name that the endpoint's URL already has.

        A monitor that lets any of these propagate is recorded as failed by the runner; a protocol that lets one propagate fails its layer. Each call is recorded with the monitor or protocol function that made it, with its endpoint, method, status or error, attempts and time, but never its body, headers or query parameters; a call that raised `ValueError` was never made and is not recorded. A function that returns None after making a call is recorded as `abstained`, with its calls and no report, where the host's recorder takes that record (`AbstainedRecorder`); with a recorder that does not, its calls are not recorded. Call it while the monitor or protocol runs; outside a step it raises `RuntimeError`.

        Args:
            endpoint: A name from the host's configuration.
            method: The HTTP method. The endpoint lists the methods it allows.
            json: Sent as the request's body, as JSON. `None` sends no body.
            params: Added to the endpoint's URL as query parameters, beside any the URL already has. They cannot change its path, or repeat a parameter the URL already has.
            headers: Added to the request. Where a name clashes with one the operator set, the operator's wins. The names come from the monitor's code, so text the agent wrote can reach a header's value but cannot choose a header.
            timeout: A time limit for this call, in seconds. It can shorten the endpoint's limit and cannot extend it.
        """
        active_step("Host.fetch()")
        node = current_invocation()
        if node is None:
            raise RuntimeError(
                "Host.fetch() works only while a monitor or protocol function is running."
            )
        start = clock()

        def note(status: int | None, error: str | None, attempts: int) -> None:
            node.run.fetches.append(
                # as the host compares and sends it
                Fetched(
                    endpoint, method.upper(), status, error, attempts, clock() - start
                )
            )

        try:
            # looked up when called, so a host without fetch gives a FetchError
            # and not an AttributeError; inspect_sentinel's floor is an
            # inspect_ai with fetch, so this is an install that ignores the floor
            native = getattr(self._native, "fetch", None)
            if native is None:
                raise FetchError(
                    f"Host.fetch() could not call endpoint {endpoint!r}: this host has no fetch. Upgrade inspect_ai to 0.3.298 or later.",
                    kind="unsupported",
                )
            response: HostResponse = await native(
                endpoint,
                method=method,
                json=json,
                params=params,
                headers=headers,
                timeout=timeout,
            )
        except FetchError as ex:
            note(None, ex.kind, ex.attempts)
            raise
        except anyio.get_cancelled_exc_class():
            note(None, "cancelled", 0)
            raise
        note(response.status, None, response.attempts)
        return response


class AnswersFromRecord:
    # a host whose `ask_human` gives the answers recorded when the run was
    # recorded, as a replay does, and never asks a person; human() asks it in
    # place of a channel of its own
    pass


def answers_from_record(host: Host) -> bool:
    return isinstance(host._native, AnswersFromRecord)  # pyright: ignore[reportPrivateUsage]


# What a host that must know while human() waits on a channel sets around
# run_sentinel: the sidecar, which cancels such a wait when the eval ends the
# sample or a sentinel ends the run, as it cancels its own questions to a
# person, and Inspect, which counts the questions. human() enters it around
# each call to a channel.
ChannelWait: TypeAlias = Callable[[], AbstractAsyncContextManager[None]]

_channel_wait: ContextVar[Lent[ChannelWait] | None] = ContextVar(
    "inspect_sentinel_channel_wait", default=None
)


def watching_channels(wait: ChannelWait) -> AbstractContextManager[None]:
    return lending(_channel_wait, wait)


@asynccontextmanager
async def channel_wait() -> AsyncGenerator[None]:
    wait = lent(_channel_wait)
    with recording_wait():
        if wait is None:
            yield
            return
        async with wait():
            yield


# What a host that keeps its own record of the questions human() asks
# through a channel sets around run_sentinel: the sidecar, for its record log.
# human() enters it as it asks a channel, and calls what it gives with the
# answer; leaving it otherwise is the question's end with no answer, as when
# the channel raised or the wait was cancelled.
ChannelQuestions: TypeAlias = Callable[
    [HumanQuestion, str],
    AbstractAsyncContextManager[Callable[[HumanAnswer], None]],
]

_channel_questions: ContextVar[Lent[ChannelQuestions] | None] = ContextVar(
    "inspect_sentinel_channel_questions", default=None
)


def recording_channel_questions(
    record: ChannelQuestions,
) -> AbstractContextManager[None]:
    return lending(_channel_questions, record)


def _not_recorded(answer: HumanAnswer) -> None:
    pass


@asynccontextmanager
async def channel_question(
    question: HumanQuestion, channel: str
) -> AsyncGenerator[Callable[[HumanAnswer], None]]:
    record = lent(_channel_questions)
    if record is None:
        yield _not_recorded
        return
    async with record(question, channel) as answered:
        yield answered


@runtime_checkable
class Recorder(TypingProtocol):
    """Where the runner records every report. Runner-facing; authors never call it."""

    def record(
        self, context: Context, factory: str, step: Step, reported: Reported[Report]
    ) -> None:
        """Record one child's report for the step it examined.

        Args:
            context: The child's context; its `path` identifies the instance.
            factory: Registry name of the instance's factory, package prefix included, e.g. `inspect_sentinel/concurrent`: the code that ran.
            step: The step the child examined.
            reported: The child's report with its instance identity.
        """
        ...

    def failed(
        self, context: Context, factory: str, step: Step, failed: Failed
    ) -> None:
        """Record that a monitor function raised instead of reporting. The step goes on; a protocol that reads the layer's observations fails unless it checks `Observations.failed` first.

        Args:
            context: The monitor's context; its `path` identifies the instance.
            factory: Registry name of the instance's factory, package prefix included, e.g. `inspect_sentinel/concurrent`: the code that ran.
            step: The step the monitor was examining.
            failed: The failure with its instance identity.
        """
        ...

    def cancelled(self, context: Context, factory: str, step: Step, name: str) -> None:
        """Record that a child was cancelled before it finished: a sibling decided `terminate` or called `decide_final()`, a sibling raised, or the layer was cancelled from above. Any reports it already made, from the earlier functions of an instance whose factory returned several, stand.

        The cause is not recorded here; a `terminate`, a `decide_final()` or an exception in the same layer says which it was.

        Args:
            context: The child's context; its `path` identifies the instance.
            factory: Registry name of the instance's factory, package prefix included, e.g. `inspect_sentinel/concurrent`: the code that ran.
            step: The step the child was examining.
            name: The child's instance name.
        """
        ...

    def bypassed(self, context: Context, factory: str, step: Step, name: str) -> None:
        """Record that a final decision from a descendant passed this layer without running its decision logic. The step ended with that decision unless a later superseded record says otherwise.

        The final decision itself is recorded through `record` for the protocol that made it when it takes effect, at the root, after the `bypassed` record of each layer it passed.

        Args:
            context: The child's context; its `path` identifies the instance.
            factory: Registry name of the instance's factory, package prefix included, e.g. `inspect_sentinel/concurrent`: the code that ran.
            step: The step the child was examining.
            name: The child's instance name.
        """
        ...

    def superseded(
        self, context: Context, factory: str, step: Step, reported: Reported[Decision]
    ) -> None:
        """Record a final decision that lost a race to another final decision in the same layer, or that an exception in the same layer outranked; it did not take effect.

        Also records a `terminate`, already recorded through `record`, that a sibling's `decide_final()` outran in a runner-managed group (`run_children`, `run_protocols`): the step ended with the final decision instead. A protocol that fans out with its own task group gets no such record; its children's decisions stay as recorded.

        Args:
            context: The deciding protocol's context; its `path` identifies the instance.
            factory: Registry name of the instance's factory, package prefix included, e.g. `inspect_sentinel/concurrent`: the code that ran.
            step: The step the protocol was examining.
            reported: The decision that did not take effect, with its instance identity.
        """
        ...


@runtime_checkable
class TimedRecorder(Recorder, TypingProtocol):
    """A `Recorder` that also takes when the function each record is about ran. Runner-facing; authors never call it.

    The runner times each function, and passes its times with every record of it as `times`, as the record is made. A recorder without `takes_times` is called as a `Recorder` is, without them. `times` has a default only so that a `TimedRecorder` is a `Recorder`; the runner always passes it here.
    """

    takes_times: bool
    """Whether the recorder takes `times`."""

    def record(
        self,
        context: Context,
        factory: str,
        step: Step,
        reported: Reported[Report],
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        """As `Recorder.record`, with the times of the function that reported."""
        ...

    def failed(
        self,
        context: Context,
        factory: str,
        step: Step,
        failed: Failed,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        """As `Recorder.failed`, with the times of the function that raised."""
        ...

    def cancelled(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        """As `Recorder.cancelled`, with the times of the instance's functions, from the first to run to the one cancelled."""
        ...

    def bypassed(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        """As `Recorder.bypassed`, with the times of the instance's functions, from the first to run to the one passed by."""
        ...

    def superseded(
        self,
        context: Context,
        factory: str,
        step: Step,
        reported: Reported[Decision],
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        """As `Recorder.superseded`, with the times of the function that decided."""
        ...


@runtime_checkable
class AbstainedRecorder(TimedRecorder, TypingProtocol):
    """A `TimedRecorder` that also records a function that returned None after making calls through `Host.fetch`, so that those calls are recorded with the function that made them. Runner-facing; authors never call it.

    It is a protocol of its own, apart from `TimedRecorder`, so that a recorder written before it still is a `TimedRecorder`. The runner calls `abstained` only on a recorder that has it and takes times. With a recorder that has no `abstained`, the calls of a function that returned None are not recorded.
    """

    def abstained(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        function: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        """Record that a function returned None, and made no report, after making at least one call through `Host.fetch`. A function that returned None and made no call is not recorded.

        Args:
            context: The child's context; its `path` identifies the instance.
            factory: Registry name of the instance's factory, package prefix included, e.g. `inspect_sentinel/concurrent`: the code that ran.
            step: The step the child examined.
            name: The child's instance name.
            function: The name of the function that returned None, as `Reported.function` names a function that reported.
            times: The times of the function, with the calls it made.
        """
        ...


class _Untimed:
    # a recorder that takes no times, as the runner calls every recorder
    takes_times = True

    def __init__(self, recorder: Recorder) -> None:
        self._recorder = recorder

    def record(
        self,
        context: Context,
        factory: str,
        step: Step,
        reported: Reported[Report],
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.record(context, factory, step, reported)

    def failed(
        self,
        context: Context,
        factory: str,
        step: Step,
        failed: Failed,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.failed(context, factory, step, failed)

    def cancelled(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.cancelled(context, factory, step, name)

    def bypassed(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.bypassed(context, factory, step, name)

    def superseded(
        self,
        context: Context,
        factory: str,
        step: Step,
        reported: Reported[Decision],
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.superseded(context, factory, step, reported)


def timed(recorder: Recorder) -> TimedRecorder:
    if isinstance(recorder, TimedRecorder) and recorder.takes_times:
        return recorder
    return _Untimed(recorder)


@dataclass(frozen=True, kw_only=True)
class HostContext:
    """What the host passes to `run_sentinel`: its `HostNative`, where the runner records reports, the sample store, and, beside a proxy, what the proxy says about the request.

    It builds the top layer's `Context` from the host, with an empty `path` and a `Host` wrapping it. Monitors and protocols reach the store only through `Context.store_as()`, which namespaces it by their `path`; `Host.score` keeps the sample's nonce in it too.
    """

    host: HostNative
    """The host's own implementation of the eval, inference and asking a person."""

    recorder: Recorder
    """Where the runner records reports, failures and cancellations."""

    store: Store
    """The sample store that `Context.store_as()` and `Host.score` read and write while the step runs."""

    proxy: ProxyContext | None = None
    """What a proxy says about the model request the step was found in, for a host beside a proxy. None in an eval's own process."""

    def __post_init__(self) -> None:
        # a runtime check for hosts that are not type-checked against Recorder
        if not isinstance(cast(object, self.recorder), Recorder):
            raise TypeError(
                f"Recorder {type(self.recorder).__name__} must implement record(), failed(), cancelled(), bypassed() and superseded()."
            )

    @property
    def context(self) -> Context:
        """The top layer's context, as monitors and protocols will read it: an empty `path` and a `Host` around `host`."""
        # _context imports this module
        from ._context import Context

        return Context(path="", host=Host(self.host), proxy=self.proxy)


@dataclass(frozen=True)
class StepState:
    recorder: Recorder
    store: Store
    # instance path -> factory registry name, for every layer that has run in
    # this step; tasks share it through the context var, and no lock is needed
    # since they run on one event loop and each access is one dict operation
    factories: dict[str, str]


class Layer(NamedTuple):
    recorder: Recorder
    factory: str


_step: ContextVar[StepState | None] = ContextVar("inspect_sentinel_step", default=None)


@contextmanager
def running_step(recorder: Recorder, store: Store) -> Generator[None]:
    token = _step.set(StepState(recorder, store, {}))
    try:
        yield
    finally:
        _step.reset(token)


def active_step(caller: str) -> StepState:
    state = _step.get()
    if state is None:
        raise RuntimeError(
            f"{caller} works only while run_sentinel is running a step, in the monitor or protocol it called or a task that one started; it was called outside a step, for example after the monitor or protocol returned."
        )
    return state


def enter_layer(path: str, factory: str) -> None:
    factories = active_step("The runner").factories
    running = factories.setdefault(path, factory)
    if running != factory:
        raise ValueError(
            f"Instance path {path!r} already ran {running!r} in this step, so {factory!r} cannot run under it too. Give each instance its own name."
        )


def layer(context: Context, caller: str) -> Layer:
    state = active_step(caller)
    factory = state.factories.get(context.path)
    if factory is None:
        raise ValueError(
            f"{caller} was given a Context whose path {context.path!r} is not a layer of the running step. Pass the Context this monitor or protocol was given."
        )
    return Layer(state.recorder, factory)
