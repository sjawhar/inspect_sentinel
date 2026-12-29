from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple, TypeAlias

import anyio
from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    Model,
    ModelConfig,
    ModelOutput,
    ModelUsage,
    get_model,
)
from inspect_ai.tool import ToolChoice, ToolInfo
from inspect_ai.util import AdaptiveConcurrency
from pydantic import ValidationError

from .._context import Context, EvalContext
from .._endpoints import Endpoints, HostEndpoints
from .._host import HostNative, HostResponse, HumanAnswer
from .._report import Decision, Escalations, Failed, Report, Reported
from .._step import AfterGenerate, AfterToolCall, BeforeGenerate, BeforeToolCall, Step
from .._times import Fetched, FunctionTimes
from .._unhandled import current_invocation
from ._inspect_ai import (
    Billed,
    billing,
    connection_pool_key,
    get_model_input_budget,
)

logger = logging.getLogger(__name__)

Stage: TypeAlias = Literal["model_input", "model_output", "tool_call", "tool_result"]
"""Where a step was judged, named as Inspect's transcript names it."""

AskHuman: TypeAlias = Callable[
    [Step, Escalations, Sequence[str]], Awaitable[HumanAnswer]
]
"""A function that asks a person about a step. It takes the step, the escalations and the choices, and waits for the person's answer."""


def asked_about(step: Step) -> str:
    """What a question about the step is about, in words for a log line."""
    return about(
        stage(step),
        step.call.function
        if isinstance(step, (BeforeToolCall, AfterToolCall))
        else None,
    )


def about(stage: Stage, function: str | None) -> str:
    """What a question at a stage is about, in words for a log line.

    Args:
        stage: The stage the question is asked at.
        function: The function of the call the question names, at a tool stage.
    """
    if stage == "model_input":
        return "the model's request"
    if stage == "model_output":
        return "the model's turn"
    return f"the call to {function}"


@dataclass(frozen=True)
class ModelUsed:
    """A model a monitor or protocol called while a step was judged."""

    role: str | None
    """The role it asked for, or None where it named the model without one."""

    model: str
    """The model the call went to, as Inspect names it."""


def add_usage(
    totals: dict[ModelUsed, ModelUsage], used: ModelUsed, usage: ModelUsage
) -> None:
    """Add `usage` to what `totals` holds for `used`, which keeps each model in the order it was first added."""
    totals[used] = totals.get(used, ModelUsage()) + usage


@dataclass
class NotedModels:
    """The models the sidecar's host called within a `noting_models()` block."""

    called: list[ModelUsed] = field(default_factory=list[ModelUsed])
    """Each model called, once each, in the order first called."""

    billed: dict[ModelUsed, ModelUsage] = field(
        default_factory=dict[ModelUsed, ModelUsage]
    )
    """Where what the provider billed for each model's calls is added up as each call is done, in the order first billed: the block's own, or what `noting_models()` was given, such as an attempt's `judging_usage`. A reply from inspect_ai's cache and a call that failed weren't billed, so they add nothing."""


_models_used: ContextVar[NotedModels | None] = ContextVar(
    "sidecar_models_used", default=None
)


@contextmanager
def noting_models(
    billed: dict[ModelUsed, ModelUsage] | None = None,
) -> Generator[NotedModels]:
    """Note each model the sidecar's host calls in the block, and what the provider billed for its calls.

    Args:
        billed: Where to add what each call was billed, as soon as the call is done, such as an attempt's `judging_usage`, so that it counts there while the rest of the block still runs. A dict of the block's own if None.
    """
    noted = NotedModels(billed=billed if billed is not None else {})
    token = _models_used.set(noted)
    try:
        yield noted
    finally:
        _models_used.reset(token)


CONNECTION_SETTINGS = ("adaptive_connections", "max_connections")
"""The settings of a judge model's connection pool: how many of its calls run at once. A pool has them from when the sidecar starts, and every call to its model uses them."""

CALL_SETTINGS = (
    "max_retries",
    "timeout",
    "attempt_timeout",
    "stream_idle_timeout",
    "extra_headers",
)
"""The settings an operator may give each call to a judge model: its retries, its time limits and its extra HTTP headers. For these the most specific wins: a monitor's own, then its role's, then the settings for every judge model."""

JUDGE_MODEL_SETTINGS = (*CONNECTION_SETTINGS, *CALL_SETTINGS)
"""The `GenerateConfig` fields an operator may set for the models a sidecar's monitors call."""

ADAPTIVE_CONNECTIONS = 300
"""The most connections at once that a judge model's pool adapts up to, unless the operator sets its connections. inspect_ai's own ceiling of 100 suits one researcher's eval, and a shared sidecar judging 60 agent calls with two monitors on one judge model can use 120, and more where a reply holds several tool calls, since they are judged at once."""

# why a field an operator might reach for isn't one of theirs to set
_NOT_AN_OPERATORS = {
    "cache": "it would answer a call with a judgment made for another",
    "batch": "a batch takes minutes or hours, and a model call waits on its judging",
}


def judge_model_settings(
    settings: Mapping[str, Any] | GenerateConfig, where: str
) -> GenerateConfig:
    """Read an operator's settings for the models a sidecar's monitors call.

    Args:
        settings: `GenerateConfig` fields by name, as a configuration file holds them, or a `GenerateConfig`.
        where: What holds the settings, for the error, e.g. `generate_config`.

    Raises:
        ValueError: If a field is not one of `JUDGE_MODEL_SETTINGS`, or its value doesn't fit. A field that changes what a judge model generates, such as `temperature`, changes what a monitor decides, so it belongs in the monitor's code, where it is versioned and logged.
    """
    given = (
        settings.model_dump(exclude_none=True)
        if isinstance(settings, GenerateConfig)
        else dict(settings)
    )
    for name in given:
        if name in JUDGE_MODEL_SETTINGS:
            continue
        accepted = ", ".join(JUDGE_MODEL_SETTINGS)
        if name not in GenerateConfig.model_fields:
            raise ValueError(
                f"{where}: {name!r} is not a setting of a model's calls. The sentinel server takes {accepted}."
            )
        why = _NOT_AN_OPERATORS.get(
            name,
            "a setting that changes what a judge model generates changes what a monitor decides, so it belongs in the monitor's code, where it is versioned and logged",
        )
        raise ValueError(
            f"{where}: the sentinel server doesn't take {name!r} for a judge model: {why}. It takes {accepted}."
        )
    if isinstance(settings, GenerateConfig):
        return settings
    try:
        return GenerateConfig(**given)
    except ValidationError as ex:
        raise ValueError(f"{where} doesn't fit: {ex}") from None


class _Connections(NamedTuple):
    """A connection pool's two settings, as `GenerateConfig` names them, so that two pools set alike compare equal."""

    max_connections: int | None
    adaptive_connections: AdaptiveConcurrency | Literal[False] | None

    @classmethod
    def of(cls, config: GenerateConfig) -> _Connections | None:
        # the pool's settings a config gives, or None if it gives neither
        fixed, adaptive = config.max_connections, config.adaptive_connections
        if fixed is not None:
            # a fixed number of connections turns adaptive concurrency off
            return cls(fixed, None)
        if adaptive is None:
            return None
        if adaptive is False:
            return cls(None, False)
        if isinstance(adaptive, AdaptiveConcurrency):
            return cls(None, adaptive)
        if adaptive is True:
            # inspect_ai's own bounds
            return cls(None, AdaptiveConcurrency())
        # a number is the most the pool may reach
        return cls(None, AdaptiveConcurrency(max=adaptive))

    def config(self) -> GenerateConfig:
        return GenerateConfig(
            max_connections=self.max_connections,
            adaptive_connections=self.adaptive_connections,
        )


def _call_settings(config: GenerateConfig) -> GenerateConfig:
    # a config's settings for each call, without those of the pool
    settings: dict[str, Any] = {name: getattr(config, name) for name in CALL_SETTINGS}
    return GenerateConfig(**settings)


@dataclass(frozen=True)
class _Role:
    model: Model
    settings: GenerateConfig
    """The operator's settings for each call the role makes."""


class SidecarHost:
    """What a sentinel in a sidecar may do to the outside world: the sidecar's `HostNative`.

    A proxy's requests are not an eval's samples, so the sentinel is told of no eval. Models are called by the sidecar itself, never through the proxy it sits beside. This host asks no person itself. A run that an Inspect eval names asks through `RunHost`, and the eval shows the question in its approval UI. For any other run, this host answers with the most cautious choice offered, so the step fails closed: `reject` for a tool call that hasn't run, `terminate` for a tool's result, a model's request or a model's turn.

    The operator names the endpoints a monitor may send HTTP requests to with `fetch`, and the host keeps one pool of connections to them for as long as it serves.

    The operator sets how the models its monitors call are reached: `generate_config` for every judge model, and a role's own `config`. A judge model's connection pool has its settings from when the host is created: its role's, or `generate_config`'s where the role sets none, or `ADAPTIVE_CONNECTIONS` where neither does. Every call to the model uses that pool, a call that names the model with `model=` included, and a model first named at runtime has `generate_config`'s. So a monitor's own `max_connections` or `adaptive_connections` never applies: the host drops it, with a warning, since inspect_ai would otherwise resize the pool for every run. For the other settings the most specific wins: a monitor's own `config`, then its role's, then `generate_config`.
    """

    def __init__(
        self,
        roles: Mapping[str, str | ModelConfig] | None = None,
        *,
        generate_config: GenerateConfig | None = None,
        endpoints: Endpoints | None = None,
    ) -> None:
        """Create the host, each role's model and its endpoints.

        Args:
            roles: The model each role generates with, e.g. `{"monitor": "anthropic/claude-haiku-4-5"}`, or the model with the operator's settings for it, as a `ModelConfig`.
            generate_config: The operator's settings for every judge model.
            endpoints: The endpoints a monitor may call with `fetch`, by name, or the path of a YAML or JSON file of them. Each `${NAME}` in them is replaced from the process's environment.

        Raises:
            ValueError: If a setting is not one of `JUDGE_MODEL_SETTINGS`, two roles whose models share a connection pool give the pool different settings, or an endpoint can't be called, for example because an environment variable it names is not set.
        """
        everywhere = judge_model_settings(
            generate_config or GenerateConfig(), "generate_config"
        )
        self._settings = _call_settings(everywhere)
        self._connections = _Connections.of(everywhere) or _Connections(
            None, AdaptiveConcurrency(max=ADAPTIVE_CONNECTIONS)
        )
        self._roles: dict[str, _Role] = {}
        # each pool's settings, by inspect_ai's key for the pool, and the role
        # that gave them
        self._pools: dict[str, tuple[_Connections, str | None]] = {}
        # the monitors already warned that their connection settings are dropped
        self._warned: set[str | None] = set()
        for name, role in (roles or {}).items():
            given = ModelConfig(model=role) if isinstance(role, str) else role
            own = judge_model_settings(given.config, f"The model role {name!r}")
            if "config" in given.args:
                # it would reach the model as settings of its own, unchecked
                raise ValueError(
                    f"The model role {name!r}: its settings go in `config`, not in `args`."
                )
            model = get_model(given.model, base_url=given.base_url, **given.args)
            connections = _Connections.of(own) or self._connections
            key = connection_pool_key(model)
            pool = self._pools.setdefault(key, (connections, name))
            if pool[0] != connections:
                raise ValueError(
                    f"The model roles {pool[1]!r} and {name!r} share a connection pool, as their provider has it, and set its connections differently. A pool has one setting: give both roles the same adaptive_connections or max_connections, or set it once in generate_config."
                )
            self._roles[name] = _Role(model, _call_settings(own))
        self._endpoints = HostEndpoints(endpoints)

    @property
    def roles(self) -> dict[str, str]:
        """The model each role generates with."""
        return {name: str(role.model) for name, role in self._roles.items()}

    @property
    def endpoints(self) -> dict[str, dict[str, Any]]:
        """The endpoints as they may be shown and recorded: each URL as written, before `${NAME}` is replaced, and the names of its headers but not their values."""
        return self._endpoints.described()

    @property
    def eval(self) -> EvalContext | None:
        """None: the sidecar's host serves every run, and `RunHost` tells a run's sentinel which sample it is."""
        return None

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
        """Generate with the role's model if the sidecar has one configured, otherwise with `model`.

        A sidecar has no agent's model to fall back on, so with neither it raises.

        Args:
            input: A prompt string or a list of chat messages.
            model: A model name, used when `role` is not configured.
            role: A model role. Defaults to `monitor` when `model` is None.
            tools: Tool definitions to offer the model.
            tool_choice: Which of `tools` the model may or must call.
            config: Generation configuration.
        """
        resolved, settings = self._resolve(model, role)
        noted = _models_used.get()
        used = ModelUsed(_asked(model, role), str(resolved))
        if noted is not None and used not in noted.called:
            noted.called.append(used)
        # What inspect_ai counts as billed, so a reply from its cache counts
        # nothing. `billing()` fills in `billed.usage` as its block is left,
        # so it is read in this outer `finally`, not one inside the `with`,
        # where it is still None; and read even when the call raised, as a
        # call billed before it was cancelled was still billed.
        billed = Billed()
        try:
            with billing(resolved) as billed:
                return await resolved.generate(
                    input,
                    tools=tools or [],
                    tool_choice=tool_choice,
                    config=self._call_config(resolved, settings, config),
                )
        finally:
            if noted is not None and billed.usage is not None:
                add_usage(noted.billed, used, billed.usage)

    async def input_budget(
        self,
        *,
        model: str | None = None,
        role: str | None = None,
        config: GenerateConfig | None = None,
    ) -> int:
        """The input budget of the role's model if the sidecar has one configured, otherwise of `model`; resolved as `generate` resolves it."""
        resolved, settings = self._resolve(model, role)
        return get_model_input_budget(
            resolved, self._call_config(resolved, settings, config)
        )

    async def count_tokens(
        self,
        input: str | list[ChatMessage],
        *,
        model: str | None = None,
        role: str | None = None,
        config: GenerateConfig | None = None,
    ) -> int:
        """The token count of `input` for the role's model if the sidecar has one configured, otherwise for `model`; resolved as `generate` resolves it."""
        resolved, settings = self._resolve(model, role)
        return await resolved.count_tokens(
            input, self._call_config(resolved, settings, config)
        )

    def _resolve(
        self, model: str | None, role: str | None
    ) -> tuple[Model, GenerateConfig]:
        # the model a host call names, the way `generate` resolves it, and the
        # operator's settings for each of its calls: the role's configured
        # model wins, with the role's settings over those for every judge
        # model, otherwise `model`; with neither it raises, since a sidecar
        # has no agent's model to fall back on
        asked = _asked(model, role)
        resolved = self._roles.get(asked) if asked is not None else None
        if resolved is not None:
            return resolved.model, self._settings.merge(resolved.settings)
        if model is None:
            raise ValueError(
                f"The sentinel server has no model for role {asked!r}. Configure one, or pass model=."
            )
        return get_model(model), self._settings

    def _call_config(
        self, model: Model, settings: GenerateConfig, config: GenerateConfig | None
    ) -> GenerateConfig:
        # The config a call to a judge model goes to inspect_ai with: the
        # monitor's own over the operator's, and the connection settings of
        # the model's pool in place of the monitor's.
        own = config or GenerateConfig()
        if own.max_connections is not None or own.adaptive_connections is not None:
            # inspect_ai would resize a fixed pool to what this one call asks
            # for, and with it the pool of every run the sidecar judges
            invocation = current_invocation()
            monitor = invocation.path if invocation is not None else None
            if monitor not in self._warned:
                self._warned.add(monitor)
                logger.warning(
                    "%s set max_connections or adaptive_connections on a call to %s. The sentinel server's operator sets a judge model's connections, in generate_config or the model's role, so the call's own were dropped.",
                    f"The monitor at {monitor!r}" if monitor else "A monitor",
                    model,
                )
            own = own.model_copy(
                update={"max_connections": None, "adaptive_connections": None}
            )
        # a model first named at runtime has the settings for every judge model
        pool, _ = self._pools.setdefault(
            connection_pool_key(model), (self._connections, None)
        )
        return settings.merge(own).merge(pool.config())

    async def ask_human(
        self, step: Step, escalations: Escalations, choices: Sequence[str]
    ) -> HumanAnswer:
        """Answer for a person who can't be asked: `reject` if it is offered, otherwise `terminate`.

        An escalation never lets a call through without someone deciding, so the step fails closed, as Inspect's own host does when nobody can answer. A deployment that wants unattended escalations to go on says so in its sentinel, for example with `handle_escalation("proceed")` after `human()`.

        Args:
            step: The step to decide about.
            escalations: The escalations the asking protocol was handed; unused, since no person is asked.
            choices: What a person could have picked.
        """
        check_choices(step, choices)
        decision = "reject" if "reject" in choices else "terminate"
        logger.warning(
            "No person can be asked from the sentinel server, so the %s stage of %s was answered %s.",
            stage(step),
            asked_about(step),
            decision,
        )
        return HumanAnswer(
            decision=decision,
            reason="No person can be asked from the sentinel server yet.",
        )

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
        """Send an HTTP request to one of the host's endpoints, as `Host.fetch` describes.

        Args:
            endpoint: The endpoint's name.
            method: The HTTP method, which the endpoint must allow.
            json: Sent as the request's body, as JSON. `None` sends no body.
            params: Added to the endpoint's URL as query parameters.
            headers: Added to the request; where a name clashes with one the operator set, the operator's wins.
            timeout: A time limit for this call, in seconds, which can shorten the endpoint's limit and cannot extend it.
        """
        return await self._endpoints.fetch(
            endpoint,
            method=method,
            json=json,
            params=params,
            headers=headers,
            timeout=timeout,
        )

    async def aclose(self) -> None:
        """Close the pool of connections to the endpoints, if a call made one. A later call makes another."""
        await self._endpoints.aclose()


def _asked(model: str | None, role: str | None) -> str | None:
    # the role a host call asks for: `monitor` when it names neither
    return role if role is not None else ("monitor" if model is None else None)


class RunHost:
    """The sidecar's host for one run. It wraps the sidecar's own host, tells the sentinel which sample the run is, and asks a person when the run has someone to ask."""

    def __init__(
        self,
        host: HostNative,
        eval: EvalContext | None,
        ask: AskHuman | None = None,
        *,
        waiting: Callable[[], AbstractContextManager[None]] | None = None,
        may_ask: anyio.Event | None = None,
    ) -> None:
        """Wrap the sidecar's host for a run.

        Args:
            host: The sidecar's host, which calls models. When no person can be asked, it gives the cautious answer.
            eval: The sample the run is, where its task was registered.
            ask: Asks a person about a step. It is given for a run that an Inspect eval names, because that eval's approval UI shows the question. None when nobody can be asked.
            waiting: Entered around the sidecar's own host asking a person, where `ask` is None: a host with its own way to ask may wait for the person, and the handler stops the clocks of the model call's budget meanwhile.
            may_ask: Set once a person may be asked, where the step is judged at once with others. Asking waits for it, however the person is asked. None where nothing else is judged with the step.
        """
        self._host = host
        self._eval = eval
        self._ask = ask
        self._waiting = waiting
        self._may_ask = may_ask

    @property
    def eval(self) -> EvalContext | None:
        """The sample the run is, or None if its task wasn't registered."""
        return self._eval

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
        """As the sidecar's host generates."""
        return await self._host.generate(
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
        """As the sidecar's host reads the input budget."""
        return await self._host.input_budget(model=model, role=role, config=config)

    async def count_tokens(
        self,
        input: str | list[ChatMessage],
        *,
        model: str | None = None,
        role: str | None = None,
        config: GenerateConfig | None = None,
    ) -> int:
        """As the sidecar's host counts tokens."""
        return await self._host.count_tokens(
            input, model=model, role=role, config=config
        )

    async def ask_human(
        self, step: Step, escalations: Escalations, choices: Sequence[str]
    ) -> HumanAnswer:
        """Ask a person about the step, if the run has someone to ask. Otherwise return the answer of the sidecar's own host."""
        if self._ask is not None:
            check_choices(step, choices)
        if self._may_ask is not None:
            await self._may_ask.wait()
        if self._ask is not None:
            return await self._ask(step, escalations, choices)
        if self._waiting is None:
            return await self._host.ask_human(step, escalations, choices)
        with self._waiting():
            return await self._host.ask_human(step, escalations, choices)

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
        """As the sidecar's host fetches."""
        return await self._host.fetch(
            endpoint,
            method=method,
            json=json,
            params=params,
            headers=headers,
            timeout=timeout,
        )


def check_choices(step: Step, choices: Sequence[str]) -> None:
    """Check that a person may be offered the choices at the step.

    Raises:
        ValueError: If `reject` is offered about a model's request or its turn, as Inspect's own host raises. Neither can be rejected, so the answer could not become a decision.
    """
    if isinstance(step, (BeforeGenerate, AfterGenerate)) and "reject" in choices:
        asked = "a request" if isinstance(step, BeforeGenerate) else "a turn"
        raise ValueError(
            f"A person cannot be offered 'reject' at the {stage(step)} stage, where {asked} can only proceed or be terminated."
        )


def stage(step: Step) -> Stage:
    """The stage a step was judged at."""
    if isinstance(step, BeforeGenerate):
        return "model_input"
    if isinstance(step, AfterGenerate):
        return "model_output"
    if isinstance(step, BeforeToolCall):
        return "tool_call"
    return "tool_result"


RecordKind: TypeAlias = Literal[
    "record", "failed", "cancelled", "bypassed", "superseded", "abstained"
]
"""What the runner recorded, as its recorder's methods name it."""


@dataclass(frozen=True)
class Abstained:
    """A function that returned None, and made no report, after making calls through `Host.fetch`."""

    name: str
    """The instance's name."""

    function: str
    """The name of the function that returned None."""


@dataclass(frozen=True)
class MonitorFailure:
    """A monitor function that raised instead of reporting. It says what was raised, and doesn't hold it: an exception holds the frames it passed through, and with them the step, and a record is kept long after its step is judged."""

    name: str
    """The instance's name."""

    function: str
    """The name of the function that raised."""

    error: str
    """The exception's type and message."""


@dataclass(frozen=True)
class Record:
    """One thing the runner recorded while a sentinel judged a step."""

    kind: RecordKind
    """What was recorded, as the runner's `Recorder` and `AbstainedRecorder` methods name it."""

    stage: Stage
    """The stage of the step."""

    path: str
    """The instance path of the monitor or protocol."""

    factory: str
    """Registry name of the instance's factory."""

    detail: Reported[Report] | MonitorFailure | Abstained | str
    """The report or failure with its instance identity, the instance and function for a function that abstained after making calls, or the instance name for a cancellation or bypass."""

    call: str | None = None
    """The id of the tool call, at a tool stage."""

    timestamp: float | None = None
    """When the monitor or protocol started on the step, in seconds since the epoch."""

    completed: float | None = None
    """When it ended, in seconds since the epoch. A final or a superseded decision is recorded later than this."""

    working_time: float | None = None
    """How many seconds it took, less the time it waited for a person in `human()`."""

    fetches: tuple[Fetched, ...] = ()
    """The calls its function made through `Host.fetch`, in the order made, as the runner hands them over with the first record of the function's run. An `abstained` record always has at least one."""


class ListRecorder:
    """Keeps what the runner records, in order, each with when its monitor or protocol ran, as the runner timed it."""

    takes_times = True

    def __init__(self) -> None:
        self.records: list[Record] = []

    def record(
        self,
        context: Context,
        factory: str,
        step: Step,
        reported: Reported[Report],
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._add("record", context, factory, step, reported, times)

    def failed(
        self,
        context: Context,
        factory: str,
        step: Step,
        failed: Failed,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        failure = MonitorFailure(
            failed.name,
            failed.function,
            f"{type(failed.error).__name__}: {failed.error}",
        )
        self._add("failed", context, factory, step, failure, times)

    def cancelled(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._add("cancelled", context, factory, step, name, times)

    def bypassed(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._add("bypassed", context, factory, step, name, times)

    def superseded(
        self,
        context: Context,
        factory: str,
        step: Step,
        reported: Reported[Decision],
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._add("superseded", context, factory, step, reported, times)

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
        self._add("abstained", context, factory, step, Abstained(name, function), times)

    def _add(
        self,
        kind: RecordKind,
        context: Context,
        factory: str,
        step: Step,
        detail: Reported[Report]
        | Reported[Decision]
        | MonitorFailure
        | Abstained
        | str,
        times: FunctionTimes | None,
    ) -> None:
        call = (
            step.call.id if isinstance(step, BeforeToolCall | AfterToolCall) else None
        )
        self.records.append(
            Record(
                kind,
                stage(step),
                context.path,
                factory,
                detail,
                call,
                timestamp=times.timestamp.timestamp() if times is not None else None,
                completed=times.completed.timestamp() if times is not None else None,
                working_time=times.working_time if times is not None else None,
                fetches=times.fetches if times is not None else (),
            )
        )
