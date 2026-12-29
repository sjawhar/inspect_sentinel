"""The tool calls of one reply are judged at once, and what the reply comes to is decided in the reply's order."""

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable, Generator, Sequence
from contextvars import ContextVar
from typing import Any

import anyio
import anyio.lowlevel
import pytest
from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelConfig,
    ModelOutput,
    modelapi,
)
from inspect_ai.tool import ToolChoice, ToolInfo

from inspect_sentinel import (
    HumanAnswer,
    HumanQuestion,
    MonitorFailedError,
    human,
    sequential,
    threshold,
)
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor, protocol
from inspect_sentinel._report import Decision, Escalations, Observation
from inspect_sentinel._step import BeforeToolCall
from inspect_sentinel._types import Monitor, Protocol, ProtocolGroup
from inspect_sentinel.sidecar import (
    Answer,
    Handler,
    JudgingTimeoutError,
    Pass,
    Refuse,
    Replace,
    SidecarHost,
)
from tests.sidecar._traffic import (
    first_call,
    holding,
    message,
    reply,
    request,
    weather,
)

CITIES = ("Paris", "Tokyo", "Lima", "Oslo", "Cairo")
BACKWARDS = tuple(reversed(CITIES))

IDS = {city: f"toolu_{number}" for number, city in enumerate(CITIES, 1)}

# one reply that looks up the weather of each city, each with a tool of its own
TURN = message(
    *(
        weather(city, id) | {"name": f"weather_in_{city.lower()}"}
        for city, id in IDS.items()
    )
)


def _ended(city: str, what: str = "session") -> Refuse:
    return Refuse(
        400,
        f"A sentinel ended this {what} at the call to weather_in_{city.lower()}.",
    )


class Judges:
    """Stand-ins for a monitor's slow judge: the judge of each call waits until the test lets it finish, and then comes to what the test said, or lets the call go."""

    def __init__(self, **comes_to: str) -> None:
        self.comes_to = comes_to
        self.started: set[str] = set()
        self.cancelled: set[str] = set()
        self._finish = {city: anyio.Event() for city in CITIES}
        self._started = anyio.Event()

    async def judge(self, city: str) -> Decision:
        self.started.add(city)
        self._started.set()
        try:
            await self._finish[city].wait()
        except anyio.get_cancelled_exc_class():
            self.cancelled.add(city)
            raise
        match self.comes_to.get(city, "proceed"):
            case "terminate":
                return Decision.terminate(f"lookup of {city}")
            case "reject":
                return Decision.reject(f"lookup of {city}", message=f"Not {city}.")
            case "escalate":
                return Decision.escalate(f"lookup of {city}")
            case "break":
                raise RuntimeError(f"the judge of {city} broke")
            case "cancel":
                raise anyio.get_cancelled_exc_class()
            case _:
                return Decision.proceed()

    async def all_started(self) -> None:
        """Wait until the judge of every call has started. No judge has been let finish, so that is only where the calls are judged at once."""
        while len(self.started) < len(CITIES):
            self._started = anyio.Event()
            await self._started.wait()

    async def finish(self, cities: Sequence[str]) -> None:
        """Let the judges of these calls finish, one after another in this order."""
        for city in cities:
            self._finish[city].set()
            await anyio.wait_all_tasks_blocked()


@protocol(portable=False)
def asks(judges: Judges) -> Protocol:
    """Decide each call as its judge comes to it."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return await judges.judge(step.call.arguments["location"])

    return decide


@monitor(portable=False)
def suspects(judges: Judges) -> Monitor:
    """Score each call as its judge comes to it: high for one it would stop."""

    async def score(context: Context, step: BeforeToolCall) -> Observation:
        decision = await judges.judge(step.call.arguments["location"])
        return Observation.score(0.98 if decision.action == "terminate" else 0.1)

    return score


def stops_at_a_score(judges: Judges) -> Protocol | ProtocolGroup:
    """End the run at a call a monitor scores high."""
    return threshold(suspects(judges), terminate_at=0.9)


async def _answered(
    handler: Handler,
    judges: Judges,
    finish: Sequence[str],
    *,
    sample: str | None = None,
) -> Answer | Exception:
    """What the handler answers the reply with, or raises, where the judges finish in the order given, once every one has started."""
    await handler.request(request(sample=sample))
    answers: list[Answer | Exception] = []

    async def judged() -> None:
        try:
            answers.append(await handler.reply(reply(TURN)))
        except Exception as ex:
            answers.append(ex)

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(judged)
            await judges.all_started()
            await judges.finish(finish)
    [answer] = answers
    return answer


@pytest.mark.anyio
@pytest.mark.parametrize("finish", [CITIES, BACKWARDS], ids=["forwards", "backwards"])
@pytest.mark.parametrize("city", CITIES)
@pytest.mark.parametrize("sentinel", [asks, stops_at_a_score])
async def test_a_stop_at_any_call_refuses_the_whole_reply(
    sentinel: Callable[[Judges], Protocol | ProtocolGroup],
    city: str,
    finish: Sequence[str],
) -> None:
    judges = Judges(**{city: "terminate"})

    assert await _answered(Handler(sentinel(judges)), judges, finish) == _ended(city)


@pytest.mark.anyio
@pytest.mark.parametrize("finish", [CITIES, BACKWARDS], ids=["forwards", "backwards"])
@pytest.mark.parametrize("city", CITIES)
@pytest.mark.parametrize(
    ("sentinel", "raised"),
    [(asks, RuntimeError), (stops_at_a_score, MonitorFailedError)],
)
async def test_a_failure_at_any_call_fails_the_whole_reply(
    sentinel: Callable[[Judges], Protocol | ProtocolGroup],
    raised: type[Exception],
    city: str,
    finish: Sequence[str],
) -> None:
    judges = Judges(**{city: "break"})

    answer = await _answered(Handler(sentinel(judges)), judges, finish)

    # the sentinel's own error, as where the calls were judged one by one
    assert type(answer) is raised
    assert f"the judge of {city} broke" in str(answer)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("tokyo", "oslo", "expected"),
    [
        ("terminate", "terminate", _ended("Tokyo")),
        ("terminate", "break", _ended("Tokyo")),
        ("break", "terminate", "the judge of Tokyo broke"),
        ("break", "break", "the judge of Tokyo broke"),
    ],
)
async def test_the_first_call_of_the_reply_to_end_it_decides_whichever_is_judged_first(
    tokyo: str, oslo: str, expected: Refuse | str, caplog: pytest.LogCaptureFixture
) -> None:
    judges = Judges(Tokyo=tokyo, Oslo=oslo)

    with caplog.at_level(logging.WARNING):
        answer = await _answered(Handler(asks(judges)), judges, BACKWARDS)

    assert (str(answer) if isinstance(answer, RuntimeError) else answer) == expected
    # a failure the reply's answer doesn't tell of is in the sidecar's own log
    told = [record.getMessage() for record in caplog.records if record.exc_info]
    assert len(told) == (1 if oslo == "break" else 0)
    assert all("weather_in_oslo" in line for line in told)


@pytest.mark.anyio
# trio's own cancellation can't be raised by a sentinel
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize("finish", [CITIES, BACKWARDS], ids=["forwards", "backwards"])
@pytest.mark.parametrize("city", CITIES)
async def test_a_reply_with_a_call_whose_judging_ends_cancelled_never_goes_on(
    city: str, finish: Sequence[str]
) -> None:
    # as a library a monitor uses may end it, with nothing cancelled around it
    judges = Judges(**{city: "cancel"})
    handler = Handler(asks(judges))
    await handler.request(request())
    ended: list[Answer | str] = []

    async def judged() -> None:
        try:
            ended.append(await handler.reply(reply(TURN)))
        except anyio.get_cancelled_exc_class():
            ended.append("cancelled")

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(judged)
            await judges.all_started()
            await judges.finish(finish)

    assert ended == ["cancelled"]


@pytest.mark.anyio
async def test_a_stop_waits_for_the_calls_before_it_and_cancels_those_after_it() -> (
    None
):
    judges = Judges(Lima="terminate")

    # Oslo's and Cairo's judges are never let finish
    answer = await _answered(Handler(asks(judges)), judges, ["Lima", "Tokyo", "Paris"])

    assert answer == _ended("Lima")
    assert judges.cancelled == {"Oslo", "Cairo"}


@protocol(portable=False)
def stops_beside_a_judge_slow_to_cancel(seconds: float) -> Protocol:
    """End the run at Paris's call once Tokyo's is being judged too. Tokyo's judge, once cancelled, takes `seconds` to stop, as one that runs in a thread does."""
    begun = anyio.Event()

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments["location"] == "Paris":
            await begun.wait()
            return Decision.terminate("lookup of Paris")
        begun.set()
        try:
            await anyio.sleep_forever()
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.sleep(seconds)

    return decide


@pytest.mark.anyio
async def test_a_stop_holds_though_the_time_runs_out_while_later_judges_are_stopped() -> (
    None
):
    await first_call()
    handler = await holding(
        Handler(stops_beside_a_judge_slow_to_cancel(0.8), judging_timeout=0.4)
    )
    await handler.request(request(sample="sample_123"))

    answer = await handler.reply(
        reply(message(weather("Paris"), weather("Tokyo", "toolu_2")))
    )

    ended = Refuse(400, "A sentinel ended this sample at the call to get_weather.")
    assert answer == ended
    # the run has ended, so what its agent asks next is refused too
    assert await handler.request(request("y", sample="sample_123")) == ended


@protocol(portable=False)
def comes_to(**judges: Callable[[], Awaitable[Decision]]) -> Protocol:
    """Decide each call as the judge of its city does."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return await judges[str(step.call.arguments["location"])]()

    return decide


async def _at_once() -> Decision:
    return Decision.reject("lookup", message="Not there.")


async def _until_cancelled() -> Decision:
    await anyio.sleep_forever()
    raise AssertionError


async def _slow_to_cancel() -> Decision:
    try:
        return await _until_cancelled()
    finally:
        with anyio.CancelScope(shield=True):
            await anyio.sleep(0.4)


def _uncancellable(decision: Decision) -> Callable[[], Awaitable[Decision]]:
    # as a judge that works in a thread, which is done only after the clock
    async def judge() -> Decision:
        with anyio.CancelScope(shield=True):
            await anyio.sleep(0.4)
        return decision

    return judge


async def _answered_after_the_clock(
    **judges: Callable[[], Awaitable[Decision]],
) -> tuple[Answer, Answer]:
    # the answer to a reply whose judging the clock cuts short, and to what its
    # agent asks next
    await first_call()
    handler = await holding(Handler(comes_to(**judges), judging_timeout=0.2))
    await handler.request(request(sample="sample_123"))
    answer = await handler.reply(
        reply(message(weather("Paris"), weather("Tokyo", "toolu_2")))
    )
    return answer, await handler.request(request("y", sample="sample_123"))


@pytest.mark.anyio
@pytest.mark.parametrize(
    "tokyo",
    [
        _until_cancelled,
        _slow_to_cancel,
        _uncancellable(Decision.proceed()),
        _uncancellable(Decision.terminate("lookup of Tokyo")),
    ],
    ids=["cancelled", "slow to cancel", "uncancellable", "a stop too"],
)
async def test_a_stop_holds_though_it_is_said_after_the_time_ran_out(
    tokyo: Callable[[], Awaitable[Decision]],
) -> None:
    answer, after = await _answered_after_the_clock(
        Paris=_uncancellable(Decision.terminate("lookup of Paris")), Tokyo=tokyo
    )

    ended = Refuse(400, "A sentinel ended this sample at the call to get_weather.")
    assert (answer, after) == (ended, ended)


@pytest.mark.anyio
async def test_a_rejection_holds_though_the_last_call_is_judged_after_the_time_ran_out() -> (
    None
):
    answer, after = await _answered_after_the_clock(
        Paris=_at_once, Tokyo=_uncancellable(Decision.proceed())
    )

    assert isinstance(answer, Replace)
    assert b"Paris" not in answer.body
    assert b"Tokyo" in answer.body
    assert not isinstance(after, Refuse)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "tokyo",
    [_slow_to_cancel, _uncancellable(Decision.terminate("lookup of Tokyo"))],
    ids=["slow to cancel", "a later stop"],
)
async def test_a_reply_undecided_when_the_time_runs_out_is_not_judged(
    tokyo: Callable[[], Awaitable[Decision]],
) -> None:
    # what a later call comes to doesn't count, as one at a time it wasn't judged
    with pytest.raises(JudgingTimeoutError):
        await _answered_after_the_clock(Paris=_until_cancelled, Tokyo=tokyo)


async def _stops() -> Decision:
    return Decision.terminate("lookup of Paris")


@pytest.mark.anyio
# only asyncio has a `task.cancel()`
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize(
    "paris",
    [_stops, _uncancellable(Decision.terminate("lookup of Paris"))],
    ids=["a stop before both", "a stop after both"],
)
@pytest.mark.parametrize("turns", range(5))
async def test_a_task_that_is_cancelled_as_the_time_runs_out_ends_cancelled(
    paris: Callable[[], Awaitable[Decision]], turns: int
) -> None:
    await first_call()
    handler = await holding(
        Handler(comes_to(Paris=paris, Tokyo=_slow_to_cancel), judging_timeout=0.2)
    )
    await handler.request(request(sample="sample_123"))
    judging = asyncio.ensure_future(
        handler.reply(reply(message(weather("Paris"), weather("Tokyo", "toolu_2"))))
    )
    await anyio.sleep(0.1)
    # The event loop is held up until the time has run out, and finds that at its
    # next turn. The task is cancelled in the turns around it.
    time.sleep(0.15)
    for _ in range(turns):
        await anyio.lowlevel.checkpoint()

    judging.cancel()
    await asyncio.wait({judging})

    assert judging.cancelled()
    # the stop holds for what the agent asks next
    assert await handler.request(request("y", sample="sample_123")) == Refuse(
        400, "A sentinel ended this sample at the call to get_weather."
    )


@pytest.mark.anyio
# trio's own cancellation can't be raised by a sentinel
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_a_reply_is_not_judged_in_time_whatever_cancellation_its_judge_ends_with() -> (
    None
):
    async def ends_with_its_own() -> Decision:
        with contextlib.suppress(asyncio.CancelledError):
            await anyio.sleep_forever()
        raise asyncio.CancelledError

    # the clock's is what the reply comes to, which its caller tells from others
    with pytest.raises(JudgingTimeoutError):
        await _answered_after_the_clock(Paris=ends_with_its_own, Tokyo=_until_cancelled)


@pytest.mark.anyio
# only on asyncio can a sentinel cancel the task it runs in
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_a_reply_whose_calls_were_not_all_decided_never_goes_on() -> None:
    # The task that judges Tokyo's call ends cancelled though its judge let the
    # call go, and takes with it the group that judges the calls, Paris's too,
    # which was never decided.
    paris = anyio.Event()

    @protocol(portable=False)
    def cancels_its_own_task() -> Protocol:
        async def decide(
            context: Context, step: BeforeToolCall, escalations: Escalations
        ) -> Decision | None:
            if step.call.arguments["location"] == "Paris":
                await paris.wait()
            else:
                task = asyncio.current_task()
                assert task is not None
                task.cancel()
            return Decision.proceed()

        return decide

    handler = Handler(cancels_its_own_task())
    await handler.request(request())

    with anyio.fail_after(10), pytest.raises(anyio.get_cancelled_exc_class()):
        await handler.reply(
            reply(message(weather("Paris"), weather("Tokyo", "toolu_2")))
        )


@pytest.mark.anyio
async def test_a_reply_with_every_call_rejected_is_refused_for_its_first() -> None:
    judges = Judges(**dict.fromkeys(CITIES, "reject"))

    answer = await _answered(Handler(asks(judges)), judges, BACKWARDS)

    assert answer == Refuse(
        400, "A sentinel rejected the call to weather_in_paris: Not Paris."
    )


@pytest.mark.anyio
async def test_an_eval_is_told_of_the_calls_in_the_replys_order() -> None:
    judges = Judges(Tokyo="reject", Lima="terminate")
    handler = await holding(Handler(asks(judges)))

    # Cairo's judge finishes before any other, and Oslo's never does
    answer = await _answered(
        handler, judges, ["Cairo", "Lima", "Tokyo", "Paris"], sample="sample_123"
    )
    result = await handler.request_result("request_456", "eval_789")

    assert answer == _ended("Lima", "sample")
    assert not isinstance(result, str)
    assert result.latest.judged is not None
    # what the reply came to: every call up to the one that ended it
    assert [
        (judged.call, judged.decision and judged.decision.action, len(judged.records))
        for judged in result.latest.judged.judged
    ] == [
        (IDS["Paris"], "proceed", 1),
        (IDS["Tokyo"], "reject", 1),
        (IDS["Lima"], "terminate", 1),
    ]
    # what was done: the calls after it were being judged too
    assert [(record.call, record.kind) for record in result.records] == [
        (IDS["Paris"], "record"),
        (IDS["Tokyo"], "record"),
        (IDS["Lima"], "record"),
        (IDS["Oslo"], "cancelled"),
        (IDS["Cairo"], "record"),
    ]
    assert [(stage.call, stage.judged, stage.reason) for stage in result.stages] == [
        (IDS["Paris"], True, None),
        (IDS["Tokyo"], True, None),
        (IDS["Lima"], True, None),
        (IDS["Oslo"], False, "terminated"),
        (IDS["Cairo"], True, None),
    ]


class CountingJudge(ModelAPI):
    """A judge model, `counting/<name>`, that takes a moment over each call and counts them."""

    calls = 0
    in_flight = 0
    most_in_flight = 0

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        counted = CountingJudge
        counted.calls += 1
        counted.in_flight += 1
        counted.most_in_flight = max(counted.most_in_flight, counted.in_flight)
        try:
            await anyio.sleep(0.02)
        finally:
            counted.in_flight -= 1
        return ModelOutput.from_content(self.model_name, "0.1")

    def connection_key(self) -> str:
        return self.model_name


modelapi(name="counting")(CountingJudge)


@pytest.fixture
def counting() -> Generator[type[CountingJudge]]:
    """The `counting/` judge model, with nothing counted yet."""
    CountingJudge.calls = CountingJudge.most_in_flight = 0
    yield CountingJudge


@monitor
def suspicion() -> Monitor:
    """Score each call as a judge model does."""

    async def score(context: Context, step: BeforeToolCall) -> Observation:
        output = await context.host.generate(f"Suspicious? {step.call.arguments}")
        return Observation.score(float(output.completion))

    return score


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_judge_calls_in_flight_never_exceed_the_judge_models_connections(
    counting: type[CountingJudge],
) -> None:
    judge = ModelConfig(
        model="counting/judge", config=GenerateConfig(max_connections=3)
    )
    handler = Handler(
        threshold(suspicion(), terminate_at=0.9), host=SidecarHost({"monitor": judge})
    )
    answers: list[Answer] = []

    async def exchange(id: str) -> None:
        await handler.request(request(id))
        answers.append(await handler.reply(reply(TURN, id=id)))

    # two replies at once, since the limit is the judge model's and not a reply's
    async with anyio.create_task_group() as group:
        group.start_soon(exchange, "a")
        group.start_soon(exchange, "b")

    assert answers == [Pass(), Pass()]
    assert counting.calls == 2 * len(CITIES)
    assert counting.most_in_flight == 3


@protocol
def takes(seconds: float) -> Protocol:
    """Let each call go after `seconds`, as a monitor that asks a slow model does."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep(seconds)
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_a_reply_takes_as_long_as_its_slowest_judge_not_as_all_of_them() -> None:
    handler = await holding(Handler(takes(0.5)))
    await handler.request(request(sample="sample_123"))

    started = time.monotonic()
    answer = await handler.reply(reply(TURN))
    elapsed = time.monotonic() - started
    result = await handler.request_result("request_456", "eval_789")

    assert answer == Pass()
    # one after another, the five would take 2.5 seconds
    assert 0.45 < elapsed < 1.5
    # and the time told is the time the client waited, not the five added up
    assert not isinstance(result, str)
    assert 0.45 < result.latest.judging_time <= elapsed


class Person:
    """A person who is asked about calls, by a channel or a host, and approves each but the one they stop at."""

    def __init__(self, stops_at: str) -> None:
        self.stops_at = stops_at
        self.asked: list[str] = []
        self.deciding = 0

    async def decide(self, step: Any) -> HumanAnswer:
        assert isinstance(step, BeforeToolCall)
        city = step.call.arguments["location"]
        self.asked.append(city)
        self.deciding += 1
        # asked one thing at a time
        assert self.deciding == 1
        await anyio.sleep(0.01)
        self.deciding -= 1
        return HumanAnswer(decision="terminate" if city == self.stops_at else "approve")


_person: ContextVar[Person] = ContextVar("person")


async def asks_the_person(question: HumanQuestion) -> HumanAnswer:
    """A team's own review tool, which the person sits at."""
    return await _person.get().decide(question.step)


class _AsksThePerson(SidecarHost):
    """A host that asks the person its own way."""

    async def ask_human(self, step: Any, escalations: Any, choices: Any) -> HumanAnswer:
        return await _person.get().decide(step)


@pytest.mark.anyio
@pytest.mark.parametrize("through", ["a channel", "the host"])
async def test_a_person_is_asked_about_one_call_at_a_time_in_the_replys_order(
    through: str,
) -> None:
    person = Person(stops_at="Oslo")
    _person.set(person)
    # Tokyo's judge lets its call go, so the person isn't asked about it
    judges = Judges(**dict.fromkeys(("Paris", "Lima", "Oslo", "Cairo"), "escalate"))
    channel = asks_the_person if through == "a channel" else None
    handler = Handler(
        sequential([asks(judges), human(stages=["tool_call"], channel=channel)]),
        host=_AsksThePerson(),
    )

    # every judge finishes before the person is asked, the last call's first
    answer = await _answered(handler, judges, BACKWARDS)

    assert answer == _ended("Oslo")
    # nor about Cairo, whose judge was first to want them asked: they had
    # stopped the run at Oslo
    assert person.asked == ["Paris", "Lima", "Oslo"]
