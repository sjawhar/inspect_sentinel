"""A request's body is read once for all that judge it, and none of them changes it for the next."""

import base64
import contextlib
import gc
import json
import weakref
from collections.abc import Callable
from functools import partial
from typing import Any, Literal

import anyio
import httpx
import pytest

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor, protocol
from inspect_sentinel._final import decide_final
from inspect_sentinel._protocols import concurrent
from inspect_sentinel._report import Decision, Escalations, Observation
from inspect_sentinel._results import MonitorFailedError
from inspect_sentinel._runner import run_monitors
from inspect_sentinel._step import BeforeGenerate, Step
from inspect_sentinel._types import Monitor, Monitors, Protocol
from inspect_sentinel.sidecar import (
    Handler,
    JudgingTimeoutError,
    Refuse,
    _handler,
    _history,
    _json,
    _wire,
)
from inspect_sentinel.sidecar._exchange import MAX_BODY_BYTES
from inspect_sentinel.sidecar._json import read_shared
from inspect_sentinel.sidecar._json_rpc import SENTINEL_FAILED, RpcError
from inspect_sentinel.sidecar._proxy_endpoint import PATH, proxy_app
from inspect_sentinel.sidecar._proxy_streams import (
    BeginReplyParams,
    NextReleaseParams,
    ReplyChunkParams,
    ReplyStreams,
    StreamParams,
)
from inspect_sentinel.sidecar._state import Held
from tests.sidecar._traffic import (
    STREAM,
    anthropic_stream,
    gemini_request,
    holding,
    left_to_the_collector,
    message,
    openai_ran,
    openai_request,
    ran,
    reply,
    request,
    weather,
    weather_rule,
)

_RESULT = "Rain, as the tool said."

# with a default, which inspect_ai's reader puts in the tool as it finds it
_WEATHER: dict[str, Any] = {
    "type": "object",
    "properties": {"location": {"type": "object", "default": {"city": "Oslo"}}},
}

# A provider's own search, without the id that a client may leave out: inspect_ai's
# converter writes one into the item it reads.
_SEARCH: dict[str, Any] = {
    "type": "web_search_call",
    "status": "completed",
    "action": {"type": "search", "query": "weather"},
}

# For each API: the provider, the format, and the body of a request that offers a
# tool and holds a call of it with its result.
_REQUESTS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "anthropic": (
        "anthropic",
        "anthropic-messages",
        json.loads(
            request(
                then=ran("Oslo", _RESULT),
                tools=[{"name": "get_weather", "input_schema": _WEATHER}],
            ).body
        ),
    ),
    "chat": (
        "openai",
        "openai-chat",
        openai_request("chat", openai_ran("chat", _RESULT))
        | {
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": _WEATHER},
                }
            ]
        },
    ),
    "responses": (
        "openai",
        "openai-responses",
        openai_request(
            "responses",
            [
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [
                        {
                            "type": "function",
                            "name": "get_weather",
                            "parameters": _WEATHER,
                        }
                    ],
                },
                *openai_ran("responses", _RESULT),
                _SEARCH,
                # given a role, it is also read as part of how the conversation opens
                _SEARCH | {"role": "developer"},
            ],
        ),
    ),
    "gemini": (
        "google",
        "google-generate-content",
        gemini_request(
            [
                {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "name": "get_weather",
                                "args": {"location": "Oslo"},
                            }
                        }
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "get_weather",
                                "response": {"output": _RESULT},
                            }
                        }
                    ],
                },
            ]
        )
        | {
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": "get_weather",
                            "description": "Get it.",
                            "parameters": _WEATHER,
                        }
                    ]
                }
            ]
        },
    ),
}


async def _judge(api: str, sentinel: Protocol) -> None:
    # as a proxy hands it over, to a sidecar that passes it on
    provider, format, body = _REQUESTS[api]
    app = proxy_app(Handler(sentinel))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        answered = await client.post(
            PATH,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "judge_request",
                "params": {
                    "id": "x",
                    "provider": provider,
                    "format": format,
                    "model": "model-test",
                    "user": "user-1",
                    "headers": {},
                    "body": body,
                },
            },
        )
    assert answered.json()["result"]["action"] == "pass"


@pytest.mark.anyio
@pytest.mark.parametrize("api", _REQUESTS)
async def test_a_request_is_parsed_twice_however_many_read_it(
    api: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a conversation can be hundreds of kilobytes long, and reading it is much of
    # what a request costs
    parsed: list[str] = []
    loads = json.loads

    def counted(text: str | bytes, **options: Any) -> Any:
        if isinstance(text, str) and _RESULT in text:
            parsed.append(text)
        return loads(text, **options)

    monkeypatch.setattr(json, "loads", counted)

    await _judge(api, weather_rule())

    # as part of the proxy's call, and once more for inspect_ai's converters,
    # which can write into what they read
    assert len(parsed) == 2


@protocol
def changes_its_tools() -> Protocol:
    """Write into the tools that it is shown, which are its own to change."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        assert step.tools
        for tool in step.tools:
            tool.parameters.properties["location"].default["city"] = "Tokyo"
        return Decision.proceed()

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("api", _REQUESTS)
@pytest.mark.parametrize("sentinel", [weather_rule, changes_its_tools])
async def test_nothing_changes_a_request_for_its_next_reader(
    sentinel: Callable[[], Protocol], api: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    read: list[tuple[bytes, object]] = []

    def noted(body: bytes) -> object:
        value = read_shared(body)
        read.append((body, value))
        return value

    for reader in (_wire, _history):
        monkeypatch.setattr(reader, "read_shared", noted)

    await _judge(api, sentinel())

    assert len(read) > 1
    for body, value in read:
        assert value == json.loads(body)


def test_requests_read_in_turns_are_each_given_as_their_own() -> None:
    # as when two are judged at once
    one, other = b'{"stream": true}', b'{"stream": null}'

    read = [read_shared(body) for body in (one, other, one, bytes(bytearray(one)))]

    assert read == [{"stream": True}, {"stream": None}, *[{"stream": True}] * 2]


@pytest.mark.anyio
async def test_what_was_read_of_a_request_goes_once_it_is_judged() -> None:
    await Handler(weather_rule()).request(request())

    assert _json._shared is None


@protocol
def ends_badly(at: str, how: str) -> Protocol:
    """Fail at a stage, wait there for longer than the server lets it, end the run there, or decide there for every sentinel above."""

    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        if type(step).__name__ == at:
            if how == "fails":
                raise RuntimeError("The rule broke.")
            if how == "waits":
                await anyio.sleep_forever()
            if how == "ends the run":
                return Decision.terminate("No.")
            decide_final(Decision.terminate("No."))
        return Decision.proceed()

    return decide


class Broke(RuntimeError):
    """A `RuntimeError` that a weak reference can be made to."""


@monitor
def breaks_down(raised: list[weakref.ref[Broke]] | None = None) -> Monitor:
    """Fail at every request, and note what was raised."""

    async def observe(context: Context, step: BeforeGenerate) -> Observation | None:
        error = Broke("The monitor broke.")
        if raised is not None:
            raised.append(weakref.ref(error))
        try:
            raise error
        finally:
            del error

    return observe


@protocol
def goes_on_without(monitors: Monitors) -> Protocol:
    """Proceed whatever becomes of the monitors."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        assert (await run_monitors(monitors, context, step)).failed
        return Decision.proceed()

    return decide


@protocol
def needs(monitors: Monitors) -> Protocol:
    """Read what every monitor reported, which raises if one failed."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        observations = await run_monitors(monitors, context, step)
        assert observations.max_suspicion() is None
        return Decision.proceed()

    return decide


def _beside_a_wait(how: str) -> Protocol:
    at = "BeforeGenerate"
    return concurrent({"one": ends_badly(at, how), "other": ends_badly(at, "waits")})


# each way that the judging of a call can end, by the sentinel that brings it on
_ENDS: dict[str, Callable[[], Protocol]] = {
    "it passes": weather_rule,
    "a monitor fails, which its protocol allows": lambda: goes_on_without(
        [breaks_down()]
    ),
    "a monitor fails, which its protocol does not allow": lambda: needs(
        [breaks_down()]
    ),
    **{
        f"one sentinel {how} while another waits": partial(_beside_a_wait, how)
        for how in ("fails", "ends the run", "decides for all")
    },
    **{
        f"the sentinel {how} at {at}": partial(ends_badly, at, how)
        for at in ("BeforeGenerate", "AfterGenerate", "BeforeToolCall")
        for how in ("fails", "waits", "decides for all")
    },
}


@pytest.mark.anyio
@pytest.mark.parametrize("evals", [False, True], ids=["an agent's", "an eval's"])
@pytest.mark.parametrize("calls", [1, 2], ids=["one call", "two calls"])
@pytest.mark.parametrize("end", _ENDS)
async def test_no_text_of_a_judged_call_waits_for_the_garbage_collector(
    end: str, calls: int, evals: bool
) -> None:
    handler = await holding(Handler(_ENDS[end](), judging_timeout=0.05))

    async def judge(n: int) -> None:
        id, text = f"x{n}", f"{n} {_RESULT}"
        sample = f"sample-{n}" if evals else None
        blocks = [weather(text, f"toolu_{k}") for k in range(calls)]
        # whatever the judging raises goes to the proxy, which has it logged
        with contextlib.suppress(RuntimeError, JudgingTimeoutError):
            asked = await handler.request(
                request(id, text, ran("Oslo", text, "toolu_9"), sample=sample)
            )
            if not isinstance(asked, Refuse):
                await handler.reply(reply(message(*blocks), id=id))

    async with handler.serving():
        assert await left_to_the_collector(judge, _RESULT) == []


@protocol
def fails_once_cancelled() -> Protocol:
    """Fail when the judging is cancelled, as a sentinel that cleans up may."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        try:
            await anyio.sleep_forever()
        except anyio.get_cancelled_exc_class() as ex:
            raise RuntimeError("The rule broke.") from ex

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("evals", [False, True], ids=["an agent's", "an eval's"])
async def test_no_text_of_a_call_whose_caller_went_away_waits_for_the_garbage_collector(
    evals: bool,
) -> None:
    handler = await holding(Handler(fails_once_cancelled()))

    async def judge(n: int) -> None:
        asked = request(
            f"x{n}", f"{n} {_RESULT}", sample=f"sample-{n}" if evals else None
        )

        caller = anyio.CancelScope()

        async def cut_off() -> None:
            await anyio.wait_all_tasks_blocked()
            caller.cancel()

        async with anyio.create_task_group() as group:
            group.start_soon(cut_off)
            # an agent's call is judged in its caller's own task, which then fails
            with caller, contextlib.suppress(RuntimeError):
                await handler.request(asked)
        await anyio.wait_all_tasks_blocked()

    async with handler.serving():
        assert await left_to_the_collector(judge, _RESULT) == []


@pytest.mark.anyio
@pytest.mark.parametrize("release", ["whole", "early"])
@pytest.mark.parametrize("ends", ["passes", "fails", "is aborted"])
async def test_no_text_of_a_reply_stream_waits_for_the_garbage_collector(
    ends: str, release: Literal["whole", "early"]
) -> None:
    fails = ends_badly("BeforeToolCall", "fails")
    handler = Handler(weather_rule() if ends == "passes" else fails, release=release)
    streams = ReplyStreams(
        handler,
        max_body_bytes=MAX_BODY_BYTES,
        not_judged=lambda ex, id: RpcError(SENTINEL_FAILED, "It was not judged."),
    )

    async def judge(n: int) -> None:
        id = f"x{n}"
        body = anthropic_stream(weather(f"{n} {_RESULT}"))
        await handler.request(request(id, stream=True))
        await streams.begin(
            BeginReplyParams(
                id=id,
                provider="anthropic",
                model="claude-test",
                status=200,
                content_type=STREAM,
            )
        )
        data = base64.b64encode(body).decode()
        await streams.chunk(ReplyChunkParams(id=id, seq=0, data=data))
        if ends != "is aborted":
            await streams.end(StreamParams(id=id))
            last, position = "", 0
            while last not in ("failed", "finished"):
                try:
                    got = await streams.next(NextReleaseParams(id=id, after=position))
                    last, position = got.outputs[-1].kind, got.position
                except RpcError:
                    last = "failed"
            assert last == ("finished" if ends == "passes" else "failed")
        await streams.abort(StreamParams(id=id))
        await anyio.wait_all_tasks_blocked()

    async with streams.serving():
        assert await left_to_the_collector(judge, _RESULT) == []


@pytest.mark.anyio
@pytest.mark.parametrize("allowed", [False, True], ids=["not allowed", "allowed"])
async def test_what_a_monitor_raised_is_not_kept_with_the_records(
    allowed: bool,
) -> None:
    # an exception holds the frames it passed through, and so the whole request,
    # and the records are kept for a day
    raised: list[weakref.ref[Broke]] = []
    broken = [breaks_down(raised)]
    handler = Handler(goes_on_without(broken) if allowed else needs(broken))

    with contextlib.nullcontext() if allowed else pytest.raises(MonitorFailedError):
        await handler.request(request())
    gc.collect()

    records = await handler.records("x") or []
    assert "failed" in [record.kind for record in records]
    assert [error() for error in raised] == [None]


@protocol
def waits_within_a_limit() -> Protocol:
    """Wait with a time limit, as each call to a judge model does, and let every step go on."""

    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        with anyio.move_on_after(3600):
            await anyio.lowlevel.checkpoint()
        return Decision.proceed()

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("evals", [False, True], ids=["an agent's", "an eval's"])
async def test_no_call_stays_with_the_timers_of_its_judging(evals: bool) -> None:
    # asyncio keeps a timer that was cancelled, with the context it was set in
    def held() -> int:
        gc.collect()
        return sum(isinstance(found, Held) for found in gc.get_objects())

    handler = await holding(Handler(waits_within_a_limit()))
    before = held()

    async with handler.serving():
        for n in range(3):
            sample = f"sample-{n}" if evals else None
            await handler.request(request(f"x{n}", sample=sample))
            await handler.reply(reply(message(weather("Paris")), id=f"x{n}"))

        assert held() == before


@protocol
def keeps_what_it_raises(raised: list[weakref.ref[Broke]]) -> Protocol:
    """Fail at every request with an exception that its own frame still holds, as a sentinel or a library may."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        error = Broke("The rule broke.")
        raised.append(weakref.ref(error))
        raise error

    return decide


@pytest.mark.anyio
async def test_what_a_sentinel_leaves_in_cycles_is_bounded_by_the_bytes_judged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_handler, "COLLECT_EVERY", 1_000_000)
    raised: list[weakref.ref[Broke]] = []
    handler = Handler(keeps_what_it_raises(raised))
    left: list[int] = []

    gc.collect()
    gc.disable()
    try:
        for n in range(30):
            with pytest.raises(Broke):
                await handler.request(request(f"x{n}", "r" * 100_000))
            left.append(sum(error() is not None for error in raised))
    finally:
        gc.enable()

    # ten requests come to the bytes, and the one after them has them freed
    assert max(left) == 10


@pytest.mark.anyio
async def test_the_collector_runs_once_for_the_bytes_judged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_handler, "COLLECT_EVERY", 1_000_000)
    handler = Handler(weather_rule())
    half = "r" * 50_000
    ran_in_full: list[int] = []

    def noted(phase: str, info: dict[str, int]) -> None:
        if phase == "start" and info["generation"] == 2:
            ran_in_full.append(n)

    n = 0
    gc.disable()
    gc.callbacks.append(noted)
    try:
        for n in range(30):
            await handler.request(request(f"x{n}", half))
            await handler.reply(
                reply(message({"type": "text", "text": half}), id=f"x{n}")
            )
    finally:
        gc.callbacks.remove(noted)
        gc.enable()

    # half of the bytes are the replies', and the count then starts again
    assert ran_in_full == [10, 20]
