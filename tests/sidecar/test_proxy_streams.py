import base64
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Literal

import anyio
import httpx
import pytest

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeToolCall
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler, Refuse, Replace
from inspect_sentinel.sidecar._handler import RequestResult
from inspect_sentinel.sidecar._json_rpc import (
    INVALID_PARAMS,
    UNKNOWN_STREAM,
    UNREADABLE,
)
from inspect_sentinel.sidecar._proxy_endpoint import PATH, proxy_app
from inspect_sentinel.sidecar._proxy_streams import PENDING_BYTES, RELEASE_BYTES
from inspect_sentinel.sidecar._reply_stream import KEEPALIVE
from tests.sidecar._traffic import (
    JSON,
    STREAM,
    RecordingHandler,
    anthropic_recorded,
    holding,
    message,
    reply,
    request,
    weather_rule,
)
from tests.sidecar.test_early_release import fails_after, slowly

_BODY = anthropic_recorded("parallel-tool-calls")


@asynccontextmanager
async def _serving(
    handler: Handler, **options: Any
) -> AsyncGenerator[httpx.AsyncClient]:
    # the app's lifespan, in which reply streams run, as uvicorn runs it
    app = proxy_app(handler, **options)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
        ) as client:
            yield client


async def _call(
    client: httpx.AsyncClient, method: str, **params: Any
) -> dict[str, Any]:
    answered = await client.post(
        PATH, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    )
    return answered.json()


def _begun(status: int = 200, content_type: str = STREAM) -> dict[str, Any]:
    return {
        "id": "x",
        "provider": "anthropic",
        "model": "claude-test",
        "user": "user-1",
        "status": status,
        "content_type": content_type,
    }


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


async def _feed(client: httpx.AsyncClient, body: bytes, size: int = 97) -> None:
    for seq, at in enumerate(range(0, len(body), size)):
        fed = await _call(
            client, "reply_chunk", id="x", seq=seq, data=_b64(body[at : at + size])
        )
        assert fed == {"jsonrpc": "2.0", "id": 1, "result": {"taken": True}}
    await _call(client, "end_reply", id="x")


async def _collect(client: httpx.AsyncClient) -> list[dict[str, Any]]:
    # what the caller is sent, polled as a proxy hook polls, to the end
    outputs: list[dict[str, Any]] = []
    while not outputs or outputs[-1]["kind"] not in (
        "finished",
        "refuse",
        "error_event",
    ):
        answered = await _call(client, "next_release", id="x", after=len(outputs))
        outputs += answered["result"]["outputs"]
        assert answered["result"]["position"] == len(outputs)
    return outputs


def _sent(outputs: list[dict[str, Any]]) -> bytes:
    return b"".join(
        base64.b64decode(output["data"])
        for output in outputs
        if output["kind"] in ("release", "error_event")
    )


@pytest.mark.anyio
@pytest.mark.parametrize("release", ["whole", "early"])
@pytest.mark.parametrize(
    ("action", "city"),
    [("reject", "Tokyo"), ("reject", "Cairo"), ("terminate", "Tokyo")],
)
async def test_a_reply_handed_over_as_it_arrives_comes_to_what_judge_reply_does(
    release: str, action: str, city: str
) -> None:
    whole = Handler(weather_rule(action, city))
    await whole.request(request(stream=True))
    expected = await whole.reply(reply(_BODY, content_type=STREAM))
    handler = Handler(weather_rule(action, city), release=release)  # type: ignore[arg-type]
    await handler.request(request(stream=True))

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            assert (await _call(client, "begin_reply", **_begun()))["result"] == {
                "taken": True
            }
            outputs: list[dict[str, Any]] = []
            async with anyio.create_task_group() as group:

                async def collect() -> None:
                    outputs.extend(await _collect(client))

                group.start_soon(collect)
                await _feed(client, _BODY)

    last = outputs[-1]
    if isinstance(expected, Refuse):
        if last["kind"] == "refuse":
            assert (last["status"], last["message"]) == (
                expected.status,
                expected.message,
            )
        else:
            assert last["kind"] == "error_event"
            assert expected.message.encode() in _sent([last])
    else:
        assert last["kind"] == "finished"
        given = expected.body if isinstance(expected, Replace) else _BODY
        assert _sent(outputs) == given


@protocol
def waits_for(go: anyio.Event, asked: anyio.Event) -> Protocol:
    """Let every call go once `go` is set, setting `asked` when first asked."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        asked.set()
        await go.wait()
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_text_is_released_to_the_proxy_hook_before_the_turn_is_judged() -> None:
    go, asked = anyio.Event(), anyio.Event()
    handler = Handler(waits_for(go, asked), release="early")
    await handler.request(request(stream=True))

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            await _call(client, "begin_reply", **_begun())
            await _call(client, "reply_chunk", id="x", seq=0, data=_b64(_BODY))
            answered = await _call(client, "next_release", id="x", after=0)
            released = _sent(answered["result"]["outputs"])
            # the text is out, and nothing is judged before the turn has ended
            assert b"text_delta" in released and b"tool_use" not in released
            assert not asked.is_set()
            await _call(client, "end_reply", id="x")
            await asked.wait()
            go.set()
            outputs = answered["result"]["outputs"]
            while outputs[-1]["kind"] != "finished":
                outputs += (
                    await _call(client, "next_release", id="x", after=len(outputs))
                )["result"]["outputs"]

    assert _sent(outputs) == _BODY


@pytest.mark.anyio
async def test_every_call_can_be_sent_again() -> None:
    handler = Handler(weather_rule("reject", "Cairo"))
    await handler.request(request(stream=True))

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            for _ in range(2):
                assert "result" in await _call(client, "begin_reply", **_begun())
            other = await _call(client, "begin_reply", **(_begun() | {"status": 201}))
            assert other["error"]["code"] == INVALID_PARAMS
            half = len(_BODY) // 2
            for _ in range(2):
                assert "result" in await _call(
                    client, "reply_chunk", id="x", seq=0, data=_b64(_BODY[:half])
                )
            changed = await _call(client, "reply_chunk", id="x", seq=0, data=_b64(b"x"))
            assert changed["error"]["code"] == INVALID_PARAMS
            skipped = await _call(client, "reply_chunk", id="x", seq=2, data=_b64(b"x"))
            assert skipped["error"]["code"] == INVALID_PARAMS
            await _call(client, "reply_chunk", id="x", seq=1, data=_b64(_BODY[half:]))
            for _ in range(2):
                await _call(client, "end_reply", id="x")
            outputs = await _collect(client)
            # the last answer lost, and asked for again from the same place:
            # the same end
            last = len(outputs) - 1
            again = await _call(client, "next_release", id="x", after=last)
            assert again["result"]["outputs"] == outputs[last:]
            # once the proxy hook has the end, the stream is let go of
            done = await _call(client, "next_release", id="x", after=len(outputs))
            assert done["result"]["outputs"] == []
            gone = await _call(client, "next_release", id="x", after=len(outputs))
            assert gone["error"]["code"] == UNKNOWN_STREAM

    assert _sent(outputs) == _BODY


@pytest.mark.anyio
async def test_a_stream_never_begun_is_unknown() -> None:
    async with _serving(Handler(weather_rule())) as client:
        answered = await _call(client, "next_release", id="nowhere", after=0)

    assert answered["error"]["code"] == UNKNOWN_STREAM


@pytest.mark.anyio
async def test_a_wait_with_nothing_ready_is_not_the_end() -> None:
    handler = Handler(weather_rule())
    await handler.request(request(stream=True))

    async with _serving(handler, poll_seconds=0.01) as client:
        await _call(client, "begin_reply", **_begun())
        answered = await _call(client, "next_release", id="x", after=0)

    assert answered["result"] == {"position": 0, "outputs": []}


@pytest.mark.anyio
async def test_a_reply_that_cant_be_judged_is_an_error_asked_again_and_again() -> None:
    handler = await holding(Handler(weather_rule()))
    await handler.request(request(sample="sample_123", stream=True))

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            await _call(client, "begin_reply", **_begun())
            await _feed(client, b"event: nonsense\ndata: {}\n\n")
            for _ in range(2):
                answered = await _call(client, "next_release", id="x", after=0)
                assert answered["error"]["code"] == UNREADABLE

    assert await _latest(handler) == ("not_judged", "unreadable")


@pytest.mark.anyio
async def test_an_aborted_stream_is_recorded_as_cut_off_and_let_go_of() -> None:
    handler = await holding(Handler(weather_rule()))
    await handler.request(request(sample="sample_123", stream=True))

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            await _call(client, "begin_reply", **_begun())
            await _call(client, "reply_chunk", id="x", seq=0, data=_b64(_BODY[:100]))
            for _ in range(2):
                assert "result" in await _call(client, "abort_reply", id="x")
            answered = await _call(client, "next_release", id="x", after=0)
            assert answered["error"]["code"] == UNKNOWN_STREAM
            while (await _latest(handler))[0] != "not_judged":
                await anyio.sleep(0.01)

    assert await _latest(handler) == ("not_judged", "cut_off")


@pytest.mark.anyio
async def test_a_stream_its_proxy_hook_forgot_expires() -> None:
    handler = await holding(Handler(weather_rule()))
    await handler.request(request(sample="sample_123", stream=True))

    with anyio.fail_after(10):
        async with _serving(handler, stream_expiry=0.05) as client:
            await _call(client, "begin_reply", **_begun())
            # no call names the stream again, and the sweep aborts it
            while (await _latest(handler))[0] != "not_judged":
                await anyio.sleep(0.01)

    assert await _latest(handler) == ("not_judged", "cut_off")


@pytest.mark.anyio
async def test_a_proxy_hook_that_doesnt_collect_holds_back_its_chunks() -> None:
    handler = Handler(weather_rule())
    await handler.request(request())
    error = json.dumps({"type": "error", "error": {"message": "x" * 400}}).encode()
    fed = 0
    outputs: list[dict[str, Any]] = []

    with anyio.fail_after(10):
        async with _serving(handler, max_pending_bytes=100) as client:
            await _call(
                client,
                "begin_reply",
                **_begun(status=500, content_type="application/json"),
            )

            async def feed() -> None:
                nonlocal fed
                for seq in range(20):
                    await _call(
                        client, "reply_chunk", id="x", seq=seq, data=_b64(error)
                    )
                    fed += 1
                await _call(client, "end_reply", id="x")

            async with anyio.create_task_group() as group:
                group.start_soon(feed)
                await anyio.wait_all_tasks_blocked()
                # nothing collected: the stream, and with it the chunks, wait
                assert fed < 20
                outputs += await _collect(client)

    assert _sent(outputs) == error * 20


_LONG = "x" * (5 * RELEASE_BYTES // 2)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "body"),
    [
        (200, message({"type": "text", "text": _LONG}, stop_reason="end_turn")),
        (500, json.dumps({"type": "error", "error": {"message": _LONG}}).encode()),
    ],
)
async def test_a_release_longer_than_its_bound_goes_out_in_outputs_within_it(
    status: int, body: bytes
) -> None:
    handler = Handler(weather_rule())
    await handler.request(request())
    answers: list[list[dict[str, Any]]] = []

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            await _call(
                client, "begin_reply", **_begun(status=status, content_type=JSON)
            )
            async with anyio.create_task_group() as group:

                async def collect() -> None:
                    # as `_collect` polls, keeping each answer apart
                    outputs: list[dict[str, Any]] = []
                    while not outputs or outputs[-1]["kind"] not in (
                        "finished",
                        "refuse",
                        "error_event",
                    ):
                        answered = await _call(
                            client, "next_release", id="x", after=len(outputs)
                        )
                        answers.append(answered["result"]["outputs"])
                        outputs += answers[-1]

                group.start_soon(collect)
                # one chunk, so that the release is the whole reply: judged
                # whole when it succeeded, passed on as it came when it failed
                await _feed(client, body, size=len(body))

    outputs = [output for answer in answers for output in answer]
    released = [base64.b64decode(o["data"]) for o in outputs if o["kind"] == "release"]
    assert outputs[-1] == {"kind": "finished"}
    assert b"".join(released) == body
    assert max(len(data) for data in released) == RELEASE_BYTES
    # an answer holds what waited, under the bound, and one output more
    assert max(sum(len(o.get("data", "")) for o in a) for a in answers) < (
        PENDING_BYTES + len(_b64(bytes(RELEASE_BYTES)))
    )


async def _latest(handler: Handler) -> tuple[str, str | None]:
    result = await handler.request_result("request_456", "eval_789")
    assert isinstance(result, RequestResult)
    return result.latest.state, result.latest.reason


@pytest.mark.anyio
# asyncio's own tasks are listed by name, as anyio names them
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_an_abort_lets_go_of_a_stream_waiting_for_room() -> None:
    import asyncio

    handler = Handler(weather_rule())
    await handler.request(request())
    error = json.dumps({"type": "error", "error": {"message": "x" * 400}}).encode()

    with anyio.fail_after(10):
        async with _serving(handler, max_pending_bytes=100) as client:
            await _call(
                client,
                "begin_reply",
                **_begun(status=500, content_type="application/json"),
            )
            for seq in range(4):
                await _call(client, "reply_chunk", id="x", seq=seq, data=_b64(error))
            # nothing collected, so the stream waits for room
            await anyio.wait_all_tasks_blocked()
            assert any(
                task.get_name().endswith("._collect") for task in asyncio.all_tasks()
            )
            await _call(client, "abort_reply", id="x")
            await anyio.wait_all_tasks_blocked()
            waiting = [
                task
                for task in asyncio.all_tasks()
                if task.get_name().endswith("._collect") and not task.done()
            ]

    assert waiting == []


@pytest.mark.anyio
async def test_a_stream_is_let_go_of_as_soon_as_its_end_is_acknowledged() -> None:
    handler = Handler(weather_rule("reject", "Cairo"))
    await handler.request(request(stream=True))

    with anyio.fail_after(10):
        async with _serving(handler, poll_seconds=30) as client:
            await _call(client, "begin_reply", **_begun())
            await _feed(client, _BODY)
            outputs = await _collect(client)
            # answered at once, though the wait for output is 30 seconds
            with anyio.fail_after(5):
                done = await _call(client, "next_release", id="x", after=len(outputs))
            assert done["result"]["outputs"] == []
            gone = await _call(client, "next_release", id="x", after=len(outputs))

    assert gone["error"]["code"] == UNKNOWN_STREAM


@pytest.mark.anyio
@pytest.mark.parametrize("carried", [True, False])
async def test_a_proxy_hook_is_given_keepalives_only_if_it_can_send_them(
    carried: bool,
) -> None:
    handler = Handler(slowly(0.2, "proceed"), release="early", keepalive=0.02)
    await handler.request(request(stream=True))

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            await _call(client, "begin_reply", **_begun(), keepalive=carried)
            await _feed(client, _BODY)
            outputs = await _collect(client)

    kept_alive = {"kind": "release", "data": _b64(KEEPALIVE)}
    assert (kept_alive in outputs) == carried
    assert outputs[-1] == {"kind": "finished"}


@pytest.mark.anyio
async def test_a_chunk_sent_again_while_it_waits_is_taken_only_once_it_is_in() -> None:
    handler = Handler(weather_rule())
    await handler.request(request())
    part = json.dumps({"type": "error", "error": {"message": "x" * 400}}).encode()
    taken: list[int] = []
    blocked = 0
    outputs: list[dict[str, Any]] = []

    with anyio.fail_after(10):
        async with _serving(handler, max_pending_bytes=100) as client:
            await _call(
                client,
                "begin_reply",
                **_begun(status=500, content_type="application/json"),
            )

            async def send(seq: int) -> None:
                await _call(client, "reply_chunk", id="x", seq=seq, data=_b64(part))
                taken.append(seq)

            async def rest(after: int) -> None:
                for seq in range(after + 1, 8):
                    await send(seq)
                await _call(client, "end_reply", id="x")

            async with anyio.create_task_group() as group:
                # chunks until one waits, as nothing is collected
                blocked = 0
                while True:
                    group.start_soon(send, blocked)
                    await anyio.wait_all_tasks_blocked()
                    if blocked not in taken:
                        break
                    blocked += 1
                # the proxy hook gives up waiting, and sends it again
                group.start_soon(send, blocked)
                await anyio.wait_all_tasks_blocked()
                assert blocked not in taken
                group.start_soon(rest, blocked)
                outputs = await _collect(client)

    assert taken.count(blocked) == 2
    assert _sent(outputs) == part * 8


@pytest.mark.anyio
async def test_an_error_event_for_a_turn_not_judged_says_why() -> None:
    handler = Handler(fails_after(0.2), release="early", keepalive=0.02)
    await handler.request(request(stream=True))

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            await _call(client, "begin_reply", **_begun())
            await _feed(client, _BODY)
            outputs = await _collect(client)

    assert outputs[-1]["kind"] == "error_event"
    assert outputs[-1]["not_judged"] == "error"


@pytest.mark.anyio
async def test_a_replys_headers_reach_the_handler_as_it_begins() -> None:
    handler = RecordingHandler(weather_rule())
    await handler.request(request(stream=True))

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            begun = await _call(
                client,
                "begin_reply",
                **_begun(),
                headers={"Request-Id": "req_011", "Retry-After": "7"},
            )
            assert begun["result"] == {"taken": True}
            await _feed(client, _BODY)
            await _call(client, "end_reply", id="x")
            await _collect(client)

    # the handler gets the headers with the reply, under lowercase names
    (shown,) = handler.replies
    assert shown.headers == {"request-id": "req_011", "retry-after": "7"}


@pytest.mark.anyio
@pytest.mark.parametrize("release", ["whole", "early"])
@pytest.mark.parametrize("content_type", [STREAM, JSON])
async def test_a_reply_stream_begun_and_aborted_with_nothing_fed_is_recorded_as_cut_off(
    release: Literal["whole", "early"], content_type: str
) -> None:
    # A proxy hook begins a reply stream and aborts it with nothing fed, to
    # say that no reply will come. That happens when its caller goes away
    # before the provider answers.
    handler = await holding(Handler(weather_rule(), release=release))
    await handler.request(request(sample="sample_123", stream=content_type == STREAM))

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            begun = await _call(
                client,
                "begin_reply",
                **_begun(content_type=content_type),
                keepalive=False,
            )
            assert begun["result"] == {"taken": True}
            assert "result" in await _call(client, "abort_reply", id="x")
            while (await _latest(handler))[0] != "not_judged":
                await anyio.sleep(0.01)

    assert await _latest(handler) == ("not_judged", "cut_off")


@pytest.mark.anyio
@pytest.mark.parametrize("release", ["whole", "early"])
async def test_an_error_received_whole_is_kept_though_its_reply_stream_is_then_aborted(
    release: Literal["whole", "early"],
) -> None:
    # A proxy hook begins a reply stream before the provider's first chunk, so
    # that keepalives can flow. The provider then fails. The hook passes the
    # error to `judge_reply`, and aborts the stream afterwards.
    handler = RecordingHandler(weather_rule(), release=release)
    await holding(handler)
    await handler.request(request(sample="sample_123", stream=True))
    error = b'{"type":"error","error":{"type":"overloaded_error"}}'

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            await _call(client, "begin_reply", **_begun())
            answered = await _call(
                client,
                "judge_reply",
                **_begun(status=529, content_type=JSON),
                headers={"retry-after": "7"},
                body=_b64(error),
            )
            assert answered["result"] == {"action": "pass"}
            assert "result" in await _call(client, "abort_reply", id="x")
            # give the aborted stream time to run: it must not record a cut-off
            await anyio.wait_all_tasks_blocked()

    (shown,) = handler.replies
    assert (shown.status, shown.headers, shown.body) == (
        529,
        {"retry-after": "7"},
        error,
    )
    assert await _latest(handler) == ("not_judged", "provider_error")
