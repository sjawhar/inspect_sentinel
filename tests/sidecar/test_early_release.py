import asyncio
import contextlib
import json
import math
import re
from dataclasses import replace
from typing import Any, Literal

import anthropic
import anyio
import httpx
import httpx2
import openai
import pytest
import trio
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from google.genai.client import Client as GeminiClient

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import AfterGenerate, BeforeToolCall
from inspect_sentinel._types import Protocol, ProtocolGroup
from inspect_sentinel.sidecar import (
    ErrorEvent,
    Finished,
    Handler,
    Output,
    Refuse,
    Release,
    Replace,
    Reply,
    ReplyStart,
    ReplyStream,
    Request,
)
from inspect_sentinel.sidecar._errors import JudgingTimeoutError
from inspect_sentinel.sidecar._handler import RequestResult
from inspect_sentinel.sidecar._json import MAX_DEPTH
from inspect_sentinel.sidecar._reply_stream import KEEPALIVE
from inspect_sentinel.sidecar._wire import Format, UnreadableError
from tests.sidecar._traffic import (
    JSON,
    STREAM,
    anthropic_recorded,
    anthropic_stream,
    gemini_reply,
    gemini_request,
    holding,
    inspect_headers,
    message,
    openai_recorded,
    openai_request,
    reply,
    request,
    weather,
    weather_rule,
)

_FORMATS = ["anthropic", "chat", "responses", "gemini"]
# the formats whose SDKs skip an SSE comment, which Google's don't
_SKIPPING = ["anthropic", "chat", "responses"]


_FORMAT_OF: dict[str, Format] = {
    "anthropic": "anthropic-messages",
    "chat": "openai-chat",
    "responses": "openai-responses",
    "gemini": "google-stream-generate-content",
}


def _exchange(name: str, *, inspect: bool) -> tuple[Request, Reply]:
    # a recorded reply calling get_weather for Paris, Tokyo and Lima at once
    if name == "anthropic":
        asked = (
            request(sample="sample_123", stream=True)
            if inspect
            else request(stream=True)
        )
        provider, body = "anthropic", anthropic_recorded("parallel-tool-calls")
    elif name == "gemini":
        provider, (_, body) = "google", gemini_reply("gemini stream")
        asked = Request(
            id="x",
            provider="google",
            model="gemini-test",
            user="user-1",
            body=json.dumps(gemini_request()).encode(),
            headers=inspect_headers() if inspect else {},
            format=_FORMAT_OF[name],
        )
    else:
        provider, (_, body) = "openai", openai_recorded(f"{name} stream")
        asked = Request(
            id="x",
            provider="openai",
            model="gpt-test",
            user="user-1",
            body=json.dumps(openai_request(name, stream=True)).encode(),
            headers=inspect_headers() if inspect else {},
        )
    return asked, Reply(
        id="x",
        provider=provider,
        model=asked.model,
        user="user-1",
        status=200,
        content_type=STREAM,
        body=body,
        format=_FORMAT_OF[name],
    )


@protocol
def noting(seen: list[tuple[str, str]], action: str, city: str) -> Protocol:
    """Decide `action` for a weather lookup of `city`, or of every city, noting each call and the message it was given."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        seen.append((step.call.id, step.message))
        # the Responses recording names a city with its country, "Tokyo, Japan"
        location = str(step.call.arguments.get("location", ""))
        if city != "every" and not location.startswith(city):
            return Decision.proceed()
        if action == "modify":
            changed = replace(step.call, arguments={"location": "Oslo"})
            return Decision(action="modify", modified=changed)
        if action == "terminate":
            return Decision.terminate("ended")
        return Decision.reject(f"lookup of {city}", message=f"{city} is not allowed.")

    return decide


def _start(reply: Reply) -> ReplyStart:
    return ReplyStart(
        id=reply.id,
        provider=reply.provider,
        model=reply.model,
        user=reply.user,
        status=reply.status,
        content_type=reply.content_type,
        format=reply.format,
    )


async def _streamed(stream: ReplyStream, body: bytes, size: int) -> list[Output]:
    outputs: list[Output] = []

    async def read() -> None:
        async for output in stream:
            outputs.append(output)

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            group.start_soon(read)
            for at in range(0, len(body), size):
                await stream.feed(body[at : at + size])
            await stream.end()
    return outputs


def _sent(outputs: list[Output]) -> bytes:
    return b"".join(o.data for o in outputs if isinstance(o, Release | ErrorEvent))


def _comparable(body: bytes) -> bytes:
    # inspect_ai gives a message a new id each time it is read
    return re.sub(rb'("id": )"[A-Za-z0-9]{22}"', rb'\1"id"', body)


@pytest.mark.anyio
@pytest.mark.parametrize("name", _FORMATS)
@pytest.mark.parametrize(
    ("action", "city"),
    [
        ("reject", "Tokyo"),
        ("reject", "Cairo"),
        ("modify", "Tokyo"),
        ("terminate", "Tokyo"),
        ("reject", "every"),
    ],
    ids=["one rejected", "none rejected", "one changed", "run ended", "all rejected"],
)
@pytest.mark.parametrize("size", [61, 1 << 30], ids=["chunks", "whole"])
@pytest.mark.parametrize("inspect", [False, True], ids=["any client", "inspect"])
async def test_a_reply_released_early_comes_to_what_it_does_held_whole(
    name: str, action: str, city: str, size: int, inspect: bool
) -> None:
    asked, reply = _exchange(name, inspect=inspect)
    whole = await holding(Handler(noting([], action, city)))
    await whole.request(asked)
    expected = await whole.reply(reply)
    early = await holding(Handler(noting([], action, city), release="early"))
    await early.request(asked)

    outputs = await _streamed(early.reply_stream(_start(reply)), reply.body, size)

    last = outputs[-1]
    if isinstance(expected, Refuse):
        # refused with its status while nothing had gone out, and with an
        # error event once something had
        if isinstance(last, Refuse):
            assert outputs == [last]
            assert (last.status, last.message) == (expected.status, expected.message)
        else:
            assert isinstance(last, ErrorEvent)
            assert expected.message.encode() in last.data
    else:
        assert last == Finished()
        given = expected.body if isinstance(expected, Replace) else reply.body
        assert _comparable(_sent(outputs)) == _comparable(given)


@protocol
def waits_for(go: anyio.Event, asked: anyio.Event) -> Protocol:
    """Let every call go, once `go` is set, setting `asked` when first asked."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        asked.set()
        await go.wait()
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_text_goes_out_as_it_arrives_and_a_call_only_once_the_turn_is_judged() -> (
    None
):
    asked, reply = _exchange("anthropic", inspect=False)
    go, judging = anyio.Event(), anyio.Event()
    handler = await holding(Handler(waits_for(go, judging), release="early"))
    await handler.request(asked)
    stream = handler.reply_stream(_start(reply))
    events = reply.body.split(b"\n\n")
    # the recording's text block, then its first call
    first_call = next(i for i, e in enumerate(events) if b'"tool_use"' in e)
    call_stop = next(
        i for i in range(first_call, len(events)) if b"content_block_stop" in events[i]
    )

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            outputs = stream.__aiter__()
            await stream.feed(b"\n\n".join(events[: call_stop + 1]) + b"\n\n")
            # the text is out before the turn has ended, and nothing is judged
            released = await outputs.__anext__()
            assert isinstance(released, Release)
            assert b"text_delta" in released.data
            assert b"tool_use" not in released.data
            assert not judging.is_set()
            await stream.feed(b"\n\n".join(events[call_stop + 1 :]))
            await stream.end()
            # the turn has ended and is judged, and the calls wait for it
            await judging.wait()
            go.set()
            rest = [output async for output in outputs]
            assert b"tool_use" in _sent(rest) and rest[-1] == Finished()
            assert _sent([released, *rest]) == reply.body


@pytest.mark.anyio
async def test_a_turn_of_calls_alone_all_rejected_is_refused_with_its_status() -> None:
    asked, reply = _exchange("chat", inspect=False)
    handler = await holding(
        Handler(noting([], "reject", "every"), release="early", reject_status=503)
    )
    await handler.request(asked)

    outputs = await _streamed(handler.reply_stream(_start(reply)), reply.body, 61)

    assert len(outputs) == 1 and isinstance(outputs[0], Refuse)
    assert outputs[0].status == 503


@pytest.mark.anyio
@pytest.mark.parametrize("name", ["anthropic", "responses", "gemini"])
async def test_a_turn_ended_after_content_went_out_raises_in_the_sdk(
    name: str,
) -> None:
    # these recordings open with text or reasoning, which goes out first
    asked, reply = _exchange(name, inspect=True)
    handler = await holding(Handler(noting([], "terminate", "Lima"), release="early"))
    await handler.request(asked)

    outputs = await _streamed(handler.reply_stream(_start(reply)), reply.body, 61)

    assert isinstance(outputs[0], Release) and isinstance(outputs[-1], ErrorEvent)
    raised = _read_with_sdk(name, _sent(outputs))
    assert "ended this sample" in str(raised)
    # the eval asks what was decided
    result = await handler.request_result("request_456", "eval_789")
    assert not isinstance(result, str)
    assert result.latest.outcome == "terminate"


@pytest.mark.anyio
async def test_a_turn_of_calls_alone_ended_is_refused_with_its_status() -> None:
    # the Chat recording holds nothing but calls, so nothing has gone out
    asked, reply = _exchange("chat", inspect=True)
    handler = await holding(Handler(noting([], "terminate", "Lima"), release="early"))
    await handler.request(asked)

    outputs = await _streamed(handler.reply_stream(_start(reply)), reply.body, 61)

    [refused] = outputs
    assert isinstance(refused, Refuse) and refused.status == 400
    result = await handler.request_result("request_456", "eval_789")
    assert not isinstance(result, str)
    assert result.latest.outcome == "terminate"


def _read_with_sdk(name: str, body: bytes) -> Any:
    # a client of the provider's SDK, reading the stream as it was sent
    if name == "gemini":
        with pytest.raises(genai_errors.APIError) as raised_by_gemini:
            for _ in _gemini_client(body).models.generate_content_stream(
                model="m", contents="hi"
            ):
                pass
        return raised_by_gemini.value
    if name == "anthropic":
        transport = httpx2.MockTransport(
            lambda request: httpx2.Response(
                200, headers={"content-type": STREAM}, content=body
            )
        )
        client = anthropic.Anthropic(
            api_key="x", http_client=httpx2.Client(transport=transport)
        )
        with pytest.raises(anthropic.APIStatusError) as raised:
            for _ in client.messages.create(
                model="m",
                max_tokens=10,
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            ):
                pass
        return raised.value
    openai_transport = httpx2.MockTransport(
        lambda request: httpx2.Response(
            200, headers={"content-type": STREAM}, content=body
        )
    )
    client_ = openai.OpenAI(
        api_key="x", http_client=httpx2.Client(transport=openai_transport)
    )
    with pytest.raises(openai.APIError) as raised_:
        if name == "chat":
            for _ in client_.chat.completions.create(
                model="m", messages=[{"role": "user", "content": "hi"}], stream=True
            ):
                pass
        else:
            for _ in client_.responses.create(model="m", input="hi", stream=True):
                pass
    return raised_.value


def _gemini_client(body: bytes) -> Any:
    # google-genai's client, answered with `body` as a stream, which it doesn't
    # ask for again
    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": STREAM}, content=body)

    return GeminiClient(
        api_key="x",
        http_options=genai_types.HttpOptions(
            base_url="http://gemini.test",
            httpx_client=httpx.Client(transport=httpx.MockTransport(answer)),
            retry_options=genai_types.HttpRetryOptions(attempts=1),
        ),
    )


@pytest.mark.anyio
async def test_a_reply_that_is_not_a_stream_is_held_whole() -> None:
    handler = Handler(noting([], "reject", "Tokyo"), release="early")
    await handler.request(request())
    body = message(weather("Paris", "toolu_1"), weather("Tokyo", "toolu_2"))
    reply = Reply(
        id="x",
        provider="anthropic",
        model="claude-test",
        user="user-1",
        status=200,
        content_type=JSON,
        body=body,
    )

    outputs = await _streamed(handler.reply_stream(_start(reply)), body, 7)

    assert len(outputs) == 2 and isinstance(outputs[0], Release)
    assert b"toolu_2" not in outputs[0].data


@pytest.mark.anyio
async def test_a_compaction_reply_streamed_is_refused_with_nothing_released() -> None:
    # A compaction's reply is never a stream, and never a turn, so nothing of
    # one goes out early, whatever it holds.
    handler = Handler(noting([], "reject", "Tokyo"), release="early")
    asked = Request(
        id="x",
        provider="openai",
        model="gpt-test",
        user="user-1",
        body=json.dumps(openai_request("responses")).encode(),
        format="openai-responses-compact",
    )
    await handler.request(asked)
    _, body = openai_recorded("responses stream")
    start = ReplyStart(
        id="x",
        provider="openai",
        model="gpt-test",
        user="user-1",
        status=200,
        content_type=STREAM,
        format="openai-responses-compact",
    )
    stream = handler.reply_stream(start)
    outputs: list[Output] = []

    async def read() -> None:
        async for output in stream:
            outputs.append(output)

    with pytest.raises(ExceptionGroup) as raised, anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            group.start_soon(read)
            await stream.feed(body)
            await stream.end()

    assert raised.group_contains(UnreadableError, match="a stream, which it never is")
    assert outputs == []


@pytest.mark.anyio
async def test_a_stream_the_request_did_not_ask_for_is_refused_with_nothing_released() -> (
    None
):
    # The client asked for a whole reply and reads it as one, so a stream is
    # never what it reads: none of it goes out early, its opening text included.
    handler = Handler(noting([], "reject", "Tokyo"), release="early")
    await handler.request(request(stream=False))
    body = anthropic_stream({"type": "text", "text": "Looking."}, weather("Paris"))
    stream = handler.reply_stream(_start(reply(body, content_type=STREAM)))
    outputs: list[Output] = []
    before_the_end: list[Output] | None = None

    async def read() -> None:
        async for output in stream:
            outputs.append(output)

    with pytest.raises(ExceptionGroup) as raised, anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            group.start_soon(read)
            for at in range(0, len(body), 61):
                await stream.feed(body[at : at + 61])
            # all of the stream has arrived, and whatever goes out as it
            # arrives has gone, before the stream is told of its end
            await anyio.wait_all_tasks_blocked()
            before_the_end = list(outputs)
            await stream.end()

    assert raised.group_contains(
        UnreadableError, match="a stream, which the request didn't ask for"
    )
    assert before_the_end == [] and outputs == []


@pytest.mark.anyio
async def test_a_stream_whose_request_is_not_known_is_refused_with_nothing_released() -> (
    None
):
    # The handler was never shown a request by this id, so it can't say that
    # the client asked for a stream: none of it goes out early, and the reply
    # is refused once it has ended, as it is when held whole.
    handler = Handler(noting([], "reject", "Tokyo"), release="early")
    body = anthropic_stream({"type": "text", "text": "Looking."}, weather("Paris"))
    stream = handler.reply_stream(_start(reply(body, content_type=STREAM)))
    outputs: list[Output] = []
    before_the_end: list[Output] | None = None

    async def read() -> None:
        async for output in stream:
            outputs.append(output)

    with pytest.raises(ExceptionGroup) as raised, anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            group.start_soon(read)
            for at in range(0, len(body), 61):
                await stream.feed(body[at : at + 61])
            await anyio.wait_all_tasks_blocked()
            before_the_end = list(outputs)
            await stream.end()

    assert raised.group_contains(UnreadableError, match="was never shown")
    assert before_the_end == [] and outputs == []


@pytest.mark.anyio
async def test_a_stream_the_request_did_not_ask_for_is_sent_no_keepalive() -> None:
    # A keepalive sends the status, and this reply is refused once it has
    # ended: held whole, it sends none, so that the refusal keeps its status.
    _, reply = _exchange("anthropic", inspect=False)
    handler = await holding(
        Handler(slowly(0, "proceed"), release="early", keepalive=0.02)
    )
    await handler.request(request(stream=False))
    stream = handler.reply_stream(_start(reply))
    outputs: list[Output] = []
    before_the_end: list[Output] | None = None

    async def read() -> None:
        async for output in stream:
            outputs.append(output)

    with pytest.raises(ExceptionGroup) as raised, anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            group.start_soon(read)
            await stream.feed(reply.body)
            # time for several keepalives, were any to be sent
            await anyio.sleep(0.2)
            before_the_end = list(outputs)
            await stream.end()

    assert raised.group_contains(
        UnreadableError, match="a stream, which the request didn't ask for"
    )
    assert before_the_end == [] and outputs == []


@pytest.mark.anyio
async def test_a_feed_waiting_on_a_stream_the_request_did_not_ask_for_stops_waiting() -> (
    None
):
    # Until the stream is run it may yet go out as it arrives, so a feed past
    # `max_pending_bytes` waits for output to drain. Held whole, the stream has
    # none to drain: a feed left waiting would never hand over the rest.
    handler = Handler(noting([], "reject", "Tokyo"), release="early")
    await handler.request(request(stream=False))
    body = anthropic_stream({"type": "text", "text": "Looking."}, weather("Paris"))
    stream = handler.reply_stream(
        _start(reply(body, content_type=STREAM)), max_pending_bytes=10
    )
    outputs: list[Output] = []
    fed = False
    waited = False

    async def read() -> None:
        async for output in stream:
            outputs.append(output)

    async def feed() -> None:
        nonlocal fed
        await stream.feed(body[:61])
        await stream.feed(body[61:])
        fed = True
        await stream.end()

    with pytest.raises(ExceptionGroup) as raised, anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(feed)
            # the second feed is waiting before the stream is run
            await anyio.wait_all_tasks_blocked()
            waited = not fed
            group.start_soon(stream.run)
            group.start_soon(read)

    assert waited and fed
    assert raised.group_contains(
        UnreadableError, match="a stream, which the request didn't ask for"
    )
    assert outputs == []


@protocol
def finished_turns() -> Protocol:
    """Look at each finished turn."""

    async def decide(
        context: Context, step: AfterGenerate, escalations: Escalations
    ) -> Decision | None:
        return None

    return decide


@pytest.mark.anyio
async def test_every_call_is_judged_with_the_whole_turn() -> None:
    # as in Inspect's own process, whether or not the reply is released early
    asked, reply = _exchange("anthropic", inspect=False)
    whole: list[tuple[str, str]] = []
    early: list[tuple[str, str]] = []
    held = Handler(noting(whole, "reject", "Tokyo"))
    await held.request(asked)
    await held.reply(reply)
    released = Handler(noting(early, "reject", "Tokyo"), release="early")
    await released.request(asked)

    await _streamed(released.reply_stream(_start(reply)), reply.body, 61)

    assert [message for _, message in early] == [message for _, message in whole]
    assert len(early) == 3


@pytest.mark.anyio
async def test_a_sentinel_given_the_finished_turn_still_has_text_released_early() -> (
    None
):
    asked, reply = _exchange("anthropic", inspect=False)
    handler = await holding(Handler(finished_turns(), release="early"))
    await handler.request(asked)

    stream = handler.reply_stream(_start(reply))
    outputs: list[Output] = []
    before_the_end: list[Output] | None = None

    async def read() -> None:
        async for output in stream:
            outputs.append(output)

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            group.start_soon(read)
            for at in range(0, len(reply.body), 61):
                await stream.feed(reply.body[at : at + 61])
            # all of the stream has arrived, and whatever goes out as it
            # arrives has gone, before the stream is told of its end
            await anyio.wait_all_tasks_blocked()
            before_the_end = list(outputs)
            await stream.end()

    # the text went out on its own, before the turn had ended or was judged
    assert before_the_end and isinstance(before_the_end[0], Release)
    assert b"text_delta" in _sent(before_the_end)
    assert b"tool_use" not in _sent(before_the_end)
    assert _sent(outputs) == reply.body and outputs[-1] == Finished()


async def _result(handler: Handler) -> tuple[str, str | None]:
    result = await handler.request_result("request_456", "eval_789")
    assert isinstance(result, RequestResult)
    return result.latest.state, result.latest.reason


@pytest.mark.anyio
async def test_a_turn_whose_client_goes_before_it_ends_is_cut_off_unjudged() -> None:
    asked, reply = _exchange("anthropic", inspect=True)
    seen: list[tuple[str, str]] = []
    handler = await holding(Handler(noting(seen, "reject", "Tokyo"), release="early"))
    await handler.request(asked)
    stream = handler.reply_stream(_start(reply))

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            await stream.feed(reply.body[: len(reply.body) // 2])
            await stream.abort()

    assert seen == []
    assert await _result(handler) == ("not_judged", "cut_off")


@pytest.mark.anyio
async def test_a_turn_whose_client_goes_while_it_is_judged_is_decided() -> None:
    # as when the reply is held whole: the judgment goes on, and is kept
    asked, reply = _exchange("anthropic", inspect=True)
    go, judging = anyio.Event(), anyio.Event()
    handler = await holding(Handler(waits_for(go, judging), release="early"))
    await handler.request(asked)
    stream = handler.reply_stream(_start(reply))

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            await stream.feed(reply.body)
            await stream.end()
            await judging.wait()
            await stream.abort()
            go.set()

    assert await _result(handler) == ("decided", None)


@pytest.mark.anyio
async def test_a_stream_that_stops_short_after_content_went_out_fails_in_the_stream() -> (
    None
):
    asked, reply = _exchange("anthropic", inspect=True)
    handler = await holding(Handler(noting([], "reject", "Cairo"), release="early"))
    await handler.request(asked)
    # without its last two events, message_delta and message_stop
    cut = reply.body[: reply.body.rindex(b"event: message_delta")]

    outputs = await _streamed(handler.reply_stream(_start(reply)), cut, 61)

    assert isinstance(outputs[0], Release) and isinstance(outputs[-1], ErrorEvent)
    assert b"couldn't be read" in outputs[-1].data
    assert await _result(handler) == ("not_judged", "unreadable")


@pytest.mark.anyio
async def test_a_first_event_nested_too_deeply_is_refused_before_anything_goes_out() -> (
    None
):
    # Without a format, the first event's data says which API the stream is
    # in, and an event with none, as OpenAI's last, is filler, which goes out
    # with the next text released. One nested too deeply to read isn't filler.
    asked, reply = _exchange("chat", inspect=True)
    handler = await holding(Handler(noting([], "reject", "Cairo"), release="early"))
    await handler.request(asked)
    stream = handler.reply_stream(replace(_start(reply), format=None))
    deep = b"data: " + b"[" * (MAX_DEPTH + 1) + b"]" * (MAX_DEPTH + 1) + b"\n\n"
    # text, which is released as it arrives, and what was ahead of it with it
    chunks = [{"role": "assistant", "content": "Sunny"}, {"content": " in Paris."}, {}]
    text = b"".join(
        b"data: "
        + json.dumps(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-test",
                "choices": [
                    {
                        "index": 0,
                        "delta": delta,
                        "finish_reason": None if delta else "stop",
                    }
                ],
            }
        ).encode()
        + b"\n\n"
        for delta in chunks
    )
    outputs: list[Output] = []
    raised: list[UnreadableError] = []

    async def read() -> None:
        try:
            async for output in stream:
                outputs.append(output)
        except UnreadableError as ex:
            raised.append(ex)

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            group.start_soon(read)
            with contextlib.suppress(UnreadableError):
                for part in (deep, text, b"data: [DONE]\n\n"):
                    await stream.feed(part)
                await stream.end()

    assert outputs == [] and raised
    assert await _result(handler) == ("not_judged", "unreadable")


@pytest.mark.anyio
async def test_a_turn_too_large_to_hold_before_anything_went_out_is_raised() -> None:
    # as when held whole: not judged, for a proxy to refuse with a real status
    # or let through, rather than refused as if decided
    asked, reply = _exchange("chat", inspect=True)
    handler = await holding(Handler(noting([], "reject", "Cairo"), release="early"))
    await handler.request(asked)
    stream = handler.reply_stream(_start(reply), max_held_bytes=len(reply.body) - 1)

    with pytest.raises(ExceptionGroup) as raised:
        await _streamed(stream, reply.body, 61)

    assert raised.group_contains(UnreadableError)
    assert await _result(handler) == ("not_judged", "unreadable")


@pytest.mark.anyio
async def test_a_turn_too_large_to_hold_after_content_went_out_says_so() -> None:
    asked, reply = _exchange("anthropic", inspect=True)
    handler = await holding(Handler(noting([], "reject", "Cairo"), release="early"))
    await handler.request(asked)
    stream = handler.reply_stream(_start(reply), max_held_bytes=len(reply.body) - 1)
    # up to the end of the first text block, which goes out before the rest
    text = reply.body.index(b"event: content_block_stop")
    outputs: list[Output] = []
    released = anyio.Event()

    async def read() -> None:
        async for output in stream:
            outputs.append(output)
            released.set()

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            group.start_soon(read)
            await stream.feed(reply.body[:text])
            await released.wait()
            await stream.feed(reply.body[text:])
            await stream.end()

    assert isinstance(outputs[0], Release)
    last = outputs[-1]
    assert isinstance(last, ErrorEvent) and last.not_judged == "unreadable"
    assert b"larger than" in last.data
    assert await _result(handler) == ("not_judged", "unreadable")


@pytest.mark.anyio
async def test_a_responses_call_whose_events_disagree_is_never_released() -> None:
    asked, reply = _exchange("responses", inspect=False)
    # the first call's deltas and arguments-done event name Tokyo, while its
    # done item, which is what is judged, names Paris
    lines = reply.body.decode().split("\n")
    for at, line in enumerate(lines):
        if not line.startswith("data: {"):
            continue
        data = json.loads(line[6:])
        if data.get("output_index") != 1:
            continue
        if data["type"] == "response.function_call_arguments.delta":
            data["delta"] = '{"location":"Tokyo, Japan"}'
        elif data["type"] == "response.function_call_arguments.done":
            data["arguments"] = '{"location":"Tokyo, Japan"}'
        lines[at] = "data: " + json.dumps(data)
    body = "\n".join(lines).encode()
    handler = await holding(Handler(noting([], "reject", "Lima"), release="early"))
    await handler.request(asked)

    outputs = await _streamed(handler.reply_stream(_start(reply)), body, 61)

    assert not isinstance(outputs[-1], Finished)
    assert b"call_7v64mPRsjnlrRF87GSbt0ACx" not in _sent(
        [o for o in outputs if isinstance(o, Release)]
    )


def _chat_chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
    chunk = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-test",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return b"data: " + json.dumps(chunk).encode() + b"\n\n"


@protocol
def slowly(seconds: float, action: str) -> Protocol:
    """Decide `action`, `proceed` or `reject`, for every call, after `seconds`."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep(seconds)
        if action == "reject":
            return Decision.reject("every lookup", message="Lookups are not allowed.")
        return Decision.proceed()

    return decide


@protocol
def slowly_at_the_turn_and_its_calls(seconds: float) -> ProtocolGroup:
    """Let a model's turn go after `seconds`, and then each of its calls after `seconds` more."""

    async def turn(
        context: Context, step: AfterGenerate, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep(seconds)
        return Decision.proceed()

    async def call(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep(seconds)
        return Decision.proceed()

    return ProtocolGroup(turn, call)


def _events_read_with_sdk(name: str, body: bytes) -> list[Any]:
    # the events a client of the provider's SDK reads from a stream it is sent
    def answer(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": STREAM}, content=body)

    http = httpx2.Client(transport=httpx2.MockTransport(answer))
    if name == "anthropic":
        client = anthropic.Anthropic(api_key="x", http_client=http)
        stream: Any = client.messages.create(
            model="m",
            max_tokens=10,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
    elif name == "chat":
        stream = openai.OpenAI(api_key="x", http_client=http).chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}], stream=True
        )
    else:
        stream = openai.OpenAI(api_key="x", http_client=http).responses.create(
            model="m", input="hi", stream=True
        )
    return [event.model_dump() for event in stream]


@pytest.mark.anyio
@pytest.mark.parametrize("name", _SKIPPING)
async def test_a_client_waiting_on_a_judgment_is_kept_alive_with_what_its_sdk_skips(
    name: str,
) -> None:
    asked, reply = _exchange(name, inspect=False)
    handler = await holding(
        Handler(slowly(0.2, "proceed"), release="early", keepalive=0.02)
    )
    await handler.request(asked)

    outputs = await _streamed(handler.reply_stream(_start(reply)), reply.body, 61)

    assert Release(KEEPALIVE) in outputs
    assert outputs[-1] == Finished()
    sent = _sent(outputs)
    assert _events_read_with_sdk(name, sent) == _events_read_with_sdk(
        name, sent.replace(KEEPALIVE, b"")
    )


@pytest.mark.anyio
async def test_a_gemini_client_waiting_on_a_judgment_is_sent_no_keepalive() -> None:
    # google-genai's SDK reads an SSE comment as a chunk it can't parse
    asked, reply = _exchange("gemini", inspect=False)
    handler = await holding(
        Handler(slowly(0.2, "proceed"), release="early", keepalive=0.02)
    )
    await handler.request(asked)

    outputs = await _streamed(handler.reply_stream(_start(reply)), reply.body, 61)

    assert Release(KEEPALIVE) not in outputs
    assert isinstance(outputs[0], Release) and outputs[-1] == Finished()
    assert _sent(outputs) == reply.body
    chunks = list(
        _gemini_client(reply.body).models.generate_content_stream(
            model="m", contents="hi"
        )
    )
    assert len(chunks) == 5


@pytest.mark.anyio
@pytest.mark.parametrize("format", [None, "openai-chat"], ids=["none", "another"])
async def test_a_stream_is_released_as_the_format_its_request_named(
    format: Format | None,
) -> None:
    asked, reply = _exchange("gemini", inspect=False)
    handler = await holding(
        Handler(slowly(0.2, "proceed"), release="early", keepalive=0.02)
    )
    await handler.request(asked)

    start = replace(_start(reply), format=format)
    outputs = await _streamed(handler.reply_stream(start), reply.body, 61)

    assert Release(KEEPALIVE) not in outputs
    # the turn's text went out before it was judged, as a Gemini stream's does
    assert len([o for o in outputs if isinstance(o, Release)]) > 1
    assert outputs[-1] == Finished()
    assert _sent(outputs) == reply.body


@pytest.mark.anyio
async def test_a_turn_refused_after_a_keepalive_went_out_is_an_error_event() -> None:
    asked, reply = _exchange("chat", inspect=False)
    handler = await holding(
        Handler(slowly(0.2, "reject"), release="early", keepalive=0.02)
    )
    await handler.request(asked)

    outputs = await _streamed(handler.reply_stream(_start(reply)), reply.body, 61)

    # the keepalive sent the status, so the refusal can't have one of its own
    assert outputs[0] == Release(KEEPALIVE)
    assert isinstance(outputs[-1], ErrorEvent) and outputs[-1].not_judged is None
    _read_with_sdk("chat", _sent(outputs))


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("release", "keepalive", "carried"),
    [("whole", 0.02, True), ("early", 0.02, False), ("early", None, True)],
    ids=["held whole", "not carried", "turned off"],
)
async def test_no_keepalive_goes_out_where_it_isnt_wanted(
    release: Literal["whole", "early"], keepalive: float | None, carried: bool
) -> None:
    asked, reply = _exchange("chat", inspect=False)
    handler = await holding(
        Handler(slowly(0.2, "proceed"), release=release, keepalive=keepalive)
    )
    await handler.request(asked)

    outputs = await _streamed(
        handler.reply_stream(_start(reply), keepalive=carried), reply.body, 61
    )

    assert Release(KEEPALIVE) not in outputs
    assert outputs[-1] == Finished()


@pytest.mark.anyio
async def test_no_keepalive_goes_out_before_the_format_is_known() -> None:
    # without a format, a refusal can be written only as an HTTP error, so the
    # status has to wait for the stream to say which API it is in
    asked, reply = _exchange("chat", inspect=False)
    handler = await holding(
        Handler(slowly(0, "proceed"), release="early", keepalive=0.02)
    )
    await handler.request(asked)
    stream = handler.reply_stream(replace(_start(reply), format=None))
    outputs: list[Output] = []
    raised: list[UnreadableError] = []

    async def read() -> None:
        try:
            async for output in stream:
                outputs.append(output)
        except UnreadableError as ex:
            raised.append(ex)

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            group.start_soon(read)
            await anyio.sleep(0.2)
            await stream.end()

    # nothing went out, so the proxy refuses the reply with a real status
    assert outputs == [] and raised


@pytest.mark.anyio
async def test_a_reply_released_early_has_one_budget_for_all_its_judging() -> None:
    # the turn's judging and its calls' are each within the limit, and the two
    # together are not, as when the reply is held whole
    asked, reply = _exchange("anthropic", inspect=True)
    whole = await holding(
        Handler(slowly_at_the_turn_and_its_calls(0.06), judging_timeout=0.1)
    )
    await whole.request(asked)
    with pytest.raises(JudgingTimeoutError):
        await whole.reply(reply)
    early = await holding(
        Handler(
            slowly_at_the_turn_and_its_calls(0.06),
            release="early",
            judging_timeout=0.1,
        )
    )
    await early.request(asked)

    outputs = await _streamed(early.reply_stream(_start(reply)), reply.body, 61)

    # the text had gone out, so the turn fails in the stream
    assert isinstance(outputs[-1], ErrorEvent)
    result = await early.request_result("request_456", "eval_789")
    assert not isinstance(result, str)
    assert (result.latest.state, result.latest.reason) == (
        "not_judged",
        "judging_timeout",
    )


@pytest.mark.anyio
async def test_the_clients_timeout_stops_applying_once_part_of_a_reply_has_gone_out() -> (
    None
):
    # The provider takes 0.6 seconds over the end of the turn: longer than the
    # 0.2 seconds the client's SDK waits for its next byte, and longer than
    # the 0.4 seconds the operator gives the judging, which the provider's time
    # never counts against. Released early, the client has the turn's text by
    # then, which reset its wait, so its timeout no longer applies and the reply
    # is still judged. Held whole, the client has been sent nothing and has
    # gone, so the reply is refused.
    asked, reply = _exchange("anthropic", inspect=False)
    asked = replace(asked, sdk_headers={"x-stainless-timeout": "0.2"})
    early = Handler(slowly(0, "proceed"), release="early", judging_timeout=0.4)
    await early.request(asked)
    stream = early.reply_stream(_start(reply))
    outputs: list[Output] = []

    async def read() -> None:
        async for output in stream:
            outputs.append(output)

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            group.start_soon(read)
            # all but the turn's end, which the provider is slow to send
            await stream.feed(reply.body[:-64])
            while not outputs:
                await anyio.sleep(0.01)
            await anyio.sleep(0.6)
            await stream.feed(reply.body[-64:])
            await stream.end()

    assert isinstance(outputs[-1], Finished)
    assert _sent(outputs) == reply.body

    whole = Handler(slowly(0, "proceed"), judging_timeout=0.4)
    await whole.request(asked)
    await anyio.sleep(0.3)
    refused = await whole.reply(reply)
    assert isinstance(refused, Refuse) and refused.status == 504
    assert "within the 0.2 seconds" in refused.message


@pytest.mark.anyio
async def test_a_keepalive_counts_as_something_sent() -> None:
    # The provider is silent for 0.6 seconds: longer than the 0.2 seconds the
    # client's SDK waits for its next byte. A keepalive went out meanwhile,
    # which reset the client's wait, so its timeout no longer applies and the
    # turn is judged.
    asked, reply = _exchange("anthropic", inspect=False)
    asked = replace(asked, sdk_headers={"x-stainless-timeout": "0.2"})
    handler = Handler(
        slowly(0, "proceed"), release="early", keepalive=0.05, judging_timeout=0.4
    )
    await handler.request(asked)
    stream = handler.reply_stream(_start(reply))
    outputs: list[Output] = []

    async def read() -> None:
        async for output in stream:
            outputs.append(output)

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            group.start_soon(read)
            while not outputs:
                await anyio.sleep(0.01)
            await anyio.sleep(0.6)
            await stream.feed(reply.body)
            await stream.end()

    assert isinstance(outputs[0], Release) and outputs[0].data == KEEPALIVE
    assert isinstance(outputs[-1], Finished)


@pytest.mark.anyio
@pytest.mark.timeout(10)
@pytest.mark.parametrize("finishes", [True, False], ids=["within limit", "at limit"])
async def test_a_keepalive_sent_while_a_reply_is_judged_gives_its_judging_the_operators_limit(
    finishes: bool, anyio_backend_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The keepalive and the cancellation deadline use the same event loop clock.
    # Advance it only after the stream or the sentinel acknowledges each step.
    # A whole number, so that every step from it is exact: a start such as
    # 65535.4 plus 2 seconds is not quite 2 seconds later, and a keepalive due
    # after 2 seconds would then never be sent.
    start = now = float(math.ceil(anyio.current_time()))
    if anyio_backend_name == "asyncio":
        monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: now)
    else:
        clock = trio.lowlevel.current_clock()
        monkeypatch.setattr(type(clock), "current_time", staticmethod(lambda: now))

    released, finish = anyio.Event(), anyio.Event()
    report, deadlines = anyio.create_memory_object_stream[float]()

    @protocol
    def observes_deadlines() -> Protocol:
        async def decide(
            context: Context, step: BeforeToolCall, escalations: Escalations
        ) -> Decision | None:
            await report.send(anyio.current_effective_deadline())
            await released.wait()
            await report.send(anyio.current_effective_deadline())
            await finish.wait()
            return Decision.proceed()

        return decide

    asked, reply = _exchange("anthropic", inspect=False)
    asked = replace(asked, sdk_headers={"x-stainless-timeout": "3"})
    reply = replace(reply, body=anthropic_stream(weather("Oslo")))
    handler = Handler(
        observes_deadlines(), release="early", keepalive=2, judging_timeout=5
    )
    await handler.request(asked)
    stream = handler.reply_stream(_start(reply))
    await stream.feed(reply.body)
    await stream.end()
    async with report, deadlines, anyio.create_task_group() as group:
        group.start_soon(stream.run)
        assert await deadlines.receive() == start + 3
        outputs = stream.__aiter__()
        # The second keepalive proves the first handoff has finished. It comes
        # after the client's own limit of 3 seconds, so the first is what moved
        # the deadline: moved only by the second, the judging would be over.
        # From then the deadline is the operator's: 5 seconds of judging, which
        # began with the try.
        for second in (2, 4):
            now = start + second
            assert await anext(outputs) == Release(KEEPALIVE)
        released.set()
        assert await deadlines.receive() == start + 5
        if finishes:
            finish.set()
        else:
            now = start + 5
        rest = [output async for output in outputs]
        if finishes:
            assert rest[-1] == Finished()
            assert b"tool_use" in _sent(rest)
        else:
            assert isinstance(rest[-1], ErrorEvent)
            assert rest[-1].not_judged == "judging_timeout"


@pytest.mark.anyio
async def test_a_first_byte_after_the_clients_wait_ran_out_revives_nothing() -> None:
    # Without keepalives, the provider's first text comes after the client
    # stopped waiting. Sending it resets nothing: the client's time had run
    # out, and the turn is not passed.
    asked, reply = _exchange("anthropic", inspect=True)
    asked = replace(asked, sdk_headers={"x-stainless-timeout": "0.1"})
    handler = await holding(
        Handler(
            slowly(0, "proceed"), release="early", keepalive=None, judging_timeout=30
        )
    )
    await handler.request(asked)
    await anyio.sleep(0.2)

    outputs = await _streamed(handler.reply_stream(_start(reply)), reply.body, 61)

    # The text went out before the turn was refused, so it fails in the stream:
    # as a refusal, and not as a turn that wasn't judged, which a proxy set to
    # let those through might pass.
    assert isinstance(outputs[-1], ErrorEvent)
    assert outputs[-1].not_judged is None
    assert b"within the 0.1 seconds" in outputs[-1].data
    # the eval is told it was its own client's timeout, and not the operator's
    result = await handler.request_result("request_456", "eval_789")
    assert not isinstance(result, str)
    assert (result.latest.state, result.latest.reason) == (
        "not_judged",
        "client_timeout",
    )


_SEARCH: dict[str, Any] = {
    "type": "server_tool_use",
    "id": "srvtoolu_1",
    "name": "web_search",
    "input": {"query": "Paris weather"},
}


@pytest.mark.anyio
async def test_a_server_tool_answered_in_a_reply_released_early_is_read() -> None:
    # Anthropic can start a search in one reply and give its result in the
    # next, which is read with what reading the first noted
    handler = Handler(weather_rule(), release="early")
    await handler.request(request("a"))
    await handler.reply(reply(message(_SEARCH, weather("Paris")), id="a"))
    then = [
        {"role": "assistant", "content": [_SEARCH, weather("Paris")]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "Rain."}
            ],
        },
    ]
    await handler.request(request("b", then=then, stream=True))
    result = {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": [
            {
                "type": "web_search_result",
                "url": "https://example.com/paris",
                "title": "Paris weather",
                "encrypted_content": "abc",
                "page_age": None,
            }
        ],
    }
    body = anthropic_stream(
        result, {"type": "text", "text": "Rain."}, weather("Lima", "toolu_2")
    )
    second = reply(body, id="b", content_type=STREAM)

    outputs = await _streamed(handler.reply_stream(_start(second)), body, 61)

    assert outputs[-1] == Finished()
    assert _sent(outputs) == body


_TEXT_EVENT = {
    "anthropic": b"text_delta",
    "chat": b'"content": "Hello"',
    # the Responses recording opens with a reasoning item, which goes out as
    # it arrives
    "responses": b'"type":"reasoning"',
}


@pytest.mark.anyio
@pytest.mark.parametrize("name", _SKIPPING)
async def test_a_providers_comment_holds_nothing_back(name: str) -> None:
    # a provider may send comments of its own as keepalives, which say nothing
    asked, recorded = _exchange(name, inspect=False)
    if name == "chat":
        body = (
            _chat_chunk({"role": "assistant", "content": ""})
            + _chat_chunk({"content": "Hello"})
            + _chat_chunk({"content": " there."})
            + _chat_chunk({}, finish="stop")
            + b"data: [DONE]\n\n"
        )
        recorded = replace(recorded, body=body)
    events = recorded.body.split(b"\n\n")
    events.insert(1, b": ping")
    body = b"\n\n".join(events)
    text = next(i for i, event in enumerate(events) if _TEXT_EVENT[name] in event)
    handler = await holding(Handler(slowly(0, "proceed"), release="early"))
    await handler.request(asked)
    stream = handler.reply_stream(_start(recorded))
    first: Output | None = None
    rest: list[Output] = []

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            outputs = stream.__aiter__()
            await stream.feed(b"\n\n".join(events[: text + 1]) + b"\n\n")
            # the text goes out while the rest of the stream is still to come
            with anyio.move_on_after(2):
                first = await outputs.__anext__()
            assert first is not None, "nothing went out before the stream ended"
            assert isinstance(first, Release) and _TEXT_EVENT[name] in first.data
            await stream.feed(b"\n\n".join(events[text + 1 :]))
            await stream.end()
            rest = [output async for output in outputs]

    assert first is not None and rest[-1] == Finished()
    assert _sent([first, *rest]) == body


@pytest.mark.anyio
async def test_a_comment_in_a_gemini_stream_holds_it_back_and_is_refused() -> None:
    # google-genai's SDK can't read a comment, so nothing after it goes out
    asked, recorded = _exchange("gemini", inspect=False)
    events = recorded.body.split(b"\n\n")
    events.insert(1, b": ping")
    body = b"\n\n".join(events)
    handler = await holding(Handler(slowly(0, "proceed"), release="early"))
    await handler.request(asked)

    outputs = await _streamed(handler.reply_stream(_start(recorded)), body, 61)

    # the thought before the comment went out, and then the turn failed
    assert isinstance(outputs[0], Release) and b'"thought": true' in outputs[0].data
    assert b": ping" not in _sent(outputs)
    assert isinstance(outputs[-1], ErrorEvent)
    assert outputs[-1].not_judged == "unreadable"


@pytest.mark.anyio
async def test_a_turn_whose_client_goes_while_text_waits_to_go_out_is_not_judged() -> (
    None
):
    # the provider has finished, and the proxy hasn't collected the text, when
    # the client goes: no judgment starts after that
    asked, reply = _exchange("anthropic", inspect=True)
    seen: list[tuple[str, str]] = []
    handler = await holding(
        Handler(noting(seen, "reject", "Tokyo"), release="early", keepalive=None)
    )
    await handler.request(asked)
    stream = handler.reply_stream(_start(reply))
    events = reply.body.split(b"\n\n")
    text = next(i for i, event in enumerate(events) if b"text_delta" in event)

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(stream.run)
            await stream.feed(b"\n\n".join(events[: text + 1]) + b"\n\n")
            await anyio.wait_all_tasks_blocked()
            await stream.feed(b"\n\n".join(events[text + 1 :]))
            await stream.end()
            await anyio.wait_all_tasks_blocked()
            await stream.abort()

    assert seen == []
    assert await _result(handler) == ("not_judged", "cut_off")


@protocol
def fails_after(seconds: float) -> Protocol:
    """Fail on every call, after `seconds`."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep(seconds)
        raise RuntimeError("The monitor failed.")

    return decide


@pytest.mark.anyio
async def test_a_turn_not_judged_after_a_keepalive_says_so_in_its_error_event() -> None:
    # nothing but keepalives went out, so a proxy that lets a reply it couldn't
    # have judged through may still let this one through
    asked, reply = _exchange("chat", inspect=False)
    handler = await holding(Handler(fails_after(0.2), release="early", keepalive=0.02))
    await handler.request(asked)

    outputs = await _streamed(handler.reply_stream(_start(reply)), reply.body, 61)

    assert outputs[0] == Release(KEEPALIVE)
    last = outputs[-1]
    assert isinstance(last, ErrorEvent) and last.not_judged == "error"
