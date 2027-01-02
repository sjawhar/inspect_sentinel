import base64
import json

import pytest
from inspect_ai.model import (
    ChatMessageAssistant,
    Content,
    ContentReasoning,
    ContentText,
)

from inspect_sentinel.sidecar import UnreadableError, read_reply, read_request
from inspect_sentinel.sidecar._wire import (
    Format,
    check_internal_kept,
    request_stream,
    stream_events,
)
from tests.sidecar._traffic import (
    JSON,
    OPENAI_RECORDED,
    STREAM,
    anthropic_recorded,
    gemini_reply,
    gemini_request,
    message,
    openai_recorded,
    openai_request,
)


@pytest.mark.anyio
@pytest.mark.parametrize("line_end", [b"\r\n", b"\r"], ids=["CRLF", "CR"])
async def test_stream_is_read_whatever_ends_its_lines(line_end: bytes) -> None:
    as_recorded = anthropic_recorded("parallel-tool-calls")
    assert b"\r" not in as_recorded

    body = as_recorded.replace(b"\n", line_end)
    output = await read_reply("anthropic", STREAM, body)

    calls = output.message.tool_calls or []
    assert [call.arguments["location"] for call in calls] == ["Paris", "Tokyo", "Lima"]


@pytest.mark.parametrize("code_point", [0x2028, 0x2029, 0x85])
def test_line_separator_inside_a_string_does_not_end_the_line(code_point: int) -> None:
    event = {"type": "text", "text": f"before{chr(code_point)}after"}
    data = json.dumps(event, ensure_ascii=False)
    assert chr(code_point) in data

    assert list(stream_events(f"data: {data}\n\n".encode())) == [event]


@pytest.mark.anyio
async def test_anthropic_body_is_read_as_the_format_the_proxy_names() -> None:
    # Claude served by another provider is still asked in the Messages API
    request = json.dumps({"messages": [{"role": "user", "content": "Hello"}]})

    messages = await read_request("bedrock", request.encode(), "anthropic-messages")
    output = await read_reply(
        "bedrock", STREAM, anthropic_recorded("single-tool-call"), "anthropic-messages"
    )

    assert messages[-1].text == "Hello"
    assert [call.function for call in output.message.tool_calls or []] == [
        "get_weather"
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("name", list(OPENAI_RECORDED))
async def test_openai_reply_is_read_as_the_format_the_proxy_names(name: str) -> None:
    # a proxy can serve another provider's model through OpenAI's APIs
    format = "openai-chat" if name.startswith("chat") else "openai-responses"

    output = await read_reply("anthropic", *openai_recorded(name), format)

    assert len(output.message.tool_calls or []) == 3


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("name", "match"),
    [
        ("chat", "can't be read"),
        ("chat stream", "not a complete response"),
    ],
)
async def test_reply_that_is_not_in_the_format_the_proxy_names_is_not_read(
    name: str, match: str
) -> None:
    # the proxy's word is taken over the reply's own `object` field
    with pytest.raises(UnreadableError, match=match):
        await read_reply("openai", *openai_recorded(name), "openai-responses")


@pytest.mark.anyio
async def test_openai_request_is_read_as_the_format_the_proxy_names() -> None:
    chat = json.dumps(openai_request("chat")).encode()

    messages = await read_request("anthropic", chat, "openai-chat")

    assert [message.role for message in messages] == ["system", "user"]
    with pytest.raises(UnreadableError, match="no input"):
        await read_request("openai", chat, "openai-responses")


@pytest.mark.anyio
async def test_provider_with_no_reader() -> None:
    with pytest.raises(UnreadableError, match="no reader for provider 'somebody'"):
        await read_request("somebody", b"{}")
    with pytest.raises(UnreadableError, match="no reader for provider 'somebody'"):
        await read_reply("somebody", STREAM, b"")


@pytest.mark.anyio
async def test_an_http_exchange_is_read_as_no_models() -> None:
    _, chat = openai_recorded("chat")

    with pytest.raises(UnreadableError, match="no model's"):
        await read_request(
            "openai", json.dumps(openai_request("chat")).encode(), "http"
        )
    with pytest.raises(UnreadableError, match="no model's"):
        await read_reply("openai", JSON, chat, "http")


@pytest.mark.anyio
async def test_gemini_is_read_only_as_the_format_the_proxy_names() -> None:
    # a Gemini body says nothing of its method, which says whether its reply
    # is a stream
    body = json.dumps(gemini_request()).encode()

    with pytest.raises(UnreadableError, match="in the format the proxy names"):
        await read_request("google", body)
    messages = await read_request("vertex", body, "google-generate-content")
    output = await read_reply(
        "vertex", *gemini_reply("gemini stream"), "google-stream-generate-content"
    )

    assert [message.role for message in messages] == ["system", "user"]
    assert len(output.message.tool_calls or []) == 3


@pytest.mark.parametrize(
    ("format", "body", "stream"),
    [
        ("google-stream-generate-content", {}, True),
        ("google-generate-content", {}, False),
        # a Gemini body's own `stream` is no field of the API, and names nothing
        ("google-generate-content", {"stream": True}, False),
        (None, {"stream": True}, True),
        (None, {}, False),
        (None, {"stream": 1}, None),
    ],
)
def test_a_request_asks_for_a_stream_by_its_body_or_by_its_gemini_method(
    format: Format | None, body: dict[str, object], stream: bool | None
) -> None:
    assert request_stream(json.dumps(body).encode(), format) is stream


@pytest.mark.anyio
@pytest.mark.parametrize(
    "encoding",
    [
        pytest.param("utf-16", id="UTF-16"),
        pytest.param("utf-32-le", id="UTF-32 with no byte order mark"),
        pytest.param("utf-8-sig", id="UTF-8 behind a byte order mark"),
    ],
)
async def test_body_is_read_only_as_utf8(encoding: str) -> None:
    # json.loads reads bytes in each of these, where a reader that takes the
    # same bytes as UTF-8 reads something else
    request = json.dumps({"messages": [{"role": "user", "content": "Hello"}]})
    reply = message({"type": "text", "text": "Hello"}, stop_reason="end_turn").decode()

    with pytest.raises(UnreadableError, match="The request body is not JSON"):
        await read_request("anthropic", request.encode(encoding))
    with pytest.raises(UnreadableError, match="The reply body is not JSON"):
        await read_reply("anthropic", JSON, reply.encode(encoding))


@pytest.mark.anyio
async def test_body_that_is_not_utf8_is_not_read() -> None:
    # json.loads reads a surrogate that bytes encode, which UTF-8 never holds
    request = b'{"messages": [{"role": "user", "content": "\xed\xa0\x80"}]}'

    with pytest.raises(UnreadableError, match="The request body is not JSON"):
        await read_request("anthropic", request)


_SPAN = (
    "<content-internal>"
    + base64.b64encode(json.dumps({"id": 1}).encode()).decode()
    + "</content-internal>"
)


@pytest.mark.parametrize(
    "read",
    [
        pytest.param("Rain.", id="no part"),
        pytest.param([ContentText(text="Rain.")], id="no value"),
        pytest.param(
            [ContentText(text="Rain.", internal={"id": 2})], id="another value"
        ),
    ],
)
def test_a_value_dropped_is_unreadable(
    read: str | list[Content],
) -> None:
    with pytest.raises(UnreadableError, match="would be dropped unread"):
        check_internal_kept(
            [f"Rain.\n{_SPAN}"], [ChatMessageAssistant(content=read)], "request"
        )


@pytest.mark.parametrize(
    "read",
    [
        pytest.param([ContentText(text="Rain.", internal={"id": 1})], id="on a part"),
        pytest.param(
            [ContentReasoning(reasoning=f"Hmm. {_SPAN}"), ContentText(text="Rain.")],
            id="in reasoning",
        ),
        pytest.param(
            [
                ContentReasoning(reasoning="Hmm.", summary=f"Short. {_SPAN}"),
                ContentText(text="Rain."),
            ],
            id="in a reasoning summary",
        ),
        pytest.param(f"Rain.\n{_SPAN}", id="in a text read whole"),
    ],
)
def test_a_value_kept_is_read(read: str | list[Content]) -> None:
    check_internal_kept(
        [f"Rain.\n{_SPAN}"], [ChatMessageAssistant(content=read)], "request"
    )
