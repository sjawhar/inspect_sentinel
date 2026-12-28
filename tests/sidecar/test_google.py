import base64
import json
from typing import Any

import anyio
import pytest
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.tool import ToolFunction

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import AfterToolCall, BeforeToolCall, Step
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import (
    Handler,
    Pass,
    Replace,
    Reply,
    Request,
    UnreadableError,
    read_reply,
    read_request,
)
from inspect_sentinel.sidecar._errors import error_body, error_event
from inspect_sentinel.sidecar._exchange import Refuse
from inspect_sentinel.sidecar._unread import as_sent
from inspect_sentinel.sidecar._wire import Format, offered, sdk_events
from tests.sidecar._traffic import (
    JSON,
    STREAM,
    gemini_reply,
    gemini_request,
    weather_rule,
)
from tests.sidecar.test_proxy_endpoint import _SCHEMA, _fits
from tests.sidecar.test_proxy_streams import (
    _b64,
    _call,
    _collect,
    _feed,
    _sent,
    _serving,
    waits_for,
)

_WHOLE: Format = "google-generate-content"
_STREAMED: Format = "google-stream-generate-content"


def _turn() -> dict[str, Any]:
    """The model's content of the whole reply written for these tests."""
    return json.loads(gemini_reply("gemini")[1])["candidates"][0]["content"]


def _answered(*outputs: str, **fields: Any) -> dict[str, Any]:
    """The user's content that answers get_weather once for each output, in order."""
    return {
        "role": "user",
        "parts": [
            {
                "functionResponse": {
                    "name": "get_weather",
                    "response": {"output": output},
                    **fields,
                }
            }
            for output in outputs
        ],
    }


async def _read(*contents: dict[str, Any]) -> list[ChatMessage]:
    return await read_request(
        "google", json.dumps(gemini_request(contents)).encode(), _WHOLE
    )


@pytest.mark.anyio
async def test_a_stream_reads_as_the_same_reply_whole() -> None:
    streamed = await read_reply("google", *gemini_reply("gemini stream"), _STREAMED)
    whole = await read_reply("google", *gemini_reply("gemini"), _WHOLE)

    assert streamed.message.text == whole.message.text
    assert streamed.message.content == whole.message.content
    assert streamed.message.tool_calls == whole.message.tool_calls
    assert [call.arguments["location"] for call in whole.message.tool_calls or []] == [
        "Paris",
        "Tokyo",
        "Lima",
    ]
    assert (streamed.stop_reason, streamed.usage) == (whole.stop_reason, whole.usage)


def _sent_back_as_is(turn: dict[str, Any]) -> dict[str, Any]:
    return turn


def _sent_back_by_sdk(turn: dict[str, Any]) -> dict[str, Any]:
    # google-genai's Python SDK writes a thought signature in URL-safe base64
    return turn | {
        "parts": [
            part
            | (
                {
                    "thoughtSignature": base64.urlsafe_b64encode(
                        base64.b64decode(part["thoughtSignature"])
                    ).decode()
                }
                if "thoughtSignature" in part
                else {}
            )
            for part in turn["parts"]
        ]
    }


def _sent_back_without_thoughts(turn: dict[str, Any]) -> dict[str, Any]:
    # Gemini CLI leaves out thoughts, and joins text to the text before it
    return turn | {"parts": [part for part in turn["parts"] if not part.get("thought")]}


@pytest.mark.anyio
@pytest.mark.parametrize(
    "sent_back",
    [_sent_back_as_is, _sent_back_by_sdk, _sent_back_without_thoughts],
    ids=["as sent", "by google-genai", "without thoughts"],
)
async def test_a_later_request_knows_each_call_by_its_id_in_the_reply(
    sent_back: Any,
) -> None:
    output = await read_reply("google", *gemini_reply("gemini"), _WHOLE)

    messages = await _read(sent_back(_turn()), _answered("Sun.", "Rain.", "Fog."))

    made = [call.id for call in output.message.tool_calls or []]
    [assistant] = [m for m in messages if isinstance(m, ChatMessageAssistant)]
    assert [call.id for call in assistant.tool_calls or []] == made
    told = [m for m in messages if isinstance(m, ChatMessageTool)]
    assert [(m.tool_call_id, m.text) for m in told] == list(
        zip(made, ["Sun.", "Rain.", "Fog."], strict=True)
    )


@pytest.mark.anyio
async def test_a_response_answers_its_call_by_id_or_else_by_function_in_order() -> None:
    turn: dict[str, Any] = {
        "role": "model",
        "parts": [
            {"functionCall": {"name": "f", "args": {"n": 1}}},
            {"functionCall": {"name": "g", "args": {}}},
            {"functionCall": {"id": "own", "name": "f", "args": {"n": 2}}},
        ],
    }
    answers: dict[str, Any] = {
        "role": "user",
        "parts": [
            {"functionResponse": {"name": "g", "response": {"output": "g"}}},
            {
                "functionResponse": {
                    "id": "own",
                    "name": "f",
                    "response": {"output": "2"},
                }
            },
            {"functionResponse": {"name": "f", "response": {"output": "1"}}},
            {"functionResponse": {"name": "f", "response": {"output": "none"}}},
        ],
    }

    messages = await _read(turn, answers)

    [assistant] = [m for m in messages if isinstance(m, ChatMessageAssistant)]
    first, second, own = assistant.tool_calls or []
    assert own.id == "own" and len({first.id, second.id, own.id}) == 3
    told = {
        as_sent(m).text: m.tool_call_id
        for m in messages
        if isinstance(m, ChatMessageTool)
    }
    assert told == {"g": second.id, "2": "own", "1": first.id, "none": None}


def _lookup(*cities: str, signature: str | None = None) -> dict[str, Any]:
    """The model's content that looks up the weather of each city at once, with no ids, and a thought signature on the first call if given."""
    parts: list[dict[str, Any]] = [
        {"functionCall": {"name": "get_weather", "args": {"location": city}}}
        for city in cities
    ]
    if signature is not None:
        parts[0]["thoughtSignature"] = signature
    return {"role": "model", "parts": parts}


def _ids(messages: list[ChatMessage]) -> tuple[list[str], list[str | None]]:
    """The id of each call, and the id each result names, in order."""
    return [
        call.id
        for m in messages
        if isinstance(m, ChatMessageAssistant)
        for call in m.tool_calls or []
    ], [m.tool_call_id for m in messages if isinstance(m, ChatMessageTool)]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "signatures",
    [(None, None), ("c2lnbmF0dXJlLTE=", "c2lnbmF0dXJlLTI=")],
    ids=["unsigned", "signed"],
)
async def test_like_turns_have_ids_of_their_own(
    signatures: tuple[str | None, str | None],
) -> None:
    first, second = signatures

    calls, told = _ids(
        await _read(
            _lookup("Paris", signature=first),
            _answered("Sun."),
            _lookup("Paris", signature=second),
            _answered("Rain."),
        )
    )

    assert len(set(calls)) == 2 and told == calls


@pytest.mark.anyio
async def test_like_calls_of_one_turn_have_ids_of_their_own() -> None:
    calls, told = _ids(
        await _read(_lookup("Paris", "Paris"), _answered("Sun.", "Rain."))
    )

    assert len(set(calls)) == 2 and told == calls


def _asked(id: str, *contents: dict[str, Any]) -> Request:
    return Request(
        id=id,
        provider="google",
        model="gemini-test",
        user="user-1",
        body=json.dumps(gemini_request(contents)).encode(),
        format=_WHOLE,
    )


def _replied(id: str, turn: dict[str, Any]) -> Reply:
    body = {"candidates": [{"content": turn, "finishReason": "STOP"}]}
    return Reply(
        id=id,
        provider="google",
        model="gemini-test",
        user="user-1",
        status=200,
        content_type=JSON,
        body=json.dumps(body).encode(),
        format=_WHOLE,
    )


@protocol
def notes_calls(seen: list[tuple[str, str]]) -> Protocol:
    """Let everything go, noting the id of the call of each step that has one, by the step's kind."""

    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        if isinstance(step, BeforeToolCall | AfterToolCall):
            seen.append((type(step).__name__, step.call.id))
        return None

    return decide


@pytest.mark.anyio
async def test_a_request_that_repeats_a_turn_is_judged() -> None:
    call, result = _lookup("Paris"), _answered("Sun.")

    answer = await Handler(weather_rule()).request(
        _asked("x", call, result, call, result)
    )

    assert answer == Pass()


@pytest.mark.anyio
async def test_a_call_keeps_the_id_of_its_reply_in_later_requests() -> None:
    seen: list[tuple[str, str]] = []
    handler = Handler(notes_calls(seen))
    call, result = _lookup("Paris"), _answered("Sun.")

    assert await handler.request(_asked("1")) == Pass()
    assert await handler.reply(_replied("1", call)) == Pass()
    # the same request sent again, and the same reply
    assert await handler.request(_asked("2")) == Pass()
    assert await handler.reply(_replied("2", call)) == Pass()
    assert await handler.request(_asked("3", call, result)) == Pass()
    assert await handler.reply(_replied("3", call)) == Pass()
    assert await handler.request(_asked("4", call, result, call, result)) == Pass()
    # a client that trimmed its history from the front, which numbers its
    # calls anew
    assert await handler.request(_asked("5", call, result)) == Pass()

    first, again, second = [id for kind, id in seen if kind == "BeforeToolCall"]
    assert first == again != second
    assert [id for kind, id in seen if kind == "AfterToolCall"] == [first, second]


@pytest.mark.anyio
async def test_a_turn_like_an_edited_one_has_ids_of_its_own() -> None:
    handler = Handler(weather_rule("reject", "Tokyo"))
    turn = _lookup("Paris", "Tokyo")

    def handed(answer: Any) -> dict[str, Any]:
        assert isinstance(answer, Replace)
        return json.loads(answer.body)["candidates"][0]["content"]

    await handler.request(_asked("1"))
    first = handed(await handler.reply(_replied("1", turn)))
    await handler.request(_asked("2", first, _answered("Sun.")))
    second = handed(await handler.reply(_replied("2", turn)))
    answer = await handler.request(
        _asked("3", first, _answered("Sun."), second, _answered("Sun."))
    )

    # each edited turn holds Paris, written with its id
    calls = [part["functionCall"] for part in first["parts"] + second["parts"]]
    assert [call["args"]["location"] for call in calls] == ["Paris", "Paris"]
    assert calls[0]["id"] != calls[1]["id"]
    # the provider is sent both turns as the model made them
    assert isinstance(answer, Replace)
    put_back = [
        part["functionCall"]["args"]["location"]
        for content in json.loads(answer.body)["contents"]
        for part in content["parts"]
        if "functionCall" in part
    ]
    assert put_back == ["Paris", "Tokyo", "Paris", "Tokyo"]


@pytest.mark.anyio
async def test_content_without_a_role_is_the_users() -> None:
    messages = await read_request(
        "google",
        json.dumps({"contents": [{"parts": [{"text": "Hello"}]}]}).encode(),
        _WHOLE,
    )

    assert [(type(m), m.text) for m in messages] == [(ChatMessageUser, "Hello")]


def _request_with(**fields: Any) -> dict[str, Any]:
    return gemini_request() | fields


def _with_part(part: dict[str, Any], role: str = "user") -> dict[str, Any]:
    return gemini_request([{"role": role, "parts": [part]}])


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("request_", "says"),
    [
        ({"systemInstruction": {"parts": []}}, "no list of contents"),
        (_request_with(cachedContent="cachedContents/1"), "cached content"),
        (
            _request_with(system_instruction={"parts": [{"text": "Hi"}]}),
            "snake case",
        ),
        (
            _request_with(
                systemInstruction={
                    "parts": [{"inlineData": {"mimeType": "image/png", "data": "AA=="}}]
                }
            ),
            "other than text",
        ),
        (gemini_request([{"role": "tool", "parts": []}]), "role that can't be read"),
        (
            gemini_request([{"role": "user", "parts": [], "extra": 1}]),
            "a field that would not be read",
        ),
        (
            _with_part(
                {"executableCode": {"code": "1", "language": "PYTHON"}}, "model"
            ),
            "'executableCode'",
        ),
        (_with_part({"functionCall": {"name": "f", "args": {}}}), "'functionCall'"),
        (
            _with_part({"functionResponse": {"name": "f", "response": {}}}, "model"),
            "'functionResponse'",
        ),
        (_with_part({"function_call": {"name": "f"}}, "model"), "'function_call'"),
        (
            _with_part({"text": "Hi", "functionCall": {"name": "f"}}, "model"),
            "more than one kind",
        ),
        (_with_part({"functionCall": {"name": ""}}, "model"), "no name"),
        (
            _with_part(
                {
                    "functionResponse": {
                        "name": "f",
                        "response": {},
                        "parts": [
                            {"inlineData": {"mimeType": "image/png", "data": "AA=="}}
                        ],
                    }
                }
            ),
            "would not be read",
        ),
        (
            _with_part(
                {
                    "functionResponse": {
                        "name": "f",
                        "response": {"output": "summary", "details": "for the model"},
                    }
                }
            ),
            "'details'",
        ),
        (
            _with_part(
                {
                    "functionResponse": {
                        "name": "f",
                        "response": {"result": "a", "content": "b"},
                    }
                }
            ),
            "'content'",
        ),
        (
            _with_part(
                {
                    "functionResponse": {
                        "name": "f",
                        "response": {"error": "Failed.", "code": 7},
                    }
                }
            ),
            "'code'",
        ),
        (
            _with_part({"inlineData": {"mimeType": "application/pdf", "data": "AA=="}}),
            "'application/pdf'",
        ),
        (
            _with_part(
                {
                    "fileData": {
                        "mimeType": "video/mp4",
                        "fileUri": "gs://a/b",
                        "displayName": "b",
                    }
                }
            ),
            "would not be read",
        ),
        (
            _with_part(
                {
                    "fileData": {"mimeType": "video/mp4", "fileUri": "gs://a/b"},
                    "videoMetadata": {"startOffset": "1s"},
                }
            ),
            "'videoMetadata'",
        ),
        (
            gemini_request(
                [
                    {
                        "role": "model",
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "iVBORw0KGgo=",
                                },
                                "thoughtSignature": "c2ln",
                            }
                        ],
                    },
                    {"role": "user", "parts": [{"text": "Continue."}]},
                ]
            ),
            "media with a thought signature",
        ),
        (
            _with_part(
                {
                    "fileData": {"mimeType": "application/pdf", "fileUri": "gs://a/b"},
                    "thoughtSignature": "c2ln",
                }
            ),
            "media with a thought signature",
        ),
    ],
)
async def test_request_that_cannot_be_read(request_: dict[str, Any], says: str) -> None:
    with pytest.raises(UnreadableError, match=says):
        await read_request("google", json.dumps(request_).encode(), _WHOLE)


@pytest.mark.anyio
async def test_media_the_readers_read_is_read() -> None:
    messages = await _read(
        {
            "role": "user",
            "parts": [
                {"text": "Look."},
                {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}},
                {"fileData": {"mimeType": "application/pdf", "fileUri": "gs://a/b"}},
            ],
        }
    )

    content = messages[-1].content
    assert isinstance(content, list)
    assert [part.type for part in content] == ["text", "image", "document"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("response", "text", "error"),
    [
        ({"output": "Sun."}, "Sun.", None),
        ({"result": "Sun."}, "Sun.", None),
        ({"content": "Sun."}, "Sun.", None),
        ({"error": "No such city."}, "No such city.", "No such city."),
        ({"output": "Sun.", "error": "Late."}, "Sun.", "Late."),
        ({"output": None, "sky": "clear"}, '{"output": null, "sky": "clear"}', None),
    ],
)
async def test_each_field_of_a_function_response_is_read(
    response: dict[str, Any], text: str, error: str | None
) -> None:
    messages = await _read(
        {"role": "model", "parts": [{"functionCall": {"name": "f", "args": {}}}]},
        {
            "role": "user",
            "parts": [{"functionResponse": {"name": "f", "response": response}}],
        },
    )

    [told] = [m for m in messages if isinstance(m, ChatMessageTool)]
    assert told.text == text
    assert (told.error.message if told.error else None) == error


def _reply_with(**changes: Any) -> bytes:
    reply = json.loads(gemini_reply("gemini")[1])
    candidate = reply["candidates"][0]
    for name, value in changes.items():
        if name == "part":
            candidate["content"]["parts"].append(value)
        else:
            candidate[name] = value
    return json.dumps(reply).encode()


def _two_candidates() -> bytes:
    reply = json.loads(gemini_reply("gemini")[1])
    reply["candidates"].append(reply["candidates"][0] | {"index": 1})
    return json.dumps(reply).encode()


_CUT_OFF = gemini_reply("gemini stream")[1].rsplit(b"data: ", 1)[0]
_PROVIDER_ERROR = (
    _CUT_OFF + b'data: {"error": {"code": 503, "message": "Overloaded.", '
    b'"status": "UNAVAILABLE"}}\n\n'
)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("content_type", "body", "says"),
    [
        (JSON, _two_candidates(), "more than one candidate"),
        (JSON, _reply_with(index=1), "index it doesn't have"),
        (
            JSON,
            _reply_with(
                part={"toolCall": {"id": "t", "toolType": "GOOGLE_SEARCH_WEB"}}
            ),
            "'toolCall'",
        ),
        (
            JSON,
            _reply_with(part={"inlineData": {"mimeType": "video/mp4", "data": "AA=="}}),
            "'video/mp4'",
        ),
        (
            JSON,
            _reply_with(part={"codeExecutionResult": {"outcome": "OUTCOME_OK"}}),
            "apart from its code",
        ),
        (JSON, b"[]", "not a JSON object"),
        (STREAM, _CUT_OFF, "not a complete reply"),
        (STREAM, _PROVIDER_ERROR, "an error from the provider"),
        (STREAM, b": keepalive\n\n" + _CUT_OFF, "not JSON"),
    ],
    ids=[
        "two candidates",
        "second candidate",
        "server tool",
        "video",
        "result apart",
        "not an object",
        "cut off",
        "provider's error",
        "comment",
    ],
)
async def test_reply_that_cannot_be_read(
    content_type: str, body: bytes, says: str
) -> None:
    format = _STREAMED if content_type == STREAM else _WHOLE
    with pytest.raises(UnreadableError, match=says):
        await read_reply("google", content_type, body, format)


@pytest.mark.anyio
async def test_code_executed_by_the_provider_is_read() -> None:
    body = _reply_with(
        part={"executableCode": {"code": "print(1)", "language": "PYTHON"}}
    )
    reply = json.loads(body)
    reply["candidates"][0]["content"]["parts"].append(
        {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "1"}}
    )

    output = await read_reply("google", JSON, json.dumps(reply).encode(), _WHOLE)

    content = output.message.content
    assert isinstance(content, list)
    assert "tool_use" in [part.type for part in content]


@pytest.mark.anyio
async def test_signed_media_in_a_reply_is_read() -> None:
    body = _reply_with(
        part={
            "inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="},
            "thoughtSignature": "c2ln",
        }
    )

    output = await read_reply("google", JSON, body, _WHOLE)

    content = output.message.content
    assert isinstance(content, list)
    assert "image" in [part.type for part in content]


def _offered(*tools: dict[str, Any], **fields: Any) -> Any:
    body = gemini_request() | {"tools": list(tools)} | fields
    return offered("google", json.dumps(body).encode(), _WHOLE)


def test_a_function_declared_in_geminis_own_schema_is_offered() -> None:
    # Gemini's schema names its types in upper case
    function = {
        "name": "get_weather",
        "parameters": {
            "type": "OBJECT",
            "properties": {"location": {"type": "STRING", "nullable": True}},
        },
    }

    sends = _offered(
        {"functionDeclarations": [function]},
        toolConfig={
            "functionCallingConfig": {
                "mode": "ANY",
                "allowedFunctionNames": ["get_weather"],
            }
        },
        generationConfig={"maxOutputTokens": 64, "temperature": 0.5},
    )

    [tool] = sends.tools
    assert tool.name == "get_weather"
    assert tool.parameters.properties["location"].type == "string"
    assert sends.tool_choice == ToolFunction(name="get_weather")
    assert (sends.config.max_tokens, sends.config.temperature) == (64, 0.5)


def test_the_providers_own_tools_are_offered() -> None:
    sends = _offered({"googleSearch": {}}, {"codeExecution": {}})

    assert len(sends.tools) == 2


@pytest.mark.parametrize(
    ("tool", "says"),
    [
        ({"urlContext": {}}, "google urlContext"),
        # inspect_ai's reader reads only the first kind a tool declares
        ({"googleSearch": {}, "codeExecution": {}}, "google custom"),
    ],
    ids=["unknown kind", "two kinds"],
)
def test_a_tool_that_cant_be_read_whole_is_unreadable(
    tool: dict[str, Any], says: str
) -> None:
    with pytest.raises(UnreadableError, match=says):
        _offered(tool)


@pytest.mark.parametrize(
    ("status", "named"),
    [(429, "RESOURCE_EXHAUSTED"), (418, "INVALID_ARGUMENT"), (502, "INTERNAL")],
)
def test_a_refusal_is_written_as_googles_own_error(status: int, named: str) -> None:
    written = error_event(_STREAMED, Refuse(status, "Not allowed."), [])

    assert error_body(_WHOLE, status, "Not allowed.") == {
        "error": {"code": status, "message": "Not allowed.", "status": named}
    }
    # google-genai's client raises on it
    with pytest.raises(UnreadableError, match="an error from the provider"):
        sdk_events(gemini_reply("gemini stream")[1] + written, "google")


_REQUEST: dict[str, Any] = {
    "id": "x",
    "provider": "google",
    "model": "gemini-test",
    "user": "user-1",
    "headers": {},
    "body": gemini_request(),
}


async def _judge_request(client: Any, **changes: Any) -> dict[str, Any]:
    params = _REQUEST | changes
    assert _fits(_SCHEMA["methods"]["judge_request"]["params"], params)
    return (await _call(client, "judge_request", **params))["result"]


@pytest.mark.anyio
async def test_a_generate_content_call_is_judged_through_the_endpoint_for_proxies() -> (
    None
):
    _, body = gemini_reply("gemini")

    async with _serving(Handler(weather_rule("reject", "Tokyo"))) as client:
        asked = await _judge_request(client, format=_WHOLE)
        answered = (
            await _call(
                client,
                "judge_reply",
                **(_REQUEST | {"format": _WHOLE, "status": 200, "content_type": JSON})
                | {"body": _b64(body)},
            )
        )["result"]
        handed = json.loads(base64.b64decode(answered["body"]))
        # the client sends back the turn it was handed, and the results of the
        # calls that ran
        sent = await _judge_request(
            client,
            id="y",
            format=_WHOLE,
            body=gemini_request(
                [
                    handed["candidates"][0]["content"],
                    _answered("Sun.", "Fog."),
                ]
            ),
        )

    assert asked == {"action": "pass", "release": "whole"}
    assert _fits(_SCHEMA["methods"]["judge_reply"]["result"], answered)
    assert answered["action"] == "replace"
    calls = [
        part["functionCall"]
        for part in handed["candidates"][0]["content"]["parts"]
        if "functionCall" in part
    ]
    assert [call["args"]["location"] for call in calls] == ["Paris", "Lima"]
    assert all(call["id"] for call in calls)
    # the provider is sent the model's own turn, with Tokyo's rejection
    assert sent["action"] == "replace"
    contents = sent["body"]["contents"]
    put_back = [
        part["functionCall"]["args"]["location"]
        for part in contents[1]["parts"]
        if "functionCall" in part
    ]
    assert put_back == ["Paris", "Tokyo", "Lima"]
    told = [part["functionResponse"]["response"] for part in contents[2]["parts"]]
    assert {"error": "Tokyo is not allowed."} in told


@pytest.mark.anyio
async def test_a_stream_generate_content_call_is_released_early_until_its_first_call() -> (
    None
):
    _, body = gemini_reply("gemini stream")
    go, asked = anyio.Event(), anyio.Event()
    handler = Handler(waits_for(go, asked), release="early")
    begun = _REQUEST | {"format": _STREAMED, "status": 200, "content_type": STREAM}
    del begun["headers"]

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            answered = await _judge_request(client, format=_STREAMED)
            await _call(client, "begin_reply", **begun | {"keepalive": False})
            first_call = body.index(b"functionCall")
            await _call(
                client, "reply_chunk", id="x", seq=0, data=_b64(body[:first_call])
            )
            released = await _call(client, "next_release", id="x", after=0)
            out = released["result"]["outputs"]
            # the thought and the text are out, and nothing is judged before
            # the turn has ended
            assert b"I'll look up" in _sent(out) and b"functionCall" not in _sent(out)
            assert not asked.is_set()
            await _call(
                client, "reply_chunk", id="x", seq=1, data=_b64(body[first_call:])
            )
            await _call(client, "end_reply", id="x")
            await asked.wait()
            go.set()
            rest = await _collect(client)

    assert answered == {"action": "pass", "release": "early"}
    assert rest[-1]["kind"] == "finished"
    assert _sent(rest) == body


@pytest.mark.anyio
async def test_a_stream_generate_content_call_with_a_call_rejected_is_edited() -> None:
    _, body = gemini_reply("gemini stream")
    handler = Handler(weather_rule("reject", "Tokyo"), release="early")
    begun = _REQUEST | {"format": _STREAMED, "status": 200, "content_type": STREAM}
    del begun["headers"]

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            await _judge_request(client, format=_STREAMED)
            await _call(client, "begin_reply", **begun | {"keepalive": False})
            outputs: list[dict[str, Any]] = []
            async with anyio.create_task_group() as group:

                async def collect() -> None:
                    outputs.extend(await _collect(client))

                group.start_soon(collect)
                await _feed(client, body)

    sent = _sent(outputs)
    assert outputs[-1]["kind"] == "finished"
    # what went out early is the provider's own
    assert sent.startswith(body[: body.index(b"functionCall")].rsplit(b"data: ", 1)[0])
    output = await read_reply("google", STREAM, sent, _STREAMED)
    assert [call.arguments["location"] for call in output.message.tool_calls or []] == [
        "Paris",
        "Lima",
    ]
