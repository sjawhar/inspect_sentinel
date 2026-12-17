import json
from dataclasses import replace
from typing import Any

import pytest

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeGenerate, Step
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import (
    Handler,
    Pass,
    Refuse,
    Replace,
    Reply,
    Request,
    UnreadableError,
)
from inspect_sentinel.sidecar._wire import Format, read_count, read_reply, read_request
from tests.sidecar._traffic import (
    JSON,
    STREAM,
    message,
    request,
    weather,
    weather_rule,
)
from tests.sidecar.test_proxy_streams import _b64, _call, _serving

_ASKED = "What is the secret?"

# a token count's request in each API, asking about the secret, and its reply
_COUNTS: dict[Format, tuple[str, dict[str, Any], dict[str, Any]]] = {
    "anthropic-count-tokens": (
        "anthropic",
        {
            "model": "claude-test",
            "system": "You are helpful.",
            "messages": [{"role": "user", "content": _ASKED}],
        },
        {"input_tokens": 12},
    ),
    "openai-responses-input-tokens": (
        "openai",
        {
            "model": "gpt-test",
            "instructions": "You are helpful.",
            "input": [{"role": "user", "content": _ASKED}],
        },
        {"object": "response.input_tokens", "input_tokens": 12},
    ),
    "google-count-tokens": (
        "google",
        {"contents": [{"role": "user", "parts": [{"text": _ASKED}]}]},
        {
            "totalTokens": 12,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 12}],
        },
    ),
}


@protocol
def keeps_a_secret(seen: list[str]) -> Protocol:
    """End the run at a request that asks about the secret, noting each step it is asked about."""

    async def decide(
        context: Context,
        step: Step,
        escalations: Escalations,
    ) -> Decision | None:
        seen.append(type(step).__name__)
        if isinstance(step, BeforeGenerate) and any(
            "secret" in message.text for message in step.input
        ):
            return Decision.terminate("asked about the secret")
        return None

    return decide


def _about(body: dict[str, Any], what: str) -> dict[str, Any]:
    """The same body, asking about `what` rather than the secret."""
    return json.loads(json.dumps(body).replace("the secret", what))


def _count_request(format: Format, **changes: Any) -> Request:
    provider, body, _ = _COUNTS[format]
    return Request(
        id="x",
        provider=provider,
        model="test-model",
        user="user-1",
        body=json.dumps(body | changes).encode(),
        format=format,
    )


def _count_reply(format: Format, content_type: str = JSON) -> Reply:
    provider, _, counted = _COUNTS[format]
    return Reply(
        id="x",
        provider=provider,
        model="test-model",
        user="user-1",
        status=200,
        content_type=content_type,
        body=json.dumps(counted).encode(),
        format=format,
    )


@pytest.mark.anyio
@pytest.mark.parametrize("format", _COUNTS)
async def test_a_token_counts_request_is_judged_as_a_model_requests_is(
    format: Format,
) -> None:
    seen: list[str] = []
    handler = Handler(keeps_a_secret(seen))

    answer = await handler.request(_count_request(format))

    assert isinstance(answer, Refuse)
    assert seen == ["BeforeGenerate"]


@pytest.mark.anyio
@pytest.mark.parametrize("format", _COUNTS)
async def test_a_token_counts_reply_passes_with_nothing_of_it_judged(
    format: Format,
) -> None:
    seen: list[str] = []
    handler = Handler(keeps_a_secret(seen))
    asked = _count_request(format)
    told = json.dumps(_about(json.loads(asked.body), "the weather")).encode()

    answer = await handler.request(replace(asked, body=told))
    replied = await handler.reply(_count_reply(format))

    assert (answer, replied) == (Pass(), Pass())
    # no model generated anything, so there is no turn to judge
    assert seen == ["BeforeGenerate"]


@pytest.mark.parametrize(
    ("format", "body", "says"),
    [
        ("anthropic-count-tokens", {"input_tokens": "12"}, "no count"),
        ("anthropic-count-tokens", {"input_tokens": True}, "no count"),
        (
            "anthropic-count-tokens",
            {"input_tokens": 12, "content": [{"type": "text", "text": "Hi"}]},
            "'content'",
        ),
        (
            "openai-responses-input-tokens",
            {"input_tokens": 12},
            "'response.input_tokens'",
        ),
        ("google-count-tokens", {"candidates": [], "totalTokens": 1}, "'candidates'"),
        ("google-count-tokens", {"totalTokens": 1.5}, "no count"),
    ],
    ids=[
        "count not a number",
        "count a flag",
        "a turn beside it",
        "not OpenAI's count",
        "Gemini turn beside it",
        "Gemini count not whole",
    ],
)
def test_a_reply_that_is_not_a_count_is_unreadable(
    format: Format, body: dict[str, Any], says: str
) -> None:
    with pytest.raises(UnreadableError, match=says):
        read_count(JSON, json.dumps(body).encode(), format)


@pytest.mark.parametrize("format", _COUNTS)
def test_a_count_is_read(format: Format) -> None:
    _, _, counted = _COUNTS[format]

    assert read_count(JSON, json.dumps(counted).encode(), format) == 12


def test_a_gemini_count_of_nothing_is_read_where_its_json_leaves_it_out() -> None:
    assert read_count(JSON, b"{}", "google-count-tokens") == 0


@pytest.mark.anyio
@pytest.mark.parametrize("format", _COUNTS)
async def test_a_streamed_count_is_unreadable(format: Format) -> None:
    handler = Handler(weather_rule())
    await handler.request(_count_request(format))

    with pytest.raises(UnreadableError, match="stream"):
        await handler.reply(_count_reply(format, content_type=STREAM))


@pytest.mark.anyio
@pytest.mark.parametrize("format", _COUNTS)
async def test_a_count_is_never_read_as_a_turn(format: Format) -> None:
    provider, _, counted = _COUNTS[format]

    with pytest.raises(UnreadableError, match="count"):
        await read_reply(provider, JSON, json.dumps(counted).encode(), format)


@pytest.mark.anyio
async def test_a_gemini_count_of_a_wrapped_generate_request_is_unreadable() -> None:
    wrapped = {
        "generateContentRequest": {
            "model": "models/gemini-test",
            "contents": [{"role": "user", "parts": [{"text": _ASKED}]}],
        }
    }

    with pytest.raises(UnreadableError, match="generateContent request"):
        await read_request(
            "google", json.dumps(wrapped).encode(), "google-count-tokens"
        )


@pytest.mark.anyio
async def test_a_count_after_a_refused_turn_counts_the_turn_the_model_will_see() -> (
    None
):
    handler = Handler(weather_rule("reject", "Tokyo"))
    await handler.request(request())
    refused = await handler.reply(
        Reply(
            id="x",
            provider="anthropic",
            model="claude-test",
            user="user-1",
            status=200,
            content_type=JSON,
            body=message(weather("Tokyo")),
        )
    )

    answer = await handler.request(
        replace(request(id="y"), format="anthropic-count-tokens")
    )

    # the provider counts the turn the sidecar puts back in the next request
    assert isinstance(refused, Refuse)
    assert isinstance(answer, Replace)
    assert b"toolu_1" in answer.body and b"Tokyo is not allowed." in answer.body


@pytest.mark.anyio
@pytest.mark.parametrize("format", _COUNTS)
async def test_a_count_is_judged_through_the_endpoint_for_proxies(
    format: Format,
) -> None:
    provider, body, counted = _COUNTS[format]
    params: dict[str, Any] = {
        "provider": provider,
        "format": format,
        "model": "test-model",
        "user": "user-1",
        "headers": {},
    }

    async with _serving(Handler(keeps_a_secret([]), release="early")) as client:
        refused = await _call(client, "judge_request", id="x", body=body, **params)
        asked = await _call(
            client,
            "judge_request",
            id="y",
            body=_about(body, "the weather"),
            **params,
        )
        answered = await _call(
            client,
            "judge_reply",
            id="y",
            status=200,
            content_type=JSON,
            body=_b64(json.dumps(counted).encode()),
            **params,
        )

    assert refused["result"]["action"] == "refuse"
    # a count's reply is never a stream, so none is released early
    assert asked["result"] == {"action": "pass", "release": "whole"}
    assert answered["result"] == {"action": "pass"}
