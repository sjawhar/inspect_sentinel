"""A request's body is read once for all that judge it, and none of them changes it for the next."""

import gc
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeGenerate
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler, _history, _json, _wire
from inspect_sentinel.sidecar._json import read_shared
from inspect_sentinel.sidecar._proxy_endpoint import PATH, proxy_app
from tests.sidecar._traffic import (
    gemini_request,
    openai_ran,
    openai_request,
    ran,
    request,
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
        ),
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


@pytest.mark.anyio
async def test_no_text_of_a_judged_request_waits_for_the_garbage_collector() -> None:
    # `serve` has the collector run seldom, and what only it can free stays in
    # memory until then
    handler = Handler(weather_rule())
    gc.collect()
    gc.disable()
    try:
        for n in range(20):
            await handler.request(request(f"x{n}", then=ran("Oslo", f"{n} {_RESULT}")))
        # keeps what it finds, rather than frees it
        gc.set_debug(gc.DEBUG_SAVEALL)
        gc.collect()
        garbage: list[object] = gc.garbage
        left = [
            type(found)
            for found in garbage
            for held in gc.get_referents(found)
            if isinstance(held, str) and _RESULT in held
        ]
    finally:
        gc.set_debug(0)
        gc.garbage.clear()
        gc.enable()

    assert left == []
