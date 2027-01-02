"""The Envoy shim and Envoy's configuration, without Envoy: what Envoy sends is written by hand, for what a real Envoy can't be made to send on purpose."""

from __future__ import annotations

import asyncio
import gc
import io
import json
import logging
import os
import re
import socket
import subprocess
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, cast

import anyio
import grpc
import pytest
from google.protobuf import json_format

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeGenerate, BeforeToolCall, Step
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler, Pass, Replace, Reply, Request
from inspect_sentinel.sidecar._handler import RequestResult
from inspect_sentinel.sidecar._record_log import RecordLogError, StdoutRecordLog
from inspect_sentinel.sidecar._reply_stream import ReplyStream
from inspect_sentinel.sidecar.envoy import (
    EnvoyShim,
    envoy_config,
    envoy_server,
    envoy_yaml,
)
from inspect_sentinel.sidecar.envoy._proto.envoy.config.core.v3 import base_pb2 as core
from inspect_sentinel.sidecar.envoy._proto.envoy.service.ext_proc.v3 import (
    external_processor_pb2 as pb,
)
from inspect_sentinel.sidecar.envoy._shim import _path_model
from tests.sidecar._cli import serve_options
from tests.sidecar._traffic import (
    FailsAt,
    Gate,
    RecordingHandler,
    every_call_rule,
    holding,
    inspect_headers,
    left_to_the_collector,
    message,
    notes_headers_slowly,
    waits_at_requests,
    weather,
    weather_rule,
)


@pytest.fixture
def anyio_backend() -> str:
    # gRPC's server runs on asyncio, and so does the shim
    return "asyncio"


_ANTHROPIC = (
    ("sentinel-format", "anthropic-messages"),
    ("sentinel-provider", "anthropic"),
)


class _Context:
    def __init__(self, metadata: Sequence[tuple[str, str]]) -> None:
        self._metadata = tuple(metadata)

    def invocation_metadata(self) -> tuple[tuple[str, str], ...]:
        return self._metadata


def _headers(headers: dict[str, str], *, end_of_stream: bool = False) -> pb.HttpHeaders:
    return pb.HttpHeaders(
        headers=core.HeaderMap(
            headers=[
                core.HeaderValue(key=name, raw_value=value.encode())
                for name, value in headers.items()
            ]
        ),
        end_of_stream=end_of_stream,
    )


async def _process(
    messages: Sequence[pb.ProcessingRequest],
    handler: Any = None,
    metadata: Sequence[tuple[str, str]] = _ANTHROPIC,
    max_body_bytes: int = 1024 * 1024,
    headers: Sequence[str] = (),
) -> list[pb.ProcessingResponse]:
    async def sent() -> AsyncIterator[pb.ProcessingRequest]:
        for each in messages:
            yield each

    shim = EnvoyShim(
        handler or Handler(weather_rule()),
        max_body_bytes=max_body_bytes,
        headers=headers,
    )
    # an exchange that is never answered would leave the test waiting
    with anyio.fail_after(10):
        return [
            answer
            async for answer in shim.Process(sent(), cast(Any, _Context(metadata)))
        ]


_REQUEST = [
    pb.ProcessingRequest(
        request_headers=_headers({"content-type": "application/json"})
    ),
    pb.ProcessingRequest(
        request_body=pb.HttpBody(
            body=b'{"model": "claude-test", "max_tokens": 1, "messages": [{"role": "user", "content": "Weather?"}]}',
            end_of_stream=True,
        )
    ),
]


@pytest.mark.anyio
async def test_empty_chunk_that_is_not_the_end_doesnt_end_the_reply() -> None:
    body = message(weather("Paris"), weather("Lima", "toolu_2"))
    middle = len(body) // 2
    answers = await _process(
        [
            *_REQUEST,
            pb.ProcessingRequest(
                response_headers=_headers(
                    {":status": "200", "content-type": "application/json"}
                )
            ),
            pb.ProcessingRequest(response_body=pb.HttpBody(body=body[:middle])),
            # Envoy 1.39 sends an empty chunk now and then mid-body
            pb.ProcessingRequest(response_body=pb.HttpBody(body=b"")),
            pb.ProcessingRequest(
                response_body=pb.HttpBody(body=body[middle:], end_of_stream=True)
            ),
        ]
    )

    released = [
        answer.response_body.response.body_mutation.streamed_response
        for answer in answers
        if answer.WhichOneof("response") == "response_body"
    ]
    # the reply whole, and then the end of the body
    assert b"".join(each.body for each in released) == body
    assert [each.end_of_stream for each in released] == [False, True]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "said",
    [
        pytest.param([], id="nothing"),
        # the shim has a body as its provider writes it, never an HTTP request
        # as `http` writes one
        pytest.param([("sentinel-format", "http")], id="a format for other proxies"),
    ],
)
async def test_route_that_doesnt_say_the_api_is_refused(
    said: list[tuple[str, str]],
) -> None:
    answers = await _process(
        _REQUEST, metadata=[("sentinel-provider", "anthropic"), *said]
    )

    assert len(answers) == 1
    refused = answers[0].immediate_response
    assert refused.status.code == 500
    assert b"sentinel-format" in refused.body


@pytest.mark.anyio
async def test_inspects_headers_are_taken_out_of_the_request() -> None:
    answers = await _process(_REQUEST)

    assert list(answers[0].request_headers.response.header_mutation.remove_headers) == [
        "x-inspect-context",
        "x-irid",
    ]


@pytest.mark.anyio
async def test_envoy_is_given_the_exchange_its_record_log_entries_name() -> None:
    out = io.StringIO()
    handler = Handler(weather_rule(), record_log=StdoutRecordLog(out))
    headers = {"content-type": "application/json", "x-request-id": "envoy-request-1"}

    answers = await _process(
        [
            pb.ProcessingRequest(request_headers=_headers(headers)),
            _REQUEST[1],
            pb.ProcessingRequest(
                response_headers=_headers(
                    {":status": "200", "content-type": "application/json"}
                )
            ),
            pb.ProcessingRequest(
                response_body=pb.HttpBody(
                    body=message(weather("Paris")), end_of_stream=True
                )
            ),
        ],
        handler,
    )

    # once the writer's thread has written them
    assert handler.flush_record_log(5)
    entries = [json.loads(line) for line in out.getvalue().splitlines()]
    assert entries
    # the shim's own id for the exchange, and Envoy's x-request-id
    [(exchange, envoy)] = {
        (e["exchange"], e["proxy_call_id"]) for e in entries if e["type"] != "start"
    }
    assert (len(exchange), envoy) == (32, "envoy-request-1")
    # Envoy is given the exchange on the first answer alone, for its access log
    given = [json_format.MessageToDict(a.dynamic_metadata) for a in answers]
    assert given == [{"inspect_sentinel": {"exchange": exchange}}] + [{}] * (
        len(answers) - 1
    )


def test_provider_at_a_path_is_refused() -> None:
    with pytest.raises(ValueError, match="has a path"):
        envoy_config(anthropic="https://gateway.example.com/anthropic")


def test_message_timeout_longer_than_envoy_allows_is_refused() -> None:
    with pytest.raises(ValueError, match="at most 3600"):
        envoy_config(message_timeout=7200)


def test_provider_left_out_has_no_routes() -> None:
    config = envoy_config(openai=None)
    manager = config["static_resources"]["listeners"][0]["filter_chains"][0]["filters"][
        0
    ]["typed_config"]
    routes = manager["route_config"]["virtual_hosts"][0]["routes"]
    paths = [route["match"].get("path") for route in routes]

    assert "/v1/messages" in paths
    assert "/v1/chat/completions" not in paths
    assert "/v1/responses" not in paths
    assert "openai" not in [
        cluster["name"] for cluster in config["static_resources"]["clusters"]
    ]


def _gemini_route(path: str, query: dict[str, str]) -> dict[str, Any] | None:
    # the first route of a configuration with Gemini's that takes the request,
    # as Envoy matches a `safe_regex` against the whole path
    config = envoy_config(google="https://generativelanguage.googleapis.com")
    listener = config["static_resources"]["listeners"][0]
    manager = listener["filter_chains"][0]["filters"][0]["typed_config"]
    for route in manager["route_config"]["virtual_hosts"][0]["routes"]:
        match = route["match"]
        regex = match.get("safe_regex", {}).get("regex")
        if regex is None or not re.fullmatch(regex, path):
            continue
        wanted = {
            parameter["name"]: parameter["string_match"]["exact"]
            for parameter in match.get("query_parameters", [])
        }
        if all(query.get(name) == value for name, value in wanted.items()):
            return route
    return None


@pytest.mark.parametrize(
    ("path", "query", "format"),
    [
        ("/v1beta/models/gemini-test:generateContent", {}, "google-generate-content"),
        (
            "/v1beta/models/gemini-test:streamGenerateContent",
            {"alt": "sse"},
            "google-stream-generate-content",
        ),
        (
            "/v1/projects/p/locations/us-central1/publishers/google/models/gemini-test:generateContent",
            {},
            "google-generate-content",
        ),
        ("/v1beta/models/gemini-test:countTokens", {}, None),
        # streamed as a JSON array, which isn't read
        ("/v1beta/models/gemini-test:streamGenerateContent", {}, "none"),
        ("/v1beta/models/gemini-test:embedContent", {}, "none"),
    ],
    ids=[
        "generate",
        "stream",
        "vertex",
        "count tokens",
        "stream without sse",
        "embedding",
    ],
)
def test_a_gemini_method_takes_the_route_for_its_format(
    path: str, query: dict[str, str], format: str | None
) -> None:
    route = _gemini_route(path, query)

    if format == "none":
        assert route is None
        return
    assert route is not None
    settings = route["typed_per_filter_config"]["envoy.filters.http.ext_proc"]
    if format is None:
        assert settings["disabled"] is True
    else:
        metadata = settings["overrides"]["grpc_initial_metadata"]
        assert {"key": "sentinel-format", "value": format} in metadata
        assert {"key": "sentinel-provider", "value": "google"} in metadata


def test_the_shim_names_a_gemini_model_by_its_path() -> None:
    assert _path_model("/v1beta/models/gemini-test:streamGenerateContent?alt=sse") == (
        "gemini-test"
    )
    assert _path_model("/v1/messages") == ""


_EXAMPLES = Path(__file__).parents[2] / "examples"
_ENVOY_EXAMPLES = ["always_sunny_envoy", "secrets_guard_envoy", "step_log_envoy"]


@pytest.mark.parametrize("example", _ENVOY_EXAMPLES)
def test_examples_envoy_configuration_is_what_the_generator_writes(
    example: str,
) -> None:
    written = (_EXAMPLES / example / "envoy.yaml").read_text()
    # the file's own lines say how it was written, above the generator's
    generated = written[written.index("# Generated by inspect_sentinel") :]

    assert generated == envoy_yaml(sidecar_host="sidecar")


@pytest.mark.parametrize("example", _ENVOY_EXAMPLES)
def test_example_sidecar_serves_where_its_envoy_looks(example: str) -> None:
    arguments = serve_options("--sentinel", str(_EXAMPLES / example / "sentinel.yaml"))
    clusters = {
        cluster["name"]: cluster["load_assignment"]["endpoints"][0]["lb_endpoints"][0][
            "endpoint"
        ]["address"]["socket_address"]["port_value"]
        for cluster in envoy_config(sidecar_host="sidecar")["static_resources"][
            "clusters"
        ]
    }

    assert clusters["sentinel_sidecar"] == arguments["port"]
    assert clusters["sentinel_shim"] == arguments["envoy_port"]


_BODY = b'{"model": "claude-test", "max_tokens": 1, "messages": [{"role": "user", "content": "Weather?"}]}'


def _from_inspect(**headers: str) -> pb.ProcessingRequest:
    return pb.ProcessingRequest(
        request_headers=_headers(
            {"content-type": "application/json", **inspect_headers(), **headers}
        )
    )


def _reply(*parts: bytes, **headers: str) -> list[pb.ProcessingRequest]:
    return [
        pb.ProcessingRequest(
            response_headers=_headers(
                {":status": "200", "content-type": "application/json", **headers}
            )
        ),
        *(
            pb.ProcessingRequest(
                response_body=pb.HttpBody(
                    body=part, end_of_stream=index == len(parts) - 1
                )
            )
            for index, part in enumerate(parts)
        ),
    ]


async def _not_judged(handler: Handler) -> tuple[str, str | None]:
    result = await handler.request_result("request_456", "eval_789")
    assert isinstance(result, RequestResult)
    return result.latest.state, result.latest.reason


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("headers", "body"),
    [
        ({"content-encoding": "gzip"}, b"\x1f\x8b compressed"),
        # a request that is otherwise read, nested deep enough to have
        # crashed reading it, and refused the same on every Python, whose own
        # limits differ
        ({}, _BODY[:-1] + b', "x": ' + b"[" * 2000 + b"]" * 2000 + b"}"),
    ],
    ids=["compressed", "nested too deeply"],
)
async def test_unreadable_request_is_refused_and_the_eval_told_it_wasnt_judged(
    headers: dict[str, str], body: bytes
) -> None:
    handler = await holding(Handler(weather_rule()))
    answers = await _process(
        [
            _from_inspect(**headers),
            pb.ProcessingRequest(
                request_body=pb.HttpBody(body=body, end_of_stream=True)
            ),
        ],
        handler,
    )

    assert answers[-1].immediate_response.status.code == 400
    assert await _not_judged(handler) == ("not_judged", "unreadable")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("max_body_bytes", "headers"),
    [(64, {}), (1024 * 1024, {"content-encoding": "gzip"})],
    ids=["larger than the shim holds", "compressed"],
)
async def test_reply_refused_unread_tells_the_eval_it_wasnt_judged(
    max_body_bytes: int, headers: dict[str, str]
) -> None:
    handler = await holding(Handler(weather_rule()))
    body = message(weather("Paris"))
    answers = await _process(
        [
            _from_inspect(),
            pb.ProcessingRequest(
                request_body=pb.HttpBody(body=_BODY, end_of_stream=True)
            ),
            *_reply(body[:100], body[100:], **headers),
        ],
        handler,
        max_body_bytes=max_body_bytes,
    )

    assert answers[-1].immediate_response.status.code == 502
    # not still awaiting the reply the client was refused
    assert await _not_judged(handler) == ("not_judged", "unreadable")


@pytest.mark.anyio
async def test_refusal_outside_the_error_statuses_is_sent_as_a_500() -> None:
    answers = await _process(
        [*_REQUEST, *_reply(message(weather("Paris")))],
        Handler(every_call_rule(), reject_status=700),
    )

    refused = answers[-1].immediate_response
    assert refused.status.code == 500
    # the body is written for the status sent
    assert json.loads(refused.body)["error"]["type"] == "api_error"


def _asking(text: str, **headers: str) -> list[pb.ProcessingRequest]:
    body = {
        "model": "claude-test",
        "max_tokens": 1,
        "messages": [{"role": "user", "content": text}],
    }
    return [
        pb.ProcessingRequest(
            request_headers=_headers({"content-type": "application/json", **headers})
        ),
        pb.ProcessingRequest(
            request_body=pb.HttpBody(body=json.dumps(body).encode(), end_of_stream=True)
        ),
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("listed", "shown"),
    [((), {}), (("X-Stainless-Timeout",), {"x-stainless-timeout": "0.05"})],
    ids=["not listed by the operator", "listed by the operator"],
)
async def test_the_handler_is_handed_the_sdks_headers_whatever_the_sentinel_is_shown(
    listed: tuple[str, ...], shown: dict[str, str]
) -> None:
    # the client waits 0.05 seconds, so the sentinel has no longer
    seen: list[Any] = []
    handler = Handler(notes_headers_slowly(seen, 0.3), judging_timeout=30)

    answers = await _process(
        _asking(
            "Weather?",
            **{"x-stainless-timeout": "0.05", "x-stainless-retry-count": "0"},
        ),
        handler,
        headers=listed,
    )

    assert answers[-1].immediate_response.status.code == 504
    assert seen == [shown]


@pytest.mark.anyio
async def test_a_request_refused_as_busy_tells_the_client_when_to_try_again() -> None:
    gate = Gate()
    handler = Handler(waits_at_requests(gate), max_agent_calls=1)
    answers: list[pb.ProcessingResponse] = []

    async def first() -> None:
        await _process(_asking("Weather?"), handler)

    with anyio.fail_after(10):
        async with anyio.create_task_group() as group:
            group.start_soon(first)
            await gate.holds(1)

            answers = await _process(_asking("And in Bergen?"), handler)

            gate.open.set()

    refused = answers[-1].immediate_response
    assert refused.status.code == 429
    sent = {
        each.header.key: each.header.raw_value.decode()
        for each in refused.headers.set_headers
    }
    # a provider's SDK waits this long before it sends the request again
    assert 2 <= int(sent["retry-after"]) <= 8
    # in the provider's own format, which its SDK raises as a rate limit
    assert json.loads(refused.body)["error"]["type"] == "rate_limit_error"


class _ReplacesEveryRequest:
    # replaces every request, and keeps what it is told of each reply not judged

    def __init__(self) -> None:
        self.not_judged: list[str] = []

    async def request(self, request: Request) -> Replace:
        return Replace(b"{}")

    async def reply_not_judged(self, id: str, reason: str) -> None:
        self.not_judged.append(reason)


@pytest.mark.anyio
async def test_request_without_a_body_that_the_sidecar_replaces_is_refused() -> None:
    handler = _ReplacesEveryRequest()

    answers = await _process(
        [
            pb.ProcessingRequest(
                request_headers=_headers(
                    {"content-type": "application/json"}, end_of_stream=True
                )
            )
        ],
        handler,
    )

    assert [answer.WhichOneof("response") for answer in answers] == [
        "immediate_response"
    ]
    assert answers[0].immediate_response.status.code == 500
    # what the handler decided was never sent, so it awaits no reply
    assert handler.not_judged == ["error"]


def test_eval_endpoint_left_out_is_not_routed() -> None:
    config = envoy_config(eval_endpoint=False)
    manager = config["static_resources"]["listeners"][0]["filter_chains"][0]["filters"][
        0
    ]["typed_config"]
    routes = manager["route_config"]["virtual_hosts"][0]["routes"]

    assert "/sentinel/" not in [route["match"].get("prefix") for route in routes]
    assert "sentinel_sidecar" in [
        cluster["name"] for cluster in config["static_resources"]["clusters"]
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("max_body_bytes", "headers"),
    [(64, {}), (1024 * 1024, {"content-encoding": "gzip"})],
    ids=["larger than the shim holds", "compressed"],
)
async def test_providers_error_passes_through_unjudged_whatever_its_size_or_encoding(
    max_body_bytes: int, headers: dict[str, str]
) -> None:
    handler = await holding(Handler(weather_rule()))
    error = (
        b'{"type": "error", "error": {"type": "api_error", "message": "'
        + b"x" * 200
        + b'"}}'
    )
    replied = _reply(error[:100], error[100:], **headers)
    replied[0] = pb.ProcessingRequest(
        response_headers=_headers(
            {":status": "500", "content-type": "application/json", **headers}
        )
    )
    answers = await _process(
        [
            _from_inspect(),
            pb.ProcessingRequest(
                request_body=pb.HttpBody(body=_BODY, end_of_stream=True)
            ),
            *replied,
        ],
        handler,
        max_body_bytes=max_body_bytes,
    )

    passed = [
        answer.response_body.response.body_mutation.streamed_response
        for answer in answers
        if answer.WhichOneof("response") == "response_body"
    ]
    assert b"".join(each.body for each in passed) == error
    assert [each.end_of_stream for each in passed] == [False, True]
    assert await _not_judged(handler) == ("not_judged", "provider_error")


@pytest.mark.anyio
async def test_a_providers_error_reaches_the_handler_with_its_headers_and_body() -> (
    None
):
    handler = RecordingHandler(weather_rule())
    await holding(handler)
    error = b'{"type": "error", "error": {"type": "overloaded_error"}}'
    replied = _reply(error[:20], error[20:])
    replied[0] = pb.ProcessingRequest(
        response_headers=_headers(
            {":status": "529", "content-type": "application/json", "retry-after": "7"}
        )
    )

    await _process(
        [
            _from_inspect(),
            pb.ProcessingRequest(
                request_body=pb.HttpBody(body=_BODY, end_of_stream=True)
            ),
            *replied,
        ],
        handler,
    )

    # The shim calls `reply` when the error's headers arrive, with no body and
    # without HTTP/2's pseudo-headers. It calls `error_body` with the body once
    # the whole body has arrived.
    (shown,) = handler.replies
    assert (shown.status, shown.body) == (529, b"")
    assert shown.headers == {"content-type": "application/json", "retry-after": "7"}
    ((_, body),) = handler.error_bodies
    assert body == error


@pytest.mark.anyio
async def test_a_compressed_error_is_passed_on_and_not_copied() -> None:
    handler = RecordingHandler(weather_rule())
    await holding(handler)
    replied = _reply(b"\x1f\x8b compressed", b" error")
    replied[0] = pb.ProcessingRequest(
        response_headers=_headers(
            {
                ":status": "500",
                "content-type": "application/json",
                "content-encoding": "gzip",
            }
        )
    )

    await _process(
        [
            _from_inspect(),
            pb.ProcessingRequest(
                request_body=pb.HttpBody(body=_BODY, end_of_stream=True)
            ),
            *replied,
        ],
        handler,
    )

    # The shim keeps no copy of a compressed body, because the sidecar couldn't
    # read it. It still calls `error_body`, with an empty body, so the handler
    # knows the whole error has arrived.
    assert [body for _, body in handler.error_bodies] == [b""]


class _SlowOnAnError(RecordingHandler):
    """A handler whose `reply` is slow to return for a provider's error, and which records each call the shim makes to it about that error, in order."""

    def __init__(self, *args: Any, **options: Any) -> None:
        super().__init__(*args, **options)
        self.shown = asyncio.Event()
        self.go_on = asyncio.Event()
        self.told: list[str] = []

    async def reply(self, reply: Reply, *, released: bytes = b"") -> Any:
        if not reply.body_follows:
            return await super().reply(reply, released=released)
        self.shown.set()
        await self.go_on.wait()
        answer = await super().reply(reply, released=released)
        self.told.append("shown the error")
        return answer

    async def reply_not_judged(self, id: str, reason: Any) -> None:
        self.told.append(f"not judged: {reason}")
        await super().reply_not_judged(id, reason)

    async def error_body(self, id: str, body: bytes) -> None:
        self.told.append("the error's body")
        await super().error_body(id, body)


@pytest.mark.anyio(backends=["asyncio"])
async def test_an_error_envoy_abandons_during_the_handover_is_reported_as_cut_off() -> (
    None
):
    handler = _SlowOnAnError(weather_rule())
    shim = EnvoyShim(handler, max_body_bytes=1024 * 1024)

    async def sent() -> AsyncIterator[pb.ProcessingRequest]:
        for each in [
            *_REQUEST,
            pb.ProcessingRequest(
                response_headers=_headers(
                    {":status": "529", "content-type": "application/json"}
                )
            ),
        ]:
            yield each
        await asyncio.Event().wait()

    answers = cast(
        AsyncGenerator[pb.ProcessingResponse],
        shim.Process(sent(), cast(Any, _Context(_ANTHROPIC))),
    )
    await answers.__anext__()
    await answers.__anext__()
    # Envoy closes the stream while the handler's `reply` is still running
    await handler.shown.wait()
    await answers.aclose()
    handler.go_on.set()
    with anyio.fail_after(5):
        while len(handler.told) < 2:
            await asyncio.sleep(0.01)

    # The shim waits for `reply` to return, then calls `reply_not_judged` with
    # `cut_off`. Without that call, the handler would wait forever for the
    # error's body.
    assert handler.told == ["shown the error", "not judged: cut_off"]


@pytest.mark.anyio
async def test_an_error_cut_off_after_the_handover_is_reported_as_cut_off() -> None:
    handler = _SlowOnAnError(weather_rule())
    handler.go_on.set()
    await holding(handler)

    # Envoy's stream ends after part of the error's body has arrived, as it
    # does when the client goes away or the provider's connection is lost
    await _process(
        [
            _from_inspect(),
            pb.ProcessingRequest(
                request_body=pb.HttpBody(body=_BODY, end_of_stream=True)
            ),
            pb.ProcessingRequest(
                response_headers=_headers(
                    {":status": "529", "content-type": "application/json"}
                )
            ),
            pb.ProcessingRequest(
                response_body=pb.HttpBody(body=b'{"type": "err', end_of_stream=False)
            ),
        ],
        handler,
    )

    # the shim calls `reply_not_judged` with `cut_off`, and never `error_body`
    assert handler.told == ["shown the error", "not judged: cut_off"]
    assert handler.error_bodies == []


@pytest.mark.anyio
async def test_a_reply_header_sent_more_than_once_keeps_every_value() -> None:
    handler = RecordingHandler(weather_rule())
    await holding(handler)
    sent = [
        (":status", "529"),
        ("content-type", "application/json"),
        ("warning", '199 - "first"'),
        ("retry-after", "7"),
        ("warning", '199 - "second"'),
    ]

    await _process(
        [
            _from_inspect(),
            pb.ProcessingRequest(
                request_body=pb.HttpBody(body=_BODY, end_of_stream=True)
            ),
            pb.ProcessingRequest(
                response_headers=pb.HttpHeaders(
                    headers=core.HeaderMap(
                        headers=[
                            core.HeaderValue(key=name, raw_value=value.encode())
                            for name, value in sent
                        ]
                    ),
                    end_of_stream=True,
                )
            ),
        ],
        handler,
    )

    # Envoy sends one entry for each value of a repeated header. The shim
    # joins the values in order into one header, as HTTP allows.
    (shown,) = handler.replies
    assert shown.headers == {
        "content-type": "application/json",
        "warning": '199 - "first", 199 - "second"',
        "retry-after": "7",
    }


class _ReplacesEveryReply:
    async def record_log_written(self) -> bool:
        return True

    async def request(self, request: Request) -> Pass:
        return Pass()

    async def reply(self, reply: Reply) -> Replace:
        return Replace(b"{}")


@pytest.mark.anyio
async def test_reply_without_a_body_that_the_sidecar_replaces_is_refused() -> None:
    answers = await _process(
        [
            *_REQUEST,
            pb.ProcessingRequest(
                response_headers=_headers(
                    {":status": "200", "content-type": "application/json"},
                    end_of_stream=True,
                )
            ),
        ],
        _ReplacesEveryReply(),
    )

    assert answers[-1].WhichOneof("response") == "immediate_response"
    assert answers[-1].immediate_response.status.code == 500


# Envoy's stream was failed, as `context.abort` fails it
class _Aborted(Exception):
    def __init__(self, code: grpc.StatusCode, details: str) -> None:
        super().__init__(details)
        self.code = code


class _Aborting(_Context):
    async def abort(self, code: grpc.StatusCode, details: str = "") -> None:
        raise _Aborted(code, details)


@protocol
def cancelled_at(step: type[BeforeGenerate] | type[BeforeToolCall]) -> Protocol:
    """End the judging of each step of one kind as a task that is cancelled ends."""

    async def decide(
        context: Context, step: Any, escalations: Escalations
    ) -> Decision | None:
        raise anyio.get_cancelled_exc_class()

    decide.__annotations__["step"] = step
    return decide


class _CancelledAsDelivered(ReplyStream):
    async def __aiter__(self) -> AsyncIterator[Any]:
        async with self._receive:
            raise anyio.get_cancelled_exc_class()
        yield


# a handler whose reply streams end the task that delivers them as a cancelled
# task ends
class _DeliveryIsCancelled(Handler):
    def reply_stream(self, start: Any, **limits: Any) -> ReplyStream:
        return _CancelledAsDelivered(self, start, **limits)


_WEATHER = _reply(message(weather("Paris")))
_TWICE = _reply(message(weather("Paris"), weather("Tokyo", "toolu_2")))
_OVERLOADED = pb.ProcessingRequest(
    response_headers=_headers({":status": "529", "content-type": "application/json"})
)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("handler", "messages", "answered"),
    [
        (lambda: FailsAt("request"), _REQUEST, 1),
        (lambda: FailsAt("reply_stream"), [*_REQUEST, *_WEATHER], 2),
        # shown a provider's error, and again when told the error was cut off
        (lambda: FailsAt("reply", "reply_not_judged"), [*_REQUEST, _OVERLOADED], 2),
        (lambda: Handler(cancelled_at(BeforeGenerate)), _REQUEST, 1),
        (lambda: Handler(cancelled_at(BeforeToolCall)), [*_REQUEST, *_WEATHER], 3),
        (lambda: Handler(cancelled_at(BeforeToolCall)), [*_REQUEST, *_TWICE], 3),
        (lambda: _DeliveryIsCancelled(weather_rule()), [*_REQUEST, *_WEATHER], 3),
    ],
    ids=[
        "on the request",
        "on the reply",
        "and again as it stops",
        "its judging of the request is cancelled",
        "its judging of the reply is cancelled",
        "its judging of a reply with two calls is cancelled",
        "its delivery of the reply is cancelled",
    ],
)
async def test_exchange_the_shim_fails_on_ends_with_an_error(
    handler: Callable[[], Handler],
    messages: list[pb.ProcessingRequest],
    answered: int,
) -> None:
    answers, code = await _failed(handler(), messages)

    # A stream that ends without an error tells Envoy to go on without the
    # shim, which would send on, unjudged, what the shim failed on. Envoy
    # refuses the client itself when the stream ends with one.
    assert code is grpc.StatusCode.INTERNAL
    # nothing was answered about the part that failed
    kinds = ["request_headers", "request_body", "response_headers"]
    assert [answer.WhichOneof("response") for answer in answers] == kinds[:answered]


async def _failed(
    handler: Handler, messages: list[pb.ProcessingRequest]
) -> tuple[list[pb.ProcessingResponse], grpc.StatusCode]:
    # what the shim answered before it ended the stream with an error, and
    # the error's code
    async def sent() -> AsyncIterator[pb.ProcessingRequest]:
        for each in messages:
            yield each
        # Envoy sends nothing more, and doesn't end its side, while it waits
        await anyio.sleep_forever()

    shim = EnvoyShim(handler, max_body_bytes=1024 * 1024)
    answers: list[pb.ProcessingResponse] = []
    # an exchange that never ends would leave Envoy waiting, as it would the test
    with anyio.fail_after(10), pytest.raises(_Aborted) as failed:
        async for answer in shim.Process(sent(), cast(Any, _Aborting(_ANTHROPIC))):
            answers.append(answer)
    return answers, failed.value.code


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("handler", "replied"),
    [
        (lambda: FailsAt("reply_stream"), _WEATHER),
        (
            lambda: FailsAt("reply"),
            [
                pb.ProcessingRequest(
                    response_headers=_headers(
                        {":status": "200", "content-type": "application/json"},
                        end_of_stream=True,
                    )
                )
            ],
        ),
        # an error whose body is still to come, which isn't cut off
        (lambda: FailsAt("reply"), [_OVERLOADED]),
        (
            lambda: FailsAt("reply_not_judged", once=True),
            _reply(b"\x1f\x8b compressed", **{"content-encoding": "gzip"}),
        ),
    ],
    ids=["streamed", "without a body", "a provider's error", "compressed"],
)
async def test_reply_the_shim_fails_to_hand_over_tells_the_eval_it_wasnt_judged(
    handler: Callable[[], Handler], replied: list[pb.ProcessingRequest]
) -> None:
    held = await holding(handler())
    sent = [
        _from_inspect(),
        pb.ProcessingRequest(request_body=pb.HttpBody(body=_BODY, end_of_stream=True)),
        *replied,
    ]

    await _failed(held, sent)

    # the client is refused by Envoy, and the eval isn't left waiting for a
    # judgment of a reply the handler was never handed: it is cut off, as when
    # Envoy stops waiting, so a call a person approved can be sent again
    assert await _not_judged(held) == ("not_judged", "cut_off")


def _ipv6_loopback() -> bool:
    # some sandboxes and containers have IPv6 turned off
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
    except OSError:
        return False
    return True


@pytest.mark.anyio
@pytest.mark.skipif(not _ipv6_loopback(), reason="IPv6 loopback is unavailable here")
async def test_shim_listens_on_an_ipv6_address_as_the_endpoints_do() -> None:
    # uvicorn takes `::1` bare, and gRPC only in brackets
    server = envoy_server(
        Handler(weather_rule()), host="::1", port=0, max_body_bytes=1024
    )
    await server.stop(None)


@protocol
def fails_once_released(judging: asyncio.Event, release: asyncio.Event) -> Protocol:
    """Fail at the first call, once `release` is set, setting `judging` when asked."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        judging.set()
        await release.wait()
        raise RuntimeError("the rule broke")

    return decide


@pytest.mark.anyio
async def test_judgment_that_fails_after_envoy_stopped_waiting_is_logged_by_the_shim(
    caplog: pytest.LogCaptureFixture,
) -> None:
    judging, release = asyncio.Event(), asyncio.Event()
    shim = EnvoyShim(
        Handler(fails_once_released(judging, release)), max_body_bytes=1024 * 1024
    )
    reported: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _, context: reported.append(context))

    async def sent() -> AsyncIterator[pb.ProcessingRequest]:
        for each in [*_REQUEST, *_reply(message(weather("Paris")))]:
            yield each
        await asyncio.Event().wait()

    async def envoy() -> None:
        async for _ in shim.Process(sent(), cast(Any, _Context(_ANTHROPIC))):
            pass

    waiting = asyncio.ensure_future(envoy())
    await judging.wait()
    waiting.cancel()
    with suppress(asyncio.CancelledError):
        await waiting
    with caplog.at_level(logging.ERROR):
        release.set()
        for _ in range(20):
            await asyncio.sleep(0)
        gc.collect()
    loop.set_exception_handler(None)

    # not left to asyncio, which reports an exception nothing retrieved
    assert reported == []
    # logged as a failure Envoy waited for is
    [logged] = caplog.records
    assert re.fullmatch(
        r"The reply '[0-9a-f]{32}' was not judged after its client had gone\.",
        logged.getMessage(),
    )
    assert logged.exc_info is not None


@protocol
def fails_at(at: str) -> Protocol:
    """Fail at one stage."""

    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        if type(step).__name__ == at:
            raise RuntimeError("the rule broke")
        return Decision.proceed()

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("at", ["BeforeGenerate", "BeforeToolCall"])
async def test_no_text_of_a_call_the_sentinel_fails_on_waits_for_the_garbage_collector(
    at: str, caplog: pytest.LogCaptureFixture
) -> None:
    # pytest keeps what is logged, with the exception
    caplog.set_level(logging.CRITICAL, logger="inspect_sentinel")
    handler = Handler(fails_at(at))

    async def judge(n: int) -> None:
        asked = _asking(f"{n} Is it dry?")
        answered = _reply(message(weather(f"{n} Is it dry?")))
        await _process([*asked, *answered], handler)

    assert await left_to_the_collector(judge, "Is it dry?") == []


_CLASH = """
import sys

from google.protobuf import descriptor_pb2, descriptor_pool


def clash() -> None:
    # another copy of one of Envoy's protos, as xds-protos registers it
    descriptor_pool.Default().AddSerializedFile(
        descriptor_pb2.FileDescriptorProto(
            name="envoy/config/core/v3/socket_option.proto",
            package="envoy.config.core.v3",
            message_type=[descriptor_pb2.DescriptorProto(name="SocketOption")],
        ).SerializeToString()
    )


if sys.argv[1] == "before":
    clash()
# the shim, which is what loads Envoy's protos
from inspect_sentinel.sidecar.envoy import EnvoyShim
if sys.argv[1] == "after":
    clash()
"""


@pytest.mark.parametrize("backend", ["upb", "python"])
@pytest.mark.parametrize("when", ["before", "after"])
def test_envoys_protos_load_beside_another_copy_of_them(
    when: str, backend: str
) -> None:
    # protobuf's default pool is the process's, so each case has one of its
    # own, on protobuf's compiled backend and on its pure-Python one, which
    # builds message classes another way
    loaded = subprocess.run(
        [sys.executable, "-W", "error", "-c", _CLASH, when],
        capture_output=True,
        text=True,
        env=os.environ | {"PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION": backend},
    )

    assert loaded.returncode == 0, loaded.stderr


async def _until_blocked() -> None:
    # every task waits on something, which the shim's tasks do once settled
    for _ in range(50):
        await asyncio.sleep(0)


def _delivering() -> list[asyncio.Task[Any]]:
    return [
        task
        for task in asyncio.all_tasks()
        if "_deliver" in repr(task.get_coro()) and not task.done()
    ]


@pytest.mark.anyio(backends=["asyncio"])
async def test_nothing_is_left_delivering_once_envoy_stops_reading() -> None:
    shim = EnvoyShim(Handler(weather_rule()), max_body_bytes=1024 * 1024)

    async def sent() -> AsyncIterator[pb.ProcessingRequest]:
        for each in [*_REQUEST, *_reply(message(weather("Paris")))]:
            yield each
        await asyncio.Event().wait()

    answers = cast(
        AsyncGenerator[pb.ProcessingResponse],
        shim.Process(sent(), cast(Any, _Context(_ANTHROPIC))),
    )
    # the request's answers, and then nothing more is read: the reply's
    # answers wait to be delivered
    await answers.__anext__()
    await answers.__anext__()
    await _until_blocked()
    await answers.aclose()
    await _until_blocked()

    assert _delivering() == []


@protocol
def holds_requests(judging: anyio.Event, release: anyio.Event) -> Protocol:
    """Let every request go once `release` is set, setting `judging` when asked."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        judging.set()
        await release.wait()
        return None

    return decide


def _ends(handler: Handler, out: io.StringIO) -> list[tuple[str, str | None]]:
    assert handler.flush_record_log(5)
    return [
        (entry["state"], entry.get("reason"))
        for entry in map(json.loads, out.getvalue().splitlines())
        if entry["type"] == "end"
    ]


@pytest.mark.anyio(backends=["asyncio"])
@pytest.mark.parametrize("while_judged", [False, True], ids=["sent_on", "judged"])
async def test_a_request_whose_reply_never_began_is_recorded_as_cut_off(
    while_judged: bool,
) -> None:
    # Envoy goes away before the provider's reply begins: once the request
    # was sent on, or while it was judged, and it was let go after
    judging, release = anyio.Event(), anyio.Event()
    if not while_judged:
        release.set()
    out = io.StringIO()
    handler = await holding(
        Handler(holds_requests(judging, release), record_log=StdoutRecordLog(out))
    )
    shim = EnvoyShim(handler, max_body_bytes=1024 * 1024)

    async def sent() -> AsyncIterator[pb.ProcessingRequest]:
        for each in [_from_inspect(), _REQUEST[1]]:
            yield each
        await asyncio.Event().wait()

    answered: list[pb.ProcessingResponse] = []

    async def envoy() -> None:
        async for answer in shim.Process(sent(), cast(Any, _Context(_ANTHROPIC))):
            answered.append(answer)

    waiting = asyncio.ensure_future(envoy())
    with anyio.fail_after(10):
        await judging.wait()
        while not while_judged and len(answered) < 2:
            await anyio.sleep(0.01)
    await _until_blocked()
    waiting.cancel()
    with suppress(asyncio.CancelledError):
        await waiting
    release.set()
    await _until_blocked()

    assert len(answered) == (1 if while_judged else 2)
    assert await _not_judged(handler) == ("not_judged", "cut_off")
    assert _ends(handler, out) == [("not_judged", "cut_off")]


class _Refuses:
    """A record log destination that takes the log's start and no entry about a call."""

    def write(self, entry: str) -> None:
        if json.loads(entry)["type"] != "start":
            raise RecordLogError("The destination refused the entry.")


@pytest.mark.anyio
async def test_envoy_is_handed_nothing_that_goes_on_once_the_record_log_has_failed() -> (
    None
):
    handler = Handler(
        weather_rule(), record_log=_Refuses(), record_log_fallback="fail_closed"
    )
    shim = EnvoyShim(handler, max_body_bytes=1024 * 1024)

    async def envoys() -> AsyncIterator[pb.ProcessingRequest]:
        for sent in [
            *_REQUEST,
            pb.ProcessingRequest(
                response_headers=_headers(
                    {":status": "200", "content-type": "application/json"}
                )
            ),
            pb.ProcessingRequest(
                response_body=pb.HttpBody(
                    body=message(weather("Oslo")), end_of_stream=True
                )
            ),
        ]:
            yield sent

    handed: list[pb.ProcessingResponse] = []
    with anyio.fail_after(10), pytest.raises(_Aborted) as failed:
        async for answer in shim.Process(envoys(), cast(Any, _Aborting(_ANTHROPIC))):
            handed.append(answer)

    # The request went on while nothing was to be written. The reply's
    # entries were lost, so nothing of its body was handed to Envoy: its
    # stream is failed, and Envoy fails the exchange.
    assert failed.value.code is grpc.StatusCode.UNAVAILABLE
    assert "record log" in str(failed.value)
    assert not any(answer.HasField("response_body") for answer in handed)
    assert handler.record_log_failed


@pytest.mark.anyio
async def test_envoy_is_handed_a_refusal_whatever_became_of_the_record_log() -> None:
    handler = Handler(
        weather_rule("terminate", "Oslo"),
        record_log=_Refuses(),
        record_log_fallback="fail_closed",
    )

    request_answered, headers_answered = anyio.Event(), anyio.Event()

    async def envoys() -> AsyncIterator[pb.ProcessingRequest]:
        # Envoy, which sends each part once the one before it is answered: so
        # the request is passed on, and the reply's headers too, before the
        # reply's entries are lost. An answer still waiting to leave then
        # would find the log failed, and fail the stream instead.
        for sent in _REQUEST:
            yield sent
        await request_answered.wait()
        yield pb.ProcessingRequest(
            response_headers=_headers(
                {":status": "200", "content-type": "application/json"}
            )
        )
        await headers_answered.wait()
        yield pb.ProcessingRequest(
            response_body=pb.HttpBody(body=message(weather("Oslo")), end_of_stream=True)
        )

    shim = EnvoyShim(handler, max_body_bytes=1024 * 1024)
    answers: list[pb.ProcessingResponse] = []
    with anyio.fail_after(10):
        async for answer in shim.Process(envoys(), cast(Any, _Context(_ANTHROPIC))):
            answers.append(answer)
            if answer.HasField("request_body"):
                request_answered.set()
            if answer.HasField("response_headers"):
                headers_answered.set()

    assert answers[-1].immediate_response.status.code == 400
    assert handler.flush_record_log(5) and handler.record_log_failed
