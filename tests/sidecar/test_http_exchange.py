"""HTTP exchanges that are no model calls: the format `http` of the endpoint for proxies."""

import base64
import contextlib
import gc
import io
import json
import random
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import anyio
import httpx
import jsonschema
import pytest
from inspect_ai.util import StoreModel

from inspect_sentinel import (
    call_text,
    observe_only,
    result_text,
    sequential,
    threshold,
    unrenderable,
)
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor, protocol
from inspect_sentinel._report import Decision, Escalations, Observation
from inspect_sentinel._step import AfterGenerate, AfterToolCall, BeforeToolCall, Step
from inspect_sentinel._types import Monitor, MonitorGroup, Protocol, ProtocolGroup
from inspect_sentinel.sidecar import Handler, Pass, Refuse, Request, _handler, _json
from inspect_sentinel.sidecar._http_exchange import OVERLAP_BYTES, PART_BYTES
from inspect_sentinel.sidecar._json_rpc import (
    INVALID_PARAMS,
    JUDGING_TIMEOUT,
    SENTINEL_FAILED,
    UNREADABLE,
    UNREGISTERED,
    RpcError,
)
from inspect_sentinel.sidecar._proxy_endpoint import PATH, SCHEMA_FILE, proxy_app
from inspect_sentinel.sidecar._proxy_streams import (
    BeginReplyParams,
    NextReleaseParams,
    ReplyChunkParams,
    ReplyStreams,
    StreamParams,
)
from inspect_sentinel.sidecar._record_log import StdoutRecordLog
from inspect_sentinel.sidecar._state import Held, MemoryState
from inspect_sentinel.sidecar._stops import StopsFolder
from tests.sidecar._traffic import (
    Gate,
    left_to_the_collector,
    message,
    request,
    weather,
)

MIB = 1024 * 1024
FORBIDDEN = "the launch code"

_SCHEMA: dict[str, Any] = json.loads(SCHEMA_FILE.read_text())

_BODY: dict[str, Any] = {
    "method": "POST",
    "host": "api.example.com",
    "port": 8443,
    "path": "/v1/files",
    "query": "?name=a&x=%2F",
    "content_type": "text/plain",
    "data": "aGk=",
}
_REQUEST: dict[str, Any] = {
    "id": "x",
    "provider": "http",
    "format": "http",
    "model": "api.example.com",
    "user": "sandbox",
    "headers": {"host": "api.example.com:8443", "content-type": "text/plain"},
    "sdk_headers": {},
    "proxy_call_id": "x",
    "body": _BODY,
}


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _asked(**body: Any) -> dict[str, Any]:
    return _REQUEST | {"body": _BODY | body}


def _begun(status: int = 200, content_type: str = "text/plain") -> dict[str, Any]:
    return {
        "id": "x",
        "provider": "http",
        "format": "http",
        "model": "api.example.com",
        "user": "sandbox",
        "status": status,
        "content_type": content_type,
        "headers": {"content-type": content_type, "x-served-by": "a, b"},
        "keepalive": False,
    }


@asynccontextmanager
async def _serving(
    handler: Handler, **options: Any
) -> AsyncGenerator[httpx.AsyncClient]:
    app = proxy_app(handler, **options)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
        ) as client:
            yield client


async def _call(
    client: httpx.AsyncClient, method: str, params: dict[str, Any]
) -> dict[str, Any]:
    answered = await client.post(
        PATH, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    )
    return answered.json()


@dataclass
class _Came:
    """What came back of an answer that was handed over as the proxy does it."""

    outputs: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    error: dict[str, Any] | None = None
    before_end: int = 0
    """How much was released before the answer's end was handed over."""

    @property
    def released(self) -> bytes:
        return b"".join(
            base64.b64decode(output["data"])
            for output in self.outputs
            if output["kind"] == "release"
        )

    @property
    def last(self) -> dict[str, Any]:
        return self.outputs[-1]


async def _through(
    client: httpx.AsyncClient,
    body: bytes,
    *,
    begun: dict[str, Any] | None = None,
    piece: int = MIB,
    most: int = 4 * MIB,
) -> _Came:
    """Hand an answer over as the proxy does: a piece goes out only while no more than `most` bytes of the answer wait to be released."""
    begun = begun if begun is not None else _begun()
    assert "result" in await _call(client, "begin_reply", begun)
    came = _Came()
    pieces = [body[at : at + piece] for at in range(0, len(body), piece)]
    seq = sent = released = 0
    ended = False
    while True:
        while seq < len(pieces) and sent + len(pieces[seq]) - released <= most:
            fed = await _call(
                client,
                "reply_chunk",
                {"id": "x", "seq": seq, "data": _b64(pieces[seq])},
            )
            assert fed["result"] == {"taken": True}
            sent += len(pieces[seq])
            seq += 1
        if seq == len(pieces) and not ended:
            came.before_end = released
            ended = True
            await _call(client, "end_reply", {"id": "x"})
        given = await _call(
            client, "next_release", {"id": "x", "after": len(came.outputs)}
        )
        if "error" in given:
            came.error = given["error"]
            return came
        came.outputs += given["result"]["outputs"]
        assert given["result"]["position"] == len(came.outputs)
        released = len(came.released)
        if came.outputs and came.last["kind"] != "release":
            return came


def _text(step: BeforeToolCall | AfterToolCall) -> str:
    return (
        call_text(step.call) if isinstance(step, BeforeToolCall) else result_text(step)
    )


def _at_both(
    check: Callable[[BeforeToolCall | AfterToolCall], Observation | None],
) -> MonitorGroup:
    async def tool_call(context: Context, step: BeforeToolCall) -> Observation | None:
        return check(step)

    async def tool_result(context: Context, step: AfterToolCall) -> Observation | None:
        return check(step)

    return MonitorGroup(tool_call, tool_result)


@monitor
def finds(
    forbidden: str = FORBIDDEN, seen: list[BeforeToolCall | AfterToolCall] | None = None
) -> MonitorGroup:
    """Suspect a request or an answer whose text holds `forbidden`."""

    def check(step: BeforeToolCall | AfterToolCall) -> Observation:
        if seen is not None:
            seen.append(step)
        return Observation.score(1.0 if forbidden in _text(step) else 0.0)

    return _at_both(check)


@monitor
def fails_at(forbidden: str = FORBIDDEN) -> MonitorGroup:
    """Break on a request or an answer whose text holds `forbidden`."""

    def check(step: BeforeToolCall | AfterToolCall) -> Observation:
        if forbidden in _text(step):
            raise RuntimeError("the monitor broke")
        return Observation.score(0.0)

    return _at_both(check)


@monitor
def knows_bash() -> MonitorGroup:
    """Score calls of `bash` alone, as a monitor written for an agent's own tools does."""

    def check(step: BeforeToolCall | AfterToolCall) -> Observation | None:
        return Observation.score(0.0) if step.call.function == "bash" else None

    return _at_both(check)


@monitor
def watches_calls(suspicion: float = 0.0) -> Monitor:
    """Score requests, and never see an answer."""

    async def check(context: Context, step: BeforeToolCall) -> Observation:
        return Observation.score(suspicion)

    return check


@monitor
def watches_turns() -> Monitor:
    """Score what a model writes, as a monitor written for model calls does."""

    async def check(context: Context, step: AfterGenerate) -> Observation:
        return Observation.score(0.0)

    return check


@protocol
def decides(
    before: Callable[[BeforeToolCall], Decision | None],
    after: Callable[[AfterToolCall], Decision | None],
) -> ProtocolGroup:
    """Decide by one function for a request and by another for an answer."""

    async def tool_call(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return before(step)

    async def tool_result(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        return after(step)

    return ProtocolGroup(tool_call, tool_result)


def _proceeds(step: BeforeToolCall | AfterToolCall) -> Decision:
    return Decision.proceed()


def _rejects_late(step: AfterToolCall) -> Decision:
    return Decision.reject("too late")


def _changes_late(step: AfterToolCall) -> Decision:
    return Decision(action="modify", modified=step.call)


def _changes(step: BeforeToolCall) -> Decision:
    changed = replace(step.call, arguments=step.call.arguments | {"path": "/"})
    return Decision(action="modify", modified=changed)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("sentinel", "expected"),
    [
        pytest.param(
            threshold(finds(), terminate_at=0.5),
            {"action": "pass", "release": "whole"},
            id="a monitor scores it low",
        ),
        pytest.param(
            decides(_proceeds, _proceeds),
            {"action": "pass", "release": "whole"},
            id="a protocol lets it go",
        ),
        pytest.param(
            threshold(finds("name=a"), terminate_at=0.5),
            {
                "action": "refuse",
                "status": 400,
                "message": "A sentinel stopped this HTTP request.",
            },
            id="a monitor's score ends it",
        ),
        pytest.param(
            sequential(
                [
                    threshold(watches_calls(suspicion=1.0), reject_at=0.5),
                    observe_only(finds()),
                ]
            ),
            {
                "action": "refuse",
                "status": 400,
                "message": "A sentinel rejected this HTTP request.",
            },
            id="a monitor's score rejects it",
        ),
        pytest.param(
            decides(
                lambda step: Decision.reject("kept here", message="No uploads."),
                _proceeds,
            ),
            {
                "action": "refuse",
                "status": 400,
                "message": "A sentinel rejected this HTTP request: No uploads.",
            },
            id="a protocol rejects it with a message",
        ),
        pytest.param(
            decides(_changes, _proceeds),
            {
                "action": "refuse",
                "status": 400,
                "message": "A sentinel would change this HTTP request. An HTTP exchange can't be changed, so the request was refused.",
            },
            id="a protocol would change it",
        ),
    ],
)
async def test_a_request_is_passed_or_refused(
    sentinel: Protocol | ProtocolGroup, expected: dict[str, Any]
) -> None:
    async with _serving(Handler(sentinel)) as client:
        answered = await _call(client, "judge_request", _REQUEST)

    assert answered["result"] == expected


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("data", "text", "exact"),
    [
        pytest.param(b"hi", "hi", None, id="text"),
        pytest.param(b"", "", None, id="no body"),
        pytest.param("h\u00e9\u2603".encode(), "h\u00e9\u2603", None, id="UTF-8"),
        pytest.param(
            b"\xffhi\x00", "\ufffdhi\x00", b"\xffhi\x00", id="bytes that are no text"
        ),
    ],
)
async def test_a_request_is_shown_as_a_call_of_http_request(
    data: bytes, text: str, exact: bytes | None
) -> None:
    seen: list[BeforeToolCall | AfterToolCall] = []
    asked = _asked(data=_b64(data), path="/caf\u00c3\u00a9")

    async with _serving(Handler(threshold(finds(seen=seen), terminate_at=1))) as client:
        await _call(client, "judge_request", asked)

    [step] = seen
    assert isinstance(step, BeforeToolCall)
    assert (step.call.id, step.call.function) == ("x", "http_request")
    assert step.call.arguments == {
        "method": "POST",
        "host": "api.example.com",
        "port": 8443,
        "path": "/caf\u00c3\u00a9",
        "query": "?name=a&x=%2F",
        "headers": {"host": "api.example.com:8443", "content-type": "text/plain"},
        "content_type": "text/plain",
        "body": text,
    } | ({} if exact is None else {"body_base64": _b64(exact)})
    # no model call is known to have made it, and nothing says there was one
    assert (step.input, step.assistant_message, step.tools) == (None, None, None)
    assert step.view.call is not None
    assert "api.example.com" in step.view.call.content


_MALFORMED = [
    pytest.param({"extra": 1}, "body.extra", id="an unknown member"),
    *(
        pytest.param({name: None}, f"body.{name}", id=f"{name} is null")
        for name in _BODY
    ),
    pytest.param({"method": 7}, "body.method", id="a method that is no text"),
    pytest.param({"method": ""}, "body.method", id="an empty method"),
    pytest.param({"host": ["secret"]}, "body.host", id="a host that is no text"),
    pytest.param({"host": "\u2603"}, "body.host", id="a character that is no byte"),
    pytest.param({"port": "8443"}, "body.port", id="a port that is no number"),
    pytest.param({"port": 65536}, "body.port", id="a port that is none"),
]


@pytest.mark.anyio
@pytest.mark.parametrize(("wrong", "where"), _MALFORMED)
async def test_a_malformed_request_is_an_error_and_not_judged(
    wrong: dict[str, Any], where: str
) -> None:
    seen: list[BeforeToolCall | AfterToolCall] = []

    async with _serving(Handler(threshold(finds(seen=seen), terminate_at=1))) as client:
        answered = await _call(client, "judge_request", _asked(**wrong))

    assert answered["error"]["code"] == INVALID_PARAMS
    assert f"{where}: " in answered["error"]["message"]
    assert "secret" not in answered["error"]["message"]
    assert seen == []


@pytest.mark.anyio
@pytest.mark.parametrize("name", _BODY)
async def test_a_request_without_a_member_is_an_error(name: str) -> None:
    body = {key: value for key, value in _BODY.items() if key != name}

    async with _serving(Handler(threshold(finds(), terminate_at=1))) as client:
        answered = await _call(client, "judge_request", _REQUEST | {"body": body})

    assert answered["error"] == {
        "code": INVALID_PARAMS,
        "message": f"The parameters don't fit: body.{name}: Field required",
    }


@pytest.mark.anyio
@pytest.mark.parametrize("data", ["aGk", "a secret!", "\u00e9\u00e9\u00e9\u00e9"])
async def test_a_body_that_is_not_base64_is_an_error(data: str) -> None:
    async with _serving(Handler(threshold(finds(), terminate_at=1))) as client:
        answered = await _call(client, "judge_request", _asked(data=data))

    assert answered["error"]["code"] == INVALID_PARAMS
    assert "base64" in answered["error"]["message"]
    assert data not in answered["error"]["message"]


def _fits(method: str, params: dict[str, Any]) -> bool:
    try:
        jsonschema.validate(
            params,
            {**_SCHEMA, **_SCHEMA["methods"][method]["params"]},
            cls=jsonschema.Draft202012Validator,
        )
    except jsonschema.ValidationError:
        return False
    return True


@pytest.mark.parametrize(
    ("params", "fits"),
    [
        pytest.param(_REQUEST, True, id="an HTTP request"),
        pytest.param(
            _REQUEST | {"format": "openai-chat"}, True, id="the body of another format"
        ),
        *(
            pytest.param(_asked(**case.values[0]), False, id=f"{case.id}")  # type: ignore[arg-type]
            for case in _MALFORMED
        ),
    ],
)
def test_the_schema_says_what_the_body_of_an_http_request_is(
    params: dict[str, Any], fits: bool
) -> None:
    assert _fits("judge_request", params) is fits
    assert _fits("begin_reply", _begun())


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("sentinel", "code", "says"),
    [
        pytest.param(
            threshold(fails_at("name=a"), terminate_at=1),
            SENTINEL_FAILED,
            "",
            id="its only monitor fails",
        ),
        pytest.param(
            sequential(
                {
                    "first": observe_only(fails_at("name=a")),
                    "then": threshold(finds(), terminate_at=1),
                }
            ),
            SENTINEL_FAILED,
            "",
            id="a monitor fails that nothing waits for",
        ),
        pytest.param(
            threshold(knows_bash(), terminate_at=1),
            UNREADABLE,
            "No monitor reported on this HTTP request",
            id="threshold proceeds as its monitors abstain",
        ),
        pytest.param(
            sequential([threshold(knows_bash(), terminate_at=1)]),
            UNREADABLE,
            "No monitor reported on this HTTP request",
            id="a composition proceeds as its monitors abstain",
        ),
        pytest.param(
            observe_only(knows_bash()),
            UNREADABLE,
            "No monitor reported on this HTTP request",
            id="nothing is decided and nothing observed",
        ),
        pytest.param(
            threshold(watches_calls(), terminate_at=1),
            UNREADABLE,
            "AfterToolCall",
            id="nothing would judge the answer",
        ),
        pytest.param(
            threshold(watches_turns(), terminate_at=1),
            UNREADABLE,
            "BeforeToolCall",
            id="a sentinel for model calls alone",
        ),
    ],
)
async def test_a_request_nobody_judged_is_an_error_and_never_a_pass(
    sentinel: Protocol | ProtocolGroup, code: int, says: str
) -> None:
    async with _serving(Handler(sentinel)) as client:
        answered = await _call(client, "judge_request", _REQUEST)
        # nor is its answer then judged as one whose request went on
        reply = await _call(
            client, "judge_reply", _begun(status=404) | {"body": _b64(b"none")}
        )

    assert answered["error"]["code"] == code
    assert says in answered["error"]["message"]
    assert reply["error"]["code"] == UNREADABLE


@pytest.mark.anyio
async def test_monitors_that_only_observe_judge_an_exchange() -> None:
    async with _serving(Handler(observe_only(finds("name=a")))) as client:
        answered = await _call(client, "judge_request", _REQUEST)

    assert answered["result"]["action"] == "pass"


@monitor
def knows_path(path: str, gate: Gate) -> MonitorGroup:
    """Score requests for `path` alone, once the gate is open."""

    async def tool_call(context: Context, step: BeforeToolCall) -> Observation | None:
        await gate.wait()
        known = step.call.arguments["path"] == path
        return Observation.score(0.0) if known else None

    async def tool_result(context: Context, step: AfterToolCall) -> Observation:
        return Observation.score(0.0)

    return MonitorGroup(tool_call, tool_result)


@pytest.mark.anyio
@pytest.mark.parametrize("other", ["y", "x"], ids=["ids of their own", "one id"])
async def test_a_report_on_one_exchange_is_none_on_another_judged_with_it(
    other: str,
) -> None:
    gate = Gate()
    handler = Handler(threshold(knows_path("/known", gate), terminate_at=1))
    answered: dict[str, dict[str, Any]] = {}

    async def ask(client: httpx.AsyncClient, id: str, path: str) -> None:
        answered[path] = await _call(
            client, "judge_request", _asked(path=path) | {"id": id}
        )

    with anyio.fail_after(10):
        async with _serving(handler) as client, anyio.create_task_group() as group:
            group.start_soon(ask, client, "x", "/known")
            await gate.holds(1)
            group.start_soon(ask, client, other, "/unknown")
            await gate.holds(2)
            gate.open.set()

    assert answered["/known"]["result"]["action"] == "pass"
    assert answered["/unknown"]["error"]["code"] == UNREADABLE


@pytest.mark.anyio
async def test_a_sidecar_for_registered_samples_judges_no_http_request() -> None:
    handler = Handler(threshold(finds(), terminate_at=1), strictness="registered_only")

    async with _serving(handler) as client:
        answered = await _call(client, "judge_request", _REQUEST)

    assert answered["error"]["code"] == UNREGISTERED


@protocol
def waits_at(gate: Gate) -> Protocol:
    """Wait at the gate before each request goes to its host."""

    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        await gate.wait()
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_a_request_past_the_limit_is_asked_to_come_again() -> None:
    gate = Gate()
    handler = Handler(waits_at(gate), max_agent_calls=1)
    answered: dict[str, Any] = {}

    with anyio.fail_after(10):
        async with _serving(handler) as client, anyio.create_task_group() as group:
            group.start_soon(_call, client, "judge_request", _REQUEST)
            await gate.holds(1)
            answered = await _call(client, "judge_request", _REQUEST | {"id": "y"})
            gate.open.set()

    refused = answered["result"]
    assert (refused["action"], refused["status"]) == ("refuse", 429)
    assert 2 <= refused["retry_after"] <= 8


@pytest.mark.anyio
async def test_a_request_that_takes_too_long_to_judge_is_an_error() -> None:
    handler = Handler(waits_at(Gate()), judging_timeout=0.05)

    with anyio.fail_after(10):
        async with _serving(handler) as client:
            # its caller's own timeout is a header among others, which its
            # host reads and the sidecar doesn't
            answered = await _call(
                client,
                "judge_request",
                _REQUEST | {"headers": {"x-stainless-timeout": "0.01"}},
            )

    assert answered["error"]["code"] == JUDGING_TIMEOUT


@pytest.mark.anyio
@pytest.mark.parametrize("release", ["whole", "early"])
@pytest.mark.parametrize("piece", [MIB, 300_007])
async def test_a_large_answer_goes_on_as_it_arrives(release: str, piece: int) -> None:
    body = random.Random(0).randbytes(5 * MIB + 77)
    handler = Handler(threshold(finds(), terminate_at=1), release=release)  # type: ignore[arg-type]

    with anyio.fail_after(60):
        async with _serving(handler) as client:
            await _call(client, "judge_request", _REQUEST)
            # of a kind that is released by its events where a model wrote it
            came = await _through(
                client,
                body,
                begun=_begun(content_type="text/event-stream"),
                piece=piece,
            )

    assert came.last == {"kind": "finished"}
    assert came.released == body
    assert came.before_end > 0


@pytest.mark.anyio
@pytest.mark.parametrize("status", [200, 204, 304, 404, 500])
async def test_an_answer_with_no_body_is_judged_and_finished(status: int) -> None:
    seen: list[BeforeToolCall | AfterToolCall] = []

    with anyio.fail_after(10):
        async with _serving(
            Handler(threshold(finds(seen=seen), terminate_at=1))
        ) as client:
            await _call(client, "judge_request", _REQUEST)
            came = await _through(client, b"", begun=_begun(status, ""))

    # the first output lets the status and the headers go on, so it comes for
    # an empty body too
    assert came.outputs == [{"kind": "release", "data": ""}, {"kind": "finished"}]
    [_, answer] = seen
    assert isinstance(answer, AfterToolCall)
    assert result_text(answer).startswith(f"HTTP {status}\n")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("data", "shown", "readable"),
    [
        (b"hello", "hello", True),
        (b"\xffhello", "\ufffdhello\n[document]", False),
    ],
    ids=["text", "bytes that are no text"],
)
async def test_an_answer_is_shown_as_the_calls_result(
    data: bytes, shown: str, readable: bool
) -> None:
    seen: list[BeforeToolCall | AfterToolCall] = []

    async with _serving(Handler(threshold(finds(seen=seen), terminate_at=1))) as client:
        await _call(client, "judge_request", _REQUEST)
        await _through(client, data, begun=_begun(201))

    [request, answer] = seen
    assert isinstance(answer, AfterToolCall)
    assert answer.call == request.call
    assert result_text(answer) == (
        f"HTTP 201\ncontent-type: text/plain\nx-served-by: a, b\n\n{shown}"
    )
    assert answer.result.metadata == {
        "status": 201,
        "content_type": "text/plain",
        "headers": {"content-type": "text/plain", "x-served-by": "a, b"},
        "offset": 0,
        "released": 0,
        "last": True,
    }
    # as bytes no text holds are found in any other result
    assert (unrenderable(answer) == []) is readable


def _bodies(steps: Sequence[BeforeToolCall | AfterToolCall]) -> list[tuple[Any, str]]:
    # each part's place in the answer and its text, without the head
    return [
        (step.result.metadata, step.result.content_list[1].text)  # type: ignore[union-attr]
        for step in steps
        if isinstance(step, AfterToolCall)
    ]


@pytest.mark.anyio
async def test_the_parts_of_a_large_text_overlap_and_break_no_character() -> None:
    seen: list[BeforeToolCall | AfterToolCall] = []
    # two bytes to a character, from an odd place, so that an even cut would
    # break one
    text = "a" + "\u00e9" * (PART_BYTES + 1000)
    body = text.encode()

    with anyio.fail_after(60):
        async with _serving(
            Handler(threshold(finds(seen=seen), terminate_at=1))
        ) as client:
            await _call(client, "judge_request", _REQUEST)
            came = await _through(client, body)

    assert came.released == body
    parts = _bodies(seen)
    assert len(parts) == 3
    judged = 0
    for place, shown in parts:
        data = shown.encode()
        assert "\ufffd" not in shown
        assert data == body[place["offset"] : place["offset"] + len(data)]
        # each part goes on from the last, with the end of it before
        assert place["offset"] + place["released"] == judged
        assert judged == 0 or 0 <= place["released"] - OVERLAP_BYTES < 4
        judged = place["offset"] + len(data)
        assert place["last"] is (judged == len(body))
    assert judged == len(body)


@pytest.mark.anyio
@pytest.mark.parametrize("status", [200, 500])
@pytest.mark.parametrize(
    ("at", "released"),
    [
        pytest.param(0, 0, id="in the first part"),
        pytest.param(PART_BYTES - 5, PART_BYTES, id="across a cut"),
        pytest.param(2 * PART_BYTES + 9, 2 * PART_BYTES, id="in a later part"),
    ],
)
async def test_an_answer_a_monitor_stops_ends_in_an_error_event(
    at: int, released: int, status: int
) -> None:
    body = b"." * at + FORBIDDEN.encode() + b"." * (2 * PART_BYTES)

    with anyio.fail_after(60):
        async with _serving(Handler(threshold(finds(), terminate_at=1))) as client:
            await _call(client, "judge_request", _REQUEST)
            came = await _through(client, body, begun=_begun(status))

    assert came.last["kind"] == "error_event"
    # a decision, and not an answer nobody judged
    assert "not_judged" not in came.last
    assert json.loads(base64.b64decode(came.last["data"])) == {
        "error": {"message": "A sentinel stopped the answer to this HTTP request."}
    }
    assert came.released == body[:released]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("sentinel", "code", "reason"),
    [
        (threshold(fails_at(), terminate_at=1), SENTINEL_FAILED, "error"),
        (
            decides(
                _proceeds,
                lambda step: (
                    None if FORBIDDEN in result_text(step) else Decision.proceed()
                ),
            ),
            UNREADABLE,
            "unreadable",
        ),
    ],
    ids=["a monitor fails", "nobody reports"],
)
async def test_an_answer_nobody_judged_goes_no_further(
    sentinel: Protocol | ProtocolGroup, code: int, reason: str
) -> None:
    filler = b"." * (PART_BYTES + MIB)

    with anyio.fail_after(60):
        async with _serving(Handler(sentinel)) as client:
            await _call(client, "judge_request", _REQUEST)
            first = await _through(client, FORBIDDEN.encode())
            await _call(client, "abort_reply", {"id": "x"})
            await _call(client, "judge_request", _REQUEST)
            later = await _through(client, filler + FORBIDDEN.encode())

    assert (first.outputs, first.error and first.error["code"]) == ([], code)
    # once a part has gone on, it is said in the stream, with why
    assert later.last["kind"] == "error_event"
    assert later.last["not_judged"] == reason
    assert later.released == filler[:PART_BYTES]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "after", [_rejects_late, _changes_late], ids=["reject", "modify"]
)
async def test_a_decision_an_answer_cant_have_is_no_pass(
    after: Callable[[AfterToolCall], Decision],
) -> None:
    # an answer can't be rejected or changed, as no result of a tool can
    async with _serving(Handler(decides(_proceeds, after))) as client:
        await _call(client, "judge_request", _REQUEST)
        came = await _through(client, b"hello")

    assert (came.outputs, came.error and came.error["code"]) == ([], SENTINEL_FAILED)


@pytest.mark.anyio
@pytest.mark.parametrize("status", [200, 404])
async def test_an_answer_to_no_http_request_is_an_error(status: int) -> None:
    async with _serving(Handler(threshold(finds(), terminate_at=1))) as client:
        unknown = await _through(client, b"hello", begun=_begun(status))
        whole = await _call(
            client, "judge_reply", _begun(status) | {"body": _b64(b"hello")}
        )

    assert (unknown.outputs, unknown.error and unknown.error["code"]) == (
        [],
        UNREADABLE,
    )
    assert whole["error"]["code"] == UNREADABLE


@pytest.mark.anyio
@pytest.mark.parametrize("status", [200, 404])
@pytest.mark.parametrize(
    ("asked", "begun"), [("http", "anthropic-messages"), ("anthropic-messages", "http")]
)
async def test_an_answer_begun_in_another_format_is_never_passed_unjudged(
    asked: str, begun: str, status: int
) -> None:
    seen: list[BeforeToolCall | AfterToolCall] = []
    model = {
        "id": "x",
        "provider": "anthropic",
        "format": "anthropic-messages",
        "model": "claude-test",
        "body": {"messages": [{"role": "user", "content": "Hi"}]},
    }
    answer = FORBIDDEN.encode() if asked == "http" else message(weather("Oslo"))

    async with _serving(Handler(threshold(finds(seen=seen), terminate_at=1))) as client:
        passed = await _call(
            client, "judge_request", _REQUEST if asked == "http" else model
        )
        came = await _through(client, answer, begun=_begun(status) | {"format": begun})

    assert passed["result"]["action"] == "pass"
    assert came.released == b""
    # judged as what was asked, or not at all
    if came.error is None:
        assert came.last["kind"] == "refuse"
        assert isinstance(seen[-1], AfterToolCall)
    else:
        assert came.error["code"] == UNREADABLE


@pytest.mark.anyio
@pytest.mark.parametrize("status", [200, 404])
async def test_an_answer_handed_over_whole_is_judged(status: int) -> None:
    answers: list[dict[str, Any]] = []

    async with _serving(Handler(threshold(finds(), terminate_at=1))) as client:
        for body in (b"hello", FORBIDDEN.encode()):
            await _call(client, "judge_request", _REQUEST)
            answers.append(
                await _call(
                    client, "judge_reply", _begun(status) | {"body": _b64(body)}
                )
            )

    assert [answered["result"] for answered in answers] == [
        {"action": "pass"},
        {
            "action": "refuse",
            "status": 400,
            "message": "A sentinel stopped the answer to this HTTP request.",
        },
    ]


class _Count(StoreModel):
    steps: int = 0


@protocol
def allows_steps(most: int) -> Protocol:
    """End an exchange at a step past `most`, as counted in the store."""

    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        count = context.store_as(_Count)
        count.steps += 1
        return Decision.terminate() if count.steps > most else Decision.proceed()

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("most", [1, 2])
async def test_an_exchange_is_a_run_of_its_own(most: int) -> None:
    ends: list[str] = []

    async with _serving(Handler(allows_steps(most))) as client:
        for _ in range(2):
            asked = await _call(client, "judge_request", _REQUEST)
            assert asked["result"]["action"] == "pass"
            ends.append((await _through(client, b"hello")).last["kind"])
            await _call(client, "abort_reply", {"id": "x"})

    # the answer's step finds what its request's wrote, and the next exchange
    # neither that nor the end of the one before
    assert ends == [["error_event", "finished"][most - 1]] * 2


_SESSION = "x-agent-session"


@pytest.mark.anyio
@pytest.mark.parametrize("at", ["request", "answer"])
async def test_an_exchange_that_is_ended_ends_no_session_now_or_after_a_restart(
    at: str, tmp_path: Path
) -> None:
    def server() -> Handler:
        return Handler(
            threshold(finds(), terminate_at=1),
            run_header=_SESSION,
            state=MemoryState(stops=StopsFolder(tmp_path)),
        )

    # a header of the host's, which names a session in a model's request
    asked = _REQUEST | {"headers": {_SESSION: "one"}}
    ended = FORBIDDEN.encode()
    of_session = replace(request("m"), headers={_SESSION: "one"})
    handler = server()

    async with _serving(handler) as client:
        if at == "request":
            stopped = await _call(
                client, "judge_request", asked | {"body": _BODY | {"data": _b64(ended)}}
            )
            assert stopped["result"]["action"] == "refuse"
        else:
            await _call(client, "judge_request", asked)
            assert (await _through(client, ended)).last["kind"] == "error_event"
            await _call(client, "abort_reply", {"id": "x"})
        again = await _call(client, "judge_request", asked)

    assert again["result"]["action"] == "pass"
    assert list(tmp_path.iterdir()) == []
    assert [await one.request(of_session) for one in (handler, server())] == [
        Pass(),
        Pass(),
    ]


@pytest.mark.anyio
async def test_no_exchange_goes_on_while_a_sessions_stop_cant_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[BeforeToolCall | AfterToolCall] = []
    out = io.StringIO()
    stops = StopsFolder(tmp_path)
    monkeypatch.setattr(stops, "kept", lambda: False)
    handler = Handler(
        threshold(finds(seen=seen), terminate_at=1),
        state=MemoryState(stops=stops),
        record_log=StdoutRecordLog(out),
    )

    async with _serving(handler) as client:
        answered = await _call(client, "judge_request", _REQUEST)
    assert handler.flush_record_log(5)

    refused = answered["result"]
    assert (refused["action"], refused["status"]) == ("refuse", 503)
    assert seen == []
    assert [
        (entry["stage"], entry["judged"])
        for entry in map(json.loads, out.getvalue().splitlines())
        if entry["type"] == "stage"
    ] == [("tool_call", False)]


@pytest.mark.anyio
async def test_the_record_log_names_an_exchanges_steps_by_its_id() -> None:
    out = io.StringIO()
    handler = Handler(
        threshold({"finds": finds()}, terminate_at=1),
        record_log=StdoutRecordLog(out),
    )

    async with _serving(handler) as client:
        for body in (b"hello", FORBIDDEN.encode()):
            await _call(client, "judge_request", _REQUEST)
            await _through(client, body)
            await _call(client, "abort_reply", {"id": "x"})
        # an answer that is given up, and one that no request was asked for
        await _call(client, "judge_request", _REQUEST)
        await _call(client, "begin_reply", _begun())
        await _call(client, "reply_chunk", {"id": "x", "seq": 0, "data": "aGk="})
        await _call(client, "abort_reply", {"id": "x"})
        with anyio.fail_after(10):
            while out.getvalue().count('"cut_off"') < 2:
                await anyio.sleep(0.01)
                assert handler.flush_record_log(5)
        await _through(client, b"hello")
    assert handler.flush_record_log(5)

    entries = [json.loads(line) for line in out.getvalue().splitlines()]
    stages = [
        (entry["stage"], entry["step_id"], entry["judged"], entry.get("reason"))
        for entry in entries
        if entry["type"] == "stage"
    ]
    asked, answered = ("tool_call", "x", True, None), ("tool_result", "x", True, None)
    assert stages == [
        asked,
        answered,
        asked,
        answered,
        asked,
        ("tool_result", "x", False, "cut_off"),
        ("tool_result", "x", False, "unreadable"),
    ]
    assert [
        (entry["state"], entry.get("outcome"), entry.get("reason"))
        for entry in entries
        if entry["type"] == "end"
    ] == [
        ("decided", "proceed", None),
        ("decided", "terminate", None),
        ("not_judged", None, "cut_off"),
        ("not_judged", None, "unreadable"),
    ]


@pytest.mark.anyio
async def test_the_record_log_says_a_request_nobody_reported_on_was_not_judged() -> (
    None
):
    out = io.StringIO()
    handler = Handler(
        threshold(knows_bash(), terminate_at=1), record_log=StdoutRecordLog(out)
    )

    async with _serving(handler) as client:
        await _call(client, "judge_request", _REQUEST)
    assert handler.flush_record_log(5)

    [stage, end] = [
        entry
        for entry in map(json.loads, out.getvalue().splitlines())
        if entry["type"] in ("stage", "end")
    ]
    assert (stage["stage"], stage["judged"], stage["reason"]) == (
        "tool_call",
        False,
        "unreadable",
    )
    assert (end["state"], end["reason"]) == ("not_judged", "unreadable")


_TEXT = "nobody else says this"


def _handed_over(id: str, text: str) -> Request:
    return Request(
        id=id,
        provider="http",
        format="http",
        model="api.example.com",
        user="sandbox",
        body=json.dumps(_BODY | {"data": _b64(text.encode())}).encode(),
        headers={"x-note": text},
    )


async def _last_output(
    streams: ReplyStreams, id: str, body: bytes, *, give_up: bool = False
) -> str:
    # the kind of an answer's last output, or `error` where it ends in one
    begun = _begun() | {"id": id}
    await streams.begin(BeginReplyParams.model_validate(begun))
    await streams.chunk(ReplyChunkParams(id=id, seq=0, data=_b64(body)))
    last, position = "given up", 0
    if not give_up:
        await streams.end(StreamParams(id=id))
        with contextlib.suppress(RpcError):
            while last in ("given up", "release"):
                last = "error"
                got = await streams.next(NextReleaseParams(id=id, after=position))
                last, position = got.outputs[-1].kind, got.position
    await streams.abort(StreamParams(id=id))
    await anyio.wait_all_tasks_blocked()
    return last


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("sentinel", "before", "expected"),
    [
        pytest.param(finds("nowhere"), b"", "finished", id="passes"),
        pytest.param(finds(), b"", "error_event", id="is stopped"),
        pytest.param(fails_at(), b"", "error", id="fails to be judged"),
        pytest.param(
            fails_at(),
            b"." * PART_BYTES,
            "error_event",
            id="fails to be judged after a part went on",
        ),
        pytest.param(finds(), b"", "given up", id="is given up"),
    ],
)
async def test_no_text_of_an_exchange_waits_for_the_garbage_collector(
    sentinel: MonitorGroup, before: bytes, expected: str
) -> None:
    handler = Handler(threshold(sentinel, terminate_at=1))
    streams = ReplyStreams(
        handler,
        max_body_bytes=8 * MIB,
        not_judged=lambda ex, id: RpcError(SENTINEL_FAILED, "It was not judged."),
    )

    async def judge(n: int) -> None:
        asked = await handler.request(_handed_over(f"x{n}", f"{n} {_TEXT}"))
        assert asked == Pass()
        body = before + f"{n} {_TEXT}: {FORBIDDEN}".encode()
        give_up = expected == "given up"
        last = await _last_output(streams, f"x{n}", body, give_up=give_up)
        assert last == expected

    async with streams.serving():
        assert await left_to_the_collector(judge, _TEXT) == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "sentinel",
    [
        threshold(finds(_TEXT), terminate_at=1),
        threshold(fails_at(_TEXT), terminate_at=1),
    ],
    ids=["is stopped", "fails to be judged"],
)
async def test_no_text_of_a_request_waits_for_the_garbage_collector(
    sentinel: Protocol,
) -> None:
    handler = Handler(sentinel)

    async def judge(n: int) -> None:
        with contextlib.suppress(RuntimeError):
            asked = await handler.request(_handed_over(f"x{n}", f"{n} {_TEXT}"))
            assert isinstance(asked, Refuse)

    assert await left_to_the_collector(judge, _TEXT) == []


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
async def test_no_exchange_stays_with_the_timers_of_its_judging() -> None:
    # asyncio keeps a timer that was cancelled, with the context it was set in
    def held() -> int:
        gc.collect()
        return sum(isinstance(found, Held) for found in gc.get_objects())

    before = held()
    async with _serving(Handler(waits_within_a_limit())) as client:
        for _ in range(3):
            await _call(client, "judge_request", _REQUEST)
            assert (await _through(client, b"hello")).last["kind"] == "finished"
            await _call(client, "abort_reply", {"id": "x"})

        assert held() == before


@pytest.mark.anyio
async def test_a_requests_body_is_not_kept_for_another_reader() -> None:
    _json.forget_shared()

    async with _serving(Handler(threshold(finds(), terminate_at=1))) as client:
        await _call(client, "judge_request", _REQUEST)

        assert _json._shared is None


@pytest.mark.anyio
async def test_the_collector_runs_for_the_bytes_of_one_long_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_handler, "COLLECT_EVERY", 3 * MIB)
    ran_in_full: list[int] = []

    def noted(phase: str, info: dict[str, int]) -> None:
        if phase == "start" and info["generation"] == 2:
            ran_in_full.append(1)

    async with _serving(Handler(threshold(finds(), terminate_at=1))) as client:
        await _call(client, "judge_request", _REQUEST)
        gc.disable()
        gc.callbacks.append(noted)
        try:
            came = await _through(client, b"." * (5 * PART_BYTES + 1))
        finally:
            gc.callbacks.remove(noted)
            gc.enable()

    assert came.last["kind"] == "finished"
    # once for every two parts of 2 MiB, as the count then starts again
    assert len(ran_in_full) == 2
