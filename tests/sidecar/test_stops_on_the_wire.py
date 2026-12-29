"""What a proxy is told of a reply that a sentinel stopped, over its connection, where something cuts the judging short.

A reply's calls are judged at once. Once one of them ends the run, the judges of the calls after it are stopped, which can take a while. Here something happens in that while: the proxy goes away, the server stops, or the task that judges is cancelled. Whatever it is, the proxy is never told to let the reply go, and the run has ended.
"""

import asyncio
import base64
import json
import signal
import socket
import subprocess
import sys
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import anyio.lowlevel
import httpx
import pytest

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeToolCall
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Handler
from inspect_sentinel.sidecar._json_rpc import UNKNOWN_STREAM
from inspect_sentinel.sidecar._proxy_endpoint import proxy_app
from tests.sidecar._traffic import JSON, first_call, message, request, weather

SESSION = "x-agent-session"
REPLY = message(weather("Paris"), weather("Tokyo", "toolu_2"))
OTHER_REPLY = message(weather("Oslo", "toolu_3"))
ENDED = "A sentinel ended this session at the call to get_weather."

LETS_GO = {"pass", "replace", "release", "finished"}
"""What tells a proxy to let any of a reply go."""


class Proxy:
    """A proxy hook that holds each reply until the server releases it, and refuses its caller where the server doesn't, as a gateway that fails closed is one. `told` is all it was told of the reply `x`."""

    def __init__(self, url: str = "http://sidecar", app: Any = None) -> None:
        self._url, self._app = url, app
        self.told: list[str] = []

    async def call(self, method: str, **params: Any) -> dict[str, Any] | str:
        """What a call is answered with: its result, or in a word how it failed. Each call has a connection of its own, which closes where the call is cancelled."""
        transport = httpx.ASGITransport(app=self._app) if self._app else None
        async with httpx.AsyncClient(
            transport=transport, base_url=self._url, timeout=30
        ) as client:
            try:
                answered = await client.post(
                    "/proxy/v1",
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": method,
                        "params": params,
                    },
                )
            except httpx.TransportError:
                return "no answer"
        if answered.status_code != 200:
            return f"status {answered.status_code}"
        called = answered.json()
        if "error" in called:
            return f"error {called['error']['code']}"
        result: dict[str, Any] = called["result"]
        return result

    async def asks(self, id: str) -> dict[str, Any] | str:
        """Hand over a request of the session."""
        return await self.call(
            "judge_request",
            id=id,
            provider="anthropic",
            model="claude-test",
            headers={SESSION: "s-1"},
            body=json.loads(request(id).body),
        )

    async def begins(self, id: str) -> dict[str, Any] | str:
        return await self.call(
            "begin_reply",
            id=id,
            provider="anthropic",
            model="claude-test",
            status=200,
            content_type=JSON,
        )

    async def hands_over(self, id: str, body: bytes) -> None:
        """Hand over a whole reply, as it arrives."""
        await self.begins(id)
        data = base64.b64encode(body).decode("ascii")
        await self.call("reply_chunk", id=id, seq=0, data=data)
        await self.call("end_reply", id=id)

    async def polls(self, id: str = "x") -> list[str]:
        """Ask what the caller may be sent, until the reply's last output or a call that fails."""
        told: list[str] = []
        after = 0
        while not told or told[-1] == "release":
            answered = await self.call("next_release", id=id, after=after)
            if isinstance(answered, str):
                new = [answered]
            else:
                new = [output["kind"] for output in answered["outputs"]]
                after = answered["position"]
            told += new
            if id == "x":
                self.told += new
        return told


# --- a server of its own, reached over HTTP ---


_STOPS_AT_PARIS = """
from pathlib import Path

import anyio

from inspect_sentinel import BeforeToolCall, Context, Decision, Escalations, protocol

HERE = Path(__file__).parent


async def until(name: str) -> None:
    while not (HERE / name).exists():
        await anyio.sleep(0.005)


def say(name: str) -> None:
    (HERE / name).touch()


@protocol
def stops_at_paris():
    # end the run at Paris once Tokyo is judged too, whose judge, once it is
    # cancelled, takes until the test says to stop
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        city = step.call.arguments["location"]
        if city == "Paris":
            await until("begun")
            return Decision.terminate("lookup of Paris")
        if city == "Tokyo":
            say("begun")
            try:
                await anyio.sleep_forever()
            finally:
                say("stopping")
                with anyio.CancelScope(shield=True):
                    await until("stop")
        return Decision.proceed()

    return decide
"""


async def _until(there: Path) -> None:
    with anyio.fail_after(20):
        while not there.exists():
            await anyio.sleep(0.005)


@asynccontextmanager
async def _stopping(
    here: Path, *also: str
) -> AsyncGenerator[tuple[Proxy, subprocess.Popen[bytes]]]:
    # A server that has read the stop at Paris and waits for Tokyo's judge,
    # and the proxy that handed it the reply. The proxy has asked for the
    # exchanges `also` of the session as well, whose replies are to come.
    (here / "stops_at_paris.py").write_text(_STOPS_AT_PARIS)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen(
        [
            sys.executable,
            "-c",
            # a call that finds nothing to release is answered after 2 seconds
            # and not 20, which a server that stops waits for
            "import stops_at_paris\n"
            "from inspect_sentinel.sidecar._proxy_endpoint import proxy_app\n"
            "proxy_app.__kwdefaults__['poll_seconds'] = 2.0\n"
            "from inspect_sentinel.sidecar.__main__ import main\n"
            "main()",
            "--sentinel",
            "stops_at_paris",
            "--port",
            str(port),
            "--agent-session-header",
            SESSION,
        ],
        cwd=here,
        stdout=subprocess.DEVNULL,
        stderr=(here / "log").open("wb"),
    )
    try:
        with anyio.fail_after(60):
            async with httpx.AsyncClient() as client:
                while server.poll() is None:
                    try:
                        await client.get(f"http://127.0.0.1:{port}/health")
                        break
                    except httpx.TransportError:
                        await anyio.sleep(0.05)
        assert server.poll() is None, (here / "log").read_text()
        proxy = Proxy(f"http://127.0.0.1:{port}")
        for id in ("x", *also):
            assert await proxy.asks(id) == {"action": "pass", "release": "whole"}
        await proxy.hands_over("x", REPLY)
        await _until(here / "stopping")
        yield proxy, server
    finally:
        server.kill()
        server.wait()


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize(
    "meanwhile",
    [
        "nothing",
        "the proxy closes its connection",
        "the proxy aborts the reply",
        "the proxy begins the reply again",
        "another reply of the session comes",
    ],
)
async def test_a_stop_holds_whatever_the_proxy_does_meanwhile(
    meanwhile: str, tmp_path: Path
) -> None:
    async with _stopping(tmp_path, "z") as (proxy, _):
        connection = anyio.CancelScope()

        async def polls() -> None:
            with connection:
                await proxy.polls()

        during: list[dict[str, Any] | str] = []
        async with anyio.create_task_group() as polling:
            polling.start_soon(polls)
            # long enough for the poll to reach the server and wait there
            await anyio.sleep(0.3)
            if meanwhile == "the proxy closes its connection":
                connection.cancel()
            elif meanwhile == "the proxy aborts the reply":
                assert await proxy.call("abort_reply", id="x") == {"taken": True}
            elif meanwhile == "the proxy begins the reply again":
                assert await proxy.begins("x") == {"taken": True}
            elif meanwhile == "another reply of the session comes":
                await proxy.hands_over("z", OTHER_REPLY)
                # the session had ended before its reply was judged
                assert await proxy.polls("z") == ["refuse"]
            # before the later judge has stopped, as after
            during.append(await proxy.asks("y"))
            (tmp_path / "stop").touch()

        after = await proxy.asks("w")
        # asked again on another connection
        with anyio.fail_after(30):
            told = await proxy.polls()

    refused = {"action": "refuse", "status": 400, "message": ENDED}
    assert (during, after) == ([refused], refused)
    if meanwhile == "the proxy aborts the reply":
        assert told == [f"error {UNKNOWN_STREAM}"]
    else:
        assert told[-1] == "refuse" or told == [f"error {UNKNOWN_STREAM}"]
        assert "refuse" in proxy.told
    assert not LETS_GO & {*proxy.told}


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize(
    ("signals", "stops"),
    [
        # as systemd stops it, and the judge with it
        ([signal.SIGTERM], True),
        # and where the judge doesn't stop
        ([signal.SIGTERM], False),
        # as a second Ctrl-C does
        ([signal.SIGINT, signal.SIGINT], False),
        # as a machine that is reset
        ([signal.SIGKILL], False),
    ],
    ids=["SIGTERM", "SIGTERM, a judge that goes on", "SIGINT twice", "SIGKILL"],
)
async def test_a_server_that_goes_never_lets_a_stopped_reply_go(
    signals: Sequence[signal.Signals], stops: bool, tmp_path: Path
) -> None:
    async with _stopping(tmp_path) as (proxy, server):
        with anyio.fail_after(60):
            async with anyio.create_task_group() as connection:
                connection.start_soon(proxy.polls)
                await anyio.sleep(0.3)
                for each in signals:
                    server.send_signal(each)
                    await anyio.sleep(0.3)
                if stops:
                    (tmp_path / "stop").touch()
        # whatever is left of the server answers a new connection
        await proxy.polls()

    assert proxy.told[-1] == "no answer"
    assert not LETS_GO & {*proxy.told}
    if stops:
        # the poll it held was still answered, with the stop
        assert proxy.told[0] == "refuse"


# --- a stop said after the judging clock ran out ---


@protocol(portable=False)
def stops_late(seconds: float) -> Protocol:
    """End the run at Paris's call after `seconds`, by a judge that can't be cancelled, as one that works in a thread can't."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments["location"] == "Paris":
            with anyio.CancelScope(shield=True):
                await anyio.sleep(seconds)
            return Decision.terminate("lookup of Paris")
        await anyio.sleep_forever()
        raise AssertionError

    return decide


@pytest.mark.anyio
async def test_a_stop_said_after_the_time_ran_out_is_a_refusal_and_not_an_error() -> (
    None
):
    # LiteLLM lets a reply go that got an error, where it is set to fail open,
    # and none that was refused
    await first_call()
    handler = Handler(stops_late(0.4), run_header=SESSION, judging_timeout=0.2)
    app = proxy_app(handler)
    proxy = Proxy(app=app)
    async with app.router.lifespan_context(app):
        assert await proxy.asks("x") == {"action": "pass", "release": "whole"}
        await proxy.hands_over("x", REPLY)
        with anyio.fail_after(10):
            assert await proxy.polls() == ["refuse"]
        assert await proxy.asks("y") == {
            "action": "refuse",
            "status": 400,
            "message": ENDED,
        }


# --- the judging's own task, cancelled as nothing in the server cancels it ---


@protocol(portable=False)
def stops_at_paris(start: anyio.Event, said: list[str]) -> Protocol:
    """End the run at Paris's call once `start` is set. Tokyo's judge takes a few turns of the event loop to stop once cancelled."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments["location"] == "Paris":
            await start.wait()
            said.append("stop")
            return Decision.terminate("lookup of Paris")
        try:
            await anyio.sleep_forever()
        finally:
            with anyio.CancelScope(shield=True):
                for _ in range(3):
                    await anyio.lowlevel.checkpoint()

    return decide


@asynccontextmanager
async def _served(app: Any) -> AsyncGenerator[None]:
    # The app's lifespan, in a task of its own as uvicorn runs it. The group of
    # its reply streams is in it, which ends with a stream whose task is
    # cancelled.
    up, down = anyio.Event(), anyio.Event()

    async def lifespan() -> None:
        async with app.router.lifespan_context(app):
            up.set()
            await down.wait()

    running = asyncio.ensure_future(lifespan())
    await up.wait()
    try:
        yield
    finally:
        down.set()
        await asyncio.wait({running})


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize("method", ["next_release", "judge_reply"])
async def test_a_stop_holds_whenever_the_task_that_judges_is_cancelled(
    method: str,
) -> None:
    # `task.cancel()`, which no scope shields from, at each turn of the event
    # loop from before the stop until long after it
    lost: list[int] = []
    stood: list[int] = []
    let_go: list[tuple[int, str]] = []
    for turn in range(30):
        start, said = anyio.Event(), list[str]()
        handler = Handler(stops_at_paris(start, said), run_header=SESSION)
        app = proxy_app(handler)
        proxy = Proxy(app=app)
        async with _served(app):
            assert await proxy.asks("x") == {"action": "pass", "release": "whole"}
            if method == "next_release":
                await proxy.hands_over("x", REPLY)
                judging: asyncio.Future[Any]
                [judging] = [
                    task
                    for task in asyncio.all_tasks()
                    if task.get_name().endswith("ReplyStream.run")
                ]
            else:
                judging = asyncio.ensure_future(
                    proxy.call(
                        "judge_reply",
                        id="x",
                        provider="anthropic",
                        model="claude-test",
                        status=200,
                        content_type=JSON,
                        body=base64.b64encode(REPLY).decode("ascii"),
                    )
                )
            # the judges have begun, and wait
            await anyio.wait_all_tasks_blocked()
            start.set()
            for _ in range(turn):
                await anyio.lowlevel.checkpoint()
            stopped = bool(said)
            cut_short = judging.cancel()
            await asyncio.wait({judging})
            # it is told from the clock's, which a decided reply outlives
            assert judging.cancelled() == cut_short
            told: list[str]
            with anyio.fail_after(10):
                if method == "next_release":
                    told = await proxy.polls()
                elif judging.cancelled():
                    told = ["no answer"]
                else:
                    answered: dict[str, Any] | str = judging.result()
                    assert isinstance(answered, dict)
                    told = [str(answered["action"])]
                later = await proxy.asks("y")
        let_go += [(turn, kind) for kind in told if kind in LETS_GO]
        if stopped:
            held = isinstance(later, dict) and later["action"] == "refuse"
            (stood if held else lost).append(turn)

    assert let_go == []
    # the run had ended as the judge said stop, whatever was cancelled then
    assert lost == []
    assert len(stood) > 20
