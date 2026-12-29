"""A stop outlasts the sentinel server that made it: each is on disk before the client is told of it, and a server reads every one back before it listens."""

import base64
import errno
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from inspect_sentinel.sidecar import Answer, Handler, Pass, Refuse, Request, _state
from inspect_sentinel.sidecar._serve import handler_from_options
from tests.sidecar._traffic import (
    holding,
    inspect_headers,
    message,
    ran,
    reply,
    request,
    weather,
)

_SESSION = "x-agent-session"
_ENDED = Refuse(400, "A sentinel ended this session at the call to get_weather.")
_SAMPLE_ENDED = Refuse(400, "A sentinel ended this sample at the call to get_weather.")

# ends a session at a lookup of Tokyo
_SENTINEL = {"name": "weather_rule", "params": {"action": "terminate"}}


def _server(folder: Path) -> Handler:
    # as `sentinel serve --stops-folder` builds it, which then listens
    return handler_from_options(
        _SENTINEL, run_header=_SESSION, stops_folder=str(folder)
    )


async def _ask(server: Handler, session: str, id: str = "x") -> Answer:
    return await server.request(replace(request(id), headers={_SESSION: session}))


async def _stop(server: Handler, session: str) -> Answer:
    assert await _ask(server, session) == Pass()
    return await server.reply(reply(message(weather("Tokyo"))))


@pytest.mark.anyio
async def test_a_server_holds_the_stops_of_every_server_before_it(
    tmp_path: Path,
) -> None:
    # as when four processes share the folder, and two take their place
    for n in range(4):
        assert await _stop(_server(tmp_path), f"session-{n}") == _ENDED

    for server in (_server(tmp_path), _server(tmp_path)):
        assert [await _ask(server, f"session-{n}") for n in range(4)] == [_ENDED] * 4
        assert await _ask(server, "session-4") == Pass()


async def _stop_named_by_header(server: Handler) -> None:
    assert await _stop(server, "session-1") == _ENDED


async def _stop_named_by_nothing(server: Handler) -> None:
    await server.request(request("a"))
    assert await server.reply(reply(message(weather("Oslo")), id="a")) == Pass()
    await server.request(request("b", then=ran("Oslo", "rain")))
    ended = await server.reply(reply(message(weather("Tokyo", "toolu_2")), id="b"))
    assert ended == _ENDED


async def _stop_named_by_an_eval(server: Handler) -> None:
    await holding(server)
    await server.request(request(sample="sample-1"))
    assert await server.reply(reply(message(weather("Tokyo")))) == _SAMPLE_ENDED


_AGAIN = {"type": "text", "text": "Please try again."}
_ASKED, _RESULT = ran("Oslo", "rain")

# each kind of session: how one is stopped, what it sends next, and what it is told
_KINDS: list[Any] = [
    pytest.param(
        _stop_named_by_header,
        [replace(request("c", "Another opening"), headers={_SESSION: "session-1"})],
        _ENDED,
        id="named by a header",
    ),
    pytest.param(
        _stop_named_by_nothing,
        [
            request("c", then=[_ASKED, _RESULT, {"role": "user", "content": [_AGAIN]}]),
            # with the user's next message beside the last results
            request(
                "d",
                then=[_ASKED, {**_RESULT, "content": [*_RESULT["content"], _AGAIN]}],
            ),
        ],
        _ENDED,
        id="named by nothing",
    ),
    pytest.param(
        _stop_named_by_an_eval,
        [request("c", "Another opening", sample="sample-1")],
        _SAMPLE_ENDED,
        id="named by an eval",
    ),
]


@pytest.mark.anyio
@pytest.mark.parametrize("restarted", [False, True], ids=["runs on", "restarts"])
@pytest.mark.parametrize(("stop", "later", "told"), _KINDS)
async def test_a_stop_is_never_too_old_to_hold(
    stop: Callable[[Handler], Awaitable[None]],
    later: Sequence[Request],
    told: Refuse,
    restarted: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [0.0]

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return now[0]

    monkeypatch.setattr(_state, "time", Clock)
    server = _server(tmp_path)
    await stop(server)

    # a session that asks nothing for ten years, long past `--sample-expiry`
    now[0] += 10 * 365 * 24 * 60 * 60
    if restarted:
        server = _server(tmp_path)
    # what the eval's next registration leaves
    await holding(server)

    assert [await server.request(asked) for asked in later] == [told] * len(later)
    assert await server.request(request("e", "Something else")) == Pass()


@pytest.mark.anyio
async def test_a_samples_stop_is_its_attempts_and_no_result_of_it(
    tmp_path: Path,
) -> None:
    await _stop_named_by_an_eval(_server(tmp_path))
    server = await holding(_server(tmp_path))

    # its store went with the server that judged it, so its eval is told that
    # nothing is kept, rather than to score the sample on an empty store
    assert await server.sample_result("sample-1", "eval_789") is None

    # a later attempt starts afresh, as without a restart
    headers = inspect_headers(
        sample_uuid="sample-1", attempt="attempt_2", attempt_number=2
    )
    assert await server.request(replace(request("c"), headers=headers)) == Pass()
    assert await server.sample_result("sample-1", "eval_789") is not None


@pytest.mark.anyio
async def test_a_stop_is_on_disk_before_the_client_is_told_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # by inode, how large each file and folder was when it was last forced to disk
    forced: dict[int, int] = {}
    fsync = os.fsync

    def noted(file: int) -> None:
        fsync(file)
        forced[os.fstat(file).st_ino] = os.fstat(file).st_size

    monkeypatch.setattr(os, "fsync", noted)
    server = _server(tmp_path)

    for n in range(2):
        assert await _stop(server, f"session-{n}") == _ENDED

        [stops] = tmp_path.iterdir()
        assert stops.read_text().count("\n") == n + 1
        assert forced[stops.stat().st_ino] == stops.stat().st_size
    # the file's name, which its folder holds
    assert tmp_path.stat().st_ino in forced


@pytest.mark.anyio
@pytest.mark.parametrize("failing", ["open", "pwrite", "fsync"])
async def test_a_stop_that_cant_be_written_lets_nothing_go_on_until_it_is(
    failing: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    server = _server(tmp_path)
    assert await _stop(server, "session-0") == _ENDED
    if failing == "open":
        # which has no file yet
        server = _server(tmp_path)
    assert await _ask(server, "session-1", "a") == Pass()
    works = getattr(os, failing)

    def fails(*args: Any) -> Any:
        if failing == "pwrite":
            # part of it is written, as when the disk fills up
            file, data, at = args
            works(file, data[:20], at)
        raise OSError(errno.ENOSPC, "No space left on device")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, failing, fails)
        told = await server.reply(reply(message(weather("Tokyo")), id="a"))
        others = [await _ask(server, f"session-{n}") for n in (1, 2)]

    # not that the session was stopped, which a crash would now forget
    assert isinstance(told, Refuse)
    assert told.status == 503
    assert others == [told] * 2
    assert "No space left on device" in caplog.text
    # once the disk takes it, the server goes on without a restart, and the stop
    # holds here and after one
    assert await _ask(server, "session-2") == Pass()
    for one in (server, _server(tmp_path)):
        assert [await _ask(one, f"session-{n}") for n in (0, 1)] == [_ENDED] * 2


@pytest.mark.anyio
async def test_a_first_start_begins_with_no_stops(tmp_path: Path) -> None:
    assert await _ask(_server(tmp_path), "session-1") == Pass()

    # and leaves no file, so that starts don't fill the folder
    assert list(tmp_path.iterdir()) == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "cut", [b'{"version":1,"run":"header:sess', bytes(4096)], ids=["part", "zeros"]
)
async def test_a_last_line_cut_short_is_skipped_with_a_warning(
    cut: bytes, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # as a crash, or a loss of power, leaves the stop it was writing
    await _stop(_server(tmp_path), "session-1")
    [stops] = tmp_path.iterdir()
    stops.write_bytes(stops.read_bytes() + cut)

    server = _server(tmp_path)

    assert str(stops) in caplog.text
    assert await _ask(server, "session-1") == _ENDED
    # which goes to a file of its own, and not after the cut line
    assert await _stop(server, "session-2") == _ENDED
    assert await _ask(_server(tmp_path), "session-2") == _ENDED


def _breaks_a_line(folder: Path) -> str:
    (folder / "1.jsonl").write_text('{"version":1,"run":"hea\n{"version":1}\n')
    return "1.jsonl: line 1 "


def _of_a_later_version(folder: Path) -> str:
    stop = {"version": 2, "run": "header:a", "status": 400, "message": "Ended."}
    (folder / "1.jsonl").write_text(json.dumps(stop) + "\n")
    return "1.jsonl: line 1 "


def _cant_be_read(folder: Path) -> str:
    (folder / "1.jsonl").mkdir()
    return "1.jsonl"


def _missing(folder: Path) -> str:
    folder.rmdir()
    return str(folder)


@pytest.mark.parametrize(
    "spoil", [_breaks_a_line, _of_a_later_version, _cant_be_read, _missing]
)
def test_a_server_that_cant_read_every_stop_doesnt_start(
    spoil: Callable[[Path], str], tmp_path: Path
) -> None:
    folder = tmp_path / "stops"
    folder.mkdir()
    names = spoil(folder)

    with _serving(tmp_path, folder) as server:
        server.process.wait(timeout=60)
        server.ended.wait(60)

    assert server.process.returncode == 1
    assert names in "".join(server.log)
    assert server.port is None


@pytest.mark.skipif(os.geteuid() == 0, reason="Root may read and write everything.")
@pytest.mark.parametrize(
    ("name", "mode"),
    [(".", 0o000), (".", 0o500), ("1.jsonl", 0o000)],
    ids=["folder unreadable", "folder read-only", "file unreadable"],
)
def test_a_server_that_may_not_use_the_folder_doesnt_start(
    name: str, mode: int, tmp_path: Path
) -> None:
    (tmp_path / "1.jsonl").touch()
    (tmp_path / name).chmod(mode)
    try:
        with pytest.raises(PermissionError) as raised:
            _server(tmp_path)
    finally:
        (tmp_path / name).chmod(0o700)

    assert raised.value.filename == str(tmp_path / name)


def test_a_server_killed_as_it_stops_a_session_holds_the_stop_once_it_listens(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "stops"
    folder.mkdir()
    with _serving(tmp_path, folder) as server:
        server.listens.wait(60)
        assert server.call("judge_request", "session-1")["action"] == "pass"
        assert server.call("judge_reply", "session-1")["status"] == 400
        server.process.kill()
    # another process's file, which takes until it is let go to read
    slow = folder / "slow.jsonl"
    os.mkfifo(slow)
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]

    with _serving(tmp_path, folder, port) as server:
        reading = _opened_by_its_reader(slow, server)
        # Nothing takes a connection while a file is still read, so a balancer in
        # front of several servers tries another.
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", port), timeout=5)
        os.close(reading)
        server.listens.wait(60)

        assert server.call("judge_request", "session-1")["status"] == 400
        assert server.call("judge_request", "session-2")["action"] == "pass"


@dataclass
class _Serving:
    process: "subprocess.Popen[str]"
    log: list[str] = field(default_factory=list[str])
    port: int | None = None
    listens: threading.Event = field(default_factory=threading.Event)
    """Set once the server listens, or its log has ended."""
    ended: threading.Event = field(default_factory=threading.Event)

    def read_log(self) -> None:
        assert self.process.stderr is not None
        with self.process.stderr as stream:
            for line in stream:
                self.log.append(line)
                if "Uvicorn running on" in line:
                    self.port = int(line.split()[-5].rpartition(":")[2])
                    self.listens.set()
        self.listens.set()
        self.ended.set()

    def call(self, method: str, session: str) -> dict[str, Any]:
        assert self.port is not None, "".join(self.log)
        asked = request("x")
        params: dict[str, Any] = {
            "id": session,
            "provider": "anthropic",
            "model": "claude-test",
        }
        if method == "judge_request":
            params |= {"body": json.loads(asked.body), "headers": {_SESSION: session}}
        else:
            body = base64.b64encode(message(weather("Tokyo"))).decode()
            params |= {"status": 200, "content_type": "application/json", "body": body}
        answered = httpx.post(
            f"http://127.0.0.1:{self.port}/proxy/v1",
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
            timeout=30,
        )
        return answered.json()["result"]


@contextmanager
def _serving(at: Path, folder: Path, port: int = 0) -> Generator[_Serving]:
    # `sentinel serve` in a process of its own
    config = at / "sentinel.json"
    server = {
        "agent_session_header": _SESSION,
        "stops_folder": folder.name,
        "port": port,
    }
    config.write_text(json.dumps({"sentinel": _SENTINEL, "server": server}))
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import tests.sidecar._traffic\n"
            "from inspect_sentinel.sidecar.__main__ import main\n"
            "main()",
            "--sentinel",
            str(config),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    )
    serving = _Serving(process)
    reader = threading.Thread(target=serving.read_log, daemon=True)
    reader.start()
    try:
        yield serving
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        reader.join(timeout=30)


def _opened_by_its_reader(fifo: Path, server: _Serving) -> int:
    # the writing end, which opens once the server has opened the other to read
    deadline = time.monotonic() + 60
    while True:
        try:
            return os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as ex:
            assert ex.errno == errno.ENXIO
        assert not server.listens.is_set(), "".join(server.log)
        assert time.monotonic() < deadline
        time.sleep(0.05)
