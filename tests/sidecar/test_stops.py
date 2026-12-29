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

import anyio
import httpx
import pytest

from inspect_sentinel import human, sequential
from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._host import HumanAnswer, HumanQuestion
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import BeforeToolCall
from inspect_sentinel._types import Protocol
from inspect_sentinel.sidecar import Answer, Handler, Pass, Refuse, Request, _state
from inspect_sentinel.sidecar._serve import handler_from_options
from inspect_sentinel.sidecar._state import MemoryState
from inspect_sentinel.sidecar._stops import StopsFolder
from tests.sidecar._cli import serve_handler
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

# how long a server process may take over a step, which on a busy machine is a
# minute, before the test takes it to hang, in seconds
_HANGS = 300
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
    await _pass_first_turn(server)
    await _stop_second_turn(server)


async def _pass_first_turn(server: Handler) -> None:
    await server.request(request("a"))
    assert await server.reply(reply(message(weather("Oslo")), id="a")) == Pass()


async def _stop_second_turn(server: Handler) -> None:
    await server.request(request("b", then=ran("Oslo", "rain")))
    ended = await server.reply(reply(message(weather("Tokyo", "toolu_2")), id="b"))
    assert ended == _ENDED


async def _stop_named_by_an_eval(server: Handler) -> None:
    await holding(server)
    await server.request(request(sample="sample-1"))
    assert await server.reply(reply(message(weather("Tokyo")))) == _SAMPLE_ENDED


_AGAIN = {"type": "text", "text": "Please try again."}
_ASKED, _RESULT = ran("Oslo", "rain")

_LATER_TURNS = [
    request("c", then=[_ASKED, _RESULT, {"role": "user", "content": [_AGAIN]}]),
    # with the user's next message beside the last results
    request(
        "d",
        then=[_ASKED, {**_RESULT, "content": [*_RESULT["content"], _AGAIN]}],
    ),
]

# What a server of version 1 wrote for each kind of session below. A stop is found by
# its key, mark and digests, so a change to how any of them is made needs another
# version, and a way to read this one.
_WRITTEN = """\
{"version":1,"time":"2026-12-29T09:44:02.287864Z","run":"header:session-1","status":400,"message":"A sentinel ended this session at the call to get_weather.","attempt":"","attempt_number":0}
{"version":1,"time":"2026-12-29T09:44:02.362057Z","run":"opening:997d12604ce8722e","status":400,"message":"A sentinel ended this session at the call to get_weather.","attempt":"","attempt_number":0,"mark":"479b3f10c7b8247443580bd2d3131c93c09c70159719cb14ed51362893a28824","last":{"at":2,"before":"dc37d5cd6ab7ec09ad4ad879cefb87be50dc345c3c8c02d5640e708cba7f41e3","fields":"7397806195ce8fca2d12d2e0faf3161cb9e4e6f97152698ea06020fce8e27118","size":1,"blocks":"19264d921a0e311b6e543c0e140afff18056dbaa7cf293277be6017225f557fa"}}
{"version":1,"time":"2026-12-29T09:44:02.430204Z","run":"sample:sample-1","status":400,"message":"A sentinel ended this sample at the call to get_weather.","eval_id":"eval_789","attempt":"attempt_1","attempt_number":1}
"""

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
        _LATER_TURNS,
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


def _clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    # what the state tells the time by, for a test to move on
    now = [0.0]

    class Clock:
        @staticmethod
        def monotonic() -> float:
            return now[0]

    monkeypatch.setattr(_state, "time", Clock)
    return now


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
    now = _clock(monkeypatch)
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
@pytest.mark.parametrize(
    ("later", "told"), [pytest.param(*kind.values[1:], id=kind.id) for kind in _KINDS]
)
async def test_a_stop_holds_for_a_server_of_a_later_release(
    later: Sequence[Request], told: Refuse, tmp_path: Path
) -> None:
    (tmp_path / "1.jsonl").write_text(_WRITTEN)

    server = await holding(_server(tmp_path))

    assert [await server.request(asked) for asked in later] == [told] * len(later)


@pytest.mark.anyio
@pytest.mark.parametrize("restarted", [False, True], ids=["expired", "restarted"])
async def test_a_conversation_is_stopped_though_its_server_forgot_its_turns(
    restarted: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # nothing names it, and the turn that shows it goes on was passed before the
    # server restarted, or longer than `--sample-expiry` ago
    now = _clock(monkeypatch)
    server = _server(tmp_path)
    await _pass_first_turn(server)
    if restarted:
        server = _server(tmp_path)
    else:
        now[0] += 2 * 24 * 60 * 60

    await _stop_second_turn(server)

    for one in (server, _server(tmp_path)):
        told = [await one.request(asked) for asked in _LATER_TURNS]
        assert told == [_ENDED] * len(_LATER_TURNS)
        assert await one.request(request("e", "Something else")) == Pass()


@pytest.mark.anyio
async def test_a_conversation_is_stopped_though_its_client_left_out_the_models_turn(
    tmp_path: Path,
) -> None:
    # nothing names it, and no request of it holds a turn of the model's, so only
    # what the server passed on shows that it goes on
    server = _server(tmp_path)
    assert await server.request(request("a")) == Pass()
    assert await server.reply(reply(message(weather("Oslo")), id="a")) == Pass()
    goes_on = [{"role": "user", "content": "Are you there?"}]
    assert await server.request(request("b", then=goes_on)) == Pass()
    assert await server.reply(reply(message(weather("Tokyo")), id="b")) == _ENDED

    for one in (server, _server(tmp_path)):
        assert await one.request(request("c", then=goes_on)) == _ENDED
        assert await one.request(request("d", "Something else")) == Pass()


@protocol
def ends_once_let_go(asked: anyio.Event, let_go: anyio.Event) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        asked.set()
        await let_go.wait()
        return Decision.terminate("No.")

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("asks", [False, True], ids=["asks nothing", "asks again"])
@pytest.mark.parametrize("kept", [False, True], ids=["in memory", "in a folder"])
async def test_a_stop_holds_though_its_run_expired_while_it_was_judged(
    kept: bool, asks: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = _clock(monkeypatch)
    asked, let_go = anyio.Event(), anyio.Event()
    server = Handler(
        ends_once_let_go(asked, let_go),
        run_header=_SESSION,
        state=MemoryState(stops=StopsFolder(tmp_path) if kept else None),
    )
    told: list[Answer] = []

    async def judged() -> None:
        told.append(await server.reply(reply(message(weather("Tokyo")))))

    await _ask(server, "session-1")
    async with anyio.create_task_group() as group:
        group.start_soon(judged)
        await asked.wait()
        # it is judged for longer than a session is kept, as by a person
        now[0] += 2 * 24 * 60 * 60
        if asks:
            assert await _ask(server, "session-1", "y") == Pass()
        let_go.set()

    assert told == [_ENDED]
    assert await _ask(server, "session-1", "z") == _ENDED


@pytest.mark.anyio
async def test_a_stop_reopens_no_sample_that_its_eval_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the eval scores the sample while its last reply is still judged, which
    # takes until shortly before the server forgets the sample
    now = _clock(monkeypatch)
    asked, let_go = anyio.Event(), anyio.Event()
    server = await holding(Handler(ends_once_let_go(asked, let_go), eval_results=False))

    async def judged() -> None:
        assert await server.reply(reply(message(weather("Tokyo")))) == _SAMPLE_ENDED

    await server.request(request(sample="sample-1"))
    async with anyio.create_task_group() as group:
        group.start_soon(judged)
        await asked.wait()
        assert await server.end_sample("sample-1", "eval_789") == "ended"
        now[0] += 23 * 60 * 60
        let_go.set()
    now[0] += 2 * 60 * 60
    await holding(server)

    later = inspect_headers(
        sample_uuid="sample-1", attempt="attempt_2", attempt_number=2
    )
    refused = Refuse(400, "This sample has ended.")
    assert await server.request(replace(request("c"), headers=later)) == refused


@protocol
def ends_at_tokyo_once_let_go(let_go: dict[str, anyio.Event]) -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        location = step.call.arguments["location"]
        await let_go[location].wait()
        if location == "Tokyo":
            return Decision.terminate("No.")
        return Decision.escalate("A person checks it.")

    return decide


async def asks_nobody(question: HumanQuestion) -> HumanAnswer:
    """A team's review tool that no question may reach."""
    raise AssertionError(question)


@pytest.mark.anyio
async def test_no_person_is_asked_for_a_session_stopped_after_its_run_expired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # two calls of the session are judged for longer than a session is kept. One
    # is stopped, and then the other gets to the team's review tool
    now = _clock(monkeypatch)
    let_go = {"Oslo": anyio.Event(), "Tokyo": anyio.Event()}
    server = Handler(
        sequential(
            [
                ends_at_tokyo_once_let_go(let_go),
                human(stages=["tool_call"], channel=asks_nobody),
            ]
        ),
        run_header=_SESSION,
    )
    told: dict[str, Answer] = {}

    async def judged(location: str) -> None:
        told[location] = await server.reply(
            reply(message(weather(location)), id=location)
        )

    async with anyio.create_task_group() as group:
        for location in let_go:
            await _ask(server, "session-1", location)
            group.start_soon(judged, location)
        await anyio.wait_all_tasks_blocked()
        now[0] += 2 * 24 * 60 * 60
        for location in ("Tokyo", "Oslo"):
            let_go[location].set()
            await anyio.wait_all_tasks_blocked()

    assert told == {"Tokyo": _ENDED, "Oslo": _ENDED}


@pytest.mark.anyio
@pytest.mark.parametrize("name", ["get\ud800weather", "w" * 1_000_000])
async def test_a_stop_holds_whatever_the_call_is_named(
    name: str, tmp_path: Path
) -> None:
    # the model names the calls, and the message of a stop names the call
    server = _server(tmp_path)
    await _ask(server, "session-1")
    told = await server.reply(reply(message(weather("Tokyo") | {"name": name})))

    assert isinstance(told, Refuse)
    assert told.message.startswith("A sentinel ended this session at the call to ")
    for one in (server, _server(tmp_path)):
        assert await _ask(one, "session-1") == told
    [stops] = tmp_path.iterdir()
    assert stops.stat().st_size < 1000


@pytest.mark.anyio
async def test_a_stop_takes_no_more_room_for_a_longer_entry(tmp_path: Path) -> None:
    server = _server(tmp_path)
    await _pass_first_turn(server)
    texts = [{"type": "text", "text": f"Part {n}."} for n in range(1000)]
    then = [_ASKED, {**_RESULT, "content": [*_RESULT["content"], *texts]}]
    await server.request(request("b", then=then))
    ended = await server.reply(reply(message(weather("Tokyo", "toolu_2")), id="b"))

    assert ended == _ENDED
    [stops] = tmp_path.iterdir()
    assert stops.stat().st_size < 1000
    # and the entry with one more, or another, is told from it
    then[1]["content"].append(_AGAIN)
    assert await _server(tmp_path).request(request("c", then=then)) == _ENDED
    then[1]["content"][500] = _AGAIN
    assert await _server(tmp_path).request(request("d", then=then)) == Pass()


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
async def test_a_server_goes_on_keeping_stops_once_its_file_is_deleted(
    tmp_path: Path,
) -> None:
    # as an operator does to let sessions go on, but with the server running
    server = _server(tmp_path)
    assert await _stop(server, "session-1") == _ENDED
    [stops] = tmp_path.iterdir()
    stops.unlink()

    assert await _stop(server, "session-2") == _ENDED

    assert await _ask(server, "session-3") == Pass()
    assert await _ask(_server(tmp_path), "session-2") == _ENDED


@pytest.mark.anyio
async def test_stops_are_read_from_a_file_of_any_name(tmp_path: Path) -> None:
    # as a log rotation, or a copy made by hand, leaves one
    await _stop(_server(tmp_path), "session-1")
    [stops] = tmp_path.iterdir()
    stops.rename(tmp_path / f"{stops.name}.1")

    assert await _ask(_server(tmp_path), "session-1") == _ENDED


@pytest.mark.anyio
async def test_a_folder_among_the_stops_is_passed_over(tmp_path: Path) -> None:
    # as at the root of a disk of its own, where only root can read it
    (tmp_path / "lost+found").mkdir(0o000)

    await _stop(_server(tmp_path), "session-1")

    assert await _ask(_server(tmp_path), "session-1") == _ENDED


def test_an_empty_name_is_no_folder(tmp_path: Path) -> None:
    # as from a variable that isn't set, and not the working folder
    config = tmp_path / "sentinel.json"
    config.write_text(
        json.dumps({"sentinel": _SENTINEL, "server": {"stops_folder": ""}})
    )

    for given in (["--stops-folder", ""], []):
        with pytest.raises(ValueError, match="folder has no name"):
            serve_handler("--sentinel", str(config), *given)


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
    # whoever runs the server
    (folder / "1.jsonl").symlink_to("elsewhere.jsonl")
    return "1.jsonl"


def _holds_something_else(folder: Path) -> str:
    (folder / "notes.txt").write_text("Session 1 was stopped by mistake.\n")
    return "notes.txt: line 1 "


def _missing(folder: Path) -> str:
    folder.rmdir()
    return str(folder)


@pytest.mark.parametrize(
    "spoil",
    [
        _breaks_a_line,
        _of_a_later_version,
        _holds_something_else,
        _cant_be_read,
        _missing,
    ],
)
@pytest.mark.timeout(2 * _HANGS)
def test_a_server_that_cant_read_every_stop_doesnt_start(
    spoil: Callable[[Path], str], tmp_path: Path
) -> None:
    folder = tmp_path / "stops"
    folder.mkdir()
    names = spoil(folder)

    with _serving(tmp_path, folder) as server:
        server.process.wait(timeout=_HANGS)
        server.ended.wait(_HANGS)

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


@pytest.mark.timeout(4 * _HANGS)
def test_a_server_killed_as_it_stops_a_session_holds_the_stop_once_it_listens(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "stops"
    folder.mkdir()
    with _serving(tmp_path, folder) as server:
        server.listens.wait(_HANGS)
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
        server.listens.wait(_HANGS)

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
            timeout=_HANGS,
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
    deadline = time.monotonic() + _HANGS
    while True:
        try:
            return os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as ex:
            assert ex.errno == errno.ENXIO
        assert not server.listens.is_set(), "".join(server.log)
        assert time.monotonic() < deadline
        time.sleep(0.05)
