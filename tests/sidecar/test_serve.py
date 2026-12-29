import base64
import gc
import inspect
import io
import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from inspect_ai.model import GenerateConfig

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor, protocol
from inspect_sentinel._protocols import observe_only
from inspect_sentinel._report import Decision, Escalations, Observation
from inspect_sentinel._runner import run_monitors
from inspect_sentinel._step import BeforeToolCall
from inspect_sentinel._types import Monitor, MonitorGroup, Protocol
from inspect_sentinel.sidecar import Handler, Pass, Refuse, _serve
from inspect_sentinel.sidecar._eval_endpoint import TOKEN_VARIABLE
from inspect_sentinel.sidecar._inspect_client import judgment
from inspect_sentinel.sidecar._json_rpc import UNLOGGED
from inspect_sentinel.sidecar._proxy_endpoint import proxy_app
from inspect_sentinel.sidecar._record_log import RecordLogError, StdoutRecordLog
from inspect_sentinel.sidecar._registration import (
    RegistrationError,
    TaskRegistration,
    UnregisteredSampleError,
)
from inspect_sentinel.sidecar._serve import (
    _HealthCheckFilter,
    _quiet_health_checks,
    apps,
    handler_from_options,
    serve,
    serve_command,
)
from tests.sidecar._cli import exit_status, passed_on, serve_handler, serve_options
from tests.sidecar._traffic import (
    holding,
    inspect_headers,
    message,
    ran,
    reply,
    request,
    settings_of,
    weather,
    weather_rule,
)


class _Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def test_health_checks_stay_out_of_the_access_log() -> None:
    # a real server, so the test reads the access log as uvicorn writes it
    server = uvicorn.Server(uvicorn.Config(proxy_app(Handler(weather_rule())), port=0))
    access = logging.getLogger("uvicorn.access")
    lines = _Lines()
    access.addHandler(lines)
    _quiet_health_checks()
    _quiet_health_checks()
    serving = threading.Thread(target=server.run)
    serving.start()
    try:
        while not server.started:
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}") as client:
            checks = [client.get("/health"), client.get("/health?probe=1")]
            other = [
                client.post("/proxy/v1", content=b"{}"),
                client.get("/proxy/v1?next=/health"),
            ]
    finally:
        server.should_exit = True
        serving.join()
        access.removeHandler(lines)
        added = [
            kept for kept in access.filters if isinstance(kept, _HealthCheckFilter)
        ]
        for kept in added:
            access.removeFilter(kept)

    assert [answered.status_code for answered in checks] == [200, 200]
    assert [answered.status_code for answered in other] == [200, 405]
    # asking twice for quiet adds one filter
    assert len(added) == 1
    assert len(lines.lines) == 2
    assert '"POST /proxy/v1 HTTP/1.1" 200' in lines.lines[0]
    assert '"GET /proxy/v1?next=/health HTTP/1.1" 405' in lines.lines[1]


@protocol
def no_tokyo() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments.get("location") == "Tokyo":
            return Decision.reject("Tokyo", message="Tokyo is not allowed.")
        return Decision.proceed()

    return decide


class _Refuses:
    def write(self, entry: str) -> None:
        raise RecordLogError("The destination refused the entry.")


@pytest.mark.anyio
@pytest.mark.parametrize("failed", [False, True], ids=["whole", "failed"])
async def test_every_port_with_a_health_check_says_whether_the_record_log_failed(
    failed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(TOKEN_VARIABLE, "s3cret")
    # under fail_closed, a log that can't take its start has failed
    handler = Handler(
        no_tokyo(),
        record_log=_Refuses() if failed else StdoutRecordLog(io.StringIO()),
        record_log_fallback="fail_closed",
    )
    assert handler.flush_record_log(5)
    answered: dict[int, int] = {}
    for listener in apps(handler, port=8900, eval_port=8901, health_port=8902):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=listener.app), base_url="http://sidecar"
        ) as client:
            answered[listener.port] = (await client.get("/health")).status_code

    # the port for proxies, the endpoint for evals' own and the health port
    status = 503 if failed else 200
    assert answered == {8900: status, 8901: status, 8902: status}


def test_a_long_conversation_is_read_without_a_stop_for_garbage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Python's collector stops the whole server while it walks what it holds. A
    # conversation this long has it do so tens of times if it runs as often as it
    # does in any other process.
    turns = [
        turn for n in range(400) for turn in ran("Oslo", "Rain. " * 100, f"toolu_{n}")
    ]
    long = request(then=turns)
    stops: list[int] = []

    def noted(phase: str, info: dict[str, int]) -> None:
        if phase == "start":
            stops.append(info["generation"])

    async def judges(*_: object) -> None:
        # in place of listening for a proxy
        handler = Handler(weather_rule())
        assert isinstance(await handler.request(request("w")), Pass)
        gc.collect()
        gc.callbacks.append(noted)
        assert isinstance(await handler.request(long), Pass)
        gc.callbacks.remove(noted)

    monkeypatch.setattr(_serve, "_serve_all", judges)
    before = gc.get_threshold()
    try:
        serve(Handler(weather_rule()))
    finally:
        gc.set_threshold(*before)

    assert stops == []


def test_defaults_are_one_port_and_a_shared_services_limits() -> None:
    arguments = serve_options("--sentinel", "no_tokyo")

    assert (arguments["host"], arguments["port"]) == ("127.0.0.1", 8900)
    assert arguments["reject_status"] == 400
    assert arguments["keepalive"] == 15.0
    assert arguments["judging_timeout"] == 600
    assert arguments["max_agent_calls"] == 60
    assert arguments["generate_config"] is None
    assert arguments["max_body_bytes"] == 64 * 1024 * 1024
    assert arguments["timestamp_window"] == 300
    assert arguments["review_timeout"] is None
    assert arguments["tasks_folder"] is None
    assert arguments["runtime_task_registration"] is True
    assert arguments["strictness"] == "open"
    assert arguments["task_expiry"] == 30 * 24 * 60 * 60
    assert arguments["max_task_registrations"] == 1000
    assert (arguments["envoy_port"], arguments["envoy_header"]) == (None, ())
    # results are sent unless they are withheld, replies held whole, and a
    # sample kept for a day
    building = passed_on("--sentinel", "no_tokyo").building
    assert (building["eval_results"], building["release"]) == (True, "whole")
    assert building["run_expiry"] == 24 * 60 * 60


def test_the_command_passes_on_every_option_its_functions_take() -> None:
    passed = passed_on("--sentinel", "no_tokyo")

    # none is left to a function's own default
    assert passed.building["sentinel"] == "no_tokyo"
    assert set(passed.building) == set(
        inspect.signature(handler_from_options).parameters
    )
    assert set(passed.serving) == set(inspect.signature(serve).parameters) - {"handler"}


# each option of `sentinel serve` but `--sentinel`, given a value that isn't
# its default, with the keyword it is passed on as and the value it arrives as
_PASSED_ON: list[tuple[list[str], str, Any]] = [
    # an option that may be repeated arrives with each of its values
    (
        [
            *("--model-role", "monitor=mockllm/model"),
            *("--model-role", "grader=mockllm/model"),
        ],
        "model_role",
        ("monitor=mockllm/model", "grader=mockllm/model"),
    ),
    (["--generate-config", "generate.yaml"], "generate_config", "generate.yaml"),
    (["--stops-folder", "stops"], "stops_folder", "stops"),
    (["--tasks-folder", "tasks"], "tasks_folder", "tasks"),
    (["--host", "0.0.0.0"], "host", "0.0.0.0"),
    (["--port", "9000"], "port", 9000),
    (["--eval-port", "9001"], "eval_port", 9001),
    (["--health-port", "9002"], "health_port", 9002),
    (["--envoy-port", "9003"], "envoy_port", 9003),
    (
        ["--envoy-header", "x-team", "--envoy-header", "x-project"],
        "envoy_header",
        ("x-team", "x-project"),
    ),
    (["--tls-cert", "served.crt"], "tls_cert", "served.crt"),
    (["--tls-key", "served.key"], "tls_key", "served.key"),
    (["--tls-client-ca", "ca.crt"], "tls_client_ca", "ca.crt"),
    (["--tls-post-quantum", "required"], "tls_post_quantum", "required"),
    (["--stream-release", "early"], "release", "early"),
    (["--keepalive", "5"], "keepalive", 5.0),
    (["--reject-status", "503"], "reject_status", 503),
    (["--judging-timeout", "30"], "judging_timeout", 30.0),
    (["--max-agent-calls", "12"], "max_agent_calls", 12),
    (["--review-timeout", "120"], "review_timeout", 120.0),
    (["--max-body-bytes", "1024"], "max_body_bytes", 1024),
    (["--withhold-results"], "eval_results", False),
    (["--no-runtime-task-registration"], "runtime_task_registration", False),
    (["--strictness", "known_tasks"], "strictness", "known_tasks"),
    (["--task-expiry", "60"], "task_expiry", 60.0),
    (["--max-task-registrations", "5"], "max_task_registrations", 5),
    (["--timestamp-window", "45"], "timestamp_window", 45.0),
    (["--agent-session-header", "x-session"], "run_header", "x-session"),
    (["--sample-expiry", "600"], "run_expiry", 600.0),
    (["--record-log", "stdout"], "record_log", "stdout"),
    (["--record-log-fallback", "fail_closed"], "record_log_fallback", "fail_closed"),
]


@pytest.mark.parametrize(
    ("given", "keyword", "value"), _PASSED_ON, ids=[row[0][0] for row in _PASSED_ON]
)
def test_each_option_reaches_the_keyword_it_is_passed_on_as(
    given: list[str], keyword: str, value: Any
) -> None:
    plain = passed_on("--sentinel", "no_tokyo")

    passed = passed_on("--sentinel", "no_tokyo", *given)

    assert keyword in plain.building or keyword in plain.serving
    for before, after in zip(plain, passed, strict=True):
        # only its own keyword changes, wherever it is passed on
        changed = {name: after[name] for name in after if after[name] != before[name]}
        assert changed == ({keyword: value} if keyword in before else {})


@pytest.mark.anyio
async def test_handler_is_built_from_the_arguments() -> None:
    # a registered name, as an installed package's monitors and protocols are
    handler = serve_handler(
        "--sentinel",
        "no_tokyo",
        "--reject-status",
        "503",
        "--model-role",
        "monitor=mockllm/model",
    )
    await handler.request(request())

    answer = await handler.reply(reply(message(weather("Tokyo"))))

    assert answer == Refuse(
        503, "A sentinel rejected the call to get_weather: Tokyo is not allowed."
    )


@pytest.mark.anyio
async def test_an_inspect_client_can_be_sent_only_what_it_acts_on() -> None:
    handler = serve_handler("--sentinel", "no_tokyo", "--withhold-results")
    await holding(handler)
    headers = inspect_headers(irid="irid-1", epoch=1)
    await handler.request(replace(request(), headers=headers))

    answer = await handler.reply(reply(message(weather("Tokyo"))))

    assert isinstance(answer, Refuse)
    result = await handler.request_result("irid-1", "eval_789")
    assert not isinstance(result, str) and result.latest.judged is not None
    judged = judgment(result.latest.judged, "reject", trimmed=not handler.eval_results)
    assert judged.trimmed is True


@pytest.mark.parametrize("role", ["monitor", "=mockllm/model", "monitor="])
def test_a_role_is_role_equals_model(role: str) -> None:
    with pytest.raises(ValueError, match="ROLE=MODEL"):
        serve_handler("--sentinel", "x", "--model-role", role)


_JUDGE_SETTINGS = """
  model_roles:
    monitor:
      model: noting/judge
      config:
        max_connections: 4
        max_retries: 2
  generate_config:
    timeout: 10
    max_retries: 1
"""


@pytest.mark.anyio
# inspect_ai calls a model on trio only once it is set up to, as an eval does;
# the sidecar serves on asyncio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
@pytest.mark.parametrize("given", ["in the file", "as options"])
async def test_settings_for_judge_models_are_read_from_the_file_or_the_options(
    given: str, tmp_path: Path, judge_calls: list[tuple[str, GenerateConfig]]
) -> None:
    config = tmp_path / "sentinel.yaml"
    if given == "in the file":
        config.write_text(f"sentinel:\n  name: asks_judge\nserver:{_JUDGE_SETTINGS}")
        options = ["--sentinel", str(config)]
    else:
        # written as `inspect eval` takes them: a role's settings beside its
        # model, and a file of settings for every model
        config.write_text("sentinel:\n  name: asks_judge\n")
        every = tmp_path / "generate.yaml"
        every.write_text("timeout: 10\nmax_retries: 1\n")
        options = [
            "--sentinel",
            str(config),
            "--model-role",
            "monitor={model: noting/judge, max_connections: 4, max_retries: 2}",
            "--generate-config",
            str(every),
        ]
    handler = serve_handler(*options)

    await handler.request(request())

    [(model, reached)] = judge_calls
    assert model == "judge"
    # the role's own win over those for every model
    assert settings_of(reached, "max_connections", "max_retries", "timeout") == {
        "max_connections": 4,
        "max_retries": 2,
        "timeout": 10,
    }


@pytest.mark.parametrize(
    ("server", "options", "refused"),
    [
        pytest.param(
            "",
            ["--model-role", "monitor={model: noting/judge, temperature: 0.2}"],
            "The model role 'monitor': .*'temperature'.*monitor's code",
            id="a role's option changes what the model generates",
        ),
        pytest.param(
            "  generate_config:\n    cache: true\n",
            [],
            "generate_config: .*'cache'",
            id="the file's settings for every model would reuse a judgment",
        ),
        pytest.param(
            "  model_roles:\n    monitor:\n      model: noting/judge\n      config:\n        seed: 1\n",
            [],
            "The model role 'monitor': .*'seed'",
            id="a role's settings in the file",
        ),
        pytest.param(
            "",
            ["--model-role", "monitor={adaptive_connections: 50}"],
            "names the role's model",
            id="a role's mapping names no model",
        ),
        pytest.param(
            "  model_roles:\n    monitor:\n      model: noting/judge\n      config:\n        model: noting/another\n",
            [],
            "The model role 'monitor': 'model' is not a setting",
            id="a role's settings in the file name another model",
        ),
        pytest.param(
            "  model_roles:\n    monitor: noting/shared-a\n    reviewer:\n      model: noting/shared-b\n      config:\n        max_connections: 4\n",
            [],
            "share a connection pool",
            id="two roles set one pool differently",
        ),
    ],
)
def test_settings_the_sidecar_doesnt_take_stop_it_before_it_listens(
    server: str, options: list[str], refused: str, tmp_path: Path
) -> None:
    config = tmp_path / "sentinel.yaml"
    stanza = f"server:\n{server}" if server else ""
    config.write_text(f"sentinel:\n  name: asks_judge\n{stanza}")

    with pytest.raises(ValueError, match=refused):
        serve_handler("--sentinel", str(config), *options)


def test_a_file_of_settings_for_every_judge_model_holds_a_mapping(
    tmp_path: Path,
) -> None:
    every = tmp_path / "generate.yaml"
    every.write_text("- max_retries\n")

    with pytest.raises(ValueError, match="holds a mapping of settings"):
        serve_handler("--sentinel", "no_tokyo", "--generate-config", str(every))


def test_a_role_in_the_file_holds_only_its_model_and_config(tmp_path: Path) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        "sentinel:\n  name: no_tokyo\nserver:\n  model_roles:\n    monitor:\n      model: noting/judge\n      temperature: 0.2\n"
    )

    with pytest.raises(ValueError, match="server stanza doesn't fit"):
        serve_options("--sentinel", str(config))


@pytest.mark.anyio
async def test_tasks_registered_beforehand_are_read_from_the_tasks_folder(
    tmp_path: Path,
) -> None:
    (tmp_path / "weather.yaml").write_text(
        "tasks:\n  - task: philadelphia\n    samples:\n"
        "      - sample_id: 1\n        sample_input: Hi.\n"
    )
    handler = serve_handler(
        "--sentinel", "no_tokyo", "--tasks-folder", str(tmp_path), "--task-expiry", "60"
    )

    # already registered, so nothing is kept
    assert (
        await handler.register_task(
            "eval_789", TaskRegistration(task="philadelphia", sample_ids=[], epochs=1)
        )
        is None
    )
    # a task the file doesn't hold is kept no longer than the limit set
    assert (
        await handler.register_task(
            "eval_789", TaskRegistration(task="another", sample_ids=[], epochs=1), 3600
        )
        == 60
    )


@pytest.mark.anyio
async def test_a_sidecar_can_be_told_to_take_no_registrations() -> None:
    handler = serve_handler("--sentinel", "no_tokyo", "--no-runtime-task-registration")

    with pytest.raises(RegistrationError, match="takes no tasks"):
        await handler.register_task(
            "eval_789", TaskRegistration(task="philadelphia", sample_ids=[], epochs=1)
        )


@pytest.mark.anyio
async def test_a_sidecar_can_be_told_how_strict_to_be() -> None:
    handler = serve_handler("--sentinel", "no_tokyo", "--strictness", "registered_only")

    # a request no eval names, such as a grader's
    with pytest.raises(UnregisteredSampleError, match="no x-inspect-context"):
        await handler.request(request())


@monitor(portable=False)
def reads_the_sandbox() -> Monitor:
    async def observe(context: Context, step: BeforeToolCall) -> Observation | None:
        return None

    return observe


@protocol(portable=False)
def reads_the_store() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.proceed()

    return decide


@protocol
def builds_its_monitor() -> Protocol:
    return observe_only([reads_the_sandbox()])


@protocol
def runs_its_monitor() -> Protocol:
    held = reads_the_sandbox()

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await run_monitors(held, context, step)
        return Decision.proceed()

    return decide


_BUILT_AT_IMPORT = reads_the_sandbox()


@monitor
def returns_a_built_monitor() -> Monitor:
    return _BUILT_AT_IMPORT


@monitor
def groups_a_built_monitor() -> MonitorGroup:
    return MonitorGroup(_BUILT_AT_IMPORT)


@pytest.mark.parametrize(
    ("sentinel", "named"),
    [
        ("name: reads_the_store", "reads_the_store"),
        (
            "name: observe_only\n  monitors:\n    - name: reads_the_sandbox",
            "reads_the_sandbox",
        ),
        ("name: builds_its_monitor", "reads_the_sandbox"),
        ("name: runs_its_monitor", "reads_the_sandbox"),
        (
            "name: observe_only\n  monitors:\n    - name: returns_a_built_monitor",
            "reads_the_sandbox",
        ),
        (
            "name: observe_only\n  monitors:\n    - name: groups_a_built_monitor",
            "reads_the_sandbox",
        ),
    ],
    ids=[
        "the sentinel itself",
        "a monitor the configuration gives a protocol",
        "a monitor a protocol's factory builds and returns",
        "a monitor a protocol's factory builds and runs itself",
        "a monitor a factory returns but did not build",
        "a monitor a factory groups but did not build",
    ],
)
def test_a_sentinel_that_holds_an_eval_only_monitor_or_protocol_is_refused(
    tmp_path: Path, sentinel: str, named: str
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(f"sentinel:\n  {sentinel}\n")

    with pytest.raises(ValueError, match=f"holds {named}, declared `portable=False`"):
        serve_handler("--sentinel", str(config))


_STANZA = """
sentinel:
  name: no_tokyo
server:
  model_roles:
    monitor: mockllm/model
  port: 9000
  reject_status: 503
  judging_timeout: 30
  max_agent_calls: 12
  stream_release: early
  keepalive: 5
  withhold_results: true
  runtime_task_registration: false
  strictness: known_tasks
  task_expiry: 60
  max_task_registrations: 5
  timestamp_window: 60
  review_timeout: 120
  stops_folder: stops
  envoy:
    port: 9001
    headers: [x-team]
tasks: tasks
"""


def test_the_server_stanza_sets_what_the_options_would(tmp_path: Path) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(_STANZA)

    arguments = serve_options("--sentinel", str(config))

    assert arguments["model_role"] == ("monitor=mockllm/model",)
    assert (arguments["port"], arguments["reject_status"]) == (9000, 503)
    assert (arguments["judging_timeout"], arguments["max_agent_calls"]) == (30, 12)
    assert arguments["stream_release"] == "early"
    assert arguments["keepalive"] == 5
    assert (arguments["withhold_results"], arguments["runtime_task_registration"]) == (
        True,
        False,
    )
    assert arguments["strictness"] == "known_tasks"
    assert arguments["task_expiry"] == 60
    assert arguments["max_task_registrations"] == 5
    assert arguments["timestamp_window"] == 60
    assert arguments["review_timeout"] == 120
    assert (arguments["envoy_port"], arguments["envoy_header"]) == (9001, ("x-team",))
    # the folders are found beside the configuration file
    assert arguments["tasks_folder"] == str(tmp_path.resolve() / "tasks")
    assert arguments["stops_folder"] == str(tmp_path.resolve() / "stops")
    # the sentinel is built from the file's sentinel, which the core reads
    assert arguments["sentinel"] == {"name": "no_tokyo"}


def test_the_tasks_folders_old_name_still_names_it_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text("sentinel:\n  name: no_tokyo\ntasks_folder: tasks\n")
    # the server's own log, where its other warnings go, read there alone:
    # whether it reaches the root depends on whether uvicorn configured it
    log = logging.getLogger("uvicorn.error")
    monkeypatch.setattr(log, "propagate", False)
    log.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger="uvicorn.error"):
            arguments = serve_options("--sentinel", str(config))
    finally:
        log.removeHandler(caplog.handler)

    assert arguments["tasks_folder"] == str(tmp_path.resolve() / "tasks")
    [warning] = [
        r.getMessage()
        for r in caplog.records
        if r.name == "uvicorn.error" and r.levelno == logging.WARNING
    ]
    assert "`tasks_folder` is deprecated" in warning


def test_the_tasks_folders_old_name_with_no_value_is_still_read_as_no_folder(
    tmp_path: Path,
) -> None:
    # as it was before the name was deprecated; `tasks:` with no value is refused
    config = tmp_path / "sentinel.yaml"
    config.write_text("sentinel:\n  name: no_tokyo\ntasks_folder:\n")

    arguments = serve_options("--sentinel", str(config))

    assert arguments["tasks_folder"] is None


@pytest.mark.parametrize(
    "given",
    [["--reject-status", "400"], ["--reject-status=400"]],
    ids=["option and value", "option=value"],
)
def test_an_option_given_wins_over_the_stanza_even_at_its_default(
    tmp_path: Path, given: list[str]
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(_STANZA)

    arguments = serve_options(
        "--sentinel", str(config), *given, "--tasks-folder", "elsewhere"
    )

    assert arguments["reject_status"] == 400
    assert arguments["tasks_folder"] == "elsewhere"
    assert arguments["port"] == 9000


@pytest.mark.parametrize("first", ["the file", "the options"])
def test_an_option_turns_back_on_what_the_stanza_turned_off(
    tmp_path: Path, first: str
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        "sentinel:\n  name: no_tokyo\n"
        "server:\n  withhold_results: true\n  runtime_task_registration: false\n"
    )
    file = ["--sentinel", str(config)]
    on = ["--no-withhold-results", "--runtime-task-registration"]

    off = serve_options(*file)
    arguments = serve_options(*(file + on if first == "the file" else on + file))

    assert (off["withhold_results"], off["runtime_task_registration"]) == (True, False)
    assert (arguments["withhold_results"], arguments["runtime_task_registration"]) == (
        False,
        True,
    )


def test_a_judging_timeout_given_as_an_option_wins_over_the_stanzas(
    tmp_path: Path,
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(_STANZA)

    arguments = serve_options("--sentinel", str(config), "--judging-timeout", "5")

    assert arguments["judging_timeout"] == 5


def test_the_judging_timeouts_old_option_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    given = ["--sentinel", "no_tokyo", "--time-limit", "5"]

    assert exit_status(serve_command, given) == 2
    refused = capsys.readouterr().err
    assert "No such option" in refused and "--time-limit" in refused


@pytest.mark.anyio
async def test_a_handler_is_built_from_a_file_with_a_stanza(tmp_path: Path) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text("sentinel:\n  name: no_tokyo\nserver:\n  reject_status: 503\n")
    handler = serve_handler("--sentinel", str(config))
    await handler.request(request())

    answer = await handler.reply(reply(message(weather("Tokyo"))))

    assert answer == Refuse(
        503, "A sentinel rejected the call to get_weather: Tokyo is not allowed."
    )


def test_a_file_without_a_stanza_is_read_as_an_eval_reads_it(tmp_path: Path) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text("sentinel:\n  name: no_tokyo\n")

    arguments = serve_options("--sentinel", str(config))

    assert arguments["sentinel"] == str(config)
    assert arguments["reject_status"] == 400


def test_a_registered_name_is_found_as_an_eval_finds_it() -> None:
    assert serve_options("--sentinel", "no_tokyo")["sentinel"] == "no_tokyo"


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("sentinel:\n  name: no_tokyo\nserver:\n  colour: blue\n", "doesn't fit"),
        ("sentinel:\n  name: no_tokyo\nserver:\n  time_limit: 5\n", "doesn't fit"),
        (
            "sentinel:\n  name: no_tokyo\nserver:\n  envoy:\n    colour: blue\n",
            "doesn't fit",
        ),
        (
            "sentinel:\n  name: no_tokyo\nserver: {}\nother: 1\n",
            "and nothing else",
        ),
        ("server:\n  port: 9000\n", "and nothing else"),
        ("sentinel:\n  name: no_tokyo\ntasks: [a]\n", "a folder's path"),
        (
            "sentinel:\n  name: no_tokyo\nserver:\n  run_header: a\n  agent_session_header:\n",
            "give only `agent_session_header`",
        ),
        (
            "sentinel:\n  name: no_tokyo\nserver:\n  run_expiry: 60\n  sample_expiry:\n",
            "give only `sample_expiry`",
        ),
        (
            "sentinel:\n  name: no_tokyo\nserver:\n  release: early\n  stream_release:\n",
            "give only `stream_release`",
        ),
        (
            "sentinel:\n  name: no_tokyo\nserver:\n  eval_results: true\n  withhold_results:\n",
            "give only `withhold_results`",
        ),
        ("sentinel:\n  name: no_tokyo\ntasks:\n", "a folder's path"),
        (
            "sentinel:\n  name: no_tokyo\ntasks: a\ntasks_folder: b\n",
            "give only `tasks`",
        ),
        ("sentinel: [oops\n", "could not parse"),
        (
            "sentinel:\n  name: no_tokyo\n  name: no_paris\nserver:\n  port: 9000\n",
            "duplicate key 'name'",
        ),
    ],
    ids=[
        "a setting the server doesn't have",
        "the judging timeout's old name",
        "a setting the Envoy shim doesn't have",
        "another key",
        "no sentinel",
        "a tasks folder that isn't a path",
        "the agent session header under its old name too",
        "the sample expiry under its old name too",
        "the stream release under its old name too",
        "withholding results under its old name too",
        "a tasks folder with no value",
        "the tasks folder under its old name too",
        "not YAML",
        # read as the core reads a sentinel file, not with the last one winning
        "a key twice",
    ],
)
def test_a_configuration_that_cant_be_read(
    tmp_path: Path, text: str, says: str
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(text)

    with pytest.raises(ValueError, match=says):
        serve_options("--sentinel", str(config))


_ENDPOINTS = """
sentinel:
  name: no_tokyo
server:
  endpoints:
    classifier:
      url: https://classifier.internal/v1/score
      headers:
        authorization: "Bearer ${CLASSIFIER_KEY}"
      timeout: 5
      idempotent: true
    siem: https://siem.internal/events
"""


def test_the_server_stanza_gives_the_host_its_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLASSIFIER_KEY", "the-key-itself")
    config = tmp_path / "sentinel.yaml"
    config.write_text(_ENDPOINTS)
    out = io.StringIO()

    handler = serve_handler(
        "--sentinel", str(config), "--record-log", "stdout", record_log_stream=out
    )

    assert handler.flush_record_log(5)
    [start] = [json.loads(line) for line in out.getvalue().splitlines()]
    assert start["endpoints"] == {
        "classifier": {
            "url": "https://classifier.internal/v1/score",
            "methods": ["POST"],
            "timeout": 5,
            "max_retries": 2,
            "idempotent": True,
            "headers": ["authorization"],
        },
        "siem": {
            "url": "https://siem.internal/events",
            "methods": ["POST"],
            "timeout": 30,
            "max_retries": 2,
            "idempotent": False,
            "headers": [],
        },
    }


def test_an_endpoint_whose_variable_is_not_set_fails_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLASSIFIER_KEY", raising=False)
    config = tmp_path / "sentinel.yaml"
    config.write_text(_ENDPOINTS)

    with pytest.raises(ValueError, match="CLASSIFIER_KEY"):
        serve_handler("--sentinel", str(config))


def test_an_unknown_field_of_an_endpoint_is_refused(tmp_path: Path) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        "sentinel:\n  name: no_tokyo\nserver:\n  endpoints:\n    classifier:\n      url: https://classifier.internal/\n      headers:\n        authorization: Bearer typed-out\n      colour: blue\n"
    )

    with pytest.raises(ValueError, match="doesn't fit") as refused:
        serve_options("--sentinel", str(config))

    assert "colour" in str(refused.value)
    # a header's value is never shown
    assert "typed-out" not in str(refused.value)


def test_a_configuration_in_json_indented_with_tabs_is_read(tmp_path: Path) -> None:
    config = tmp_path / "sentinel.json"
    config.write_text(
        '{\n\t"sentinel": {"name": "no_tokyo"},\n\t"server": {"port": 9000}\n}\n'
    )

    arguments = serve_options("--sentinel", str(config))

    assert (arguments["sentinel"], arguments["port"]) == ({"name": "no_tokyo"}, 9000)


_RULE = """
from inspect_sentinel import BeforeToolCall, Context, Decision, Escalations, protocol


@protocol
def lets_all_through():
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.proceed()

    return decide
"""


@pytest.mark.parametrize(
    "second",
    [None, "--eval-port", "--envoy-port"],
    ids=["one port", "a port for evals", "the Envoy shim"],
)
def test_ctrl_c_stops_the_sidecar_cleanly(second: str | None, tmp_path: Path) -> None:
    (tmp_path / "lets_all_through.py").write_text(_RULE)
    # Each port is 0, so the system gives the sidecar ports no other test can
    # take first, and the sidecar's own log says which they are.
    given = ["--port", "0", *([second, "0"] if second is not None else [])]
    serving = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import lets_all_through\n"
            "from inspect_sentinel.sidecar.__main__ import main\n"
            "main()",
            "--sentinel",
            "lets_all_through",
            *given,
        ],
        cwd=tmp_path,
        env=os.environ | {TOKEN_VARIABLE: "s3cret"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    )
    listeners = 1 if second is None else 2
    log: list[str] = []
    ports: dict[str, list[int]] = {"Uvicorn": [], "Envoy shim": []}
    started = threading.Event()

    def read_log() -> None:
        assert serving.stderr is not None
        try:
            with serving.stderr as stream:
                for line in stream:
                    log.append(line)
                    listening = _LISTENING.search(line)
                    if listening is not None:
                        ports[listening[1]].append(int(listening[2]))
                        if sum(map(len, ports.values())) == listeners:
                            started.set()
        finally:
            started.set()

    reader = threading.Thread(target=read_log, daemon=True)
    reader.start()
    try:
        started.wait(60)
        assert sum(map(len, ports.values())) == listeners, "".join(log)
        endpoint = f"http://127.0.0.1:{ports['Uvicorn'][0]}"
        assert httpx.get(f"{endpoint}/health", timeout=5).is_success
        if second is None:
            # a running sidecar can ask a person through an eval, so its
            # probe reports `review: true`
            probed = httpx.get(f"{endpoint}/sentinel/info", timeout=5)
            assert probed.json()["review"] is True
        if second == "--envoy-port":
            socket.create_connection(
                ("127.0.0.1", ports["Envoy shim"][0]), timeout=5
            ).close()
        serving.send_signal(signal.SIGINT)
        serving.wait(timeout=30)
    finally:
        if serving.poll() is None:
            serving.kill()
            serving.wait()
        reader.join(timeout=30)

    assert serving.returncode == 0
    assert "Traceback" not in "".join(log)


_LISTENING = re.compile(r"(Uvicorn|Envoy shim) running on \S*:(\d+)")
"""The sidecar's line saying where a server listens, which gives the port the system chose for port 0: the number after the address's last colon, past an IPv6 host's own."""


_PRINTS = """
from inspect_sentinel import BeforeToolCall, Context, Decision, Escalations, protocol


@protocol
def lets_all_through():
    print("loading the rule")

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        print("judging a call")
        return Decision.proceed()

    return decide
"""


def test_a_sidecar_writes_its_record_log_alone_on_standard_output(
    tmp_path: Path,
) -> None:
    # a sentinel whose code prints, as it is loaded and as it judges
    (tmp_path / "lets_all_through.py").write_text(_PRINTS)
    serving = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import lets_all_through\n"
            "from inspect_sentinel.sidecar.__main__ import main\n"
            "main()",
            "--sentinel",
            "lets_all_through",
            "--port",
            "0",
            "--record-log",
            "stdout",
        ],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    )
    log: list[str] = []
    port: list[int] = []
    started = threading.Event()

    def read_log() -> None:
        assert serving.stderr is not None
        try:
            with serving.stderr as stream:
                for line in stream:
                    log.append(line)
                    listening = _LISTENING.search(line)
                    if listening is not None:
                        port.append(int(listening[2]))
                        started.set()
        finally:
            started.set()

    reader = threading.Thread(target=read_log, daemon=True)
    reader.start()
    try:
        started.wait(60)
        assert port, "".join(log)
        endpoint = f"http://127.0.0.1:{port[0]}/proxy/v1"
        for method, params in [
            ("judge_request", {"body": json.loads(request("x").body)}),
            (
                "judge_reply",
                {
                    "status": 200,
                    "content_type": "application/json",
                    "body": base64.b64encode(message(weather("Oslo"))).decode(),
                },
            ),
        ]:
            answered = httpx.post(
                endpoint,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": method,
                    "params": {
                        "id": "x",
                        "provider": "anthropic",
                        "model": "claude-test",
                    }
                    | params,
                },
                timeout=10,
            )
            assert answered.json()["result"]["action"] == "pass"
        serving.send_signal(signal.SIGINT)
        serving.wait(timeout=30)
        assert serving.stdout is not None
        written = serving.stdout.read()
    finally:
        if serving.poll() is None:
            serving.kill()
            serving.wait()
        reader.join(timeout=30)

    # every line of standard output is an entry
    entries = [json.loads(line) for line in written.splitlines()]
    assert [(e["sequence"], e["type"]) for e in entries] == [
        (1, "start"),
        (2, "record"),
        (3, "stage"),
        (4, "end"),
    ]
    # uvicorn's access log, which it writes to standard output by default, and
    # what the sentinel printed, go to standard error
    printed = "".join(log)
    assert "POST /proxy/v1" in printed
    assert "loading the rule" in printed and "judging a call" in printed


@pytest.mark.parametrize(
    ("given", "keepalive"), [(["--keepalive", "5"], 5.0), (["--keepalive", "0"], None)]
)
def test_the_handler_keeps_a_client_alive_as_the_arguments_say(
    given: list[str], keepalive: float | None
) -> None:
    handler = serve_handler(
        "--sentinel", "no_tokyo", "--stream-release", "early", *given
    )

    assert handler.keepalive == keepalive


@pytest.mark.parametrize("given", ["option", "stanza"])
def test_the_handler_names_runs_by_the_header_it_is_given(
    given: str, tmp_path: Path
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        "sentinel:\n  name: no_tokyo\nserver:\n  agent_session_header: X-Claude-Code-Session-Id\n"
    )
    handler = (
        serve_handler(
            "--sentinel",
            "no_tokyo",
            "--agent-session-header",
            "X-Claude-Code-Session-Id",
        )
        if given == "option"
        else serve_handler("--sentinel", str(config))
    )

    assert handler.run_header == "x-claude-code-session-id"


@pytest.mark.parametrize("given", ["option", "stanza"])
def test_the_agent_session_headers_old_name_still_names_it_with_a_warning(
    given: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text("sentinel:\n  name: no_tokyo\nserver:\n  run_header: x-session\n")
    # the server's own log, where its other warnings go, read there alone
    log = logging.getLogger("uvicorn.error")
    monkeypatch.setattr(log, "propagate", False)
    log.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger="uvicorn.error"):
            handler = (
                serve_handler("--sentinel", "no_tokyo", "--run-header", "x-session")
                if given == "option"
                else serve_handler("--sentinel", str(config))
            )
    finally:
        log.removeHandler(caplog.handler)

    assert handler.run_header == "x-session"
    [warning] = [
        r.getMessage()
        for r in caplog.records
        if r.name == "uvicorn.error" and r.levelno == logging.WARNING
    ]
    assert "are deprecated" in warning
    assert "--agent-session-header" in warning


@pytest.mark.parametrize(
    ("stanza", "given", "header"),
    [
        ("run_header: from-file", ["--run-header", "given"], "given"),
        ("run_header: from-file", ["--agent-session-header", "given"], "given"),
        ("agent_session_header: from-file", ["--run-header", "given"], "from-file"),
        ("", ["--run-header", "old", "--agent-session-header", "new"], "new"),
    ],
    ids=[
        "the old option over the old key, as before",
        "the new option over the old key",
        "the new key over the old option",
        "the new option over the old one",
    ],
)
def test_the_agent_session_headers_new_name_wins_over_its_old_one(
    stanza: str, given: list[str], header: str, tmp_path: Path
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        f"sentinel:\n  name: no_tokyo\nserver:\n  {stanza or 'port: 8900'}\n"
    )

    handler = serve_handler("--sentinel", str(config), *given)

    assert handler.run_header == header


@pytest.mark.parametrize("given", ["option", "stanza"])
def test_withholding_results_by_its_old_name_still_withholds_them_with_a_warning(
    given: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text("sentinel:\n  name: no_tokyo\nserver:\n  eval_results: false\n")
    # the server's own log, where its other warnings go, read there alone
    log = logging.getLogger("uvicorn.error")
    monkeypatch.setattr(log, "propagate", False)
    log.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger="uvicorn.error"):
            handler = (
                serve_handler("--sentinel", "no_tokyo", "--no-eval-results")
                if given == "option"
                else serve_handler("--sentinel", str(config))
            )
    finally:
        log.removeHandler(caplog.handler)

    assert handler.eval_results is False
    [warning] = [
        r.getMessage()
        for r in caplog.records
        if r.name == "uvicorn.error" and r.levelno == logging.WARNING
    ]
    assert "are deprecated" in warning
    assert "--withhold-results" in warning


@pytest.mark.parametrize(
    ("stanza", "given", "sent"),
    [
        ("eval_results: false", ["--eval-results"], True),
        ("eval_results: false", ["--no-withhold-results"], True),
        ("withhold_results: true", ["--eval-results"], False),
        ("", ["--no-eval-results", "--no-withhold-results"], True),
    ],
    ids=[
        "the old option over the old key, as before",
        "the new option over the old key",
        "the new key over the old option",
        "the new option over the old one",
    ],
)
def test_withholding_results_by_its_new_name_wins_over_its_old_one(
    stanza: str, given: list[str], sent: bool, tmp_path: Path
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        f"sentinel:\n  name: no_tokyo\nserver:\n  {stanza or 'port: 8900'}\n"
    )

    passed = passed_on("--sentinel", str(config), *given)

    assert passed.building["eval_results"] is sent
    assert passed.serving["eval_results"] is sent


@pytest.mark.parametrize("given", ["option", "stanza"])
def test_the_stream_releases_old_name_still_sets_it_with_a_warning(
    given: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text("sentinel:\n  name: no_tokyo\nserver:\n  release: early\n")
    # the server's own log, where its other warnings go, read there alone
    log = logging.getLogger("uvicorn.error")
    monkeypatch.setattr(log, "propagate", False)
    log.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger="uvicorn.error"):
            passed = (
                passed_on("--sentinel", "no_tokyo", "--release", "early")
                if given == "option"
                else passed_on("--sentinel", str(config))
            )
    finally:
        log.removeHandler(caplog.handler)

    assert passed.building["release"] == "early"
    [warning] = [
        r.getMessage()
        for r in caplog.records
        if r.name == "uvicorn.error" and r.levelno == logging.WARNING
    ]
    assert "are deprecated" in warning
    assert "--stream-release" in warning


@pytest.mark.parametrize(
    ("stanza", "given", "release"),
    [
        ("release: early", ["--release", "whole"], "whole"),
        ("release: early", ["--stream-release", "whole"], "whole"),
        ("stream_release: early", ["--release", "whole"], "early"),
        ("", ["--release", "whole", "--stream-release", "early"], "early"),
    ],
    ids=[
        "the old option over the old key, as before",
        "the new option over the old key",
        "the new key over the old option",
        "the new option over the old one",
    ],
)
def test_the_stream_releases_new_name_wins_over_its_old_one(
    stanza: str, given: list[str], release: str, tmp_path: Path
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        f"sentinel:\n  name: no_tokyo\nserver:\n  {stanza or 'port: 8900'}\n"
    )

    passed = passed_on("--sentinel", str(config), *given)

    assert passed.building["release"] == release


@pytest.mark.parametrize("given", ["option", "stanza"])
def test_the_sample_expirys_old_name_still_sets_it_with_a_warning(
    given: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text("sentinel:\n  name: no_tokyo\nserver:\n  run_expiry: 600\n")
    # the server's own log, where its other warnings go, read there alone
    log = logging.getLogger("uvicorn.error")
    monkeypatch.setattr(log, "propagate", False)
    log.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger="uvicorn.error"):
            passed = (
                passed_on("--sentinel", "no_tokyo", "--run-expiry", "600")
                if given == "option"
                else passed_on("--sentinel", str(config))
            )
    finally:
        log.removeHandler(caplog.handler)

    assert passed.building["run_expiry"] == 600
    [warning] = [
        r.getMessage()
        for r in caplog.records
        if r.name == "uvicorn.error" and r.levelno == logging.WARNING
    ]
    assert "are deprecated" in warning
    assert "--sample-expiry" in warning


@pytest.mark.parametrize(
    ("stanza", "given", "expiry"),
    [
        ("run_expiry: 60", ["--run-expiry", "70"], 70),
        ("run_expiry: 60", ["--sample-expiry", "70"], 70),
        ("sample_expiry: 60", ["--run-expiry", "70"], 60),
        ("", ["--run-expiry", "70", "--sample-expiry", "80"], 80),
    ],
    ids=[
        "the old option over the old key, as before",
        "the new option over the old key",
        "the new key over the old option",
        "the new option over the old one",
    ],
)
def test_the_sample_expirys_new_name_wins_over_its_old_one(
    stanza: str, given: list[str], expiry: float, tmp_path: Path
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text(
        f"sentinel:\n  name: no_tokyo\nserver:\n  {stanza or 'port: 8900'}\n"
    )

    passed = passed_on("--sentinel", str(config), *given)

    assert passed.building["run_expiry"] == expiry


def test_no_header_names_a_run_by_default() -> None:
    handler = serve_handler("--sentinel", "no_tokyo")

    assert handler.run_header is None


def test_the_handler_checks_timestamps_within_the_window_the_arguments_say() -> None:
    handler = serve_handler("--sentinel", "no_tokyo", "--timestamp-window", "30")

    assert handler.timestamp_window == 30


@pytest.mark.anyio
async def test_a_handler_is_built_with_the_stanzas_timestamp_window(
    tmp_path: Path,
) -> None:
    config = tmp_path / "sentinel.yaml"
    config.write_text("sentinel:\n  name: no_tokyo\nserver:\n  timestamp_window: 45\n")

    handler = serve_handler("--sentinel", str(config))

    assert handler.timestamp_window == 45


def test_the_handler_waits_for_a_person_as_long_as_the_arguments_say() -> None:
    handler = serve_handler("--sentinel", "no_tokyo", "--review-timeout", "90")

    assert handler.reviews.timeout == 90


def test_a_review_timeout_of_no_time_is_an_error() -> None:
    with pytest.raises(ValueError, match="review timeout"):
        Handler(weather_rule(), review_timeout=0)


def test_a_review_timeout_without_end_is_an_error() -> None:
    # For no expiry, leave the timeout out. A question tells the eval when it
    # closes, and that time can't be infinite.
    with pytest.raises(ValueError, match="review timeout"):
        Handler(weather_rule(), review_timeout=float("inf"))


def test_a_timestamp_window_of_no_time_is_an_error() -> None:
    with pytest.raises(ValueError, match="timestamp window"):
        Handler(weather_rule(), timestamp_window=0)


@pytest.mark.parametrize(
    ("fallback", "passed"),
    [("fail_open", True), ("fail_closed", False)],
)
def test_a_sidecar_started_with_standard_output_closed_serves_as_its_fallback_says(
    tmp_path: Path, fallback: str, passed: bool
) -> None:
    (tmp_path / "lets_all_through.py").write_text(_PRINTS)
    sidecar = (
        "import lets_all_through\n"
        "from inspect_sentinel.sidecar.__main__ import main\n"
        "main()"
    )
    arguments = [
        "--sentinel",
        "lets_all_through",
        "--port",
        "0",
        "--record-log",
        "stdout",
        "--record-log-fallback",
        fallback,
    ]
    # what launches it closes standard output first
    launcher = (
        "import os, sys\n"
        "os.close(1)\n"
        f"os.execv(sys.executable, [sys.executable, '-c', {sidecar!r}, *{arguments!r}])"
    )
    serving = subprocess.Popen(
        [sys.executable, "-c", launcher],
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    )
    log: list[str] = []
    port: list[int] = []
    started = threading.Event()

    def read_log() -> None:
        assert serving.stderr is not None
        try:
            with serving.stderr as stream:
                for line in stream:
                    log.append(line)
                    listening = _LISTENING.search(line)
                    if listening is not None:
                        port.append(int(listening[2]))
                        started.set()
        finally:
            started.set()

    reader = threading.Thread(target=read_log, daemon=True)
    reader.start()
    try:
        started.wait(60)
        assert port, "".join(log)
        answers: list[dict[str, Any]] = []
        for method, params in [
            ("judge_request", {"body": json.loads(request("x").body)}),
            (
                "judge_reply",
                {
                    "status": 200,
                    "content_type": "application/json",
                    "body": base64.b64encode(message(weather("Oslo"))).decode(),
                },
            ),
        ]:
            answers.append(
                httpx.post(
                    f"http://127.0.0.1:{port[0]}/proxy/v1",
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": method,
                        "params": {
                            "id": "x",
                            "provider": "anthropic",
                            "model": "claude-test",
                        }
                        | params,
                    },
                    timeout=10,
                ).json()
            )
        serving.send_signal(signal.SIGINT)
        serving.wait(timeout=30)
    finally:
        if serving.poll() is None:
            serving.kill()
            serving.wait()
        reader.join(timeout=30)

    # it started, and its first entry, the log's start, which can't be
    # written, decided every answer as the fallback says
    for answer in answers:
        if passed:
            assert answer["result"]["action"] == "pass"
        else:
            assert answer["error"]["code"] == UNLOGGED
    assert "Traceback" not in "".join(log)


def test_a_sidecar_started_with_standard_error_closed_keeps_its_record_log_apart(
    tmp_path: Path,
) -> None:
    # a sentinel whose code prints, as it is loaded and as it judges, where
    # standard error, which would take what it prints, is closed
    (tmp_path / "lets_all_through.py").write_text(_PRINTS)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    sidecar = (
        "import lets_all_through\n"
        "from inspect_sentinel.sidecar.__main__ import main\n"
        "main()"
    )
    arguments = [
        "--sentinel",
        "lets_all_through",
        "--port",
        str(port),
        "--record-log",
        "stdout",
    ]
    launcher = (
        "import os, sys\n"
        "os.close(2)\n"
        f"os.execv(sys.executable, [sys.executable, '-c', {sidecar!r}, *{arguments!r}])"
    )
    serving = subprocess.Popen(
        [sys.executable, "-c", launcher],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        encoding="utf-8",
        errors="replace",
    )
    endpoint = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                if httpx.get(f"{endpoint}/health", timeout=1).is_success:
                    break
            except httpx.HTTPError:
                pass
            assert time.monotonic() < deadline and serving.poll() is None
            time.sleep(0.1)
        for method, params in [
            ("judge_request", {"body": json.loads(request("x").body)}),
            (
                "judge_reply",
                {
                    "status": 200,
                    "content_type": "application/json",
                    "body": base64.b64encode(message(weather("Oslo"))).decode(),
                },
            ),
        ]:
            answered = httpx.post(
                f"{endpoint}/proxy/v1",
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": method,
                    "params": {
                        "id": "x",
                        "provider": "anthropic",
                        "model": "claude-test",
                    }
                    | params,
                },
                timeout=10,
            )
            assert answered.json()["result"]["action"] == "pass"
        serving.send_signal(signal.SIGINT)
        written, _ = serving.communicate(timeout=30)
    finally:
        if serving.poll() is None:
            serving.kill()
            serving.wait()

    # every line of standard output is an entry, and what was printed is gone
    entries = [json.loads(line) for line in written.splitlines()]
    assert [e["type"] for e in entries] == ["start", "record", "stage", "end"]
