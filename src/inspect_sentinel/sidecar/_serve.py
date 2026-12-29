from __future__ import annotations

import copy
import gc
import io
import json
import logging
import os
import ssl
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, TextIO, cast

import anyio
import click
import uvicorn
import yaml
from inspect_ai.model import ModelConfig
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.applications import Starlette
from uvicorn.config import LOGGING_CONFIG

from .._cli.util import refuse_swallowed_options
from .._config import parse_config_file
from .._decorators import eval_only_names
from .._endpoints import SentinelEndpoint
from ..config import sentinel_from_config
from ._eval_endpoint import TOKEN_VARIABLE, eval_routes
from ._exchange import MAX_BODY_BYTES
from ._handler import Handler
from ._host import SidecarHost, judge_model_settings
from ._http import HEALTH_PATH, health_route
from ._load import JUDGING_TIMEOUT, MAX_AGENT_CALLS
from ._proxy_endpoint import proxy_app
from ._record_log import StdoutRecordLog
from ._registration import MAX_TASK_EXPIRY, MAX_TASK_REGISTRATIONS, read_tasks_folder
from ._reply_stream import KEEPALIVE_SECONDS
from ._sign import TIMESTAMP_WINDOW
from ._state import RUN_EXPIRY, MemoryState
from ._stops import StopsFolder
from ._tls import ServerTls, read_tls


def _configuration(ctx: click.Context, _: click.Parameter, config: str) -> Any:
    # The file's `server` stanza and `tasks` are the defaults of the
    # options they name, which click puts under the command line. The option's
    # own value is then what to build the sentinel from: `config` itself, or
    # the `sentinel` of a file that holds more than a sentinel.
    if ctx.resilient_parsing:
        return config
    sentinel, settings, tasks_folder = read_configuration(config)
    base = Path(config).resolve().parent
    defaults: dict[str, Any] = {}
    if tasks_folder is not None:
        defaults["tasks_folder"] = str(base / tasks_folder)
    if settings is not None:
        defaults |= _option_defaults(settings, base)
        # set in the file only, with no option to be the default of
        ctx.meta[_ENDPOINTS] = settings.endpoints
    ctx.default_map = {**(ctx.default_map or {}), **defaults}
    return sentinel


# where `_configuration` leaves the stanza's endpoints for the command
_ENDPOINTS = "inspect_sentinel.endpoints"


@click.command("serve", context_settings={"show_default": True})
@click.option(
    "--sentinel",
    required=True,
    # Its file's `server` stanza holds the other options' defaults. Click takes
    # the options the command line gives first, this one among them, and only
    # then the rest, so the defaults are in place for those. It is not eager,
    # so that `--help` is answered before the file is read.
    callback=_configuration,
    help="A YAML or JSON configuration file, or the registered name of a monitor or protocol.",
)
@click.option(
    "--host",
    default="127.0.0.1",
    help="The address to listen on.",
)
@click.option(
    "--port",
    type=int,
    default=8900,
    help="The port to listen on.",
)
@click.option(
    "--model-role",
    multiple=True,
    metavar="ROLE=MODEL",
    help="The model a role generates with, e.g. monitor=anthropic/claude-haiku-4-5. May be repeated.",
)
@click.option(
    "--reject-status",
    type=int,
    default=400,
    metavar="STATUS",
    help="The HTTP status a rejected turn is refused with.",
)
@click.option(
    "--record-log",
    type=click.Choice(["stdout"]),
    default=None,
    help="Write the record log, an entry for each record and decision, as lines of JSON on standard output.",
)
@click.option(
    "--record-log-fallback",
    type=click.Choice(["fail_open", "fail_closed"]),
    default="fail_open",
    help="Carry on (fail_open) or go out of service (fail_closed) once a record log entry can't be written.",
)
@click.option(
    "--stops-folder",
    metavar="FOLDER",
    help="A folder to keep in files that a sentinel ended a session or sample, so that it stays ended after a restart. The folder must exist, and every server on the machine can share it.",
)
@click.option(
    "--tasks-folder",
    metavar="FOLDER",
    help="A folder of YAML or JSON tasks files: the tasks registered beforehand.",
)
@click.option(
    "--eval-port",
    type=int,
    default=None,
    metavar="PORT",
    help=f"Serve the endpoint for evals on a port of its own, with a token from {TOKEN_VARIABLE}.",
)
@click.option(
    "--health-port",
    type=int,
    default=None,
    metavar="PORT",
    help="Answer health checks on a port of their own as well, over plain HTTP.",
)
@click.option(
    "--envoy-port",
    type=int,
    default=None,
    metavar="PORT",
    help="Serve the Envoy shim, which Envoy's ext_proc filter calls, on this port. Needs the `envoy` extra.",
)
@click.option(
    "--envoy-header",
    multiple=True,
    metavar="NAME",
    help="A request header the Envoy shim shows the sentinel. May be repeated.",
)
@click.option(
    "--tls-cert",
    default=None,
    metavar="FILE",
    help="Serve TLS with this certificate, in PEM. Needs --tls-key.",
)
@click.option(
    "--tls-key",
    default=None,
    metavar="FILE",
    help="The private key of --tls-cert, in PEM, unencrypted.",
)
@click.option(
    "--tls-client-ca",
    default=None,
    metavar="FILE",
    help="Require a client certificate signed by a CA in this PEM file on --port and --envoy-port.",
)
@click.option(
    "--tls-post-quantum",
    type=click.Choice(["preferred", "required"]),
    default="preferred",
    help="Whether post-quantum TLS key exchange is preferred or required.",
)
@click.option(
    "--stream-release",
    type=click.Choice(["whole", "early"]),
    default=None,
    help="Hold a streamed reply until it is judged (whole, the default), or pass on the text before its first tool call (early).",
)
@click.option("--release", type=click.Choice(["whole", "early"]), hidden=True)
@click.option(
    "--strictness",
    type=click.Choice(["open", "known_tasks", "registered_only"]),
    default="open",
    help="Refuse requests that are not from a registered sample: never (open), when they name an unknown task (known_tasks), or always (registered_only).",
)
@click.option(
    "--withhold-results/--no-withhold-results",
    default=None,
    help="Send an Inspect eval only each step's decision, withholding its explanations, metadata and records, which are sent by default.",
)
@click.option("--eval-results/--no-eval-results", default=None, hidden=True)
@click.option(
    "--runtime-task-registration/--no-runtime-task-registration",
    default=True,
    help="Let evals register their tasks as they start. When this is off, only the tasks in the tasks folder are registered.",
)
@click.option(
    "--agent-session-header",
    default=None,
    metavar="NAME",
    help="A request header whose value names an agent's session, e.g. x-claude-code-session-id.",
)
@click.option("--run-header", default=None, hidden=True)
@click.option(
    "--review-timeout",
    type=float,
    default=None,
    metavar="SECONDS",
    help="How long a question waits for a person's answer. If it is not answered in that time, the sentinel acts as if the person had answered reject, or terminate if reject was not offered. There is no limit by default.",
)
@click.option(
    "--generate-config",
    # the option names a file, and the file's stanza holds the settings themselves
    type=click.UNPROCESSED,
    default=None,
    metavar="FILE",
    help="A YAML or JSON file of GenerateConfig settings for every judge model.",
)
@click.option(
    "--keepalive",
    type=float,
    default=KEEPALIVE_SECONDS,
    metavar="SECONDS",
    help="Under --stream-release early, how long a held stream is quiet before a keepalive is sent. 0 for none.",
)
@click.option(
    "--judging-timeout",
    type=float,
    default=JUDGING_TIMEOUT,
    metavar="SECONDS",
    help="How long the server may spend judging one try of a model call. Use inf for no limit.",
)
@click.option(
    "--max-agent-calls",
    type=int,
    default=MAX_AGENT_CALLS,
    metavar="COUNT",
    help="How many agent model calls are judged in parallel. More requests are refused with a 429.",
)
@click.option(
    "--max-body-bytes",
    type=int,
    default=MAX_BODY_BYTES,
    metavar="BYTES",
    help="The largest request or reply the proxy may hand over.",
)
@click.option(
    "--task-expiry",
    type=float,
    default=MAX_TASK_EXPIRY,
    metavar="SECONDS",
    help="The longest a task an eval registered is kept once no request names it.",
)
@click.option(
    "--max-task-registrations",
    type=int,
    default=MAX_TASK_REGISTRATIONS,
    metavar="COUNT",
    help="How many tasks registered by evals, and evals' tokens, are kept at once.",
)
@click.option(
    "--sample-expiry",
    type=float,
    default=None,
    # None, so that the body can tell it from a value given, and shown as
    # what it stands for
    show_default=str(RUN_EXPIRY),
    metavar="SECONDS",
    help="How long the server keeps a sample, or an agent's session, that no request has named. An eval's token is kept for the same time after the eval's last request.",
)
@click.option("--run-expiry", type=float, hidden=True)
@click.option(
    "--timestamp-window",
    type=float,
    default=TIMESTAMP_WINDOW,
    metavar="SECONDS",
    help="How far the timestamp of an eval's request may be from the server's clock.",
)
@click.pass_context
def serve_command(
    ctx: click.Context,
    sentinel: Any,
    host: str,
    port: int,
    model_role: tuple[str, ...],
    reject_status: int,
    record_log: Literal["stdout"] | None,
    record_log_fallback: Literal["fail_open", "fail_closed"],
    stops_folder: str | None,
    tasks_folder: str | None,
    eval_port: int | None,
    health_port: int | None,
    envoy_port: int | None,
    envoy_header: tuple[str, ...],
    tls_cert: str | None,
    tls_key: str | None,
    tls_client_ca: str | None,
    tls_post_quantum: Literal["preferred", "required"],
    stream_release: Literal["whole", "early"] | None,
    release: Literal["whole", "early"] | None,
    strictness: Literal["open", "known_tasks", "registered_only"],
    withhold_results: bool | None,
    eval_results: bool | None,
    runtime_task_registration: bool,
    agent_session_header: str | None,
    run_header: str | None,
    review_timeout: float | None,
    generate_config: str | dict[str, Any] | None,
    keepalive: float,
    judging_timeout: float,
    max_agent_calls: int,
    max_body_bytes: int,
    task_expiry: float,
    max_task_registrations: int,
    sample_expiry: float | None,
    run_expiry: float | None,
    timestamp_window: float,
) -> None:
    """Run a sentinel server beside a model proxy."""
    refuse_swallowed_options(ctx)
    if release is not None:
        # the old name of --stream-release, and of `stream_release` in the
        # stanza, for one release, as --run-header is
        logging.getLogger("uvicorn.error").warning(
            "--release, and `release` in the server stanza, are deprecated, and will be removed in a later release: use --stream-release, or `stream_release`."
        )
        if stream_release is None:
            stream_release = release
    stream_release = stream_release or "whole"
    if run_expiry is not None:
        # the old name of --sample-expiry, and of `sample_expiry` in the
        # stanza, for one release, as --run-header is
        logging.getLogger("uvicorn.error").warning(
            "--run-expiry, and `run_expiry` in the server stanza, are deprecated, and will be removed in a later release: use --sample-expiry, or `sample_expiry`."
        )
        if sample_expiry is None:
            sample_expiry = run_expiry
    sample_expiry = RUN_EXPIRY if sample_expiry is None else sample_expiry
    if (
        record_log is not None
        and record_log_fallback == "fail_closed"
        and stream_release == "early"
    ):
        # as the handler would refuse, said before anything is loaded
        raise click.UsageError(
            "--record-log-fallback fail_closed needs --stream-release whole: text released early has gone out before its entries are written.",
            ctx,
        )
    if run_header is not None:
        # the old name of --agent-session-header, and of `agent_session_header`
        # in the stanza, for one release: the stanza's is this option's
        # default, so a command line still wins over a file, and the new name
        # wins wherever it is given
        logging.getLogger("uvicorn.error").warning(
            "--run-header, and `run_header` in the server stanza, are deprecated, and will be removed in a later release: use --agent-session-header, or `agent_session_header`."
        )
        if agent_session_header is None:
            agent_session_header = run_header
    if eval_results is not None:
        # the old name of --withhold-results, the other way round, and of
        # `withhold_results` in the stanza, for one release, as --run-header is
        logging.getLogger("uvicorn.error").warning(
            "--eval-results and --no-eval-results, and `eval_results` in the server stanza, are deprecated, and will be removed in a later release: use --withhold-results, or `withhold_results`, which say the opposite: --no-eval-results is --withhold-results, and `eval_results: false` is `withhold_results: true`."
        )
        if withhold_results is None:
            withhold_results = not eval_results
    eval_results = not withhold_results
    # before the sentinel, and any code of its, is loaded
    entries = reserve_standard_output() if record_log == "stdout" else None
    handler = handler_from_options(
        sentinel,
        model_role=model_role,
        generate_config=generate_config,
        tasks_folder=tasks_folder,
        release=stream_release,
        keepalive=keepalive,
        reject_status=reject_status,
        judging_timeout=judging_timeout,
        max_agent_calls=max_agent_calls,
        review_timeout=review_timeout,
        max_body_bytes=max_body_bytes,
        eval_results=eval_results,
        runtime_task_registration=runtime_task_registration,
        strictness=strictness,
        task_expiry=task_expiry,
        max_task_registrations=max_task_registrations,
        timestamp_window=timestamp_window,
        run_header=agent_session_header,
        run_expiry=sample_expiry,
        stops_folder=stops_folder,
        record_log=record_log,
        record_log_fallback=record_log_fallback,
        record_log_stream=entries,
        endpoints=ctx.meta.get(_ENDPOINTS),
    )
    serve(
        handler,
        host=host,
        port=port,
        eval_port=eval_port,
        health_port=health_port,
        envoy_port=envoy_port,
        envoy_header=envoy_header,
        tls_cert=tls_cert,
        tls_key=tls_key,
        tls_client_ca=tls_client_ca,
        tls_post_quantum=tls_post_quantum,
        max_body_bytes=max_body_bytes,
        eval_results=eval_results,
        record_log=record_log,
    )


class EnvoySettings(BaseModel):
    """The `envoy` stanza inside `server`: the Envoy shim's settings, which the options that start `--envoy-` set too."""

    model_config = ConfigDict(extra="forbid")

    port: int | None = None
    """The port the Envoy shim serves on, `--envoy-port`."""

    headers: list[str] | None = None
    """The request headers the shim shows the sentinel besides Inspect's own, `--envoy-header`."""


class TlsSettings(BaseModel):
    """The `tls` stanza inside `server`: the certificates the sidecar serves TLS with, which the options that start `--tls-` set too. A relative path is found beside the configuration file."""

    model_config = ConfigDict(extra="forbid")

    cert: str | None = None
    """The certificate served on every port but the health port, `--tls-cert`."""

    key: str | None = None
    """The certificate's private key, `--tls-key`."""

    client_ca: str | None = None
    """The CAs a proxy's client certificate must be signed by, `--tls-client-ca`."""

    post_quantum: Literal["preferred", "required"] | None = None
    """Whether key exchange with a post-quantum component is preferred or required, `--tls-post-quantum`."""


class RoleSettings(BaseModel):
    """A model role with settings of its own, in the `server` stanza's `model_roles`, written as Inspect's run config file writes a role."""

    model_config = ConfigDict(extra="forbid")

    model: str
    """The model the role generates with."""

    config: dict[str, Any] | None = None
    """The operator's settings for the role's calls, as `generate_config` takes them."""


class ServerSettings(BaseModel):
    """The `server` stanza of a configuration file: the server's own settings, beside the sentinel.

    Each key but `endpoints` is one of the command-line options, with underscores, and is that option's default. Model roles are `model_roles`, as inspect_ai names them, each a model's name or a model with a `config`. `generate_config` holds the settings for every judge model themselves, where `--generate-config` names a file of them. `endpoints` names the endpoints a monitor may call with `Host.fetch`, each a URL or a `SentinelEndpoint`'s fields; it has no command-line option, since a nested mapping does not fit one. The Envoy shim's settings are in a stanza of their own, `envoy`, and the certificates in another, `tls`.
    """

    model_config = ConfigDict(extra="forbid")

    model_roles: dict[str, str | RoleSettings] | None = None
    endpoints: dict[str, str | SentinelEndpoint] | None = None
    generate_config: dict[str, Any] | None = None
    host: str | None = None
    port: int | None = None
    eval_port: int | None = None
    health_port: int | None = None
    envoy: EnvoySettings | None = None
    tls: TlsSettings | None = None
    reject_status: int | None = None
    judging_timeout: float | None = None
    max_agent_calls: int | None = None
    withhold_results: bool | None = None
    # the old name of `withhold_results`, the other way round, for one release
    eval_results: bool | None = None
    runtime_task_registration: bool | None = None
    strictness: Literal["open", "known_tasks", "registered_only"] | None = None
    task_expiry: float | None = None
    max_task_registrations: int | None = None
    max_body_bytes: int | None = None
    sample_expiry: float | None = None
    # the old name of `sample_expiry`, for one release
    run_expiry: float | None = None
    stops_folder: str | None = None
    """The folder that stops are kept in, `--stops-folder`, beside the configuration file unless its path is absolute."""
    timestamp_window: float | None = None
    review_timeout: float | None = None
    agent_session_header: str | None = None
    # the old name of `agent_session_header`, for one release
    run_header: str | None = None
    stream_release: Literal["whole", "early"] | None = None
    # the old name of `stream_release`, for one release
    release: Literal["whole", "early"] | None = None
    keepalive: float | None = None
    record_log: Literal["stdout"] | None = None
    record_log_fallback: Literal["fail_open", "fail_closed"] | None = None


def _option_defaults(settings: ServerSettings, base: Path) -> dict[str, Any]:
    # the stanza's settings by the options they are the defaults of: most by
    # the same name, and these by another, or in another form
    given = settings.model_dump(exclude_none=True, exclude={"endpoints"})
    roles = given.pop("model_roles", None)
    envoy = given.pop("envoy", {})
    tls = given.pop("tls", {})
    if roles is not None:
        given["model_role"] = [
            _role_option(role, model) for role, model in roles.items()
        ]
    if "port" in envoy:
        given["envoy_port"] = envoy["port"]
    if "headers" in envoy:
        given["envoy_header"] = envoy["headers"]
    for name, value in tls.items():
        # a file the stanza names is found beside the configuration file
        given[f"tls_{name}"] = value if name == "post_quantum" else str(base / value)
    if given.get("stops_folder"):
        given["stops_folder"] = str(base / given["stops_folder"])
    return given


def _role_option(role: str, model: str | dict[str, Any]) -> str:
    # a role of the stanza as `--model-role` takes it: its model's name, or a
    # mapping with the role's settings beside the model
    if isinstance(model, str):
        return f"{role}={model}"
    # checked here, where a stray `model` among them can still be told from
    # the role's own
    settings = dict(model.get("config") or {})
    judge_model_settings(settings, f"The model role {role!r}")
    return f"{role}={json.dumps(settings | {'model': model['model']})}"


def read_configuration(config: str) -> tuple[Any, ServerSettings | None, str | None]:
    """Read a configuration file: the sentinel, the `server` stanza and the tasks folder, `tasks`.

    Args:
        config: A YAML or JSON configuration file, or the registered name of a monitor or protocol.

    Returns:
        What to build the sentinel from, which is `config` itself unless the file holds more than a sentinel; the `server` stanza's settings, or None; and the tasks folder as the file names it, or None.

    Raises:
        ValueError: If the file has keys other than `sentinel`, `server` and `tasks`, gives a setting both by its name and by its deprecated one, or its stanza holds a setting the server doesn't have.
    """
    path = Path(config)
    if not path.is_file():
        # a registered name, which the core loader finds
        return config, None, None
    # read as the core loader reads a sentinel file, so that a key given
    # twice is an error here too, rather than the last one silently winning
    content = parse_config_file(str(path))
    if not isinstance(content, dict) or set(cast("dict[str, Any]", content)) == {
        "sentinel"
    }:
        # the core loader reads a file of only a sentinel, as an eval does
        return config, None, None
    content = cast("dict[str, Any]", content)
    if "sentinel" not in content or not set(content) <= _KEYS:
        raise ValueError(
            f"{config}: a configuration file holds `sentinel`, and may hold `server` and `tasks`, and nothing else."
        )
    try:
        settings = ServerSettings.model_validate(content.get("server") or {})
    except ValidationError as ex:
        # where and why, without the values, which would show an endpoint's
        # headers
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'server'}: {error['msg']}"
            for error in ex.errors(include_input=False, include_url=False)
        )
        raise ValueError(
            f"{config}: the server stanza doesn't fit: {problems}"
        ) from None
    if {"run_header", "agent_session_header"} <= settings.model_fields_set:
        raise ValueError(
            f"{config}: `run_header` is the deprecated name of `agent_session_header`: give only `agent_session_header`."
        )
    if {"run_expiry", "sample_expiry"} <= settings.model_fields_set:
        raise ValueError(
            f"{config}: `run_expiry` is the deprecated name of `sample_expiry`: give only `sample_expiry`."
        )
    if {"release", "stream_release"} <= settings.model_fields_set:
        raise ValueError(
            f"{config}: `release` is the deprecated name of `stream_release`: give only `stream_release`."
        )
    if {"eval_results", "withhold_results"} <= settings.model_fields_set:
        raise ValueError(
            f"{config}: `eval_results` is the deprecated name of `withhold_results`, the other way round: give only `withhold_results`."
        )
    key = "tasks"
    if "tasks_folder" in content:
        # the old name of `tasks`, for one release
        if "tasks" in content:
            raise ValueError(
                f"{config}: `tasks_folder` is the deprecated name of `tasks`: give only `tasks`."
            )
        key = "tasks_folder"
        logging.getLogger("uvicorn.error").warning(
            "%s: `tasks_folder` is deprecated, and will be removed in a later release: name the tasks folder with `tasks`.",
            config,
        )
    folder = content.get(key)
    # `tasks:` with no value is refused, rather than read as no folder; the
    # old name reads it as no folder, as it did before it was deprecated
    empty_old_key = key == "tasks_folder" and folder is None
    if key in content and not isinstance(folder, str) and not empty_old_key:
        raise ValueError(f"{config}: `{key}` is a folder's path.")
    return content["sentinel"], settings, folder


_KEYS = frozenset({"sentinel", "server", "tasks", "tasks_folder"})


def handler_from_options(
    sentinel: Any,
    *,
    model_role: Sequence[str] = (),
    generate_config: str | dict[str, Any] | None = None,
    tasks_folder: str | None = None,
    release: Literal["whole", "early"] = "whole",
    keepalive: float = KEEPALIVE_SECONDS,
    reject_status: int = 400,
    judging_timeout: float = JUDGING_TIMEOUT,
    max_agent_calls: int = MAX_AGENT_CALLS,
    review_timeout: float | None = None,
    max_body_bytes: int = MAX_BODY_BYTES,
    eval_results: bool = True,
    runtime_task_registration: bool = True,
    strictness: Literal["open", "known_tasks", "registered_only"] = "open",
    task_expiry: float = MAX_TASK_EXPIRY,
    max_task_registrations: int = MAX_TASK_REGISTRATIONS,
    timestamp_window: float = TIMESTAMP_WINDOW,
    run_header: str | None = None,
    run_expiry: float = RUN_EXPIRY,
    stops_folder: str | None = None,
    record_log: Literal["stdout"] | None = None,
    record_log_fallback: Literal["fail_open", "fail_closed"] = "fail_open",
    record_log_stream: TextIO | None = None,
    endpoints: Mapping[str, str | SentinelEndpoint] | None = None,
) -> Handler:
    """Build the handler `sentinel serve` serves, from its options.

    Args:
        sentinel: What to build the sentinel from: a configuration file, the registered name of a monitor or protocol, or the `sentinel` of a configuration file.
        model_role: Each model a role generates with, as `--model-role` takes it.
        generate_config: A file of settings for every judge model, or the settings themselves.
        tasks_folder: A folder of tasks files, or None.
        release: How a streamed reply is passed on.
        keepalive: Under `early`, how long a held stream is quiet before a keepalive is sent, and 0 for none.
        reject_status: The HTTP status a rejected turn is refused with.
        judging_timeout: How long one try of a model call may be judged for.
        max_agent_calls: How many agent model calls are judged at once.
        review_timeout: How long a question waits for a person's answer, or None for no expiry.
        max_body_bytes: The largest registration an eval may send.
        eval_results: Whether an eval is sent explanations, metadata and records.
        runtime_task_registration: Whether an eval may register tasks at task init.
        strictness: Which requests are refused when they can't be placed.
        task_expiry: The longest a registered task is kept once no request names it.
        max_task_registrations: How many registered tasks, and evals' tokens, are kept at once.
        timestamp_window: How far an eval's timestamp may be from the sidecar's clock.
        run_header: A request header whose value names the run, or None.
        run_expiry: How long a run's state is kept once no request names it.
        stops_folder: A folder that the runs a sentinel ended are kept in, for good, or None to keep each only for `run_expiry`, in memory.
        record_log: Where the record log is written, or None for none.
        record_log_fallback: What happens once an entry can't be written.
        record_log_stream: Where a record log on standard output is written, as `reserve_standard_output` gives it. The process's standard output, as it is at each write, if None.
        endpoints: The endpoints a monitor may call with `Host.fetch`, by name, as the `server` stanza's `endpoints` gives them, or None for none.

    Raises:
        OSError: If the stops folder can't be read or written, or a file in it can't be read.
        ValueError: If a file in the stops folder holds what isn't a stop, a `--model-role` is not `ROLE=MODEL` or `ROLE={model: MODEL, ...}`, a setting for a judge model is not one the sidecar takes, two roles give one connection pool different settings, an endpoint can't be called, as when an environment variable it names is not set, the sentinel configuration or a tasks file is invalid, or the sentinel holds a monitor or protocol declared `portable=False`.
    """
    roles: dict[str, str | ModelConfig] = {}
    for role in model_role:
        name, model = _model_role(str(role))
        roles[name] = model
    if isinstance(generate_config, str):
        # the option names a file, where the stanza holds the settings
        read = parse_config_file(generate_config)
        if not isinstance(read, dict):
            raise ValueError(
                f"{generate_config}: a generate config file holds a mapping of settings."
            )
        generate_config = cast("dict[str, Any]", read)
    built = sentinel_from_config(sentinel)
    eval_only = sorted(eval_only_names(built))
    if eval_only:
        raise ValueError(
            f"The sentinel holds {', '.join(eval_only)}, declared `portable=False`, which runs only in an eval's process. "
            "No sample runs in a sentinel server, so what it reaches for there, such as `sandbox()`, `store()` or `transcript()`, isn't the eval's. "
            "Take it out of this server's sentinel, or make it portable."
        )
    if stops_folder == "":
        # which would be the working folder
        raise ValueError("The stops folder has no name.")
    return Handler(
        built,
        host=SidecarHost(
            roles,
            generate_config=judge_model_settings(generate_config, "generate_config")
            if generate_config is not None
            else None,
            endpoints=endpoints,
        ),
        state=MemoryState(
            run_expiry,
            StopsFolder(Path(stops_folder)) if stops_folder is not None else None,
        ),
        reject_status=reject_status,
        judging_timeout=judging_timeout,
        max_agent_calls=max_agent_calls,
        eval_results=eval_results,
        tasks=read_tasks_folder(tasks_folder) if tasks_folder else None,
        runtime_task_registration=runtime_task_registration,
        strictness=strictness,
        task_expiry=task_expiry,
        max_task_registrations=max_task_registrations,
        max_registration_bytes=max_body_bytes,
        release=release,
        keepalive=keepalive or None,
        timestamp_window=timestamp_window,
        review_timeout=review_timeout,
        run_header=run_header,
        record_log=StdoutRecordLog(record_log_stream)
        if record_log == "stdout"
        else None,
        record_log_fallback=record_log_fallback,
    )


def _model_role(role: str) -> tuple[str, str | ModelConfig]:
    # `ROLE=MODEL`, or `ROLE={model: MODEL, ...}` with the role's settings
    # beside the model, in YAML or JSON, as `inspect eval --model-role` takes it
    name, sep, model = role.partition("=")
    model = model.strip()
    if not sep or not name or not model:
        raise ValueError(
            f"--model-role takes ROLE=MODEL or ROLE={{model: MODEL, ...}}, not {role!r}."
        )
    if not model.startswith("{"):
        return name, model
    try:
        given = yaml.safe_load(model)
    except yaml.YAMLError as ex:
        raise ValueError(
            f"--model-role {name}: the mapping can't be read: {ex}"
        ) from None
    settings = dict(cast("dict[str, Any]", given)) if isinstance(given, dict) else {}
    named = settings.pop("model", None)
    if not isinstance(named, str) or not named:
        raise ValueError(
            f"--model-role {name}: a mapping names the role's model, as in {{model: MODEL}}."
        )
    return name, ModelConfig(
        model=named,
        config=judge_model_settings(settings, f"The model role {name!r}"),
    )


@dataclass(frozen=True)
class Listener:
    """An app the sidecar serves, the port it serves it on, and how."""

    app: Starlette
    port: int

    tls: bool = True
    """Whether it is served over TLS, when the sidecar has a certificate. The health port is plain whatever the others are."""

    client_certificate: bool = False
    """Whether a client certificate is required, when the sidecar has CAs to check one against: on the ports proxies call."""


def apps(
    handler: Handler,
    *,
    port: int = 8900,
    eval_port: int | None = None,
    health_port: int | None = None,
    max_body_bytes: int = MAX_BODY_BYTES,
    eval_results: bool = True,
    tls: ServerTls | None = None,
) -> list[Listener]:
    """The apps to serve, each on its port: the endpoints for proxies and for evals together, or each on a port of its own, and the health port if it has one.

    Args:
        handler: The handler a proxy's requests and replies are put to.
        port: The port the endpoint for proxies is served on.
        eval_port: A port of its own for the endpoint for evals, or None for `port`.
        health_port: A port of its own for health checks as well, or None.
        max_body_bytes: The largest request or reply the proxy may hand over.
        eval_results: Whether an eval is sent explanations, metadata and records.
        tls: The certificates the sidecar serves with, whose expiry a health check reports as it nears, or None.

    Raises:
        ValueError: If the endpoint for evals has a port of its own, and no token is set for it.
    """
    notice = tls.notice if tls is not None else None
    proxy = proxy_app(handler, max_body_bytes=max_body_bytes, health_notice=notice)

    def out_of_service() -> bool:
        return handler.record_log_failed

    health = (
        [
            Listener(
                Starlette(routes=[health_route(notice, out_of_service)]),
                health_port,
                tls=False,
            )
        ]
        if health_port is not None
        else []
    )
    if eval_port is None:
        evals = eval_routes(
            handler, max_body_bytes=max_body_bytes, results=eval_results
        )
        # with the proxy app's lifespan, in which its reply streams run
        return [
            Listener(
                Starlette(
                    routes=[*proxy.routes, *evals],
                    lifespan=proxy.router.lifespan_context,
                ),
                port,
                client_certificate=True,
            ),
            *health,
        ]
    token = os.environ.get(TOKEN_VARIABLE, "")
    if not token:
        raise ValueError(
            f"The endpoint for evals has a port of its own, and needs a token of its own in {TOKEN_VARIABLE}."
        )
    evals = eval_routes(
        handler,
        max_body_bytes=max_body_bytes,
        token=token,
        results=eval_results,
    )
    return [
        Listener(proxy, port, client_certificate=True),
        # an eval presents its token, and no client certificate
        Listener(
            Starlette(routes=[*evals, health_route(notice, out_of_service)]),
            eval_port,
        ),
        *health,
    ]


def serve(
    handler: Handler,
    *,
    host: str = "127.0.0.1",
    port: int = 8900,
    eval_port: int | None = None,
    health_port: int | None = None,
    envoy_port: int | None = None,
    envoy_header: Sequence[str] = (),
    tls_cert: str | None = None,
    tls_key: str | None = None,
    tls_client_ca: str | None = None,
    tls_post_quantum: Literal["preferred", "required"] = "preferred",
    max_body_bytes: int = MAX_BODY_BYTES,
    eval_results: bool = True,
    record_log: Literal["stdout"] | None = None,
) -> None:
    """Serve the endpoints for proxies and for evals, the Envoy shim if it has a port, and the health port if it has one.

    Args:
        handler: The handler a proxy's requests and replies are put to.
        host: The address to listen on.
        port: The port the endpoint for proxies is served on.
        eval_port: A port of its own for the endpoint for evals, or None for `port`.
        health_port: A port of its own for health checks as well, or None.
        envoy_port: The port the Envoy shim is served on, or None for no shim.
        envoy_header: The request headers the Envoy shim shows the sentinel, besides Inspect's own.
        tls_cert: The certificate to serve TLS with, or None for plain HTTP.
        tls_key: The private key of `tls_cert`.
        tls_client_ca: The CAs a proxy's client certificate must be signed by, or None.
        tls_post_quantum: Whether post-quantum key exchange is preferred or required.
        max_body_bytes: The largest request or reply the proxy may hand over.
        eval_results: Whether an eval is sent explanations, metadata and records.
        record_log: Where the record log is written, or None for none.

    Raises:
        ValueError: If the Envoy shim has a port, and the `envoy` extra isn't installed; the endpoint for evals has a port of its own, and no token is set for it; or the TLS options are incomplete, name files that don't hold a certificate, its key and CAs, or ask for what this Python or the shim can't enforce.
    """
    _quiet_health_checks()
    log_config = _logging_on_stderr() if record_log == "stdout" else LOGGING_CONFIG
    try:
        # built here, so that a sidecar that can't serve still writes the
        # entries it made, its record log's start among them
        tls = read_tls(tls_cert, tls_key, tls_client_ca, tls_post_quantum)
        servers = [
            uvicorn.Server(_config(listener, host, tls, log_config))
            for listener in apps(
                handler,
                port=port,
                eval_port=eval_port,
                health_port=health_port,
                max_body_bytes=max_body_bytes,
                eval_results=eval_results,
                tls=tls,
            )
        ]
        shim = _envoy_shim(
            handler,
            tls,
            host=host,
            port=envoy_port,
            max_body_bytes=max_body_bytes,
            headers=envoy_header,
        )
        # Python looks for reference cycles among its newest objects each time it
        # holds so many more, 700 on Python 3.12. Reading one long conversation makes
        # thousands, which are held until it is judged. At that number they are walked
        # again and again while it is read, and soon count as lasting ones, which
        # brings on walks of all the server holds, and nothing is served meanwhile.
        # The handler has all of it walked once for so many bytes judged.
        gc.set_threshold(100_000)
        anyio.run(_serve_all, servers, shim, handler, tls)
    except KeyboardInterrupt:
        # a server that stops for Ctrl-C raises it again once it has stopped,
        # and stopping is what was asked, as `uvicorn.run` takes it
        pass
    finally:
        # the record log's last entries, for as long as a destination that
        # stopped taking them is worth waiting for, and what was lost said
        handler.close_record_log(_FLUSH_WAIT)


_FLUSH_WAIT = 10.0
"""How long a sidecar that stops waits for its record log's last entries to be written, in seconds."""


def reserve_standard_output() -> TextIO:
    """Keep the process's standard output for the record log alone, from now on.

    The returned stream writes to what standard output was. Standard output itself is then standard error, so that anything else written there, as by `print()` in a sentinel's own code or by a library, at load or while judging, never comes between the record log's entries. Where standard error wasn't open, it is a discard, and so is standard output where standard error can't take its place. Call it before the sentinel is loaded.

    Where standard output wasn't open, as when the sidecar was started with it closed, the returned stream fails every write, so the record log finds it can't write each entry and each call is as `record_log_fallback` says, and standard output is standard error, so that the sidecar still starts.
    """
    if sys.stderr is None:
        # Standard error wasn't open: it is a discard, from its own descriptor
        # on, which nothing reserved below can then be given.
        nothing = os.open(os.devnull, os.O_WRONLY)
        if nothing != _STDERR:
            os.dup2(nothing, _STDERR)
            os.close(nothing)
        sys.stderr = os.fdopen(_STDERR, "w", encoding="utf-8")
    stdout = sys.stdout
    if stdout is None:
        sys.stdout = sys.stderr
        return cast(TextIO, _Unavailable())
    try:
        stdout.flush()
        out = stdout.fileno()
        kept = os.fdopen(os.dup(out), "w", encoding="utf-8")
    except (OSError, ValueError):
        sys.stdout = sys.stderr
        return cast(TextIO, _Unavailable())
    try:
        os.dup2(sys.stderr.fileno(), out)
    except (OSError, ValueError):
        # nothing else may reach the record log's stream, so what else is
        # written to standard output is discarded
        nothing = os.open(os.devnull, os.O_WRONLY)
        os.dup2(nothing, out)
        os.close(nothing)
    return kept


_STDERR = 2


class _Unavailable(io.TextIOBase):
    # standard output that wasn't open when the sidecar started
    def write(self, s: str) -> int:
        raise OSError("Standard output wasn't open when the sentinel server started.")


def _config(
    listener: Listener,
    host: str,
    tls: ServerTls | None,
    log_config: dict[str, Any],
) -> uvicorn.Config:
    if tls is None or not listener.tls:
        return uvicorn.Config(
            listener.app, host=host, port=listener.port, log_config=log_config
        )
    cas = tls.client_ca_certs if listener.client_certificate else None
    config = uvicorn.Config(
        listener.app,
        host=host,
        port=listener.port,
        log_config=log_config,
        ssl_certfile=tls.cert,
        ssl_keyfile=tls.key,
        ssl_cert_reqs=ssl.CERT_REQUIRED if cas is not None else ssl.CERT_NONE,
        # None keeps the TLS 1.2 suites Python's ssl starts with, its own or
        # the system's policy, which `restrict` narrows, where older uvicorn
        # releases set "TLSv1"
        ssl_ciphers=None,
    )
    # uvicorn makes the context when it loads, and loads only once, so the
    # context it serves with is given the CAs as they were checked, rather
    # than reading their file again, and held to `post_quantum`
    config.load()
    assert config.ssl is not None
    if cas is not None:
        config.ssl.load_verify_locations(cadata=cas.decode("ascii"))
    tls.restrict(config.ssl)
    return config


class _GrpcServer(Protocol):
    async def start(self) -> None: ...

    async def stop(self, grace: float | None) -> None: ...


def _envoy_shim(
    handler: Handler,
    tls: ServerTls | None,
    *,
    host: str,
    port: int | None,
    max_body_bytes: int,
    headers: Sequence[str],
) -> Callable[[], Awaitable[_GrpcServer]] | None:
    # starts the shim's server, in the event loop it serves in
    if port is None:
        return None
    if tls is not None and tls.post_quantum == "required" and tls.client_ca is None:
        raise ValueError(
            "--tls-post-quantum required with --envoy-port needs --tls-client-ca: gRPC can't restrict the shim's key exchange, so only Envoy may reach it, whose configuration, written with --post-quantum required, offers post-quantum key exchange alone."
        )
    try:
        from .envoy._shim import bind_envoy_server
    except ImportError as ex:
        raise ValueError(
            f"--envoy-port needs the `envoy` extra: pip install 'inspect_sentinel[envoy]' ({ex})."
        ) from None

    async def start_shim() -> _GrpcServer:
        shim = bind_envoy_server(
            handler,
            host=host,
            port=port,
            max_body_bytes=max_body_bytes,
            headers=list(headers),
            tls=tls,
        )
        await shim.server.start()
        # beside uvicorn's line for each endpoint, which says where it listens,
        # and so the port the system chose for port 0
        log = logging.getLogger("uvicorn.error")
        log.info("Envoy shim running on %s", shim.address)
        if tls is not None and tls.post_quantum == "required":
            log.warning(
                "The Envoy shim can't refuse traditional key exchange itself, as gRPC can't restrict it: "
                "it takes what a client with a certificate from --tls-client-ca offers, so give one only to Envoy, "
                "and write Envoy's configuration with --post-quantum required."
            )
        return shim.server

    return start_shim


_SHIM_GRACE = 5.0
"""How long the Envoy shim's open streams are given to finish when the sidecar stops, in seconds."""


async def _serve_all(
    servers: list[uvicorn.Server],
    shim: Callable[[], Awaitable[_GrpcServer]] | None = None,
    handler: Handler | None = None,
    tls: ServerTls | None = None,
) -> None:
    if handler is not None:
        # The judging of a model call paused for a person runs in the handler's
        # own tasks, which are open for as long as this block is, whichever
        # server the call's exchange came through.
        async with handler.serving():
            await _serve_all(servers, shim, tls=tls)
        return

    async def until_one_stops(server: uvicorn.Server) -> None:
        await server.serve()
        # one signal stops only the server that caught it
        for other in servers:
            other.should_exit = True

    envoy = await shim() if shim is not None else None
    try:
        async with anyio.create_task_group() as warnings:
            if tls is not None:
                warnings.start_soon(_warn_of_expiry, tls)
            async with anyio.create_task_group() as group:
                for server in servers:
                    group.start_soon(until_one_stops, server)
            warnings.cancel_scope.cancel()
    finally:
        if envoy is not None:
            # the HTTP servers have stopped, on a signal, and the shim with them
            with anyio.CancelScope(shield=True):
                await envoy.stop(_SHIM_GRACE)


def _logging_on_stderr() -> dict[str, Any]:
    # uvicorn writes its access log to standard output, where the record log's
    # entries go, which are then alone there
    config = copy.deepcopy(LOGGING_CONFIG)
    for handler in config["handlers"].values():
        if handler.get("stream") == "ext://sys.stdout":
            handler["stream"] = "ext://sys.stderr"
    return config


# how often the sidecar checks whether its certificates are about to expire,
# in seconds
_EXPIRY_CHECK = 24 * 60 * 60.0


async def _warn_of_expiry(tls: ServerTls) -> None:
    # at startup, and then each day for as long as the sidecar runs
    while True:
        warning = tls.warning()
        if warning is not None:
            logging.getLogger("uvicorn.error").warning(warning)
        await anyio.sleep(_EXPIRY_CHECK)


class _HealthCheckFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # uvicorn's access record holds the client, the method, the path with
        # its query, the HTTP version and the status
        args = record.args
        if not isinstance(args, tuple) or len(args) != 5:
            return True
        return str(args[2]).partition("?")[0] != HEALTH_PATH


def _quiet_health_checks() -> None:
    # a probe arrives every few seconds for as long as the sidecar runs, and
    # its line in the access log would bury the proxy's requests
    access = logging.getLogger("uvicorn.access")
    if not any(isinstance(kept, _HealthCheckFilter) for kept in access.filters):
        access.addFilter(_HealthCheckFilter())
