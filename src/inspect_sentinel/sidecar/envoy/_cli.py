import sys
from pathlib import PurePosixPath
from typing import Literal

import click
from click.core import ParameterSource

from ..._cli.util import refuse_swallowed_options
from .. import certs
from .._exchange import MAX_BODY_BYTES
from ._config import CA_FILE, ENVOY_VERSION, MESSAGE_TIMEOUT, envoy_yaml


@click.command(
    "config",
    context_settings={"show_default": True},
    short_help="Write Envoy's configuration for the sentinel server.",
    help=f"Write Envoy's configuration, for Envoy {ENVOY_VERSION}, to put the sentinel server in front of model providers.",
)
@click.option("--port", type=int, default=8080, help="The port Envoy listens on.")
@click.option(
    "--listener-cert",
    metavar="PATH",
    help="Serve TLS on Envoy's own port with this certificate. Needs --listener-key.",
)
@click.option(
    "--listener-key", metavar="PATH", help="The private key of --listener-cert."
)
@click.option(
    "--listener-client-ca",
    metavar="PATH",
    help="Require a client certificate signed by a CA in this file of every agent. Needs --listener-cert.",
)
@click.option(
    "--server-host",
    default="127.0.0.1",
    help="Where Envoy reaches the sentinel server.",
)
@click.option(
    "--server-port",
    type=int,
    default=8900,
    help="Where Envoy sends /sentinel/: the sentinel server's --port, or its --eval-port.",
)
@click.option(
    "--shim-port", type=int, default=8902, help="The sentinel server's --envoy-port."
)
@click.option(
    "--no-eval-endpoint",
    is_flag=True,
    help="Route nothing under /sentinel/ to the sentinel server, for a server whose endpoint for evals has a port of its own.",
)
@click.option(
    "--server-tls",
    metavar="FOLDER",
    help="Reach the sentinel server over TLS, with the files that `sentinel envoy certs` makes in FOLDER.",
)
@click.option(
    "--server-ca",
    metavar="PATH",
    help="Reach the sentinel server over TLS, checking its certificate against the CAs in this file.",
)
@click.option(
    "--server-client-cert",
    metavar="PATH",
    help="The client certificate that Envoy presents to the sentinel server, for its --tls-client-ca.",
)
@click.option(
    "--server-client-key",
    metavar="PATH",
    help="The private key of --server-client-cert.",
)
@click.option(
    "--server-name",
    metavar="NAME",
    help="The host name or IP address that the sentinel server's certificate must carry, if it is not --server-host.",
)
# the old names of the seven options above, for one release
@click.option("--sidecar-host", hidden=True)
@click.option("--sidecar-port", type=int, hidden=True)
@click.option("--sidecar-tls", hidden=True)
@click.option("--sidecar-ca", hidden=True)
@click.option("--sidecar-client-cert", hidden=True)
@click.option("--sidecar-client-key", hidden=True)
@click.option("--sidecar-name", hidden=True)
@click.option(
    "--anthropic",
    default="https://api.anthropic.com",
    metavar="URL",
    help="Anthropic's API. An http URL is reached without TLS.",
)
@click.option("--no-anthropic", is_flag=True, help="Leave Anthropic's routes out.")
@click.option(
    "--openai",
    default="https://api.openai.com",
    metavar="URL",
    help="OpenAI's API. An http URL is reached without TLS.",
)
@click.option("--no-openai", is_flag=True, help="Leave OpenAI's routes out.")
@click.option(
    "--google",
    metavar="URL",
    help="Google's API for Gemini, such as https://generativelanguage.googleapis.com, or a Vertex AI region's. Its routes are left out unless it is given.",
)
@click.option(
    "--ca-file",
    default=CA_FILE,
    metavar="PATH",
    help="The certificates Envoy trusts a provider's to be signed by.",
)
@click.option(
    "--max-body-bytes",
    type=int,
    default=MAX_BODY_BYTES,
    metavar="BYTES",
    help="The largest request Envoy holds while it is judged: the sentinel server's --max-body-bytes.",
)
@click.option(
    "--message-timeout",
    type=float,
    default=MESSAGE_TIMEOUT,
    metavar="SECONDS",
    help="How long Envoy waits for a request to be judged, at most an hour.",
)
@click.option(
    "--post-quantum",
    type=click.Choice(["preferred", "required"]),
    default="preferred",
    help="Whether post-quantum TLS key exchange is preferred or required, wherever TLS is used.",
)
@click.pass_context
def envoy_config_command(
    ctx: click.Context,
    port: int,
    listener_cert: str | None,
    listener_key: str | None,
    listener_client_ca: str | None,
    server_host: str,
    server_port: int,
    shim_port: int,
    no_eval_endpoint: bool,
    server_tls: str | None,
    server_ca: str | None,
    server_client_cert: str | None,
    server_client_key: str | None,
    server_name: str | None,
    sidecar_host: str | None,
    sidecar_port: int | None,
    sidecar_tls: str | None,
    sidecar_ca: str | None,
    sidecar_client_cert: str | None,
    sidecar_client_key: str | None,
    sidecar_name: str | None,
    anthropic: str,
    no_anthropic: bool,
    openai: str,
    no_openai: bool,
    google: str | None,
    ca_file: str,
    max_body_bytes: int,
    message_timeout: float,
    post_quantum: Literal["preferred", "required"],
) -> None:
    refuse_swallowed_options(ctx)
    old = [
        f"--sidecar-{name}"
        for name, value in {
            "host": sidecar_host,
            "port": sidecar_port,
            "tls": sidecar_tls,
            "ca": sidecar_ca,
            "client-cert": sidecar_client_cert,
            "client-key": sidecar_client_key,
            "name": sidecar_name,
        }.items()
        if value is not None
    ]
    if old:
        # first, so that an old name refused below is still told its new one
        new = [name.replace("--sidecar-", "--server-") for name in old]
        click.echo(
            f"Warning: {' and '.join(old)} {'is' if len(old) == 1 else 'are'} deprecated, and will be removed in a later release: use {' and '.join(new)}.",
            err=True,
        )
    for option, value in {
        "--server-tls": server_tls,
        "--server-ca": server_ca,
        "--server-client-cert": server_client_cert,
        "--server-client-key": server_client_key,
        "--server-name": server_name,
        "--sidecar-tls": sidecar_tls,
        "--sidecar-ca": sidecar_ca,
        "--sidecar-client-cert": sidecar_client_cert,
        "--sidecar-client-key": sidecar_client_key,
        "--sidecar-name": sidecar_name,
        "--listener-cert": listener_cert,
        "--listener-key": listener_key,
        "--listener-client-ca": listener_client_ca,
    }.items():
        # an empty value, as from an unset variable, would turn TLS off
        if value == "":
            raise click.UsageError(f"{option} is empty.", ctx)
    if old:
        # an old name is used where its new one isn't given: the new name wins
        # wherever it is given, even at its default value
        if sidecar_host is not None and _not_given(ctx, "server_host"):
            server_host = sidecar_host
        if sidecar_port is not None and _not_given(ctx, "server_port"):
            server_port = sidecar_port
        server_tls = server_tls if server_tls is not None else sidecar_tls
        server_ca = server_ca if server_ca is not None else sidecar_ca
        server_client_cert = (
            server_client_cert
            if server_client_cert is not None
            else sidecar_client_cert
        )
        server_client_key = (
            server_client_key if server_client_key is not None else sidecar_client_key
        )
        server_name = server_name if server_name is not None else sidecar_name
    folder = PurePosixPath(server_tls) if server_tls is not None else None
    try:
        sys.stdout.write(
            envoy_yaml(
                port=port,
                sidecar_host=server_host,
                sidecar_port=server_port,
                shim_port=shim_port,
                anthropic=None if no_anthropic else anthropic,
                openai=None if no_openai else openai,
                google=google,
                max_body_bytes=max_body_bytes,
                message_timeout=message_timeout,
                ca_file=ca_file,
                eval_endpoint=not no_eval_endpoint,
                sidecar_ca=server_ca or _in(folder, certs.CA_FILE),
                sidecar_client_cert=server_client_cert or _in(folder, certs.ENVOY_CERT),
                sidecar_client_key=server_client_key or _in(folder, certs.ENVOY_KEY),
                sidecar_name=server_name,
                listener_cert=listener_cert,
                listener_key=listener_key,
                listener_client_ca=listener_client_ca,
                post_quantum=post_quantum,
            )
        )
    except ValueError as ex:
        raise click.UsageError(str(ex), ctx) from None


def _not_given(ctx: click.Context, name: str) -> bool:
    return ctx.get_parameter_source(name) is ParameterSource.DEFAULT


def _in(folder: PurePosixPath | None, name: str) -> str | None:
    return str(folder / name) if folder is not None else None
