from __future__ import annotations

import ipaddress
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml

from .._exchange import MAX_BODY_BYTES
from ._metadata import (
    FORMAT_METADATA,
    INSPECT_HEADERS,
    METADATA_NAMESPACE,
    PROVIDER_METADATA,
)

ENVOY_VERSION = "1.39.6"
"""The Envoy release the configuration is written for and tested with. 1.39.1 is the earliest that works: it has the `ext_proc` fixes that keep a body whole when it is held."""

MESSAGE_TIMEOUT = 3600.0
"""How long Envoy waits for the shim to judge a request, in seconds, unless set otherwise: the longest Envoy allows."""

CA_FILE = "/etc/ssl/certs/ca-certificates.crt"
"""Where Envoy's image keeps the certificates it trusts."""

PREFERRED_GROUPS = ("X25519MLKEM768", "X25519", "P-256", "P-384")
"""The key exchange groups Envoy offers and takes under `post_quantum="preferred"`: the post-quantum/traditional hybrid first, then the traditional groups Envoy uses by default, and P-384, without which a TLS 1.2 client can't take a P-384 certificate, such as those `python -m inspect_sentinel.sidecar.certs` makes."""

REQUIRED_GROUPS = ("X25519MLKEM768", "MLKEM1024")
"""The key exchange groups Envoy offers and takes under `post_quantum="required"`: each has a post-quantum component."""

MAX_CONNECTIONS = 16384
"""The most connections from clients Envoy keeps open at once."""


def _gemini(method: str) -> dict[str, Any]:
    # A method of a Gemini model, on the Gemini API, as
    # `/v1beta/models/{model}:generateContent`, or on Vertex AI, as
    # `/v1/projects/{project}/locations/{location}/publishers/google/models/{model}:generateContent`
    return {
        "safe_regex": {
            "regex": "/v1(?:alpha|beta|beta1)?/"
            "(?:projects/[^/]+/locations/[^/]+/publishers/google/)?"
            f"(?:models|tunedModels)/[^/:]+:{method}"
        }
    }


# The routes that are judged: each is how a request's path is matched, the
# provider it goes to, and the API its body is written in. A path is matched
# whatever its query string, but for Gemini's streamed method, which streams
# its reply as server-sent events only when asked with `alt=sse`.
_JUDGED: tuple[tuple[dict[str, Any], str, str], ...] = (
    ({"path": "/v1/messages"}, "anthropic", "anthropic-messages"),
    ({"path": "/v1/chat/completions"}, "openai", "openai-chat"),
    ({"path": "/v1/responses"}, "openai", "openai-responses"),
    # OpenAI's native compaction: a Responses request, which sends the model
    # the tool results it holds, and a reply of its own kind
    ({"path": "/v1/responses/compact"}, "openai", "openai-responses-compact"),
    (_gemini("generateContent"), "google", "google-generate-content"),
    (
        _gemini("streamGenerateContent")
        | {"query_parameters": [{"name": "alt", "string_match": {"exact": "sse"}}]},
        "google",
        "google-stream-generate-content",
    ),
)

# Routes that go to a provider unjudged, because they don't call a model:
# Inspect counts tokens there before compacting a conversation.
_UNJUDGED: tuple[tuple[dict[str, Any], str], ...] = (
    ({"path": "/v1/messages/count_tokens"}, "anthropic"),
    ({"path": "/v1/responses/input_tokens"}, "openai"),
    (_gemini("countTokens"), "google"),
)

_EXT_PROC = "envoy.filters.http.ext_proc"
_SHIM_CLUSTER = "sentinel_shim"
_SIDECAR_CLUSTER = "sentinel_sidecar"


def envoy_config(
    *,
    port: int = 8080,
    sidecar_host: str = "127.0.0.1",
    sidecar_port: int = 8900,
    shim_port: int = 8902,
    anthropic: str | None = "https://api.anthropic.com",
    openai: str | None = "https://api.openai.com",
    google: str | None = None,
    max_body_bytes: int = MAX_BODY_BYTES,
    message_timeout: float = MESSAGE_TIMEOUT,
    ca_file: str = CA_FILE,
    eval_endpoint: bool = True,
    sidecar_ca: str | None = None,
    sidecar_client_cert: str | None = None,
    sidecar_client_key: str | None = None,
    sidecar_name: str | None = None,
    listener_cert: str | None = None,
    listener_key: str | None = None,
    listener_client_ca: str | None = None,
    post_quantum: Literal["preferred", "required"] = "preferred",
) -> dict[str, Any]:
    """Envoy's configuration for a model proxy with the sidecar behind it.

    Envoy listens on `port` and sends each model request on a route the shim judges through the `ext_proc` filter to the sidecar's Envoy shim, then on to the provider. The routes are Anthropic's `/v1/messages`, and OpenAI's `/v1/chat/completions`, `/v1/responses` and `/v1/responses/compact`, as each provider's SDK writes them, with a client's base URL of Envoy (with `/v1` for OpenAI's), and, where `google` is given, the `generateContent` and `streamGenerateContent` methods of a Gemini model on the Gemini API or Vertex AI, the second asked with `alt=sse`, as google-genai's SDKs ask. Anthropic's `/v1/messages/count_tokens`, OpenAI's `/v1/responses/input_tokens` and a Gemini model's `countTokens` go to the provider unjudged, as they don't call a model, and `/sentinel/` goes to the sidecar's endpoint for evals. Every other path is answered with a 404.

    Each setting that is wrong for holding a reply by default is set:

    - The reply's body is sent to the shim in `FULL_DUPLEX_STREAMED` mode, the one mode in which the shim can hold a reply of any size and then refuse it with a real status. It needs the trailers sent too.
    - A request's body is sent whole, and Envoy waits `message_timeout` for the shim's answer, where it waits 200 ms by default.
    - A held reply is never timed out: neither the route nor an idle stream has a timeout.
    - Envoy holds a request of up to `max_body_bytes`, where it holds 1 MiB by default.
    - The shim is reached over HTTP/2, which gRPC needs, with room for many streams at once.
    - The provider is asked for an uncompressed reply, which the shim can read. A reply that comes compressed anyway is refused.
    - Inspect's own headers, which name the eval's sample, are taken out of every request to a provider.
    - A sidecar that can't be reached refuses the request, rather than letting it through unjudged.
    - A provider reached over TLS has its certificate checked, against `ca_file`, for the provider's host name. Envoy checks none by default.

    Envoy reaches the sidecar over plain HTTP and gRPC, for a sidecar that runs beside it, unless `sidecar_ca` is given: Envoy then reaches both of the sidecar's ports over TLS, checks the sidecar's certificate against `sidecar_ca` and for `sidecar_name`, and presents its own client certificate if it has one, as the sidecar's `--tls-client-ca` requires. The shim's port is reached over HTTP/2, which TLS negotiates as `h2`.

    Envoy's own listener is plain HTTP unless `listener_cert` is given. With it, Envoy serves TLS 1.2 or later, with HTTP/2 or HTTP/1.1 as the client chooses, and requires a client certificate from an agent only if `listener_client_ca` is given. Nothing else controls who can reach Envoy: put it where only the agents it serves can, or add Envoy's own authentication.

    Over TLS, to the sidecar and on the listener, key exchange with a post-quantum component is preferred: Envoy offers the hybrid `X25519MLKEM768` first, and also takes X25519 and P-256 (`PREFERRED_GROUPS`). With `post_quantum="required"`, Envoy uses TLS 1.3 alone, with `X25519MLKEM768` or `MLKEM1024` (`REQUIRED_GROUPS`), and refuses traditional key exchange. It governs the connections that use TLS: one left plain, as to a sidecar beside Envoy, stays plain.

    A provider reached over TLS, with an `https` URL, is reached over TLS 1.3, which Anthropic's and OpenAI's APIs take, with the same key exchange: the hybrid first under `preferred`, and the post-quantum groups alone under `required`, which a provider without ML-KEM then refuses.

    Every file is named as it is in Envoy's file system, and read by Envoy when it starts.

    Args:
        port: The port Envoy listens on, on every address.
        sidecar_host: Where Envoy reaches the sidecar.
        sidecar_port: The port Envoy sends `/sentinel/` to: the sidecar's `--port`, or its `--eval-port` where it has one.
        shim_port: The sidecar's port for the Envoy shim, its `--envoy-port`.
        anthropic: Anthropic's API, or None to leave its routes out. An `http` URL is reached without TLS, as for a stand-in provider.
        openai: OpenAI's API, or None to leave its routes out.
        google: Google's API for Gemini, such as `https://generativelanguage.googleapis.com` or a Vertex AI region's `https://us-central1-aiplatform.googleapis.com`, or None, the default, to leave its routes out.
        max_body_bytes: The largest request Envoy holds while the shim judges it, the sidecar's `--max-body-bytes`.
        message_timeout: How long Envoy waits for the shim to judge a request, in seconds, at most an hour. A request that takes longer is answered with a 504, and the sentinel still decides.
        ca_file: The certificates Envoy trusts a provider's to be signed by, in Envoy's file system. Envoy's image keeps the system's at the default.
        eval_endpoint: Whether Envoy routes `/sentinel/` to the sidecar's endpoint for evals, on `sidecar_port`. Leave it out when the sidecar serves that endpoint on a port of its own (`--eval-port`), which an eval reaches directly rather than through Envoy; `/sentinel/` is then answered with a 404.
        sidecar_ca: The CAs the sidecar's certificate is checked against, to reach the sidecar over TLS, or None to reach it over plain HTTP and gRPC.
        sidecar_client_cert: Envoy's client certificate, which it presents to the sidecar, with `sidecar_client_key`. Needs `sidecar_ca`.
        sidecar_client_key: The private key of `sidecar_client_cert`.
        sidecar_name: The host name or IP address the sidecar's certificate must carry, which Envoy also sends as SNI if it is a name. `sidecar_host` if not given.
        listener_cert: The certificate Envoy serves its listener with, to serve TLS, with `listener_key`.
        listener_key: The private key of `listener_cert`.
        listener_client_ca: The CAs a client certificate must be signed by, to require one of every agent. Needs `listener_cert`.
        post_quantum: Whether TLS key exchange with a post-quantum component is preferred, or required, to the sidecar and on the listener.

    Raises:
        ValueError: If a provider's URL has a path, or no host, `message_timeout` is more than an hour, a certificate is given without its key, or a TLS setting is given without the one it needs.
    """
    if not 0 < message_timeout <= MESSAGE_TIMEOUT:
        raise ValueError(
            f"Envoy waits at most {MESSAGE_TIMEOUT:g} seconds for a message, not {message_timeout:g}."
        )
    if (sidecar_client_cert is None) != (sidecar_client_key is None):
        raise ValueError("Envoy's client certificate is given with its key.")
    if sidecar_ca is None and (sidecar_client_cert is not None or sidecar_name):
        raise ValueError(
            "A client certificate, or the name that the sentinel server's certificate carries, needs the CA that the sentinel server's certificate is checked against."
        )
    if (listener_cert is None) != (listener_key is None):
        raise ValueError("The listener's certificate is given with its key.")
    if listener_client_ca is not None and listener_cert is None:
        raise ValueError(
            "Requiring a client certificate of an agent needs the listener's own certificate."
        )
    if post_quantum not in ("preferred", "required"):
        raise ValueError(
            f"post_quantum is preferred or required, not {post_quantum!r}."
        )
    providers = {
        name: _Provider(name, url)
        for name, url in (
            ("anthropic", anthropic),
            ("openai", openai),
            ("google", google),
        )
        if url is not None
    }
    if (
        post_quantum == "required"
        and sidecar_ca is None
        and listener_cert is None
        and not any(provider.tls for provider in providers.values())
    ):
        raise ValueError(
            "Requiring post-quantum key exchange applies to TLS: to the sentinel server, to a provider or on the listener. None of them uses it."
        )
    sidecar_tls = (
        _SidecarTls(
            sidecar_ca,
            sidecar_client_cert,
            sidecar_client_key,
            sidecar_name or sidecar_host,
            post_quantum,
        )
        if sidecar_ca is not None
        else None
    )
    routes: list[dict[str, Any]] = []
    for match, provider, format in _JUDGED:
        if provider in providers:
            routes.append(
                _to_provider(
                    match,
                    providers[provider],
                    {
                        "overrides": {
                            "grpc_initial_metadata": [
                                {"key": FORMAT_METADATA, "value": format},
                                {"key": PROVIDER_METADATA, "value": provider},
                            ]
                        }
                    },
                )
            )
    for match, provider in _UNJUDGED:
        if provider in providers:
            # more specific than a judged route it starts with, so first
            routes.insert(
                0, _to_provider(match, providers[provider], {"disabled": True})
            )
    if eval_endpoint:
        routes.append(
            {
                "match": {"prefix": "/sentinel/"},
                "route": {"cluster": _SIDECAR_CLUSTER, "timeout": "0s"},
                "typed_per_filter_config": _per_route({"disabled": True}),
            }
        )
    routes.append(
        {
            "match": {"prefix": "/"},
            "direct_response": {
                "status": 404,
                "body": {
                    "inline_string": "This proxy serves only the model routes the sentinel judges.\n"
                },
            },
            "typed_per_filter_config": _per_route({"disabled": True}),
        }
    )
    connection_manager = {
        "@type": "type.googleapis.com/envoy.extensions.filters.network.http_connection_manager.v3.HttpConnectionManager",
        "stat_prefix": "model_api",
        "codec_type": "AUTO",
        # a reply's trailers reach the client, as the provider sent them
        "http_protocol_options": {"enable_trailers": True},
        # a held reply sends the client nothing for as long as it is judged
        "stream_idle_timeout": "0s",
        "route_config": {
            "name": "model_api",
            "virtual_hosts": [
                {"name": "model_api", "domains": ["*"], "routes": routes}
            ],
        },
        "http_filters": [
            {
                "name": _EXT_PROC,
                "typed_config": {
                    "@type": "type.googleapis.com/envoy.extensions.filters.http.ext_proc.v3.ExternalProcessor",
                    "grpc_service": {"envoy_grpc": {"cluster_name": _SHIM_CLUSTER}},
                    "failure_mode_allow": False,
                    "message_timeout": f"{message_timeout:g}s",
                    # the shim names each exchange in dynamic metadata, for an
                    # access log to match the record log on
                    "metadata_options": {
                        "receiving_namespaces": {"untyped": [METADATA_NAMESPACE]}
                    },
                    "processing_mode": {
                        "request_header_mode": "SEND",
                        "request_body_mode": "BUFFERED",
                        "request_trailer_mode": "SKIP",
                        "response_header_mode": "SEND",
                        "response_body_mode": "FULL_DUPLEX_STREAMED",
                        "response_trailer_mode": "SEND",
                    },
                },
            },
            {
                "name": "envoy.filters.http.router",
                "typed_config": {
                    "@type": "type.googleapis.com/envoy.extensions.filters.http.router.v3.Router"
                },
            },
        ],
    }
    clusters: list[dict[str, Any]] = [
        {
            "name": _SHIM_CLUSTER,
            **_endpoint(_SHIM_CLUSTER, sidecar_host, shim_port),
            "typed_extension_protocol_options": {
                "envoy.extensions.upstreams.http.v3.HttpProtocolOptions": {
                    "@type": "type.googleapis.com/envoy.extensions.upstreams.http.v3.HttpProtocolOptions",
                    "explicit_http_config": {"http2_protocol_options": {}},
                }
            },
            # each request held is a stream to the shim, and Envoy's default
            # allows 1024 at once, made for short requests
            "circuit_breakers": {
                "thresholds": [{"max_requests": 65536, "max_pending_requests": 65536}]
            },
            **(sidecar_tls.transport_socket(["h2"]) if sidecar_tls else {}),
        },
        {
            "name": _SIDECAR_CLUSTER,
            **_endpoint(_SIDECAR_CLUSTER, sidecar_host, sidecar_port),
            **(sidecar_tls.transport_socket() if sidecar_tls else {}),
        },
        *(
            provider.cluster(max_body_bytes, ca_file, post_quantum)
            for provider in providers.values()
        ),
    ]
    return {
        # Envoy warns at startup when nothing limits its connections
        "overload_manager": {
            "resource_monitors": [
                {
                    "name": "envoy.resource_monitors.global_downstream_max_connections",
                    "typed_config": {
                        "@type": "type.googleapis.com/envoy.extensions.resource_monitors.downstream_connections.v3.DownstreamConnectionsConfig",
                        "max_active_downstream_connections": MAX_CONNECTIONS,
                    },
                }
            ]
        },
        "static_resources": {
            "listeners": [
                {
                    "name": "model_api",
                    "address": {
                        "socket_address": {"address": "0.0.0.0", "port_value": port}
                    },
                    "per_connection_buffer_limit_bytes": max_body_bytes,
                    "filter_chains": [
                        {
                            "filters": [
                                {
                                    "name": "envoy.filters.network.http_connection_manager",
                                    "typed_config": connection_manager,
                                }
                            ],
                            **(
                                _listener_tls(
                                    listener_cert,
                                    listener_key,
                                    listener_client_ca,
                                    post_quantum,
                                )
                                if listener_cert is not None
                                and listener_key is not None
                                else {}
                            ),
                        }
                    ],
                }
            ],
            "clusters": clusters,
        },
    }


def envoy_yaml(**settings: Any) -> str:
    """`envoy_config()` as YAML, for Envoy's `-c`.

    Args:
        **settings: The arguments of `envoy_config()`.
    """
    header = f"# Generated by inspect_sentinel for Envoy {ENVOY_VERSION}.\n"
    return header + yaml.safe_dump(envoy_config(**settings), sort_keys=False)


class _Provider:
    def __init__(self, name: str, url: str) -> None:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"{name}: {url!r} is not an http or https URL.")
        if parts.path not in ("", "/"):
            raise ValueError(
                f"{name}: {url!r} has a path, and a provider is reached at its root."
            )
        self.name = name
        self.host = parts.hostname
        self.tls = parts.scheme == "https"
        self.port = parts.port or (443 if self.tls else 80)

    def cluster(
        self,
        max_body_bytes: int,
        ca_file: str,
        post_quantum: Literal["preferred", "required"],
    ) -> dict[str, Any]:
        cluster: dict[str, Any] = {
            "name": self.name,
            **_endpoint(self.name, self.host, self.port),
            "per_connection_buffer_limit_bytes": max_body_bytes,
            # Envoy drops a reply's trailers over HTTP/1.1 unless told
            # otherwise, and the shim judges a reply that has them at its
            # trailers
            "typed_extension_protocol_options": {
                "envoy.extensions.upstreams.http.v3.HttpProtocolOptions": {
                    "@type": "type.googleapis.com/envoy.extensions.upstreams.http.v3.HttpProtocolOptions",
                    "explicit_http_config": {
                        "http_protocol_options": {"enable_trailers": True}
                    },
                }
            },
        }
        if self.tls:
            cluster["transport_socket"] = {
                "name": "envoy.transport_sockets.tls",
                "typed_config": {
                    "@type": "type.googleapis.com/envoy.extensions.transport_sockets.tls.v3.UpstreamTlsContext",
                    "sni": self.host,
                    # Envoy checks a provider's certificate only when told
                    # what to trust and which name it must carry
                    "common_tls_context": {
                        # the providers' APIs take TLS 1.3, and the hybrid
                        # post-quantum key exchange
                        "tls_params": _tls_params(post_quantum, minimum="TLSv1_3"),
                        "validation_context": {
                            "trusted_ca": {"filename": ca_file},
                            "match_typed_subject_alt_names": [
                                {"san_type": "DNS", "matcher": {"exact": self.host}}
                            ],
                        },
                    },
                },
            }
        return cluster


_TLS_SOCKET = "envoy.transport_sockets.tls"


class _SidecarTls:
    def __init__(
        self,
        ca: str,
        cert: str | None,
        key: str | None,
        name: str,
        post_quantum: Literal["preferred", "required"],
    ) -> None:
        self.ca = ca
        self.cert = cert
        self.key = key
        self.name = name
        self.post_quantum: Literal["preferred", "required"] = post_quantum

    def transport_socket(self, alpn: list[str] | None = None) -> dict[str, Any]:
        try:
            given = ipaddress.ip_address(self.name)
        except ValueError:
            # a host name, or something no certificate's address matches
            name = self.name
            address = False
        else:
            # compared as Envoy writes a certificate's address: `::1`, not
            # `0:0:0:0:0:0:0:1`, and without an IPv6 zone, which no
            # certificate holds
            name = str(given).partition("%")[0]
            address = True
        common: dict[str, Any] = {
            "tls_params": _tls_params(self.post_quantum),
            # Envoy checks the sidecar's certificate only when told what to
            # trust and which name it must carry
            "validation_context": {
                "trusted_ca": {"filename": self.ca},
                "match_typed_subject_alt_names": [
                    {
                        "san_type": "IP_ADDRESS" if address else "DNS",
                        "matcher": {"exact": name},
                    }
                ],
            },
        }
        if self.cert is not None and self.key is not None:
            common["tls_certificates"] = [
                {
                    "certificate_chain": {"filename": self.cert},
                    "private_key": {"filename": self.key},
                }
            ]
        if alpn:
            common["alpn_protocols"] = alpn
        context: dict[str, Any] = {
            "@type": "type.googleapis.com/envoy.extensions.transport_sockets.tls.v3.UpstreamTlsContext",
            "common_tls_context": common,
        }
        if not address:
            # an IP address is never sent as SNI
            context["sni"] = self.name
        return {"transport_socket": {"name": _TLS_SOCKET, "typed_config": context}}


def _tls_params(
    post_quantum: Literal["preferred", "required"], minimum: str = "TLSv1_2"
) -> dict[str, Any]:
    # Envoy's client side stops at TLS 1.2 unless told otherwise
    if post_quantum == "required":
        return {
            "tls_minimum_protocol_version": "TLSv1_3",
            "tls_maximum_protocol_version": "TLSv1_3",
            "ecdh_curves": list(REQUIRED_GROUPS),
        }
    return {
        "tls_minimum_protocol_version": minimum,
        "tls_maximum_protocol_version": "TLSv1_3",
        "ecdh_curves": list(PREFERRED_GROUPS),
    }


def _listener_tls(
    cert: str,
    key: str,
    client_ca: str | None,
    post_quantum: Literal["preferred", "required"],
) -> dict[str, Any]:
    common: dict[str, Any] = {
        "tls_params": _tls_params(post_quantum),
        "alpn_protocols": ["h2", "http/1.1"],
        "tls_certificates": [
            {"certificate_chain": {"filename": cert}, "private_key": {"filename": key}}
        ],
    }
    context: dict[str, Any] = {
        "@type": "type.googleapis.com/envoy.extensions.transport_sockets.tls.v3.DownstreamTlsContext",
        "common_tls_context": common,
    }
    if client_ca is not None:
        common["validation_context"] = {"trusted_ca": {"filename": client_ca}}
        context["require_client_certificate"] = True
    return {"transport_socket": {"name": _TLS_SOCKET, "typed_config": context}}


def _to_provider(
    match: dict[str, Any], provider: _Provider, ext_proc: dict[str, Any]
) -> dict[str, Any]:
    return {
        "match": match,
        "route": {
            "cluster": provider.name,
            "host_rewrite_literal": provider.host,
            # a held reply is never cut off
            "timeout": "0s",
        },
        # Set, not removed: without the header a provider may choose any
        # encoding.
        "request_headers_to_add": [
            {
                "header": {"key": "accept-encoding", "value": "identity"},
                "append_action": "OVERWRITE_IF_EXISTS_OR_ADD",
            }
        ],
        "request_headers_to_remove": list(INSPECT_HEADERS),
        "typed_per_filter_config": _per_route(ext_proc),
    }


def _per_route(settings: dict[str, Any]) -> dict[str, Any]:
    return {
        _EXT_PROC: {
            "@type": "type.googleapis.com/envoy.extensions.filters.http.ext_proc.v3.ExtProcPerRoute",
            **settings,
        }
    }


def _endpoint(name: str, host: str, port: int) -> dict[str, Any]:
    return {
        "type": "LOGICAL_DNS",
        "dns_lookup_family": "V4_PREFERRED",
        "connect_timeout": "5s",
        "load_assignment": {
            "cluster_name": name,
            "endpoints": [
                {
                    "lb_endpoints": [
                        {
                            "endpoint": {
                                "address": {
                                    "socket_address": {
                                        "address": host,
                                        "port_value": port,
                                    }
                                }
                            }
                        }
                    ]
                }
            ],
        },
    }
