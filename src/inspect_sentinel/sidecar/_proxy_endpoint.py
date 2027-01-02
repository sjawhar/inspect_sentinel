from __future__ import annotations

import base64
import json
import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic.json_schema import GenerateJsonSchema, models_json_schema
from starlette.applications import Starlette
from starlette.requests import Request as HttpRequest
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from ._errors import unread
from ._exchange import MAX_BODY_BYTES, Answer, Pass, Refuse, Reply, Request
from ._handler import Handler, JudgingTimeoutError
from ._http import health_route, read_within
from ._http_exchange import HttpRequestBody
from ._json import share
from ._json_rpc import (
    INVALID_PARAMS,
    INVALID_REQUEST,
    JUDGING_TIMEOUT,
    METHOD_NOT_FOUND,
    SENTINEL_FAILED,
    UNKNOWN_STREAM,
    UNLOGGED,
    UNREADABLE,
    UNREGISTERED,
    RpcError,
    answered,
    failed,
    invalid_params,
    read_call,
)
from ._proxy_streams import (
    PENDING_BYTES,
    POLL_SECONDS,
    REPLY_HEADERS,
    STREAM_EXPIRY,
    BeginReplyParams,
    FinishedOutput,
    NextReleaseParams,
    NextReleaseResult,
    ReleaseOutput,
    ReplyChunkParams,
    ReplyStreams,
    StreamParams,
    TakenResult,
)
from ._registration import UnregisteredSampleError
from ._wire import Format, TooLargeError, UnreadableError

logger = logging.getLogger(__name__)

PATH = "/proxy/v1"
"""The one path the endpoint serves. The `v1` is the version of its methods."""

_PROVIDER = "The provider whose format the body is in, such as `anthropic` or `openai`. Where `format` is given, the body is read by `format`, and this can be any name the proxy has for the provider."
_FORMAT = "Which API the body is written in: `anthropic-messages`, `openai-chat`, `openai-responses`, `openai-responses-compact` for OpenAI's native compaction, a Responses request whose reply is a compaction, `google-generate-content` or `google-stream-generate-content` for Gemini's `generateContent` or `streamGenerateContent` method, which says whether the reply is a stream, or `anthropic-count-tokens`, `openai-responses-input-tokens` or `google-count-tokens` for a request that counts its tokens, whose reply is a count. A proxy that knows says, and the body is then read as that, whatever `provider` is. Without it, the API is worked out from `provider` and the body, a Gemini body is not read, and a request is never taken for a count of its tokens. `http` is no model's: any HTTP request, which `body` describes as an `HttpRequestBody`, and its answer, which is judged in any status and never changed. `provider` is then `http` too, `model` the host, and `headers` every header that the host gets, or that its answer has, the values of a name sent more than once joined by `, `."


class JudgeRequestParams(BaseModel):
    """Parameters of `judge_request`: a model request, before it goes to the provider, or an HTTP request before it goes to its host."""

    model_config = ConfigDict(
        json_schema_extra={
            "if": {
                "properties": {"format": {"const": "http"}},
                "required": ["format"],
            },
            "then": {"properties": {"body": {"$ref": "#/$defs/HttpRequestBody"}}},
        }
    )

    id: str = Field(
        description="Chosen by the proxy, and given again with the reply to this request."
    )
    provider: str = Field(description=_PROVIDER)
    format: Format | None = Field(default=None, description=_FORMAT)
    model: str = Field(description="The model, by the name the proxy shows for it.")
    user: str | None = Field(
        default=None, description="Who the proxy signed the caller in as."
    )
    headers: dict[str, str] = Field(
        default_factory=dict[str, str],
        description="The caller's request headers the proxy passes on, without credentials. They are the caller's claims.",
    )
    sdk_headers: dict[str, str] = Field(
        default_factory=dict[str, str],
        description="The caller's `x-stainless-timeout`, `x-stainless-read-timeout` and `x-stainless-retry-count` headers, where it sent them. A proxy hook passes them on for every request, whatever its operator lists for `headers`. The sentinel server reads from them how long the caller waits, and judges the call for no longer than that. The sentinel is not shown them, unless they are in `headers` too. They are the caller's claims.",
    )
    body: dict[str, Any] = Field(
        description="The request's JSON body, or, where `format` is `http`, the HTTP request as an `HttpRequestBody`."
    )
    proxy_call_id: str | None = Field(
        default=None,
        description="The proxy's own id for the call, where it isn't `id`, such as LiteLLM's call id. The sentinel server writes it into each of the call's entries in its record log, beside `id`, so that a reader can find the call in the proxy's own log by either. The caller may be able to set it, so the sentinel server tells nothing apart by it. A sentinel server older than this field ignores it, as it does any field it doesn't know.",
    )


class JudgeReplyParams(BaseModel):
    """Parameters of `judge_reply`: a provider's reply, held whole before the caller is sent any of it."""

    id: str = Field(description="The `id` of the request this is the reply to.")
    provider: str = Field(description=_PROVIDER)
    format: Format | None = Field(default=None, description=_FORMAT)
    model: str = Field(description="The model, by the name the proxy shows for it.")
    user: str | None = Field(
        default=None, description="Who the proxy signed the caller in as."
    )
    status: int = Field(description="The HTTP status of the provider's reply.")
    content_type: str = Field(
        description="The reply's content type, which says whether it is one JSON object or a stream of events."
    )
    headers: dict[str, str] = Field(
        default_factory=dict[str, str],
        description=REPLY_HEADERS,
    )
    body: str = Field(
        description="The reply's body, as base64. A proxy hook sends a provider's error with its body too."
    )


_RELEASE = "How the sentinel server will release this request's reply if the reply is streamed. `whole`: the sentinel server holds the reply until the sentinel has judged it. `early`: the sentinel server releases the text and reasoning before the turn's first tool call as they arrive, and sends keepalives while it releases nothing, which it is set to do and does only for a request that asked for a stream and is not a compaction. A proxy hook that sends a streamed reply as it arrives can use this to know whether its caller receives anything while the provider is silent. A hook that doesn't need it can ignore it. A sentinel server that leaves it out holds replies whole."


class PassRequestResult(BaseModel):
    """Pass the request on to the provider unchanged."""

    action: Literal["pass"] = "pass"
    release: Literal["whole", "early"] = Field(default="whole", description=_RELEASE)


class PassResult(BaseModel):
    """Pass the reply on to the caller unchanged."""

    action: Literal["pass"] = "pass"


class ReplaceRequestResult(BaseModel):
    """Send this request body to the provider in place of the one that was sent."""

    action: Literal["replace"] = "replace"
    body: dict[str, Any] = Field(description="The request's JSON body.")
    release: Literal["whole", "early"] = Field(default="whole", description=_RELEASE)


class ReplaceReplyResult(BaseModel):
    """Send the caller this reply body in place of the provider's."""

    action: Literal["replace"] = "replace"
    body: str = Field(description="The reply's body, as base64.")


class RefuseResult(BaseModel):
    """Send nothing on, and answer the caller with an error."""

    action: Literal["refuse"] = "refuse"
    status: int = Field(ge=400, le=599, description="The HTTP status of the error.")
    message: str = Field(description="What the caller is told.")
    retry_after: int | None = Field(
        default=None,
        ge=0,
        description="How many seconds the caller is asked to wait before it sends the request again. A proxy hook sends it as the error's `Retry-After` header. It comes with the 429 of a request that arrived while the sentinel server was judging as many model calls as it takes at once, which was not judged. Left out of any other refusal.",
    )


_NOT_JUDGED = "A proxy hook refuses the call, unless its operator has chosen to let calls that weren't judged through."

_ERRORS: dict[int, tuple[str, str]] = {
    UNREADABLE: (
        "unreadable",
        f"The request or reply couldn't be read, or nothing in the sentinel reported on an HTTP exchange, so it was not judged. {_NOT_JUDGED}",
    ),
    SENTINEL_FAILED: (
        "sentinel_failed",
        f"The sentinel failed, so the request or reply was not judged. {_NOT_JUDGED}",
    ),
    JUDGING_TIMEOUT: (
        "judging_timeout",
        f"The sentinel didn't finish judging within the sentinel server's `--judging-timeout`, which counts only the judging of the call's request and reply, and was cancelled. {_NOT_JUDGED} After a release, the stream ends with an `error_event` whose `not_judged` is `judging_timeout`. A hook set to pass unjudged replies can still do so if only keepalives went out. The caller's own SDK timeout is the deadline of the whole try, the provider's time included: when it runs out before a request, or a reply in a 2xx status to a request the sentinel server still holds, is judged, the answer is a 504 refusal and not this error, or, where a first part of the reply was handed over after it ran out, an `error_event` with no `not_judged` reason. An approved resend whose caller's timeout runs out before dispatch receives a 504 refusal too. The call stays at `awaiting_resend`.",
    ),
    UNREGISTERED: (
        "unregistered",
        f"The request names a sample that a task registered with the sentinel server beforehand doesn't hold, so it is not part of the eval that was registered. {_NOT_JUDGED}",
    ),
    UNKNOWN_STREAM: (
        "unknown_stream",
        f"The reply stream a call names was never begun, has ended, or expired after no call named it. A proxy hook that lost its stream refuses the call. {_NOT_JUDGED}",
    ),
    UNLOGGED: (
        "unlogged",
        f"The sentinel server's record log lost an entry, or didn't write one in time, and the sentinel server was started to hand nothing on from then (`record_log_fallback: fail_closed`). Until it restarts, it answers so wherever its answer would let a request or a reply go on, and only its refusals are given as they are. {_NOT_JUDGED}",
    ),
}

_METHODS: dict[str, tuple[type[BaseModel], tuple[type[BaseModel], ...]]] = {
    "judge_request": (
        JudgeRequestParams,
        (PassRequestResult, ReplaceRequestResult, RefuseResult),
    ),
    "judge_reply": (
        JudgeReplyParams,
        (PassResult, ReplaceReplyResult, RefuseResult),
    ),
    "begin_reply": (BeginReplyParams, (TakenResult,)),
    "reply_chunk": (ReplyChunkParams, (TakenResult,)),
    "end_reply": (StreamParams, (TakenResult,)),
    "abort_reply": (StreamParams, (TakenResult,)),
    "next_release": (NextReleaseParams, (NextReleaseResult,)),
}


def proxy_app(
    handler: Handler,
    *,
    max_body_bytes: int = MAX_BODY_BYTES,
    poll_seconds: float = POLL_SECONDS,
    stream_expiry: float = STREAM_EXPIRY,
    max_pending_bytes: int = PENDING_BYTES,
    health_notice: Callable[[], str | None] | None = None,
) -> Starlette:
    """An ASGI app that answers proxies: the sidecar's endpoint for them.

    Every call is a JSON-RPC 2.0 request POSTed to `/proxy/v1`. A proxy hook calls `judge_request` with each model request and `judge_reply` with the provider's reply, and each is answered with a result whose `action` is `pass`, `replace` or `refuse`. The result for a request that is passed on or replaced also has `release`, which says how the sidecar will release that request's reply. A proxy hook is a package of its own, and nothing of this package runs in the proxy.

    A proxy hook that hands over a streamed reply as it arrives uses a reply stream instead of `judge_reply`: `begin_reply` with the reply's status and headers, `reply_chunk` with each part of its body in order, and `end_reply` once it has ended, or `abort_reply` if its caller goes. Meanwhile it calls `next_release` again and again, and sends the caller what each answer gives: bytes to send, a refusal with a status, which comes only while nothing has been sent, an error event to send once something has, or the reply's end. Every call can be sent again safely. The reply is held whole, or released as it arrives, as the handler's `release` says. A reply stream runs in the app's lifespan.

    A refusal is a result, because it is a decision. A request or reply that was not judged is answered with a JSON-RPC error: one that couldn't be read, one the sentinel failed on, and one the sentinel didn't finish judging within the handler's `judging_timeout` each have a code of their own, which the schema lists under `errors`. A proxy hook refuses the call on any of them, unless its operator has chosen to let calls that weren't judged through, as Inspect fails a sample whose sentinel fails. A call larger than `max_body_bytes` is not read, and is answered with an HTTP 413.

    Under the handler's `record_log_fallback` of `fail_closed`, each answer that lets a request or a reply go on waits for the record log's entries made so far, and once the record log has failed is the error `unlogged` in its place. A refusal is given as it is.

    The app also answers a health check at `/health`, which a proxy doesn't call, and which answers 503 once the record log has failed so.

    Args:
        handler: Judges each request and each reply.
        max_body_bytes: The largest call that is read. It has to cover the largest reply the proxy holds, which is sent as base64.
        poll_seconds: How long `next_release` waits for output before answering that none is ready yet.
        stream_expiry: How long a reply stream is kept once no call has named it, after which it is aborted.
        max_pending_bytes: How much of a reply stream's output may wait for the proxy hook to collect it, after which `reply_chunk` waits.
        health_notice: What the health check tells an operator besides `ok`, as `health_route()` takes it.
    """
    streams = ReplyStreams(
        handler,
        max_body_bytes=max_body_bytes,
        not_judged=lambda ex, id: _not_judged(ex, "reply", id),
        poll_seconds=poll_seconds,
        expiry=stream_expiry,
        max_pending_bytes=max_pending_bytes,
    )

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncGenerator[None]:
        async with streams.serving():
            yield

    async def call(http: HttpRequest) -> Response:
        body = await read_within(http, max_body_bytes)
        if body is None:
            return JSONResponse(
                {"error": f"A call is at most {max_body_bytes} bytes."},
                status_code=413,
            )
        id: int | str | None = None
        try:
            asked = read_call(body)
            id = asked.id
            if id is None:
                raise RpcError(
                    INVALID_REQUEST,
                    "A call needs an id, because its answer says what to do.",
                )
            result = await _judge(handler, streams, asked.method, asked.params)
            if _goes_on(result) and not await handler.record_log_written():
                # the gate of `record_log_fallback: fail_closed`, as the
                # answer leaves: only a refusal is handed on once it has failed
                raise RpcError(UNLOGGED, str(handler.record_log_failure()))
        except RpcError as ex:
            return failed(id, ex)
        return answered(id, result)

    return Starlette(
        routes=[
            Route(PATH, call, methods=["POST"]),
            health_route(health_notice, lambda: handler.record_log_failed),
        ],
        lifespan=lifespan,
    )


async def _judge(
    handler: Handler, streams: ReplyStreams, method: str, params: dict[str, Any]
) -> BaseModel:
    if method not in _METHODS:
        raise RpcError(METHOD_NOT_FOUND, f"There is no method {method!r}.")
    try:
        given = _METHODS[method][0].model_validate(params)
    except ValidationError as ex:
        raise invalid_params(ex) from None
    if isinstance(given, JudgeRequestParams) and given.format == "http":
        try:
            HttpRequestBody.model_validate(given.body)
        except ValidationError as ex:
            raise invalid_params(ex, "body") from None
    if isinstance(given, BeginReplyParams):
        return await streams.begin(given)
    if isinstance(given, ReplyChunkParams):
        return await streams.chunk(given)
    if isinstance(given, StreamParams):
        if method == "end_reply":
            return await streams.end(given)
        return await streams.abort(given)
    if isinstance(given, NextReleaseParams):
        return await streams.next(given)
    if isinstance(given, JudgeRequestParams):
        what, id = "request", given.id
        judging = handler.request(_request(given))
    elif isinstance(given, JudgeReplyParams):
        what, id = "reply", given.id
        judging = handler.reply(_reply(given))
    else:
        raise TypeError(f"No method takes {type(given).__name__}.")
    try:
        answer = await judging
        if what == "reply":
            return _reply_result(answer)
        # A reply is released early only as a stream its request asked for: a
        # compaction's reply is read whole, and a stream that answers a request
        # for a whole reply is held and sent no keepalives. The request is
        # looked up only where the answer turns on it, so that a refusal is
        # never lost to a lookup it has no use for.
        release: Literal["whole", "early"] = "whole"
        if (
            handler.release == "early"
            and not isinstance(answer, Refuse)
            and given.format != "openai-responses-compact"
            and await handler.asked_for_stream(given.id)
        ):
            release = "early"
        return _request_result(answer, release)
    except Exception as ex:
        raise _not_judged(ex, what, id) from None


def _goes_on(result: BaseModel) -> bool:
    # Whether an answer lets anything of a call go on: a request or a reply
    # passed on or replaced, or a reply stream's bytes to send, or its end,
    # which lets a provider's error with no body through as it is. A refusal,
    # an error event, and a call that was only taken let nothing.
    if isinstance(result, NextReleaseResult):
        return any(
            isinstance(output, ReleaseOutput | FinishedOutput)
            for output in result.outputs
        )
    return not isinstance(result, RefuseResult | TakenResult)


def _not_judged(ex: Exception, what: str, id: str) -> RpcError:
    # the JSON-RPC error that says a request or reply wasn't judged, and why
    if isinstance(ex, JudgingTimeoutError):
        return RpcError(JUDGING_TIMEOUT, str(ex))
    if isinstance(ex, UnregisteredSampleError):
        return RpcError(UNREGISTERED, str(ex))
    if isinstance(ex, TooLargeError):
        return RpcError(UNREADABLE, str(ex))
    if isinstance(ex, UnreadableError):
        logger.warning("The %s %r was not judged: %s", what, id, ex)
        return RpcError(UNREADABLE, unread(ex, what))
    logger.error("The %s %r was not judged.", what, id, exc_info=ex)
    return RpcError(
        SENTINEL_FAILED, f"The sentinel failed, so the {what} was not judged."
    )


def _request(given: JudgeRequestParams) -> Request:
    body = json.dumps(given.body).encode()
    if given.format != "http":
        # read already, as part of the call, so it isn't read again to be judged
        share(body, given.body)
    return Request(
        id=given.id,
        provider=given.provider,
        format=given.format,
        model=given.model,
        user=given.user,
        body=body,
        headers={name.lower(): value for name, value in given.headers.items()},
        proxy_call_id=given.proxy_call_id,
        sdk_headers={name.lower(): value for name, value in given.sdk_headers.items()},
    )


def _reply(given: JudgeReplyParams) -> Reply:
    try:
        body = base64.b64decode(given.body, validate=True)
    except ValueError:
        # binascii.Error for what isn't base64, and a plain ValueError for
        # what isn't even ASCII
        raise RpcError(
            INVALID_PARAMS, "The parameters don't fit: body: A reply's body is base64."
        ) from None
    return Reply(
        id=given.id,
        provider=given.provider,
        format=given.format,
        model=given.model,
        user=given.user,
        status=given.status,
        content_type=given.content_type,
        body=body,
        headers={name.lower(): value for name, value in given.headers.items()},
    )


def _request_result(answer: Answer, release: Literal["whole", "early"]) -> BaseModel:
    # The result for a request that is passed on or replaced says how the
    # sidecar will release the reply. A proxy hook that hands a streamed reply
    # over as it arrives needs to know that.
    if isinstance(answer, Refuse):
        return RefuseResult(
            status=answer.status,
            message=answer.message,
            retry_after=answer.retry_after,
        )
    if isinstance(answer, Pass):
        return PassRequestResult(release=release)
    # decoded as UTF-8 first: json.loads guesses the encoding of bytes
    return ReplaceRequestResult(
        body=json.loads(answer.body.decode("utf-8")), release=release
    )


def _reply_result(answer: Answer) -> BaseModel:
    if isinstance(answer, Refuse):
        return RefuseResult(status=answer.status, message=answer.message)
    if isinstance(answer, Pass):
        return PassResult()
    return ReplaceReplyResult(body=base64.b64encode(answer.body).decode("ascii"))


def schema() -> dict[str, Any]:
    """The JSON Schema of each method's parameters and results.

    A call to method `m` has `params` that fit the definition named in `methods[m].params`, and is answered with a `result` that fits one of the definitions named in `methods[m].result`. A call that was not judged is answered with a JSON-RPC error whose code is a key of `errors`.
    """
    models = {
        model: None
        for params, results in _METHODS.values()
        for model in (params, *results)
    }
    _, definitions = models_json_schema(
        # `HttpRequestBody` is no method's, but of `judge_request`'s `body`
        [(model, "validation") for model in (*models, HttpRequestBody)],
        title="Inspect Sentinel: the endpoint for proxies",
        description=f"JSON-RPC 2.0 methods, POSTed to {PATH}. `methods` names the definition that a method's `params` fit, and the definitions that its `result` fits one of. `errors` lists the codes of the JSON-RPC errors that say a call was not judged, and what a proxy hook does on each.",
    )
    return {
        "$schema": GenerateJsonSchema.schema_dialect,
        **definitions,
        "methods": {
            name: {
                "params": {"$ref": f"#/$defs/{params.__name__}"},
                "result": {
                    "oneOf": [
                        {"$ref": f"#/$defs/{result.__name__}"} for result in results
                    ]
                },
            }
            for name, (params, results) in _METHODS.items()
        },
        "errors": {
            str(code): {"name": name, "description": description}
            for code, (name, description) in _ERRORS.items()
        },
    }


SCHEMA_FILE = Path(__file__).with_name("proxy_endpoint.schema.json")
"""Where `schema()` is kept, for a proxy hook to be written and tested against without running this package."""


if __name__ == "__main__":
    # rewrites the schema file; run after changing a model above
    SCHEMA_FILE.write_text(json.dumps(schema(), indent=2) + "\n")
