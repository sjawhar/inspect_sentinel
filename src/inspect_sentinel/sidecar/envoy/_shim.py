from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping
from typing import Any, NamedTuple, TypeVar, cast, get_args

import grpc

from .._errors import bounded, error_body, refusal_for
from .._exchange import Answer, Pass, Refuse, Replace, Reply, Request, succeeded
from .._handler import Handler
from .._json import read_json
from .._load import SDK_HEADERS
from .._reply_stream import (
    ERROR_BODY_BYTES,
    ErrorEvent,
    Release,
    ReplyStart,
    ReplyStream,
)
from .._tls import ServerTls
from .._wire import GOOGLE_FORMATS, Format, ModelFormat
from ._metadata import (
    EXCHANGE_METADATA,
    FORMAT_METADATA,
    INSPECT_HEADERS,
    METADATA_NAMESPACE,
    PROVIDER_METADATA,
)
from ._proto.envoy.config.core.v3 import base_pb2 as core
from ._proto.envoy.service.ext_proc.v3 import external_processor_pb2 as pb
from ._proto.envoy.service.ext_proc.v3 import external_processor_pb2_grpc as rpc
from ._proto.envoy.type.v3 import http_status_pb2 as http_status

logger = logging.getLogger(__name__)

# an Envoy route carries a model's API: the shim hands over a body as its
# provider has it, which is not how `http` writes a request
_FORMATS: frozenset[str] = frozenset(get_args(ModelFormat))

# a provider's error type for a status, as each writes it; any other client
# error is an invalid request, and any other server error the provider's own
T = TypeVar("T")


class EnvoyShim(rpc.ExternalProcessorServicer):
    """Envoy's external processor: the sidecar's handler, behind Envoy's `ext_proc` filter.

    Envoy opens one stream for each HTTP request on a route that has the filter, and sends the request's headers and body, then the reply's headers, body and trailers. The shim reads the request whole, puts it to the handler, and sends it on as it was, as the handler replaced it, or not at all, answering the client in the provider's own error format. It hands the reply to the handler's reply stream as it arrives, and sends Envoy what the stream gives: the whole reply once it is judged, or, with the handler's `release` set to `early`, the text and reasoning before the turn's first call as they arrive, and the rest once the turn is judged. While nothing has gone out, Envoy has sent the client nothing, the status included, so a refusal has a real status; after that, a refusal is an error event in the stream. Envoy's route says which API the request is written in and which provider it is for, in the gRPC metadata `sentinel-format` and `sentinel-provider`.

    A request or reply that can't be judged is refused: one that can't be read, one larger than the shim holds, one the sentinel fails on or doesn't finish within the time its model call is given, and one with a content encoding other than `identity`. An exchange the shim itself fails on, or stops answering, ends with the gRPC status `INTERNAL`, which Envoy refuses the client for: a stream that ended without an error would have Envoy go on without the shim, and one that never ended would have it wait. A judgment goes on when Envoy stops waiting for it, as when the client disconnects, so that the sidecar's records and the run's state hold what was decided.

    Args:
        handler: Judges each request and each reply.
        max_body_bytes: The largest request or reply the shim holds.
        headers: The request headers, besides Inspect's own, that the sentinel is shown, by lowercase name. A credential is never shown, whatever is listed. The handler is always handed the SDK's headers that give the client's timeout and retry count (`SDK_HEADERS`), which the sentinel is shown only if they are listed here.
    """

    def __init__(
        self,
        handler: Handler,
        *,
        max_body_bytes: int,
        headers: Collection[str] = (),
    ) -> None:
        self._handler = handler
        self._max_body_bytes = max_body_bytes
        self._shown = (
            frozenset(INSPECT_HEADERS) | {name.lower() for name in headers}
        ) - _CREDENTIALS
        # judgments that outlive their streams, kept from being collected
        self._judging: set[asyncio.Task[Any]] = set()

    async def Process(  # noqa: N802 the name of the gRPC method
        self,
        request_iterator: AsyncIterator[pb.ProcessingRequest],
        context: grpc.aio.ServicerContext[pb.ProcessingRequest, pb.ProcessingResponse],
    ) -> AsyncIterator[pb.ProcessingResponse]:
        """Process one HTTP exchange through Envoy."""
        exchange = _Exchange(
            self._handler,
            judged=self._judged,
            spawn=self._spawn,
            max_body_bytes=self._max_body_bytes,
            shown=self._shown,
            metadata=context.invocation_metadata() or (),
        )
        # Envoy's messages are read beside the answers, which a reply released
        # as it arrives has ready whenever its sentinel decides
        pump = asyncio.ensure_future(exchange.read(request_iterator))
        named = False
        try:
            while (response := await exchange.next(pump)) is not None:
                if not named:
                    # The exchange's id, on its first answer whatever it is,
                    # a refusal too: Envoy keeps it for the request, so its
                    # access log names the request by the id the record log
                    # does, which no caller can set, as it can `x-request-id`.
                    response.dynamic_metadata.update(
                        {METADATA_NAMESPACE: {EXCHANGE_METADATA: exchange.id}}
                    )
                    named = True
                if (
                    response.WhichOneof("response") != "immediate_response"
                    and not await self._handler.record_log_written()
                ):
                    # The gate of `record_log_fallback: fail_closed`, as each
                    # answer leaves: once the record log has failed, only a
                    # refusal is handed on. Envoy is told the stream failed,
                    # and fails the exchange as its `failure_mode_allow` says.
                    await context.abort(
                        grpc.StatusCode.UNAVAILABLE,
                        str(self._handler.record_log_failure()),
                    )
                yield response
            if exchange.failed:
                # A stream that ends without an error tells Envoy to go on
                # without the shim, which lets the rest through unjudged. One
                # that ends with an error is Envoy's to refuse.
                await context.abort(
                    grpc.StatusCode.INTERNAL,
                    "The sentinel server failed on the exchange.",
                )
        finally:
            pump.cancel()
            await asyncio.wait({pump})
            await exchange.close()

    def _spawn(self, work: Awaitable[None]) -> None:
        # work that outlives the stream that started it, as a judgment does
        task = asyncio.ensure_future(work)
        self._judging.add(task)
        task.add_done_callback(self._judging.discard)

    async def _judged(
        self,
        judging: Awaitable[T],
        orphaned: Callable[[Exception], object],
        unseen: Callable[[T], object],
    ) -> T:
        # The judgment runs as a task of its own, which a stream that ends
        # doesn't cancel: the sentinel finishes and its decision is kept, as
        # when a proxy hook stops waiting for the endpoint for proxies.
        task = asyncio.ensure_future(judging)
        self._judging.add(task)
        task.add_done_callback(self._judging.discard)
        try:
            # Cancelling the wait leaves the task running, as `asyncio.shield`
            # would, without the report of its failure `shield` adds once its
            # caller is cancelled (Python 3.14).
            await asyncio.wait({task})
        except asyncio.CancelledError:
            # Envoy stopped waiting. What the judgment raises later goes to
            # `orphaned`, as it would have been handled here, and what it
            # decides, which Envoy is never handed, to `unseen`.
            def retrieved(done: asyncio.Future[T]) -> None:
                if not done.cancelled():
                    raised = done.exception()
                    if isinstance(raised, Exception):
                        orphaned(raised)
                    elif raised is None:
                        unseen(done.result())

            task.add_done_callback(retrieved)
            raise
        try:
            return task.result()
        finally:
            # the task holds what the judgment raised, which holds this frame, so
            # a frame that kept the task would keep the exchange in memory until
            # the garbage collector runs
            del task


# never shown to a sentinel, whatever the operator lists
_CREDENTIALS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "cookie",
    }
)


class _Exchange:
    """One HTTP request and its reply, as one stream from Envoy."""

    def __init__(
        self,
        handler: Handler,
        *,
        judged: Callable[
            [
                Awaitable[Answer],
                Callable[[Exception], object],
                Callable[[Answer], object],
            ],
            Awaitable[Answer],
        ],
        spawn: Callable[[Awaitable[None]], None],
        max_body_bytes: int,
        shown: Collection[str],
        metadata: Collection[tuple[str, str | bytes]],
    ) -> None:
        self._handler = handler
        self._judged = judged
        self._spawn = spawn
        self._max_body_bytes = max_body_bytes
        self._shown = shown
        given = {
            key.lower(): value.decode() if isinstance(value, bytes) else value
            for key, value in metadata
        }
        format = given.get(FORMAT_METADATA)
        self._format: Format | None = (
            cast("Format", format) if format in _FORMATS else None
        )
        self._provider = given.get(PROVIDER_METADATA, "")
        self._id = uuid.uuid4().hex
        # Envoy's own id for the request, which its access log can record, for
        # the sidecar's record log
        self._envoy_request_id: str | None = None
        self._headers: dict[str, str] = {}
        self._sdk_headers: dict[str, str] = {}
        self._model = ""
        # the request's path, which names a Gemini request's model
        self._path = ""
        self._status = 0
        self._content_type = ""
        # The reply's headers as the provider sent them, without pseudo-headers
        # such as `:status`. A header sent more than once has its values
        # joined with a comma, which HTTP reads as the same header. Nothing
        # else is left out here.
        self._reply_headers: dict[str, str] = {}
        # a copy of a provider's error body, built as the body passes through,
        # or None when the shim keeps no copy
        self._error_body: bytearray | None = None
        # `_error_end_pending`: whether the shim still has to tell the handler
        # that a provider's error has all arrived. `_error_handover`: the call
        # that hands the handler that error, while the call is running.
        self._error_end_pending = False
        self._error_handover: asyncio.Future[Answer] | None = None
        self._declared_length = False
        self._request_encoding = "identity"
        # the handler has been handed the reply, or told it won't be, so that
        # `close` tells it nothing more
        self._replied = False
        self._passing = False
        # the reply, judged as it arrives, and whether its body ends at trailers
        self._stream: ReplyStream | None = None
        # delivering the stream's output, which only forwards it, so it ends
        # with the exchange while the stream's judging goes on
        self._delivery: asyncio.Task[None] | None = None
        # `close` stopped the delivery, and whatever called it ends the answers
        self._delivery_stopped = False
        # the request was sent on to the provider, and a reply is owed
        self._forwarded = False
        self._body_ended = False
        self._trailers = False
        # the answers for Envoy, in order, which end with None
        self._answers: asyncio.Queue[pb.ProcessingResponse | None] = asyncio.Queue(1)
        self.finished = False
        # the shim failed on the exchange, or stopped before the answers
        # ended, so what is left of the exchange is not judged
        self.failed = False

    async def read(self, messages: AsyncIterator[pb.ProcessingRequest]) -> None:
        """Read Envoy's messages, answering each, until the exchange has finished."""
        try:
            await self._read(messages)
        except Exception:
            # a stream that can't go on ends, rather than leave Envoy waiting,
            # and as one that failed
            logger.error("The exchange %r failed.", self._id, exc_info=True)
            self.failed = True
            await self.close()
            await self._answers.put(None)

    async def _read(self, messages: AsyncIterator[pb.ProcessingRequest]) -> None:
        async for message in messages:
            for answer in await self.on(message):
                await self._answers.put(answer)
            if self.finished:
                await self._answers.put(None)
                break
        if self.finished:
            return
        # Envoy has nothing more to send. A reply whose body has ended is
        # still being answered; otherwise there is nothing left to answer,
        # and a reply cut short is aborted, as when Envoy stops waiting.
        if self._stream is not None and self._body_ended:
            return
        await self.close()
        await self._answers.put(None)

    @property
    def id(self) -> str:
        """The shim's id for the exchange, which the handler and its record log name it by."""
        return self._id

    async def next(self, reading: asyncio.Future[None]) -> pb.ProcessingResponse | None:
        """The next answer for Envoy, or None once the exchange has finished or failed. `reading` is the task that runs `read`."""
        getting = asyncio.ensure_future(self._answers.get())
        try:
            while not getting.done():
                if self._answers.empty() and self._stranded(reading):
                    # Nothing is left that would end the answers, and Envoy
                    # would wait for them for ever, so they end here.
                    self.failed = True
                    return None
                working = {
                    task
                    for task in (reading, self._delivery)
                    if task is not None and not task.done()
                }
                await asyncio.wait(
                    {getting, *working}, return_when=asyncio.FIRST_COMPLETED
                )
            return getting.result()
        finally:
            getting.cancel()

    def _stranded(self, reading: asyncio.Future[None]) -> bool:
        # Whether the answers will never end, because what would end them has
        # stopped: the reading of Envoy's messages, as when stopping the reply
        # raises after a failure or a judgment is cancelled, or the reply's
        # delivery, as when its stream ends without the reply's end. Read only
        # while no answer waits, since each ends the answers as its last act.
        delivery = self._delivery
        if not reading.done():
            if delivery is None or not delivery.done():
                return False
            if delivery.cancelled() and self._delivery_stopped:
                # `close` cancelled it, and its caller ends the answers. A
                # delivery cancelled by anything else leaves no one to.
                return False
            stopped: asyncio.Future[None] = delivery
        elif reading.cancelled() or reading.exception() is not None:
            stopped = reading
        elif delivery is None or delivery.done():
            stopped = delivery if delivery is not None else reading
        else:
            return False
        logger.error(
            "The exchange %r stopped before its answers had ended.",
            self._id,
            exc_info=None if stopped.cancelled() else stopped.exception(),
        )
        return True

    async def close(self) -> None:
        """Stop the reply's stream if it hasn't ended, as when Envoy has stopped waiting. A request sent on whose reply never reached the handler is recorded as cut off, whether Envoy stopped waiting or the shim failed on the exchange."""
        if self._delivery is not None:
            self._delivery_stopped = True
            self._delivery.cancel()
        if self._error_end_pending:
            # The error's body didn't all arrive, so there is no whole error
            # to give an eval. The call failed as a reply that is cut off does.
            self._error_end_pending = False
            self._error_body = None
            shown, self._error_handover = self._error_handover, None
            if shown is not None and not shown.done():
                # Envoy stopped waiting while the shim was still handing the
                # error to the handler. Once that call returns, the shim
                # tells the handler that the error was cut off. Otherwise the
                # handler would wait for the error's body for ever.
                self._spawn(self._cut_off_once_shown(shown))
            else:
                await self._handler.reply_not_judged(self._id, "cut_off")
        if self._stream is not None:
            await self._stream.abort()
        elif self._forwarded and not self._replied:
            # The reply never reached the handler: Envoy stopped waiting, or
            # the shim failed before handing it over. Either way the exchange
            # with the provider didn't finish, as for a reply cut off, so a
            # call a person approved waits to be sent again rather than ending.
            self._replied = True
            await self._handler.reply_not_judged(self._id, "cut_off")

    async def _answer(self, answer: pb.ProcessingResponse) -> None:
        await self._answers.put(answer)
        if self.finished:
            await self._answers.put(None)

    async def on(self, message: pb.ProcessingRequest) -> list[pb.ProcessingResponse]:
        """The answers to one message from Envoy, which are none while a reply is held."""
        if self.finished:
            # Envoy may send more after the end it was answered at
            return []
        kind = message.WhichOneof("request")
        if kind == "request_headers":
            return await self._request_headers(message.request_headers)
        if kind == "request_body":
            return [await self._request_body(message.request_body.body)]
        if kind == "response_headers":
            return await self._response_headers(message.response_headers)
        if kind == "response_body":
            return await self._response_body(message.response_body)
        if kind == "response_trailers":
            # with trailers, their arrival is the only sign the body has ended,
            # and they are answered after the body
            if self._stream is not None:
                self._trailers = self._body_ended = True
                await self._stream.end()
                return []
            await self._error_passed()
            self.finished = True
            return [pb.ProcessingResponse(response_trailers=pb.TrailersResponse())]
        # request trailers are not asked for, and nothing else needs an answer
        return []

    async def _request_headers(
        self, headers: pb.HttpHeaders
    ) -> list[pb.ProcessingResponse]:
        if self._format is None:
            return [
                self._refuse(
                    500,
                    f"Envoy's route doesn't say which API the request is written in, in the gRPC metadata {FORMAT_METADATA}.",
                )
            ]
        received = _read(headers.headers)
        self._headers = {
            name: value for name, value in received.items() if name in self._shown
        }
        self._envoy_request_id = received.get("x-request-id")
        self._path = received.get(":path", "")
        # the handler reads the client's timeout from these, whatever is shown
        self._sdk_headers = {
            name: received[name] for name in SDK_HEADERS if name in received
        }
        self._request_encoding = received.get("content-encoding", "identity").lower()
        # Inspect's headers are the sidecar's, and never reach the provider
        answer = pb.ProcessingResponse(
            request_headers=pb.HeadersResponse(
                response=pb.CommonResponse(
                    header_mutation=pb.HeaderMutation(
                        remove_headers=list(INSPECT_HEADERS)
                    )
                )
            )
        )
        if not headers.end_of_stream:
            self._declared_length = "content-length" in received
            return [answer]
        # a request without a body is put to the handler as one with an empty
        # body, which no API reads
        judged = await self._request_body(b"")
        if judged.WhichOneof("response") == "immediate_response":
            return [judged]
        if judged.request_body.response.HasField("body_mutation"):
            # the handler replaced a request that has no body to replace,
            # which Envoy can't be told to send, so it doesn't go on, and the
            # handler doesn't wait for its reply
            self._forwarded = False
            await self._handler.reply_not_judged(self._id, "error")
            return [
                self._refuse(
                    500,
                    "The sentinel server replaced a request without a body, which it can't send.",
                )
            ]
        return [answer]

    async def _request_body(self, body: bytes) -> pb.ProcessingResponse:
        if self._request_encoding != "identity":
            # Handed over as it is, the handler can't read it, and the eval is
            # told so; why is kept here.
            logger.warning(
                "The request %r is in content encoding %r, which isn't read.",
                self._id,
                self._request_encoding,
            )
        self._model = (
            _path_model(self._path)
            if self._format in GOOGLE_FORMATS or self._format == "google-count-tokens"
            else _model(body)
        )
        request = Request(
            id=self._id,
            provider=self._provider,
            format=self._format,
            model=self._model,
            user=None,
            body=body,
            headers=self._headers,
            proxy_call_id=self._envoy_request_id,
            sdk_headers=self._sdk_headers,
        )
        answer = await self._judge(
            self._handler.request(request),
            "request",
            reply=False,
            unseen=self._not_sent_on,
        )
        if isinstance(answer, Refuse):
            return self._refusal(answer)
        self._forwarded = True
        if isinstance(answer, Pass):
            return pb.ProcessingResponse(
                request_body=pb.BodyResponse(response=pb.CommonResponse())
            )
        # Envoy keeps the request's content-length as it was, so a replaced
        # body that declared one declares its own
        mutation = pb.HeaderMutation(
            set_headers=[_header("content-length", str(len(answer.body)))]
            if self._declared_length
            else []
        )
        return pb.ProcessingResponse(
            request_body=pb.BodyResponse(
                response=pb.CommonResponse(
                    header_mutation=mutation,
                    body_mutation=pb.BodyMutation(body=answer.body),
                )
            )
        )

    async def _response_headers(
        self, headers: pb.HttpHeaders
    ) -> list[pb.ProcessingResponse]:
        received = _read(headers.headers)
        self._status = int(received.get(":status", "0") or 0)
        self._content_type = received.get("content-type", "")
        self._reply_headers = {
            name: value
            for name, value in _read_every_value(headers.headers).items()
            if not name.startswith(":")
        }
        if not succeeded(self._status):
            return await self._provider_error(headers.end_of_stream)
        encoding = received.get("content-encoding", "identity").lower()
        if encoding != "identity":
            # Envoy's route asks the provider for an uncompressed reply, so a
            # compressed one is a provider that didn't listen. The handler is
            # taken to have the reply's end once it has taken the call.
            told = self._handler.reply_not_judged(self._id, "unreadable")
            self._replied = True
            await told
            return [
                self._refuse(
                    502,
                    f"The provider's reply came in content encoding {encoding!r}, which isn't judged.",
                )
            ]
        if not headers.end_of_stream:
            # Answering the headers sends the client nothing: the status goes
            # out with the first answer about the body.
            self._stream = self._handler.reply_stream(
                ReplyStart(
                    id=self._id,
                    provider=self._provider,
                    format=self._format,
                    model=self._model,
                    user=None,
                    status=self._status,
                    content_type=self._content_type,
                    headers=self._reply_headers,
                ),
                max_held_bytes=self._max_body_bytes,
            )
            self._replied = True
            # the stream's judging outlives Envoy's stream, as a judgment does
            self._spawn(self._stream.run())
            self._delivery = asyncio.ensure_future(self._deliver(self._stream))
            return [
                pb.ProcessingResponse(
                    response_headers=pb.HeadersResponse(response=pb.CommonResponse())
                )
            ]
        # a reply without a body, which the handler is still shown, so that
        # it lets go of the request
        shown = self._handler.reply(self._reply_of(b""))
        self._replied = True
        answer = await self._judge(shown, "reply", reply=True)
        self.finished = True
        if isinstance(answer, Refuse):
            return [self._refusal(answer)]
        if isinstance(answer, Replace):
            # a body for a reply that has none, which Envoy can't be told to
            # send on a stream whose headers have no body after them
            return [
                self._refuse(
                    500,
                    "The sentinel server replaced a reply without a body, which it can't send.",
                )
            ]
        return [
            pb.ProcessingResponse(
                response_headers=pb.HeadersResponse(response=pb.CommonResponse())
            )
        ]

    async def _provider_error(self, end_of_stream: bool) -> list[pb.ProcessingResponse]:
        # A provider's error passes to the client unjudged. The shim reports
        # the error to the handler when the headers arrive, and passes the
        # body through as it arrives, whatever its size or encoding. Once the
        # whole body has arrived from the provider, the shim gives the handler
        # a copy, if the body is no larger than `ERROR_BODY_BYTES`. The copy
        # is for an eval whose model call was paused for a person, which
        # fetches the error from the sidecar.
        handover = self._handler.reply(
            self._reply_of(b"", body_follows=not end_of_stream)
        )
        # Set once the handler has taken the call, and before the shim waits
        # on it. If Envoy stops the exchange during that wait, `close` then
        # tells the handler that the error was cut off.
        self._replied = self._passing = True
        self._error_end_pending = not end_of_stream
        shown = asyncio.ensure_future(handover)
        self._error_handover = shown
        answer = await self._judge(shown, "reply", reply=True)
        self._error_handover = None
        if isinstance(answer, Refuse):
            self._error_end_pending = False
            return [self._refusal(answer)]
        self.finished = end_of_stream
        # The shim doesn't copy a compressed error. The sidecar drops
        # `content-encoding` from the headers it keeps with a reply, so nobody
        # could read a compressed copy. The handler then gets an empty body.
        encoding = self._reply_headers.get("content-encoding", "identity").lower()
        if not end_of_stream and encoding == "identity":
            self._error_body = bytearray()
        return [
            pb.ProcessingResponse(
                response_headers=pb.HeadersResponse(response=pb.CommonResponse())
            )
        ]

    async def _response_body(self, body: pb.HttpBody) -> list[pb.ProcessingResponse]:
        if self._passing:
            self.finished = body.end_of_stream
            copy = self._error_body
            if copy is not None:
                copy.extend(body.body)
                if len(copy) > ERROR_BODY_BYTES:
                    self._error_body = None
            if body.end_of_stream:
                await self._error_passed()
            return [_streamed(body.body, end_of_stream=body.end_of_stream)]
        if self._stream is None:
            return []
        await self._stream.feed(body.body)
        # Envoy 1.39 sends an empty chunk now and then that isn't the end: only
        # `end_of_stream`, or the trailers, says the body has ended
        if body.end_of_stream:
            self._body_ended = True
            await self._stream.end()
        return []

    async def _deliver(self, stream: ReplyStream) -> None:
        # what the reply stream gives, as Envoy's answers about the body
        try:
            async for output in stream:
                if isinstance(output, Release):
                    await self._answers.put(_streamed(output.data, end_of_stream=False))
                elif isinstance(output, Refuse):
                    await self._answer(self._refusal(output))
                    return
                else:
                    # the end of the body, or an error event in place of the
                    # rest of it; trailers are answered after the body
                    data = output.data if isinstance(output, ErrorEvent) else b""
                    answers = [_streamed(data, end_of_stream=not self._trailers)]
                    if self._trailers:
                        answers.append(
                            pb.ProcessingResponse(
                                response_trailers=pb.TrailersResponse()
                            )
                        )
                    self.finished = True
                    for answer in answers[:-1]:
                        await self._answers.put(answer)
                    await self._answer(answers[-1])
                    return
        except Exception as ex:
            await self._answer(self._refusal(self._not_judged(ex, "reply", reply=True)))

    async def _cut_off_once_shown(self, shown: asyncio.Future[Answer]) -> None:
        # Tell the handler that an error was cut off, once the call that hands
        # it the error has returned. Used when Envoy stopped the exchange
        # during that call.
        await asyncio.wait({shown})
        await self._handler.reply_not_judged(self._id, "cut_off")

    async def _error_passed(self) -> None:
        # Called when the shim gets the last chunk of a provider's error to
        # pass on, so the whole error has arrived. The shim always tells the
        # handler, so that the handler knows the error is whole. The body it
        # gives is empty if there was none, or if it was too large or
        # compressed to copy.
        if not self._error_end_pending:
            return
        self._error_end_pending = False
        copy, self._error_body = self._error_body, None
        await self._handler.error_body(self._id, bytes(copy) if copy else b"")

    def _reply_of(self, body: bytes, *, body_follows: bool = False) -> Reply:
        return Reply(
            id=self._id,
            provider=self._provider,
            format=self._format,
            model=self._model,
            user=None,
            status=self._status,
            content_type=self._content_type,
            body=body,
            body_follows=body_follows,
            headers=self._reply_headers,
        )

    async def _judge(
        self,
        judging: Awaitable[Answer],
        what: str,
        *,
        reply: bool,
        unseen: Callable[[Answer], object] = lambda _: None,
    ) -> Answer:
        def not_judged(ex: Exception) -> Refuse:
            return self._not_judged(ex, what, reply=reply)

        try:
            return await self._judged(judging, not_judged, unseen)
        except Exception as ex:
            return not_judged(ex)

    def _not_sent_on(self, answer: Answer) -> None:
        # Envoy stopped waiting while the request was judged, so a request
        # let go was never sent on, and its reply is cut off before it began,
        # as `close` records one sent on whose reply never began
        if not isinstance(answer, Refuse):
            self._spawn(self._handler.reply_not_judged(self._id, "cut_off"))

    def _not_judged(self, ex: Exception, what: str, *, reply: bool) -> Refuse:
        return refusal_for(ex, what, self._id, reply=reply)

    def _refuse(self, status: int, message: str) -> pb.ProcessingResponse:
        return self._refusal(Refuse(status, message))

    def _refusal(self, refused: Refuse) -> pb.ProcessingResponse:
        self.finished = True
        # a refusal is an error, as the endpoint for proxies bounds it
        status = bounded(refused.status)
        error = error_body(self._format, status, refused.message)
        headers = [_header("content-type", "application/json")]
        if refused.retry_after is not None:
            # a client's SDK waits this long before it sends the request again
            headers.append(_header("retry-after", str(refused.retry_after)))
        return pb.ProcessingResponse(
            immediate_response=pb.ImmediateResponse(
                status=http_status.HttpStatus(
                    code=cast("http_status.StatusCode.ValueType", status)
                ),
                headers=pb.HeaderMutation(set_headers=headers),
                body=json.dumps(error).encode(),
                details="sentinel_refused",
            )
        )


def _streamed(body: bytes, *, end_of_stream: bool) -> pb.ProcessingResponse:
    return pb.ProcessingResponse(
        response_body=pb.BodyResponse(
            response=pb.CommonResponse(
                body_mutation=pb.BodyMutation(
                    streamed_response=pb.StreamedBodyResponse(
                        body=body, end_of_stream=end_of_stream
                    )
                )
            )
        )
    )


def _read(headers: core.HeaderMap) -> dict[str, str]:
    # Envoy sends a value as bytes in `raw_value`, or as text in `value`. For
    # a header sent more than once, this keeps the last value.
    return {
        header.key.lower(): (
            header.raw_value.decode("latin-1") if header.raw_value else header.value
        )
        for header in headers.headers
    }


def _read_every_value(headers: core.HeaderMap) -> dict[str, str]:
    # Read headers that the sidecar keeps and later returns to an eval, so
    # this drops none of their values. Envoy sends a header that arrived more
    # than once as one entry per value. This joins the values with a comma, in
    # order. HTTP gives that the same meaning for every header except
    # `set-cookie`, which the handler never keeps.
    read: dict[str, str] = {}
    for header in headers.headers:
        name = header.key.lower()
        value = header.raw_value.decode("latin-1") if header.raw_value else header.value
        read[name] = f"{read[name]}, {value}" if name in read else value
    return read


def _header(name: str, value: str) -> core.HeaderValueOption:
    return core.HeaderValueOption(
        header=core.HeaderValue(key=name, raw_value=value.encode()),
        append_action=core.HeaderValueOption.OVERWRITE_IF_EXISTS_OR_ADD,
    )


def _model(body: bytes) -> str:
    # the model the request names, as the proxy would name it; a body that
    # can't be read names none, and the handler says why it can't be read
    try:
        parsed: object = read_json(body)
    except ValueError:
        return ""
    if isinstance(parsed, dict):
        model = cast("Mapping[str, object]", parsed).get("model")
        if isinstance(model, str):
            return model
    return ""


# a Gemini model, as its method's path names it
_GEMINI_MODEL = re.compile(r"/models/([^/:?]+):")


def _path_model(path: str) -> str:
    # the model a Gemini request's path names, as the proxy would name it
    found = _GEMINI_MODEL.search(path)
    return found.group(1) if found is not None else ""


_MESSAGE_OVERHEAD = 1024 * 1024
"""Room in a gRPC message for what Envoy sends beside a body."""


def envoy_server(
    handler: Handler,
    *,
    host: str,
    port: int,
    max_body_bytes: int,
    headers: Collection[str] = (),
) -> grpc.aio.Server:
    """A gRPC server for Envoy's `ext_proc` filter, which puts what Envoy hands over to a handler.

    It listens without TLS, for a sidecar that only Envoy reaches. The sidecar's command serves the shim over TLS when it is given a certificate (`--tls-cert`). Start it with `await server.start()`, in an asyncio event loop.

    Args:
        handler: Judges each request and each reply.
        host: The address to listen on.
        port: The port to listen on.
        max_body_bytes: The largest request or reply the shim holds. gRPC's own limit, 4 MiB, is raised to fit it, since Envoy sends a request's body in one message.
        headers: The request headers, besides Inspect's own, that the sentinel is shown, by lowercase name.
    """
    return bind_envoy_server(
        handler, host=host, port=port, max_body_bytes=max_body_bytes, headers=headers
    ).server


class ShimServer(NamedTuple):
    """The Envoy shim's gRPC server, and where it listens."""

    server: grpc.aio.Server
    address: str
    """The host and port, with an IPv6 host in brackets, such as `[::1]:50051`."""
    port: int


def bind_envoy_server(
    handler: Handler,
    *,
    host: str,
    port: int,
    max_body_bytes: int,
    headers: Collection[str] = (),
    tls: ServerTls | None = None,
) -> ShimServer:
    """`envoy_server()`'s server, with the port it bound, which is the one the system chose when `port` is 0.

    Args:
        handler: Judges each request and each reply.
        host: The address to listen on.
        port: The port to listen on, or 0 for one the system chooses.
        max_body_bytes: The largest request or reply the shim holds. gRPC's own limit, 4 MiB, is raised to fit it, since Envoy sends a request's body in one message.
        headers: The request headers, besides Inspect's own, that the sentinel is shown, by lowercase name.
        tls: The certificate to serve, and the CAs Envoy's client certificate must be signed by, or None to serve plain gRPC.

    Raises:
        ValueError: If the shim can't listen over TLS, which gRPC doesn't tell apart: the port is in use, or gRPC can't serve the certificate and key.
    """
    limit = max_body_bytes + _MESSAGE_OVERHEAD
    server = grpc.aio.server(
        options=[
            ("grpc.max_receive_message_length", limit),
            ("grpc.max_send_message_length", limit),
        ]
    )
    rpc.add_ExternalProcessorServicer_to_server(
        EnvoyShim(handler, max_body_bytes=max_body_bytes, headers=headers), server
    )
    # gRPC takes an IPv6 address in brackets, where uvicorn takes it bare
    bound = f"[{host}]" if ":" in host and not host.startswith("[") else host
    if tls is None:
        port = server.add_insecure_port(f"{bound}:{port}")
    else:
        credentials = grpc.ssl_server_credentials(
            [(tls.private_key, tls.cert_chain)],
            root_certificates=tls.client_ca_certs,
            require_client_auth=tls.client_ca_certs is not None,
        )
        try:
            port = server.add_secure_port(f"{bound}:{port}", credentials)
        except RuntimeError as ex:
            # gRPC says only that it failed to bind, which a certificate and
            # key its BoringSSL can't serve makes it do as a port in use does
            raise ValueError(
                f"The Envoy shim couldn't listen over TLS on {bound}:{port} ({ex}): the port may be in use, "
                f"or --tls-cert {tls.cert} and --tls-key {tls.key} may be a certificate and key gRPC can't serve, "
                "such as a three-prime RSA, Ed448 or Brainpool key, which the HTTP ports take. "
                "With --envoy-port, give the sidecar a P-256, P-384 or RSA key, as `python -m inspect_sentinel.sidecar.certs` and `openssl genrsa` make."
            ) from None
    return ShimServer(server, address=f"{bound}:{port}", port=port)
