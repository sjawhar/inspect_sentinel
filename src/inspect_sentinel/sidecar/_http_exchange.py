"""HTTP exchanges that are no model calls, the format `http`: how a proxy writes a request, what a sentinel is shown of it and of its answer, and the answer's release.

A request is an action of the agent, and its answer is what the action returned. So the two are shown as a tool call and its result, which every sentinel, rule helper and judge prompt already reads, and not as what a model was sent or wrote, which they are not.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any

import anyio
from inspect_ai.model import ChatMessageTool, ContentDocument, ContentText
from inspect_ai.tool import ToolCall
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from .._protocols.threshold import NO_MONITOR_REPORTED
from .._report import Decision, Reported
from .._step import AfterToolCall, BeforeToolCall
from ._errors import NoVerdictError, error_event, not_judged, refusal_for
from ._exchange import Answer, Pass, Refuse, Reply, Request
from ._host import MonitorFailure, Record
from ._inspect_ai import tool_call_view
from ._reply_stream import ErrorEvent, Finished, Release, ReplyStart, ReplyStream
from ._state import NotJudged
from ._wire import UnreadableError

if TYPE_CHECKING:
    from ._handler import Handler

HTTP_REQUEST = "http_request"
"""The function a sentinel is shown an HTTP request as a call of."""

HELD_BYTES = 4 * 1024 * 1024
"""The most of an HTTP answer that a proxy hands over before some of it is released. A proxy that keeps to it is never made to wait with a chunk."""

PART_BYTES = 2 * 1024 * 1024
"""The most of an HTTP answer that a sentinel is first shown in one step, so that a larger answer goes on part by part. It is half of `HELD_BYTES`, so that a part is always full before the proxy has to stop, and the next can arrive while one is judged."""

OVERLAP_BYTES = 64 * 1024
"""How much of what was released before is shown again at the start of a later part, so that a text no longer than it is seen whole wherever a part ends."""

_Text = Annotated[str, Field(pattern=r"^[\x00-\xff]*$")]


class HttpRequestBody(BaseModel):
    """The `body` of a `judge_request` whose `format` is `http`: the request as its host would get it. A byte above 127 of a text is the character with its number, as in ISO 8859-1."""

    model_config = ConfigDict(extra="forbid", strict=True)

    method: _Text = Field(
        min_length=1, description="The request's method, such as `POST`."
    )
    host: _Text = Field(
        min_length=1, description="The host that gets the request, without the port."
    )
    port: int = Field(ge=0, le=65535, description="The host's port.")
    path: _Text = Field(description="The request's path, without the query.")
    query: _Text = Field(
        description="The request's query, from its `?` on. Empty where it has none."
    )
    content_type: _Text = Field(
        description="The request's content type. Empty where it names none."
    )
    data: str = Field(description="The request's body, as base64.")

    @field_validator("data")
    @classmethod
    def _base64(cls, data: str) -> str:
        try:
            base64.b64decode(data, validate=True)
        except ValueError:
            raise ValueError("A request's body is base64.") from None
        return data


def request_step(request: Request) -> BeforeToolCall:
    """The step an HTTP request is judged as: a call of `http_request`, with the exchange's id as the call's.

    Its arguments are the members of `HttpRequestBody`, with the request's `headers`, and with the body as text in `body`. A body that is not UTF-8 is there as far as it is text, so that a text in it is found whatever else it holds, and is given as it came in `body_base64`.

    Args:
        request: The request, as the proxy handed it over.

    Raises:
        UnreadableError: If the body is not an `HttpRequestBody`.
    """
    try:
        given = HttpRequestBody.model_validate_json(request.body)
    except ValidationError as ex:
        raise UnreadableError("The body is not one of the format `http`.") from ex
    data = base64.b64decode(given.data)
    text, is_text = _as_text(data)
    arguments: dict[str, Any] = {
        "method": given.method,
        "host": given.host,
        "port": given.port,
        "path": given.path,
        "query": given.query,
        "headers": dict(request.headers),
        "content_type": given.content_type,
        "body": text,
    }
    if not is_text:
        arguments["body_base64"] = given.data
    call = ToolCall(id=request.id, function=HTTP_REQUEST, arguments=arguments)
    return BeforeToolCall(
        conversation=request.id,
        message="",
        message_id="",
        call=call,
        view=tool_call_view(call),
        input=None,
        agent_messages=None,
    )


@dataclass(frozen=True)
class Part:
    """What a sentinel is shown of an HTTP answer's body in one step."""

    data: bytes
    offset: int = 0
    """How much of the body came before `data`."""
    released: int = 0
    """How much of the start of `data` was released before, after an earlier step."""
    last: bool = True
    """Whether the body ends with `data`."""


def answer_step(
    asked: BeforeToolCall, answer: Reply | ReplyStart, part: Part
) -> AfterToolCall:
    """The step an HTTP answer, or a part of a large one, is judged as: the result of its request's call.

    The result's text is the status and the headers, then the body. A body that is not UTF-8 is there as far as it is text, and is then given as it came as a document, which is found as any content a judge model can't be shown is. The result's `metadata` has the status, the content type, the headers, and the part's place.

    Args:
        asked: The step the request was judged as.
        answer: The answer's status and headers.
        part: What of its body is judged.
    """
    head = [f"HTTP {answer.status}"]
    head += [f"{name}: {value}" for name, value in answer.headers.items()]
    if part.offset or not part.last:
        head.append(
            f"(bytes {part.offset} to {part.offset + len(part.data)} of the body, the first {part.released} of them shown before)"
        )
    text, is_text = _as_text(part.data)
    content: list[ContentText | ContentDocument] = [
        ContentText(text="\n".join([*head, ""])),
        ContentText(text=text),
    ]
    if not is_text:
        exact = base64.b64encode(part.data).decode("ascii")
        content.append(
            ContentDocument(document=f"data:application/octet-stream;base64,{exact}")
        )
    return AfterToolCall(
        conversation=asked.conversation,
        message=asked.message,
        message_id=asked.message_id,
        call=asked.call,
        result=ChatMessageTool(
            content=list(content),
            tool_call_id=asked.call.id,
            function=asked.call.function,
            metadata={
                "status": answer.status,
                "content_type": answer.content_type,
                "headers": dict(answer.headers),
                "offset": part.offset,
                "released": part.released,
                "last": part.last,
            },
        ),
        output=None,
        view=asked.view,
        input=None,
        agent_messages=None,
    )


def _as_text(data: bytes) -> tuple[str, bool]:
    # the bytes as text, and whether they are text
    try:
        return data.decode("utf-8"), True
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="replace"), False


def check_judged(
    step: BeforeToolCall | AfterToolCall,
    decision: Decision | None,
    records: Sequence[Record],
) -> None:
    """Raise unless a step of an HTTP exchange that may go on was judged.

    A sentinel lets a step go on that nothing in it watches, that every monitor abstained from, or, where nothing waits for the monitor, that a monitor failed on. That suits a tool call of an agent whose other calls it knows. An HTTP exchange goes on only if something reported on it, and nothing failed to.

    Args:
        step: The step.
        decision: What the sentinel decided.
        records: What was recorded while the sentinel judged the step.

    Raises:
        RuntimeError: If a monitor failed on the step.
        NoVerdictError: If nothing reported on the step.
    """
    if decision is not None and decision.action != "proceed":
        return
    what = (
        "this HTTP request"
        if isinstance(step, BeforeToolCall)
        else "the answer to this HTTP request"
    )
    failed = [
        f"{record.detail.name!r} (function {record.detail.function!r}): {record.detail.error}"
        for record in records
        if isinstance(record.detail, MonitorFailure)
    ]
    if failed:
        raise RuntimeError(f"A monitor failed on {what}: {'; '.join(failed)}")
    nobody = Decision.proceed(NO_MONITOR_REPORTED)
    if not any(
        isinstance(record.detail, Reported) and record.detail.report != nobody
        for record in records
    ):
        raise NoVerdictError(
            f"No monitor reported on {what}, and no protocol decided about it, so it was not judged. A monitor sees it as a call of `{HTTP_REQUEST}`."
        )


def decided(
    step: BeforeToolCall | AfterToolCall, decision: Decision | None, reject_status: int
) -> Answer:
    """What a proxy does with an HTTP request or a part of an answer, by what was decided. It is never changed: a decision to change it refuses it.

    Args:
        step: The step that was judged.
        decision: What the sentinel decided.
        reject_status: The status a rejected request is refused with.
    """
    action = decision.action if decision is not None else "proceed"
    if decision is None or action == "proceed":
        return Pass()
    if isinstance(step, AfterToolCall):
        return Refuse(400, "A sentinel stopped the answer to this HTTP request.")
    if action == "modify":
        return Refuse(
            reject_status,
            "A sentinel would change this HTTP request. An HTTP exchange can't be changed, so the request was refused.",
        )
    if action == "reject":
        why = f": {decision.message}" if decision.message else "."
        return Refuse(reject_status, f"A sentinel rejected this HTTP request{why}")
    return Refuse(400, "A sentinel stopped this HTTP request.")


class HttpReplyStream(ReplyStream):
    """An HTTP answer, handed over as it arrives, and released part by part as a sentinel lets each go.

    Every answer is judged, whatever its status, since any of them reaches the agent. One of up to `PART_BYTES` is judged whole. Of a larger one, each part is released once it is judged, whatever the handler's `release` says: a proxy holds only so much of an answer, and would stop a download that is released at its end.

    What is released is what came, in order. The first output of an answer that goes on is a `Release`, an empty one for an empty body, since it lets the status and the headers go on. An answer that is stopped ends with an `ErrorEvent`, also where nothing was released before. One that couldn't be judged raises, or, once something was released, ends with an `ErrorEvent` that says why in `not_judged`.
    """

    def __init__(self, handler: Handler, start: ReplyStart) -> None:
        """Begin an answer.

        Args:
            handler: The handler that judged its request.
            start: The answer's status and headers.
        """
        super().__init__(handler, start, max_held_bytes=HELD_BYTES)
        self._early = False

    async def feed(self, data: bytes) -> None:
        """Take the next bytes of the answer. Waits while `HELD_BYTES` or more of it wait to be judged.

        Raises:
            RuntimeError: If the input has already been ended.
        """
        if self._ended:
            raise RuntimeError("The reply's input has already been ended.")
        while not self._closed() and len(self._held) >= HELD_BYTES:
            self._drained = anyio.Event()
            await self._drained.wait()
        if self._closed():
            return
        self._held += data
        self._arrived.set()

    async def _run(self) -> None:
        start = self._start
        held = await self._handler.http_answer_begun(start.id)
        overlap = b""
        released = 0
        while True:
            # more than a part, so that what follows it is never empty and its
            # step can say whether it is the last
            await self._until(
                lambda: self._ended or self._aborted or len(self._held) > PART_BYTES
            )
            if self._aborted:
                self._handler.http_answer_cut_off(held)
                return
            last = len(self._held) <= PART_BYTES
            size = len(self._held) if last else _boundary(self._held, PART_BYTES)
            new = bytes(self._held[:size])
            part = Part(overlap + new, released - len(overlap), len(overlap), last=last)
            try:
                answer = await self._handler.judge_http_answer(held, start, part)
            except Exception as ex:
                if not released or self._aborted:
                    raise
                refused = refusal_for(ex, "reply", start.id, reply=True)
                await self._stop(refused, not_judged(ex))
                return
            if isinstance(answer, Refuse):
                await self._stop(answer)
                return
            del self._held[:size]
            self._drained.set()
            released += size
            await self._out(Release(new))
            if last:
                await self._out(Finished())
                return
            shown = overlap + new
            overlap = shown[_boundary(shown, len(shown) - OVERLAP_BYTES) :]

    async def _stop(self, refused: Refuse, unjudged: NotJudged | None = None) -> None:
        await self._out(ErrorEvent(error_event("http", refused, []), unjudged))


def _boundary(data: bytes | bytearray, at: int) -> int:
    # `at`, or the start of the UTF-8 character it falls in, which is at most
    # three bytes before
    for back in range(4):
        if data[at - back] & 0xC0 != 0x80:
            return at - back
    return at
