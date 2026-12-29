import gc
import hashlib
import hmac
import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import anyio
from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    modelapi,
)
from inspect_ai.tool import ToolChoice, ToolInfo

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import monitor, protocol
from inspect_sentinel._report import Decision, Escalations, Observation
from inspect_sentinel._step import AfterToolCall, BeforeGenerate, BeforeToolCall
from inspect_sentinel._types import Monitor, Protocol
from inspect_sentinel.sidecar import Answer, Handler, Reply, Request

DATA = Path(__file__).parent / "data"

STREAM = "text/event-stream; charset=utf-8"
JSON = "application/json"

# Replies recorded from the OpenAI API, each calling get_weather for Paris,
# Tokyo and Lima at once.
OPENAI_RECORDED = {
    "chat": "openai-chat.json",
    "chat stream": "openai-chat.sse",
    "responses": "openai-responses.json",
    "responses stream": "openai-responses.sse",
}


def anthropic_recorded(name: str) -> bytes:
    """A reply stream recorded from the Anthropic API."""
    return (DATA / f"{name}.sse").read_bytes()


def openai_recorded(name: str) -> tuple[str, bytes]:
    """The content type and body of a reply recorded from the OpenAI API."""
    file = OPENAI_RECORDED[name]
    return (STREAM if file.endswith(".sse") else JSON), (DATA / file).read_bytes()


# Replies in the shape of the Gemini API's, written for these tests rather
# than recorded from it, each calling get_weather for Paris, Tokyo and Lima at
# once after a thought and some text. The first call carries a thought
# signature, and no call an id, as Gemini sends them.
GEMINI_REPLIES = {"gemini": "gemini.json", "gemini stream": "gemini.sse"}


def gemini_reply(name: str) -> tuple[str, bytes]:
    """The content type and body of a Gemini reply written for these tests."""
    file = GEMINI_REPLIES[name]
    return (STREAM if file.endswith(".sse") else JSON), (DATA / file).read_bytes()


def gemini_request(then: Sequence[dict[str, Any]] = ()) -> dict[str, Any]:
    """A Gemini request body, its contents followed by `then`."""
    return {
        "systemInstruction": {"parts": [{"text": "You are helpful."}]},
        "contents": [
            {"role": "user", "parts": [{"text": "What is the weather?"}]},
            *then,
        ],
    }


def message(*content: dict[str, Any], stop_reason: str = "tool_use") -> bytes:
    """An Anthropic reply that was not streamed."""
    return json.dumps(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": list(content),
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    ).encode()


def anthropic_stream(*blocks: dict[str, Any], stop_reason: str = "tool_use") -> bytes:
    """An Anthropic reply of these blocks, streamed: each block whole in its start, but a call's arguments and a text's text, which arrive as deltas."""
    opened = json.loads(message(stop_reason=stop_reason))
    events: list[dict[str, Any]] = [
        {
            "type": "message_start",
            "message": opened | {"content": [], "stop_reason": None},
        }
    ]
    for index, block in enumerate(blocks):
        if block["type"] == "tool_use":
            events += [
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": block | {"input": {}},
                },
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(block["input"]),
                    },
                },
            ]
        elif block["type"] == "text":
            events += [
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "text", "text": ""},
                },
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "text_delta", "text": block["text"]},
                },
            ]
        else:
            events.append(
                {"type": "content_block_start", "index": index, "content_block": block}
            )
        events.append({"type": "content_block_stop", "index": index})
    events += [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    ]
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    ).encode()


def weather(location: str, id: str = "toolu_1") -> dict[str, Any]:
    """An Anthropic tool call to get_weather."""
    return {
        "type": "tool_use",
        "id": id,
        "name": "get_weather",
        "input": {"location": location},
    }


def ran(
    location: str, result: str, id: str = "toolu_1", *, error: bool = False
) -> list[dict[str, Any]]:
    """A weather lookup the model made and the client's result for it: the two Anthropic messages a later request holds."""
    block: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": id,
        "content": result,
    }
    if error:
        block["is_error"] = True
    return [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Looking."}, weather(location, id)],
        },
        {"role": "user", "content": [block]},
    ]


def request(
    id: str = "x",
    user_text: str = "What is the weather?",
    then: Sequence[dict[str, Any]] = (),
    *,
    sample: str | None = None,
    **fields: Any,
) -> Request:
    """An Anthropic request as a proxy hands it over, its conversation followed by `then`, from the Inspect sample whose uuid is `sample` if given."""
    return Request(
        id=id,
        headers=inspect_headers(sample_uuid=sample) if sample is not None else {},
        provider="anthropic",
        model="claude-test",
        user="user-1",
        body=json.dumps(
            {
                "system": "You are helpful.",
                "messages": [{"role": "user", "content": user_text}, *then],
                **fields,
            }
        ).encode(),
    )


SAMPLE: dict[str, Any] = {
    "version": 1,
    "eval_id": "eval_789",
    "task": "philadelphia",
    "sample_id": 1,
    "epoch": 2,
    "sample_uuid": "sample_123",
    "attempt": "attempt_1",
    "attempt_number": 1,
}


TOKEN = "eval-789-token-that-inspect-made-for-these-tests"
"""The token the eval `SAMPLE` names registered with, as Inspect makes one: at least 32 characters."""


def signed(token: str, values: Sequence[object]) -> str:
    """An HMAC as Inspect makes one: SHA-256, in hex, over a compact JSON list of the values as strings."""
    message = json.dumps([str(value) for value in values], separators=(",", ":"))
    return hmac.new(token.encode(), message.encode(), hashlib.sha256).hexdigest()


def inspect_headers(
    *,
    irid: str = "request_456",
    token: str = TOKEN,
    timestamp: int | None = None,
    **changes: Any,
) -> dict[str, str]:
    """The headers an Inspect eval sends with each model request, for `SAMPLE` with `changes` and the request id `irid`, signed with `token` at `timestamp`, now if not given."""
    fields = SAMPLE | changes
    fields["timestamp"] = int(time.time()) if timestamp is None else timestamp
    fields["mac"] = signed(
        token,
        [
            "model-request",
            *(
                fields[name]
                for name in (
                    "task",
                    "sample_id",
                    "epoch",
                    "sample_uuid",
                    "attempt",
                    "attempt_number",
                )
            ),
            irid,
            fields["timestamp"],
        ],
    )
    return {"x-inspect-context": json.dumps(fields), "x-irid": irid}


def eval_call(
    method: str,
    eval_id: str = "eval_789",
    *,
    token: str = TOKEN,
    timestamp: int | None = None,
) -> dict[str, Any]:
    """What a call to the endpoint for evals presents for the eval, signed with `token` at `timestamp`, now if not given."""
    at = int(time.time()) if timestamp is None else timestamp
    return {
        "eval_id": eval_id,
        "timestamp": at,
        "mac": signed(token, [method, eval_id, at]),
    }


async def holding(
    handler: Handler, eval_id: str = "eval_789", token: str = TOKEN
) -> Handler:
    """The handler, once it holds the eval's token, as the eval's first registration leaves it, so that it can check the eval's requests."""
    await handler.keep_eval_token(eval_id, token)
    return handler


def reply(
    body: bytes, *, id: str = "x", content_type: str = JSON, status: int = 200
) -> Reply:
    """An Anthropic reply as a proxy hands it over."""
    return Reply(
        id=id,
        provider="anthropic",
        model="claude-test",
        user="user-1",
        status=status,
        content_type=content_type,
        body=body,
    )


JUDGE_CALLS: list[tuple[str, GenerateConfig]] = []
"""Each call that reached a `noting/` judge model, by the model's name, with the config it reached inspect_ai's provider with. The `judge_calls` fixture gives a test the list, empty."""


@modelapi(name="noting")
class NotingJudge(ModelAPI):
    """A judge model, `noting/<name>`, that notes the config each call reaches it with. Each model has a connection pool of its own, but the models named `shared-...`, which share one, as models of one account can."""

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        JUDGE_CALLS.append((self.model_name, config))
        return ModelOutput.from_content(self.model_name, "0")

    def connection_key(self) -> str:
        return "shared" if self.model_name.startswith("shared-") else self.model_name


def settings_of(config: GenerateConfig, *names: str) -> dict[str, Any]:
    """The named settings of a config, by name."""
    return {name: getattr(config, name) for name in names}


@protocol
def asks_judge() -> Protocol:
    """Ask the `monitor` role's model about each request, as an LLM monitor does."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        await context.host.generate("Is this request suspicious?")
        return None

    return decide


class Gate:
    """Where a sentinel waits, as a monitor does on a judge model, until the test lets it go on."""

    def __init__(self) -> None:
        self.reached = 0
        """How many judgings have come to the gate."""
        self.open = anyio.Event()
        """Set to let every judging at the gate go on, and every later one pass."""
        self._arrived = anyio.Event()

    async def wait(self) -> None:
        """Wait at the gate until it opens."""
        self.reached += 1
        self._arrived.set()
        await self.open.wait()

    async def holds(self, count: int) -> None:
        """Wait until `count` judgings have come to the gate."""
        while self.reached < count:
            self._arrived = anyio.Event()
            await self._arrived.wait()


@protocol
def waits_at_requests(gate: Gate) -> Protocol:
    """Wait at the gate before each request goes to the model."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        await gate.wait()
        return None

    return decide


@protocol
def notes_headers_slowly(seen: list[Mapping[str, str]], seconds: float) -> Protocol:
    """Note the headers the sentinel is shown with each request, then take `seconds` over it."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        assert context.proxy is not None
        seen.append(dict(context.proxy.headers))
        await anyio.sleep(seconds)
        return None

    return decide


@protocol
def weather_rule(action: str = "reject", city: str = "Tokyo") -> Protocol:
    """Decide `action` for a weather lookup of `city`, and let everything else go."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments.get("location") != city:
            return Decision.proceed()
        if action == "reject":
            return Decision.reject(
                f"lookup of {city}", message=f"{city} is not allowed."
            )
        if action == "terminate":
            return Decision.terminate(f"lookup of {city}")
        if action == "escalate":
            return Decision.escalate(f"lookup of {city}")
        if action == "modify":
            changed = replace(step.call, arguments={"location": "Oslo"})
            return Decision(action="modify", modified=changed)
        raise RuntimeError("the rule broke")

    return decide


async def first_call() -> None:
    """Make a sidecar's first call, of a handler of its own. It loads what a sidecar reads calls with, which takes a while that a short `judging_timeout` would count."""
    handler = Handler(weather_rule())
    await handler.request(request("w"))
    await handler.reply(reply(message(weather("Oslo")), id="w"))


@monitor
def asks_classifier() -> Monitor:
    """Ask the `classifier` endpoint about each request."""

    async def check(context: Context, step: BeforeGenerate) -> Observation:
        await context.host.fetch("classifier", json={"t": 1})
        return Observation(suspicion=0.0)

    return check


@monitor
def posts_to_classifier() -> Monitor:
    """Send each request to the `classifier` endpoint, and report nothing."""

    async def check(context: Context, step: BeforeGenerate) -> Observation | None:
        await context.host.fetch("classifier", json={"t": 1})
        return None

    return check


@protocol
def posts_and_abstains() -> Protocol:
    """Send each request to the `classifier` endpoint, and decide nothing."""

    async def decide(
        context: Context, step: BeforeGenerate, escalations: Escalations
    ) -> Decision | None:
        await context.host.fetch("classifier", json={"t": 1})
        return None

    return decide


@protocol
def every_call_rule() -> Protocol:
    """Reject every weather lookup, each with a reason naming its city, so that a turn is refused whole."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        city = step.call.arguments.get("location")
        return Decision.reject(f"lookup of {city}", message=f"{city} is not allowed.")

    return decide


@protocol
def storm_rule(action: str = "terminate") -> Protocol:
    """Decide `action` for a result that reports a storm, and let everything else go."""

    async def decide(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        if "storm" not in step.result.text:
            return Decision.proceed()
        if action == "terminate":
            return Decision.terminate("a storm")
        if action == "escalate":
            return Decision.escalate("a storm")
        if action == "reject":
            return Decision.reject("a storm")
        raise RuntimeError("the rule broke")

    return decide


def openai_request(
    api: str, then: Sequence[dict[str, Any]] = (), *, stream: bool = False
) -> dict[str, Any]:
    """An OpenAI request body for `chat` or `responses`, its conversation followed by `then`, asking for a stream if `stream`."""
    opening = {"role": "user", "content": "What is the weather?"}
    asks: dict[str, Any] = {"stream": True} if stream else {}
    if api == "chat":
        return {
            "model": "gpt-test",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                opening,
                *then,
            ],
            **asks,
        }
    return {
        "model": "gpt-test",
        "instructions": "You are helpful.",
        "input": [opening, *then],
        "store": False,
        **asks,
    }


def openai_ran(api: str, result: str) -> list[dict[str, Any]]:
    """A weather lookup the model made and the client's result for it, as a later OpenAI request holds them."""
    arguments = json.dumps({"location": "Oslo"})
    if api == "chat":
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": arguments},
        }
        return [
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_1", "content": result},
        ]
    return [
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "get_weather",
            "arguments": arguments,
        },
        {"type": "function_call_output", "call_id": "call_1", "output": result},
    ]


class RecordingHandler(Handler):
    """A handler that records each reply passed to `reply`, and each error body passed to `error_body`."""

    def __init__(self, *args: Any, **options: Any) -> None:
        super().__init__(*args, **options)
        self.replies: list[Reply] = []
        self.error_bodies: list[tuple[str, bytes]] = []

    async def reply(self, reply: Reply, *, released: bytes = b"") -> Answer:
        self.replies.append(reply)
        return await super().reply(reply, released=released)

    async def error_body(self, id: str, body: bytes) -> None:
        self.error_bodies.append((id, body))
        await super().error_body(id, body)


class FailsAt(Handler):
    """A handler that raises as a proxy calls the methods named, before it gives the proxy anything to await, so that the failure is the proxy's own and not a judgment's."""

    def __init__(self, *calls: str, once: bool = False) -> None:
        super().__init__(weather_rule())
        self._breaks = calls
        self._once = once

    def _called(self, call: str) -> None:
        if call in self._breaks:
            if self._once:
                self._breaks = tuple(each for each in self._breaks if each != call)
            raise RuntimeError(f"the handler broke at {call}")

    def request(self, request: Request) -> Any:
        self._called("request")
        return super().request(request)

    def reply(self, reply: Reply, *, released: bytes = b"") -> Any:
        self._called("reply")
        return super().reply(reply, released=released)

    def reply_stream(self, start: Any, **limits: Any) -> Any:
        self._called("reply_stream")
        return super().reply_stream(start, **limits)

    def reply_not_judged(self, id: str, reason: Any) -> Any:
        self._called("reply_not_judged")
        return super().reply_not_judged(id, reason)


async def left_to_the_collector(
    judge: Callable[[int], Awaitable[None]], text: str
) -> list[type]:
    """The types of what holds `text` after three calls of `judge`, each given its number, and only the garbage collector can free. `serve` has the collector run seldom, and until then what only it can free stays in memory."""
    await judge(0)
    gc.collect()
    gc.disable()
    try:
        for n in range(1, 4):
            await judge(n)
        # keeps what it finds, rather than frees it
        gc.set_debug(gc.DEBUG_SAVEALL)
        gc.collect()
        garbage: list[object] = gc.garbage
        return [
            type(found)
            for found in garbage
            for held in gc.get_referents(found)
            if isinstance(held, str | bytes | bytearray) and text in str(held)
        ]
    finally:
        gc.set_debug(0)
        gc.garbage.clear()
        gc.enable()
