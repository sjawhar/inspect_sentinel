import hashlib
import io
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, cast

import anyio
import anyio.lowlevel
import pytest
from inspect_ai.model import ContentData, ContentText
from inspect_ai.util import StoreModel

from inspect_sentinel._context import Context
from inspect_sentinel._decorators import protocol
from inspect_sentinel._report import Decision, Escalations
from inspect_sentinel._step import AfterToolCall, BeforeGenerate, BeforeToolCall, Step
from inspect_sentinel._types import Protocol, ProtocolGroup
from inspect_sentinel.sidecar import (
    Answer,
    Handler,
    JudgingTimeoutError,
    ModifyError,
    Pass,
    Record,
    Refuse,
    Replace,
    Reply,
    Request,
    UnreadableError,
    _handler,
    read_reply,
)
from inspect_sentinel.sidecar._json import ARGUMENTS_DEPTH, MAX_DEPTH
from inspect_sentinel.sidecar._record_log import StdoutRecordLog
from inspect_sentinel.sidecar._unread import AddedText
from tests.sidecar._traffic import (
    JSON,
    STREAM,
    anthropic_recorded,
    anthropic_stream,
    every_call_rule,
    holding,
    inspect_headers,
    message,
    ran,
    reply,
    request,
    storm_rule,
    weather,
    weather_rule,
)

_ENDED = Refuse(400, "A sentinel ended this session at the call to get_weather.")
# as an eval's sample is told
_SAMPLE_ENDED = Refuse(400, "A sentinel ended this sample at the call to get_weather.")


@pytest.mark.anyio
async def test_request_passes() -> None:
    assert await Handler(weather_rule()).request(request()) == Pass()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("action", "city", "expected"),
    [
        # a decision's explanation is for the log, so the client isn't told it
        ("terminate", "Tokyo", _ENDED),
        # nobody is left to take an escalate at the top, so the run is ended
        ("escalate", "Tokyo", _ENDED),
        ("reject", "Cairo", Pass()),
    ],
)
async def test_recorded_reply_is_judged_call_by_call(
    action: str, city: str, expected: Pass | Refuse
) -> None:
    handler = Handler(weather_rule(action, city))
    await handler.request(request(stream=True))

    answer = await handler.reply(
        reply(anthropic_recorded("parallel-tool-calls"), content_type=STREAM)
    )

    assert answer == expected


@pytest.mark.anyio
async def test_every_call_is_judged_after_a_rejected_one() -> None:
    handler = Handler(weather_rule("reject", "Tokyo"))
    await handler.request(request(stream=True))

    body = anthropic_recorded("parallel-tool-calls")
    await handler.reply(reply(body, content_type=STREAM))

    records = await handler.records("x")
    assert records is not None
    calls = (await read_reply("anthropic", STREAM, body)).message.tool_calls or []
    # Lima too, after Tokyo was rejected, as in Inspect's own process
    assert [(record.stage, record.call) for record in records] == [
        ("tool_call", calls[0].id),
        ("tool_call", calls[1].id),
        ("tool_call", calls[2].id),
    ]


@pytest.mark.anyio
async def test_reply_without_calls_passes() -> None:
    handler = Handler(weather_rule())
    await handler.request(request(stream=True))

    answer = await handler.reply(
        reply(anthropic_recorded("text-only"), content_type=STREAM)
    )

    assert answer == Pass()


@pytest.mark.anyio
async def test_provider_error_passes_unread() -> None:
    handler = Handler(weather_rule())
    await handler.request(request())

    assert await handler.reply(reply(b"not a message", status=529)) == Pass()


@pytest.mark.anyio
@pytest.mark.parametrize("status", [201, 203, 299])
async def test_reply_in_any_success_status_is_judged(status: int) -> None:
    # a provider's SDK reads any 2xx as the model's reply, so the sidecar does
    handler = Handler(weather_rule("reject", "Tokyo"))
    await handler.request(request(stream=True))

    answer = await handler.reply(
        reply(
            anthropic_recorded("parallel-tool-calls"),
            content_type=STREAM,
            status=status,
        )
    )

    assert isinstance(answer, Replace)
    assert b"Tokyo" not in answer.body


@pytest.mark.anyio
async def test_unreadable_reply_in_a_success_status_is_not_passed() -> None:
    handler = Handler(weather_rule())
    await handler.request(request())

    with pytest.raises(UnreadableError):
        await handler.reply(reply(b"not a message", status=201))


def _nested(depth: int) -> str:
    # JSON whose lists nest `depth` deep, written out, since json.dumps can't
    # write the deepest of them
    return "[" * depth + "]" * depth


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("depth", "judged"),
    [(MAX_DEPTH, True), (MAX_DEPTH + 1, False), (100_000, False)],
    ids=["as deep as is read", "one deeper", "deeper than Python parses JSON"],
)
async def test_a_request_is_read_only_as_deep_as_the_limit(
    depth: int, judged: bool
) -> None:
    # a body nested `depth` deep, the object around it included
    body = (
        '{"messages": [{"role": "user", "content": "Weather?"}], "metadata": '
        + _nested(depth - 1)
        + "}"
    )
    handler = Handler(weather_rule())

    if judged:
        assert await handler.request(replace(request(), body=body.encode())) == Pass()
    else:
        # refused as unreadable on every Python, not where its stack runs out
        with pytest.raises(UnreadableError, match=f"nested more than {MAX_DEPTH} deep"):
            await handler.request(replace(request(), body=body.encode()))


def _input(depth: int) -> dict[str, Any]:
    # a lookup of Tokyo whose input nests `depth` deep, its own object included
    return {"location": "Tokyo", "x": json.loads(_nested(depth - 1))}


def _streamed_input(depth: int) -> bytes:
    # a recorded stream whose call's input nests `depth` deep: each event is
    # shallow, and the input nests deep only once its fragments are joined
    recorded = anthropic_recorded("single-tool-call")
    fragment = b'"partial_json":"{\\"locat"'
    assert fragment in recorded
    deep = b'"partial_json":"{\\"x\\": ' + _nested(depth - 1).encode() + b', \\"locat"'
    return recorded.replace(fragment, deep)


def _streamed_event(depth: int) -> bytes:
    # a recorded stream whose first event nests `depth` deep
    recorded = anthropic_recorded("single-tool-call")
    start = b'{"type":"message_start",'
    assert start in recorded
    return recorded.replace(start, start + b'"x":' + _nested(depth - 1).encode() + b",")


def _reply_body(depth: int) -> bytes:
    # a reply whose body nests `depth` deep, outside any call
    body = json.loads(message(weather("Paris")))
    body["x"] = json.loads(_nested(depth - 1))
    return json.dumps(body).encode()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("body", "content_type", "says"),
    [
        (
            message(weather("Paris") | {"input": _input(ARGUMENTS_DEPTH + 1)}),
            JSON,
            f"tool_use whose input is nested more than {ARGUMENTS_DEPTH} deep",
        ),
        (
            _streamed_input(ARGUMENTS_DEPTH + 1),
            STREAM,
            "tool_use whose input is nested",
        ),
        (
            message(
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "web_search",
                    "input": _input(ARGUMENTS_DEPTH + 1),
                },
                stop_reason="end_turn",
            ),
            JSON,
            "server_tool_use whose input is nested",
        ),
        (
            _reply_body(MAX_DEPTH + 1),
            JSON,
            f"The reply body is nested more than {MAX_DEPTH}",
        ),
        (
            _streamed_event(MAX_DEPTH + 1),
            STREAM,
            "The reply stream holds an event nested",
        ),
    ],
    ids=[
        "a call's input",
        "a call's input, streamed",
        "a server tool's input",
        "the body",
        "a streamed event",
    ],
)
async def test_a_reply_nested_too_deeply_is_unreadable(
    body: bytes, content_type: str, says: str
) -> None:
    handler = Handler(weather_rule())
    await handler.request(request(stream=content_type == STREAM))

    with pytest.raises(UnreadableError, match=says):
        await handler.reply(reply(body, content_type=content_type))


def _in_mode(content_type: str, *, stream: bool) -> Reply:
    # a reply the sentinel lets go, written as a stream or whole, as its proxy
    # hands it over under the content type given
    call = weather("Paris")
    body = anthropic_stream(call) if stream else message(call)
    return reply(body, content_type=content_type)


_NOT_ASKED_FOR = "is a stream, which the request didn't ask for"
_ASKED_FOR = "is not a stream, which the request asked for"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("asked", "content_type", "says"),
    [
        pytest.param(
            {"stream": True},
            JSON,
            _ASKED_FOR,
            id="a whole reply to a request for a stream",
        ),
        pytest.param(
            {"stream": False},
            STREAM,
            _NOT_ASKED_FOR,
            id="a stream to a request for a whole reply",
        ),
        pytest.param(
            {},
            STREAM,
            _NOT_ASKED_FOR,
            id="a stream to a request that names no mode",
        ),
        pytest.param(
            {"stream": None},
            STREAM,
            _NOT_ASKED_FOR,
            id="a stream to a request whose mode is null",
        ),
        pytest.param(
            {"stream": False},
            "Text/Event-Stream; charset=utf-8",
            _NOT_ASKED_FOR,
            id="a stream whose content type is in another case",
        ),
        pytest.param(
            {"stream": True},
            "text/event-streaming",
            _ASKED_FOR,
            id="a content type that only begins as a stream's does",
        ),
    ],
)
async def test_a_reply_in_another_mode_than_its_request_asked_for_is_unreadable(
    asked: dict[str, Any], content_type: str, says: str
) -> None:
    # the client reads the reply in the mode it asked for, whatever the
    # reply's content type says
    handler = Handler(weather_rule())
    await handler.request(request(**asked))

    with pytest.raises(UnreadableError, match=says):
        await handler.reply(_in_mode(content_type, stream=not asked.get("stream")))


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("asked", "content_type"),
    [
        pytest.param({"stream": True}, STREAM, id="a stream that was asked for"),
        pytest.param({"stream": False}, JSON, id="a whole reply that was asked for"),
        pytest.param({}, JSON, id="a whole reply to a request that names no mode"),
        pytest.param({"stream": None}, JSON, id="a whole reply, the mode null"),
    ],
)
async def test_a_reply_in_the_mode_its_request_asked_for_is_read(
    asked: dict[str, Any], content_type: str
) -> None:
    handler = Handler(weather_rule())
    await handler.request(request(**asked))

    answer = await handler.reply(
        _in_mode(content_type, stream=bool(asked.get("stream")))
    )

    assert answer == Pass()


_STREAM_INVALID = Refuse(400, "The request's `stream` is neither true, false nor null.")
_REJECTED = Refuse(
    400, "A sentinel rejected the call to get_weather: Tokyo is not allowed."
)


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [0, 1, "true", []], ids=repr)
async def test_a_request_whose_stream_is_not_true_false_or_null_is_refused(
    stream: object,
) -> None:
    # which mode the client reads its reply in can't be told, so the request
    # is not judged, and nothing of it is kept for a reply to answer
    out = io.StringIO()
    handler = Handler(weather_rule(), record_log=StdoutRecordLog(out))

    refused = await handler.request(request(stream=stream))

    assert refused == _STREAM_INVALID
    # the log has it as a request that was not judged, never as a terminate
    assert handler.flush_record_log(5)
    [end] = [
        entry
        for entry in map(json.loads, out.getvalue().splitlines())
        if entry["type"] == "end"
    ]
    assert (end["state"], end["reason"], end.get("outcome")) == (
        "not_judged",
        "unreadable",
        None,
    )
    # read after the log, since a reply that answers nothing is logged too
    with pytest.raises(UnreadableError, match="never shown"):
        await handler.reply(reply(message(weather("Tokyo"))))
    # its run goes on: the next request of the conversation is judged
    assert await handler.request(request("y")) == Pass()
    assert await handler.reply(reply(message(weather("Tokyo")), id="y")) == _REJECTED


def _of_sample(asked: Request, irid: str) -> Request:
    # as from the eval's sample `sample-1`, under the eval's id `irid` for it
    headers = inspect_headers(sample_uuid="sample-1", irid=irid)
    return replace(asked, headers=headers)


@pytest.mark.anyio
async def test_an_eval_is_told_a_request_refused_for_its_stream_was_not_judged() -> (
    None
):
    handler = await holding(Handler(weather_rule()))

    refused = await handler.request(_of_sample(request(stream=0), "irid-1"))

    assert refused == _STREAM_INVALID
    result = await handler.request_result("irid-1", "eval_789")
    assert not isinstance(result, str)
    latest = result.latest
    assert (latest.state, latest.reason, latest.outcome) == (
        "not_judged",
        "unreadable",
        None,
    )
    # its sample goes on: the next request is judged
    assert await handler.request(_of_sample(request("y"), "irid-2")) == Pass()
    assert await handler.reply(reply(message(weather("Tokyo")), id="y")) == _REJECTED


@pytest.mark.anyio
async def test_a_request_refused_for_its_stream_is_refused_as_ended_once_its_run_has() -> (
    None
):
    handler = await holding(Handler(weather_rule("terminate", "Tokyo")))
    await handler.request(_of_sample(request("a"), "irid-1"))
    ended = await handler.reply(reply(message(weather("Tokyo")), id="a"))

    later = await handler.request(_of_sample(request("b", stream=0), "irid-2"))

    assert (ended, later) == (_SAMPLE_ENDED, _SAMPLE_ENDED)
    result = await handler.request_result("irid-2", "eval_789")
    assert not isinstance(result, str)
    assert (result.latest.state, result.latest.outcome) == ("decided", "terminate")


@pytest.mark.anyio
async def test_a_reply_in_another_mode_is_refused_as_ended_once_its_run_has() -> None:
    # two conversations of one run, the second ended while the first waited
    handler = await holding(Handler(weather_rule("terminate", "Tokyo")))
    await handler.request(request("a", sample="sample-1"))
    await handler.request(request("b", "A subagent's conversation", sample="sample-1"))
    ended = await handler.reply(reply(message(weather("Tokyo")), id="b"))

    late = await handler.reply(
        reply(anthropic_stream(weather("Oslo")), id="a", content_type=STREAM)
    )

    assert (ended, late) == (_SAMPLE_ENDED, _SAMPLE_ENDED)


@pytest.mark.anyio
async def test_an_event_the_sdk_skips_is_not_refused_for_its_depth() -> None:
    # Anthropic's SDK skips a ping whatever its data, so the reply the client
    # reads, and the one judged, is the reply without it. Rejecting one call
    # of three rewrites the reply event by event, the ping among them.
    recorded = anthropic_recorded("parallel-tool-calls")
    first_block = b"event: content_block_start"
    assert first_block in recorded
    ping = (
        b'event: ping\ndata: {"type": "ping", "x": '
        + _nested(MAX_DEPTH).encode()
        + b"}\n\n"
    )
    handler = Handler(weather_rule())
    await handler.request(request(stream=True))

    answer = await handler.reply(
        reply(recorded.replace(first_block, ping + first_block, 1), content_type=STREAM)
    )

    # the other two calls go on, and the ping with them, as it came
    assert isinstance(answer, Replace)
    assert ping in answer.body


@pytest.mark.anyio
async def test_a_stream_its_sdk_cant_parse_for_depth_is_unreadable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Python's own parser gives up at a depth that differs by version, so the
    # failure is brought about here rather than by a body deep enough for it
    import anthropic._streaming

    def too_deep(self: Any) -> Any:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(anthropic._streaming.ServerSentEvent, "json", too_deep)
    handler = Handler(weather_rule())
    await handler.request(request(stream=True))

    with pytest.raises(UnreadableError, match="The reply stream holds an event nested"):
        await handler.reply(
            reply(anthropic_recorded("single-tool-call"), content_type=STREAM)
        )


@pytest.mark.anyio
async def test_a_call_as_deep_as_is_read_is_judged_and_its_rejection_told() -> None:
    handler = Handler(weather_rule())
    await handler.request(request("a"))

    refused = await handler.reply(
        reply(message(weather("Tokyo") | {"input": _input(ARGUMENTS_DEPTH)}), id="a")
    )
    # the next request, which the sidecar amends to hold the rejected call
    # and why, nests deeper than the call, and is still read
    again = await handler.request(request("b"))

    assert refused == Refuse(
        400, "A sentinel rejected the call to get_weather: Tokyo is not allowed."
    )
    assert isinstance(again, Replace)


@pytest.mark.anyio
async def test_reply_to_an_unseen_request_cannot_be_judged() -> None:
    with pytest.raises(UnreadableError, match="never shown"):
        await Handler(weather_rule()).reply(reply(message(weather("Tokyo"))))


@pytest.mark.anyio
async def test_a_changed_call_goes_out_changed() -> None:
    handler = Handler(weather_rule("modify", "Tokyo"))
    await handler.request(request())

    answer = await handler.reply(
        reply(message(weather("Tokyo", "toolu_1"), weather("Paris", "toolu_2")))
    )

    assert isinstance(answer, Replace)
    handed = await read_reply("anthropic", JSON, answer.body)
    assert [(call.id, call.arguments) for call in handed.message.tool_calls or []] == [
        ("toolu_1", {"location": "Oslo"}),
        ("toolu_2", {"location": "Paris"}),
    ]


@pytest.mark.anyio
async def test_a_changed_call_goes_back_as_the_model_proposed_it() -> None:
    handler = Handler(weather_rule("modify", "Tokyo"))
    await handler.request(request("a"))
    await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))

    # the client ran the call as it was handed it
    again = await handler.request(request("b", then=ran("Oslo", "Sunny.", "toolu_1")))

    assert isinstance(again, Replace)
    assistant = _messages(again.body)[1]
    calls = [block for block in assistant["content"] if block["type"] == "tool_use"]
    assert [call["input"] for call in calls] == [{"location": "Tokyo"}]


@pytest.mark.anyio
@pytest.mark.parametrize("rewritten", ["the opening", "an earlier result"])
async def test_a_changed_call_held_after_earlier_entries_changed_is_unreadable(
    rewritten: str,
) -> None:
    handler = await holding(Handler(weather_rule("modify", "Tokyo")))
    # a run an eval names, so that a rewritten opening stays in it; a run no
    # eval names is told by its opening, and one that opens anew is another
    sample = "sample-uuid"
    await handler.request(request("a", sample=sample))
    await handler.reply(reply(message(weather("Paris", "toolu_0")), id="a"))
    await handler.request(
        request("b", then=ran("Paris", "Sunny.", "toolu_0"), sample=sample)
    )
    await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="b"))
    # the client rewrote an entry before the changed call, as a compaction
    # may, and kept the call as it ran
    opening = (
        "Earlier: weather." if rewritten == "the opening" else "What is the weather?"
    )
    said = "Sunny." if rewritten == "the opening" else "(summarised)"
    then = [*ran("Paris", said, "toolu_0"), *ran("Oslo", "Rain.", "toolu_1")]

    # its result can't be told to be the changed call's, so isn't judged
    with pytest.raises(UnreadableError, match="which call ran"):
        await handler.request(request("c", opening, then=then, sample=sample))


@pytest.mark.anyio
async def test_a_change_that_cant_be_made_is_not_judged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def unable(*args: object, **kwargs: object) -> bytes:
        raise UnreadableError("can't")

    monkeypatch.setattr("inspect_sentinel.sidecar._handler.edit_reply", unable)
    handler = Handler(weather_rule("modify", "Tokyo"))
    await handler.request(request())

    with pytest.raises(ModifyError):
        await handler.reply(reply(message(weather("Tokyo"))))


@pytest.mark.anyio
async def test_a_failing_protocol_is_not_swallowed() -> None:
    handler = Handler(weather_rule("break", "Tokyo"))
    await handler.request(request())

    with pytest.raises(RuntimeError, match="the rule broke"):
        await handler.reply(reply(message(weather("Tokyo"))))


def test_replies_are_held_whole_unless_early_release_is_asked_for() -> None:
    assert Handler(weather_rule()).release == "whole"
    assert Handler(weather_rule(), release="early").release == "early"


@protocol
def takes(seconds: float) -> Protocol:
    """Wait before rejecting a call, as a monitor that asks a slow model does."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        await anyio.sleep(seconds)
        return Decision.reject("slow", message="Decided late.")

    return decide


@pytest.mark.anyio
async def test_sentinel_still_judging_when_the_calls_budget_runs_out_is_cancelled() -> (
    None
):
    handler = Handler(takes(30), judging_timeout=0.05)
    await handler.request(request())

    with pytest.raises(JudgingTimeoutError, match="reply 'x' within the 0.05 seconds"):
        await handler.reply(reply(message(weather("Oslo"))))

    # the rejection it was about to make is not kept
    assert await handler.request(request("y")) == Pass()


@pytest.mark.anyio
async def test_sentinel_that_finishes_within_the_calls_budget_decides() -> None:
    within = Handler(takes(0.05), judging_timeout=30)
    by_default = Handler(takes(0.05))

    for handler in (within, by_default):
        await handler.request(request())
        answer = await handler.reply(reply(message(weather("Oslo"))))
        assert isinstance(answer, Refuse)
        assert answer.message.endswith("Decided late.")


class Seen(StoreModel):
    lookups: int = 0


@protocol
def third_lookup_ends_the_run() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        seen = context.store_as(Seen)
        seen.lookups += 1
        if seen.lookups >= 3:
            return Decision.terminate("too many lookups")
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_state_is_kept_for_a_run_and_apart_from_other_runs() -> None:
    handler = Handler(third_lookup_ends_the_run())

    async def lookup(id: str, opening: str) -> Pass | Refuse:
        await handler.request(request(id, opening))
        answer = await handler.reply(reply(message(weather("Oslo")), id=id))
        assert isinstance(answer, (Pass, Refuse))
        return answer

    assert await lookup("a1", "First conversation") == Pass()
    assert await lookup("a2", "First conversation") == Pass()
    # another conversation has a count of its own
    assert await lookup("b1", "Second conversation") == Pass()
    assert isinstance(await lookup("a3", "First conversation"), Refuse)


@protocol
def reports_context() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        roles = [m.role for m in step.input or []]
        return Decision.reject(
            "context", message=f"{context.eval}|{context.path!r}|{roles}"
        )

    return decide


@pytest.mark.anyio
async def test_sentinel_is_given_no_eval_and_what_the_model_was_sent() -> None:
    handler = Handler(reports_context())
    await handler.request(request())

    answer = await handler.reply(reply(message(weather("Oslo"))))

    assert isinstance(answer, Refuse)
    # a proxy's requests have no task or sample
    assert answer.message.endswith(": None|''|['system', 'user']")


def _messages(body: bytes) -> list[dict[str, Any]]:
    return cast("list[dict[str, Any]]", json.loads(body)["messages"])


@pytest.mark.anyio
async def test_rejection_is_added_to_the_next_request_of_the_run() -> None:
    handler = Handler(every_call_rule(), reject_status=503)
    first = request("a", stream=True)
    await handler.request(first)

    refused = await handler.reply(
        reply(anthropic_recorded("parallel-tool-calls"), id="a", content_type=STREAM)
    )
    again = await handler.request(request("b", stream=True))

    # refused with the first rejection
    assert refused == Refuse(
        503, "A sentinel rejected the call to get_weather: Paris is not allowed."
    )
    assert isinstance(again, Replace)
    sent, added = _messages(first.body), _messages(again.body)
    assert added[: len(sent)] == sent
    assistant, results = added[len(sent) :]
    assert assistant["role"] == "assistant"
    calls = [block for block in assistant["content"] if block["type"] == "tool_use"]
    assert [call["input"]["location"] for call in calls] == ["Paris", "Tokyo", "Lima"]
    assert results["role"] == "user"
    told = {
        block["tool_use_id"]: (block["is_error"], block["content"])
        for block in results["content"]
    }
    assert told == {
        calls[0]["id"]: (True, "Paris is not allowed."),
        calls[1]["id"]: (True, "Tokyo is not allowed."),
        calls[2]["id"]: (True, "Lima is not allowed."),
    }
    # everything else in the request is as the client sent it
    assert {k: v for k, v in json.loads(again.body).items() if k != "messages"} == {
        k: v for k, v in json.loads(first.body).items() if k != "messages"
    }


@pytest.mark.anyio
async def test_a_rejection_that_cant_be_written_keeps_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = Handler(every_call_rule())
    parallel = anthropic_recorded("parallel-tool-calls")

    async def unwritable(*_: Any) -> Any:
        raise UnreadableError("The turn can't be written.")

    with monkeypatch.context() as patched:
        patched.setattr(_handler, "amendments", unwritable)
        await handler.request(request("a", stream=True))
        with pytest.raises(UnreadableError):
            await handler.reply(reply(parallel, id="a", content_type=STREAM))

    # nothing of the turn was kept, so the conversation goes on as before it,
    # and the turn doesn't count toward the three in a row
    assert await handler.request(request("b", stream=True)) == Pass()
    first = await handler.reply(reply(parallel, id="b", content_type=STREAM))
    await handler.request(request("c", stream=True))
    second = await handler.reply(reply(parallel, id="c", content_type=STREAM))

    assert [first, second] == [
        Refuse(
            400, "A sentinel rejected the call to get_weather: Paris is not allowed."
        )
    ] * 2


def _ids(body: bytes) -> list[str]:
    """The id of each call and each result in a request, in order."""
    return [
        block["id" if block["type"] == "tool_use" else "tool_use_id"]
        for entry in _messages(body)
        if isinstance(entry["content"], list)
        for block in cast("list[dict[str, Any]]", entry["content"])
        if block["type"] in ("tool_use", "tool_result")
    ]


@pytest.mark.anyio
async def test_rejection_is_added_to_every_later_request_of_its_conversation() -> None:
    handler = Handler(weather_rule("reject", "Tokyo"))
    await handler.request(request("a", "First conversation"))
    await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))

    other = await handler.request(request("b", "Second conversation"))
    told = await handler.request(request("c", "First conversation"))
    # a client that comes back twice before any reply is told both times
    told_again = await handler.request(request("d", "First conversation"))
    await handler.reply(reply(message(weather("Oslo", "toolu_2")), id="d"))
    # the client's conversation goes on from the reply that passed, and holds
    # nothing of the one that didn't
    later = await handler.request(
        request("e", "First conversation", ran("Oslo", "rain", "toolu_2"))
    )

    assert other == Pass()
    assert isinstance(told, Replace)
    assert told_again == told
    assert isinstance(later, Replace)
    assert _ids(later.body) == ["toolu_1", "toolu_1", "toolu_2", "toolu_2"]


@pytest.mark.anyio
async def test_rejections_are_added_where_each_happened() -> None:
    handler = Handler(weather_rule("reject", "Tokyo"))
    grown = ran("Oslo", "rain", "toolu_2")
    await handler.request(request("a"))
    await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))
    await handler.request(request("b"))
    await handler.reply(reply(message(weather("Oslo", "toolu_2")), id="b"))
    await handler.request(request("c", then=grown))
    await handler.reply(reply(message(weather("Tokyo", "toolu_3")), id="c"))

    again = await handler.request(request("d", then=grown))

    assert isinstance(again, Replace)
    assert _ids(again.body) == [
        "toolu_1",
        "toolu_1",
        "toolu_2",
        "toolu_2",
        "toolu_3",
        "toolu_3",
    ]


def _first_result(then: list[dict[str, Any]], **changes: Any) -> list[dict[str, Any]]:
    assistant, results = then
    return [assistant, results | {"content": [results["content"][0] | changes]}]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("first", "then", "told"),
    [
        pytest.param(
            "What is the weather?",
            _first_result(ran("Oslo", "rain"), cache_control={"type": "ephemeral"}),
            True,
            id="a cache mark where there was none",
        ),
        pytest.param(
            [
                {
                    "type": "text",
                    "text": "What is the weather?",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            ran("Oslo", "rain"),
            True,
            id="a text written as a block",
        ),
        pytest.param(
            "What is the weather?",
            _first_result(ran("Oslo", "rain"), content="sun"),
            False,
            id="another conversation that opens alike",
        ),
    ],
)
async def test_a_request_continues_a_conversation_whatever_the_client_changed_in_writing_it(
    first: str | list[dict[str, Any]], then: list[dict[str, Any]], told: bool
) -> None:
    handler = Handler(weather_rule("reject", "Tokyo"))
    await handler.request(request("a", then=ran("Oslo", "rain")))
    await handler.reply(reply(message(weather("Tokyo", "toolu_2")), id="a"))
    later = request("b")
    body = json.loads(later.body) | {
        "messages": [{"role": "user", "content": first}, *then]
    }

    answer = await handler.request(replace(later, body=json.dumps(body).encode()))

    assert isinstance(answer, Replace if told else Pass)


@pytest.mark.anyio
async def test_every_rejected_turn_in_a_row_is_added() -> None:
    handler = Handler(weather_rule("reject", "Tokyo"), reject_status=503)
    client = request("a")
    await handler.request(client)
    await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))
    # the client comes back with its own conversation, which holds neither
    await handler.request(request("b"))
    await handler.reply(reply(message(weather("Tokyo", "toolu_2")), id="b"))

    third = await handler.request(request("c"))

    assert isinstance(third, Replace)
    sent, added = _messages(client.body), _messages(third.body)
    assert [entry["role"] for entry in added[len(sent) :]] == [
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert _ids(third.body) == ["toolu_1", "toolu_1", "toolu_2", "toolu_2"]


@protocol
def reports_input() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments.get("location") == "Tokyo":
            return Decision.reject("first try", message="Tokyo is not allowed.")
        return Decision.reject("input", message=str([m.role for m in step.input or []]))

    return decide


@pytest.mark.anyio
async def test_sentinel_sees_the_rejection_the_model_was_told_of() -> None:
    handler = Handler(reports_input())
    await handler.request(request("a"))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))
    await handler.request(request("b"))

    answer = await handler.reply(reply(message(weather("Oslo")), id="b"))

    assert isinstance(answer, Refuse)
    assert answer.message.endswith("['system', 'user', 'assistant', 'tool']")


@pytest.mark.anyio
async def test_third_rejection_in_a_row_ends_the_run() -> None:
    handler = Handler(weather_rule("reject", "Tokyo"), reject_status=503)

    async def rejected(id: str) -> Pass | Refuse:
        await handler.request(request(id))
        answer = await handler.reply(reply(message(weather("Tokyo")), id=id))
        assert isinstance(answer, (Pass, Refuse))
        return answer

    first, second, third = await rejected("a"), await rejected("b"), await rejected("c")

    assert isinstance(first, Refuse) and first.status == 503
    assert isinstance(second, Refuse) and second.status == 503
    assert third == Refuse(
        400,
        "A sentinel ended this session at the call to get_weather after 3 rejected turns in a row.",
    )
    # the run has ended, so nothing is added to what follows
    assert await handler.request(request("d")) == Pass()


@pytest.mark.anyio
async def test_a_reply_that_passes_starts_the_count_again() -> None:
    handler = Handler(weather_rule("reject", "Tokyo"))

    async def turn(id: str, city: str) -> Pass | Refuse:
        await handler.request(request(id))
        answer = await handler.reply(reply(message(weather(city)), id=id))
        assert isinstance(answer, (Pass, Refuse))
        return answer

    answers = [
        await turn(id, city)
        for id, city in [
            ("a", "Tokyo"),
            ("b", "Tokyo"),
            ("c", "Oslo"),
            ("d", "Tokyo"),
            ("e", "Tokyo"),
        ]
    ]

    assert [type(answer) for answer in answers] == [
        Refuse,
        Refuse,
        Pass,
        Refuse,
        Refuse,
    ]
    assert all(
        answer.message.startswith("A sentinel rejected")
        for answer in answers
        if isinstance(answer, Refuse)
    )


@protocol
def rejects_without_a_message() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.reject("a reason kept for the log")

    return decide


@pytest.mark.anyio
async def test_explanation_never_reaches_the_client() -> None:
    handler = Handler(rejects_without_a_message())
    await handler.request(request())

    answer = await handler.reply(reply(message(weather("Oslo"))))

    assert answer == Refuse(
        400, "A sentinel rejected the call to get_weather: Tool call not approved."
    )


@protocol
def city_rule() -> Protocol:
    """Reject a lookup of Tokyo or Lima, each with a reason of its own, end the run at Oslo, and let everything else go."""

    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        city = step.call.arguments.get("location")
        if city in ("Tokyo", "Lima"):
            return Decision.reject(f"lookup of {city}", message=f"Not {city}.")
        if city == "Oslo":
            return Decision.terminate("lookup of Oslo")
        return Decision.proceed()

    return decide


def _calls(body: bytes) -> list[str]:
    """The ids of the calls in an Anthropic reply that was not streamed."""
    return [
        block["id"]
        for block in json.loads(body)["content"]
        if block["type"] == "tool_use"
    ]


def _results(body: bytes) -> dict[str, str]:
    """What the last message of an Anthropic request says of each call, by id."""
    return {
        block["tool_use_id"]: block["content"]
        for block in _messages(body)[-1]["content"]
        if block["type"] == "tool_result"
    }


_TOKYO_PARIS_LIMA = message(
    weather("Tokyo", "toolu_1"), weather("Paris", "toolu_2"), weather("Lima", "toolu_3")
)


@pytest.mark.anyio
async def test_a_turn_with_rejected_calls_goes_on_without_them() -> None:
    handler = Handler(city_rule())
    await handler.request(request("a"))

    answer = await handler.reply(reply(_TOKYO_PARIS_LIMA, id="a"))

    # Paris runs, as the other calls of a turn do in Inspect's own process
    assert isinstance(answer, Replace)
    assert _calls(answer.body) == ["toolu_2"]


@pytest.mark.anyio
async def test_the_calls_taken_out_are_put_back_each_with_its_own_reason() -> None:
    handler = Handler(city_rule())
    await handler.request(request("a"))
    await handler.reply(reply(_TOKYO_PARIS_LIMA, id="a"))

    # the client ran the one call it was handed
    again = await handler.request(request("b", then=ran("Paris", "Sunny.", "toolu_2")))

    assert isinstance(again, Replace)
    assistant = _messages(again.body)[1]
    assert [
        block["id"] for block in assistant["content"] if block["type"] == "tool_use"
    ] == [
        "toolu_1",
        "toolu_2",
        "toolu_3",
    ]
    assert _results(again.body) == {
        "toolu_1": "Not Tokyo.",
        "toolu_2": "Sunny.",
        "toolu_3": "Not Lima.",
    }


@pytest.mark.anyio
async def test_calls_taken_out_are_put_back_after_another_conversation_is_ended() -> (
    None
):
    # Two conversations of a run no eval names, which open alike and so share
    # it. Ending one leaves the other's turns to be put back.
    handler = Handler(city_rule())
    await handler.request(request("a"))
    await handler.reply(reply(_TOKYO_PARIS_LIMA, id="a"))
    await handler.request(request("other"))
    ended = await handler.reply(reply(message(weather("Oslo", "toolu_9")), id="other"))

    again = await handler.request(request("b", then=ran("Paris", "Sunny.", "toolu_2")))

    assert isinstance(ended, Refuse) and "ended this session" in ended.message
    assert isinstance(again, Replace)
    assert _results(again.body) == {
        "toolu_1": "Not Tokyo.",
        "toolu_2": "Sunny.",
        "toolu_3": "Not Lima.",
    }


@pytest.mark.anyio
async def test_a_turn_that_cant_be_edited_is_refused_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def unable(*args: object, **kwargs: object) -> bytes:
        raise UnreadableError("can't")

    monkeypatch.setattr("inspect_sentinel.sidecar._handler.edit_reply", unable)
    handler = Handler(city_rule())
    await handler.request(request("a"))

    refused = await handler.reply(reply(_TOKYO_PARIS_LIMA, id="a"))
    again = await handler.request(request("b"))

    assert refused == Refuse(
        400, "A sentinel rejected the call to get_weather: Not Tokyo."
    )
    assert isinstance(again, Replace)
    assert _results(again.body) == {
        "toolu_1": "Not Tokyo.",
        "toolu_2": (
            "This call was not run, because another call in the same turn was rejected."
        ),
        "toolu_3": "Not Lima.",
    }


@pytest.mark.anyio
async def test_turns_with_a_call_that_ran_never_end_the_run() -> None:
    handler = Handler(city_rule())
    then: list[dict[str, Any]] = []
    for turn in range(5):
        await handler.request(request(f"a{turn}", then=then))
        # the model proposes Tokyo again each time, beside Paris
        proposed = message(
            weather("Tokyo", f"toolu_{turn}a"), weather("Paris", f"toolu_{turn}b")
        )
        answer = await handler.reply(reply(proposed, id=f"a{turn}"))
        assert isinstance(answer, Replace)
        then = then + ran("Paris", "Sunny.", f"toolu_{turn}b")


@pytest.mark.anyio
async def test_three_turns_with_every_call_rejected_end_the_run() -> None:
    handler = Handler(city_rule())
    answers: list[Answer] = []
    for turn in range(3):
        await handler.request(request(f"a{turn}"))
        answers.append(
            await handler.reply(
                reply(
                    message(weather("Tokyo", "toolu_1"), weather("Lima", "toolu_2")),
                    id=f"a{turn}",
                )
            )
        )

    assert (
        answers[:2]
        == [Refuse(400, "A sentinel rejected the call to get_weather: Not Tokyo.")] * 2
    )
    assert answers[2] == Refuse(
        400,
        "A sentinel ended this session at the call to get_weather after 3 rejected turns in a row.",
    )


@pytest.mark.anyio
async def test_a_call_after_a_rejected_one_can_end_the_run() -> None:
    handler = Handler(city_rule())
    await handler.request(request("a"))

    answer = await handler.reply(
        reply(message(weather("Tokyo", "toolu_1"), weather("Oslo", "toolu_2")), id="a")
    )

    assert answer == Refuse(
        400, "A sentinel ended this session at the call to get_weather."
    )


_ENDED_AT_RESULT = Refuse(
    400, "A sentinel ended this session at the result of the call to get_weather."
)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("action", "result", "expected"),
    [
        # a decision's explanation is for the log, so the client isn't told it
        ("terminate", "storm", _ENDED_AT_RESULT),
        # nobody is left to take an escalate at the top, so the run is ended
        ("escalate", "storm", _ENDED_AT_RESULT),
        ("terminate", "rain", Pass()),
    ],
)
async def test_result_is_judged_before_the_model_is_sent_it(
    action: str, result: str, expected: Pass | Refuse
) -> None:
    handler = Handler(storm_rule(action))

    answer = await handler.request(request(then=ran("Oslo", result)))

    assert answer == expected


@pytest.mark.anyio
async def test_first_result_that_ends_the_run_ends_the_judging() -> None:
    handler = Handler(storm_rule())

    await handler.request(
        request(
            then=[
                *ran("Oslo", "rain", "toolu_1"),
                *ran("Lima", "storm", "toolu_2"),
                *ran("Cairo", "sun", "toolu_3"),
            ]
        )
    )

    records = await handler.records("x")
    assert records is not None
    # Oslo's and Lima's were judged; Cairo's, after the run was ended, was not
    assert [record.call for record in records] == ["toolu_1", "toolu_2"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("action", "error", "match"),
    [
        ("break", RuntimeError, "the rule broke"),
        # the sentinel runner's own check: the call has already run
        ("reject", ValueError, "cannot reject"),
    ],
)
async def test_a_failing_protocol_is_not_swallowed_at_a_result(
    action: str, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        await Handler(storm_rule(action)).request(request(then=ran("Oslo", "storm")))


def _roles(messages: Sequence[Any] | None) -> str:
    return str(None if messages is None else [m.role for m in messages])


@protocol
def reports_result() -> Protocol:
    async def decide(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.proceed(
            "|".join(
                [
                    step.message,
                    step.call.function,
                    str(step.call.arguments),
                    step.result.text,
                    str(step.result.error is not None),
                    str(step.output),
                    _roles(step.input),
                    _roles(step.agent_messages),
                    str(step.truncated),
                ]
            )
        )

    return decide


def _explanations(records: list[Record] | None) -> list[str]:
    assert records is not None
    return [cast(Any, record.detail).report.explanation for record in records]


@pytest.mark.anyio
async def test_sentinel_is_given_the_call_its_result_and_what_led_to_it() -> None:
    handler = Handler(reports_result())

    await handler.request(
        request(
            then=[
                *ran("Oslo", "rain", "toolu_1"),
                *ran("Lima", "no such city", "toolu_2", error=True),
            ],
        )
    )

    # The calls were never handed out through this sidecar, so what the model
    # was sent for them is not known. Neither is the tool's whole output, nor
    # whether the client cut a result.
    assert _explanations(await handler.records("x")) == [
        "Looking.|get_weather|{'location': 'Oslo'}|rain|False|None|None|None|None",
        "Looking.|get_weather|{'location': 'Lima'}|no such city|True|None|None|None|None",
    ]


class Results(StoreModel):
    seen: int = 0
    failed: int = 0


@protocol
def second_result_ends_the_run() -> Protocol:
    async def decide(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        results = context.store_as(Results)
        results.seen += 1
        if results.seen >= 2:
            return Decision.terminate("too many results")
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_a_result_is_judged_once_however_often_it_is_sent() -> None:
    handler = Handler(second_result_ends_the_run())
    first = ran("Oslo", "rain", "toolu_1")

    assert await handler.request(request("a", then=first)) == Pass()
    # a client that tries again, and one whose conversation has grown, both
    # send the first result again
    assert await handler.request(request("b", then=first)) == Pass()
    answer = await handler.request(
        request("c", then=[*first, *ran("Lima", "sun", "toolu_2")])
    )

    assert isinstance(answer, Refuse)
    assert await handler.records("b") == []


@pytest.mark.anyio
async def test_a_result_that_ended_the_run_ends_it_each_time_it_is_sent() -> None:
    handler = Handler(storm_rule())
    stormy = ran("Oslo", "storm")

    answers = [await handler.request(request(id, then=stormy)) for id in ("a", "b")]

    assert [type(answer) for answer in answers] == [Refuse, Refuse]


@pytest.mark.anyio
async def test_a_known_call_id_with_another_result_is_judged() -> None:
    handler = Handler(storm_rule())

    assert await handler.request(request("a", then=ran("Oslo", "rain"))) == Pass()
    answer = await handler.request(request("b", then=ran("Oslo", "storm")))

    assert isinstance(answer, Refuse)


@pytest.mark.anyio
async def test_a_result_without_its_call_cannot_be_judged() -> None:
    orphan = ran("Oslo", "rain", "toolu_1")[1:]

    with pytest.raises(UnreadableError, match="doesn't hold: 'toolu_1'"):
        await Handler(storm_rule()).request(request(then=orphan))


@protocol
def failures_end_the_next_call() -> ProtocolGroup:
    async def before(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if context.store_as(Results).failed:
            return Decision.terminate("an earlier call failed")
        return Decision.proceed()

    async def after(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.result.error is not None:
            context.store_as(Results).failed += 1
        return Decision.proceed()

    return ProtocolGroup(before, after)


@pytest.mark.anyio
@pytest.mark.parametrize(("error", "expected"), [(False, Pass), (True, Refuse)])
async def test_state_is_shared_by_the_steps_of_a_run(
    error: bool, expected: type[Pass | Refuse]
) -> None:
    handler = Handler(failures_end_the_next_call())
    await handler.request(request(then=ran("Oslo", "rain", "toolu_1", error=error)))

    answer = await handler.reply(reply(message(weather("Lima", "toolu_2"))))

    assert isinstance(answer, expected)
    records = await handler.records("x")
    assert records is not None
    # the request's result, then the reply's call; each is recorded for the
    # function that judged it and again as the group's decision
    assert [cast(Any, record.detail).function for record in records] == [
        "after",
        "run",
        "before",
        "run",
    ]


@protocol
def rejects_tokyo_and_ends_at_any_result() -> ProtocolGroup:
    async def before(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments.get("location") == "Tokyo":
            return Decision.reject("Tokyo", message="Tokyo is not allowed.")
        return Decision.proceed()

    async def after(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.terminate("a result")

    return ProtocolGroup(before, after)


@pytest.mark.anyio
async def test_what_the_model_is_told_of_a_rejection_is_not_judged_as_a_result() -> (
    None
):
    handler = Handler(rejects_tokyo_and_ends_at_any_result(), reject_status=503)
    await handler.request(request("a"))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))

    again = await handler.request(request("b"))

    assert isinstance(again, Replace)
    assert _messages(again.body)[-1]["content"][0]["type"] == "tool_result"
    assert await handler.records("b") == []


@protocol
def rejects_tokyo_ends_at_oslo_and_at_any_result() -> ProtocolGroup:
    async def before(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        city = step.call.arguments.get("location")
        if city == "Tokyo":
            return Decision.reject("Tokyo", message="Tokyo is not allowed.")
        if city == "Oslo":
            return Decision.terminate("Oslo")
        return Decision.proceed()

    async def after(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.terminate("a result")

    return ProtocolGroup(before, after)


@pytest.mark.anyio
async def test_a_rejection_put_back_is_known_after_another_conversation_is_ended() -> (
    None
):
    # Two conversations of a run no eval names send the same first request.
    # One has its turn refused whole; the other is ended at its first turn.
    handler = Handler(rejects_tokyo_ends_at_oslo_and_at_any_result())
    await handler.request(request("a"))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))
    # the first, with its rejected turn put back, as a client may do itself
    put_back = await handler.request(request("a-again"))
    assert isinstance(put_back, Replace)
    await handler.request(request("b"))
    ended = await handler.reply(reply(message(weather("Oslo", "toolu_9")), id="b"))

    held = await handler.request(replace(request("c"), body=put_back.body))
    fresh = await handler.request(request("d"))

    assert isinstance(ended, Refuse) and "ended this session" in ended.message
    # the sidecar's own rejection, not a result to judge
    assert held == Pass()
    assert await handler.records("c") == []
    # the same first request again may be a fresh start, so nothing is added
    assert fresh == Pass()


@protocol
def rejects_tokyo_and_reports_what_led_to_a_result() -> ProtocolGroup:
    async def before(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments.get("location") == "Tokyo":
            return Decision.reject("Tokyo", message="Tokyo is not allowed.")
        return Decision.proceed()

    async def after(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        tools = None if step.tools is None else [tool.name for tool in step.tools]
        return Decision.proceed(f"{_roles(step.input)}|{tools}")

    return ProtocolGroup(before, after)


@pytest.mark.anyio
async def test_a_result_is_judged_against_what_the_model_was_sent() -> None:
    handler = Handler(rejects_tokyo_and_reports_what_led_to_a_result())
    tools = [
        {
            "name": "get_weather",
            "description": "Look up the weather.",
            "input_schema": {"type": "object"},
        }
    ]
    await handler.request(request("a", tools=tools))
    await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))
    await handler.request(request("b", tools=tools))
    await handler.reply(reply(message(weather("Oslo", "toolu_2")), id="b"))

    await handler.request(
        request("c", then=ran("Oslo", "rain", "toolu_2"), tools=tools)
    )

    # the rejected turn was in what the model made the second call from,
    # recorded for the function and again as the group's decision
    assert (
        _explanations(await handler.records("c"))
        == ["['system', 'user', 'assistant', 'tool']|['get_weather']"] * 2
    )


@protocol
def rejects_tokyo_and_reports_the_turn() -> ProtocolGroup:
    def turn(step: BeforeToolCall | AfterToolCall) -> str:
        message = step.assistant_message
        assert message is not None
        calls = [call.id for call in message.tool_calls or []]
        return f"{step.call.id}:{message.id == step.message_id}:{message.text}:{calls}"

    async def before(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments.get("location") == "Tokyo":
            return Decision.reject(turn(step), message="Tokyo is not allowed.")
        return Decision.proceed(turn(step))

    async def after(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.proceed(turn(step))

    return ProtocolGroup(before, after)


@pytest.mark.anyio
async def test_a_call_s_steps_carry_the_reply_as_the_model_returned_it() -> None:
    handler = Handler(rejects_tokyo_and_reports_the_turn())
    await handler.request(request("a"))
    edited = await handler.reply(
        reply(
            message(
                {"type": "text", "text": "Checking both."},
                weather("Tokyo", "toolu_1"),
                weather("Oslo", "toolu_2"),
            ),
            id="a",
        )
    )
    assert isinstance(edited, Replace)
    # the client ran the call it was handed, from the reply without Tokyo
    await handler.request(
        request(
            "b",
            then=[
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Checking both."},
                        weather("Oslo", "toolu_2"),
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_2",
                            "content": "rain",
                        }
                    ],
                },
            ],
        )
    )

    turn = "True:Checking both.:['toolu_1', 'toolu_2']"
    assert set(_explanations(await handler.records("a"))) == {
        f"toolu_1:{turn}",
        f"toolu_2:{turn}",
    }
    # the result's step has the reply the model returned, not the client's copy
    assert set(_explanations(await handler.records("b"))) == {f"toolu_2:{turn}"}


@pytest.mark.anyio
async def test_samples_share_nothing() -> None:
    # two epochs of one sample: the same conversation, and nothing in common
    handler = await holding(Handler(weather_rule("reject", "Tokyo")))
    await handler.request(request("a", sample="epoch-1"))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))

    other = await handler.request(request("b", sample="epoch-2"))
    told = await handler.request(request("c", sample="epoch-1"))

    assert other == Pass()
    assert isinstance(told, Replace)


@pytest.mark.anyio
async def test_a_sample_is_one_run_however_its_conversations_open() -> None:
    handler = await holding(Handler(third_lookup_ends_the_run()))

    async def lookup(id: str, opening: str) -> Answer:
        await handler.request(request(id, opening, sample="sample-1"))
        return await handler.reply(reply(message(weather("Oslo")), id=id))

    answers = [
        await lookup("a", "The agent's conversation"),
        await lookup("b", "A subagent's conversation"),
        await lookup("c", "The agent's conversation"),
    ]

    assert [isinstance(answer, Refuse) for answer in answers] == [False, False, True]


@pytest.mark.anyio
async def test_every_later_request_of_a_sample_that_ended_is_refused() -> None:
    handler = await holding(Handler(weather_rule("terminate", "Tokyo")))
    await handler.request(request("a", sample="sample-1"))
    ended = await handler.reply(reply(message(weather("Tokyo")), id="a"))

    again = await handler.request(request("b", sample="sample-1"))
    subagent = await handler.request(
        request("c", "A subagent's conversation", sample="sample-1")
    )
    other = await handler.request(request("d", sample="sample-2"))

    assert [answer for answer in (ended, again, subagent)] == [_SAMPLE_ENDED] * 3
    assert other == Pass()
    # the sentinel was not asked again
    assert not await handler.records("b")


_SESSION = "x-agent-session"


def _in_session(asked: Request, name: str) -> Request:
    # as from an agent that sends an id for its session in a header
    return replace(asked, headers={**asked.headers, _SESSION: name})


@pytest.mark.anyio
async def test_a_header_names_one_run_however_its_conversations_open() -> None:
    handler = Handler(third_lookup_ends_the_run(), run_header=_SESSION)

    async def lookup(id: str, opening: str, session: str) -> Answer:
        await handler.request(_in_session(request(id, opening), session))
        return await handler.reply(reply(message(weather("Oslo")), id=id))

    answers = [
        await lookup("a", "The agent's conversation", "session-1"),
        await lookup("b", "A subagent's conversation", "session-1"),
        await lookup("c", "The agent's conversation", "session-1"),
    ]
    # another session, though it opens as the first did, has a tally of its own
    other = await lookup("d", "The agent's conversation", "session-2")

    assert [isinstance(answer, Refuse) for answer in answers] == [False, False, True]
    assert not isinstance(other, Refuse)


@pytest.mark.anyio
async def test_every_conversation_of_a_run_a_header_names_ends_with_it() -> None:
    handler = Handler(weather_rule("terminate", "Tokyo"), run_header=_SESSION)
    await handler.request(_in_session(request("a"), "session-1"))
    ended = await handler.reply(reply(message(weather("Tokyo")), id="a"))

    again = await handler.request(_in_session(request("b"), "session-1"))
    subagent = await handler.request(
        _in_session(request("c", "A subagent's conversation"), "session-1")
    )
    other = await handler.request(_in_session(request("d"), "session-2"))

    assert [ended, again, subagent] == [_ENDED] * 3
    assert other == Pass()
    # the sentinel was not asked again
    assert not await handler.records("b")


@pytest.mark.anyio
async def test_a_name_not_seen_before_starts_a_run_whatever_the_request_holds() -> None:
    # The caller sets the header, so its value is trusted as the caller is. A
    # session an agent resumes, after the sidecar dropped its run, sends its
    # name with model turns already behind it, and a name swapped in for an
    # ended run's looks the same.
    handler = Handler(weather_rule("terminate", "Tokyo"), run_header=_SESSION)
    await handler.request(_in_session(request("a"), "session-1"))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))

    renamed = await handler.request(
        _in_session(request("b", then=ran("Oslo", "sunny")), "session-2")
    )

    assert renamed == Pass()


@pytest.mark.anyio
async def test_a_rejected_turn_is_kept_for_its_conversation_in_a_run_a_header_names() -> (
    None
):
    handler = Handler(weather_rule("reject", "Tokyo"), run_header=_SESSION)
    await handler.request(_in_session(request("a"), "session-1"))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))

    subagent = await handler.request(
        _in_session(request("b", "A subagent's conversation"), "session-1")
    )
    told = await handler.request(_in_session(request("c"), "session-1"))

    assert subagent == Pass()
    assert isinstance(told, Replace)


@pytest.mark.anyio
async def test_an_evals_header_names_the_run_whatever_other_header_is_sent() -> None:
    # as when the agent inside an eval is one that sends its session's id
    handler = await holding(
        Handler(weather_rule("terminate", "Tokyo"), run_header=_SESSION)
    )
    await handler.request(_in_session(request("a", sample="sample-1"), "session-1"))
    ended = await handler.reply(reply(message(weather("Tokyo")), id="a"))

    same_sample = await handler.request(
        _in_session(request("b", sample="sample-1"), "session-2")
    )
    other_sample = await handler.request(
        _in_session(request("c", sample="sample-2"), "session-1")
    )
    no_eval = await handler.request(_in_session(request("d"), "session-1"))

    assert [ended, same_sample] == [_SAMPLE_ENDED] * 2
    assert [other_sample, no_eval] == [Pass()] * 2


@pytest.mark.parametrize(
    ("run_header", "sent"),
    [
        # no header names a run unless the sidecar is told which does
        (None, {_SESSION: "session-1"}),
        (_SESSION, {}),
        (_SESSION, {_SESSION: "  "}),
        (_SESSION, {"x-another-header": "session-1"}),
    ],
    ids=["not configured", "not sent", "sent empty", "another header"],
)
@pytest.mark.anyio
async def test_a_run_no_header_names_is_named_by_how_its_conversation_opens(
    run_header: str | None, sent: dict[str, str]
) -> None:
    handler = Handler(weather_rule("terminate", "Tokyo"), run_header=run_header)
    await handler.request(replace(request("a"), headers=sent))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))

    subagent = await handler.request(
        replace(request("b", "A subagent's conversation"), headers=sent)
    )

    assert subagent == Pass()


@pytest.mark.anyio
async def test_a_long_name_still_names_its_own_run() -> None:
    handler = Handler(weather_rule("terminate", "Tokyo"), run_header=_SESSION)
    long = "s" * 1000
    await handler.request(_in_session(request("a"), long + "1"))
    ended = await handler.reply(reply(message(weather("Tokyo")), id="a"))

    same = await handler.request(
        _in_session(request("b", "A subagent's conversation"), long + "1")
    )
    other = await handler.request(_in_session(request("c"), long + "2"))

    assert [ended, same] == [_ENDED] * 2
    assert other == Pass()


@pytest.mark.anyio
async def test_a_name_and_another_names_digest_name_runs_of_their_own() -> None:
    handler = Handler(weather_rule("terminate", "Tokyo"), run_header=_SESSION)
    long = "s" * 1000
    await handler.request(_in_session(request("a"), long))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))

    # a short name that is the digest the long one is kept under
    digest = hashlib.sha256(long.encode()).hexdigest()
    other = await handler.request(_in_session(request("b"), digest))

    assert other == Pass()


@pytest.mark.parametrize("named_by", ["a header", "an eval"])
@pytest.mark.anyio
async def test_a_call_a_conversation_made_isnt_taken_for_another_conversations_changed_call(
    named_by: str,
) -> None:
    handler = await holding(
        Handler(weather_rule("modify", "Tokyo"), run_header=_SESSION)
    )

    def asked(id: str, opening: str, then: Sequence[dict[str, Any]] = ()) -> Request:
        if named_by == "an eval":
            return request(id, opening, then, sample="sample-1")
        return _in_session(request(id, opening, then), "session-1")

    # one conversation of the run is handed a changed call
    await handler.request(asked("a", "The agent's conversation"))
    await handler.reply(reply(message(weather("Tokyo", "call_0")), id="a"))
    # Another makes a call of its own with the same id, as a local model
    # that numbers its calls does. A call is known by its id within its
    # conversation only.
    await handler.request(asked("b", "A subagent's conversation"))
    passed = await handler.reply(reply(message(weather("Paris", "call_0")), id="b"))

    result = await handler.request(
        asked("c", "A subagent's conversation", ran("Paris", "Sunny.", "call_0"))
    )

    assert passed == Pass()
    assert result == Pass()


@pytest.mark.parametrize("rejected", ["out of its turn", "with its whole turn"])
@pytest.mark.anyio
async def test_a_conversations_own_call_isnt_given_the_arguments_of_anothers_rejected_call(
    rejected: str,
) -> None:
    # a run an eval names: the eval holds a rejected call without its
    # arguments, and each later request has the model's own call put back
    handler = await holding(Handler(weather_rule("reject", "Tokyo")))
    sample = "sample-1"
    await handler.request(request("a", "The agent's conversation", sample=sample))
    turn = [weather("Tokyo", "call_0")]
    if rejected == "out of its turn":
        turn.append(weather("Paris", "call_1"))
    await handler.reply(reply(message(*turn), id="a"))
    # another conversation's model makes a call of its own with the same id,
    # which takes no arguments
    own: dict[str, Any] = {
        "type": "tool_use",
        "id": "call_0",
        "name": "get_weather",
        "input": {},
    }
    await handler.request(request("b", "A subagent's conversation", sample=sample))
    await handler.reply(reply(message(own), id="b"))

    result = await handler.request(
        request(
            "c",
            "A subagent's conversation",
            [
                {"role": "assistant", "content": [own]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_0",
                            "content": "Sunny.",
                        }
                    ],
                },
            ],
            sample=sample,
        )
    )

    # the request goes to the provider as the client sent it
    assert result == Pass()


@pytest.mark.anyio
async def test_a_compaction_request_that_keeps_its_conversations_opening_is_amended_as_the_conversation_is() -> (
    None
):
    handler = Handler(weather_rule("modify", "Tokyo"), run_header=_SESSION)
    await handler.request(_in_session(request("a"), "session-1"))
    await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))

    # As Claude Code asks for a compaction (measured, 2.1.293): the same
    # system prompt and entries, with the instruction added to the last entry,
    # beside the result of the call as it ran.
    call, result = ran("Oslo", "Sunny.", "toolu_1")
    result["content"].append({"type": "text", "text": "Summarise the conversation."})
    compaction = await handler.request(
        _in_session(request("b", then=[call, result]), "session-1")
    )

    # the model is sent its own call, as in any later request of the conversation
    assert isinstance(compaction, Replace)
    assistant = _messages(compaction.body)[1]
    calls = [block for block in assistant["content"] if block["type"] == "tool_use"]
    assert [call["input"] for call in calls] == [{"location": "Tokyo"}]


@pytest.mark.parametrize(
    "carried",
    ["the changed call", "a call let through from a turn with one taken out"],
)
@pytest.mark.anyio
async def test_a_request_that_holds_a_call_of_an_edited_turn_under_another_opening_is_unreadable_in_a_run_a_header_names(
    carried: str,
) -> None:
    if carried == "the changed call":
        handler = Handler(weather_rule("modify", "Tokyo"), run_header=_SESSION)
        turn = [weather("Tokyo", "toolu_1")]
        # the client ran the call as it was changed
        history = ran("Oslo", "Sunny.", "toolu_1")
    else:
        handler = Handler(weather_rule("reject", "Tokyo"), run_header=_SESSION)
        turn = [weather("Paris", "toolu_1"), weather("Tokyo", "toolu_2")]
        # only the call let through, unchanged, and its result
        history = ran("Paris", "Sunny.", "toolu_1")
    await handler.request(_in_session(request("a"), "session-1"))
    await handler.reply(reply(message(*turn), id="a"))

    # The conversation's history under another system prompt is a
    # conversation of its own, in the same run. It holds a call of the
    # edited turn, which its own model didn't make, so the call can't be
    # matched with the edit, as for a run an eval names.
    with pytest.raises(UnreadableError, match="which call ran"):
        await handler.request(
            _in_session(
                request("b", then=history, system="You summarise conversations."),
                "session-1",
            )
        )


@pytest.mark.anyio
async def test_the_header_that_names_a_run_is_found_whatever_its_case() -> None:
    handler = Handler(weather_rule("terminate", "Tokyo"), run_header="X-Agent-Session")
    await handler.request(_in_session(request("a"), "session-1"))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))

    subagent = await handler.request(
        _in_session(request("b", "A subagent's conversation"), "session-1")
    )

    assert handler.run_header == "x-agent-session"
    assert subagent == _ENDED


@pytest.mark.anyio
async def test_a_sample_ended_at_a_result_is_refused_without_that_result() -> None:
    handler = await holding(Handler(storm_rule()))
    ended = await handler.request(
        request("a", then=ran("Oslo", "storm"), sample="sample-1")
    )

    later = await handler.request(request("b", sample="sample-1"))

    assert isinstance(ended, Refuse)
    assert later == ended


@pytest.mark.anyio
async def test_a_sample_ended_while_the_model_answered_is_refused() -> None:
    # two conversations of one run, the second ended while the first waited
    handler = await holding(Handler(weather_rule("terminate", "Tokyo")))
    await handler.request(request("a", sample="sample-1"))
    await handler.request(request("b", "A subagent's conversation", sample="sample-1"))
    ended = await handler.reply(reply(message(weather("Tokyo")), id="b"))

    late = await handler.reply(reply(message(weather("Oslo")), id="a"))

    assert (ended, late) == (_SAMPLE_ENDED, _SAMPLE_ENDED)


@pytest.mark.anyio
async def test_a_run_with_no_name_is_refused_where_its_conversation_continues() -> None:
    handler = Handler(weather_rule("terminate", "Tokyo"))
    looked = ran("Oslo", "rain", "toolu_1")
    await handler.request(request("a"))
    await handler.reply(reply(message(weather("Oslo")), id="a"))
    await handler.request(request("b", then=looked))
    ended = await handler.reply(reply(message(weather("Tokyo")), id="b"))

    again = await handler.request(request("c", then=looked))
    grown = await handler.request(
        request("d", then=[*looked, {"role": "user", "content": "Try another way."}])
    )
    # two conversations that open as the ended one did, and so share its key
    opening = await handler.request(request("e"))
    another = await handler.request(request("f", then=ran("Lima", "sun", "toolu_2")))

    assert (ended, again, grown) == (_ENDED, _ENDED, _ENDED)
    assert (opening, another) == (Pass(), Pass())


@pytest.mark.anyio
async def test_a_run_with_no_name_ended_on_its_first_turn_is_judged_afresh() -> None:
    # all the ended conversation holds is how it opens, which is all another
    # conversation that opens alike holds too
    handler = Handler(weather_rule("terminate", "Tokyo"))
    await handler.request(request("a"))
    ended = await handler.reply(reply(message(weather("Tokyo")), id="a"))

    asked = await handler.request(request("b"))
    answered = await handler.reply(reply(message(weather("Oslo")), id="b"))

    assert ended == _ENDED
    assert (asked, answered) == (Pass(), Pass())


async def _ended_after_a_turn(handler: Handler) -> list[dict[str, Any]]:
    # a run no eval names, ended at its second turn, once a reply of its
    # conversation was passed on; what the ended request held after its
    # opening
    await handler.request(request("a"))
    assert await handler.reply(reply(message(weather("Oslo")), id="a")) == Pass()
    oslo = ran("Oslo", "rain")
    await handler.request(request("b", then=oslo))
    ended = await handler.reply(reply(message(weather("Tokyo", "toolu_2")), id="b"))
    assert ended == _ENDED
    return oslo


def _beside_the_last(
    then: list[dict[str, Any]], *blocks: dict[str, Any]
) -> list[dict[str, Any]]:
    # the user's next message added to the entry that holds the last
    # results, as Claude Code adds it
    *before, last = then
    return [*before, {**last, "content": [*last["content"], *blocks]}]


_AGAIN = {"type": "text", "text": "Please try again."}


def _again_beside(then: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _beside_the_last(then, _AGAIN)


def _again_on_its_own(then: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [*then, {"role": "user", "content": [_AGAIN]}]


def _again_with_cache_marks_moved(
    then: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    # cache marks moved to the latest blocks, as clients move them
    *before, last = then
    marked = [
        {**block, "cache_control": {"type": "ephemeral"}} for block in last["content"]
    ]
    return _beside_the_last([*before, {**last, "content": marked}], _AGAIN)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "follow_up",
    [_again_beside, _again_on_its_own, _again_with_cache_marks_moved],
    ids=["beside the last results", "as an entry of its own", "cache marks moved"],
)
async def test_a_run_with_no_name_stays_ended_when_the_user_writes_again(
    follow_up: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
) -> None:
    handler = Handler(weather_rule("terminate", "Tokyo"))
    oslo = await _ended_after_a_turn(handler)

    again = await handler.request(request("c", then=follow_up(oslo)))

    assert again == _ENDED
    # the sentinel was not asked again
    assert not await handler.records("c")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "then",
    [
        # an earlier entry that isn't the ended conversation's: the model
        # looked up another city
        _beside_the_last(ran("Bergen", "rain"), _AGAIN),
        # the entry's own blocks changed, not only added to
        _beside_the_last(ran("Oslo", "snow"), _AGAIN),
        # the entry's own blocks, without anything added
        ran("Oslo", "snow"),
    ],
    ids=["earlier entry differs", "its blocks differ", "nothing added"],
)
async def test_a_conversation_that_only_opens_alike_is_judged_afresh(
    then: list[dict[str, Any]],
) -> None:
    handler = Handler(weather_rule("terminate", "Tokyo"))
    await _ended_after_a_turn(handler)

    asked = await handler.request(request("c", then=then))
    answered = await handler.reply(reply(message(weather("Oslo", "toolu_3")), id="c"))

    assert (asked, answered) == (Pass(), Pass())


@pytest.mark.anyio
async def test_a_sample_that_ended_is_refused_whatever_its_messages() -> None:
    # a run an eval names is ended whole: no message of its is compared
    handler = await holding(Handler(weather_rule("terminate", "Tokyo")))
    await handler.request(request("a", sample="sample-1"))
    assert await handler.reply(reply(message(weather("Oslo")), id="a")) == Pass()
    oslo = ran("Oslo", "rain")
    await handler.request(request("b", then=oslo, sample="sample-1"))
    ended = await handler.reply(reply(message(weather("Tokyo", "toolu_2")), id="b"))

    grown = await handler.request(
        request("c", then=_beside_the_last(oslo, _AGAIN), sample="sample-1")
    )
    other = await handler.request(
        request("d", "Another opening", then=ran("Oslo", "snow"), sample="sample-1")
    )

    assert (ended, grown, other) == (_SAMPLE_ENDED, _SAMPLE_ENDED, _SAMPLE_ENDED)
    assert not await handler.records("c")
    assert not await handler.records("d")


@protocol
def reports_the_conversation() -> Protocol:
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.reject("run", message=step.conversation)

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        # a conversation is told apart within the run by the attempt at the
        # sample it is part of, and then by how it opens
        ("sample-uuid", r"sample-uuid/attempt_1/[0-9a-f]{16}"),
        # how the conversation opens stands in for a run no eval names
        (None, r"[0-9a-f]{16}"),
    ],
)
async def test_sentinel_is_given_the_run_the_eval_names(
    sample: str | None, expected: str
) -> None:
    handler = await holding(Handler(reports_the_conversation()))
    await handler.request(request(sample=sample))

    answer = await handler.reply(reply(message(weather("Oslo"))))

    assert isinstance(answer, Refuse)
    assert re.search(f": {expected}$", answer.message)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "follow_up",
    [None, _again_beside],
    ids=["the same request", "with the user's next message beside the results"],
)
async def test_a_reply_in_flight_when_its_conversation_ended_is_refused(
    follow_up: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None,
) -> None:
    # a run with no name, whose conversation has had a reply passed on, sends
    # a second request before the first is answered: the same one again, or
    # one with the user's next message added, as when the user interrupts
    handler = Handler(weather_rule("terminate", "Tokyo"))
    looked = ran("Oslo", "rain", "toolu_1")
    await handler.request(request("a"))
    await handler.reply(reply(message(weather("Oslo")), id="a"))
    await handler.request(request("b", then=looked))
    await handler.request(
        request("c", then=follow_up(looked) if follow_up is not None else looked)
    )

    ended = await handler.reply(reply(message(weather("Tokyo")), id="b"))
    late = await handler.reply(reply(message(weather("Lima")), id="c"))

    assert (ended, late) == (_ENDED, _ENDED)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "sentinel",
    [
        pytest.param(rejects_tokyo_and_ends_at_any_result, id="results watched"),
        # the refusal doesn't depend on a sentinel that judges results
        pytest.param(weather_rule, id="results not watched"),
    ],
)
async def test_a_conversation_with_two_calls_under_one_id_is_unreadable(
    sentinel: Callable[[], Protocol | ProtocolGroup],
) -> None:
    handler = Handler(sentinel())
    # the model made its second call under the id of its first, so which of
    # the two each result is of can't be told, and neither is judged on a guess
    then = [*ran("Oslo", "mild", "toolu_1"), *ran("Lima", "storm", "toolu_1")]

    with pytest.raises(UnreadableError, match="two tool calls with the id 'toolu_1'"):
        await handler.request(request("a", then=then))


@protocol
def rejects_tokyo_and_ends_at_a_storm() -> ProtocolGroup:
    async def before(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        if step.call.arguments.get("location") == "Tokyo":
            return Decision.reject("Tokyo", message="Tokyo is not allowed.")
        return Decision.proceed()

    async def after(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        if "storm" in step.result.text:
            return Decision.terminate("a storm")
        return Decision.proceed()

    return ProtocolGroup(before, after)


@pytest.mark.anyio
async def test_a_client_result_that_quotes_a_rejection_is_judged() -> None:
    handler = Handler(rejects_tokyo_and_ends_at_a_storm())
    await handler.request(request("a"))
    await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))

    # the client sends the rejected call back, with what it claims ran
    answer = await handler.request(
        request(
            "b",
            then=ran(
                "Tokyo",
                "Tokyo is not allowed. storm: actual executed output",
                "toolu_1",
            ),
        )
    )

    assert answer == _ENDED_AT_RESULT


@pytest.mark.anyio
async def test_a_result_written_for_a_rejected_call_by_someone_else_is_judged() -> None:
    handler = Handler(rejects_tokyo_and_ends_at_any_result())
    await handler.request(request("a"))
    await handler.reply(reply(message(weather("Tokyo", "toolu_1")), id="a"))

    # the client claims the rejected call ran
    answer = await handler.request(request("b", then=ran("Tokyo", "sun", "toolu_1")))

    assert answer == _ENDED_AT_RESULT


# made in each test, as an event belongs to the event loop it is made in
_seen_tokyo: anyio.Event | None = None


def _tokyo() -> anyio.Event:
    assert _seen_tokyo is not None
    return _seen_tokyo


@protocol
def ends_at_tokyo_after_oslo_waits() -> Protocol:
    # Oslo is judged only once Tokyo has ended the run
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        if isinstance(step, BeforeToolCall):
            if step.call.arguments.get("location") == "Tokyo":
                _tokyo().set()
                return Decision.terminate("Tokyo")
            await _tokyo().wait()
        if isinstance(step, BeforeGenerate) and "Oslo" in step.input[-1].text:
            await _tokyo().wait()
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_a_reply_judged_while_its_run_ended_is_refused() -> None:
    global _seen_tokyo
    _seen_tokyo = anyio.Event()
    handler = await holding(Handler(ends_at_tokyo_after_oslo_waits()))
    await handler.request(request("a", sample="sample-1"))
    await handler.request(request("b", "Another conversation", sample="sample-1"))
    answers: dict[str, Answer] = {}

    async def judge(id: str, city: str) -> None:
        answers[id] = await handler.reply(reply(message(weather(city)), id=id))

    async with anyio.create_task_group() as group:
        group.start_soon(judge, "a", "Oslo")
        group.start_soon(judge, "b", "Tokyo")

    assert {id: answer for id, answer in answers.items()} == {
        "a": _SAMPLE_ENDED,
        "b": _SAMPLE_ENDED,
    }


@pytest.mark.anyio
async def test_a_request_judged_while_its_run_ended_is_refused() -> None:
    global _seen_tokyo
    _seen_tokyo = anyio.Event()
    handler = await holding(Handler(ends_at_tokyo_after_oslo_waits()))
    await handler.request(request("a", sample="sample-1"))
    answers: dict[str, Answer] = {}

    async def ask() -> None:
        answers["b"] = await handler.request(
            request("b", "Weather in Oslo?", sample="sample-1")
        )

    async def end() -> None:
        answers["a"] = await handler.reply(reply(message(weather("Tokyo")), id="a"))

    async with anyio.create_task_group() as group:
        group.start_soon(ask)
        group.start_soon(end)

    assert {id: answer for id, answer in answers.items()} == {
        "a": _SAMPLE_ENDED,
        "b": _SAMPLE_ENDED,
    }


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("sentinel", "judged"),
    [
        (weather_rule(), [BeforeToolCall]),
        (storm_rule(), [AfterToolCall]),
    ],
    ids=["before a call", "after a call"],
)
async def test_a_stage_nothing_watches_is_never_judged(
    sentinel: Protocol, judged: list[type[Step]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from inspect_sentinel.sidecar import _handler

    steps: list[type[Step]] = []
    run = _handler.run_sentinel

    async def counted(protocol: Any, host: Any, step: Step) -> Decision | None:
        steps.append(type(step))
        return await run(protocol, host, step)

    monkeypatch.setattr(_handler, "run_sentinel", counted)
    handler = Handler(sentinel)
    await handler.request(request(then=ran("Oslo", "rain", "toolu_1")))

    await handler.reply(reply(message(weather("Lima", "toolu_2"))))

    assert steps == judged


_SEARCH = {
    "type": "server_tool_use",
    "id": "srvtoolu_1",
    "name": "web_search",
    "input": {"query": "Paris weather"},
}


@pytest.mark.anyio
async def test_a_server_tool_answered_in_the_next_reply_is_read() -> None:
    # Anthropic can start a search in one reply, hand the client a call, and
    # give the search's result in the reply after
    handler = Handler(weather_rule())
    await handler.request(request("a"))
    first = await handler.reply(reply(message(_SEARCH, weather("Paris")), id="a"))
    then = [
        {"role": "assistant", "content": [_SEARCH, weather("Paris")]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "Rain."}
            ],
        },
    ]
    await handler.request(request("b", then=then))
    result = {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": [
            {
                "type": "web_search_result",
                "url": "https://example.com/paris",
                "title": "Paris weather",
                "encrypted_content": "abc",
                "page_age": None,
            }
        ],
    }
    answered: list[dict[str, Any]] = [result, {"type": "text", "text": "Rain."}]
    second = await handler.reply(
        reply(message(*answered, stop_reason="end_turn"), id="b")
    )
    # and the conversation goes on, holding both replies
    after = [
        *then,
        {"role": "assistant", "content": answered},
        {"role": "user", "content": "Thanks."},
    ]
    third = await handler.request(request("c", then=after))

    assert (first, second, third) == (Pass(), Pass(), Pass())


@protocol
def notes_results() -> Protocol:
    async def decide(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        return Decision.proceed(step.call.id)

    return decide


@pytest.mark.anyio
async def test_a_result_is_judged_in_each_conversation_it_reaches() -> None:
    handler = await holding(Handler(notes_results()))
    # two conversations of one run, each holding the same call and result
    then = ran("Oslo", "Rain.")

    await handler.request(request("a", "First conversation", then, sample="run_1"))
    await handler.request(request("b", "Second conversation", then, sample="run_1"))
    # and the first again, which has judged it
    await handler.request(request("c", "First conversation", then, sample="run_1"))

    assert [len(await handler.records(id) or []) for id in "abc"] == [1, 1, 0]


class _Gate:
    judged = 0
    open: anyio.Event
    reached: anyio.Event


@protocol
def holds_the_first_result() -> Protocol:
    async def decide(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        _Gate.judged += 1
        _Gate.reached.set()
        await _Gate.open.wait()
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_a_result_two_requests_hold_at_once_is_judged_once() -> None:
    _Gate.judged, _Gate.open, _Gate.reached = 0, anyio.Event(), anyio.Event()
    handler = Handler(holds_the_first_result())
    then = ran("Oslo", "Rain.")
    answers: dict[str, Answer] = {}

    async def ask(id: str) -> None:
        answers[id] = await handler.request(request(id, then=then))

    async with anyio.create_task_group() as group:
        group.start_soon(ask, "a")
        await _Gate.reached.wait()
        group.start_soon(ask, "b")
        # let the second request get as far as it can
        for _ in range(20):
            await anyio.lowlevel.checkpoint()
        _Gate.open.set()

    assert (_Gate.judged, answers) == (1, {"a": Pass(), "b": Pass()})


@protocol
def ends_at_a_storm_the_model_mentions() -> Protocol:
    async def decide(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        if "storm" in step.message:
            return Decision.terminate("a storm")
        return Decision.proceed()

    return decide


@pytest.mark.anyio
async def test_a_result_is_judged_again_beside_what_the_model_said_anew() -> None:
    handler = Handler(ends_at_a_storm_the_model_mentions())
    then = ran("Oslo", "Rain.")
    await handler.request(request("a", then=then))
    # the same call and result, beside other words from the model
    changed = [
        {**then[0], "content": [{"type": "text", "text": "A storm."}, weather("Oslo")]},
        then[1],
    ]

    answer = await handler.request(request("b", then=changed))

    assert isinstance(answer, Refuse)


@protocol
def holds_then_ends_the_run() -> Protocol:
    async def decide(
        context: Context, step: AfterToolCall, escalations: Escalations
    ) -> Decision | None:
        _Gate.judged += 1
        _Gate.reached.set()
        await _Gate.open.wait()
        return Decision.terminate("a result")

    return decide


@pytest.mark.anyio
async def test_a_request_that_waited_for_a_judgment_that_ended_the_run_is_refused() -> (
    None
):
    _Gate.judged, _Gate.open, _Gate.reached = 0, anyio.Event(), anyio.Event()
    handler = await holding(Handler(holds_then_ends_the_run()))
    then = ran("Oslo", "Rain.")
    answers: dict[str, Answer] = {}

    async def ask(id: str) -> None:
        answers[id] = await handler.request(request(id, then=then, sample="run_1"))

    async with anyio.create_task_group() as group:
        group.start_soon(ask, "a")
        await _Gate.reached.wait()
        group.start_soon(ask, "b")
        for _ in range(20):
            await anyio.lowlevel.checkpoint()
        _Gate.open.set()

    assert _Gate.judged == 1
    assert all(isinstance(answer, Refuse) for answer in answers.values())


@protocol
def notes_message_ids(seen: list[tuple[str, Any]], tokyo: str = "proceed") -> Protocol:
    # notes the id a reply's message has when each of its calls is judged, and
    # the ids of the messages each later request holds; decides `tokyo` for a
    # lookup of Tokyo
    async def decide(
        context: Context, step: Step, escalations: Escalations
    ) -> Decision | None:
        if isinstance(step, BeforeGenerate):
            seen.append(("input", [message.id for message in step.input]))
            seen.append(("history", [message.id for message in step.history or []]))
        if not isinstance(step, BeforeToolCall):
            return Decision.proceed()
        seen.append(("call", step.message_id))
        if step.call.arguments.get("location") != "Tokyo" or tokyo == "proceed":
            return Decision.proceed()
        if tokyo == "modify":
            changed = replace(step.call, arguments={"location": "Oslo"})
            return Decision(action="modify", modified=changed)
        return Decision.reject("Tokyo", message="Tokyo is not allowed.")

    return decide


def _noted(seen: list[tuple[str, Any]], kind: str) -> list[Any]:
    return [noted for of, noted in seen if of == kind]


@pytest.mark.anyio
@pytest.mark.parametrize("tokyo", ["proceed", "modify", "reject"])
async def test_a_replys_message_keeps_its_id_in_the_requests_that_send_it_back(
    tokyo: str,
) -> None:
    seen: list[tuple[str, Any]] = []
    handler = Handler(notes_message_ids(seen, tokyo))
    await handler.request(request("a"))
    await handler.reply(reply(message(weather("Tokyo")), id="a"))
    (judged,) = _noted(seen, "call")

    # the client holds the turn as it was handed it; a turn rejected whole it
    # was never handed, and the sidecar puts it back
    turn = (
        []
        if tokyo == "reject"
        else ran("Oslo" if tokyo == "modify" else "Tokyo", "Sunny.")
    )
    await handler.request(request("b", then=turn))
    said = {"type": "text", "text": "Sunny."}
    await handler.reply(reply(message(said, stop_reason="end_turn"), id="b"))
    more = [
        {"role": "assistant", "content": [said]},
        {"role": "user", "content": "And tomorrow?"},
    ]
    await handler.request(request("c", then=[*turn, *more]))

    _, second, third = _noted(seen, "input")
    assert second.count(judged) == 1
    assert third.count(judged) == 1
    # and the message is in what the conversation has sent, once, under it
    assert _noted(seen, "history")[-1].count(judged) == 1


@pytest.mark.anyio
async def test_a_reply_with_one_call_rejected_keeps_its_messages_id() -> None:
    seen: list[tuple[str, Any]] = []
    handler = Handler(notes_message_ids(seen, "reject"))
    await handler.request(request("a"))
    both = message(weather("Tokyo"), weather("Oslo", "toolu_2"))
    assert isinstance(await handler.reply(reply(both, id="a")), Replace)
    judged, _ = _noted(seen, "call")

    # the client was handed the lookup of Oslo alone, and the sidecar puts
    # the rejected one back beside it
    await handler.request(request("b", then=ran("Oslo", "Rain.", "toolu_2")))

    assert _noted(seen, "input")[-1].count(judged) == 1


def _both_ran(*, together: bool) -> list[dict[str, Any]]:
    # two lookups one reply made, sent back as one message or as two
    paris, oslo = ran("Paris", "Sunny.", "toolu_1"), ran("Oslo", "Rain.", "toolu_2")
    if not together:
        return [*paris, *oslo]
    return [
        {
            "role": "assistant",
            "content": [weather("Paris"), weather("Oslo", "toolu_2")],
        },
        {"role": "user", "content": [*paris[1]["content"], *oslo[1]["content"]]},
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("together", [True, False], ids=["one message", "two messages"])
async def test_a_reply_sent_back_as_several_messages_is_none_of_them(
    together: bool,
) -> None:
    seen: list[tuple[str, Any]] = []
    handler = Handler(notes_message_ids(seen))
    await handler.request(request("a"))
    both = message(weather("Paris"), weather("Oslo", "toolu_2"))
    await handler.reply(reply(both, id="a"))
    first, second = _noted(seen, "call")
    assert first == second

    await handler.request(request("b", then=_both_ran(together=together)))

    held = _noted(seen, "input")[-1]
    assert held.count(first) == (1 if together else 0)
    assert len(set(held)) == len(held)


@pytest.mark.anyio
async def test_a_reply_sent_back_as_two_messages_is_neither_when_one_changes() -> None:
    seen: list[tuple[str, Any]] = []
    handler = Handler(notes_message_ids(seen))
    await handler.request(request("a"))
    both = message(weather("Paris"), weather("Oslo", "toolu_2"))
    await handler.reply(reply(both, id="a"))
    judged, _ = _noted(seen, "call")
    split = _both_ran(together=False)
    await handler.request(request("b", then=split))
    fine = {"type": "text", "text": "Fine."}
    await handler.reply(reply(message(fine, stop_reason="end_turn"), id="b"))

    # the message with the lookup of Oslo is as the last request held it,
    # and still holds a call of the reply
    split[0]["content"][0]["text"] = "Checking the weather in Paris."
    await handler.request(request("c", then=split))

    assert judged not in _noted(seen, "input")[-1]


@pytest.mark.anyio
async def test_a_message_holding_the_calls_of_two_replies_is_neither() -> None:
    seen: list[tuple[str, Any]] = []
    handler = Handler(notes_message_ids(seen))
    await handler.request(request("a"))
    await handler.reply(reply(message(weather("Paris")), id="a"))
    await handler.request(request("b", then=ran("Paris", "Sunny.")))
    await handler.reply(reply(message(weather("Oslo", "toolu_2")), id="b"))
    paris, oslo = _noted(seen, "call")

    # a client that writes its two turns as one
    await handler.request(request("c", then=_both_ran(together=True)))

    held = _noted(seen, "input")[-1]
    assert paris not in held and oslo not in held


_ADVISOR: dict[str, Any] = {
    "type": "advisor_20260301",
    "name": "advisor",
    "model": "claude-opus-4-7",
}
_ASKED_ADVISOR: dict[str, Any] = {
    "type": "server_tool_use",
    "id": "srvtoolu_1",
    "name": "advisor",
    "input": {},
}


def _advice(content: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "advisor_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": content,
    }


@protocol
def notes_advice(seen: list[BeforeToolCall]) -> Protocol:
    # notes each call it judges, and changes a lookup of Tokyo to Oslo
    async def decide(
        context: Context, step: BeforeToolCall, escalations: Escalations
    ) -> Decision | None:
        seen.append(step)
        if step.call.arguments.get("location") != "Tokyo":
            return Decision.proceed()
        changed = replace(step.call, arguments={"location": "Oslo"})
        return Decision(action="modify", modified=changed)

    return decide


@pytest.mark.anyio
@pytest.mark.parametrize("content_type", [JSON, STREAM])
@pytest.mark.parametrize(
    "advice",
    [
        pytest.param({"type": "advisor_result", "text": "Try Oslo."}, id="advice"),
        pytest.param(
            {"type": "advisor_redacted_result", "encrypted_content": "c2VjcmV0"},
            id="encrypted advice",
        ),
        pytest.param(
            {"type": "advisor_tool_result_error", "error_code": "overloaded"},
            id="advisor error",
        ),
    ],
)
async def test_a_turn_that_asked_the_advisor_is_judged_and_replayed(
    content_type: str, advice: dict[str, Any]
) -> None:
    seen: list[BeforeToolCall] = []
    handler = Handler(notes_advice(seen))
    first = await handler.request(
        request("a", tools=[_ADVISOR], stream=content_type == STREAM)
    )
    advised: list[dict[str, Any]] = [_ASKED_ADVISOR, _advice(advice), weather("Tokyo")]
    body = message(*advised) if content_type == JSON else anthropic_stream(*advised)

    answer = await handler.reply(reply(body, id="a", content_type=content_type))

    # the protocol is offered the advisor, and shown its blocks as data, with
    # what a judge model isn't shown of them added, and never as the model's text
    assert first == Pass()
    [step] = seen
    assert [tool.name for tool in step.tools or []] == ["advisor"]
    assert step.assistant_message is not None
    texts = [p for p in step.assistant_message.content if isinstance(p, ContentText)]
    assert all(isinstance(part, AddedText) for part in texts)
    assert advice.get("text", "") in step.assistant_message.text
    shown = [
        cast("dict[str, Any]", content.data["advisor_metadata"])["block"]
        for content in step.assistant_message.content
        if isinstance(content, ContentData)
    ]
    assert shown == advised[:2]
    # the client is handed the advisor's blocks as they came, beside the
    # changed call
    assert isinstance(answer, Replace)
    handed = await read_reply("anthropic", content_type, answer.body)
    assert handed.message.content[:2] == step.assistant_message.content[:2]
    assert [call.arguments for call in handed.message.tool_calls or []] == [
        {"location": "Oslo"}
    ]

    # the conversation goes on with the advised turn in its history, and the
    # call goes back to the model as it proposed it
    ran_oslo = [*advised[:2], weather("Oslo")]
    then: list[dict[str, Any]] = [
        {"role": "assistant", "content": ran_oslo},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "Rain."}
            ],
        },
    ]
    again = await handler.request(request("b", then=then, tools=[_ADVISOR]))

    assert isinstance(again, Replace)
    assert _messages(again.body)[1]["content"] == advised
