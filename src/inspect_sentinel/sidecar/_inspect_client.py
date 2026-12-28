from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from inspect_ai._util.registry import registry_lookup
from inspect_ai.model import ChatMessageAssistant, ModelUsage
from inspect_ai.tool import ToolCall
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .._context import InspectSample
from .._report import Decision, Failed, Report, Reported
from .._times import Fetched
from ._host import Abstained, ModelUsed, Record, Stage
from ._unread import as_sent
from ._wire import UnreadableError

INSPECT_CONTEXT = "x-inspect-context"
"""The header an Inspect eval names the sample of each model request in."""

REQUEST_ID = "x-irid"
"""The header an Inspect eval names each of its model requests in."""


class _Header(BaseModel):
    model_config = ConfigDict(strict=True)

    version: Literal[1]
    eval_id: str
    task: str
    sample_id: str | int
    epoch: int
    sample_uuid: str
    attempt: str
    attempt_number: int
    model: str | None = None
    timestamp: int
    mac: str


@dataclass(frozen=True)
class SignedSample:
    """The sample an Inspect eval says a request is from, and the eval's id for the request, with what proves both: an HMAC of the values that name the run, the request's id and the timestamp, made with the eval's token."""

    sample: InspectSample
    """The sample, as the header names it."""
    request_id: str
    """The eval's id for the request, as its `x-irid` header gives it."""
    timestamp: int
    """When Inspect signed the header, in seconds since the epoch."""
    mac: str
    """The HMAC of the values that name the run, the request's id, and the timestamp."""


def signed_sample(headers: Mapping[str, str]) -> SignedSample | None:
    """The sample an Inspect eval says a request is from, the eval's id for the request, and what proves both, or None if the request has no `x-inspect-context`.

    Args:
        headers: The request's headers, by lowercase name.

    Raises:
        UnreadableError: If the header is there and isn't what Inspect writes, with a `timestamp` and a `mac`, so the request's run can't be told; or if the request has no `x-irid` with it, as Inspect always sends one, so the `mac` can't be checked.
    """
    value = headers.get(INSPECT_CONTEXT)
    if value is None:
        return None
    try:
        header = _Header.model_validate_json(value)
    except ValidationError:
        raise UnreadableError(
            f"The request's {INSPECT_CONTEXT} header isn't one this sentinel server can read."
        ) from None

    # the mac signs the request's id, so a request without one can't be checked
    request_id = headers.get(REQUEST_ID)
    if not request_id:
        raise UnreadableError(
            f"The request has an {INSPECT_CONTEXT} header and no {REQUEST_ID} header, which Inspect sends with it."
        )
    return SignedSample(
        InspectSample(**header.model_dump(exclude={"version", "timestamp", "mac"})),
        request_id,
        header.timestamp,
        header.mac,
    )


@dataclass
class Judged:
    """One step judged during an exchange, for the eval's judgment of it."""

    stage: Stage
    call: str | None
    """The id of the tool call, at a tool stage."""
    decision: Decision | None
    """The step's final decision, or None if no protocol decided."""
    records: Sequence[Record]
    """What was recorded while the step was judged."""
    models: Sequence[ModelUsed] = ()
    """The models the step's monitors and protocols called."""
    reviews: Sequence[str] = ()
    """The ids of the questions a person was asked during the step."""


@dataclass(frozen=True)
class Withheld:
    """A turn the client was refused, or handed with calls taken out or changed, which the sidecar adds to or puts back in the later requests of its conversation."""

    message: ChatMessageAssistant
    """The model's turn, as it proposed it."""
    told: Mapping[str, str]
    """What the model is told happened to each call taken out, by call id."""
    redacted: frozenset[str] = frozenset()
    """The calls a decision acted on, by id, whose arguments an eval is never handed: an eval holds each with its id and function only, and the sidecar puts the model's own call back in each later request."""
    ran: Mapping[str, ToolCall] = field(default_factory=dict[str, ToolCall])
    """The changed calls, as they ran, by id: what an eval holds in place of the model's own."""


@dataclass
class Exchange:
    """What was decided during one exchange, for the eval's judgment of it."""

    judged: list[Judged] = field(default_factory=list[Judged])
    """The steps judged, in order."""
    withheld: Withheld | None = None
    """The turn the client was refused, if it was."""
    proposed: Withheld | None = None
    """The turn as the model proposed it, if the client was handed it with calls taken out."""
    message: str | None = None
    """What the model is told of the rejection, if the turn was refused for one."""
    ended: bool = False
    """Whether the reply was refused because the run ended, by a sentinel's decision while it was judged or before, rather than for a rejection."""
    replaced: bool = False
    """Whether the request or reply was refused unjudged because it is of an attempt at the sample that another replaced, or of another attempt with the same number: not a sentinel's decision, and nobody waits for it."""
    usage: ModelUsage | None = None
    """What the provider billed for the model's reply, for a client that is refused it."""


class SentinelModel(BaseModel):
    """A model a monitor or protocol called while a step was judged."""

    role: str | None = Field(
        default=None,
        description="The model role the call asked for, as Inspect names roles. Left out where the call named its model without a role.",
    )
    model: str = Field(description="The model the call went to, as Inspect names it.")


class JudgingUsage(SentinelModel):
    """What the provider billed for a model a monitor or protocol called while a request was judged."""

    usage: dict[str, Any] = Field(
        description="The usage of the model's calls added up, as Inspect writes `ModelUsage`, with `total_cost` where Inspect knows the model's price."
    )


def judging_usage(usage: Mapping[ModelUsed, ModelUsage]) -> list[JudgingUsage]:
    """The usage of each model the sentinel was billed for while judging a request, for the eval: empty where nothing was billed."""
    return [
        JudgingUsage(
            role=used.role,
            model=used.model,
            usage=billed.model_dump(mode="json", exclude_none=True),
        )
        for used, billed in usage.items()
    ]


class SentinelStep(BaseModel):
    """One step judged during an exchange."""

    stage: Stage = Field(
        description="Where the step was judged, as Inspect's sentinel events name it."
    )
    call: str | None = Field(
        default=None, description="The id of the tool call, at a tool stage."
    )
    decision: dict[str, Any] = Field(
        description="The step's final decision, as the core package writes a `Decision`."
    )
    recorded: list[dict[str, Any]] | None = Field(
        default=None,
        description="What each monitor and protocol recorded for the step. A function that returned None after calling endpoints with `Host.fetch` has an `abstained` record, which holds its calls and no report. Left out of a trimmed field.",
    )
    models: list[SentinelModel] | None = Field(
        default=None,
        description="The models the step's monitors and protocols called, each once, in the order first called. The sentinel server takes a role's model from its own configuration, not from the eval's. Left out where none was called, and of a trimmed field.",
    )
    reviews: list[str] | None = Field(
        default=None,
        description="The ids of the questions a person was asked while the step was judged, each of which `request_result`'s `reviews` says more about. Left out where nobody was asked.",
    )


class WithheldTurn(BaseModel):
    """The model's turn, which the client was refused or handed with calls taken out or changed."""

    message: dict[str, Any] = Field(
        description="The model's message, as Inspect writes a `ChatMessageAssistant`, every call in it included, each redacted call with its id and function only, and each changed call as it ran."
    )
    results: dict[str, str] = Field(
        description="What the model is told happened to each call taken out, by call id. The sentinel server adds the turn and these results to each later request of the conversation that doesn't already hold them."
    )
    redacted: list[str] = Field(
        default_factory=list[str],
        description="The calls a decision acted on, by id, whose arguments an eval is never handed. Each is in `message` with no arguments and no view. An eval holds it that way, and the sentinel server puts the model's own call back in each later request of the conversation.",
    )


class Judgment(BaseModel):
    """What a sentinel decided during one exchange, for an Inspect eval, which asks for it with `request_result`."""

    version: Literal[1] = Field(default=1, description="The version of the judgment.")
    outcome: Literal["proceed", "reject", "terminate"] = Field(
        description="What the exchange came to: `proceed` when the reply goes on, `reject` when the model's turn was refused and the sample goes on, and `terminate` when the sample has ended, in this exchange or before it."
    )
    trimmed: bool | None = Field(
        default=None,
        description="True when the sentinel server was told not to send results, so each step holds only what Inspect acts on: its stage, its call, and its decision's action, message and modified call.",
    )
    steps: list[SentinelStep] = Field(
        description="Every step judged during the exchange, in the order they were judged. A step that ended the sample is the last. Empty when the sample had already ended."
    )
    withheld: WithheldTurn | None = Field(
        default=None,
        description="The model's turn, when the client was refused it because a call in it was rejected, or because a sentinel ended the sample at the reply or at a call in it.",
    )
    proposed: WithheldTurn | None = Field(
        default=None,
        description="The model's turn, when the client was handed it with calls taken out because they were rejected, or changed. Each call taken out is redacted, each changed call is as it ran, and `results` holds what the model is told of each call taken out. The sentinel server puts those calls and results back in each later request of the conversation that doesn't already hold them.",
    )
    usage: dict[str, Any] | None = Field(
        default=None,
        description="What the provider billed for the model's reply, as Inspect writes `ModelUsage`, when the client was refused a reply the model gave. A refusal carries no usage of its own, so the client counts it from here.",
    )


def judgment(
    exchange: Exchange,
    outcome: Literal["proceed", "reject", "terminate"],
    *,
    trimmed: bool,
) -> Judgment:
    """What was decided during an exchange, for the eval.

    Args:
        exchange: What was decided during the exchange.
        outcome: What the exchange came to.
        trimmed: Whether to keep only what Inspect acts on, leaving out explanations, references, metadata and records.
    """
    steps: list[SentinelStep] = []
    for step in exchange.judged:
        decision = step.decision if step.decision is not None else Decision.proceed()
        steps.append(
            SentinelStep(
                stage=step.stage,
                call=step.call,
                decision=decision.model_dump(
                    mode="json",
                    exclude_defaults=True,
                    include={"action", "message", "modified"},
                )
                if trimmed
                else report_json(decision),
                recorded=None if trimmed else records_json(step.records),
                models=None
                if trimmed or not step.models
                else [SentinelModel(role=m.role, model=m.model) for m in step.models],
                reviews=list(step.reviews) or None,
            )
        )
    withheld, proposed = exchange.withheld, exchange.proposed
    return Judgment(
        outcome=outcome,
        trimmed=True if trimmed else None,
        steps=steps,
        withheld=withheld_turn(withheld) if withheld is not None else None,
        proposed=withheld_turn(proposed) if proposed is not None else None,
        # a reply that goes on carries its own usage
        usage=(
            exchange.usage.model_dump(mode="json", exclude_none=True)
            if exchange.usage is not None and outcome != "proceed"
            else None
        ),
    )


def withheld_turn(withheld: Withheld) -> WithheldTurn:
    """A turn as an eval is handed it: each redacted call with its id and function only, and each changed call as it ran."""
    # the eval may put the turn back into its conversation, as the model's own
    made = as_sent(withheld.message)
    calls = [
        redacted(call)
        if call.id in withheld.redacted
        else withheld.ran.get(call.id, call)
        for call in made.tool_calls or []
    ]
    message = made.model_copy(update={"tool_calls": calls} if made.tool_calls else {})
    return WithheldTurn(
        message=message.model_dump(mode="json", exclude_none=True),
        results=dict(withheld.told),
        redacted=[call.id for call in calls if call.id in withheld.redacted],
    )


def redacted(call: ToolCall) -> ToolCall:
    """A call as an eval holds one a decision acted on: its id and function, with no arguments and nothing made from them."""
    return replace(call, arguments={}, parse_error=None, view=None)


def report_json(report: Report) -> dict[str, Any]:
    """A report, as the endpoint for evals writes it. A report whose `metadata` can't be written as JSON is written without it, and its `metadata` says why, so that the call's answer, and its record log entry lost for the same reason, can still be told of."""
    try:
        written = report.model_dump(mode="json", exclude_defaults=True)
        # As the endpoint and the record log write it, which take less than
        # pydantic does: no NaN, no integer too long to write, and no text
        # that isn't UTF-8, as a file's name read with a byte that isn't.
        json.dumps(written, allow_nan=False, ensure_ascii=False).encode()
        return written
    except (TypeError, ValueError, RecursionError) as ex:
        # PydanticSerializationError is a ValueError
        written = report.model_dump(
            mode="json", exclude_defaults=True, exclude={"metadata"}
        )
        written["metadata"] = {
            "unwritable": f"The report's metadata can't be written as JSON: {type(ex).__name__}: {ex}"
        }
        return written


def record_json(record: Record) -> dict[str, Any]:
    """A record, as the endpoint for evals writes it."""
    written: dict[str, Any] = {
        "kind": record.kind,
        "path": record.path,
        "factory": record.factory,
    }
    detail = record.detail
    if isinstance(detail, Reported):
        written["name"] = detail.name
        written["function"] = detail.function
        written["report"] = report_json(detail.report)
    elif isinstance(detail, Failed):
        written["name"] = detail.name
        written["function"] = detail.function
        written["error"] = f"{type(detail.error).__name__}: {detail.error}"
    elif isinstance(detail, Abstained):
        # no report, so its family is its factory's, as the record log gives it
        written["name"] = detail.name
        written["function"] = detail.function
        written["family"] = (
            "decision"
            if registry_lookup("protocol", record.factory) is not None
            else "observation"
        )
    else:
        written["name"] = detail
    if record.call is not None:
        written["call"] = record.call
    if record.timestamp is not None:
        written["timestamp"] = record.timestamp
        written["completed"] = record.completed
        written["working_time"] = record.working_time
    if record.fetches:
        written["fetches"] = fetches_json(record.fetches)
    return written


def records_json(records: Sequence[Record]) -> list[dict[str, Any]]:
    """The records an eval is sent, as the endpoint for evals writes them."""
    return [record_json(record) for record in records]


def fetches_json(fetches: Sequence[Fetched]) -> list[dict[str, Any]]:
    """The calls a record's function made through `Host.fetch`, as the endpoint for evals and the record log write them: a status or an error only where it is set."""
    return [
        {
            "endpoint": fetched.endpoint,
            "method": fetched.method,
            **({"status": fetched.status} if fetched.status is not None else {}),
            **({"error": fetched.error} if fetched.error is not None else {}),
            "attempts": fetched.attempts,
            "time": fetched.time,
        }
        for fetched in fetches
    ]
