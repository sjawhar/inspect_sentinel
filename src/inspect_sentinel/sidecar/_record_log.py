from __future__ import annotations

import json
import math
import os
import platform
import queue
import select
import socket
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, Protocol, TextIO, TypeAlias

import anyio
from inspect_ai import __version__ as inspect_ai_version
from inspect_ai._util.registry import registry_lookup
from inspect_ai.log import SentinelConfig
from inspect_ai.model import ModelUsage

from .. import __version__
from .._context import Context, InspectSample
from .._report import Decision, Failed, Report, Reported
from .._step import Step
from .._times import FunctionTimes
from ._host import (
    Abstained,
    ListRecorder,
    ModelUsed,
    MonitorFailure,
    Record,
    Stage,
)
from ._inspect_client import fetches_json, judging_usage, report_json
from ._review import Review

if TYPE_CHECKING:
    from ._state import SampleNumbers

RECORD_LOG_VERSION = 1
"""The version of the record log's entries, which every entry carries as `version`."""


def _utc(seconds: float | None) -> str | None:
    # a time as an eval's log writes one: ISO 8601 in UTC, to the microsecond,
    # so that a log system reads it as a time and the text sorts as the time
    if seconds is None:
        return None
    moment = datetime.fromtimestamp(seconds, timezone.utc)
    return moment.isoformat(timespec="microseconds").replace("+00:00", "Z")


RecordLogFallback: TypeAlias = Literal["fail_open", "fail_closed"]
"""What a sidecar does once an entry can't be written to its record log: under `fail_open` it carries on, with a warning, and under `fail_closed` it is out of service until it restarts, handing nothing on that lets a call go on. As the LiteLLM guardrail's `unreachable_fallback` names its two choices."""

ENTRIES_WAITING = 10_000
"""How many entries may wait to be written at once. An entry made while that many wait is lost, as one the destination failed to take is, so that a destination that stops taking entries never stops the sidecar."""

WRITTEN_WAIT = 10.0
"""Under `fail_closed`, the longest an answer waits for the entries made before it to be written, in seconds, before the record log is taken as failed."""

EntryType: TypeAlias = Literal["start", "record", "stage", "review", "end"]
"""What an entry is: the sidecar's start, which says what it runs and how; or, about a call, a record a monitor or protocol made, a stage's outcome, a question for a person, or how a call, or one try of an eval's call, ended."""


class RecordLogError(Exception):
    """An entry couldn't be written to the record log: its destination failed, or the entry couldn't be written as JSON."""


class RecordLog(Protocol):
    """Where the sidecar writes its record log: a destination that takes each entry as it is made, and gives the sidecar no way to change or delete one.

    Keeping what was written from being rewritten is the destination's own, and the operator's: the sidecar only adds. Only the one implementation exists, `StdoutRecordLog`. Another destination, such as write-once cloud storage, implements this too.
    """

    def write(self, entry: str) -> None:
        """Write one entry, as soon as it is made.

        Args:
            entry: The entry, as one line of JSON without its line end.

        Raises:
            RecordLogError: If the entry couldn't be written.
        """
        ...


class StdoutRecordLog:
    """The record log as lines of JSON on the sidecar's standard output, each written and flushed as it is made. The operator's log system keeps them."""

    def __init__(self, stream: TextIO | None = None) -> None:
        """Create the destination.

        Args:
            stream: Where to write, for a test. The process's standard output, as it is at each write, if None.
        """
        self._stream = stream

    def write(self, entry: str) -> None:
        """Write one entry and flush it, so that it leaves the sidecar at once.

        Raises:
            RecordLogError: If standard output is closed, or wasn't open when the sidecar started, or its reader has gone, as with a broken pipe.
        """
        stream = self._stream if self._stream is not None else sys.stdout
        if stream is None:
            # as when the sidecar was started with standard output closed
            raise RecordLogError("Standard output isn't open.")
        try:
            stream.write(entry + "\n")
            stream.flush()
        except (OSError, ValueError) as ex:
            # ValueError: a stream that was closed
            raise RecordLogError(
                f"Standard output can't be written to: {type(ex).__name__}: {ex}"
            ) from ex


@dataclass
class Where:
    """The call an entry is about, as the sidecar knows it at the time. The handler fills it in as it learns more, and a model call paused for a person moves it to each try the proxy passes on."""

    exchange: str
    """The proxy's id for the exchange, as its hook sent it as `id`."""
    proxy_call_id: str | None = None
    """The proxy's own id for the call, where its hook sent one, such as LiteLLM's call id or Envoy's `x-request-id`."""
    run: str | None = None
    """The sidecar's key for the call's run, once it is known."""
    conversation: str | None = None
    """The sidecar's key for the call's conversation, once it is known."""
    sample: InspectSample | None = None
    """The sample an Inspect eval named, for a request whose header passed the check."""
    request_id: str | None = None
    """The eval's id for the call, its `x-irid`."""
    try_id: int | None = None
    """For an eval's call, which try of it this is: the number the sidecar gives each try as it begins, which orders the call's tries as `request_result` does."""
    unjudged: set[tuple[str, str, str]] = field(
        default_factory=set[tuple[str, str, str]], repr=False, compare=False
    )
    """The steps already written as not judged, by exchange, stage and step id, so that one is written once whatever reaches it again. The copies of this, such as a question's, share it."""

    @property
    def generate_id(self) -> str:
        """What a generate stage's entries name its step by: the call's `x-irid` for an eval's call, which a retry by the provider's SDK keeps, otherwise the proxy's id for the exchange, which the request and its reply share. The sidecar never learns the generate's own id in Inspect."""
        return self.request_id if self.request_id is not None else self.exchange


class EntryWriter:
    """Numbers each entry of the sidecar's record log, and has one thread of its own write them to the destination, in order.

    Every entry names the log, a fresh id made when the sidecar starts, and has a number from 1, so that a reader can see that one is missing. An entry about a sample, or a run no eval names, has a number from 1 among that sample's entries too, and the log's number for the entry that count began at, so that a reader can tell whose entry it was, as samples that run at once have their entries interleaved. An entry is made and numbered on the caller's thread, and put on a bounded queue, so that a destination that blocks, as standard output does once its reader stops reading, never holds up the sidecar's event loop. An entry that can't be written as JSON, that finds the queue full, or that the destination fails to take keeps its number and is lost. The first entry lost, or not written within `WRITTEN_WAIT` of a caller's wait, marks the whole log `failed` until the process stops. What the sidecar's own log is told of it is sent by another thread of the writer's, never by the caller's or while the writer's lock is held, so a stalled log of its own never stalls the sidecar either. What the sidecar does about a log that failed is the `fallback`'s to say, and `written` is how a caller under `fail_closed` learns of it.
    """

    def __init__(
        self,
        log: RecordLog,
        sentinel: str,
        fallback: RecordLogFallback,
        *,
        sample_numbers: SampleNumbers,
        waiting: int | None = None,
    ) -> None:
        """Create the writer, with a new id for its log.

        Args:
            log: The destination.
            sentinel: The name of the sentinel the sidecar runs, which every entry carries.
            fallback: What becomes of a call whose entry can't be written.
            sample_numbers: Each sample's count of its entries.
            waiting: How many entries may wait to be written at once. `ENTRIES_WAITING` if None.
        """
        self.id = uuid.uuid4().hex
        """The log's id, made when the sidecar starts."""
        self.fallback: RecordLogFallback = fallback
        self._log = log
        self._sentinel = sentinel
        self._sequence = 0
        self._sample_numbers = sample_numbers
        self._queue: queue.Queue[tuple[int, str] | None] = queue.Queue(
            waiting if waiting is not None else ENTRIES_WAITING
        )
        # guards the counts below, which the writer's thread changes too; no
        # I/O is ever done while it is held
        self._changed = threading.Condition()
        self._unwritten = 0
        # the number of the last entry queued, and of the last the writer's
        # thread was done with, which takes them in order
        self._queued = 0
        self._taken = 0
        self._failed = False
        self._thread: threading.Thread | None = None
        # The entries lost since one was last written after them: the first
        # and the last by number, and how many. An outage ends only with an
        # entry written whose number is past every one lost in it, so an
        # older write that ends late doesn't end it.
        self._outage: tuple[int, int, int] | None = None
        # What the sidecar's own log is to be told, the thread that tells it,
        # and how many warnings past what may wait weren't told. The stop and
        # the last warning, of the entries lost as the writer stops, are kept
        # apart from the bounded queue, so neither is ever dropped.
        self._told: queue.Queue[tuple[str, tuple[object, ...]]] = queue.Queue(
            _TOLD_WAITING
        )
        self._teller: threading.Thread | None = None
        self._untold = 0
        self._stopping = False
        self._last: tuple[str, tuple[object, ...]] | None = None

    @property
    def failed(self) -> bool:
        """Whether an entry was lost, or not written within `WRITTEN_WAIT` of a caller's wait, since the writer was made. Under `fail_closed`, the sidecar is out of service from then until it restarts."""
        with self._changed:
            return self._failed

    def write(
        self,
        entry_type: EntryType,
        where: Where | None,
        fields: Callable[[], Mapping[str, Any]],
    ) -> None:
        """Number an entry and queue it to be written.

        Args:
            entry_type: What the entry is.
            where: The call it is about, or None for the `start` entry, which is about no call.
            fields: The entry's own fields, made here, so that one that can't be written as JSON loses the entry, and doesn't fail the caller. A report's `metadata` that can't be is written as a note that says so, so it loses none.
        """
        self._sequence += 1
        sequence = self._sequence
        numbered = self._sample_number(where, sequence)
        try:
            line = json.dumps(
                {
                    "record_log": self.id,
                    "version": RECORD_LOG_VERSION,
                    "sequence": sequence,
                    **(
                        {"sample_sequence": numbered[0], "sample_began": numbered[1]}
                        if numbered is not None
                        else {}
                    ),
                    "time": _utc(time.time()),
                    "type": entry_type,
                    "sentinel": self._sentinel,
                    **(_where(where) if where is not None else {}),
                    **fields(),
                },
                allow_nan=False,
            )
        except (TypeError, ValueError) as ex:
            self._done(sequence, ex, queued=False)
            return
        with self._changed:
            self._unwritten += 1
        try:
            self._queue.put_nowait((sequence, line))
        except queue.Full:
            with self._changed:
                self._unwritten -= 1
            self._done(
                sequence,
                RecordLogError(
                    f"{self._queue.maxsize} entries were already waiting to be written."
                ),
                queued=False,
            )
            return
        with self._changed:
            self._queued = sequence
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._writing, name=f"record log {self.id}", daemon=True
            )
            self._thread.start()

    def _sample_number(
        self, where: Where | None, sequence: int
    ) -> tuple[int, int] | None:
        # The entry's number among its sample's entries, by the sample the
        # entry names, as a reader takes it: an eval's sample, or else the
        # run; and the log's number for the entry the count began at. None
        # for an entry about no sample, as the log's `start` is.
        if where is None:
            return None
        if where.sample is not None:
            return self._sample_numbers.next(
                where.sample.eval_id, where.sample.sample_uuid, sequence
            )
        if where.run is not None:
            return self._sample_numbers.next(None, where.run, sequence)
        return None

    async def written(self) -> bool:
        """Wait for every entry made so far to be written or lost, for at most `WRITTEN_WAIT` seconds.

        Returns:
            Whether the log is whole so far: every entry made before the call was written. False once the log has `failed`, as it has when an entry is lost, or when one still waits once the time is up, though it may yet be written.
        """
        deadline = time.monotonic() + WRITTEN_WAIT
        pause = 0.0005
        with self._changed:
            # the writer's thread takes entries in order, so it is done with
            # every entry made so far once it is done with the last queued
            awaited = self._queued
        while True:
            with self._changed:
                if self._failed:
                    return False
                if self._taken >= awaited:
                    return True
                if time.monotonic() >= deadline:
                    self._failed = True
                    self._tell(
                        "The record log %s didn't write the entries up to %d within %s seconds. It is taken as failed until the sentinel server restarts, though the entries may yet be written.",
                        self.id,
                        awaited,
                        WRITTEN_WAIT,
                    )
                    return False
            await anyio.sleep(pause)
            pause = min(pause * 2, 0.02)

    def flush(self, timeout: float | None = None) -> bool:
        """Wait, on this thread, until every entry made so far was written or lost.

        Args:
            timeout: The longest to wait, in seconds, or None for no limit.

        Returns:
            Whether none is still waiting.
        """
        with self._changed:
            return self._changed.wait_for(lambda: self._unwritten == 0, timeout)

    def close(self, timeout: float | None = None) -> bool:
        """Wait, on this thread, for every entry made so far to be written or lost, then stop the writer's threads, as the sidecar stops, all within one deadline.

        An entry still waiting once its share of the time is up is said to be lost, by the writer's warning thread, so that a log whose last calls are missing never reads as whole. The last part of the time, up to `TELL_WAIT`, is the warning thread's to tell it in. A thread still blocked, on the destination or on the sidecar's own log, is left to the process's end.

        Args:
            timeout: The longest to wait, in seconds, or None for no limit.

        Returns:
            Whether every entry was written or lost in time.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        telling = 0.0 if timeout is None else min(TELL_WAIT, timeout / 2)

        def left(keep: float = 0.0) -> float | None:
            if deadline is None:
                return None
            return max(0.0, deadline - keep - time.monotonic())

        drained = self.flush(left(telling))
        with self._changed:
            writer = self._thread
            if not drained:
                self._last = (
                    "The record log %s stopped with %d entries still waiting to be written, which are lost: its last calls are missing.",
                    (self.id, self._unwritten),
                )
            elif writer is not None:
                # nothing waits, so there is room for the writer's stop
                self._queue.put_nowait(None)
            self._stopping = True
            teller = self._start_teller() if self._last is not None else self._teller
        if drained and writer is not None:
            writer.join(left())
        if teller is not None:
            teller.join(left())
        return drained

    def _writing(self) -> None:
        # the writer's thread, which takes the entries in the order they were
        # numbered and is the only one to call the destination
        while (taken := self._queue.get()) is not None:
            sequence, line = taken
            failure: Exception | None = None
            try:
                self._log.write(line)
            except RecordLogError as ex:
                failure = ex
            except Exception as ex:
                # a destination that fails in a way of its own loses the
                # entry, as one that says so does, rather than the log
                failure = ex
            self._done(sequence, failure)

    def _done(
        self,
        sequence: int,
        failure: Exception | None,
        *,
        queued: bool = True,
    ) -> None:
        # One entry was written, or lost. A loss is told and gone on from,
        # unless the fallback refuses calls: an agent shouldn't stop because
        # its log broke, and the entry's number is left out of the log, which
        # shows the gap. Only counts change under the lock; what is to be
        # told is sent after.
        with self._changed:
            if queued:
                self._unwritten -= 1
                self._taken = sequence
            if failure is not None:
                self._failed = True
                if self._outage is None:
                    self._outage = (sequence, sequence, 1)
                    self._tell(
                        "The record log %s lost entry %d (%s: %s). %s",
                        self.id,
                        sequence,
                        type(failure).__name__,
                        failure,
                        "It is taken as failed, and the sentinel server is out of service until it restarts."
                        if self.fallback == "fail_closed"
                        else "Calls go ahead without their entries.",
                    )
                else:
                    first, last, count = self._outage
                    self._outage = (
                        min(first, sequence),
                        max(last, sequence),
                        count + 1,
                    )
            elif self._outage is not None and sequence > self._outage[1]:
                first, last, count = self._outage
                self._outage = None
                self._tell(
                    "The record log %s is written again at entry %d, after %d entries were lost, numbered %d to %d among them.",
                    self.id,
                    sequence,
                    count,
                    first,
                    last,
                )
            self._changed.notify_all()

    def _tell(self, message: str, *args: object) -> None:
        # A warning for the sidecar's own log, queued under the writer's lock,
        # so warnings are told in the order of what they tell, and sent by the
        # one thread of the writer's that tells them, never under the lock. A
        # warning past what may wait is counted, and the count told.
        try:
            self._told.put_nowait((message, args))
        except queue.Full:
            self._untold += 1
            return
        self._start_teller()

    def _start_teller(self) -> threading.Thread:
        # the one thread that tells, started once, under the writer's lock
        if self._teller is None:
            self._teller = threading.Thread(
                target=self._telling, name=f"record log {self.id} warnings", daemon=True
            )
            self._teller.start()
        return self._teller

    def _telling(self) -> None:
        # Each warning, then, once the writer stops, any it couldn't queue and
        # the last. Told through a sink of the writer's own, never through
        # `logging`, whose handlers' locks a blocked write would hold, and
        # which the process takes as it exits.
        while True:
            try:
                message, args = self._told.get(timeout=_TELL_POLL)
            except queue.Empty:
                with self._changed:
                    if not self._stopping or not self._told.empty():
                        continue
                    untold, last = self._untold, self._last
                    self._untold = 0
                break
            with self._changed:
                untold, self._untold = self._untold, 0
            _say(message % args)
            if untold:
                _say(
                    f"The record log {self.id} had {untold} more warnings that weren't told."
                )
        if untold:
            _say(
                f"The record log {self.id} had {untold} more warnings that weren't told."
            )
        if last is not None:
            _say(last[0] % last[1])


def _say(message: str) -> None:
    # One warning, on the process's standard error, written straight to its
    # descriptor in pieces no larger than a pipe takes at once, each only once
    # it can be taken without blocking, and given up after `SAY_WAIT`: a
    # standard error that takes nothing never holds the writer, or the
    # process's exit, up. Where whether it can be taken can't be told, as on
    # Windows, it is written as it is.
    data = memoryview(f"WARNING {__name__}: {message}\n".encode(errors="replace"))
    deadline = time.monotonic() + SAY_WAIT
    while data:
        left = deadline - time.monotonic()
        if left <= 0:
            return
        try:
            _, ready, _ = select.select([], [_STDERR], [], left)
        except (OSError, ValueError):
            ready = [_STDERR]
        if not ready:
            return
        try:
            written = os.write(_STDERR, data[:_PIECE])
        except BlockingIOError:
            continue
        except OSError:
            # standard error isn't open
            return
        data = data[written:]


_STDERR = 2
_PIECE = 512
"""The most of a warning written at once: no more than any pipe takes whole."""

SAY_WAIT = 1.0
"""The longest the writer's warning thread spends on one warning, in seconds, after which it is given up."""

_TELL_POLL = 0.05

TELL_WAIT = 1.0
"""The part of a stopping writer's time, in seconds, that is kept for telling its warnings: at most half of it."""

_TOLD_WAITING = 100
"""How many of the writer's warnings may wait to be told. One past that is counted, and the count is told with the next."""


def _where(where: Where) -> dict[str, Any]:
    named: dict[str, Any] = {
        "sample_key": where.run,
        "conversation": where.conversation,
        "exchange": where.exchange,
    }
    if where.proxy_call_id is not None:
        named["proxy_call_id"] = where.proxy_call_id
    sample = where.sample
    if sample is not None:
        named |= {
            "eval_id": sample.eval_id,
            "task": sample.task,
            "sample_id": sample.sample_id,
            "epoch": sample.epoch,
            "sample_uuid": sample.sample_uuid,
            "attempt": sample.attempt,
            "attempt_number": sample.attempt_number,
            "request_id": where.request_id,
        }
        if where.try_id is not None:
            named["try_id"] = where.try_id
    return named


def start_fields(
    sentinel: SentinelConfig,
    settings: Mapping[str, Any],
    endpoints: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The first entry of a record log: what the sidecar runs and how, so that a reader knows what made the entries after it.

    A monitor's or protocol's params are written as an eval log records them, so a secret given as one is in the log. A monitor that needs a secret reads it from its environment.

    Args:
        sentinel: The sentinel, as `sentinel_config()` records it.
        settings: The handler's settings. One that isn't a finite number, as a timeout of infinity, is written as null, which is no limit too.
        endpoints: The endpoints of the sidecar's host, as `SidecarHost.endpoints` describes them, with no header's value. Written where there are any.
    """
    fields: dict[str, Any] = {
        "versions": {
            "inspect_sentinel": __version__,
            "inspect_ai": inspect_ai_version,
            "python": platform.python_version(),
        },
        "host": socket.gethostname(),
        "sentinel_config": sentinel.model_dump(mode="json"),
        # a time of infinity is no limit, as null is, and JSON has no infinity
        "settings": {
            name: None
            if isinstance(value, float) and not math.isfinite(value)
            else value
            for name, value in settings.items()
        },
    }
    if endpoints:
        fields["endpoints"] = dict(endpoints)
    return fields


def record_fields(record: Record, step_id: str) -> dict[str, Any]:
    """A record, under the names a `SentinelEvent` gives its fields, as Inspect's sidecar client writes one into an eval's log, with when its monitor or protocol ran on the step.

    Args:
        record: The record.
        step_id: The step's id: the tool call's at a tool stage, and at a generate stage what `Where.generate_id` gives.
    """
    fields: dict[str, Any] = {
        "stage": record.stage,
        "step_id": step_id,
        "factory": record.factory,
        "path": record.path,
    }
    detail = record.detail
    if isinstance(detail, MonitorFailure):
        fields |= {
            "kind": "observation",
            "status": "error",
            "function": detail.function,
            "error": detail.error,
        }
    elif isinstance(detail, Reported):
        report: Report = detail.report
        fields |= {
            "kind": "decision" if isinstance(report, Decision) else "observation",
            "status": "superseded" if record.kind == "superseded" else "reported",
            "function": detail.function,
            # as the endpoint for evals writes it: a report whose metadata
            # can't be written as JSON says so in its place, and isn't lost
            **report_json(report),
        }
    elif isinstance(detail, Abstained):
        # no report, so its family is its factory's, as Inspect's own
        # recorder gives a cancelled instance's
        fields |= {
            "kind": "decision"
            if registry_lookup("protocol", record.factory) is not None
            else "observation",
            "status": "abstained",
            "function": detail.function,
        }
    else:
        # a protocol is bypassed; a cancelled monitor's kind isn't recorded
        fields |= {
            "kind": "decision" if record.kind == "bypassed" else "observation",
            "status": record.kind,
        }
    if record.timestamp is not None:
        fields |= {
            "timestamp": _utc(record.timestamp),
            "completed": _utc(record.completed),
            "working_time": record.working_time,
        }
    if record.fetches:
        fields["fetches"] = fetches_json(record.fetches)
    return fields


def stage_fields(
    stage: Stage,
    step_id: str,
    judged: bool,
    reason: str | None,
    action: str | None,
    models: Sequence[ModelUsed] = (),
) -> dict[str, Any]:
    """What became of one stage of a call, as `request_result`'s `stages` say it, with the action its decision took where it was judged, and the models it called.

    Args:
        stage: The stage.
        step_id: The step's id, as `record_fields` takes it.
        judged: Whether the sentinel judged the step.
        reason: Why it wasn't, where it wasn't.
        action: The action of the step's decision, where a protocol decided.
        models: The models the step's monitors and protocols called, in the order first called, judged or not, written as `request_result` writes a judged step's. Left out where none was called.
    """
    fields: dict[str, Any] = {"stage": stage, "step_id": step_id, "judged": judged}
    if reason is not None:
        fields["reason"] = reason
    if action is not None:
        fields["action"] = action
    if models:
        fields["models"] = [
            {"model": used.model}
            if used.role is None
            else {"role": used.role, "model": used.model}
            for used in models
        ]
    return fields


def review_fields(
    review: Review, step_id: str, try_number: int | None, channel: str | None = None
) -> dict[str, Any]:
    """A question a sentinel asked a person, as `request_result`'s `reviews` say it, with the call named by its step's id.

    Args:
        review: The question's record, as it stands.
        step_id: The step's id, as `record_fields` takes it.
        try_number: The number of the try of the call that asked, from 1, for a question asked through the eval. None for one asked through a channel.
        channel: The channel `human()` asked through, by name, or None for a question asked through the eval.
    """
    channel_fields = {"channel": channel} if channel is not None else {}
    return {
        "stage": review.stage,
        "step_id": step_id,
        "id": review.id,
        **channel_fields,
        "try_number": try_number,
        "asked": _utc(review.asked),
        "decision": review.decision,
        "reason": review.reason,
        "answered": _utc(review.answered),
        "resolution": review.resolution,
        "cause": review.cause,
        "resolved": _utc(review.resolved),
    }


def end_fields(
    state: str,
    outcome: str | None = None,
    reason: str | None = None,
    *,
    operation: bool = False,
    judging_time: float | None = None,
    billed: Mapping[ModelUsed, ModelUsage] | None = None,
    reply_usage: ModelUsage | None = None,
) -> dict[str, Any]:
    """How a call ended, or, for an eval's call, one try of it: the last entry about it.

    Args:
        state: `decided`, `not_judged`, or `discarded` for a try that `request_result` doesn't report, as one that reattached to a call paused for a person.
        outcome: What a decided call came to.
        reason: Why a call wasn't judged.
        operation: Whether the try is the one a call paused for a person is, which `request_result` reports whatever tries came after it.
        judging_time: How long the sentinel took to judge the call, in seconds, as `request_result` gives it. For a discarded try, as `billed` is.
        billed: What the provider billed for each model the sentinel called while it judged the call, written as `request_result`'s `judging_usage`. For a discarded try, what no other try's end holds, as where the call it joined had already ended, written without `reply_usage`; None where another's does.
        reply_usage: What the provider billed for the reply the call ended at, where the sidecar read one.
    """
    fields: dict[str, Any] = {"state": state}
    if outcome is not None:
        fields["outcome"] = outcome
    if reason is not None:
        fields["reason"] = reason
    if operation:
        fields["operation"] = True
    if state != "discarded" or judging_time is not None:
        fields["judging_time"] = judging_time if judging_time is not None else 0.0
    if state != "discarded" or billed is not None:
        fields["judging_usage"] = [
            used.model_dump(mode="json", exclude_none=True)
            for used in judging_usage(billed or {})
        ]
    if state != "discarded":
        fields["reply_usage"] = (
            reply_usage.model_dump(mode="json", exclude_none=True)
            if reply_usage is not None
            else None
        )
    return fields


class LoggedRecorder:
    """Keeps what the runner records in a `ListRecorder`, and hands each record on as soon as it is kept, as to be written as an entry of the record log."""

    takes_times = True

    def __init__(
        self, recorder: ListRecorder, kept: Callable[[Record], object]
    ) -> None:
        self._recorder = recorder
        self._kept = kept

    def record(
        self,
        context: Context,
        factory: str,
        step: Step,
        reported: Reported[Report],
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.record(context, factory, step, reported, times=times)
        self._kept(self._recorder.records[-1])

    def failed(
        self,
        context: Context,
        factory: str,
        step: Step,
        failed: Failed,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.failed(context, factory, step, failed, times=times)
        self._kept(self._recorder.records[-1])

    def cancelled(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.cancelled(context, factory, step, name, times=times)
        self._kept(self._recorder.records[-1])

    def bypassed(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.bypassed(context, factory, step, name, times=times)
        self._kept(self._recorder.records[-1])

    def superseded(
        self,
        context: Context,
        factory: str,
        step: Step,
        reported: Reported[Decision],
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.superseded(context, factory, step, reported, times=times)
        self._kept(self._recorder.records[-1])

    def abstained(
        self,
        context: Context,
        factory: str,
        step: Step,
        name: str,
        function: str,
        *,
        times: FunctionTimes | None = None,
    ) -> None:
        self._recorder.abstained(context, factory, step, name, function, times=times)
        self._kept(self._recorder.records[-1])
