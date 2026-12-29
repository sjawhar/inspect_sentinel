from __future__ import annotations

import math
import random
from collections.abc import Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from types import TracebackType
from typing import TypeAlias

import anyio

from ._exchange import Refuse

JUDGING_TIMEOUT = 600.0
"""How much clock time the sidecar may spend judging one HTTP try of an agent's model call, in seconds, unless set otherwise."""

MAX_AGENT_CALLS = 60
"""How many agent model calls the sidecar judges at once, unless set otherwise."""

RETRY_AFTER = (2, 8)
"""The fewest and the most seconds a client refused as busy is asked to wait before it tries again. Each refusal picks its own, so that the clients refused together don't come back together."""

CLIENT_TIMEOUT_HEADERS = ("x-stainless-timeout", "x-stainless-read-timeout")
"""The headers a provider's SDK sends its timeout in, in seconds: the Anthropic SDKs send `x-stainless-timeout`, and OpenAI's Python SDK `x-stainless-read-timeout`. Both are read timeouts, which is how long the client waits for its next byte."""

SDK_HEADERS = (*CLIENT_TIMEOUT_HEADERS, "x-stainless-retry-count")
"""The headers of a provider's SDK that every proxy integration passes to the sidecar, whatever its operator lists: the client's timeout, and how many times the SDK has sent the call before."""


def client_timeout(headers: Mapping[str, str]) -> float | None:
    """How long the client waits for its next byte, in seconds, as its SDK's headers say. The shorter where it sent both, and None where it sent neither, or nothing that reads as a positive number of seconds.

    Args:
        headers: The headers the proxy passed on, by lowercase name.
    """
    timeouts: list[float] = []
    for name in CLIENT_TIMEOUT_HEADERS:
        try:
            seconds = float(headers.get(name, ""))
        except ValueError:
            continue
        if math.isfinite(seconds) and seconds > 0:
            timeouts.append(seconds)
    return min(timeouts) if timeouts else None


@dataclass(eq=False)
class Budget:
    """The time one HTTP try of an agent's model call has left, on two clocks.

    The operator's clock counts the sidecar's own judging of the try: of its request, and then of its reply. It doesn't count the wait for the provider.

    The client's clock counts the whole try from when it reaches the sidecar, the provider's time included, against the timeout the client's SDK declared. A client that declared none has no such limit. This clock no longer applies once the client has been sent part of a reply released early, since each part it is sent resets its read timeout, nor once the try's exchange has been answered "pending review".

    Neither clock counts while a sentinel waits for a person. The judging in progress is cancelled when either runs out.
    """

    judging: float
    """How long the operator lets the sidecar judge one try, in seconds."""

    client: float | None
    """How long the client said it waits, in seconds, or None where it didn't say."""

    judged: float = 0.0
    """How much judging the operator's clock had counted when the clocks were last read."""

    tried: float = 0.0
    """How much of the try the client's clock had counted when the clocks were last read."""

    read: float = 0.0
    """When the clocks were last read, by `anyio.current_time()`."""

    judgings: int = 0
    """How many judgings of the try are in progress. The operator's clock runs while there is one."""

    stops: int = 0
    """How many things both clocks are stopped for now. They run when there are none."""

    persons: int = 0
    """How many waits for a person the try's judging is in now."""

    released: bool = False
    """Whether the client has been sent part of the reply, as it arrives, or has had its exchange answered."""

    scope: anyio.CancelScope | None = None
    """The scope that cancels the judging in progress when a clock runs out."""

    clients_is_nearer: bool = False
    """Whether the deadline `scope` was last given is the client's clock's, and not the operator's."""

    cut_by_clients: bool = False
    """Whether a judging was cancelled at a deadline that was the client's clock's."""

    @classmethod
    def begin(cls, judging: float, headers: Mapping[str, str]) -> Budget:
        """Start the clocks of a try that has just reached the sidecar.

        Args:
            judging: How long the operator lets the sidecar judge one try, in seconds.
            headers: The SDK's headers the proxy passed on, by lowercase name. A timeout the client declares there is the deadline of the whole try. It never lengthens the judging the operator allows.
        """
        return cls(judging, client_timeout(headers), read=anyio.current_time())

    @property
    def judging_left(self) -> float:
        """How much judging the operator's clock has left, in seconds. Less than nothing once it has run out."""
        running = self._unread() if self.judgings > 0 else 0.0
        return self.judging - self.judged - running

    @property
    def clients_left(self) -> float:
        """How much of the try the client's clock has left, in seconds. Less than nothing once it has run out, and without end where the clock doesn't apply."""
        if self.client is None or self.released:
            return math.inf
        return self.client - self.tried - self._unread()

    @property
    def run_out(self) -> bool:
        """Whether either clock has nothing left. A clock stopped for a person keeps what it had left when it stopped."""
        return min(self.judging_left, self.clients_left) <= 0

    @property
    def clients_ran_out(self) -> bool:
        """Whether the client's own timeout has run out, so that the client has stopped waiting for this try."""
        return self.cut_by_clients or self.clients_left <= 0

    @property
    def waiting_for_person(self) -> bool:
        """Whether the try's judging is waiting for a person now."""
        return self.persons > 0

    @contextmanager
    def person_waited_for(self) -> Generator[None]:
        """Stop both clocks while the block waits for a person, whose review is never cut short."""
        self._read()
        self.persons += 1
        self.stops += 1
        self._move_deadline()
        try:
            yield
        finally:
            self._read()
            self.persons -= 1
            self.stops -= 1
            self._move_deadline()

    def reply_released(self) -> None:
        """The client has been sent part of the reply, as it arrives. From now on the client keeps waiting, since each part it is sent resets its read timeout. So the client's clock no longer applies, and only the operator's limits the judging of the reply."""
        if self.released or self.clients_ran_out:
            # a try whose client's time ran out before anything was sent has lost
            # its client, and a late first byte doesn't bring it back
            return
        self._read()
        self.released = True
        self._move_deadline()

    def answered(self) -> None:
        """The try's exchange has been answered while its judging goes on, as "pending review" is when a person is asked. Nobody waits on the try any longer, whatever its client's clock had left, so that clock no longer applies, and only the operator's limits the judging that is left."""
        self._read()
        self.released = True
        self._move_deadline()

    def limiting(self) -> AbstractContextManager[anyio.CancelScope]:
        """Count the block as judging, and cancel it when either clock runs out. The scope's `cancelled_caught` then says so, and `clients_ran_out` which clock it was."""
        return _Limiting(self)

    def begin_judging(self, scope: anyio.CancelScope) -> anyio.CancelScope | None:
        """Count a judging in `scope`, which is cancelled when either clock runs out. Returns the scope of the judging it is within, if any."""
        self._read()
        self.judgings += 1
        previous, self.scope = self.scope, scope
        self._move_deadline()
        return previous

    def end_judging(self, previous: anyio.CancelScope | None) -> None:
        """Count the judging that `begin_judging` returned `previous` for as over."""
        self._read()
        self.judgings -= 1
        self.scope = previous

    def _unread(self) -> float:
        # the time the running clocks have counted since they were last read
        return 0.0 if self.stops > 0 else anyio.current_time() - self.read

    def _read(self) -> None:
        # Bring `judged` and `tried` up to now. Called before anything changes which
        # clocks run.
        now = anyio.current_time()
        if self.stops == 0:
            self.tried += now - self.read
            if self.judgings > 0:
                self.judged += now - self.read
        self.read = now

    def _move_deadline(self) -> None:
        # Give the judging in progress the deadline of whichever clock runs out
        # first, or none while both are stopped. Called just after `_read`, so what
        # each clock has left is what it had then. A tie is the client's: its try is
        # over, whatever the operator allows.
        if self.scope is None:
            return
        if self.stops > 0:
            self.scope.deadline = math.inf
            return
        judging = self.judging - self.judged
        clients = (
            math.inf
            if self.client is None or self.released
            else self.client - self.tried
        )
        self.clients_is_nearer = clients <= judging and clients != math.inf
        self.scope.deadline = self.read + min(clients, judging)


class _Limiting:
    # What `Budget.limiting` returns. It is no `@contextmanager`, since one that
    # ends a cancellation keeps it, and so the step that was cancelled, in memory
    # until the garbage collector runs.

    def __init__(self, budget: Budget) -> None:
        self._budget = budget
        self._scope = anyio.CancelScope()
        self._previous: anyio.CancelScope | None = None

    def __enter__(self) -> anyio.CancelScope:
        self._scope.__enter__()
        self._previous = self._budget.begin_judging(self._scope)
        return self._scope

    def __exit__(
        self,
        kind: type[BaseException] | None,
        raised: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        budget = self._budget
        budget.end_judging(self._previous)
        caught = self._scope.__exit__(kind, raised, traceback)
        if self._scope.cancelled_caught and budget.clients_is_nearer:
            budget.cut_by_clients = True
        return caught


TRIES_SHARING_A_PLACE = 3
"""How many tries of one call, judged at once, share the call's place. The Anthropic and OpenAI SDKs send a call up to three times by default: once, and two retries. A client that sends the same call more often than that at once takes further places, so that sending one request many times is no way past the limit."""

CallKey: TypeAlias = tuple[str, ...]
"""What tells an agent's model call from every other: every try of the call has the same."""


class JudgedNow:
    """The agent model calls being judged now, which the sidecar takes only so many of at once.

    A call counts while its request or its reply is being judged, for as long as the judging goes on, whether or not its client still waits. A try of a call that is already being judged shares that call's place, up to `TRIES_SHARING_A_PLACE` tries at once. A judging that is waiting for a person doesn't count.
    """

    def __init__(self, limit: int) -> None:
        """Count the calls being judged.

        Args:
            limit: How many calls are judged at once. A request of a call past it is refused.
        """
        self._limit = limit
        # each judging in progress, with the call it is of
        self._judgings: dict[Budget, CallKey] = {}

    def full_for(self, call: CallKey) -> bool:
        """Whether judging another request of `call` would take a place there isn't. Never for a try that shares the place of a call being judged already, even while replies, which are always judged, hold more places than the limit."""
        tries = self._tries()
        mine = tries.get(call, 0)
        if _places(mine + 1) == _places(mine):
            return False
        return sum(_places(each) for each in tries.values()) >= self._limit

    def begin(self, call: CallKey, budget: Budget) -> None:
        """Count a judging of `call` from now, until `end` is given the same budget."""
        self._judgings[budget] = call

    def end(self, budget: Budget) -> None:
        """Stop counting a judging. A budget given again, or never begun, changes nothing."""
        self._judgings.pop(budget, None)

    def _tries(self) -> dict[CallKey, int]:
        # how many judgings of each call are under way, without those
        # waiting for a person
        tries: dict[CallKey, int] = {}
        for budget, call in self._judgings.items():
            if not budget.waiting_for_person:
                tries[call] = tries.get(call, 0) + 1
        return tries


def _places(tries: int) -> int:
    # the places that many tries of one call take
    return -(-tries // TRIES_SHARING_A_PLACE)


def busy() -> Refuse:
    """The refusal for a request that arrives while the sidecar is judging as many calls as it takes at once. A client's SDK tries again after the delay, and Inspect takes it for a rate limit, so an eval slows itself down."""
    return Refuse(
        429,
        "The sentinel server is judging as many model calls as it takes at once, so it did not judge this request. Send it again after the delay in Retry-After.",
        retry_after=random.randint(*RETRY_AFTER),
    )
