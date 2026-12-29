from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Generic, TypeVar

T = TypeVar("T")


class Lent(Generic[T]):
    # What a context variable holds for as long as a block runs, and no longer.
    #
    # asyncio keeps a timer that was cancelled, such as a call's time limit once
    # the call is done, until the time it was set for, or until there are a
    # hundred of them. Each has a copy of the context it was set in. So a
    # variable that gave the value itself would keep a call's whole conversation
    # in memory with them.

    def __init__(self, value: T) -> None:
        self.value: T | None = value


@contextmanager
def lending(variable: ContextVar[Lent[T] | None], value: T) -> Generator[None]:
    held = Lent(value)
    token = variable.set(held)
    try:
        yield
    finally:
        variable.reset(token)
        held.value = None


def lent(variable: ContextVar[Lent[T] | None]) -> T | None:
    held = variable.get()
    return held.value if held is not None else None
