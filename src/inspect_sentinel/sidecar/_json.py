from __future__ import annotations

import json
import re
from typing import cast

MAX_DEPTH = 128
# How deeply JSON the sidecar reads from outside may nest: a request or a
# reply's body, an event of a reply stream, a call to an endpoint. Reading
# walks what it reads, as inspect_ai's viewers do, and each level of a walk is
# a call on the interpreter's stack, so a body nested a few thousand deep would
# otherwise crash judging. It is a fixed number, not the interpreter's limit,
# so that the same body is read, or refused, on every Python. Real traffic
# nests a few levels for the API and a few dozen for a tool's schema.

ARGUMENTS_DEPTH = 100
# How deeply a call's arguments may nest, which the model writes: inspect_ai's
# limit for arguments it parses from a string. It is below `MAX_DEPTH`, so that
# a later request that holds the call, or the sidecar's own amendment of one,
# stays within `MAX_DEPTH` with the levels the API puts around it.


class TooDeepError(ValueError):
    """JSON that nests deeper than `MAX_DEPTH`."""


def read_json(
    text: bytes | str, limit: int = MAX_DEPTH, *, repeated: bool = False
) -> object:
    """JSON from outside the sidecar, read only up to `limit` deep.

    Bytes are read as UTF-8, and as no other encoding.

    Args:
        text: The JSON.
        limit: How deep it may nest.
        repeated: Whether one of its objects may give a key twice. The last value is then read, as inspect_ai reads it.

    Raises:
        TooDeepError: If it nests deeper than `limit`.
        RepeatedKeyError: If one of its objects gives a key twice and none may.
        ValueError: If it is not JSON, or is bytes that are not UTF-8.
    """
    if not isinstance(text, str):
        # json.loads guesses the encoding of bytes: it also reads UTF-16 and
        # UTF-32, and skips a byte order mark. A reader that takes the same
        # bytes as UTF-8, as a reply stream's does, would then read a body
        # other than the one judged here.
        text = text.decode("utf-8")
    try:
        value: object = json.loads(
            text, object_pairs_hook=None if repeated else _one_of_each
        )
    except RecursionError:
        # deeper than the parser itself goes, which is deeper than the limit
        raise TooDeepError(_too_deep(limit)) from None
    if deeper_than(value, limit):
        raise TooDeepError(_too_deep(limit))
    return value


_shared: tuple[bytes, object] | None = None
# The body `read_shared` read last, and what it holds. One body at a time: what
# reads a request to judge it reads it whole several times over, one reader after
# another, and a conversation can be hundreds of kilobytes long.


def read_shared(body: bytes) -> object:
    """What `read_json` reads of a body, read once for every caller that asks for the same body in turn.

    The callers are handed one object between them, so none may write into it.

    Raises:
        TooDeepError: If it nests deeper than `MAX_DEPTH`.
        ValueError: If it is not JSON, or is bytes that are not UTF-8.
    """
    held = _shared
    if held is not None and held[0] == body:
        return held[1]
    value = read_json(body)
    share(body, value)
    return value


def share(body: bytes, value: object) -> None:
    """Have `read_shared` give `value` for a body that was written from it, so it isn't read again."""
    global _shared
    _shared = (body, value)


def forget_shared() -> None:
    """Let go of the body that was read last."""
    global _shared
    _shared = None


class RepeatedKeyError(ValueError):
    """JSON with an object that gives one key twice."""


def _one_of_each(pairs: list[tuple[str, object]]) -> dict[str, object]:
    # json.loads keeps the last of two values of one key, and another reader of
    # the same text can keep the first, so only one of them would be judged
    read = dict(pairs)
    if len(read) != len(pairs):
        raise RepeatedKeyError("an object gives a key twice")
    return read


def loosely_read(text: str) -> dict[str, object] | None:
    """What a call's arguments hold that aren't one JSON object which every reader reads alike. None if they are, or are empty.

    There are two kinds. Arguments can end before they are whole, as where the reply that holds them reached its limit: they are read as far as they go. They can give a key twice: the last value is read, as inspect_ai reads it, while a client may take the first.

    Raises:
        ValueError: If they are neither JSON nor the beginning of a JSON object.
    """
    if not text.strip():
        return None
    try:
        read_json(text)
        return None
    except TooDeepError:
        raise
    except RepeatedKeyError:
        tries = [text]
    except ValueError:
        begun, ends = _begun(text)
        tries = [
            start + ends
            for more in ("", ":null", "null")
            for start in (
                begun + more,
                _LAST.sub("null", begun),
                begun.rstrip().rstrip(","),
            )
        ]
    for whole in tries:
        try:
            held = read_json(whole, repeated=True)
        except ValueError:
            continue
        if isinstance(held, dict):
            return cast("dict[str, object]", held)
    raise ValueError("not a JSON object, or the beginning of one")


# a number or a word at the end of a text, which may go on
_LAST = re.compile(r"[\w.+-]+$")
# an escape at the end of a string, which is not whole yet
_ESCAPE = re.compile(r"\\u[0-9a-fA-F]{0,3}$")


def _begun(text: str) -> tuple[str, str]:
    # The text up to its end, its last string closed, and the brackets that
    # close what is open there. A text whose first bracket is closed before
    # its end isn't the beginning of anything.
    open_: list[str] = []
    quoted = escaped = False
    for at, char in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "{[":
            open_.append("}" if char == "{" else "]")
        elif char in "}]":
            if not open_ or open_.pop() != char or not open_:
                raise ValueError(f"not JSON after its first {at} characters")
    if not open_:
        raise ValueError("not a JSON object")
    if quoted:
        text = _ESCAPE.sub("", text[:-1] if escaped else text) + '"'
    return text, "".join(reversed(open_))


def _too_deep(limit: int) -> str:
    return f"nested more than {limit} deep"


def deeper_than(value: object, limit: int = MAX_DEPTH) -> bool:
    """Whether JSON already read, by the sidecar or by a provider's SDK, nests deeper than `limit`."""
    # without recursion, which is what the limit guards against; what
    # json.loads gives shares no containers, so each is visited once
    held: list[tuple[object, int]] = [(value, 1)]
    while held:
        current, depth = held.pop()
        if isinstance(current, dict):
            children = cast("dict[str, object]", current).values()
        elif isinstance(current, list):
            children = cast("list[object]", current)
        else:
            continue
        if depth > limit:
            return True
        # json.loads gives plain dicts and lists, and nothing else holds more
        held.extend(
            (child, depth + 1) for child in children if type(child) in (dict, list)
        )
    return False
