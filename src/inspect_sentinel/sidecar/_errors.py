"""What a client is told when the sidecar refuses: errors in each provider's own format, which its SDK raises as one of its own API errors."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any, cast

from ._exchange import Refuse
from ._registration import UnregisteredSampleError
from ._state import NotJudged
from ._wire import GOOGLE_FORMATS, Format, StreamEvent, TooLargeError, UnreadableError

logger = logging.getLogger(__name__)


class NoVerdictError(UnreadableError):
    """Nothing in the sentinel said anything of an HTTP exchange it was given, so letting it go on would pass what nobody judged. Its message says so and quotes nothing of the exchange, so a proxy may be told it."""


class UnauthorizedError(Exception):
    """A call to the endpoint for evals that didn't present the eval's token."""


class JudgingTimeoutError(TimeoutError):
    """The sentinel didn't finish judging a request or a reply within the time its model call is given, and was cancelled. The handler's `judging_timeout` limits the judging of one try of the call, and the client's own timeout limits the whole try.

    The handler raises it only when the operator's own setting ran out. Where the client's timeout did, the handler answers with a refusal instead, so that a proxy set to let through what isn't judged can't be made to by a header its client chose, or by a slow provider.
    """


class ClientTimeoutError(JudgingTimeoutError):
    """The timeout a client's SDK declared for a try ran out before the try's request or reply was judged, so the client has stopped waiting. The handler never raises it to its caller: it answers with a refusal."""


def not_judged(ex: Exception) -> NotJudged:
    """Why a request or a reply wasn't judged, from what judging it raised."""
    if isinstance(ex, UnreadableError):
        return "unreadable"
    if isinstance(ex, UnregisteredSampleError):
        return "unregistered"
    if isinstance(ex, ClientTimeoutError):
        return "client_timeout"
    if isinstance(ex, JudgingTimeoutError):
        return "judging_timeout"
    return "error"


_ANTHROPIC_ERRORS = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
    500: "api_error",
    529: "overloaded_error",
}

# the status Google's APIs name for an HTTP status, as an error from them
# says it; any other client error is an invalid argument, and any other server
# error an internal one
_GOOGLE_STATUSES = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    409: "ABORTED",
    429: "RESOURCE_EXHAUSTED",
    499: "CANCELLED",
    500: "INTERNAL",
    501: "UNIMPLEMENTED",
    503: "UNAVAILABLE",
    504: "DEADLINE_EXCEEDED",
}


def refusal_for(ex: Exception, what: str, id: str, *, reply: bool) -> Refuse:
    """The refusal for a request or reply that couldn't be judged, with the status a proxy hook's failure would bring and a reason that never quotes the traffic.

    Args:
        ex: Why it couldn't be judged.
        what: `request` or `reply`.
        id: The proxy's id for the request, for the log.
        reply: Whether it is a reply, which a provider sent rather than the client.
    """
    if isinstance(ex, JudgingTimeoutError):
        return Refuse(504, str(ex))
    if isinstance(ex, UnregisteredSampleError):
        return Refuse(400, str(ex))
    if isinstance(ex, TooLargeError):
        return Refuse(502, str(ex))
    if isinstance(ex, UnreadableError):
        logger.warning("The %s %r was not judged: %s", what, id, ex)
        return Refuse(502 if reply else 400, unread(ex, what))
    logger.error("The %s %r was not judged.", what, id, exc_info=ex)
    return Refuse(500, f"The sentinel failed, so the {what} was not judged.")


def unread(ex: UnreadableError, what: str) -> str:
    """What a proxy is told of a request or a reply that couldn't be read. Why is left out, and only logged, where it may quote the request or the reply."""
    if isinstance(ex, NoVerdictError):
        return str(ex)
    return f"The {what} couldn't be read, so it was not judged."


def bounded(status: int) -> int:
    """A refusal's status, which is an error: one outside 400 to 599 is a 500."""
    return status if 400 <= status <= 599 else 500


def error_body(format: Format | None, status: int, message: str) -> dict[str, Any]:
    """An error in the provider's own format, as the body of an HTTP error."""
    if format == "http":
        # what its caller reads can be anything, so this is for the proxy alone
        return {"error": {"message": message}}
    if format == "anthropic-messages":
        kind = _ANTHROPIC_ERRORS.get(
            status, "api_error" if status >= 500 else "invalid_request_error"
        )
        return {"type": "error", "error": {"type": kind, "message": message}}
    if format in GOOGLE_FORMATS:
        return {
            "error": {
                "code": status,
                "message": message,
                "status": _GOOGLE_STATUSES.get(
                    status, "INTERNAL" if status >= 500 else "INVALID_ARGUMENT"
                ),
            }
        }
    return {
        "error": {
            "message": message,
            "type": _openai_code(status),
            "param": None,
            "code": None,
        }
    }


def error_event(
    format: Format, refused: Refuse, events: Sequence[StreamEvent]
) -> bytes:
    """An error event that refuses a turn once some of its stream has gone out, which the provider's SDK raises an exception on.

    Args:
        format: Which API the stream is written in.
        refused: The refusal.
        events: The stream's events so far, as the provider sent them.
    """
    status, message = bounded(refused.status), refused.message
    if format == "http":
        return json.dumps(error_body(format, status, message)).encode()
    if format == "anthropic-messages":
        return _written(error_body(format, status, message), event="error")
    if format in GOOGLE_FORMATS:
        # google-genai's Python SDK raises on a chunk that is an error
        return _written(error_body(format, status, message))
    code = _openai_code(status)
    error: dict[str, Any] = {
        "message": message,
        "type": code,
        "param": None,
        "code": code,
    }
    if format == "openai-chat":
        return _written({"error": error})
    # The SDK raises on an event with an error at its top, and a client that
    # reads the stream's events sees the response fail: one error, in both.
    begun: dict[str, Any] = {}
    sequence = 0
    for event in events:
        data = event.data or {}
        number = data.get("sequence_number")
        if isinstance(number, int):
            sequence = max(sequence, number)
        if data.get("type") in ("response.created", "response.in_progress"):
            response = data.get("response")
            if isinstance(response, dict):
                begun = cast("dict[str, Any]", response)
    failed = {
        "type": "response.failed",
        "sequence_number": sequence + 1,
        "response": {
            **begun,
            "status": "failed",
            "error": {"code": code, "message": message},
        },
        "error": error,
    }
    return _written(failed, event="response.failed")


def _openai_code(status: int) -> str:
    # what a client tries again after, as for the provider's own errors: a
    # server error or a rate limit, and not a refusal of what was asked
    if status == 429:
        return "rate_limit_exceeded"
    return "server_error" if status >= 500 else "invalid_request_error"


def _written(data: dict[str, Any], *, event: str | None = None) -> bytes:
    lines = [f"event: {event}"] if event is not None else []
    lines.append(f"data: {json.dumps(data)}")
    return ("\n".join(lines) + "\n\n").encode()
