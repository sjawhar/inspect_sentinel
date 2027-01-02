from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError
from pydantic_core import to_jsonable_python
from starlette.responses import JSONResponse, Response

from ._json import MAX_DEPTH, TooDeepError, read_json

# JSON-RPC 2.0's own codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
# the sidecar's, in the range JSON-RPC leaves to a server. Its endpoints share
# one list, so that a code means one thing whichever endpoint gave it, and a
# code never changes, since the proxy hooks act on it
REGISTRATION_REFUSED = -32001
UNKNOWN_SAMPLE = -32002
UNREADABLE = -32003
SENTINEL_FAILED = -32004
JUDGING_TIMEOUT = -32005
UNREGISTERED = -32006
UNKNOWN_STREAM = -32007
REGISTRATIONS_FULL = -32008
UNKNOWN_TASK = -32009
UNAUTHORIZED = -32010
UNKNOWN_QUESTION = -32011
QUESTION_ANSWERED = -32012
ANSWER_REFUSED = -32013
UNLOGGED = -32014


class Call(BaseModel):
    """One JSON-RPC 2.0 request."""

    jsonrpc: Literal["2.0"]
    method: str
    params: dict[str, Any] = Field(default_factory=dict[str, Any])
    id: int | str | None = None


class RpcError(Exception):
    """A call that is answered with a JSON-RPC error."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def read_call(body: bytes) -> Call:
    """Read a request body as one JSON-RPC 2.0 request.

    Raises:
        RpcError: If the body is not JSON, or is not one request.
    """
    try:
        # A call and its params are two levels around a model's request or
        # reply, so every body the handler reads up to `MAX_DEPTH` reaches it.
        # A body deeper still makes the call one that can't be parsed, whose
        # request the sidecar never sees.
        parsed: object = read_json(body, MAX_DEPTH + 2)
    except TooDeepError as ex:
        raise RpcError(PARSE_ERROR, f"The body is {ex}.") from None
    except ValueError:
        raise RpcError(PARSE_ERROR, "The body is not JSON.") from None
    try:
        return Call.model_validate(parsed)
    except ValidationError:
        raise RpcError(
            INVALID_REQUEST, "The body is not one JSON-RPC 2.0 request."
        ) from None


def invalid_params(ex: ValidationError, *within: str) -> RpcError:
    """The error for parameters that don't fit a method: where they are wrong and how, never the values sent.

    Args:
        ex: What is wrong.
        *within: Where in the parameters is what was validated, if it isn't all of them.
    """
    where = "; ".join(
        f"{'.'.join(str(part) for part in (*within, *error['loc']))}: {error['msg']}"
        for error in ex.errors(include_input=False)
    )
    return RpcError(INVALID_PARAMS, f"The parameters don't fit: {where}")


def failed(id: int | str | None, ex: RpcError) -> JSONResponse:
    """The response to a call that is answered with an error."""
    return JSONResponse(
        {
            "jsonrpc": "2.0",
            "id": id,
            "error": {"code": ex.code, "message": ex.message},
        }
    )


def answered(id: int | str | None, result: BaseModel) -> Response:
    """The response to a call that is answered with a result."""
    # a call without an id is a notification, which is not answered
    if id is None:
        return Response(status_code=204)
    return JSONResponse(
        {
            "jsonrpc": "2.0",
            "id": id,
            "result": to_jsonable_python(result, exclude_none=True),
        }
    )
