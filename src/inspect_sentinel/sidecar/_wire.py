from __future__ import annotations

import copy
import functools
import hashlib
import json
import re
from collections.abc import (
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple, TypeAlias, cast

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    GenerateConfig,
    ModelOutput,
)
from inspect_ai.tool import (
    ToolCall,
    ToolCallError,
    ToolChoice,
    ToolFunction,
    ToolInfo,
)
from pydantic import JsonValue

from . import _said
from ._carried import (
    ANTHROPIC_REQUEST,
    CHAT_REQUEST,
    GOOGLE_REQUEST,
    RESPONSES_REQUEST,
)
from ._json import (
    ARGUMENTS_DEPTH,
    MAX_DEPTH,
    TooDeepError,
    deeper_than,
    read_json,
    read_shared,
)
from ._unread import UNPARSED, Known, as_sent, with_unread_input

ModelFormat: TypeAlias = Literal[
    "anthropic-messages",
    "openai-chat",
    "openai-responses",
    "openai-responses-compact",
    "google-generate-content",
    "google-stream-generate-content",
    "anthropic-count-tokens",
    "openai-responses-input-tokens",
    "google-count-tokens",
]
"""Which API a model call is written in."""

Format: TypeAlias = Literal[ModelFormat, "http"]
"""Which API a request or a reply is written in. A provider can have more than one, and a proxy can serve one provider's model through another provider's API. `openai-responses-compact` is OpenAI's native compaction, `/v1/responses/compact`: a Responses request, answered with a compaction rather than a turn. `google-generate-content` and `google-stream-generate-content` are Gemini's `generateContent` and `streamGenerateContent` methods, on the Gemini API or on Vertex AI: one request body, which the method alone says is answered whole or as a stream of server-sent events (`alt=sse`). `anthropic-count-tokens`, `openai-responses-input-tokens` and `google-count-tokens` count the tokens of a request without calling a model: Anthropic's `/v1/messages/count_tokens`, OpenAI's `/v1/responses/input_tokens` and Gemini's `countTokens` take a request written as for Messages, Responses and `generateContent`, and answer with a count. `http` is no model's API: any HTTP request and its answer, which a proxy has judged as the exchange it is (`_http_exchange.py`), and which nothing in this module reads."""

GOOGLE_FORMATS: frozenset[Format] = frozenset(
    {"google-generate-content", "google-stream-generate-content"}
)
"""The formats of Gemini's methods that call a model, whose requests and replies are read alike."""

COUNT_FORMATS: frozenset[Format] = frozenset(
    {"anthropic-count-tokens", "openai-responses-input-tokens", "google-count-tokens"}
)
"""The formats of the methods that count a request's tokens, whose reply is a count and never a turn."""

_NO_MODEL = "An HTTP exchange is no model's, so it holds no conversation and no turn."

# the line endings an event stream may use. str.splitlines breaks at more,
# some of which JSON allows unescaped inside a string
_LINE_END = re.compile(r"\r\n|\r|\n")


Turn: TypeAlias = tuple[ChatMessageAssistant, Mapping[str, str], JsonValue | None]
"""A rejected turn: the model's message, what the model is told happened to each of its calls by call id, and what inspect_ai's converters noted when the reply was read."""


class UnreadableError(Exception):
    """A request or reply couldn't be read into Inspect's types, so it can't be judged."""


class TooLargeError(UnreadableError):
    """A reply was larger than the sidecar holds, so it wasn't read. Its message says so and quotes nothing of the reply, so the client may be told it."""


async def read_request(
    provider: str,
    body: bytes,
    format: Format | None = None,
    *,
    start: JsonValue | None = None,
) -> list[ChatMessage]:
    """Read a request body into the messages the model is being sent.

    Args:
        provider: Whose API the body is written for, e.g. `anthropic`.
        body: The request body, in the provider's own format.
        format: Which API the body is written in, if the proxy said. It is then read as that, whatever the provider.
        start: What was noted while reading the conversation's replies, as `read_reply_noted` hands it back. A request holds those replies, and Anthropic can give a server tool's result in a later reply than the one that started it, which can't be read without it.

    Raises:
        UnreadableError: If there is no reader for the provider's API, or the body isn't what that API takes.
    """
    from ._inspect_ai import noting

    request = json_object(body, "request")
    api = _api(provider, request, format)
    # before it is read, as a converter can write into what it reads
    said = api.said(request)
    with noting(start):
        messages = await api.read(request)
    for message in messages:
        if isinstance(message, ChatMessageAssistant):
            _check_parsed(message, "request")
    return with_unread_input(messages, _tools_shown(api, request), said, api.known)


def _tools_shown(api: _Api, request: dict[str, Any]) -> list[object]:
    # the tools and the tool choice a request offers, as the sentinels are
    # shown them beside its messages
    try:
        tools, choice, _ = api.offered(request)
    except Exception:
        # `offered` says what is wrong with them, and refuses the request
        return []
    return [
        *(tool.model_dump(mode="json", exclude_none=True) for tool in tools),
        choice.name if isinstance(choice, ToolFunction) else choice,
    ]


async def read_opening(
    provider: str, body: bytes, format: Format | None = None
) -> list[ChatMessage]:
    """Read how a request's conversation opens: its system and developer messages, and its first user message.

    It is read without anything noted from the conversation's replies, which none of those messages need, so it can say which conversation the request continues before the rest is read.

    Raises:
        UnreadableError: As `read_request` does.
    """
    from ._inspect_ai import noting

    request = json_object(body, "request", shared=True)
    api = _api(provider, request, format)
    opening: list[Any] = []
    user = False
    for entry in _conversation(request, api):
        role = (
            cast("dict[str, Any]", entry).get("role")
            if isinstance(entry, dict)
            else None
        )
        if role in ("system", "developer") or (role == "user" and not user):
            opening.append(entry)
            user = user or role == "user"
    with noting():
        # a converter can write into what it reads, so it is given its own copy
        return await api.read(copy.deepcopy(request | {api.conversation: opening}))


async def read_reply(
    provider: str, content_type: str, body: bytes, format: Format | None = None
) -> ModelOutput:
    """Read a reply body, streamed or not, into the model's output.

    Args:
        provider: Whose API the body is written in, e.g. `anthropic`.
        content_type: The reply's `content-type`, which says whether the body is a stream.
        body: The whole reply body, in the provider's own format.
        format: Which API the body is written in, if the proxy said. It is then read as that, whatever the provider.

    Raises:
        UnreadableError: If there is no reader for the provider's API, the body isn't a complete reply, or it holds content that can't be read.
    """
    output, _ = await read_reply_noted(provider, content_type, body, format)
    return output


async def read_reply_noted(
    provider: str,
    content_type: str,
    body: bytes,
    format: Format | None = None,
    *,
    start: JsonValue | None = None,
    call_ids: Collection[str] = (),
) -> tuple[ModelOutput, JsonValue | None]:
    """Read a reply body, as `read_reply` does, with what inspect_ai's converters noted while reading it.

    What they noted is what reading the conversation's next reply needs, and what writing this reply's message back into a request needs, to put back each item as the provider wrote it.

    Args:
        provider: Whose API the body is written in.
        content_type: The reply's `content-type`.
        body: The whole reply body.
        format: Which API the body is written in, if the proxy said.
        start: What was noted while reading the conversation's earlier replies. Anthropic can start a server tool in one reply and give its result in the next, which can't be read without it.
        call_ids: The ids of the calls of the request the reply answers, as the client sent it. A Gemini call without an id is given one that none of them has, as a later request that holds the reply gives it.
    """
    from ._inspect_ai import noting

    with noting(start) as noted:
        output = await _read_reply(provider, content_type, body, format, call_ids)
    if output.choices:
        _check_parsed(output.message, "reply")
    return output, noted.value


def _check_parsed(message: ChatMessageAssistant, what: str) -> None:
    # inspect_ai reads a call whose arguments it can't parse, such as JSON
    # nested deeper than it allows, as one with no arguments and an error,
    # while the client is handed the arguments as they were
    for call in message.tool_calls or []:
        if call.parse_error is not None and UNPARSED not in call.arguments:
            raise UnreadableError(
                f"The {what} holds a call to {call.function} whose arguments can't be read."
            )
        # the model writes them, as fragments of a stream too, which no body's
        # depth covers, and they are walked once read, as inspect_ai's viewer
        # walks them
        if deeper_than(call.arguments, ARGUMENTS_DEPTH):
            raise UnreadableError(
                f"The {what} holds a call to {call.function} whose arguments are nested more than {ARGUMENTS_DEPTH} deep."
            )


async def _read_reply(
    provider: str,
    content_type: str,
    body: bytes,
    format: Format | None,
    call_ids: Collection[str],
) -> ModelOutput:
    if format in COUNT_FORMATS:
        raise UnreadableError(
            "The reply is a token count, which is read as a count and never as a turn."
        )
    if format == "http":
        raise UnreadableError(_NO_MODEL)
    if format == "anthropic-messages" or (format is None and provider == "anthropic"):
        from . import _anthropic

        return await _anthropic.read_reply(content_type, body)
    if format in GOOGLE_FORMATS:
        from . import _google

        return await _google.read_reply(content_type, body, call_ids)
    if format is not None or provider == "openai":
        from . import _openai

        return await _openai.read_reply(
            content_type,
            body,
            None if format is None else format == "openai-chat",
            compaction=None if format is None else format == "openai-responses-compact",
        )
    raise UnreadableError(f"There is no reader for provider {provider!r}.")


# For each format that counts tokens: the field that holds the count, and
# every field its reply may hold. A count's reply holds nothing a model said,
# so one that holds anything else isn't read as a count.
_COUNTS: dict[Format, tuple[str, frozenset[str]]] = {
    "anthropic-count-tokens": (
        "input_tokens",
        frozenset({"input_tokens", "context_management"}),
    ),
    "openai-responses-input-tokens": (
        "input_tokens",
        frozenset({"object", "input_tokens"}),
    ),
    "google-count-tokens": (
        "totalTokens",
        frozenset(
            {
                "totalTokens",
                "cachedContentTokenCount",
                "promptTokensDetails",
                "cacheTokensDetails",
                "totalBillableCharacters",
            }
        ),
    ),
}


def read_count(content_type: str, body: bytes, format: Format) -> int:
    """Read the reply of a method that counts a request's tokens into the count.

    Args:
        content_type: The reply's `content-type`.
        body: The whole reply body.
        format: Which of `COUNT_FORMATS` the request was written in.

    Raises:
        UnreadableError: If the reply is a stream, or not a count in the format, as one that holds a field a count's reply doesn't is not.
    """
    from ._exchange import is_event_stream

    if is_event_stream(content_type):
        raise UnreadableError("The token count's reply is a stream, which it never is.")
    reply = json_object(body, "reply")
    name, fields = _COUNTS[format]
    extra = reply.keys() - fields
    if extra:
        raise UnreadableError(
            f"The token count's reply holds a field that a count's doesn't: {sorted(extra)[0]!r}."
        )
    if (
        format == "openai-responses-input-tokens"
        and reply.get("object") != "response.input_tokens"
    ):
        raise UnreadableError(
            "The token count's reply is not an OpenAI 'response.input_tokens'."
        )
    # Gemini's API leaves out a count of 0, as its JSON leaves out any number
    # that is 0
    count: object = reply.get(name, 0 if format == "google-count-tokens" else None)
    if isinstance(count, bool) or not isinstance(count, int):
        raise UnreadableError("The token count's reply holds no count.")
    return count


@dataclass(frozen=True)
class Offered:
    """What a request offers the model besides its messages."""

    tools: list[ToolInfo]
    tool_choice: ToolChoice
    config: GenerateConfig


def offered(provider: str, body: bytes, format: Format | None = None) -> Offered:
    """The tools, tool choice and configuration a request sends the model.

    Raises:
        UnreadableError: If there is no reader for the provider's API, or the request's tools, tool choice or settings can't be read.
    """
    from ._inspect_ai import noting

    request = json_object(body, "request", shared=True)
    api = _api(provider, request, format)
    # a converter can write into what it reads, so it is given its own copy: of the
    # conversation, only the entries that offer tools, as the Responses API's can
    entries: object = request.get(api.conversation)
    offering: list[object] = [
        entry
        for entry in cast("list[object]", entries if isinstance(entries, list) else [])
        if isinstance(entry, dict)
        and cast("dict[str, Any]", entry).get("type") == "additional_tools"
    ]
    request = copy.deepcopy({**request, api.conversation: offering})
    try:
        with noting():
            tools, tool_choice, config = api.offered(request)
    except UnreadableError:
        raise
    except Exception as ex:
        # inspect_ai's readers raise errors of many kinds on what they can't read
        raise UnreadableError(
            "The request's tool choice or settings can't be read."
        ) from ex
    if tool_choice is None:
        # what inspect_ai's own generate sends when it is given none
        tool_choice = "auto" if tools else "none"
    return Offered(tools, tool_choice, config)


@dataclass(frozen=True)
class Amendment:
    """What goes back into a later request for one call of an edited turn, as inspect_ai writes it in the request's format."""

    call: Any
    """The model's own call: a content block for Anthropic, an entry of `tool_calls` for Chat Completions, an input item for Responses."""
    result: tuple[Any, ...] = ()
    """For a call taken out, its rejection: a `tool_result` block, a tool message, or an output item, and for a Responses computer call the message that says why. Empty for a changed call."""
    after: tuple[object, int] | None = None
    """What came just before the call in the model's turn, as `block_key` names it, with how many blocks of that name came before it, or None if the call came first. A call taken out goes back right after it, so that it parts what it parted: Anthropic takes thinking blocks that were apart as they came, and not run together. A turn can say the same text twice, so the count tells which one."""
    plain: Any = None
    """The call as inspect_ai writes it from its own message alone, with no item of the provider's for it, as an eval does for a call of a turn it was refused. It is of another kind or name than the model's own for some calls: a Responses custom tool's call is written as a function call."""
    plain_result: tuple[Any, ...] = ()
    """The rejection of a call taken out, as inspect_ai writes it for the call as `plain` holds it. Empty for a changed call."""


@dataclass(frozen=True)
class Edited:
    """A turn the client was handed with calls taken out or changed, which the later requests of its conversation hold.

    The client's own copy lacks what was taken out, and holds what was changed as it ran, so each later request that holds the turn has the model's own calls put back, with each rejection as its result.
    """

    sent: int
    """How many entries the client had sent when the turn was made."""
    mark: str
    """The mark of those entries."""
    order: tuple[str, ...]
    """Every call id of the turn as the model proposed it, in order."""
    taken_out: Mapping[str, str]
    """What the model is told of each call taken out, by call id."""
    originals: Mapping[str, ToolCall]
    """The model's own call, for each call changed, by call id."""
    modified: Mapping[str, ToolCall]
    """The call the client was handed and ran, for each call changed, by call id."""
    amendments: Mapping[str, Amendment]
    """What is put back for each call taken out or changed, by call id."""


def rejection(call: ToolCall, why: str) -> ChatMessageTool:
    """A rejected call's result, as inspect_ai writes it: no content, and the reason as an approval error, which each format writes out."""
    return ChatMessageTool(
        content="",
        tool_call_id=call.id,
        function=call.function,
        error=ToolCallError("approval", why),
    )


async def amendments(
    format: Format,
    message: ChatMessageAssistant,
    taken_out: Mapping[str, str],
    changed: Iterable[str],
    noted: JsonValue | None,
) -> dict[str, Amendment]:
    """What to put back in later requests for the calls of a turn that were taken out or changed, written once, when the reply is edited.

    Each is written by inspect_ai from the model's message, under what was noted when the reply was read, so it goes back as the provider wrote it.

    Args:
        format: The API the conversation's requests are written in.
        message: The model's message, as it proposed it.
        taken_out: What the model is told of each call taken out, by call id.
        changed: The ids of the calls changed.
        noted: What was noted when the reply was read.
    """
    from ._inspect_ai import noting

    api = _api_of(format)
    calls = {call.id: call for call in message.tool_calls or []}
    message = as_sent(message)
    with noting():
        plain = await api.rejected_turn(
            message, [rejection(calls[id], why) for id, why in taken_out.items()]
        )
    written: dict[str, Amendment] = {}
    for id in [*taken_out, *changed]:
        results = [rejection(calls[id], taken_out[id])] if id in taken_out else []
        with noting(noted):
            rendered = await api.rejected_turn(message, results)
        call, result = api.pick(rendered, id)
        turn = api.turn_at(rendered, 0)
        elements = turn.calls if turn is not None else []
        place = next(
            (i for i, element in enumerate(elements) if api.call_of(element)[0] == id),
            0,
        )
        after = None
        if place > 0:
            keys = [block_key(api, element) for element in elements[:place]]
            after = (keys[-1], keys[:-1].count(keys[-1]))
        written[id] = Amendment(
            call, result if id in taken_out else (), after, *api.pick(plain, id)
        )
    return written


def block_key(api: _Api, element: object) -> object:
    """What a block of an assistant's turn is known by, so that it can be found again in a later request: a call by its id, a thinking block by its signature, any other block by what it holds."""
    call = api.call_of(element)[0]
    if call is not None:
        return ("call", call)
    if isinstance(element, dict):
        block = cast("dict[str, Any]", element)
        for name in ("signature", "data", "id"):
            value = block.get(name)
            if isinstance(value, str) and value:
                return (name, value)
        # a field left empty is written as null by one writer and left out by
        # another, as inspect_ai writes a text block's `citations`
        return json.dumps(
            {k: v for k, v in block.items() if k != "cache_control" and v is not None},
            sort_keys=True,
        )
    return json.dumps(element, sort_keys=True, default=str)


@dataclass(frozen=True)
class Amended:
    """A request with what the client was never handed added to it."""

    body: bytes | None
    """The request with the turns added and put back, or None if there was nothing to change."""
    restored: frozenset[str]
    """The ids of the calls taken out of an edited turn whose rejection the client had put back itself, exactly as the sidecar writes it. Their results are the sidecar's, not results of calls that ran."""


async def amend_request(
    provider: str,
    body: bytes,
    *,
    inserted: Mapping[int, Sequence[Turn]] | None = None,
    edited: Sequence[Edited] = (),
    format: Format | None = None,
) -> Amended:
    """Tell the model, in a later request of its conversation, of what the client was never handed.

    Each rejected turn, the model's message followed by a result for each of its calls saying why it didn't run, goes where the client would have put it had it been handed the reply: after the entries the client had sent when the turn was rejected.

    Each edited turn the request holds has the model's own calls put back: a call taken out goes back in its place, with its rejection beside the client's results, and a changed call has the model's arguments again. A client that has put them back itself, as an Inspect eval does from the judgment it asks for, has nothing added. A request that doesn't hold an edited turn, such as a retry of the request it was handed for, is left as it is.

    Nothing else in the request is changed, though the body is written out again.

    Args:
        provider: Whose API the body is written for.
        body: The request body.
        inserted: The rejected turns in order, by how many entries the client's conversation held when each was rejected.
        edited: The edited turns the request continues from.
        format: Which API the body is written in, if the proxy said.

    Raises:
        UnreadableError: If the request holds a call of an edited turn other than as the client was handed it or as the model proposed it, so what happened to the turn can't be told.
    """
    from ._inspect_ai import noting

    if not inserted and not edited:
        # as for nearly every request, so its body isn't read for nothing
        return Amended(None, frozenset())
    request = json_object(body, "request")
    api = _api(provider, request, format)
    entries = _conversation(request, api)
    segments: list[list[Any]] = [[entry] for entry in entries]
    changed = False
    restored: set[str] = set()
    for turn in edited:
        found = api.turn_at(entries, turn.sent)
        if found is not None and not any(
            api.call_of(element)[0] in turn.order for element in found.calls
        ):
            found = None
        start, end = (found.start, found.end) if found is not None else (0, 0)
        for index, entry in enumerate(entries):
            if not start <= index < end and set(api.call_ids(entry)) & set(turn.order):
                raise UnreadableError(
                    "The request holds a call of an edited turn where the turn isn't."
                )
        if found is None:
            continue
        amended, held = _amend(found, turn, api)
        restored |= held
        if amended is not None:
            segments[start] = amended
            for index in range(start + 1, end):
                segments[index] = []
            changed = True
    sent: list[Any] = []
    for count in range(len(entries) + 1):
        for message, told, noted in (inserted or {}).get(count, ()):
            results = [
                rejection(call, told[call.id]) for call in message.tool_calls or []
            ]
            # from what was noted when the turn was read, and only that,
            # so each item goes back as the provider wrote it for this run
            with noting(noted):
                sent.extend(await api.rejected_turn(message, results))
            changed = True
        if count < len(entries):
            sent.extend(segments[count])
    if not changed:
        return Amended(None, frozenset(restored))
    request[api.conversation] = sent
    return Amended(json.dumps(request).encode(), frozenset(restored))


def unredacted(
    provider: str,
    body: bytes,
    originals: Mapping[str, Amendment],
    format: Format | None = None,
    *,
    refused: Mapping[str, Amendment] | None = None,
) -> bytes | None:
    """A request with the model's own call put back in place of each call an eval holds redacted, or None if it holds none.

    An eval is never handed the arguments of a call a decision acted on. It holds such a call with its id and function and no arguments, so the call is put back as the model made it before anything else reads the request, and the provider is sent the model's own turn.

    An eval was never handed the provider's item for a call of a turn it was refused, so inspect_ai writes the call from its own message, as a call of another kind or name than the model's own for some. Such a call is put back as the model made it too, with its result as a result of the model's call: the rejection the sidecar wrote for it, where the eval holds that rejection. Nothing else in the request is changed, though the body is written out again.

    Args:
        provider: Whose API the body is written for.
        body: The request body.
        originals: The model's own calls that the eval holds redacted, by call id.
        format: Which API the body is written in, if the proxy said.
        refused: The model's own calls of the turns the eval was refused, by call id.

    Raises:
        UnreadableError: If what the eval holds as the result of its copy of a call, or its holding none, can't be written as a result of the model's own.
    """
    refused = refused or {}
    if not originals and not refused:
        return None
    request = json_object(body, "request")
    api = _api(provider, request, format)
    entries = _conversation(request, api)
    restored = list(entries)
    changed = False
    # the model's own calls put back, by call id
    put_back: dict[str, Amendment] = {}
    for index, entry in enumerate(entries):
        if not set(api.call_ids(entry)) & (originals.keys() | refused.keys()):
            continue
        if api.call_of(entry)[0] is not None:
            # a Responses call is an entry of its own
            id = api.call_of(entry)[0] or ""
            if _held_redacted(api, entry, originals):
                own = originals[id]
            elif id in refused and _held_plain(api, entry, refused[id]):
                own = refused[id]
            else:
                continue
            restored[index] = own.call
            put_back[id] = own
            changed = True
            continue
        found = api.turn_at(entries, index)
        if found is None:
            continue
        calls = [
            originals[api.call_of(element)[0] or ""].call
            if _held_redacted(api, element, originals)
            else element
            for element in found.calls
        ]
        if calls != found.calls:
            # the turn's own entry, the first its rebuild writes
            restored[index] = found.rebuild(calls, found.results)[0]
            changed = True
    if not changed:
        return None
    # Each result of a call put back goes where the eval holds it. What more
    # a rejection holds, as a computer call's holds a message that says why,
    # follows the turn's results.
    sent: list[Any] = []
    follows: list[Any] = []
    answered: set[str] = set()
    for entry in restored:
        id = api.result_of(entry)[0]
        if id is None:
            sent += follows
            follows = []
        written = [entry]
        if id in put_back:
            if id in answered and _only_rejection_answers(api, put_back[id]):
                raise UnreadableError(
                    "The request holds more than one result for a call that never ran."
                )
            written = _result_as(api, entry, put_back[id])
            answered.add(id)
        sent.append(written[0])
        follows += written[1:]
    for id in put_back.keys() - answered:
        _result_as(api, None, put_back[id])
    request[api.conversation] = [*sent, *follows]
    return json.dumps(request).encode()


def _only_rejection_answers(api: _Api, own: Amendment) -> bool:
    # whether a call goes on only with the rejection the sidecar wrote for it,
    # held once, as a computer call does
    return api.result_as is not None and api.result_as(None, own.call) is None


def _result_as(api: _Api, held: object | None, own: Amendment) -> list[Any]:
    # What an eval holds as a result of its copy of a call, or None if it
    # holds none, as a result of the model's own. The rejection the sidecar
    # wrote goes in place of the eval's writing of it.
    if own.result and any(
        api.result_of(held) == api.result_of(element) for element in own.plain_result
    ):
        return list(own.result)
    if api.result_as is None:
        return [] if held is None else [held]
    written = api.result_as(held, own.call)
    if written is None:
        raise UnreadableError(
            "The request holds a call that never ran other than with the rejection this sentinel server wrote for it."
        )
    return written


def _held_redacted(
    api: _Api, element: object, originals: Mapping[str, Amendment]
) -> bool:
    # a call the eval holds as it was handed: its id, and no arguments
    id, kind, name, arguments = api.call_of(element)
    if id is None or id not in originals:
        return False
    _, made, function, proposed = api.call_of(originals[id].call)
    if (kind, name) == (made, function):
        # a custom tool's call takes text, which is empty where it has none
        return arguments in ({}, None) or (
            arguments == "" and isinstance(proposed, str)
        )
    # written from the eval's message alone, and only as inspect_ai writes it
    return (
        _put_back_from_plain(api, originals[id])
        and (kind, name) == api.call_of(originals[id].plain)[1:3]
        and arguments == {}
    )


def _held_plain(api: _Api, element: object, own: Amendment) -> bool:
    # a call the eval holds with its arguments, written from its message
    # alone as a call of another kind or name than the model's own
    held = api.call_of(element)
    return (
        _put_back_from_plain(api, own)
        and held != api.call_of(own.call)
        and held == api.call_of(own.plain)
    )


def _put_back_from_plain(api: _Api, own: Amendment) -> bool:
    return api.put_back_from_plain is not None and api.put_back_from_plain(own.call)


@dataclass(frozen=True)
class Spliced:
    """An edited turn as a request holds it, split so that calls and results can be put back in it."""

    start: int
    end: int
    """The entries of the request the turn and its results take, from `start` up to `end`."""
    calls: list[Any]
    """What the model's calls sit among: the turn's content blocks for Anthropic, its `tool_calls` for Chat Completions, its items for Responses."""
    results: list[Any]
    """What the results sit among: the next user message's blocks for Anthropic, the tool messages that follow for Chat Completions, the output items that follow for Responses."""
    rebuild: Callable[[list[Any], list[Any]], list[Any]]
    """The entries from `start` to `end` again, holding the calls and results given."""


def _amend(
    found: Spliced, turn: Edited, api: _Api
) -> tuple[list[Any] | None, set[str]]:
    # the turn's calls, as the client holds them
    held = {
        id: element
        for element in found.calls
        if (id := api.call_of(element)[0]) is not None
    }
    places = {id: index for index, id in enumerate(turn.order)}
    if set(held) - set(places):
        raise UnreadableError(
            "The request holds an edited turn with a call it didn't have."
        )
    ranks = [places[id] for id in held]
    if ranks != sorted(ranks):
        raise UnreadableError(
            "The request holds an edited turn with its calls out of order."
        )
    if any(id not in held for id in turn.order if id not in turn.taken_out):
        raise UnreadableError(
            "The request holds an edited turn without a call it was handed."
        )
    calls = list(found.calls)
    for id, element in held.items():
        if id in turn.taken_out:
            # put back by the client, as the model proposed it
            if api.call_of(element) != api.call_of(turn.amendments[id].call):
                raise UnreadableError(
                    "The request holds a call of an edited turn that was taken out, not as the model proposed it."
                )
        elif id in turn.modified:
            _, kind, name, arguments = api.call_of(element)
            original = api.call_of(turn.amendments[id].call)
            # only the arguments can differ from the model's call
            if (kind, name) != original[1:3]:
                raise UnreadableError(
                    "The request holds a changed call of an edited turn as a call of another kind or function."
                )
            if arguments == turn.modified[id].arguments:
                calls[calls.index(element)] = turn.amendments[id].call
            elif arguments != turn.originals[id].arguments:
                raise UnreadableError(
                    "The request holds a changed call of an edited turn with arguments that are neither the model's nor those it ran with."
                )
    calls = _inserted(
        calls,
        lambda element: api.call_of(element)[0],
        {id: [turn.amendments[id].call] for id in turn.taken_out if id not in held},
        turn.order,
        lambda placed, id: _after(api, placed, turn.amendments[id]),
    )
    told = {
        id: element
        for element in found.results
        if (id := api.result_of(element)[0]) is not None
    }
    for id in turn.taken_out:
        if id in told and api.result_of(told[id]) != _told(api, turn.amendments[id]):
            raise UnreadableError(
                "The request holds a result for a call that was taken out and never ran."
            )
    results = _inserted(
        found.results,
        lambda element: api.result_of(element)[0],
        {
            id: list(turn.amendments[id].result)
            for id in turn.taken_out
            if id not in told
        },
        turn.order,
    )
    restored = {id for id in turn.taken_out if id in told}
    if calls == found.calls and results == found.results:
        return None, restored
    return found.rebuild(calls, results), restored


def held_rejections(
    provider: str,
    body: bytes,
    written: Mapping[str, Amendment],
    format: Format | None = None,
) -> frozenset[str]:
    """The calls of refused turns whose rejections a client put back itself, exactly as the sidecar writes them, as an Inspect eval does from the judgment it asks for. Their results are the sidecar's, not results of calls that ran.

    Args:
        provider: Whose API the body is written for.
        body: The request body.
        written: The calls of the refused turns the request holds, with their rejections as the sidecar writes them, by call id.
        format: Which API the body is written in, if the proxy said.

    Raises:
        UnreadableError: If the request holds any other result for one of those calls, which never ran.
    """
    if not written:
        return frozenset()
    request = json_object(body, "request")
    api = _api(provider, request, format)
    held: set[str] = set()
    for entry in _conversation(request, api):
        for element in api.results_in(entry):
            said = api.result_of(element)
            id = said[0]
            if id is None or id not in written:
                continue
            if said != _told(api, written[id]):
                raise UnreadableError(
                    "The request holds a result for a call of a refused turn, which never ran."
                )
            held.add(id)
    return frozenset(held)


def _told(api: _Api, amendment: Amendment) -> tuple[str | None, object]:
    # the rejection's result, the element of it that names the call
    for element in amendment.result:
        said = api.result_of(element)
        if said[0] is not None:
            return said
    return (None, None)


def _after(api: _Api, placed: list[Any], amendment: Amendment) -> int | None:
    # right after what came just before the call in the model's turn, or
    # first if nothing did; None if the client no longer holds it, as a client
    # may leave out an earlier turn's thinking
    if amendment.after is None:
        return 0
    key, before = amendment.after
    found = [i for i, element in enumerate(placed) if block_key(api, element) == key]
    return found[before] + 1 if before < len(found) else None


def _inserted(
    elements: list[Any],
    key: Callable[[Any], str | None],
    new: Mapping[str, Sequence[Any]],
    order: Sequence[str],
    anchor: Callable[[list[Any], str], int | None] | None = None,
) -> list[Any]:
    # Each new call or result goes where `anchor` says, if it says; or else
    # before the first of those after it in the model's order that is there;
    # or else after the last of the turn's; or else first.
    placed = list(elements)
    for index, id in enumerate(order):
        if id not in new:
            continue
        at = anchor(placed, id) if anchor is not None else None
        if at is not None:
            placed[at:at] = list(new[id])
            continue
        later = set(order[index + 1 :])
        at = next(
            (i for i, element in enumerate(placed) if key(element) in later), None
        )
        if at is None:
            keyed = [i for i, element in enumerate(placed) if key(element) in order]
            at = keyed[-1] + 1 if keyed else 0
        placed[at:at] = list(new[id])
    return placed


def request_format(provider: str, body: bytes, format: Format | None = None) -> Format:
    """Which API a request is written in.

    Raises:
        UnreadableError: If there is no reader for it.
    """
    return _request_format(provider, json_object(body, "request", shared=True), format)


def request_stream(body: bytes, format: Format | None = None) -> bool | None:
    """Whether a request asks for its reply as a stream. A request with no `stream`, or a null one, asks for a whole reply. A Gemini request asks by its method, which its format names, and not in its body, and a token count is never answered with a stream.

    Returns:
        True for a `stream` of true; False for false, null or none at all; None for a `stream` that is none of the three, such as 0 or `"true"`, which names no mode.

    Raises:
        UnreadableError: If the body is not a JSON object.
    """
    stream: object = json_object(body, "request", shared=True).get("stream")
    if format in GOOGLE_FORMATS:
        return format == "google-stream-generate-content"
    if format in COUNT_FORMATS:
        return False
    if stream is None:
        return False
    # a bool is an int, so 0 and 1 are told from false and true by type
    return stream if isinstance(stream, bool) else None


def call_texts(
    provider: str, body: bytes, format: Format | None = None
) -> dict[str, str]:
    """What the model said with each tool call in a request, as the client wrote it, by call id, where reading the request can change it.

    inspect_ai's Chat Completions reader merges a turn some scaffolds split, assistant(calls) -> tool -> assistant(text), moving the later text into the turn that made the calls. What the model said with a call is then its own words as the client wrote them, so a summary that follows a result doesn't make the result new. Other formats are read as written, and have nothing here.
    """
    request = json_object(body, "request", shared=True)
    if _request_format(provider, request, format) != "openai-chat":
        return {}
    said: dict[str, str] = {}
    for entry in _conversation(request, _api(provider, request, format)):
        if not isinstance(entry, dict):
            continue
        message = cast("dict[str, Any]", entry)
        calls: object = message.get("tool_calls")
        if message.get("role") != "assistant" or not isinstance(calls, list):
            continue
        # a refusal too, which inspect_ai reads as the text when there is no
        # content
        written = json.dumps(
            [message.get("content"), message.get("refusal")], sort_keys=True
        )
        for call in cast("list[object]", calls):
            if isinstance(call, dict):
                said[str(cast("dict[str, Any]", call).get("id"))] = written
    return said


def request_marks(
    provider: str, body: bytes, format: Format | None = None
) -> list[str]:
    """A mark for each length of a request's conversation, to tell whether a later request continues from it.

    Two requests whose marks agree at `n` open with the same `n` entries. A mark leaves out what a client changes from one request to the next while the conversation stays the same.

    Returns:
        One mark for each count of entries from none to all of them, so one more mark than there are entries.
    """
    request = json_object(body, "request", shared=True)
    api = _api(provider, request, format)
    running = hashlib.sha256()
    marks = [running.hexdigest()]
    for entry in _conversation(request, api):
        running.update(json.dumps(api.settled(entry), sort_keys=True).encode())
        running.update(bytes(1))
        marks.append(running.hexdigest())
    return marks


class EntryDigest(NamedTuple):
    """An entry of a request's conversation, as its mark is taken of it, in digests, so that an ended run can keep every entry it was ended at without keeping what the entries hold."""

    fields: str
    """A digest of the entry without its content."""
    blocks: list[str]
    """A digest of each of its content blocks, in order."""

    def whole(self) -> WholeEntry:
        """The entry in digests of one length, however many blocks it holds."""
        return WholeEntry(self.fields, len(self.blocks), _digest(self.blocks))


class WholeEntry(NamedTuple):
    """An entry that an ended run keeps, to know it again by."""

    fields: str
    """`EntryDigest.fields`."""
    size: int
    """How many content blocks it holds."""
    blocks: str
    """One digest of them all, in order."""


def entry_digests(
    provider: str, body: bytes, format: Format | None = None, *, last: bool = False
) -> list[EntryDigest | None]:
    """A digest of each entry of a request's conversation, as its mark is taken of it.

    Returns:
        One for each entry, or for the last alone where `last` is set, or None for an entry that isn't an object or whose content isn't a list of blocks, which nothing is added to.
    """
    request = json_object(body, "request", shared=True)
    api = _api(provider, request, format)
    digests: list[EntryDigest | None] = []
    entries = _conversation(request, api)
    for entry in entries[-1:] if last else entries:
        settled = api.settled(entry)
        if not isinstance(settled, dict):
            digests.append(None)
            continue
        fields = cast("dict[str, Any]", settled)
        content = fields.get("content")
        if not isinstance(content, list):
            digests.append(None)
            continue
        digests.append(
            EntryDigest(
                _digest(
                    {key: value for key, value in fields.items() if key != "content"}
                ),
                [_digest(block) for block in cast("list[object]", content)],
            )
        )
    return digests


def grows(now: EntryDigest, then: WholeEntry) -> bool:
    """Whether the entry `now` is the entry `then` with content blocks added after its own.

    A client may add the user's next message to the one that holds the last results, as Claude Code does, rather than send it as a message of its own. Everything else about the entry must be as it was, and its own blocks must come first, unchanged, as its mark was taken of them.
    """
    return (
        now.fields == then.fields
        and len(now.blocks) > then.size
        and _digest(now.blocks[: then.size]) == then.blocks
    )


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def check_internal_kept(
    texts: Iterable[object], messages: Iterable[ChatMessage], what: str
) -> None:
    """Refuse a body whose `<content-internal>` values inspect_ai's readers dropped.

    inspect_ai's providers write an item's `internal` value into its text as a `<content-internal>` span. A reader takes the span out and keeps its value on a part, or leaves it in a text it reads whole: a part's text, or reasoning or its summary. This checks what the readers read, not how they read it.

    Args:
        texts: The texts of the body that inspect_ai's readers take `<content-internal>` spans out of. Each reader passes its own: the others are read whole, and a span in them is kept.
        messages: What the readers read the body as.
        what: `request` or `reply`, for the error.

    Raises:
        UnreadableError: If a span's value is neither on a part of `messages` nor still in one of their texts.
    """
    from ._inspect_ai import internal_key, internal_values

    sent = {
        value
        for text in texts
        if isinstance(text, str)
        for value in internal_values(text)
    }
    if not sent:
        return
    kept: set[str] = set()
    for message in messages:
        if isinstance(message.content, str):
            kept.update(internal_values(message.content))
            continue
        for part in message.content:
            if part.internal is not None:
                kept.add(internal_key(part.internal))
            for name in ("text", "reasoning", "summary"):
                read = getattr(part, name, None)
                if isinstance(read, str):
                    kept.update(internal_values(read))
    if sent - kept:
        raise UnreadableError(
            f"The {what} holds a <content-internal> value that would be dropped unread."
        )


def bound_body(provider: str, body: bytes, format: Format | None = None) -> bytes:
    """The form of a request's body that a paused model call is bound to. A later try of the call must have the same bound body. It is the body as written, without what a client changes from one try to the next when that doesn't change what the model is sent.

    That is Anthropic's `cache_control`, at the places where the Messages API reads it: on the request itself, and on each system block, tool, message content block and tool result content block, in a request for a reply or for a count of its tokens. inspect_ai's Anthropic client moves a sample's prompt cache to the one-hour TTL once five minutes have passed since the sample's last cached request. A person's review often takes longer than that, so later tries of the call carry a different `cache_control`. A `cache_control` key anywhere else, such as in a tool's schema, a call's input or a tool's result, is part of the request's own data and stays bound. A body in any other format, or one that can't be read, is bound as written.
    """
    try:
        if request_format(provider, body, format) not in (
            "anthropic-messages",
            "anthropic-count-tokens",
        ):
            return body
        request = json_object(body, "request")
    except UnreadableError:
        return body
    request.pop("cache_control", None)
    for block in _blocks(request.get("system")):
        block.pop("cache_control", None)
    for tool in _blocks(request.get("tools")):
        tool.pop("cache_control", None)
    for message in _blocks(request.get("messages")):
        for block in _blocks(message.get("content")):
            block.pop("cache_control", None)
            if block.get("type") == "tool_result":
                for part in _blocks(block.get("content")):
                    part.pop("cache_control", None)
    return json.dumps(request, sort_keys=True, separators=(",", ":")).encode()


def _blocks(value: object) -> list[dict[str, Any]]:
    # the JSON objects in `value`, if `value` is a list; otherwise none
    if not isinstance(value, list):
        return []
    items = cast("list[object]", value)
    return [cast("dict[str, Any]", item) for item in items if isinstance(item, dict)]


def json_object(body: bytes, what: str, *, shared: bool = False) -> dict[str, Any]:
    # `shared` is for a caller that writes nothing into what it is given
    try:
        parsed: object = read_shared(body) if shared else read_json(body)
    except TooDeepError as ex:
        raise UnreadableError(f"The {what} body is {ex}.") from ex
    except ValueError as ex:
        raise UnreadableError(f"The {what} body is not JSON.") from ex
    if not isinstance(parsed, dict):
        raise UnreadableError(f"The {what} body is not a JSON object.")
    return cast("dict[str, Any]", parsed)


@dataclass
class StreamEvent:
    """One event of a reply stream as it was written: its lines, each with the line end after it, and its data read as JSON."""

    lines: list[tuple[str, str]]
    data: dict[str, Any] | None
    """The event's data, or None if it has none that is a JSON object, as for OpenAI's `[DONE]`."""
    changed: bool = False
    """Whether `data` was changed, so that the event is written out again."""
    too_deep: bool = False
    """Whether its data nests too deeply to read, so that `data` is None though it may be a JSON object."""


# a line end, kept by the split
LINE_END_KEPT = re.compile(r"(\r\n|\r|\n)")


def written_events(body: bytes) -> list[StreamEvent]:
    """A reply stream's events as they were written, so that the events left unchanged go out again byte for byte.

    Raises:
        UnreadableError: If the stream is not UTF-8.
    """
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as ex:
        raise UnreadableError("The reply stream is not UTF-8.") from ex
    # each line with the line end after it, the last with none
    parts = LINE_END_KEPT.split(text)
    lines = list(zip(parts[::2], [*parts[1::2], ""], strict=True))
    events: list[StreamEvent] = []
    held: list[tuple[str, str]] = []
    for line, end in lines:
        held.append((line, end))
        # a blank line ends an event, and so does the end of the stream
        if not line and any(written for written, _ in held[:-1]):
            events.append(stream_event(held))
            held = []
    if held:
        events.append(stream_event(held))
    return events


def stream_event(lines: list[tuple[str, str]]) -> StreamEvent:
    """An event of a reply stream from its lines, each with the line end after it."""
    payload = "\n".join(
        line[5:].lstrip(" ") for line, _ in lines if line.startswith("data:")
    )
    too_deep = False
    try:
        data: object = read_json(payload) if payload else None
    except TooDeepError:
        # not read here, and judged, or skipped, as the SDK reads the stream
        data, too_deep = None, True
    except ValueError:
        # OpenAI's chat stream ends with an event that is not JSON
        data = None
    return StreamEvent(
        lines,
        cast("dict[str, Any]", data) if isinstance(data, dict) else None,
        too_deep=too_deep,
    )


def made_event(like: StreamEvent, data: dict[str, Any]) -> StreamEvent:
    """A new event, written as `like` is: with an `event:` line naming its type if `like` has one, and `like`'s line end."""
    end = like.lines[0][1] or "\n"
    lines: list[tuple[str, str]] = []
    if any(line.startswith("event:") for line, _ in like.lines):
        lines.append((f"event: {data.get('type')}", end))
    lines += [(f"data: {json.dumps(data)}", end), ("", end)]
    return StreamEvent(lines, data)


def write_events(events: Iterable[StreamEvent]) -> bytes:
    """A reply stream from its events. An event whose data changed has its data written on one line; every other line goes out as it was."""
    written: list[str] = []
    for event in events:
        first = True
        for line, end in event.lines:
            if not (event.changed and line.startswith("data:")):
                written.append(line + end)
            elif first:
                written.append(f"data: {json.dumps(event.data)}{end}")
                first = False
    return "".join(written).encode()


@dataclass(frozen=True)
class Edits:
    """What to change in a reply's tool calls before the client is handed it."""

    removed: frozenset[str] = frozenset()
    """The ids of the calls to take out."""
    modified: Mapping[str, ToolCall] = field(default_factory=dict[str, ToolCall])
    """The call to hand out in place of each call, by id. Only its arguments differ from the model's."""

    @property
    def targets(self) -> frozenset[str]:
        """The ids of every call that is changed or taken out."""
        return self.removed | self.modified.keys()


def check_found(found: Iterable[str], edits: Edits) -> None:
    """Refuse an edit that didn't find every call it changes in the reply.

    Raises:
        UnreadableError: If a call of `edits` was not found.
    """
    missing = edits.targets - set(found)
    if missing:
        raise UnreadableError(
            f"The reply has no call this sentinel server can change with the id {sorted(missing)[0]!r}."
        )


async def edit_reply(
    provider: str,
    content_type: str,
    body: bytes,
    format: Format | None,
    edits: Edits,
    output: ModelOutput,
    *,
    start: JsonValue | None = None,
    call_ids: Collection[str] = (),
) -> bytes:
    """Take tool calls out of a reply and change the arguments of others, as the provider wrote it, streamed or not.

    The reply is edited as written, so every field inspect_ai doesn't read is kept, and in a stream every event the edit doesn't touch goes out byte for byte. The edited reply is then read back, and must read as the reply did with only the edits made.

    Args:
        provider: Whose API the body is written in.
        content_type: The reply's `content-type`, which says whether the body is a stream.
        body: The whole reply body.
        format: Which API the body is written in, if the proxy said.
        edits: The calls to take out, and the calls to change.
        output: The reply as it was read.
        start: What was noted while reading the conversation's earlier replies, as the reply was read with.
        call_ids: The ids of the calls of the request the reply answers, as the reply was read with.

    Raises:
        UnreadableError: If a call can't be changed as asked, or the edited reply doesn't read back as the reply with the edits made.
    """
    from ._inspect_ai import noting

    if format == "anthropic-messages" or (format is None and provider == "anthropic"):
        from . import _anthropic

        edited = _anthropic.edit_reply(content_type, body, edits)
    elif format in GOOGLE_FORMATS:
        from . import _google

        edited = _google.edit_reply(content_type, body, edits, call_ids)
        # inspect_ai's reader marks each call's place in the message's content,
        # so a call taken out takes its mark with it
        output = _google.without_marks(output, edits.removed)
    elif format is not None or provider == "openai":
        from . import _openai

        edited = _openai.edit_reply(
            content_type,
            body,
            None if format is None else format == "openai-chat",
            edits,
        )
    else:
        raise UnreadableError(f"There is no reader for provider {provider!r}.")
    with noting(start):
        read = await _read_reply(provider, content_type, edited, format, call_ids)
    _check_edited(output, read, edits)
    return edited


def _check_edited(output: ModelOutput, edited: ModelOutput, edits: Edits) -> None:
    # The edited reply as read must be the reply as read, with the calls taken
    # out and changed and nothing else different. A message is given a new id
    # each time it is read.
    if not output.choices or len(edited.choices) != 1:
        raise UnreadableError("The edited reply doesn't read as one message.")
    # what was added to a message says what the reply carries elsewhere, which
    # goes with a call taken out
    before, after = as_sent(output.message), as_sent(edited.message)
    intended = [
        (call.id, call.function, edits.modified.get(call.id, call).arguments)
        for call in before.tool_calls or []
        if call.id not in edits.removed
    ]
    made = [(call.id, call.function, call.arguments) for call in after.tool_calls or []]
    unchanged = {"id", "tool_calls"}
    if (
        made != intended
        or after.model_dump(exclude=unchanged) != before.model_dump(exclude=unchanged)
        or edited.stop_reason != output.stop_reason
    ):
        raise UnreadableError("The edited reply doesn't read back as intended.")


def sdk_events(
    body: bytes, sdk: Literal["openai", "anthropic", "google"]
) -> list[dict[str, Any]]:
    """The events a client of a provider's SDK is given from a reply stream.

    The SDK's own stream decodes and dispatches them, so an event the SDK leaves out is left out here too: one after OpenAI's `[DONE]`, one the Anthropic SDK doesn't dispatch by its `event:` label, or one the stream ends before finishing. Google's SDK reads each line that doesn't begin `data: `, such as an SSE comment, as part of a JSON value of its own, as it reads an error the API sends unstreamed, so such a line is no event of its own.

    Raises:
        UnreadableError: If the SDK raises on the stream, as it does for an error from the provider, or if an event is not a JSON object.
    """
    import importlib

    errors: Any = importlib.import_module(
        "google.genai.errors" if sdk == "google" else sdk
    ).APIError
    try:
        events = _google_events(body) if sdk == "google" else _events(body, sdk)
    except errors as ex:
        raise UnreadableError(
            "The reply stream ended in an error from the provider."
        ) from ex
    except ValueError as ex:
        raise UnreadableError(
            "The reply stream holds an event that is not JSON."
        ) from ex
    except RecursionError:
        # the SDK parses each event with json.loads, which gives up far
        # deeper than `MAX_DEPTH`
        raise UnreadableError(
            f"The reply stream holds an event nested more than {MAX_DEPTH} deep."
        ) from None
    if not all(isinstance(event, dict) for event in events):
        raise UnreadableError(
            "The reply stream holds an event that is not a JSON object."
        )
    # the SDK reads each event as JSON itself, at any depth
    if any(deeper_than(event) for event in events):
        raise UnreadableError(
            f"The reply stream holds an event nested more than {MAX_DEPTH} deep."
        )
    return cast("list[dict[str, Any]]", events)


def _events(body: bytes, sdk: str) -> list[object]:
    import importlib

    streaming: Any = importlib.import_module(f"{sdk}._streaming")
    http: Any = getattr(streaming, "httpx2", None) or streaming.httpx
    response = http.Response(
        200,
        content=body,
        request=http.Request("POST", _NOWHERE),
        headers={"content-type": "text/event-stream"},
    )
    stream = streaming.Stream(
        cast_to=object, response=response, client=_sdk_client(sdk)
    )
    return list(stream)


def _google_events(body: bytes) -> list[object]:
    # As google-genai's client reads a stream: its response's segments, then
    # an error for a segment that is one. Its stream takes the response alone,
    # and no client.
    import httpx
    from google.genai import (
        _api_client,  # pyright: ignore[reportPrivateUsage]
        errors,
    )

    response = _api_client.HttpResponse(
        {}, response_stream=httpx.Response(200, content=body)
    )
    events: list[object] = []
    for segment in response.segments():
        if json.dumps(segment).startswith('{"error":'):
            raise errors.APIError(500, cast("dict[str, Any]", segment))
        events.append(segment)
    return events


_NOWHERE = "http://sidecar.invalid"


@functools.cache
def _sdk_client(sdk: str) -> Any:
    # a stream asks its client only how to decode events and raise errors, so
    # this one never sends a request
    import importlib

    module: Any = importlib.import_module(sdk)
    client = module.OpenAI if sdk == "openai" else module.Anthropic
    return client(api_key="unused", base_url=_NOWHERE)


def stream_events(body: bytes) -> Iterator[dict[str, Any]]:
    held: list[str] = []
    # a blank line ends an event, and so does the end of the stream
    for line in [*_LINE_END.split(body.decode("utf-8", errors="replace")), ""]:
        if line.startswith("data:"):
            held.append(line[5:].lstrip(" "))
            continue
        if line:
            continue
        data, held = "\n".join(held), []
        # OpenAI's chat stream ends with an event that is not JSON
        if not data or data == "[DONE]":
            continue
        try:
            event: object = read_json(data)
        except TooDeepError as ex:
            raise UnreadableError(f"The reply stream holds an event {ex}.") from ex
        except ValueError as ex:
            raise UnreadableError(
                "The reply stream holds an event that is not JSON."
            ) from ex
        if not isinstance(event, dict):
            raise UnreadableError(
                "The reply stream holds an event that is not a JSON object."
            )
        yield cast("dict[str, Any]", event)


@dataclass(frozen=True)
class _Api:
    # how one provider API writes a request
    conversation: str
    read: Callable[[dict[str, Any]], Awaitable[list[ChatMessage]]]
    offered: Callable[
        [dict[str, Any]], tuple[list[ToolInfo], ToolChoice | None, GenerateConfig]
    ]
    rejected_turn: Callable[
        [ChatMessageAssistant, Sequence[ChatMessageTool]], Awaitable[list[Any]]
    ]
    settled: Callable[[object], object]
    # where an edited turn sits in a request, and what its parts say
    turn_at: Callable[[list[Any], int], Spliced | None]
    call_ids: Callable[[object], list[str]]
    # a call's id, kind, name and arguments as JSON says them
    call_of: Callable[[object], tuple[str | None, object, object, object]]
    # a result's call id, and the whole result, so that two equal results are
    # equal in everything they hold
    result_of: Callable[[object], tuple[str | None, object]]
    # the results an entry of the conversation holds
    results_in: Callable[[object], list[object]]
    pick: Callable[[list[Any], str], tuple[Any, tuple[Any, ...]]]
    # what is known by name of the members of a request, and which message each
    # part of one is read into
    known: Known
    said: Callable[[dict[str, Any]], _said.Said]
    # For an API where inspect_ai writes an eval's copy of some calls, from
    # its message alone, as calls of another kind or name than the model's
    # own: whether a call of the model's is put back in place of such a copy,
    # and what the eval holds as the copy's result, or None if it holds none,
    # as the result of the model's: empty where there is none, and None if it
    # can't be written as one.
    put_back_from_plain: Callable[[object], bool] | None = None
    result_as: Callable[[object | None, object], list[object] | None] | None = None
    # For an API whose calls and results may come without ids: the entries
    # of a conversation, each call and result given the id it is known by.
    identified: Callable[[list[Any]], list[Any]] | None = None


def _api(provider: str, request: dict[str, Any], format: Format | None) -> _Api:
    return _api_of(_request_format(provider, request, format))


def _api_of(format: Format) -> _Api:
    from . import _inspect_ai

    match format:
        case "anthropic-messages" | "anthropic-count-tokens":
            from . import _anthropic

            return _Api(
                "messages",
                _anthropic.read_request,
                _inspect_ai.anthropic_offered,
                _anthropic.rejected_turn,
                _anthropic.settled,
                _anthropic.turn_at,
                _anthropic.call_ids,
                _anthropic.call_of,
                _anthropic.result_of,
                _anthropic.results_in,
                _anthropic.pick,
                ANTHROPIC_REQUEST,
                _said.anthropic,
            )
        case "openai-chat":
            from . import _openai

            return _Api(
                "messages",
                _openai.read_chat_request,
                _inspect_ai.chat_offered,
                _openai.chat_rejected_turn,
                _as_sent,
                _openai.chat_turn_at,
                _openai.chat_call_ids,
                _openai.chat_call_of,
                _openai.chat_result_of,
                _openai.chat_results_in,
                _openai.chat_pick,
                CHAT_REQUEST,
                _said.chat,
            )
        case (
            "openai-responses"
            | "openai-responses-compact"
            | "openai-responses-input-tokens"
        ):
            from . import _openai

            return _Api(
                "input",
                _openai.read_responses_request,
                _inspect_ai.responses_offered,
                _openai.responses_rejected_turn,
                _as_sent,
                _openai.responses_turn_at,
                _openai.responses_call_ids,
                _openai.responses_call_of,
                _openai.responses_result_of,
                _openai.responses_results_in,
                _openai.responses_pick,
                RESPONSES_REQUEST,
                _said.responses,
                _openai.responses_put_back_from_plain,
                _openai.responses_result_as,
            )
        case (
            "google-generate-content"
            | "google-stream-generate-content"
            | "google-count-tokens"
        ):
            from . import _google

            return _Api(
                "contents",
                _google.read_request,
                _inspect_ai.google_offered,
                _google.rejected_turn,
                _as_sent,
                _google.turn_at,
                _google.call_ids,
                _google.call_of,
                _google.result_of,
                _google.results_in,
                _google.pick,
                GOOGLE_REQUEST,
                _said.google,
                identified=_google.identified,
            )
        case "http":
            raise UnreadableError(_NO_MODEL)


def _as_sent(entry: object) -> object:
    return entry


def _conversation(request: dict[str, Any], api: _Api) -> list[Any]:
    entries: object = request.get(api.conversation)
    if isinstance(entries, str):
        # the Responses API takes a lone user message as a string
        return [{"role": "user", "content": entries}]
    listed = cast("list[Any]", entries) if isinstance(entries, list) else []
    return api.identified(listed) if api.identified is not None else listed


def _request_format(
    provider: str, request: dict[str, Any], format: Format | None
) -> Format:
    if format is not None:
        return format
    if provider == "anthropic":
        return "anthropic-messages"
    if provider == "openai":
        # the proxy named the provider, and not which of its APIs a request is for
        if "messages" in request:
            return "openai-chat"
        if "input" in request:
            return "openai-responses"
        raise UnreadableError("There is no reader for this OpenAI API.")
    if provider == "google":
        # the body says nothing of the method, which says whether the reply is
        # a stream
        raise UnreadableError(
            "A Gemini request is read only in the format the proxy names, which says its method."
        )
    raise UnreadableError(f"There is no reader for provider {provider!r}.")
