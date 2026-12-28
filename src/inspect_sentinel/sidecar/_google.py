from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Collection, Sequence
from dataclasses import replace
from typing import Any, cast

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ModelOutput,
    messages_from_google,
    model_output_from_google,
)

from ._carried import GOOGLE_REPLY, google_stream
from ._carried import reply as whole_reply
from ._exchange import is_event_stream
from ._inspect_ai import google_anchored_call, google_contents, google_streamed
from ._unread import with_unread
from ._wire import (
    Edits,
    Spliced,
    StreamEvent,
    UnreadableError,
    check_found,
    json_object,
    sdk_events,
    write_events,
    written_events,
)

# The kinds of part that inspect_ai's Gemini readers read: in a request's
# contents, by role, and in a reply. They drop any other kind, or a part of a
# kind they don't read in that place, without an error, so a body holding one
# is unreadable here, rather than judged with part of it unseen. A part of any
# kind can carry a thought signature, but for media in a request, and text can
# be a thought. A server tool's call and response in a reply, `toolCall` and
# `toolResponse`, are left out too: the reply reader drops those of some
# tools. Kept in step with
# content_from_google_parts() and tool_calls_from_google_parts() in
# inspect_ai's src/inspect_ai/model/_google_convert.py, and with
# completion_choice_from_candidate() in its
# src/inspect_ai/model/_providers/google.py.
_REQUEST_PARTS = {
    "user": frozenset({"text", "inlineData", "fileData", "functionResponse"}),
    "model": frozenset({"text", "inlineData", "fileData", "functionCall"}),
}
_REPLY_PARTS = frozenset(
    {"text", "inlineData", "functionCall", "executableCode", "codeExecutionResult"}
)
_SIGNED = frozenset({"thought", "thoughtSignature"})

# the fields of each kind of part that the readers read
_FIELDS = {
    "functionCall": frozenset({"id", "name", "args"}),
    "functionResponse": frozenset({"id", "name", "response"}),
    "inlineData": frozenset({"mimeType", "data"}),
    "fileData": frozenset({"mimeType", "fileUri"}),
}

# A request's fields that the API takes in snake case as well, as it takes
# any field, and that are read here only in camel case: the system
# instruction, and what inspect_ai's readers of the tool choice and the
# configuration read in camel case first. Content cached at the provider is
# sent the model with the request, and is never in it to be read. A token
# count may wrap a whole `generateContent` request, which is read only
# unwrapped, as the request it is.
_NOT_READ = {
    "system_instruction": "a system instruction in snake case",
    "tool_config": "a tool configuration in snake case",
    "generation_config": "a generation configuration in snake case",
    "cachedContent": "cached content",
    "cached_content": "cached content",
    "generateContentRequest": "a generateContent request wrapped in it",
    "generate_content_request": "a generateContent request wrapped in it",
}


async def read_request(request: dict[str, Any]) -> list[ChatMessage]:
    for field, what in _NOT_READ.items():
        if field in request:
            raise UnreadableError(f"The request holds {what}, which isn't read.")
    contents = request.get("contents")
    if not isinstance(contents, list):
        raise UnreadableError("The request has no list of contents.")
    system = _system(request.get("systemInstruction"))
    messages: list[ChatMessage] = (
        [ChatMessageSystem(content=system)] if system is not None else []
    )
    for content in identified(cast("list[Any]", contents)):
        _check_content(content)
        try:
            read = await messages_from_google([content])
        except Exception as ex:
            # the converter raises errors of many kinds on content it can't read
            raise UnreadableError(
                "The request holds a message that can't be read."
            ) from ex
        messages.extend(_with_ids(read, content))
    return messages


async def read_reply(
    content_type: str, body: bytes, earlier: Collection[str]
) -> ModelOutput:
    # `earlier`: the ids of the calls of the request the reply answers, after
    # which its calls are given theirs (`identified`)
    if is_event_stream(content_type):
        chunks = list(sdk_events(body, "google"))
        response = await _stream(chunks)
        carried = google_stream(chunks, _dumped(response))
    else:
        reply = json_object(body, "reply")
        _check_reply(reply)
        response = chunk(reply)
        carried = whole_reply(reply)
    _check_code(response)
    calls = _calls_of(response)
    ids = _ids(
        [
            (part.function_call.id, part.function_call.name, part.function_call.args)
            for part in calls
        ],
        set(earlier),
    )
    for part, id in zip(calls, ids, strict=True):
        part.function_call.id = id
    try:
        # an object, not a dict, so that the converter doesn't validate it again
        output = await model_output_from_google(response)
    except Exception as ex:
        # the converter raises errors of many kinds on content it can't read
        raise UnreadableError("The reply holds content that can't be read.") from ex
    return with_unread(output, carried, GOOGLE_REPLY)


def _dumped(response: Any) -> dict[str, Any]:
    # by the API's own names, as a reply that was not streamed has them
    return cast(
        "dict[str, Any]",
        response.model_dump(mode="json", by_alias=True, exclude_none=True),
    )


def chunk(reply: dict[str, Any]) -> Any:
    """A reply, or a chunk of a reply stream, built as google-genai's client builds one it receives from the Gemini API: a field that this SDK version doesn't know yet is left out, rather than an error.

    Raises:
        UnreadableError: If the SDK can't build it.
    """
    from google.genai import (
        models,  # pyright: ignore[reportPrivateUsage]
        types,
    )

    try:
        return types.GenerateContentResponse._from_response(  # pyright: ignore[reportPrivateUsage]
            response=models._GenerateContentResponse_from_mldev(  # pyright: ignore[reportPrivateUsage]
                copy.deepcopy(reply)
            ),
            kwargs={},
        )
    except Exception as ex:
        # pydantic raises on a value of the wrong type
        raise UnreadableError("The reply can't be read.") from ex


async def rejected_turn(
    message: ChatMessageAssistant, results: Sequence[ChatMessageTool]
) -> list[Any]:
    # written by inspect_ai, so a call keeps its id and its thought signature
    return await google_contents([message, *results])


def identified(contents: list[Any]) -> list[Any]:
    """`contents` with each function call and response given the id that it is known by, and each content its role.

    A call is known by the id Gemini gave it, where it gave one. Otherwise its id is made from the name and arguments of every call of its turn, in order, its place among them, and the turn's occurrence: the least number, from 0, that gives none of the turn's calls an id that a call of an earlier turn has. So like turns, as when a tool is called again, have ids of their own. A reply's calls are given ids so too, after the turns of the request it answers (`read_reply`), and a client keeps the name and arguments of each call of a turn, though it may join or leave out the turn's text, thoughts and thought signatures. So a call has the same id in the reply and in each later request that holds it after the same turns. A response is known by the id the client gave it, or else by the first call of the turn before it to that function that no earlier response answers, as Gemini pairs them. A response that answers no call keeps no id.
    """
    written: list[Any] = []
    # the calls of the latest turn that no response answers yet, by function
    waiting: dict[str, list[str]] = {}
    # the ids of the calls of the turns so far
    used: set[str] = set()
    for content in contents:
        if not isinstance(content, dict):
            written.append(content)
            continue
        # content without a role is the user's
        entry = {"role": "user"} | cast("dict[str, Any]", content)
        parts: object = entry.get("parts")
        if not isinstance(parts, list):
            written.append(entry)
            continue
        listed = list(cast("list[object]", parts))
        if entry["role"] == "model":
            waiting = {}
            places = [
                index for index, part in enumerate(listed) if _call(part) is not None
            ]
            ids = _ids([_said(listed[index]) for index in places], used)
            for index, id in zip(places, ids, strict=True):
                part = cast("dict[str, Any]", listed[index])
                call = cast("dict[str, Any]", part["functionCall"])
                listed[index] = part | {"functionCall": call | {"id": id}}
                waiting.setdefault(str(call.get("name")), []).append(id)
        else:
            listed = [_answered(part, waiting) for part in listed]
        written.append(entry | {"parts": listed})
    return written


def edit_reply(
    content_type: str, body: bytes, edits: Edits, earlier: Collection[str]
) -> bytes:
    """A reply with the function calls of `edits` taken out or given new arguments, streamed or not. Each call left in it is written with the id it was read with, after the calls of `earlier` (`read_reply`), which the client sends back with the call and its response, so that the edited turn's calls keep their ids.

    Raises:
        UnreadableError: If the reply doesn't hold every call of `edits`.
    """
    if is_event_stream(content_type):
        return _edit_stream(written_events(body), edits, earlier)
    reply = json_object(body, "reply")
    parts = _parts_of(reply)
    edited, found = _edited(
        [(0, index, part) for index, part in enumerate(parts)], edits, earlier
    )
    check_found(found, edits)
    if not edited:
        return body
    for (_, index), part in edited.items():
        parts[index] = part
    _put(reply, [part for part in parts if part is not None])
    return json.dumps(reply).encode()


def without_marks(output: ModelOutput, removed: frozenset[str]) -> ModelOutput:
    """The reply as read, without the content inspect_ai's reader made to mark the place of each call of `removed`, as the reply reads once they are taken out."""
    if not removed or not output.choices:
        return output
    message = output.message
    if isinstance(message.content, str):
        return output
    kept = [
        item for item in message.content if google_anchored_call(item) not in removed
    ]
    first = output.choices[0].model_copy(
        update={"message": message.model_copy(update={"content": kept})}
    )
    return output.model_copy(update={"choices": [first, *output.choices[1:]]})


def turn_at(entries: list[Any], sent: int) -> Spliced | None:
    # the model's content at `sent`, and the user's content after it that
    # holds the responses to its calls
    turn: object = entries[sent] if sent < len(entries) else None
    if not isinstance(turn, dict):
        return None
    content = cast("dict[str, Any]", turn)
    parts: object = content.get("parts")
    if content.get("role") != "model" or not isinstance(parts, list):
        return None
    after: object = entries[sent + 1] if sent + 1 < len(entries) else None
    following = cast("dict[str, Any]", after) if isinstance(after, dict) else None
    results: list[Any] = []
    if following is not None and following.get("role") == "user":
        said: object = following.get("parts")
        if isinstance(said, list):
            results = list(cast("list[Any]", said))
    else:
        following = None

    def rebuild(calls: list[Any], told: list[Any]) -> list[Any]:
        written: list[Any] = [content | {"parts": calls}]
        if following is not None:
            written.append(following | {"parts": told})
        elif told:
            written.append({"role": "user", "parts": told})
        return written

    return Spliced(
        sent,
        sent + (2 if following is not None else 1),
        list(cast("list[Any]", parts)),
        results,
        rebuild,
    )


def call_ids(entry: object) -> list[str]:
    content = cast("dict[str, Any]", entry) if isinstance(entry, dict) else {}
    parts: object = content.get("parts")
    if content.get("role") != "model" or not isinstance(parts, list):
        return []
    return [
        id
        for part in cast("list[object]", parts)
        if (id := call_of(part)[0]) is not None
    ]


def call_of(element: object) -> tuple[str | None, object, object, object]:
    call = _call(element)
    if call is None:
        return None, None, None, None
    id: object = call.get("id")
    return (
        id if isinstance(id, str) else None,
        "functionCall",
        call.get("name"),
        call.get("args"),
    )


def result_of(element: object) -> tuple[str | None, object]:
    response = _response(element)
    if response is None:
        return None, None
    id: object = response.get("id")
    return (id if isinstance(id, str) else None), element


def results_in(entry: object) -> list[object]:
    content = cast("dict[str, Any]", entry) if isinstance(entry, dict) else {}
    parts: object = content.get("parts")
    if content.get("role") != "user" or not isinstance(parts, list):
        return []
    return [
        part for part in cast("list[object]", parts) if result_of(part)[0] is not None
    ]


def pick(rendered: list[Any], id: str) -> tuple[Any, tuple[Any, ...]]:
    # a call's part, and its response's, from a turn inspect_ai wrote
    parts = cast("list[Any]", cast("dict[str, Any]", rendered[0])["parts"])
    call = next(part for part in parts if call_of(part)[0] == id)
    told: list[Any] = []
    for content in rendered[1:]:
        said: object = cast("dict[str, Any]", content).get("parts")
        if isinstance(said, list):
            told += [
                part for part in cast("list[Any]", said) if result_of(part)[0] == id
            ]
    return call, tuple(told)


async def _stream(events: list[dict[str, Any]]) -> Any:
    chunks: list[Any] = []
    for event in events:
        _check_reply(event)
        built = chunk(event)
        for candidate in _candidates(built):
            # inspect_ai's provider joins only the candidates that name their
            # index, and the client reads the one candidate as the first
            if candidate.index is None:
                candidate.index = 0
        chunks.append(built)
    response, finished = await google_streamed(chunks)
    if response is None or not finished:
        raise UnreadableError("The reply stream is not a complete reply.")
    return response


def _edit_stream(
    events: list[StreamEvent], edits: Edits, earlier: Collection[str]
) -> bytes:
    # each call comes whole, in one part of one event
    placed = [
        (at, index, part)
        for at, event in enumerate(events)
        for index, part in enumerate(_parts_of(event.data))
    ]
    edited, found = _edited(placed, edits, earlier)
    check_found(found, edits)
    written: list[StreamEvent] = []
    for at, event in enumerate(events):
        if not any(where == at for where, _ in edited):
            written.append(event)
            continue
        data = cast("dict[str, Any]", event.data)
        parts = list(_parts_of(data))
        for (where, index), part in edited.items():
            if where == at:
                parts[index] = part
        kept = [part for part in parts if part is not None]
        if not kept and "finishReason" not in _candidate(data):
            # it carried nothing but calls taken out
            continue
        _put(data, kept)
        event.changed = True
        written.append(event)
    return write_events(written)


def _edited(
    placed: list[tuple[int, int, object]], edits: Edits, earlier: Collection[str]
) -> tuple[dict[tuple[int, int], object], list[str]]:
    # Each call's part, by where it is, as it is written: with its id, with
    # new arguments for a call changed, or None for one taken out. Every call
    # is written with its id, since the id made for a call without one is
    # made from every call of the turn and the ids of the turns before it.
    calls = [(at, index, part) for at, index, part in placed if _call(part) is not None]
    ids = _ids([_said(part) for _, _, part in calls], set(earlier))
    edited: dict[tuple[int, int], object] = {}
    found: list[str] = []
    for (at, index, part), id in zip(calls, ids, strict=True):
        if id in edits.targets:
            found.append(id)
        if id in edits.removed:
            edited[(at, index)] = None
            continue
        written = cast("dict[str, Any]", part)
        call = cast("dict[str, Any]", written["functionCall"]) | {"id": id}
        if id in edits.modified:
            call["args"] = edits.modified[id].arguments
        edited[(at, index)] = written | {"functionCall": call}
    return edited, found


def _ids(calls: Sequence[tuple[object, object, object]], used: set[str]) -> list[str]:
    # Each call's id: its own, or one made from the name and arguments of
    # every call of the turn, its place among them, and the turn's
    # occurrence, the least that gives no call an id of `used`, which holds
    # the ids of the turns before it. The turn's ids are added to `used`.
    turn = json.dumps(
        [[name, _numbers(args)] for _, name, args in calls], sort_keys=True
    )
    own = [id if isinstance(id, str) and id else None for id, _, _ in calls]

    def made(occurrence: int, place: int) -> str:
        said = f"{turn}\n{occurrence}\n{place}"
        return "call_" + hashlib.sha256(said.encode()).hexdigest()[:24]

    occurrence = 0
    while any(
        id is None and made(occurrence, place) in used for place, id in enumerate(own)
    ):
        occurrence += 1
    ids = [
        id if id is not None else made(occurrence, place)
        for place, id in enumerate(own)
    ]
    used.update(ids)
    return ids


def _said(part: object) -> tuple[object, object, object]:
    # a call's id, name and arguments, as JSON says them
    call = _call(part) or {}
    return call.get("id"), call.get("name"), call.get("args")


def _numbers(value: object) -> object:
    # A number as JSON says it, which a client may write again otherwise, as
    # JavaScript writes 5.0 as 5. Python compares the two as equal.
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {
            key: _numbers(item)
            for key, item in cast("dict[str, object]", value).items()
        }
    if isinstance(value, list):
        return [_numbers(item) for item in cast("list[object]", value)]
    return value


def _answered(part: object, waiting: dict[str, list[str]]) -> object:
    response = _response(part)
    if response is None:
        return part
    id: object = response.get("id")
    calls = waiting.get(str(response.get("name")), [])
    if isinstance(id, str) and id:
        if id in calls:
            calls.remove(id)
        return part
    if not calls:
        return part
    return cast("dict[str, Any]", part) | {
        "functionResponse": response | {"id": calls.pop(0)}
    }


def _with_ids(read: list[ChatMessage], content: object) -> list[ChatMessage]:
    # inspect_ai's reader gives each call and response a new id of its own,
    # so each is given the id `identified` wrote for it, in the order of the
    # content's parts
    parts = cast("list[object]", cast("dict[str, Any]", content).get("parts") or [])
    calls = [call_of(part)[0] for part in parts if _call(part) is not None]
    results = [result_of(part)[0] for part in parts if _response(part) is not None]
    given: list[ChatMessage] = []
    for message in read:
        if isinstance(message, ChatMessageAssistant) and message.tool_calls:
            message = message.model_copy(
                update={
                    "tool_calls": [
                        replace(call, id=str(id))
                        for call, id in zip(message.tool_calls, calls, strict=True)
                    ]
                }
            )
        elif isinstance(message, ChatMessageTool):
            message = message.model_copy(update={"tool_call_id": results.pop(0)})
        given.append(message)
    return given


def _system(instruction: object) -> str | None:
    if instruction is None:
        return None
    parts: object = (
        cast("dict[str, Any]", instruction).get("parts")
        if isinstance(instruction, dict)
        else None
    )
    if not isinstance(parts, list):
        raise UnreadableError("The request's system instruction can't be read.")
    texts: list[str] = []
    for part in cast("list[object]", parts):
        text: object = (
            cast("dict[str, Any]", part).get("text") if isinstance(part, dict) else None
        )
        if not isinstance(text, str) or len(cast("dict[str, Any]", part)) != 1:
            raise UnreadableError(
                "The request's system instruction holds a part other than text, which would not be read."
            )
        texts.append(text)
    return "\n\n".join(texts) or None


def _check_content(content: object) -> None:
    if not isinstance(content, dict):
        raise UnreadableError("The request holds content that is not an object.")
    entry = cast("dict[str, Any]", content)
    role: object = entry.get("role")
    kinds = _REQUEST_PARTS.get(role) if isinstance(role, str) else None
    if kinds is None:
        raise UnreadableError(
            f"The request holds content of a role that can't be read: {role!r}."
        )
    if entry.keys() - {"role", "parts"}:
        raise UnreadableError(
            "The request holds content with a field that would not be read."
        )
    _check_parts(entry.get("parts"), kinds, "request")


def _check_reply(reply: dict[str, Any]) -> None:
    candidates: object = reply.get("candidates")
    if candidates is None:
        return
    if not isinstance(candidates, list):
        raise UnreadableError("The reply's candidates are not a list.")
    listed = cast("list[object]", candidates)
    if len(listed) > 1:
        raise UnreadableError(
            "The reply holds more than one candidate, and only the first would be judged."
        )
    for candidate in listed:
        if not isinstance(candidate, dict):
            raise UnreadableError("The reply holds a candidate that is not an object.")
        found = cast("dict[str, Any]", candidate)
        if found.get("index") not in (None, 0):
            raise UnreadableError(
                "The reply names its candidate by an index it doesn't have."
            )
        content: object = found.get("content")
        if content is None:
            continue
        if (
            not isinstance(content, dict)
            or cast("dict[str, Any]", content).get("role", "model") != "model"
            or cast("dict[str, Any]", content).keys() - {"role", "parts"}
        ):
            raise UnreadableError("The reply holds content that can't be read.")
        _check_parts(
            cast("dict[str, Any]", content).get("parts"), _REPLY_PARTS, "reply"
        )


def _check_parts(parts: object, kinds: frozenset[str], what: str) -> None:
    if parts is None:
        return
    if not isinstance(parts, list):
        raise UnreadableError(f"The {what} holds content whose parts are not a list.")
    for part in cast("list[object]", parts):
        if not isinstance(part, dict):
            raise UnreadableError(f"The {what} holds a part that is not an object.")
        found = cast("dict[str, Any]", part)
        held = found.keys() - _SIGNED
        if held - kinds:
            raise UnreadableError(
                f"The {what} holds a part of a kind that can't be read: {sorted(held - kinds)[0]!r}."
            )
        if len(held) > 1:
            raise UnreadableError(
                f"The {what} holds a part of more than one kind: {sorted(held)!r}."
            )
        if (
            what == "request"
            and "thoughtSignature" in found
            and held & {"inlineData", "fileData"}
        ):
            # inspect_ai's request reader reads a signed part that isn't
            # text as a thought alone, and drops its media
            raise UnreadableError(
                "The request holds media with a thought signature, which would not be read."
            )
        for kind in held & _FIELDS.keys():
            value: object = found[kind]
            if not isinstance(value, dict) or (
                cast("dict[str, Any]", value).keys() - _FIELDS[kind]
            ):
                raise UnreadableError(
                    f"The {what} holds a {kind} part with content that would not be read."
                )
        call = _call(found)
        if call is not None and not (
            isinstance(call.get("name"), str) and call["name"]
        ):
            raise UnreadableError(f"The {what} holds a function call with no name.")
        response = _response(found)
        if response is not None:
            _check_response(response.get("response"))
        inline: object = found.get("inlineData")
        if (
            isinstance(inline, dict)
            and cast("dict[str, Any]", inline).get("data")
            and not _readable_media(cast("dict[str, Any]", inline).get("mimeType"))
        ):
            raise UnreadableError(
                f"The {what} holds media of a type that can't be read: {cast('dict[str, Any]', inline).get('mimeType')!r}."
            )


def _check_response(response: object) -> None:
    # inspect_ai's reader reads a function response's first of `output`,
    # `result` and `content` that isn't null, and its `error` if that is set.
    # It drops every other field beside them, and reads a response with
    # neither whole. An `error` that isn't set holds nothing to drop.
    if not isinstance(response, dict):
        return
    fields = cast("dict[str, Any]", response)
    output = next(
        (key for key in ("output", "result", "content") if fields.get(key) is not None),
        None,
    )
    if output is None and not fields.get("error"):
        return
    dropped = sorted(
        key
        for key, value in fields.items()
        if key not in (output, "error") and value is not None
    )
    if dropped:
        raise UnreadableError(
            f"The request holds a function response with a field that would not be read: {dropped[0]!r}."
        )


def _readable_media(mime_type: object) -> bool:
    # what the readers read of inline media: images, and audio in WAV or MP3
    if not isinstance(mime_type, str):
        return False
    return mime_type.startswith("image/") or (
        mime_type.startswith("audio/")
        and any(kind in mime_type for kind in ("wav", "mp3", "mpeg"))
    )


def _check_code(response: Any) -> None:
    # inspect_ai's reader reads a code execution's result only right after
    # its code, and drops one anywhere else
    for candidate in _candidates(response):
        parts = _parts(candidate)
        for index, part in enumerate(parts):
            if part.code_execution_result is not None and (
                index == 0 or parts[index - 1].executable_code is None
            ):
                raise UnreadableError(
                    "The reply holds a code execution result apart from its code, which would not be read."
                )


def _calls_of(response: Any) -> list[Any]:
    return [
        part
        for candidate in _candidates(response)
        for part in _parts(candidate)
        if part.function_call is not None
    ]


def _candidates(response: Any) -> list[Any]:
    candidates: list[Any] = response.candidates or []
    return candidates


def _parts(candidate: Any) -> list[Any]:
    parts: list[Any] = (candidate.content.parts if candidate.content else None) or []
    return parts


def _call(part: object) -> dict[str, Any] | None:
    return _field(part, "functionCall")


def _response(part: object) -> dict[str, Any] | None:
    return _field(part, "functionResponse")


def _field(part: object, name: str) -> dict[str, Any] | None:
    found: object = (
        cast("dict[str, Any]", part).get(name) if isinstance(part, dict) else None
    )
    return cast("dict[str, Any]", found) if isinstance(found, dict) else None


def _candidate(reply: object) -> dict[str, Any]:
    candidates: object = (
        cast("dict[str, Any]", reply).get("candidates")
        if isinstance(reply, dict)
        else None
    )
    first: object = (
        cast("list[object]", candidates)[0]
        if isinstance(candidates, list) and candidates
        else None
    )
    return cast("dict[str, Any]", first) if isinstance(first, dict) else {}


def _parts_of(reply: object) -> list[object]:
    content: object = _candidate(reply).get("content")
    parts: object = (
        cast("dict[str, Any]", content).get("parts")
        if isinstance(content, dict)
        else None
    )
    return list(cast("list[object]", parts)) if isinstance(parts, list) else []


def _put(reply: dict[str, Any], parts: list[object]) -> None:
    cast("dict[str, Any]", _candidate(reply)["content"])["parts"] = parts
