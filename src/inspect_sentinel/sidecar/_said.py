"""Which of a request's messages each part of its body is read into, told by where the part stands in the body and never by what it says.

It follows how inspect_ai's converters split and join the entries of a conversation. `with_unread_input` compares the roles this gives with those of the messages that were read, and where they differ it takes no part to be in any message.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, cast

from ._unread import Place


@dataclass(frozen=True)
class Piece:
    """A part of a request's body."""

    place: Place

    message: int | None = None
    """The message of the conversation it is read into, by its position among those the conversation is read into. None for a part that is read into none, such as a tool or a setting."""

    tool: str | None = None
    """The name of the tool the part declares, if it declares one that the client runs."""

    answers: str | None = None
    """The function whose result the part says it is, if it is that name. A judge model is shown it at the call that the result answers."""


@dataclass
class Said:
    """The parts of a request's body."""

    system: Place | None = None
    """The system text that stands beside the conversation, which is read into messages before it."""

    pieces: list[Piece] = field(default_factory=list[Piece])

    roles: list[str] = field(default_factory=list[str])
    """The role of each message the conversation is read into."""

    def begin(self, role: str) -> int:
        self.roles.append(role)
        return len(self.roles) - 1

    def add(
        self, place: Place, message: int | None = None, tool: str | None = None
    ) -> None:
        self.pieces.append(Piece(place, message, tool))

    def answers(self, place: Place, message: int) -> None:
        if isinstance(place.value, str):
            self.pieces.append(Piece(place, message, answers=place.value))


def anthropic(whole: dict[str, Any]) -> Said:
    """What an Anthropic Messages request carries."""
    said = _beside(whole, "messages", "system")
    for at, tool in _numbered(whole.get("tools")):
        name = _of(tool, "name") if _of(tool, "type") in (None, "custom") else None
        said.add(Place("tools[]", (at,), tool), tool=_text(name))
    for at, entry in _numbered(whole.get("messages")):
        role, content = str(_of(entry, "role")), _of(entry, "content")
        if role == "assistant" or not isinstance(content, list):
            empty = role == "system" and not content
            said.add(
                Place("messages[]", (at,), entry), None if empty else said.begin(role)
            )
            continue
        # a system entry is a message for each of its texts, and a user's one for
        # each tool result and each run of what stands between them
        last = run = None
        for position, block in _numbered(cast("object", content)):
            kind = _of(block, "type")
            if role == "system":
                texts = kind == "text" and _of(block, "text")
                run = said.begin("system") if texts else None
            elif kind == "tool_result":
                run = said.begin("tool")
            elif run is None or said.roles[run] != "user":
                run = said.begin("user")
            last = last if run is None else run
            said.add(Place("messages[].content[]", (at, position), block), run)
        said.add(Place("messages[]", (at,), _without_list(entry, "content")), last)
    return said


def chat(whole: dict[str, Any]) -> Said:
    """What an OpenAI Chat Completions request carries."""
    said = _beside(whole, "messages")
    for at, tool in _numbered(whole.get("tools")):
        name = _text(_of(_of(tool, "function"), "name"))
        said.add(Place("tools[]", (at,), tool), tool=name)
    # the entries so far that are a message of their own, each with its message
    # and whether it is a turn with calls and no text yet
    kept: list[tuple[str, int, bool]] = []
    for at, entry in _numbered(whole.get("messages")):
        role = str(_of(entry, "role"))
        fields = _fields(entry)
        if (
            role == "assistant"
            and "tool_calls" not in fields
            and "content" in fields
            and len(kept) >= 2
            and kept[-1][0] == "tool"
            and kept[-2][2]
        ):
            # a turn that a client split around its calls' result is read as one
            message = kept[-2][1]
            kept[-2] = ("assistant", message, fields["content"] is None)
        else:
            message = said.begin("system" if role == "developer" else role)
            waits = "tool_calls" in fields and fields.get("content") is None
            kept.append((role, message, role == "assistant" and waits))
        if role == "tool" and isinstance(fields.get("name"), str):
            said.answers(Place("messages[].name", (at,), fields["name"]), message)
            entry = _without_name(entry)
        said.add(Place("messages[]", (at,), entry), message)
    return said


# the items of a Responses request that are read into the assistant's message
_OF_ASSISTANT = frozenset(
    {
        "code_interpreter_call",
        "computer_call",
        "custom_tool_call",
        "function_call",
        "mcp_call",
        "mcp_list_tools",
        "reasoning",
        "tool_search_call",
        "web_search_call",
    }
)


def responses(whole: dict[str, Any]) -> Said:
    """What an OpenAI Responses request carries."""
    items = whole.get("input")
    if not isinstance(items, list):
        # a lone user message as a string
        whole = {key: value for key, value in whole.items() if key != "input"}
    said = _beside(whole, "input", "instructions")
    _responses_tools(said, "tools[]", (), whole.get("tools"))
    if not isinstance(items, list):
        said.add(Place("input", (), items), said.begin("user"))
        return said
    run = None
    for at, item in _numbered(cast("object", items)):
        kind, role = _of(item, "type"), _of(item, "role")
        if role == "assistant" or kind in _OF_ASSISTANT:
            run = said.begin("assistant") if run is None else run
            said.add(Place("input[]", (at,), item), run)
            continue
        run = None
        if kind == "additional_tools":
            _responses_tools(said, "input[].tools[]", (at,), _of(item, "tools"))
            said.add(Place("input[]", (at,), _without_list(item, "tools")))
            continue
        if kind in (None, "message"):
            message = said.begin("user" if role == "user" else "system")
        elif kind in ("agent_message", "compaction"):
            message = said.begin("user")
        else:
            message = said.begin("tool")
        said.add(Place("input[]", (at,), item), message)
    return said


def _responses_tools(
    said: Said, member: str, at: tuple[object, ...], tools: object
) -> None:
    for position, tool in _numbered(tools):
        run = _of(tool, "type") in ("function", "custom")
        said.add(
            Place(member, (*at, position), tool),
            tool=_text(_of(tool, "name")) if run else None,
        )


_ANSWERS = ("functionResponse", "function_response")


def _response(result: object) -> object:
    # A response that holds none of what the converter reads of one is read
    # whole, as JSON.
    fields = _fields(result)
    held = _fields(fields.get("response"))
    read = ("output", "result", "content", "error")
    if not held or any(held.get(name) is not None for name in read):
        return result
    return {**fields, "response": json.dumps(held)}


def google(whole: dict[str, Any]) -> Said:
    """What a Gemini request carries."""
    said = _beside(whole, "contents", "systemInstruction")
    for at, tool in _numbered(whole.get("tools")):
        names = ("functionDeclarations", "function_declarations")
        for name in names:
            for position, declared in _numbered(_of(tool, name)):
                said.add(
                    Place(f"tools[].{name}[]", (at, position), declared),
                    tool=_text(_of(declared, "name")),
                )
        said.add(Place("tools[]", (at,), _without_list(tool, *names)))
    for at, entry in _numbered(whole.get("contents")):
        role = _of(entry, "role")
        if role in ("model", "tool"):
            message = said.begin("assistant" if role == "model" else "tool")
            said.add(Place("contents[]", (at,), entry), message)
            continue
        # a message for each function response and each run of other parts
        run = None
        for position, part in _numbered(_of(entry, "parts")):
            answer = next((n for n in _ANSWERS if _of(part, n) is not None), None)
            if answer is not None:
                run = said.begin("tool")
                result = _of(part, answer)
                name = f"contents[].parts[].{answer}.name"
                said.answers(Place(name, (at, position), _of(result, "name")), run)
                part = {**_fields(part), answer: _response(_without_name(result))}
            elif run is None or said.roles[run] != "user":
                run = said.begin("user")
            said.add(Place("contents[].parts[]", (at, position), part), run)
        run = said.begin("user") if run is None else run
        said.add(Place("contents[]", (at,), _without_list(entry, "parts")), run)
    return said


def _beside(
    whole: dict[str, Any], conversation: str, system: str | None = None
) -> Said:
    said = Said()
    if system is not None and whole.get(system) is not None:
        said.system = Place(system, (), whole[system])
    rest = {key: value for key, value in whole.items() if key != system}
    said.add(Place("", (), _without_list(rest, conversation, "tools")))
    return said


def _numbered(value: object) -> Iterator[tuple[int, object]]:
    return enumerate(cast("list[object]", value) if isinstance(value, list) else [])


def _of(value: object, name: str) -> object:
    return (
        cast("dict[str, object]", value).get(name) if isinstance(value, dict) else None
    )


def _fields(value: object) -> dict[str, object]:
    return cast("dict[str, object]", value) if isinstance(value, dict) else {}


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _without_list(value: object, *names: str) -> object:
    # without the lists whose entries are parts of their own
    if not isinstance(value, dict):
        return value
    given = cast("dict[str, object]", value)
    return {
        key: item
        for key, item in given.items()
        if not (key in names and isinstance(item, list))
    }


def _without_name(value: object) -> object:
    # without the name that `Said.answers` was told of
    if not isinstance(value, dict):
        return value
    given = cast("dict[str, object]", value)
    return {
        key: item
        for key, item in given.items()
        if not (key == "name" and isinstance(item, str))
    }
