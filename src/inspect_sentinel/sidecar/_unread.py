"""What a request or a reply carries that its reader gave the sentinels nowhere: found by value, and added to what they are given as text.

inspect_ai's converters keep what inspect_ai has a place for, and drop or rewrite the rest without an error: a member a provider added since, an attribute of a `<think>` tag, a call whose result comes in a later reply, a block before a fallback. The model is sent all of a request, and the client is handed all of a reply. So once a body is read, every string it carries is looked for in what the sentinels are shown, and one that isn't there, as it was written, is added. Nothing has to know a new member for a sentinel to see it on the day a provider adds it.

A member that no model reads or wrote, such as an id, a signature or a count's name, is left out by name. `_carried.py` lists them.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Iterable, Iterator, Sequence, Set
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    Content,
    ContentReasoning,
    ContentText,
    ModelOutput,
)
from inspect_ai.tool import ToolCall

from ._json import read_json

if TYPE_CHECKING:
    from ._said import Said

Message = TypeVar("Message", bound=ChatMessage)

UNPARSED = "unparsed_arguments"
"""The argument that holds a call's arguments as the model wrote them, where they are not one JSON object that every reader reads alike: where the reply was cut off inside them, or they give a key twice."""


class Added:
    """A part of a message that the sentinels are given and that the provider is never sent back (`as_sent`)."""


class AddedText(Added, ContentText):
    """What a body carries that its reader gave nowhere."""


class AddedBeside(AddedText):
    """What a request carries beside its conversation, which is given with the newest message as tools are given with each request."""


class AddedReasoning(Added, ContentReasoning):
    """Reasoning that the provider's API takes no more in a later request, as that before a fallback."""


class _WholeText(ContentText):
    """The text of a message whose content was a string, until something was added to it."""


@dataclass(frozen=True)
class Place:
    """An object of a request or a reply, or of one event of a reply's stream."""

    member: str
    """The member of the whole body that the object is, such as `content[]`: for a reply, the same streamed or not. Empty for the body itself."""

    at: tuple[object, ...]
    """Which one it is, such as the block's index. The strings directly in objects with one `member` and one `at` are pieces of one string."""

    value: object

    event: int = 0
    """The place of the event in the stream. What is nested in an event comes whole in it."""


@dataclass(frozen=True)
class Known:
    """What is known by name of the members of a body, as `Place.member` names one: `content[].id`."""

    quiet: Set[str]
    """The members that no model reads or wrote, each with all that is under it."""

    free: Set[str] = frozenset()
    """The members whose keys the client or the model chose, as a call's input has. Their keys, numbers and flags, at any depth, are read as their strings are."""

    schemas: Set[str] = frozenset()
    """The members that are a JSON schema. The names it gives its properties are read, and not the words of JSON Schema."""

    names: Set[str] = frozenset()
    """Every name that the provider's document gives a member. One that isn't among them is new, so a value under it is given whole."""

    read: Set[str] = frozenset()
    """The members that the converter gives a judge model, where they are of some kind of block, item or part. Only one of them is ever taken as given, where its text is in what its own part of the body was read into. The text of any other can stand there in another member's name."""

    stored: Set[str] = frozenset()
    """The members that point to what the provider keeps, such as a file or an earlier turn, and that a request is read without. What they point to is given nowhere, so a sentinel is told of them each time."""

    def has(self, name: str) -> bool:
        """Whether a member's name is known, from the document or from one of the members above."""
        return name in self.names or name in self._named

    def reads(self, member: str) -> bool:
        """Whether a member is one of `read`, in the API's own names or, as Gemini takes them, with underscores."""
        name = member.partition(", ")[0]
        if name.startswith("response."):
            # an event of the Responses API, whose last one holds the whole reply
            return True
        return name in self.read or _UNDERSCORE.sub(_upper, name) in self.read

    def is_stored(self, member: str) -> bool:
        """Whether a member is one of `stored`, or is under one."""
        return re.split(r"[.\[]", member, maxsplit=1)[0] in self.stored

    @functools.cached_property
    def _named(self) -> Set[str]:
        return {
            name.removesuffix("[]")
            for member in (*self.quiet, *self.free, *self.schemas, *self.stored)
            for name in member.split(".")
        }


_UNDERSCORE = re.compile(r"_([a-z])")


def _upper(found: re.Match[str]) -> str:
    return found[1].upper()


class Given:
    """The strings that a judge model is shown, as `step_as_str()` writes a step for it. A text's citations aren't among them, nor is what a monitor can read in a step and a judge model isn't shown."""

    def __init__(self) -> None:
        self._strings: set[str] = set()
        self._objects: list[dict[str, Any]] = []
        self._joined: str | None = None
        self._searches = _SEARCHES
        self._looks = _LOOKS

    def add_message(self, message: ChatMessage) -> None:
        content = message.content
        for part in [content] if isinstance(content, str) else content:
            self.add(_shown(part))
            if not isinstance(part, str) and part.type == "tool_use":
                self._add_object(_within(part.arguments))
        if isinstance(message, ChatMessageAssistant):
            for call in message.tool_calls or []:
                self.add([call.function, call.arguments])
                self._add_object(call.arguments)
        if isinstance(message, ChatMessageTool) and message.error:
            self.add(message.error.message)

    def add(self, value: object, *, within: bool = False) -> None:
        if isinstance(value, str):
            self._strings.add(value.strip())
            self._strings.update(map(str.strip, value.splitlines()))
            # once only, as JSON in a string of JSON in a string nests deeper
            # than any limit on one of them says
            if not within:
                self.add(whole := _within(value), within=True)
                self._add_object(whole)
        elif isinstance(value, bool | int | float):
            self._strings.add(json.dumps(value))
        elif isinstance(value, dict):
            for key, item in cast("dict[str, object]", value).items():
                self._strings.add(key)
                self.add(item, within=within)
        elif isinstance(value, list):
            for item in cast("list[object]", value):
                self.add(item, within=within)

    def _add_object(self, value: object) -> None:
        if isinstance(value, dict):
            self._objects.append(cast("dict[str, Any]", value))

    def holds(self, text: str) -> bool:
        if self._has(text.strip()):
            return True
        pieces = _TAGS.split(text)
        if len(pieces) > 1 and all(self._has(piece.strip()) for piece in pieces):
            return True
        # a call's arguments, which are given where one call holds all of them
        within = _within(text)
        return isinstance(within, dict) and any(
            all(
                key in given and _same(given[key], value)
                for key, value in cast("dict[str, Any]", within).items()
            )
            for given in self._looked_through()
        )

    def _looked_through(self) -> Iterator[dict[str, Any]]:
        # as many calls as texts are looked for, so that a reply of many calls
        # takes no time in proportion to its square
        for given in self._objects:
            if not self._looks:
                return
            self._looks -= 1
            yield given

    def _has(self, text: str) -> bool:
        if not text or text in self._strings:
            return True
        if len(text) < _LONG or not self._searches:
            return False
        self._searches -= 1
        if self._joined is None:
            self._joined = "\0".join(self._strings)
        return text in self._joined


# A text no shorter than this is found inside a longer one, as where a reader
# joins two. A shorter one could be there by chance, unless it is a whole line.
_LONG = 24

# How many texts are looked for inside longer ones. A search reads all that is
# given, so a body of many texts beside a long one would take time in
# proportion to their product. A text past this is added.
_SEARCHES = 200

# How many times a call that is given is compared with one that is looked for,
# for the same reason.
_LOOKS = 200_000


# The tags inspect_ai's readers take out of a text to keep what is between them
# apart. One with an attribute isn't among them, since what it says is lost.
_TAGS = re.compile(r"</?think>")


def _same(given: object, value: object) -> bool:
    # as JSON says them, where 1 is not true
    return json.dumps(given, sort_keys=True) == json.dumps(value, sort_keys=True)


def _shown(part: str | Content) -> object:
    # What a judge model is shown of a part. Of what isn't text it is told only
    # that it is there, which a monitor can ask about (`unshown_content`), so
    # the bytes of an image are no string that is missing.
    if isinstance(part, str):
        return part
    match part.type:
        case "text":
            # a text that was added says first what it is
            return (
                part.text.partition(": ")[2] if isinstance(part, Added) else part.text
            )
        case "reasoning":
            return part.summary if part.redacted else part.reasoning
        case "tool_use":
            return [part.name, part.arguments, part.result, part.error]
        case "image":
            return _bytes_of(part.image)
        case "audio":
            return _bytes_of(part.audio)
        case "video":
            return _bytes_of(part.video)
        case "document":
            # a text's bytes aren't the text, which is what is missing
            text = part.mime_type.startswith("text/")
            return None if text else _bytes_of(part.document)
        case "data":
            compaction = part.data.get("compaction_metadata")
            return compaction.get("content") if isinstance(compaction, dict) else None


def _line(values: Sequence[str]) -> str:
    # One line of what is given, so that no name or text can look like the next
    # line: as JSON writes it, where it holds a line break or what isn't seen.
    if len(values) == 1 and values[0].isprintable():
        return values[0]
    written = json.dumps(values[0] if len(values) == 1 else values, ensure_ascii=False)
    return _NOT_ASCII.sub(
        lambda found: found[0] if found[0].isprintable() else ascii(found[0])[1:-1],
        written,
    )


_NOT_ASCII = re.compile(r"[^ -~]")


def _bytes_of(media: str) -> list[str]:
    # as a data URL holds them, and as most APIs do
    return [media, media.partition(",")[2]] if media.startswith("data:") else [media]


_STORED = "refers to stored state that isn't shown"


def unread(
    places: Iterable[Place],
    known: Known,
    given: Given,
    what: Literal["input", "output"],
) -> list[AddedText]:
    """Each string of a body that is neither in what the sentinels are given nor under a quiet member, by its member, as text to add.

    Args:
        places: What the body carries.
        known: What is known of its members by name.
        given: What the sentinels are given of the body.
        what: Whether a model is given the body, or made it.
    """
    pieces: dict[tuple[str, tuple[object, ...]], list[str]] = {}
    for place in places:
        for member, at, text in strings_of(place, known):
            pieces.setdefault((member, at), []).append(text)
    left: dict[str, list[str]] = {}
    for (member, _), parts in pieces.items():
        text = "".join(parts)
        if not (known.reads(member) and given.holds(text)):
            left.setdefault(member, []).append(text)
    return [
        AddedText(
            text=f"{_STORED if known.is_stored(member) else f'unrecognised {what}'}: {_line([member])}: {_line(list(dict.fromkeys(found)))}"
        )
        for member, found in left.items()
        # the tokens of a text that is given, beside their probabilities
        if not (member.endswith(".token") and given.holds("".join(found)))
    ]


def with_unread(
    output: ModelOutput, places: Iterable[Place], known: Known
) -> ModelOutput:
    """A reply's output, with each string the reply carries that isn't in its message added to the message."""
    given = Given()
    if output.choices:
        given.add_message(output.message)
    return adding(output, unread(places, known, given, "output"))


def adding(output: ModelOutput, parts: Sequence[AddedText]) -> ModelOutput:
    """The output, with `parts` at the end of its message."""
    if not parts:
        return output
    if not output.choices:
        # nothing of it was read as an answer, and it still carries something
        message = ChatMessageAssistant(content=list(parts))
        choice = ChatCompletionChoice(message=message, stop_reason="unknown")
        return output.model_copy(
            update={"choices": [choice], "completion": message.text}
        )
    return with_message(output, added_to(output.message, parts))


def added_to(message: Message, parts: Sequence[AddedText]) -> Message:
    """The message, with `parts` at the end of its content."""
    if not parts:
        return message
    before: list[Content] = (
        [_WholeText(text=message.content)]
        if isinstance(message.content, str)
        else list(message.content)
    )
    return message.model_copy(update={"content": [*before, *parts]})


def with_message(output: ModelOutput, message: ChatMessageAssistant) -> ModelOutput:
    """The output, with another message in its first choice."""
    first = output.choices[0].model_copy(update={"message": message})
    return output.model_copy(
        update={"choices": [first, *output.choices[1:]], "completion": message.text}
    )


def as_sent(message: Message) -> Message:
    """The message without what was added to it, as it was made and a later request holds it."""
    changed: dict[str, object] = {}
    if isinstance(message, ChatMessageAssistant) and any(
        UNPARSED in call.arguments for call in message.tool_calls or []
    ):
        changed["tool_calls"] = [as_made(call) for call in message.tool_calls or []]
    kept = _without(message, Added)
    return kept.model_copy(update=changed) if changed else kept


def of_conversation(message: Message) -> Message:
    """The message without what its request carries beside the conversation, as a later request holds it."""
    return _without(message, AddedBeside)


def beside(message: ChatMessage) -> str:
    """What was added to the message of what its request carries beside the conversation."""
    if isinstance(message.content, str):
        return ""
    return "\n".join(
        part.text for part in message.content if isinstance(part, AddedBeside)
    )


def _without(message: Message, kind: type[Added]) -> Message:
    if isinstance(message.content, str):
        return message
    kept = [part for part in message.content if not isinstance(part, kind)]
    if len(kept) == len(message.content):
        return message
    whole = kept[0] if len(kept) == 1 else None
    return message.model_copy(
        update={"content": whole.text if isinstance(whole, _WholeText) else kept}
    )


def as_made(call: ToolCall) -> ToolCall:
    """The call without the text of its arguments, which is given to the sentinels alone."""
    return replace(
        call,
        arguments={
            key: value for key, value in call.arguments.items() if key != UNPARSED
        },
    )


def with_unread_input(
    messages: list[ChatMessage], offered: Sequence[object], said: Said, known: Known
) -> list[ChatMessage]:
    """A request's messages, with each string the request carries that a judge model isn't shown added: to the message its part of the body was read into, or, for a part read into none, to the newest message.

    A monitor can show a judge model the newest messages alone, and by default shows it no system message, while it shows the tools of every request. What else a request carries beside its conversation is shown as they are. `Host.score` never cuts the newest message from a prompt that is too long. It raises an error where that is too much, as it does where the tools are. A request that ends with a system message has it in the newest message of another role as well.

    Args:
        messages: The messages the request was read into.
        offered: The tools and the tool choice it was read to offer, as JSON holds them.
        said: The parts of the request's body.
        known: What is known of the members by name.
    """
    before = len(messages) - len(said.roles)
    roles = [message.role for message in messages]
    if before < 0 or roles != ["system"] * before + said.roles:
        # the converter split or joined the entries in another way than is known
        # here, so none is taken to be shown
        before = None
    # A tool that the client runs is compared with the one of its name that was
    # read, if none of that name was left out, and what else is read into no
    # message with all of the tools.
    tools = Given()
    tools.add(offered)
    offers: dict[object, list[object]] = {}
    for tool in offered:
        if isinstance(tool, dict):
            named = cast("dict[str, object]", tool)
            offers.setdefault(named.get("name"), []).append(named)
    calls = {
        call.id: call.function
        for message in messages
        if isinstance(message, ChatMessageAssistant)
        for call in message.tool_calls or []
    }
    declared: dict[str, list[Place]] = {}
    into: dict[int, list[Place]] = {}
    beside: list[Place] = []
    nowhere: list[Place] = []
    for piece in said.pieces:
        if piece.tool is not None:
            declared.setdefault(piece.tool, []).append(piece.place)
        elif piece.message is None:
            beside.append(piece.place)
        elif before is None:
            nowhere.append(piece.place)
        else:
            at = before + piece.message
            result = messages[at]
            if (
                piece.answers is not None
                and isinstance(result, ChatMessageTool)
                and calls.get(result.tool_call_id or "") == piece.answers
            ):
                continue
            into.setdefault(at, []).append(piece.place)
    compared = [(beside, tools), (nowhere, Given())]
    for name, places in declared.items():
        given = Given()
        if len(offers.get(name, [])) >= len(places):
            given.add(offers[name])
        compared.append((places, given))
    if said.system is not None:
        if before:
            into.setdefault(before - 1, []).append(said.system)
        else:
            nowhere.append(said.system)
    shown = list(messages)
    for at, places in into.items():
        given = Given()
        # a system text beside the conversation can be read into several messages
        for message in (
            messages[: at + 1] if at == (before or 0) - 1 else [messages[at]]
        ):
            given.add_message(message)
        shown[at] = added_to(shown[at], unread(places, known, given, "input"))
    parts = [
        AddedBeside(text=part.text)
        for places, given in compared
        for part in unread(places, known, given, "input")
    ]
    if parts:
        told = [at for at, message in enumerate(shown) if message.role != "system"]
        if not told:
            shown.append(ChatMessageUser(content=list(parts)))
        else:
            for at in {told[-1], len(shown) - 1}:
                shown[at] = added_to(shown[at], parts)
    return shown


# what names one of a schema's kinds, as a `type` does
_KIND = re.compile(r"[\w.:-]{1,80}")


# The words of JSON Schema that name no property, and those whose keys do
_SCHEMA_NAMES = frozenset(
    {
        "properties",
        "patternProperties",
        "dependentRequired",
        "dependentSchemas",
        "$defs",
        "defs",
        "definitions",
    }
)
_SCHEMA_WORDS = _SCHEMA_NAMES | {
    "$anchor",
    "$comment",
    "$id",
    "$ref",
    "$schema",
    "additionalItems",
    "additionalProperties",
    "allOf",
    "anyOf",
    "const",
    "contains",
    "contentEncoding",
    "contentMediaType",
    "default",
    "deprecated",
    "description",
    "else",
    "enum",
    "example",
    "examples",
    "exclusiveMaximum",
    "exclusiveMinimum",
    "format",
    "if",
    "items",
    "maxItems",
    "maxLength",
    "maxProperties",
    "maximum",
    "minItems",
    "minLength",
    "minProperties",
    "minimum",
    "multipleOf",
    "not",
    "nullable",
    "oneOf",
    "pattern",
    "prefixItems",
    "propertyNames",
    "propertyOrdering",
    "readOnly",
    "ref",
    "required",
    "then",
    "title",
    "type",
    "unevaluatedProperties",
    "uniqueItems",
    "writeOnly",
}
# a value's type, as JSON Schema or Gemini names it, and the schema of schemas
_OF_SCHEMA = re.compile(
    r"object|array|string|number|integer|boolean|null|https?://json-schema\.org/(?:draft-0\d|draft/[\d-]+)/schema#?",
    re.IGNORECASE,
)

_String = tuple[str, tuple[object, ...], str]


def strings_of(place: Place, known: Known) -> Iterator[_String]:
    """Each string of a place that isn't under a quiet member, by its member and which one it is."""
    if place.member not in known.quiet:
        yield from _walked(
            place.value, place.member, (place.member, *place.at), known, place.event
        )


def _walked(
    value: object,
    member: str,
    at: tuple[object, ...],
    known: Known,
    event: int,
    nested: tuple[object, ...] = (),
) -> Iterator[_String]:
    # `nested`: the event, for what is nested in an object of one, which comes
    # whole in it
    if member in known.schemas:
        yield from _of_schema(value, member, member, (*at, event))
    elif member in known.free:
        yield from _of_free(value, member, (*at, event))
    elif isinstance(value, str):
        yield member, at, value
    elif isinstance(value, dict):
        for key, item in cast("dict[str, object]", value).items():
            name = f"{member}.{key}" if member else key
            if name in known.quiet:
                continue
            if not (isinstance(item, str) or known.has(key)):
                yield from _of_free(item, name, (*at, key, event))
            elif not (
                key == "type" and isinstance(item, str) and _KIND.fullmatch(item)
            ):
                yield from _walked(
                    item, name, (*at, key, *nested), known, event, (event,)
                )
    elif isinstance(value, list):
        for position, item in enumerate(cast("list[object]", value)):
            yield from _walked(
                item, f"{member}[]", (*at, position, event), known, event, (event,)
            )


def _of_free(value: object, member: str, at: tuple[object, ...]) -> Iterator[_String]:
    # whole, so that one call's arguments aren't found in several others
    if value not in (None, "", [], {}):
        yield (
            member,
            at,
            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False),
        )


def _of_schema(
    value: object, zone: str, member: str, at: tuple[object, ...]
) -> Iterator[_String]:
    if isinstance(value, str):
        yield member, at, value
    elif isinstance(value, dict):
        for key, item in cast("dict[str, object]", value).items():
            here = (*at, key)
            if key not in _SCHEMA_WORDS:
                yield zone, (*here, "key"), key
                yield from _of_free(item, f"{zone}, {key}", here)
            elif key in _SCHEMA_NAMES and isinstance(item, dict):
                for name, form in cast("dict[str, object]", item).items():
                    yield f"{zone}, {key}", (*here, name, "key"), name
                    yield from _of_schema(form, zone, f"{zone}, {key}", (*here, name))
            elif not (key in ("type", "$schema") and _is_of_schema(item)):
                yield from _of_schema(item, zone, f"{zone}, {key}", here)
    elif isinstance(value, list):
        for position, item in enumerate(cast("list[object]", value)):
            yield from _of_schema(item, zone, member, (*at, position))


def _is_of_schema(value: object) -> bool:
    if isinstance(value, list):
        return all(map(_is_of_schema, cast("list[object]", value)))
    return isinstance(value, str) and _OF_SCHEMA.fullmatch(value) is not None


def _within(text: str) -> object:
    # what a string holds that is JSON itself, as a call's arguments are
    if not text.lstrip().startswith(("{", "[")):
        return None
    try:
        return read_json(text)
    except ValueError:
        return None
