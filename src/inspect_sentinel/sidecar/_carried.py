"""What a request and a reply of each provider's API carry, a reply streamed or not, as places of the whole body, and what is known of their members by name."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, cast

from ._unread import Known, Place

# every name that each provider's document gives a member of a request, a reply
# or an event (`scripts/generate_body_members.py`)
_NAMES: dict[str, frozenset[str]] = {
    provider: frozenset(names)
    for provider, names in json.loads(
        (Path(__file__).parent / "member_names.json").read_text()
    ).items()
}

# the members of each API's request and reply that inspect_ai's converters give
# (`scripts/generate_read_members.py`)
_READ: dict[str, frozenset[str]] = {
    of: frozenset(members)
    for of, members in json.loads(
        (Path(__file__).parent / "read_members.json").read_text()
    ).items()
}

# What a part of a message repeats of the same message, in a reply or in the turn
# of a request that holds it: the source of a citation, and the text it is for.
# A judge model is shown it where the text is, so it is compared as a member that
# is read.
_CITED = {
    "anthropic": tuple(
        f"content[].citations[].{name}" for name in ("document_title", "title", "url")
    ),
    "chat": ("annotations[].url_citation.title", "annotations[].url_citation.url"),
    "responses": tuple(f"content[].annotations[].{name}" for name in ("title", "url")),
    "google": (
        "groundingMetadata.groundingChunks[].web.title",
        "groundingMetadata.groundingChunks[].web.uri",
        "groundingMetadata.groundingSupports[].segment.text",
    ),
}


def _read(api: str, side: str, at: str) -> frozenset[str]:
    return _READ[f"{api} {side}"] | {f"{at}{name}" for name in _CITED[api]}


# how a request asks for one of its tools, as a step gives it too
_CHOSEN = frozenset({"tool_choice"})


# The members of each API's reply that carry nothing the model made, and those
# whose keys the model chose. A sentinel is not given a quiet member, so each
# needs a reason, and one that could carry the model's words has no place here.

# where Anthropic's API declares a tool: in a request, or in a block that adds
# one, which a compaction in a reply holds too
_ADDED_TOOLS = (
    "content[].tool.definition.",
    "content[].tool_changes[].tool.definition.",
)
_ANTHROPIC_TOOLS = ("tools[].", *(f"messages[].{at}" for at in _ADDED_TOOLS))


def _free_in(tools: tuple[str, ...]) -> frozenset[str]:
    return frozenset(
        f"{at}{name}" for name in ("configs", "input_examples") for at in tools
    )


def _schemas_in(tools: tuple[str, ...]) -> frozenset[str]:
    return frozenset(
        f"{at}{name}"
        for name in ("input_schema", "tools[].input_schema")
        for at in tools
    )


ANTHROPIC_REPLY = Known(
    frozenset(
        {
            # what the reply is, who made it and why it ended
            "id",
            "role",
            "model",
            "stop_reason",
            "stop_sequence",  # one of the request's `stop_sequences`
            "stop_details.category",
            "stop_details.recommended_model",
            # opaque: ids, tokens and what only Anthropic can read
            "stop_details.fallback_credit_token",
            "stop_details.resumption",
            "container",
            "content[].id",
            "content[].tool_use_id",
            "content[].caller.tool_id",
            "content[].data",  # thinking that only Anthropic can read
            "content[].from",  # the models of a fallback
            "content[].to",
            "content[].signature",
            "content[].encrypted_content",
            "content[].content.encrypted_content",
            "content[].content.encrypted_stdout",
            "content[].content.error_code",
            "content[].citations[].encrypted_index",
            "content[].citations[].file_id",
            "incomplete_content[].tool_use_id",
            "incomplete_content[].caller.tool_id",
            "incomplete_content[].citations[].encrypted_index",
            "incomplete_content[].citations[].file_id",
            # counts, and what was billed
            "usage",
            # what the API did to the request, which was judged
            "context_management",
            "diagnostics",
            "input_transformations",
        }
    ),
    frozenset({"content[].input"}) | _free_in(_ADDED_TOOLS),
    _schemas_in(_ADDED_TOOLS),
    names=_NAMES["anthropic"],
    read=_read("anthropic", "replies", ""),
)

CHAT_REPLY = Known(
    frozenset(
        {
            "id",
            "object",
            "model",
            "service_tier",
            "system_fingerprint",
            "obfuscation",  # random padding
            "choices[].finish_reason",
            # as OpenRouter and Azure give them beside OpenAI's
            "choices[].content_filter_results",
            "choices[].native_finish_reason",
            "prompt_filter_results",
            "provider",
            "choices[].message.role",
            "choices[].message.tool_calls[].id",
            "usage",
            "metadata",  # the request's own
            "moderation",  # OpenAI's rating of the request and the reply
        }
    ),
    names=_NAMES["openai"],
    read=_read("chat", "replies", "choices[].message."),
)

RESPONSES_REPLY = Known(
    frozenset(
        {
            "id",
            "object",
            "status",
            "model",
            "incomplete_details",
            "error.code",
            "error.param",
            "error.misalignment.review_target",
            "error.misalignment.error_type",
            "output[].id",
            "output[].call_id",
            "output[].approval_request_id",
            "output[].caller",
            "output[].container_id",
            # as LiteLLM gives one of Anthropic's
            "provider_specific_fields.thinking_blocks[].signature",
            "output[].created_by",
            "output[].execution",
            "output[].phase",
            "output[].role",
            "output[].status",
            "output[].encrypted_content",
            "output[].content[].annotations[].file_id",
            "output[].content[].annotations[].container_id",
            "output[].error.code",
            "output[].error.moderation_details.moderation_stage",
            "output[].error.param",
            # an image's form, and an earlier stage of the image that is read
            "output[].background",
            "output[].output_format",
            "output[].quality",
            "output[].size",
            "output[].svg_usage",
            "response.image_generation_call.partial_image",
            "billing",
            "moderation",
            "service_tier",
            "usage",
            # the request's own, given back, and what the API did to it
            "access_programs",
            "conversation",
            "image",
            "prompt_cache_diagnostics",
            "instructions",
            "metadata",
            "previous_response_id",
            "prompt",
            "prompt_cache_key",
            "prompt_cache_options",
            "prompt_cache_retention",
            "reasoning",
            "safety_identifier",
            "text",
            "tool_choice",
            "tools",
            "truncation",
            "user",
            "input_transformations",
        }
    ),
    frozenset({"output[].arguments"}),
    names=_NAMES["openai"],
    read=_read("responses", "replies", "output[].")
    # as LiteLLM gives it beside the reasoning it is of
    | {"provider_specific_fields.thinking_blocks[].thinking"},
)

GOOGLE_REPLY = Known(
    frozenset(
        {
            "createTime",
            "modelStatus",
            "modelVersion",
            "responseId",
            "usageMetadata",
            "promptFeedback.blockReason",
            "promptFeedback.safetyRatings",
            "candidates[].finishReason",
            "candidates[].safetyRatings",
            "candidates[].content.role",
            "candidates[].content.parts[].codeExecutionResult.id",
            "candidates[].content.parts[].codeExecutionResult.outcome",
            "candidates[].content.parts[].executableCode.id",
            "candidates[].content.parts[].executableCode.language",
            "candidates[].content.parts[].functionCall.id",
            "candidates[].content.parts[].inlineData.mimeType",
            "candidates[].content.parts[].thoughtSignature",
            "candidates[].urlContextMetadata.urlMetadata[].urlRetrievalStatus",
            "candidates[].groundingMetadata.googleMapsWidgetContextToken",
            "candidates[].groundingMetadata.groundingChunks[].maps.placeId",
        }
    ),
    frozenset(
        f"candidates[].{at}content.parts[].{name}"
        for name in (
            "functionCall.args",
            "functionResponse.response",
            "partMetadata",
            "toolCall.args",
            "toolResponse.response",
        )
        for at in ("", "groundingAttributions[].")
    ),
    names=_NAMES["google"],
    read=_read("google", "replies", "candidates[]."),
)


# The members of each API's request that no model reads, and those whose keys
# the client chose. A sentinel is not given a quiet member, so one that a
# provider writes into what its model reads has no place here.

# what a block of an Anthropic request holds beside its content, wherever it is
_ANTHROPIC_BLOCK = (
    "cache_control",
    "caller",
    "encrypted_content",
    "encrypted_stdout",
    "id",
    "signature",
    "source.file_id",
    "source.media_type",
    "tool_use_id",
)

ANTHROPIC_REQUEST = Known(
    frozenset(
        {
            # which model, how it is run and what is kept of it
            "cache_control",
            "diagnostics",
            "fallback_credit_token",
            "inference_geo",
            "metadata",
            "model",
            "output_config.effort",
            "service_tier",
            "speed",
            "stop_sequences",
            "temperature",
            "thinking",
            "top_k",
            "top_p",
            *(
                f"fallbacks[].{name}"
                for name in (
                    "model",
                    "output_config.effort",
                    "service_tier",
                    "speed",
                    "thinking",
                )
            ),
            # a secret of the client's
            "mcp_servers[].authorization_token",
            "messages[].role",
            "messages[].content[].data",  # thinking that only Anthropic can read
            "messages[].content[].citations[].encrypted_index",
            "messages[].content[].citations[].file_id",
            "messages[].content[].content.encrypted_content",
            "messages[].content[].content.encrypted_stdout",
            "messages[].content[].content.error_code",
            *(
                f"messages[].{at}{name}"
                for name in _ANTHROPIC_BLOCK
                for at in (
                    "content[].",
                    "content[].content[].",
                    "content[].source.content[].",
                    "content[].content[].source.content[].",
                )
            ),
            "system[].cache_control",
            *(
                f"{at}{name}"
                for name in ("allowed_callers", "cache_control", "model")
                for at in _ANTHROPIC_TOOLS
            ),
        }
    ),
    frozenset({"messages[].content[].input"}) | _free_in(_ANTHROPIC_TOOLS),
    frozenset(
        {
            "fallbacks[].output_config.format.schema",
            "output_config.format.schema",
            "output_format.schema",
        }
    )
    | _schemas_in(_ANTHROPIC_TOOLS),
    names=_NAMES["anthropic"],
    read=_read("anthropic", "requests", "messages[].") | _CHOSEN,
    stored=frozenset({"container", "thread"}),
)

# how OpenAI runs a model, whom it bills, and what it keeps
_OPENAI_SETTINGS = (
    "background_options",
    "include",
    "metadata",
    "model",
    "moderation",
    "prompt_cache_key",
    "prompt_cache_options",
    "prompt_cache_retention",
    "safety_identifier",
    "service_tier",
    "storage_routing",
    "stream_options",
    "truncation",
    "user",
)

CHAT_REQUEST = Known(
    frozenset(
        {
            *_OPENAI_SETTINGS,
            "audio",
            "logit_bias",
            "modalities",
            "reasoning_effort",
            "stop",
            "verbosity",
            "web_search_options.search_context_size",
            "messages[].role",
            "messages[].tool_call_id",
            "messages[].tool_calls[].id",
            "messages[].content[].image_url.detail",
            "messages[].content[].input_audio.format",
        }
    ),
    schemas=frozenset(
        {"response_format.json_schema.schema", "tools[].function.parameters"}
    ),
    names=_NAMES["openai"],
    read=_read("chat", "requests", "messages[].") | _CHOSEN,
)

# where a Responses request declares a tool
_TOOLS = (
    "tools[].",
    "tools[].tools[].",
    "input[].tools[].",
    "input[].tools[].tools[].",
)

RESPONSES_REQUEST = Known(
    frozenset(
        {
            *_OPENAI_SETTINGS,
            "context_management",
            "reasoning",
            "text.verbosity",
            *(
                f"input[].{name}"
                for name in (
                    "approval_request_id",
                    "call_id",
                    "caller",
                    "container_id",
                    "content[].annotations[].container_id",
                    "content[].annotations[].file_id",
                    "content[].detail",
                    "created_by",
                    "encrypted_content",
                    "execution",
                    "id",
                    "output[].detail",
                    "phase",
                    "role",
                    "status",
                )
            ),
            # how a tool of OpenAI's is run, and the client's secrets for one
            *(
                f"{at}{name}"
                for name in (
                    "action",
                    "allowed_callers",
                    "authorization",
                    "background",
                    "complexity",
                    "connector_id",
                    "container.memory_limit",
                    "container.network_policy.domain_secrets[].value",
                    "execution",
                    "headers",
                    "input_fidelity",
                    "model",
                    "moderation",
                    "output_format",
                    "quality",
                    "ranking_options",
                    "require_approval",
                    "search_content_types",
                    "search_context_size",
                    "size",
                )
                for at in _TOOLS
            ),
        }
    ),
    frozenset({"input[].arguments"}),
    frozenset(
        {
            "text.format.schema",
            *(
                f"{at}{name}"
                for name in ("output_schema", "parameters")
                for at in _TOOLS
            ),
        }
    ),
    names=_NAMES["openai"],
    read=_read("responses", "requests", "input[].") | _CHOSEN,
)

GOOGLE_REQUEST = Known(
    frozenset(
        {
            "labels",
            "model",
            "modelArmorConfig",
            "outputConfig",
            "safetySettings",
            "serviceTier",
            *(
                f"generationConfig.{name}"
                for name in (
                    "imageConfig",
                    "mediaResolution",
                    "responseMimeType",
                    "responseModalities",
                    "routingConfig",
                    "speechConfig",
                    "stopSequences",
                    "thinkingConfig",
                )
            ),
            "systemInstruction.role",
            "contents[].role",
            *(
                f"contents[].parts[].{name}"
                for name in (
                    "fileData.mimeType",
                    "functionCall.id",
                    "functionResponse.id",
                    "inlineData.mimeType",
                    "thoughtSignature",
                )
            ),
            "toolConfig.functionCallingConfig.mode",
            "tools[].functionDeclarations[].behavior",
        }
    ),
    frozenset({"contents[].parts[].functionCall.args"}),
    frozenset(
        {
            "generationConfig.responseJsonSchema",
            "generationConfig.responseSchema",
            *(
                f"tools[].functionDeclarations[].{name}"
                for name in (
                    "parameters",
                    "parametersJsonSchema",
                    "response",
                    "responseJsonSchema",
                )
            ),
        }
    ),
    names=_NAMES["google"],
    read=_read("google", "requests", "contents[]."),
    stored=frozenset({"continuationToken"}),
)


def reply(whole: object) -> Iterator[Place]:
    """What a reply that was not streamed carries, or one that was put together from its stream."""
    yield Place("", (), whole)


def anthropic_stream(events: Iterable[dict[str, Any]]) -> Iterator[Place]:
    """What an Anthropic Messages stream carries."""
    for number, event in enumerate(events):
        match event.get("type"):
            case "message_start":
                yield Place("", (), event.get("message"), number)
                yield Place("message_start", (number,), _but(event, "message"), number)
            case "content_block_start":
                yield Place(
                    "content[]",
                    (_which(event.get("index")),),
                    event.get("content_block"),
                    number,
                )
                yield Place(
                    "content[]",
                    (_which(event.get("index")), number),
                    _but(event, "index", "content_block"),
                    number,
                )
            case "content_block_delta":
                delta = cast("dict[str, Any]", event.get("delta") or {})
                yield Place(
                    "content[]",
                    (_which(event.get("index")),),
                    _but(delta, "citation"),
                    number,
                )
                yield Place(
                    "content[].citations[]",
                    (_which(event.get("index")), number),
                    delta.get("citation"),
                    number,
                )
                yield Place(
                    "content[]",
                    (_which(event.get("index")), "delta"),
                    _but(event, "index", "delta"),
                    number,
                )
            case "content_block_stop":
                yield Place(
                    "content[]",
                    (_which(event.get("index")), "stop"),
                    _but(event, "index"),
                    number,
                )
            case "message_delta":
                yield Place("", ("delta",), event.get("delta"), number)
                yield Place("", ("delta", number), _but(event, "delta"), number)
            case "message_stop":
                yield Place("", ("stop",), event, number)
            case kind:
                yield Place(str(kind), (number,), event, number)


def chat_stream(chunks: Iterable[dict[str, Any]]) -> Iterator[Place]:
    """What an OpenAI Chat Completions stream carries."""
    for number, chunk in enumerate(chunks):
        yield Place("", (), _but(chunk, "choices"), number)
        for choice in _objects(chunk.get("choices")):
            index = _which(choice.get("index"))
            yield Place("choices[]", (index,), _but(choice, "index", "delta"), number)
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            said = cast("dict[str, Any]", delta)
            yield Place("choices[].message", (index,), _but(said, "tool_calls"), number)
            for call in _objects(said.get("tool_calls")):
                at = (index, _which(call.get("index")))
                member = "choices[].message.tool_calls[]"
                yield Place(
                    member, at, _but(call, "index", "function", "custom"), number
                )
                for kind in ("function", "custom"):
                    yield Place(f"{member}.{kind}", at, call.get(kind), number)


# where a Responses event says which item it is of, and which part of it
_AT = ("output_index", "content_index", "summary_index", "command_index")


def responses_stream(events: Iterable[dict[str, Any]]) -> Iterator[Place]:
    """What an OpenAI Responses stream carries."""
    for number, event in enumerate(events):
        kind = str(event.get("type"))
        at = (kind, *(_which(event.get(name)) for name in _AT))
        rest = event
        for name, member in (
            ("response", ""),
            ("item", "output[]"),
            (
                "part",
                "output[].summary[]"
                if kind.startswith("response.reasoning_summary_part.")
                else "output[].content[]",
            ),
            ("annotation", "output[].content[].annotations[]"),
        ):
            if isinstance(event.get(name), dict):
                yield Place(member, (*at, number), event[name], number)
                rest = _but(rest, name)
        yield Place(
            kind,
            at,
            # `obfuscation` is random padding
            _but(rest, "sequence_number", "item_id", "obfuscation", *_AT),
            number,
        )


def google_stream(
    chunks: Iterable[dict[str, Any]], joined: dict[str, Any]
) -> Iterator[Place]:
    """What a Gemini stream carries, whose chunks inspect_ai joined into one reply.

    Args:
        chunks: The chunks as they came.
        joined: The reply they were joined into, in the API's own names.
    """
    said: dict[bool, list[str]] = {False: [], True: []}
    for number, chunk in enumerate(chunks):
        yield Place("", (number,), _but(chunk, "candidates"), number)
        for candidate in _objects(chunk.get("candidates")):
            yield Place("candidates[]", (number,), _but(candidate, "content"), number)
            content = candidate.get("content")
            if not isinstance(content, dict):
                continue
            entry = cast("dict[str, Any]", content)
            yield Place("candidates[].content", (number,), _but(entry, "parts"), number)
            for position, part in enumerate(_objects(entry.get("parts"))):
                text = part.get("text")
                if isinstance(text, str):
                    said[bool(part.get("thought"))].append(text)
                yield Place(
                    "candidates[].content.parts[]",
                    (number, position),
                    _but(part, "text"),
                    number,
                )
    # A text comes in pieces, whose places don't say which text each is of. So
    # what is looked for is each text as it was joined, and all of the pieces
    # together where the joined texts leave some of them out.
    for thought, pieces in said.items():
        kept = [
            part["text"]
            for candidate in _objects(joined.get("candidates"))
            for part in _objects(
                cast("dict[str, Any]", candidate.get("content") or {}).get("parts")
            )
            if isinstance(part.get("text"), str)
            and bool(part.get("thought")) == thought
        ]
        whole = "".join(pieces)
        for position, text in enumerate(kept if whole == "".join(kept) else [whole]):
            yield Place("candidates[].content.parts[].text", (thought, position), text)


def _which(index: object) -> str:
    # an index of whatever type a body gives it
    return repr(index)


def _but(value: dict[str, Any], *names: str) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key not in names}


def _objects(value: object) -> list[dict[str, Any]]:
    return [
        cast("dict[str, Any]", item)
        for item in cast("list[object]", value if isinstance(value, list) else [])
        if isinstance(item, dict)
    ]
