"""The parts of inspect_ai the sidecar needs that inspect_ai doesn't yet make public.

Every import of a private inspect_ai module in the sidecar is here and nowhere else, each beside the public function asked of inspect_ai in its place (design/sidecar.md, "Asked of inspect_ai"). When inspect_ai makes one public, it is swapped in here.
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any, cast

from inspect_ai.model import (
    ChatMessage,
    ContentData,
    ContentReasoning,
    GenerateConfig,
    Model,
    ModelUsage,
)
from inspect_ai.tool import (
    Tool,
    ToolCall,
    ToolCallView,
    ToolCallViewer,
    ToolChoice,
    ToolInfo,
)
from pydantic import JsonValue

from ._wire import UnreadableError

# A request offers the model every tool it declares. The agent bridge withholds
# the tools a provider runs unless its eval grants them, so here every one is
# granted: the sidecar reads a request, and leaves what it offers to the client.
_EVERY_PROVIDER: dict[str, Any] = {}


VIEWED_TOOLS = frozenset(
    {
        "agent_cancel",
        "agent_list",
        "agent_status",
        "agent_wait",
        "bash",
        "code_execution",
        "python",
        "think",
    }
)
"""The names of inspect_ai's own tools whose factory gives them a viewer.

A call is taken for one of inspect_ai's tools by the name the model sees, which the client chooses, so only these names are looked up. Looking up any other would make the sidecar build a tool of the client's choosing, and keep what it found for every name it is sent.
"""


def get_model_input_budget(model: Model, config: GenerateConfig | None = None) -> int:
    """How many input tokens a `generate` with `model` and `config` may send: its context window minus the output reserve. An unknown window falls back to 128k, with a warning.

    Asked of inspect_ai: a public way to read a model's input budget for `Host.score`.
    """
    from inspect_ai.model._model_info import (
        get_model_input_budget as _get_model_input_budget,
    )

    return _get_model_input_budget(model, config)


def connection_pool_key(model: Model) -> str:
    """Which connection pool inspect_ai gives the model's calls: two models with the same key share one pool, and one limit on their connections at once. A provider decides it, usually from its account and the model.

    Asked of inspect_ai: a public way to tell which models share a connection pool.
    """
    from inspect_ai.model._model import model_concurrency_key

    return model_concurrency_key(model.api)


@dataclass
class Billed:
    """What the provider billed for a model's calls within a `billing()` block, once it is left."""

    usage: ModelUsage | None = None
    """The calls' usage as inspect_ai counts it, or None where nothing was billed."""


@contextmanager
def billing(model: Model) -> Generator[Billed]:
    """Read what the provider billed for `model`'s calls in the block, as inspect_ai counts it.

    inspect_ai counts a call's usage, priced, in the dict bound to `model_usage_context_var`, which an eval binds. Where none is bound, as in the sidecar, it counts nothing: it reads the variable with a default of None, not the variable's own default. A reply from its cache isn't counted, and a call a fallback model served is priced at that model's rates. So the block binds a dict of its own, for inspect_ai to count the block's calls in, and `usage` is read from it once the block is left: it is None inside the block.

    Args:
        model: The model whose usage to read.

    Asked of inspect_ai: a public way to read what a model call was billed.
    """
    from inspect_ai.model._model import model_usage_context_var

    counted: dict[str, ModelUsage] = {}
    token = model_usage_context_var.set(counted)
    billed = Billed()
    try:
        yield billed
    finally:
        model_usage_context_var.reset(token)
        billed.usage = counted.get(str(model))


def tool_call_view(call: ToolCall, tool: str | None = None) -> ToolCallView:
    """The view Inspect makes of a call: the tool's own, or the default view.

    Asked of inspect_ai: a public way to make the default view of a tool call, and to find a registered tool's viewer.

    Args:
        call: The call.
        tool: The registry name of the tool called, where it is known, e.g. `inspect_ai/bash`. Its viewer makes the view, if it has one.
    """
    from inspect_ai.tool._tool_call import default_tool_call_viewer

    viewer = _viewer(tool) if tool is not None else None
    if viewer is not None:
        try:
            return viewer(call)
        except Exception:
            # a viewer written for another tool's arguments
            pass
    return default_tool_call_viewer(call)


@functools.lru_cache(maxsize=256)
def _viewer(tool: str) -> ToolCallViewer | None:
    # A tool's viewer is attached when its factory is called, so the tool is
    # made once, with no arguments. One that needs some has the default view.
    from inspect_ai._util.registry import (  # pyright: ignore[reportMissingTypeStubs]
        registry_info,
        registry_lookup,
    )
    from inspect_ai.tool._tool import TOOL_VIEWER

    factory = registry_lookup("tool", tool)
    if not callable(factory):
        return None
    try:
        made = factory()
    except Exception:
        return None
    viewer = registry_info(made).metadata.get(TOOL_VIEWER)
    return cast(ToolCallViewer, viewer) if callable(viewer) else None


# where inspect_ai's providers note what a message can't hold: each module
# with the name of its context variable and of the class it holds
_NOTED = (
    (
        "inspect_ai.model._openai_responses",
        "_openai_assistant_internal",
        "_AssistantInternal",
    ),
    (
        "inspect_ai.model._providers.anthropic",
        "_anthropic_assistant_internal",
        "_AssistantInternal",
    ),
)


@dataclass
class Noted:
    """What inspect_ai's converters noted within a `noting()` block, once it is left."""

    value: JsonValue | None = None


@contextmanager
def noting(start: JsonValue | None = None) -> Generator[Noted]:
    """Give inspect_ai's converters a place of their own to note what a message can't hold.

    The Anthropic and OpenAI Responses converters note each provider item an Inspect message can't hold, such as a tool call as the provider wrote it, so that a message written back puts the item back as it was. They note it in state that inspect_ai gives each sample. The sidecar runs no sample, so without this every conversion in the process would share one place, and a call id that two runs both use would put one run's call into the other's request.

    Args:
        start: What an earlier block noted, for the converters to start from. They start from nothing if it is None.

    Asked of inspect_ai: a public way to run its converters with state of their own.
    """
    from inspect_ai.model._assistant_internal import (
        dump_sample_assistant_internal,
        init_sample_assistant_internal,
    )

    bound: list[tuple[ContextVar[Any], Token[Any]]] = []
    for module_name, variable_name, class_name in _NOTED:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            # that provider's SDK isn't installed, so nothing is noted for it
            continue
        variable = cast("ContextVar[Any]", getattr(module, variable_name))
        bound.append((variable, variable.set(getattr(module, class_name)())))
    noted = Noted()
    try:
        if start is not None:
            init_sample_assistant_internal(start)
        yield noted
        noted.value = dump_sample_assistant_internal()
    finally:
        for variable, token in reversed(bound):
            variable.reset(token)


def is_assistant_item(item: dict[str, Any]) -> bool:
    """Whether inspect_ai's Responses reader takes an input item for part of an assistant's turn, as it gathers a turn's items until another item ends it.

    Asked of inspect_ai: a public way to tell which Responses input items belong to an assistant's turn.
    """
    from inspect_ai.model._openai_responses import is_assistant_message_param

    return is_assistant_message_param(cast(Any, item))


def internal_key(value: object) -> str:
    """An `internal` value written as inspect_ai writes one to compare it."""
    from inspect_ai._util.json import to_json_str_safe

    return to_json_str_safe(value)


def internal_values(text: str) -> list[str]:
    """The `<content-internal>` values a text carries, as inspect_ai's readers read them, each written as `internal_key` writes it.

    Asked of inspect_ai: a public reader of `<content-internal>` spans.
    """
    from inspect_ai.model._internal import (
        CONTENT_INTERNAL_TAG,
        parse_content_with_internal_blocks,
    )

    return [
        internal_key(block.internal)
        for block in parse_content_with_internal_blocks(text, CONTENT_INTERNAL_TAG)
        if block.internal is not None
    ]


async def anthropic_message(message: ChatMessage) -> dict[str, Any]:
    """A message written in Anthropic's Messages format, as inspect_ai's provider writes it.

    Asked of inspect_ai: a public function that writes a message in Anthropic's format, as there is for OpenAI's.
    """
    from inspect_ai.model._providers.anthropic import (  # pyright: ignore[reportMissingTypeStubs]
        message_param,
    )

    return cast("dict[str, Any]", await message_param(message))


def anthropic_fallback(block: object) -> ContentData:
    """What inspect_ai's converter makes of a `fallback` block of an Anthropic reply, which it takes in the block's place.

    Asked of inspect_ai: that a reply's blocks before a `fallback` block be kept, marked as declined.
    """
    from inspect_ai.model._providers.anthropic import (  # pyright: ignore[reportMissingTypeStubs]
        _content_data_for_fallback,  # pyright: ignore[reportPrivateUsage]
    )

    return _content_data_for_fallback(block)


def anthropic_offered(
    request: dict[str, Any],
) -> tuple[list[ToolInfo], ToolChoice | None, GenerateConfig]:
    """The tools, tool choice and configuration an Anthropic Messages request sends the model.

    Asked of inspect_ai: public functions that read these from a request in each provider's format.
    """
    from inspect_ai.agent._bridge.anthropic_api_impl import (
        generate_config_from_anthropic,
        tool_choice_from_anthropic_tool_choice,
        tools_from_anthropic_tools,
    )

    def read(declaration: Any) -> list[ToolInfo | Tool]:
        return tools_from_anthropic_tools(
            [declaration],
            None,
            cast(Any, _EVERY_PROVIDER),
            cast(Any, _EVERY_PROVIDER),
            allow_remote_mcp=True,
        )

    def read_servers(servers: Any) -> list[ToolInfo | Tool]:
        return tools_from_anthropic_tools(
            None,
            servers,
            cast(Any, _EVERY_PROVIDER),
            cast(Any, _EVERY_PROVIDER),
            allow_remote_mcp=True,
        )

    servers = request.get("mcp_servers")
    return (
        [
            *_readable("anthropic", request.get("tools"), read),
            *_readable("anthropic", [servers] if servers else [], read_servers),
        ],
        tool_choice_from_anthropic_tool_choice(request.get("tool_choice")),
        generate_config_from_anthropic(request),
    )


def chat_offered(
    request: dict[str, Any],
) -> tuple[list[ToolInfo], ToolChoice | None, GenerateConfig]:
    """The tools, tool choice and configuration an OpenAI Chat Completions request sends the model.

    Asked of inspect_ai: as for `anthropic_offered`.
    """
    from inspect_ai.agent._bridge.completions import (
        generate_config_from_openai_completions,
        tool_choice_from_openai_tool_choice,
        tools_from_openai_tools,
    )

    return (
        _readable(
            "openai-chat",
            request.get("tools"),
            lambda declaration: list(tools_from_openai_tools([declaration])),
        ),
        tool_choice_from_openai_tool_choice(request.get("tool_choice")),
        generate_config_from_openai_completions(request),
    )


def responses_offered(
    request: dict[str, Any],
) -> tuple[list[ToolInfo], ToolChoice | None, GenerateConfig]:
    """The tools, tool choice and configuration an OpenAI Responses request sends the model.

    Asked of inspect_ai: as for `anthropic_offered`.
    """
    from inspect_ai.agent._bridge.responses_impl import (
        generate_config_from_openai_responses,
        tool_choice_from_responses_tool_choice,
        tools_from_responses_tool,
    )

    def read(declaration: Any) -> list[ToolInfo | Tool]:
        # a kind inspect_ai doesn't know is left out here, with its own
        # warning, and _readable() refuses the request for it
        return tools_from_responses_tool(
            declaration,
            cast(Any, _EVERY_PROVIDER),
            cast(Any, _EVERY_PROVIDER),
            allow_remote_mcp=True,
        )

    return (
        _readable("openai-responses", _responses_tools(request), read),
        tool_choice_from_responses_tool_choice(request.get("tool_choice")),
        generate_config_from_openai_responses(request),
    )


def google_offered(
    request: dict[str, Any],
) -> tuple[list[ToolInfo], ToolChoice | None, GenerateConfig]:
    """The tools, tool choice and configuration a Gemini `generateContent` request sends the model.

    Asked of inspect_ai: as for `anthropic_offered`.
    """
    from inspect_ai.agent._bridge.google_api_impl import (
        generate_config_from_google,
        tool_choice_from_google_tool_config,
        tools_from_google_tools,
    )

    def read(declaration: Any) -> list[ToolInfo | Tool]:
        return tools_from_google_tools(
            [declaration], cast(Any, _EVERY_PROVIDER), cast(Any, _EVERY_PROVIDER)
        )

    return (
        _readable("google", request.get("tools"), read),
        tool_choice_from_google_tool_config(request.get("toolConfig")),
        generate_config_from_google(request.get("generationConfig", {})),
    )


async def google_contents(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    """Messages written as the `contents` of a Gemini request, as inspect_ai's Google provider writes them, in the API's JSON.

    Asked of inspect_ai: a public function that writes messages in Gemini's format, as there is for OpenAI's.
    """
    from inspect_ai.model._providers.google import (  # pyright: ignore[reportMissingTypeStubs]
        as_chat_messages,
    )

    contents = await as_chat_messages(_google_client(), list(messages))
    return [
        content.model_dump(mode="json", by_alias=True, exclude_none=True)
        for content in contents
    ]


@functools.cache
def _google_client() -> Any:
    # inspect_ai's writer asks its client only to upload media that it can't
    # send inline, so this one sends nothing anywhere
    from google.genai.client import Client
    from google.genai.types import HttpOptions

    return Client(
        api_key="unused", http_options=HttpOptions(base_url="http://sidecar.invalid")
    )


async def google_streamed(chunks: Iterable[Any]) -> tuple[Any, bool]:
    """The response that a Gemini reply stream's chunks make, as inspect_ai's Google provider joins them, and whether the stream finished with a finish reason or prompt feedback. The response is None for a stream of no chunks.

    Asked of inspect_ai: a public function that turns a provider's stream events into a `ModelOutput` (design/sidecar.md, "Asked of inspect_ai").
    """
    from inspect_ai.model._providers.google import (  # pyright: ignore[reportMissingTypeStubs]
        _StreamedLeg,  # pyright: ignore[reportPrivateUsage]
    )

    leg = _StreamedLeg()
    for chunk in chunks:
        await leg.add(chunk)
    return leg.response(cut_off=False, continued=False), leg.finished


def google_anchored_call(content: object) -> str | None:
    """The id of the call that a content item of a Gemini reply's message stands for, where inspect_ai's reader made the item to keep the call's place and thought signature, or None.

    Asked of inspect_ai: a public way to tell which reasoning items of a Gemini message belong to a call.
    """
    from inspect_ai.model._providers._google_reasoning import (  # pyright: ignore[reportMissingTypeStubs]
        GEMINI_FUNCTION_CALL_ID_KEY,
    )

    if not isinstance(content, ContentReasoning) or not isinstance(
        content.internal, dict
    ):
        return None
    id = cast("dict[str, Any]", content.internal).get(GEMINI_FUNCTION_CALL_ID_KEY)
    return id if isinstance(id, str) else None


def _responses_tools(request: dict[str, Any]) -> list[Any]:
    # A client can declare tools in `additional_tools` items of its input,
    # rather than or as well as in `tools`. They are offered the model just
    # the same, so they are merged as inspect_ai's bridge merges them, in
    # inspect_responses_api_request_impl() in its
    # src/inspect_ai/agent/_bridge/responses_impl.py.
    declared: object = request.get("tools")
    tools = list(cast("list[Any]", declared)) if isinstance(declared, list) else []
    known = {_key(tool) for tool in tools}
    entries: object = request.get("input")
    for entry in cast("list[object]", entries if isinstance(entries, list) else []):
        if not (
            isinstance(entry, dict)
            and cast("dict[str, Any]", entry).get("type") == "additional_tools"
        ):
            continue
        added: object = cast("dict[str, Any]", entry).get("tools")
        for tool in cast("list[Any]", added if isinstance(added, list) else []):
            if _key(tool) not in known:
                known.add(_key(tool))
                tools.append(tool)
    return tools


def _key(declaration: object) -> tuple[object, object]:
    if not isinstance(declaration, dict):
        return (None, None)
    found = cast("dict[str, Any]", declaration)
    return (found.get("type"), found.get("name"))


# what a function that declares no parameters takes
_NO_PARAMETERS: dict[str, Any] = {"type": "object", "properties": {}}


def _filled(api: str, declaration: object) -> object:
    # A provider lets a tool declaration leave out some fields that
    # inspect_ai's bridge readers index, so they are filled in here with what
    # leaving them out means: no description, no parameters, any of an MCP
    # server's tools, no headers, and input of any text.
    if not isinstance(declaration, dict):
        return declaration
    found = cast("dict[str, Any]", declaration)
    kind = found.get("type")
    if api == "openai-chat":
        function: object = found.get("function")
        if kind == "function" and isinstance(function, dict):
            return found | {
                "function": {"description": "", "parameters": _NO_PARAMETERS}
                | cast("dict[str, Any]", function)
            }
    elif api == "anthropic":
        if "input_schema" in found:
            return {"description": ""} | found
    elif api == "google":
        functions: object = found.get("functionDeclarations")
        if isinstance(functions, list):
            return found | {
                "functionDeclarations": [
                    _google_function(function)
                    for function in cast("list[object]", functions)
                ]
            }
    elif kind == "function":
        return {"description": "", "parameters": _NO_PARAMETERS} | found
    elif kind == "custom":
        return {"description": "", "format": {"type": "text"}} | found
    elif kind == "mcp":
        return {"allowed_tools": None, "headers": None} | found
    elif kind == "namespace":
        # a namespace holds tools of its own, which are read the same way
        inner: object = found.get("tools")
        if isinstance(inner, list):
            return found | {
                "tools": [_filled(api, tool) for tool in cast("list[object]", inner)]
            }
    return found


def _google_function(declaration: object) -> object:
    # Gemini's own schema dialect, in `parameters`, names its types in upper
    # case, as `OBJECT`, where JSON Schema, in `parametersJsonSchema`, and
    # inspect_ai's reader name them in lower case
    if not isinstance(declaration, dict):
        return declaration
    found = {"description": ""} | cast("dict[str, Any]", declaration)
    if "parameters" in found:
        found["parameters"] = _lower_types(found["parameters"])
    return found


def _lower_types(schema: object) -> object:
    if isinstance(schema, list):
        return [_lower_types(item) for item in cast("list[object]", schema)]
    if not isinstance(schema, dict):
        return schema
    return {
        key: value.lower()
        if key == "type" and isinstance(value, str)
        else _lower_types(value)
        for key, value in cast("dict[str, object]", schema).items()
    }


def _complete(api: str, declaration: object) -> object:
    # A Responses declaration of a provider's tool can give the model content
    # of its own that inspect_ai's readers leave out: an MCP server's
    # description, and the files a code interpreter's container holds, or
    # the container itself where it is one the provider keeps. Such a
    # declaration can't be read whole.
    if api != "openai-responses" or not isinstance(declaration, dict):
        return declaration
    found = cast("dict[str, Any]", declaration)
    container: object = found.get("container")
    if (found.get("type") == "mcp" and found.get("server_description")) or (
        found.get("type") == "code_interpreter"
        and (
            (
                isinstance(container, dict)
                and bool(cast("dict[str, Any]", container).get("file_ids"))
            )
            # a container the provider keeps, named by its id, with whatever
            # files and state it holds
            or (isinstance(container, str) and container != "auto")
        )
    ):
        raise UnreadableError(
            f"The request offers a tool with content that would not be read: {api} {_kind(found)}."
        )
    return found


def _readable(
    api: str,
    declarations: object,
    read: Callable[[Any], Sequence[ToolInfo | Tool]],
) -> list[ToolInfo]:
    # A declaration that can't be read makes the request unreadable, rather
    # than a step being told the model is offered fewer tools than it is.
    # inspect_ai's readers raise on some kinds they don't know, and leave
    # others out with a warning of their own.
    from inspect_ai.tool._tool_util import tool_to_tool_info

    tools: list[ToolInfo] = []
    for declaration in cast("list[Any]", declarations or []):
        try:
            read_ = [
                tool if isinstance(tool, ToolInfo) else tool_to_tool_info(tool)
                for tool in read(_filled(api, _complete(api, declaration)))
            ]
        except UnreadableError:
            raise
        except Exception as ex:
            raise UnreadableError(
                f"The request offers a tool that can't be read: {api} {_kind(declaration)}."
            ) from ex
        if len(read_) < _declared(api, declaration):
            raise UnreadableError(
                f"The request offers a tool that can't be read: {api} {_kind(declaration)}."
            )
        tools.extend(read_)
    return tools


def _declared(api: str, declaration: object) -> int:
    # the tools in a declaration: a namespace's reader leaves out any of its
    # tools it doesn't know, with a warning of its own, and a Gemini tool can
    # declare functions and several of the provider's own tools at once, of
    # which the reader reads only the first kind
    if isinstance(declaration, dict):
        found = cast("dict[str, Any]", declaration)
        if api == "google":
            functions: object = found.get("functionDeclarations")
            listed = cast(
                "list[object]", functions if isinstance(functions, list) else []
            )
            return len(listed) + len(found.keys() - {"functionDeclarations"})
        if found.get("type") == "namespace" and isinstance(found.get("tools"), list):
            return len(cast("list[object]", found["tools"]))
    return 1


def _kind(declaration: object) -> str:
    if isinstance(declaration, list):
        return "mcp_servers"
    if isinstance(declaration, dict):
        found = cast("dict[str, Any]", declaration)
        if "type" not in found and len(found) == 1:
            # a Gemini tool, named by the one field it declares
            return next(iter(found))
        return str(found.get("type", "custom"))
    return type(declaration).__name__
