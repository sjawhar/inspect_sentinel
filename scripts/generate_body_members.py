"""Write `tests/sidecar/data/body-members.json.gz`: for each string that a request or a reply of a provider's API can hold, by the provider's own document, the least one that holds it, with a marker there, and the same for each event of a reply's stream. Where the client or the model chooses the keys of an object, the marker is a key as well.

Write `src/inspect_sentinel/sidecar/member_names.json` as well: every name that each document gives a member.

`tests/sidecar/test_unread.py` reads each of them and looks for the marker in what the sentinels are given.

Run it when a provider's document changes: `python scripts/generate_body_members.py DOCUMENTS`, where the folder `DOCUMENTS` holds the files that `DOCUMENTS` below names: `scripts/mock-spec.json.gz` of anthropics/anthropic-sdk-python, `api_reference/openapi.transformed.yml` of openai/openai-python, and the discovery documents of generativelanguage.googleapis.com (`v1beta`) and aiplatform.googleapis.com (`v1`). Needs PyYAML.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

MARK = "zqMARKERzqMA"  # base64 too
OUT = Path(__file__).parent.parent / "tests/sidecar/data/body-members.json.gz"

NAMES = Path(__file__).parent.parent / "src/inspect_sentinel/sidecar/member_names.json"

DOCUMENTS = {
    "anthropic": "anthropic/mock-spec.json.gz",
    "openai": "openai/openapi.transformed.yml",
    "gemini": "google/generativelanguage.v1beta.json",
    "vertex": "google/aiplatform.v1.json",
}

# format, document, schema of the request, schema of the reply, schema of an
# event of its stream
FORMATS = (
    (
        "anthropic-messages",
        "anthropic",
        "BetaCreateMessageParams",
        "BetaMessage",
        "BetaMessageStreamEvent",
    ),
    (
        "openai-chat",
        "openai",
        "CreateChatCompletionRequest",
        "CreateChatCompletionResponse",
        "CreateChatCompletionStreamResponse",
    ),
    (
        "openai-responses",
        "openai",
        "CreateResponse",
        "Response",
        "ResponseStreamEvent",
    ),
    (
        "openai-responses-compact",
        "openai",
        "CompactResponseMethodPublicBody",
        "CompactResource",
        None,
    ),
    (
        "google-generate-content",
        "gemini",
        "GenerateContentRequest",
        "GenerateContentResponse",
        None,
    ),
    (
        "google-generate-content (Vertex AI)",
        "vertex",
        "GoogleCloudAiplatformV1GenerateContentRequest",
        "GoogleCloudAiplatformV1GenerateContentResponse",
        None,
    ),
)

# values that a schema leaves open and a reply can't
FIXED: dict[tuple[str, str], object] = {
    ("server_tool_use", "name"): "web_search",
    ("", "arguments"): "{}",
    ("function", "parameters"): {"type": "object", "properties": {}},
    ("", "mimeType"): "image/png",
}
# members of an event that hold the reply, or a part of it, which the test
# streams from the replies
PARTS = ("message", "response", "item", "content_block")
# strings that hold JSON, so the marker is a value of it
JSON_TEXT = ("arguments", "partial_json")

Path_ = tuple[str, ...]


class Document:
    def __init__(self, schemas: dict[str, Any]) -> None:
        self.schemas = schemas

    def resolved(self, schema: dict[str, Any]) -> dict[str, Any]:
        while "$ref" in schema:
            schema = self.schemas[schema["$ref"].rpartition("/")[2]]
        if "allOf" not in schema:
            return schema
        joined = {key: value for key, value in schema.items() if key != "allOf"}
        joined["properties"] = dict(joined.get("properties", {}))
        joined["required"] = list(joined.get("required", []))
        for part in map(self.resolved, schema["allOf"]):
            for key, value in part.items():
                if key == "properties":
                    joined["properties"] = value | joined["properties"]
                elif key == "required":
                    joined["required"] += value
                else:
                    joined.setdefault(key, value)
        return joined

    def alternatives(self, schema: dict[str, Any]) -> list[dict[str, Any]]:
        schema = self.resolved(schema)
        given = schema.get("anyOf") or schema.get("oneOf")
        if not given:
            return [schema]
        return [found for item in given for found in self.alternatives(item)]

    def least(self, schema: dict[str, Any], depth: int = 0) -> Any:
        """The least value of a schema."""
        schema = self.resolved(schema)
        if "const" in schema:
            return schema["const"]
        if schema.get("enum"):
            return schema["enum"][0]
        given = schema.get("anyOf") or schema.get("oneOf")
        if given:
            if any(self.resolved(item).get("type") == "null" for item in given):
                return None
            return self.least(given[0], depth + 1)
        kind = _kind(schema)
        if kind == "object" or "properties" in schema:
            if depth > 12:
                return {}
            properties = schema.get("properties", {})
            tag = _tag(self, schema)
            return {
                name: FIXED.get((tag, name))
                or FIXED.get(("", name))
                or self.least(properties[name], depth + 1)
                for name in schema.get("required", [])
                if name in properties
            }
        if kind == "array":
            return [self.least(schema["items"], depth + 1)] * schema.get("minItems", 0)
        return {"string": "x", "integer": 0, "number": 0, "boolean": False}.get(
            str(kind)
        )

    def strings(
        self, schema: dict[str, Any], path: Path_ = (), within: tuple[str, ...] = ()
    ) -> Iterator[tuple[Path_, Any]]:
        """Each string a value of the schema can hold: its path, and the value with the marker there."""
        name = schema.get("$ref")
        if name is not None:
            if name in within:
                return
            within = (*within, name)
        for form in self.alternatives(schema):
            kind = _kind(form)
            if kind == "string":
                # a value from a list, or a time, holds no text
                if not (
                    "const" in form
                    or form.get("enum")
                    or "time" in form.get("format", "")
                ):
                    yield (
                        path,
                        json.dumps({"a": MARK})
                        if path and path[-1] in JSON_TEXT
                        else MARK,
                    )
            elif kind == "array":
                for found, value in self.strings(form["items"], (*path, "[]"), within):
                    yield found, [value]
            elif kind == "object" or "properties" in form:
                base = self.least(form) or {}
                tag = _tag(self, form)
                here = (*path[:-1], f"{path[-1]}<{tag}>") if tag and path else path
                for key, item in form.get("properties", {}).items():
                    for found, value in self.strings(item, (*here, key), within):
                        yield found, base | {key: value}
                more = form.get("additionalProperties")
                if more in (True, {}) or (more is None and not form.get("properties")):
                    yield (*here, "*"), base | {"k": MARK}
                    if not form.get("properties"):
                        yield (*here, "*key"), base | {MARK: "x"}
                elif isinstance(more, dict):
                    for found, value in self.strings(more, (*here, "*"), within):
                        yield found, base | {"k": value}
                    yield (*here, "*key"), base | {MARK: self.least(more)}
            elif kind is None and "const" not in form and not form.get("enum"):
                yield path, MARK

    def names(self, schema: dict[str, Any], seen: set[str]) -> Iterator[str]:
        """Each name that the schema gives a member, at any depth."""
        ref = schema.get("$ref")
        if isinstance(ref, str):
            if ref not in seen:
                seen.add(ref)
                yield from self.names(self.schemas[ref.rpartition("/")[2]], seen)
            return
        yield from schema.get("properties", {})
        for key, value in schema.items():
            if key == "properties":
                parts = list(value.values())
            else:
                parts = value if isinstance(value, list) else [value]
            for part in parts:
                if isinstance(part, dict):
                    yield from self.names(part, seen)


def _kind(schema: dict[str, Any]) -> str | None:
    kind = schema.get("type")
    return (
        next(item for item in kind if item != "null")
        if isinstance(kind, list)
        else kind
    )


def _tag(document: Document, schema: dict[str, Any]) -> str:
    tag = document.resolved(schema.get("properties", {}).get("type", {}))
    values = [tag["const"]] if "const" in tag else tag.get("enum") or []
    return str(values[0]) if len(values) == 1 else ""


def _loaded(folder: Path) -> tuple[dict[str, Document], dict[str, str]]:
    documents: dict[str, Document] = {}
    digests: dict[str, str] = {}
    for name, file in DOCUMENTS.items():
        data = (folder / file).read_bytes()
        digests[file] = hashlib.sha256(data).hexdigest()
        text = gzip.decompress(data) if file.endswith(".gz") else data
        parsed = (
            yaml.load(text, yaml.CSafeLoader)
            if file.endswith(".yml")
            else json.loads(text)
        )
        documents[name] = Document(
            parsed["components"]["schemas"]
            if "components" in parsed
            else parsed["schemas"]
        )
    return documents, digests


def main() -> None:
    documents, digests = _loaded(Path(sys.argv[1]))
    formats: dict[str, dict[str, list[tuple[str, Any]]]] = {}
    named: dict[str, set[str]] = {}
    for name, document, request, reply, event in FORMATS:
        formats[name] = {
            kind: [
                (".".join(path), value)
                for path, value in documents[document].strings({"$ref": f"#/{schema}"})
                if kind != "events"
                or path[0].partition("<")[0] not in PARTS
                # the text of an `error` event, not a message
                or value.get("type") == "error"
            ]
            for kind, schema in (
                ("requests", request),
                ("replies", reply),
                ("events", event),
            )
            if schema is not None
        }
        provider = "google" if document in ("gemini", "vertex") else document
        for schema in filter(None, (request, reply, event)):
            named.setdefault(provider, set()).update(
                documents[document].names({"$ref": f"#/{schema}"}, set())
            )
        print(name, {kind: len(cases) for kind, cases in formats[name].items()})
    data = json.dumps(
        {"mark": MARK, "documents": digests, "formats": formats},
        separators=(",", ":"),
    ).encode()
    OUT.write_bytes(gzip.compress(data, mtime=0))
    NAMES.write_text(
        json.dumps({name: sorted(names) for name, names in named.items()}, indent=0)
        + "\n"
    )
    print(OUT, OUT.stat().st_size, {name: len(names) for name, names in named.items()})


if __name__ == "__main__":
    main()
