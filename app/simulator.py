"""Deterministic simulator provider.

It needs no key and spends no quota, so CI, load tests and the public demo
default all run against it. The same request and seed always produce the
same reply, which makes it usable as a contract-test fixture. It is not a
language model and its output is labelled as simulator output everywhere.

Behaviour rules, kept deliberately small and predictable:
- Plain chat echoes the last user message back in a fixed template.
- With tools, a forced tool_choice, or a last user message of the form
  "call <tool_name> {json}", returns one tool call with schema-shaped
  arguments. Once a tool result message is present, it answers with text.
- response_format json_object and json_schema return JSON built from the
  schema, so structured-output clients can be tested end to end.
- Embeddings are hash-derived unit vectors: identical text, identical
  vector; similar text is not meaningfully closer. They exist to exercise
  the API shape, not for retrieval quality.
"""
import hashlib
import json
import math
import re
import struct

from .schemas import ChatRequest

TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def count_tokens(text: str) -> int:
    """Rough local estimate. Provider usage settles real traffic later;
    this only sizes the simulator and pre-dispatch checks."""
    return max(1, len(TOKEN_RE.findall(text)))


def prompt_tokens(req: ChatRequest) -> int:
    total = 0
    for msg in req.messages:
        total += count_tokens(msg.content or "") + 4
    return total


def _schema_value(schema: dict, name: str = "value"):
    if "default" in schema:
        return schema["default"]
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type", "string")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "string")
    if kind == "object":
        props = schema.get("properties", {})
        required = schema.get("required", list(props))
        return {k: _schema_value(props.get(k, {}), k) for k in required}
    if kind == "array":
        return [_schema_value(schema.get("items", {}), name)]
    if kind == "integer":
        return int(schema.get("minimum", 1))
    if kind == "number":
        return float(schema.get("minimum", 1.0))
    if kind == "boolean":
        return True
    if kind == "null":
        return None
    return f"simulated {name}"


def _forced_tool(req: ChatRequest) -> tuple[str, dict] | None:
    if not req.tools:
        return None
    if any(m.role == "tool" for m in req.messages):
        return None
    names = [t.function.name for t in req.tools]
    choice = req.tool_choice
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name")
        if name in names:
            return name, {}
    last_user = next((m.content or "" for m in reversed(req.messages)
                      if m.role == "user"), "")
    match = re.match(r"\s*call\s+(\S+)\s*(\{.*\})?\s*$", last_user, re.DOTALL)
    if match and match.group(1) in names:
        args = {}
        if match.group(2):
            try:
                args = json.loads(match.group(2))
            except json.JSONDecodeError:
                args = {}
        return match.group(1), args
    if choice == "required":
        return names[0], {}
    return None


def complete(req: ChatRequest) -> dict:
    """Return {content, tool_calls, finish_reason} deterministically."""
    forced = _forced_tool(req)
    if forced:
        name, supplied = forced
        tool = next(t for t in req.tools if t.function.name == name)
        args = _schema_value(tool.function.parameters or {"type": "object"})
        if isinstance(args, dict):
            args.update(supplied)
        call_id = "call_" + hashlib.sha256(
            json.dumps([name, args], sort_keys=True).encode()).hexdigest()[:16]
        return {"content": None, "finish_reason": "tool_calls", "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, sort_keys=True)},
        }]}

    tool_result = next((m.content or "" for m in reversed(req.messages)
                        if m.role == "tool"), None)
    last_user = next((m.content or "" for m in reversed(req.messages)
                      if m.role == "user"), "")

    fmt = req.response_format
    if fmt and fmt.type == "json_schema" and fmt.json_schema:
        content = json.dumps(_schema_value(fmt.json_schema.schema_), sort_keys=True)
    elif fmt and fmt.type == "json_object":
        content = json.dumps({"result": last_user}, sort_keys=True)
    elif tool_result is not None:
        content = f"Simulator answer based on the tool result: {tool_result}"
    else:
        seed_note = f" (seed {req.seed})" if req.seed is not None else ""
        content = f"Simulator reply{seed_note}: {last_user}"

    stops = [req.stop] if isinstance(req.stop, str) else (req.stop or [])
    finish = "stop"
    for stop in stops:
        if stop and stop in content:
            content = content.split(stop)[0]
            break
    limit = req.output_limit
    if limit is not None and count_tokens(content) > limit:
        content = " ".join(content.split()[:limit])
        finish = "length"
    return {"content": content, "tool_calls": None, "finish_reason": finish}


EMBED_DIM = 384


def embed(text: str, dimensions: int | None = None) -> list[float]:
    dim = dimensions or EMBED_DIM
    values: list[float] = []
    counter = 0
    while len(values) < EMBED_DIM:
        digest = hashlib.sha256(f"{counter}:{text}".encode()).digest()
        values.extend(struct.unpack("<8I", digest))
        counter += 1
    vector = [(v / 2**32) * 2 - 1 for v in values[:EMBED_DIM]][:dim]
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [round(v / norm, 8) for v in vector]
