"""OpenAI-compatible gateway API.

Current surface: chat completions, embeddings, model list and health,
served by the deterministic simulator provider. Auth, budgets, caching
and real provider adapters build on this contract, so the shapes here are
the compatibility promise: aliases in, served model disclosed, unknown
fields rejected, capability failures before any quota is spent.
"""
import asyncio
import base64
import json
import os
import re
import struct
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from . import simulator
from .config import ALIASES, Alias
from .errors import GatewayError, error_body, gateway_error_handler, invalid
from .schemas import ChatRequest, EmbeddingRequest

app = FastAPI(title="LLM Gateway", version="0.1.0")
app.add_exception_handler(GatewayError, gateway_error_handler)

REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    incoming = request.headers.get("x-request-id", "")
    request.state.request_id = incoming if REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
    response = await call_next(request)
    response.headers["x-request-id"] = request.state.request_id
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    param = ".".join(str(p) for p in first.get("loc", [])[1:]) or None
    err = invalid(first.get("msg", "invalid request"), param=param)
    return JSONResponse(status_code=400,
                        content=error_body(err, request.state.request_id),
                        headers={"x-request-id": request.state.request_id})


def resolve_alias(name: str) -> Alias:
    alias = ALIASES.get(name)
    if alias is None:
        raise GatewayError(404, f"model '{name}' not found",
                           "invalid_request_error", "model_not_found", "model")
    return alias


def check_capabilities(alias: Alias, req: ChatRequest) -> None:
    caps = alias.primary.capabilities
    if req.n != 1:
        raise invalid("only n=1 is supported", "capability_not_supported", "n")
    if req.tools and not caps.tools:
        raise invalid("tools are not supported by this model",
                      "capability_not_supported", "tools")
    fmt = req.response_format
    if fmt and fmt.type == "json_schema":
        if not fmt.json_schema:
            raise invalid("json_schema is required for json_schema format",
                          param="response_format.json_schema")
        if fmt.json_schema.strict and not caps.strict_schema:
            raise invalid("strict schema is not supported by this model",
                          "capability_not_supported", "response_format")
    if req.output_limit and req.output_limit > caps.max_output_tokens:
        raise invalid(f"max output tokens exceed the model limit of "
                      f"{caps.max_output_tokens}", "capability_not_supported",
                      "max_tokens")
    if simulator.prompt_tokens(req) > caps.context_tokens:
        raise invalid("prompt exceeds the model context limit",
                      "context_length_exceeded", "messages")


def fault_injection(request: Request) -> str | None:
    """Simulator fault injection for tests. Off unless explicitly enabled,
    so a public deployment cannot be made to fail on demand."""
    if os.environ.get("GATEWAY_ALLOW_FAULT_INJECTION") != "1":
        return None
    return request.headers.get("x-simulator-fault")


def apply_fault(fault: str | None) -> None:
    if fault == "rate_limit":
        raise GatewayError(429, "simulator rate limit", "rate_limit_error",
                           "rate_limit_exceeded")
    if fault == "provider_error":
        raise GatewayError(502, "simulator provider error", "provider_error",
                           "provider_error")


def served_headers(alias: Alias) -> dict[str, str]:
    route = alias.primary
    return {"x-gateway-provider": route.provider,
            "x-gateway-served-model": route.model}


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/readyz")
async def readyz():
    return {"status": "ready", "providers": {"simulator": "up"}}


@app.get("/v1/models")
async def list_models():
    return {"object": "list", "data": [
        {"id": name, "object": "model", "created": 0, "owned_by": "gateway",
         "equivalence_class": alias.equivalence_class,
         "capabilities": vars(alias.primary.capabilities)}
        for name, alias in sorted(ALIASES.items())]}


@app.get("/v1/models/{model_id}")
async def get_model(model_id: str):
    alias = resolve_alias(model_id)
    return {"id": alias.name, "object": "model", "created": 0,
            "owned_by": "gateway", "equivalence_class": alias.equivalence_class,
            "capabilities": vars(alias.primary.capabilities)}


def usage(req: ChatRequest, result: dict) -> dict:
    prompt = simulator.prompt_tokens(req)
    completion_text = result["content"] or json.dumps(result["tool_calls"] or [])
    completion = simulator.count_tokens(completion_text)
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, request: Request):
    alias = resolve_alias(req.model)
    check_capabilities(alias, req)
    fault = fault_injection(request)
    apply_fault(fault)
    result = simulator.complete(req)
    completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())

    if not req.stream:
        message = {"role": "assistant", "content": result["content"]}
        if result["tool_calls"]:
            message["tool_calls"] = result["tool_calls"]
        body = {"id": completion_id, "object": "chat.completion",
                "created": created, "model": alias.primary.model,
                "choices": [{"index": 0, "message": message,
                             "finish_reason": result["finish_reason"]}],
                "usage": usage(req, result)}
        return JSONResponse(body, headers=served_headers(alias))

    include_usage = bool(req.stream_options and req.stream_options.include_usage)

    async def event_stream():
        def chunk(delta: dict, finish=None, usage_block=None) -> str:
            payload = {"id": completion_id, "object": "chat.completion.chunk",
                       "created": created, "model": alias.primary.model,
                       "choices": [{"index": 0, "delta": delta,
                                    "finish_reason": finish}]}
            if usage_block is not None:
                payload["usage"] = usage_block
            return f"data: {json.dumps(payload)}\n\n"

        sent = 0

        async def emit(text: str):
            nonlocal sent
            sent += 1
            if fault == "abort_after_2" and sent > 2:
                error = {"error": {"message": "simulator stream aborted",
                                   "type": "provider_error",
                                   "code": "stream_aborted", "param": None,
                                   "request_id": request.state.request_id}}
                yield f"data: {json.dumps(error)}\n\n"
                return
            yield text

        yield chunk({"role": "assistant", "content": ""})
        if result["tool_calls"]:
            for index, call in enumerate(result["tool_calls"]):
                yield chunk({"tool_calls": [{
                    "index": index, "id": call["id"], "type": "function",
                    "function": {"name": call["function"]["name"],
                                 "arguments": ""}}]})
                arguments = call["function"]["arguments"]
                for start in range(0, len(arguments), 12):
                    async for piece in emit(chunk({"tool_calls": [{
                            "index": index,
                            "function": {"arguments": arguments[start:start + 12]}}]})):
                        yield piece
                        if "stream_aborted" in piece:
                            return
        else:
            words = (result["content"] or "").split(" ")
            for i, word in enumerate(words):
                async for piece in emit(chunk(
                        {"content": word if i == 0 else " " + word})):
                    yield piece
                    if "stream_aborted" in piece:
                        return
                await asyncio.sleep(0)
        final_usage = usage(req, result) if include_usage else None
        yield chunk({}, finish=result["finish_reason"], usage_block=final_usage)
        yield "data: [DONE]\n\n"

    headers = {**served_headers(alias), "Cache-Control": "no-cache",
               "X-Accel-Buffering": "no"}
    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers=headers)


@app.post("/v1/embeddings")
async def embeddings(req: EmbeddingRequest):
    alias = resolve_alias(req.model)
    if not alias.primary.capabilities.embeddings:
        raise invalid("embeddings are not supported by this model",
                      "capability_not_supported", "model")
    inputs = [req.input] if isinstance(req.input, str) else req.input
    if not inputs or len(inputs) > 64 or any(len(t) > 8000 for t in inputs):
        raise invalid("input must be 1 to 64 strings of at most 8000 characters",
                      param="input")
    def encode(vector: list[float]):
        if req.encoding_format == "base64":
            return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode()
        return vector

    data = [{"object": "embedding", "index": i,
             "embedding": encode(simulator.embed(text, req.dimensions))}
            for i, text in enumerate(inputs)]
    tokens = sum(simulator.count_tokens(t) for t in inputs)
    body = {"object": "list", "data": data, "model": alias.primary.model,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}
    return JSONResponse(body, headers=served_headers(alias))
