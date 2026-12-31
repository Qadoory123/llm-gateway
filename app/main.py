"""OpenAI-compatible gateway API.

Chat, embeddings, models and health, served by the deterministic
simulator for now. Virtual API keys, budgets, a usage ledger and rate
limits sit in front of dispatch. Auth is optional for local simulator
runs: with GATEWAY_AUTH_MODE=required every /v1 call needs a gateway
key, and with the default off mode anonymous simulator calls still
work but a presented gateway key is always checked and charged.
"""
import asyncio
import base64
import json
import logging
import os
import re
import struct
import threading
import time
import uuid
from datetime import datetime

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import select

from . import ledger, ratelimit, security, simulator
from .config import ALIASES, Alias
from .db import ApiKey, Tenant, get_session
from .errors import GatewayError, error_body, gateway_error_handler, invalid
from .schemas import BudgetUpdate, ChatRequest, EmbeddingRequest, KeyCreate, TenantCreate

logger = logging.getLogger("gateway")

app = FastAPI(title="LLM Gateway", version="0.2.0")
app.add_exception_handler(GatewayError, gateway_error_handler)

REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_idempotency_lock = threading.Lock()


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    incoming = request.headers.get("x-request-id", "")
    request.state.request_id = incoming if REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex
    response = await call_next(request)
    response.headers["x-request-id"] = request.state.request_id
    # Path and status only. Headers, prompts and keys are never logged.
    logger.info("%s %s %s", request.method, request.url.path, response.status_code)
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
    """Simulator faults for tests. Off unless explicitly enabled, so a
    public deployment cannot be made to fail on demand."""
    if os.environ.get("GATEWAY_ALLOW_FAULT_INJECTION") != "1":
        return None
    return request.headers.get("x-simulator-fault")


def served_headers(alias: Alias) -> dict[str, str]:
    route = alias.primary
    return {"x-gateway-provider": route.provider,
            "x-gateway-served-model": route.model}


def authenticate(request: Request, scope: str,
                 alias: str | None = None) -> security.AuthContext | None:
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if token.startswith(security.KEY_PREFIX):
        auth = security.verify_key(token)
        security.require_scope(auth, scope)
        if alias:
            security.require_model(auth, alias)
        return auth
    if os.environ.get("GATEWAY_AUTH_MODE") == "required":
        raise GatewayError(401, "a gateway API key is required",
                           "authentication_error", "missing_api_key")
    return None


def apply_rate_limits(request: Request, auth: security.AuthContext | None,
                      estimated_tokens: int) -> None:
    if auth is not None:
        rpm = auth.key.rpm_limit or int(os.environ.get("GATEWAY_DEFAULT_RPM", "60"))
        tpm = auth.key.tpm_limit or int(os.environ.get("GATEWAY_DEFAULT_TPM", "100000"))
        ratelimit.check_limits(f"key:{auth.key.id}", rpm, tpm, estimated_tokens)
    else:
        anon_rpm = int(os.environ.get("GATEWAY_ANON_RPM", "600"))
        client_ip = request.client.host if request.client else "unknown"
        ratelimit.check_limits(f"ip:{client_ip}", anon_rpm or None, None,
                               estimated_tokens)


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    return {"status": "ready", "providers": {"simulator": "up"},
            "auth_mode": os.environ.get("GATEWAY_AUTH_MODE", "off")}


@app.get("/v1/models")
def list_models(request: Request):
    authenticate(request, "chat")
    return {"object": "list", "data": [
        {"id": name, "object": "model", "created": 0, "owned_by": "gateway",
         "equivalence_class": alias.equivalence_class,
         "capabilities": vars(alias.primary.capabilities)}
        for name, alias in sorted(ALIASES.items())]}


@app.get("/v1/models/{model_id}")
def get_model(model_id: str, request: Request):
    authenticate(request, "chat")
    alias = resolve_alias(model_id)
    return {"id": alias.name, "object": "model", "created": 0,
            "owned_by": "gateway", "equivalence_class": alias.equivalence_class,
            "capabilities": vars(alias.primary.capabilities)}


def usage_block(prompt: int, completion: int) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion}


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest, request: Request):
    alias = resolve_alias(req.model)
    check_capabilities(alias, req)
    auth = authenticate(request, "chat", alias.name)
    idempotency_key = request.headers.get("idempotency-key")
    if idempotency_key and req.stream:
        raise invalid("Idempotency-Key is not supported for streaming requests",
                      param="Idempotency-Key")
    if idempotency_key and auth is None:
        raise invalid("Idempotency-Key needs an authenticated request",
                      param="Idempotency-Key")
    if idempotency_key:
        # Serialise duplicates in this process so a concurrent retry
        # replays the settled response instead of charging twice. The
        # database unique constraint covers other processes.
        with _idempotency_lock:
            return _chat(req, request, alias, auth, idempotency_key)
    return _chat(req, request, alias, auth, None)


def _chat(req: ChatRequest, request: Request, alias: Alias,
          auth: security.AuthContext | None, idempotency_key: str | None):
    prompt = simulator.prompt_tokens(req)
    output_cap = req.output_limit or alias.primary.capabilities.max_output_tokens
    digest = ledger.body_hash(req.model_dump(mode="json", by_alias=True,
                                             exclude_none=True))
    if auth is not None and idempotency_key:
        replay = ledger.find_replay(auth, idempotency_key, digest)
        if replay is not None:
            return JSONResponse(replay, headers={
                **served_headers(alias), "x-idempotent-replay": "true"})

    apply_rate_limits(request, auth, prompt + output_cap)

    request_id = None
    if auth is not None:
        worst_case = ledger.price(alias.primary.model, prompt, output_cap)
        request_id = ledger.reserve(auth, alias.name, alias.primary.provider,
                                    alias.primary.model, worst_case,
                                    idempotency_key, digest, prompt)

    fault = fault_injection(request)
    if fault in ("rate_limit", "provider_error"):
        if request_id:
            ledger.release(request_id, detail=f"simulator fault {fault}")
        if fault == "rate_limit":
            raise GatewayError(429, "simulator rate limit", "rate_limit_error",
                               "rate_limit_exceeded")
        raise GatewayError(502, "simulator provider error", "provider_error",
                           "provider_error")

    result = simulator.complete(req)
    completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())
    completion_text = result["content"] or json.dumps(result["tool_calls"] or [])
    completion = simulator.count_tokens(completion_text)

    if not req.stream:
        message = {"role": "assistant", "content": result["content"]}
        if result["tool_calls"]:
            message["tool_calls"] = result["tool_calls"]
        body = {"id": completion_id, "object": "chat.completion",
                "created": created, "model": alias.primary.model,
                "choices": [{"index": 0, "message": message,
                             "finish_reason": result["finish_reason"]}],
                "usage": usage_block(prompt, completion)}
        if request_id:
            actual = ledger.price(alias.primary.model, prompt, completion)
            ledger.settle(request_id, completion, actual, response=body)
        return JSONResponse(body, headers=served_headers(alias))

    include_usage = bool(req.stream_options and req.stream_options.include_usage)

    async def event_stream():
        def chunk(delta: dict, finish=None, usage=None) -> str:
            payload = {"id": completion_id, "object": "chat.completion.chunk",
                       "created": created, "model": alias.primary.model,
                       "choices": [{"index": 0, "delta": delta,
                                    "finish_reason": finish}]}
            if usage is not None:
                payload["usage"] = usage
            return f"data: {json.dumps(payload)}\n\n"

        sent = 0
        sent_text = ""
        aborted = False

        def abort_error() -> str:
            error = {"error": {"message": "simulator stream aborted",
                               "type": "provider_error",
                               "code": "stream_aborted", "param": None,
                               "request_id": request.state.request_id}}
            return f"data: {json.dumps(error)}\n\n"

        yield chunk({"role": "assistant", "content": ""})
        if result["tool_calls"]:
            for index, call in enumerate(result["tool_calls"]):
                yield chunk({"tool_calls": [{
                    "index": index, "id": call["id"], "type": "function",
                    "function": {"name": call["function"]["name"],
                                 "arguments": ""}}]})
                arguments = call["function"]["arguments"]
                for start in range(0, len(arguments), 12):
                    sent += 1
                    if fault == "abort_after_2" and sent > 2:
                        aborted = True
                        yield abort_error()
                        break
                    piece = arguments[start:start + 12]
                    sent_text += piece
                    yield chunk({"tool_calls": [{
                        "index": index, "function": {"arguments": piece}}]})
                if aborted:
                    break
        else:
            words = (result["content"] or "").split(" ")
            for i, word in enumerate(words):
                sent += 1
                if fault == "abort_after_2" and sent > 2:
                    aborted = True
                    yield abort_error()
                    break
                piece = word if i == 0 else " " + word
                sent_text += piece
                yield chunk({"content": piece})
                await asyncio.sleep(0)

        if request_id:
            # Partial output settles once, for what was actually sent.
            partial = simulator.count_tokens(sent_text) if sent_text else 0
            settled_tokens = partial if aborted else completion
            actual = ledger.price(alias.primary.model, prompt, settled_tokens)
            ledger.settle(request_id, settled_tokens, actual,
                          outcome="aborted" if aborted else "ok")
        if aborted:
            return
        final_usage = usage_block(prompt, completion) if include_usage else None
        yield chunk({}, finish=result["finish_reason"], usage=final_usage)
        yield "data: [DONE]\n\n"

    headers = {**served_headers(alias), "Cache-Control": "no-cache",
               "X-Accel-Buffering": "no"}
    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers=headers)


@app.post("/v1/embeddings")
def embeddings(req: EmbeddingRequest, request: Request):
    alias = resolve_alias(req.model)
    if not alias.primary.capabilities.embeddings:
        raise invalid("embeddings are not supported by this model",
                      "capability_not_supported", "model")
    auth = authenticate(request, "embeddings", alias.name)
    inputs = [req.input] if isinstance(req.input, str) else req.input
    if not inputs or len(inputs) > 64 or any(len(t) > 8000 for t in inputs):
        raise invalid("input must be 1 to 64 strings of at most 8000 characters",
                      param="input")
    tokens = sum(simulator.count_tokens(t) for t in inputs)
    apply_rate_limits(request, auth, tokens)

    request_id = None
    if auth is not None:
        digest = ledger.body_hash(req.model_dump(mode="json", exclude_none=True))
        amount = ledger.price(alias.primary.model, tokens, 0)
        request_id = ledger.reserve(auth, alias.name, alias.primary.provider,
                                    alias.primary.model, amount, None, digest,
                                    tokens)

    def encode(vector: list[float]):
        if req.encoding_format == "base64":
            return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode()
        return vector

    data = [{"object": "embedding", "index": i,
             "embedding": encode(simulator.embed(text, req.dimensions))}
            for i, text in enumerate(inputs)]
    body = {"object": "list", "data": data, "model": alias.primary.model,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}
    if request_id:
        ledger.settle(request_id, 0,
                      ledger.price(alias.primary.model, tokens, 0))
    return JSONResponse(body, headers=served_headers(alias))


@app.get("/v1/usage")
def usage(request: Request):
    auth = authenticate(request, "usage")
    if auth is None:
        raise GatewayError(401, "a gateway API key is required",
                           "authentication_error", "missing_api_key")
    summary = ledger.usage_summary(auth.tenant.id, auth.key.id)
    summary["budget_microunits"] = auth.key.budget_microunits
    summary["tenant_budget_microunits"] = auth.tenant.budget_microunits
    summary["recent_requests"] = ledger.recent_requests(auth.tenant.id)
    return summary


# Admin. Separate token, never a tenant key.

@app.post("/admin/tenants", status_code=201)
def admin_create_tenant(body: TenantCreate, request: Request):
    security.check_admin(request.headers.get("authorization"))
    tenant = security.create_tenant(body.name, body.budget_microunits)
    return {"id": tenant.id, "name": tenant.name,
            "budget_microunits": tenant.budget_microunits}


@app.get("/admin/tenants")
def admin_list_tenants(request: Request):
    security.check_admin(request.headers.get("authorization"))
    with get_session() as session:
        rows = session.scalars(select(Tenant)).all()
        return {"data": [{"id": row.id, "name": row.name,
                          "budget_microunits": row.budget_microunits}
                         for row in rows]}


@app.post("/admin/tenants/{tenant_id}/budget")
def admin_set_budget(tenant_id: str, body: BudgetUpdate, request: Request):
    security.check_admin(request.headers.get("authorization"))
    with get_session() as session:
        tenant = session.get(Tenant, tenant_id)
        if tenant is None:
            raise GatewayError(404, "tenant not found", "invalid_request_error",
                               "tenant_not_found", "tenant_id")
        tenant.budget_microunits = body.budget_microunits
        session.commit()
        return {"id": tenant.id, "budget_microunits": tenant.budget_microunits}


@app.post("/admin/tenants/{tenant_id}/keys", status_code=201)
def admin_issue_key(tenant_id: str, body: KeyCreate, request: Request):
    security.check_admin(request.headers.get("authorization"))
    expires = None
    if body.expires_at:
        try:
            expires = datetime.fromisoformat(body.expires_at)
        except ValueError:
            raise invalid("expires_at must be an ISO 8601 datetime",
                          param="expires_at")
    full_key, record = security.issue_key(
        tenant_id, name=body.name, scopes=body.scopes, models=body.models,
        budget_microunits=body.budget_microunits, rpm_limit=body.rpm_limit,
        tpm_limit=body.tpm_limit, expires_at=expires)
    # Shown once. Only the prefix and hash are stored.
    return {"api_key": full_key, "key": security.key_view(record)}


@app.get("/admin/tenants/{tenant_id}/keys")
def admin_list_keys(tenant_id: str, request: Request):
    security.check_admin(request.headers.get("authorization"))
    with get_session() as session:
        rows = session.scalars(select(ApiKey).where(
            ApiKey.tenant_id == tenant_id)).all()
        return {"data": [security.key_view(row) for row in rows]}


@app.post("/admin/keys/{key_id}/revoke")
def admin_revoke_key(key_id: str, request: Request):
    security.check_admin(request.headers.get("authorization"))
    with get_session() as session:
        record = session.get(ApiKey, key_id)
        if record is None:
            raise GatewayError(404, "key not found", "invalid_request_error",
                               "key_not_found", "key_id")
        record.revoked = True
        session.commit()
        return security.key_view(record)


@app.post("/admin/keys/{key_id}/rotate", status_code=201)
def admin_rotate_key(key_id: str, request: Request):
    """Issue a replacement with the same settings and revoke the old key
    straight away. There is no overlap window."""
    security.check_admin(request.headers.get("authorization"))
    with get_session() as session:
        old = session.get(ApiKey, key_id)
        if old is None:
            raise GatewayError(404, "key not found", "invalid_request_error",
                               "key_not_found", "key_id")
        settings = {
            "name": old.name,
            "scopes": [s for s in old.scopes.split(",") if s],
            "models": [m for m in old.models.split(",") if m],
            "budget_microunits": old.budget_microunits,
            "rpm_limit": old.rpm_limit, "tpm_limit": old.tpm_limit,
            "expires_at": old.expires_at}
        tenant_id = old.tenant_id
        old.revoked = True
        session.commit()
    full_key, record = security.issue_key(tenant_id, **settings)
    return {"api_key": full_key, "key": security.key_view(record)}
