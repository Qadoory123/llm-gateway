"""OpenAI-compatible gateway API.

Chat, embeddings, models and health. The deterministic simulator is
the default and needs no key. The demo alias can call real free
providers inside a hard daily budget, and a visitor can bring their
own provider key for one request. Virtual API keys, budgets, a usage
ledger and rate limits sit in front of dispatch. Auth is optional for
local simulator runs: with GATEWAY_AUTH_MODE=required every /v1 call
needs a gateway key, except a visitor-key call, and with the default
off mode anonymous simulator calls still work but a presented gateway
key is always checked and charged.
"""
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
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from sqlalchemy import select

from . import cache, demo, demo_page, ledger, providers, ratelimit, routing, security, simulator
from .config import ALIASES, SIMULATOR_ROUTE, Alias
from .db import ApiKey, Tenant, get_session
from .errors import GatewayError, error_body, gateway_error_handler, invalid
from .schemas import (
    BudgetUpdate,
    CachePurge,
    ChatRequest,
    EmbeddingRequest,
    KeyCreate,
    KillSwitchUpdate,
    TenantCreate,
)

logger = logging.getLogger("gateway")

app = FastAPI(title="LLM Gateway", version="0.4.0")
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
    if req.seed is not None and not caps.seed:
        raise invalid("seed is not supported by this model",
                      "capability_not_supported", "seed")
    if req.stream and not caps.streaming:
        raise invalid("streaming is not supported by this model",
                      "capability_not_supported", "stream")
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


def client_ip(request: Request) -> str:
    # Forwarded headers are only trusted when the deployment says a
    # proxy sets them. Otherwise any visitor could invent an address
    # and walk around the per-visitor demo cap.
    if os.environ.get("GATEWAY_TRUST_PROXY") == "1":
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


BYOK_PROVIDERS = ("workers_ai", "groq", "openrouter")


def byok_from_headers(request: Request) -> tuple[str | None, str | None]:
    """A visitor's own provider key, for this request only.

    The provider is picked from a fixed list and maps to a fixed host
    in app/providers.py. There is no base URL input. The key is never
    stored, logged or put in the ledger, and it goes out of scope with
    the request.
    """
    provider = request.headers.get("x-gateway-byok-provider")
    key = request.headers.get("x-gateway-byok-key")
    if provider is None and key is None:
        return None, None
    if not provider or not key:
        raise invalid("visitor key needs both provider and key headers",
                      param="x-gateway-byok-provider")
    if provider not in BYOK_PROVIDERS:
        raise invalid(f"visitor keys are not accepted for {provider}",
                      "capability_not_supported", "x-gateway-byok-provider")
    if len(key) < 8 or len(key) > 512 or any(c.isspace() for c in key):
        raise invalid("visitor key looks malformed",
                      param="x-gateway-byok-key")
    return provider, key


def authenticate(request: Request, scope: str,
                 alias: str | None = None,
                 allow_anonymous: bool = False) -> security.AuthContext | None:
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if token.startswith(security.KEY_PREFIX):
        auth = security.verify_key(token)
        security.require_scope(auth, scope)
        if alias:
            security.require_model(auth, alias)
        return auth
    if os.environ.get("GATEWAY_AUTH_MODE") == "required" \
            and not allow_anonymous:
        raise GatewayError(401, "a gateway API key is required",
                           "authentication_error", "missing_api_key")
    return None


def apply_rate_limits(request: Request, auth: security.AuthContext | None,
                      estimated_tokens: int,
                      billing_mode: str = "simulator") -> None:
    if auth is not None:
        rpm = auth.key.rpm_limit or int(os.environ.get("GATEWAY_DEFAULT_RPM", "60"))
        tpm = auth.key.tpm_limit or int(os.environ.get("GATEWAY_DEFAULT_TPM", "100000"))
        ratelimit.check_limits(f"key:{auth.key.id}", rpm, tpm, estimated_tokens)
    if auth is None or billing_mode in ("demo", "byok"):
        # Live traffic also gets a per-address limit, even with a
        # gateway key. It is the gateway's egress and quota at stake.
        if billing_mode == "demo":
            anon_rpm = int(os.environ.get("GATEWAY_DEMO_RPM", "10"))
        elif billing_mode == "byok":
            anon_rpm = int(os.environ.get("GATEWAY_BYOK_RPM", "20"))
        else:
            anon_rpm = int(os.environ.get("GATEWAY_ANON_RPM", "600"))
        ratelimit.check_limits(f"ip:{client_ip(request)}:{billing_mode}",
                               anon_rpm or None, None, estimated_tokens)


@app.get("/", response_class=HTMLResponse)
def index():
    """A small page for whoever opens the demo URL. The API is the
    product; this just proves it answers and shows the demo budget."""
    return HTMLResponse(demo_page.render())


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    return {"status": "ready",
            "providers": {
                name: ("configured" if providers.is_configured(name)
                       else "not_configured")
                for name in ("simulator", "workers_ai", "groq", "openrouter")},
            "breakers": routing.breaker_states(),
            "auth_mode": os.environ.get("GATEWAY_AUTH_MODE", "off")}


@app.get("/demo/status")
def demo_status():
    """What the public demo can spend today. Counts and caps only,
    nothing about keys or visitors."""
    return {
        "kill_switch": demo.kill_switch_on(),
        "turnstile_required": bool(demo.turnstile_secret()),
        "max_output_tokens": demo.output_cap(),
        "visitor_daily_cap": demo.visitor_daily_cap(),
        "providers": {
            name: {**usage,
                   "configured": providers.is_configured(name),
                   "last_quota_headers": routing.last_quota().get(name, {})}
            for name, usage in demo.usage_today().items()},
        "breakers": routing.breaker_states(),
        "quota_reset_hint": routing.quota_reset_hint(),
        "fallback": "simulator, labelled in the x-gateway-degraded header",
        "cache": cache.stats(),
    }


@app.get("/v1/models")
def list_models(request: Request):
    authenticate(request, "chat")
    return {"object": "list", "data": [
        {"id": name, "object": "model", "created": 0, "owned_by": "gateway",
         "equivalence_class": alias.equivalence_class,
         "capabilities": vars(alias.primary.capabilities),
         "routes": [{"provider": route.provider, "model": route.model,
                     "configured": providers.is_configured(route.provider)}
                    for route in alias.routes]}
        for name, alias in sorted(ALIASES.items())]}


@app.get("/v1/models/{model_id}")
def get_model(model_id: str, request: Request):
    authenticate(request, "chat")
    alias = resolve_alias(model_id)
    return {"id": alias.name, "object": "model", "created": 0,
            "owned_by": "gateway", "equivalence_class": alias.equivalence_class,
            "capabilities": vars(alias.primary.capabilities),
            "routes": [{"provider": route.provider, "model": route.model,
                        "configured": providers.is_configured(route.provider)}
                       for route in alias.routes]}


def usage_block(prompt: int, completion: int) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion}


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest, request: Request):
    alias = resolve_alias(req.model)
    check_capabilities(alias, req)
    byok_provider, byok_key = byok_from_headers(request)
    auth = authenticate(request, "chat", alias.name,
                        allow_anonymous=byok_provider is not None)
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
            return _chat(req, request, alias, auth, idempotency_key,
                         byok_provider, byok_key)
    return _chat(req, request, alias, auth, None, byok_provider, byok_key)


def _gateway_error(error: providers.ProviderError) -> GatewayError:
    type_ = {
        "quota": "rate_limit_error",
        "validation": "invalid_request_error",
        "auth": "provider_error",
        "transient": "provider_error",
        "aborted": "provider_error",
    }.get(error.kind, "provider_error")
    code = {
        "quota": "rate_limit_exceeded",
        "validation": "provider_rejected_request",
    }.get(error.kind, "provider_error")
    mapped = GatewayError(error.status, error.message, type_, code)
    mapped.retry_after = error.retry_after
    return mapped


def _chat(req: ChatRequest, request: Request, alias: Alias,
          auth: security.AuthContext | None, idempotency_key: str | None,
          byok_provider: str | None, byok_key: str | None):
    prompt = simulator.prompt_tokens(req)
    digest = ledger.body_hash(req.model_dump(mode="json", by_alias=True,
                                             exclude_none=True))
    if auth is not None and idempotency_key:
        replay = ledger.find_replay(auth, idempotency_key, digest)
        if replay is not None:
            gateway = replay.get("gateway") or {}
            return JSONResponse(replay, headers={
                "x-gateway-provider": gateway.get("provider", ""),
                "x-gateway-served-model": replay.get("model", ""),
                "x-idempotent-replay": "true"})

    # Decide who pays and which routes may be tried. The simulator is
    # the default and the labelled fallback. Live demo calls need a
    # configured provider, the kill switch off, a Turnstile pass when
    # configured, and a concurrency slot, before budgets are even
    # checked per attempt.
    routes: tuple = alias.routes
    billing_mode = "tenant" if auth is not None else "simulator"
    degraded_reason: str | None = None
    concurrency_held = False
    visitor_hashes: list[str] = []
    if byok_provider is not None:
        routes = tuple(r for r in alias.routes
                       if r.provider == byok_provider)
        if not routes:
            raise invalid(
                f"{byok_provider} has no route for model {alias.name}",
                "capability_not_supported", "x-gateway-byok-provider")
        billing_mode = "byok"
    elif alias.name == "demo-fast":
        billing_mode = "demo"
        if demo.kill_switch_on():
            degraded_reason = "kill_switch"
        elif not os.environ.get("DATABASE_URL") and \
                os.environ.get("GATEWAY_ALLOW_EPHEMERAL_DEMO") != "1":
            # The daily budget lives in the database. On a host with an
            # ephemeral disk and no database configured, a restart
            # would reset the budget and the cap would mean nothing.
            degraded_reason = "no_persistent_budget_store"
        elif os.environ.get("GATEWAY_KEY_PEPPER", "local-dev-pepper") \
                == "local-dev-pepper" and \
                os.environ.get("GATEWAY_ALLOW_EPHEMERAL_DEMO") != "1":
            degraded_reason = "insecure_config"
        elif not any(providers.is_configured(r.provider) for r in routes):
            degraded_reason = "no_provider_configured"
        elif not demo.verify_turnstile(
                request.headers.get("x-turnstile-token"), client_ip(request)):
            degraded_reason = "turnstile"
        elif not demo.acquire_concurrency():
            degraded_reason = "demo_busy"
        else:
            concurrency_held = True
            visitor_hashes = [demo.hash_visitor(f"ip:{client_ip(request)}")]
            session_id = request.headers.get("x-demo-session", "")
            if session_id:
                visitor_hashes.append(
                    demo.hash_visitor(f"session:{session_id[:128]}"))
        if degraded_reason:
            routes = (SIMULATOR_ROUTE,)
    elif auth is None:
        billing_mode = "simulator"

    output_cap = req.output_limit or alias.primary.capabilities.max_output_tokens
    if billing_mode == "demo" and not degraded_reason:
        output_cap = min(output_cap, demo.output_cap())
    elif billing_mode in ("demo", "byok"):
        output_cap = min(output_cap, 512)

    apply_rate_limits(request, auth, prompt + output_cap, billing_mode)

    # Exact cache. A hit spends no provider quota and charges nothing,
    # so it is checked before reserving budget or counting a demo
    # call. Degraded demo traffic is not served from cache: when live
    # calls are off, the simulator answers and says why, rather than
    # replaying an older real answer under a degraded label.
    cache_scope = cache.scope_for(auth.tenant.id if auth else None,
                                  billing_mode)
    use_cache = (not req.stream and not degraded_reason
                 and cache.cacheable(req, billing_mode))
    if use_cache:
        cache.shadow_lookup(req, alias, cache_scope)
        cached = cache.lookup(req, alias, cache_scope)
        if cached is not None:
            if auth is not None:
                hit_id = ledger.reserve(
                    auth, alias.name,
                    (cached.get("gateway") or {}).get("provider", ""),
                    cached.get("model", ""), 0, idempotency_key, digest,
                    prompt, billing_mode=billing_mode)
            else:
                hit_id = ledger.start_anonymous(alias.name, billing_mode,
                                                digest, prompt)
            body = {**cached,
                    "id": "chatcmpl-" + uuid.uuid4().hex[:24],
                    "created": int(time.time()),
                    "gateway": {**(cached.get("gateway") or {}),
                                "billing_mode": billing_mode,
                                "degraded": None,
                                "cache": "exact"}}
            ledger.settle(
                hit_id,
                int((cached.get("usage") or {}).get("completion_tokens", 0)),
                0, response=body, attempts=[],
                served_provider=body["gateway"].get("provider", ""),
                served_model=cached.get("model", ""),
                prompt_tokens=prompt)
            return JSONResponse(body, headers={
                "x-gateway-provider": body["gateway"].get("provider", ""),
                "x-gateway-served-model": cached.get("model", ""),
                "x-gateway-billing-mode": billing_mode,
                "x-gateway-attempts": "0",
                "x-gateway-cache": "exact"})

    if auth is not None:
        if billing_mode == "byok":
            worst_case = 0
        else:
            worst_case = ledger.price(alias.primary.model, prompt, output_cap)
        request_id = ledger.reserve(
            auth, alias.name, routes[0].provider, routes[0].model,
            worst_case, idempotency_key, digest, prompt,
            billing_mode=billing_mode)
    else:
        request_id = ledger.start_anonymous(alias.name, billing_mode,
                                            digest, prompt)

    fault = fault_injection(request)
    visitor_counted = {"done": False}

    def before_attempt(route):
        if billing_mode != "demo":
            return None
        if not providers.is_configured(route.provider):
            return "provider not configured"
        reason = demo.reserve_live_call(
            route.provider, visitor_hashes,
            count_visitor=not visitor_counted["done"])
        if reason is None:
            visitor_counted["done"] = True
        return reason

    def settle_amount(served_model: str, prompt_tokens: int,
                      completion_tokens: int) -> int:
        if auth is None or billing_mode == "byok":
            return 0
        return ledger.price(served_model, prompt_tokens, completion_tokens)

    def response_headers(outcome: routing.Outcome) -> dict[str, str]:
        headers = {
            "x-gateway-provider": outcome.served_provider,
            "x-gateway-served-model": outcome.served_model,
            "x-gateway-billing-mode": billing_mode,
            "x-gateway-attempts": str(len(outcome.attempts)),
        }
        if degraded_reason:
            headers["x-gateway-degraded"] = degraded_reason
        return headers

    if not req.stream:
        try:
            try:
                result, outcome = routing.complete(
                    routes, req, output_cap, api_key=byok_key, fault=fault,
                    before_attempt=before_attempt)
            except routing.RoutingError as routing_error:
                if billing_mode == "demo" and not degraded_reason and \
                        routing_error.outcome.all_unavailable:
                    # Budget gone or every route quota-blocked. Serve
                    # the simulator and say so, never a paid model.
                    degraded_reason = "quota_exhausted"
                    result, sim_outcome = routing.complete(
                        (SIMULATOR_ROUTE,), req, output_cap, fault=fault)
                    outcome = routing_error.outcome
                    outcome.attempts.extend(sim_outcome.attempts)
                    outcome.served_provider = sim_outcome.served_provider
                    outcome.served_model = sim_outcome.served_model
                else:
                    ledger.release(
                        request_id, detail=routing_error.error.kind,
                        attempts=routing_error.outcome.attempts)
                    raise _gateway_error(routing_error.error) from None
        finally:
            if concurrency_held:
                demo.release_concurrency()
        completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
        message = {"role": "assistant", "content": result.content}
        if result.tool_calls:
            message["tool_calls"] = result.tool_calls
        body = {"id": completion_id, "object": "chat.completion",
                "created": int(time.time()), "model": result.served_model,
                "choices": [{"index": 0, "message": message,
                             "finish_reason": result.finish_reason}],
                "usage": usage_block(result.prompt_tokens,
                                     result.completion_tokens),
                "gateway": {"provider": outcome.served_provider,
                            "billing_mode": billing_mode,
                            "degraded": degraded_reason,
                            "usage_estimated": result.usage_estimated}}
        ledger.settle(
            request_id, result.completion_tokens,
            settle_amount(result.served_model, result.prompt_tokens,
                          result.completion_tokens),
            response=body, attempts=outcome.attempts,
            served_provider=outcome.served_provider,
            served_model=result.served_model,
            prompt_tokens=result.prompt_tokens)
        headers = response_headers(outcome)
        if use_cache and not degraded_reason:
            cache.store(req, alias, cache_scope, body,
                        outcome.served_provider, result.served_model)
            headers["x-gateway-cache"] = "miss"
        return JSONResponse(body, headers=headers)

    # Streaming. Pull the first event before sending headers, so
    # failover can still happen and the served provider is known.
    outcome = routing.Outcome()
    stream_gen = routing.stream(
        routes, req, output_cap, outcome, api_key=byok_key, fault=fault,
        before_attempt=before_attempt)
    try:
        first_event = next(stream_gen)
    except StopIteration:
        if concurrency_held:
            demo.release_concurrency()
        ledger.release(request_id, detail="empty stream",
                       attempts=outcome.attempts)
        raise GatewayError(502, "provider returned an empty stream",
                           "provider_error", "provider_error") from None
    except routing.RoutingError as routing_error:
        if billing_mode == "demo" and not degraded_reason and \
                routing_error.outcome.all_unavailable:
            degraded_reason = "quota_exhausted"
            if concurrency_held:
                demo.release_concurrency()
                concurrency_held = False
            live_attempts = list(routing_error.outcome.attempts)
            outcome = routing.Outcome()
            stream_gen = routing.stream(
                (SIMULATOR_ROUTE,), req, output_cap, outcome, fault=fault)
            try:
                first_event = next(stream_gen)
            except (StopIteration, routing.RoutingError):
                ledger.release(request_id, detail="empty stream",
                               attempts=live_attempts + outcome.attempts)
                raise GatewayError(
                    502, "provider returned an empty stream",
                    "provider_error", "provider_error") from None
            outcome.attempts = live_attempts + outcome.attempts
        else:
            if concurrency_held:
                demo.release_concurrency()
            ledger.release(request_id, detail=routing_error.error.kind,
                           attempts=routing_error.outcome.attempts)
            raise _gateway_error(routing_error.error) from None

    completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())
    served_model = outcome.served_model
    headers = {**response_headers(outcome), "Cache-Control": "no-cache",
               "X-Accel-Buffering": "no"}

    def event_stream():
        def chunk(delta: dict, finish=None, usage=None) -> str:
            payload = {"id": completion_id, "object": "chat.completion.chunk",
                       "created": created, "model": served_model,
                       "choices": [{"index": 0, "delta": delta,
                                    "finish_reason": finish}]}
            if usage is not None:
                payload["usage"] = usage
            return f"data: {json.dumps(payload)}\n\n"

        sent_text = ""
        finish_reason = "stop"
        prompt_tokens = prompt
        completion_tokens: int | None = None
        settled = False

        def settle_once(outcome_label: str) -> None:
            nonlocal settled
            if settled:
                return
            settled = True
            tokens = completion_tokens
            if tokens is None:
                tokens = simulator.count_tokens(sent_text) if sent_text else 0
            ledger.settle(
                request_id, tokens,
                settle_amount(served_model, prompt_tokens, tokens),
                outcome=outcome_label, attempts=outcome.attempts,
                served_provider=outcome.served_provider,
                served_model=served_model, prompt_tokens=prompt_tokens)

        try:
            yield chunk({"role": "assistant", "content": ""})
            events = _chain_first(first_event, stream_gen)
            for event in events:
                if event.prompt_tokens is not None:
                    prompt_tokens = event.prompt_tokens
                if event.completion_tokens is not None:
                    completion_tokens = event.completion_tokens
                if event.finish_reason:
                    finish_reason = event.finish_reason
                if event.tool_calls:
                    for call in event.tool_calls:
                        arguments = (call.get("function") or {}).get(
                            "arguments") or ""
                        sent_text += arguments
                    yield chunk({"tool_calls": event.tool_calls})
                elif event.content:
                    sent_text += event.content
                    yield chunk({"content": event.content})
        except providers.ProviderError as error:
            # Past the commit point. One in-band error, partial usage
            # settles once, output already sent is not replayed.
            settle_once("aborted")
            body = {"error": {"message": error.message,
                              "type": "provider_error",
                              "code": "stream_aborted", "param": None,
                              "request_id": request.state.request_id}}
            yield f"data: {json.dumps(body)}\n\n"
            return
        except GeneratorExit:
            # Client disconnected. Closing the routing generator closes
            # the upstream call, then partial usage settles once.
            stream_gen.close()
            settle_once("cancelled")
            raise
        finally:
            if concurrency_held:
                demo.release_concurrency()
        settle_once("ok")
        include_usage = bool(req.stream_options
                             and req.stream_options.include_usage)
        tokens = completion_tokens
        if tokens is None:
            tokens = simulator.count_tokens(sent_text) if sent_text else 0
        final_usage = usage_block(prompt_tokens, tokens) \
            if include_usage else None
        yield chunk({}, finish=finish_reason, usage=final_usage)
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers=headers)


def _chain_first(first, rest):
    yield first
    yield from rest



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
                                    tokens, billing_mode="simulator")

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


@app.post("/admin/demo/kill-switch")
def admin_demo_kill_switch(body: KillSwitchUpdate, request: Request):
    """Stop or restart owner-funded demo calls. Simulator and visitor
    keys keep working either way."""
    security.check_admin(request.headers.get("authorization"))
    demo.set_kill_switch(body.enabled)
    return {"kill_switch": demo.kill_switch_on()}


@app.get("/admin/cache/stats")
def admin_cache_stats(request: Request):
    security.check_admin(request.headers.get("authorization"))
    return cache.stats()


@app.post("/admin/cache/purge")
def admin_cache_purge(body: CachePurge, request: Request):
    """Drop cached answers for one tenant, or the public scopes when
    no tenant is named. Entries also expire on their own and stop
    matching when the cache policy version moves."""
    security.check_admin(request.headers.get("authorization"))
    if body.tenant_id:
        return {"purged": cache.purge_scope(f"tenant:{body.tenant_id}")}
    return {"purged": cache.purge_scope("public:demo")
            + cache.purge_scope("public:simulator")}
