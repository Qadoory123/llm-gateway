"""Routing, demo protection and visitor keys.

Real providers are replaced with fakes that record every call. The
point of most of these tests is counting: how many live calls happened,
who was charged, and what never reached the database.
"""
import json
import os

import httpx
import pytest
from sqlalchemy import select

from app import demo, providers, routing
from app.config import ALIASES, SIM_CAPS, Route
from app.db import GatewayRequest, ProviderAttempt, get_session
from app.providers import ProviderError, ProviderResult, StreamEvent
from tests.conftest import ADMIN, auth_headers

DEMO_BODY = {"model": "demo-fast",
             "messages": [{"role": "user", "content": "hello"}]}


def demo_body(i):
    # A different prompt each time, so the exact cache does not absorb
    # repeats that are meant to reach a provider.
    return {"model": "demo-fast",
            "messages": [{"role": "user", "content": f"hello {i}"}]}


class FakeProviders:
    """Scripted provider behaviour, keyed by provider name.

    Each entry is a list of outcomes consumed in order. An outcome is
    "ok", an HTTP status, or a list of stream events / errors.
    """

    def __init__(self, monkeypatch):
        self.calls = []
        self.script = {}
        monkeypatch.setattr(providers, "complete", self.complete)
        monkeypatch.setattr(providers, "stream", self.stream)

    def complete(self, route, req, output_cap, api_key=None, fault=None,
                 timeout=30.0):
        if route.provider == "simulator":
            self.calls.append((route.provider, api_key))
            return ProviderResult(
                content="simulator reply", tool_calls=None,
                finish_reason="stop", prompt_tokens=5, completion_tokens=2,
                served_model=route.model)
        self.calls.append((route.provider, api_key))
        outcome = self._next(route.provider)
        if outcome == "ok":
            return ProviderResult(
                content=f"reply from {route.provider}", tool_calls=None,
                finish_reason="stop", prompt_tokens=5, completion_tokens=3,
                served_model=route.model)
        raise self._error(outcome)

    def stream(self, route, req, output_cap, api_key=None, fault=None,
               timeout=30.0):
        self.calls.append((route.provider, api_key))
        if route.provider == "simulator":
            yield StreamEvent(content="simulator reply",
                              served_model=route.model)
            yield StreamEvent(finish_reason="stop", prompt_tokens=5,
                              completion_tokens=2, served_model=route.model)
            return
        outcome = self._next(route.provider)
        if outcome == "ok":
            yield StreamEvent(content=f"reply from {route.provider}",
                              served_model=route.model)
            yield StreamEvent(finish_reason="stop", prompt_tokens=5,
                              completion_tokens=3, served_model=route.model)
            return
        if isinstance(outcome, list):
            for item in outcome:
                if isinstance(item, int):
                    raise self._error(item)
                yield StreamEvent(content=item, served_model=route.model)
            yield StreamEvent(finish_reason="stop", prompt_tokens=5,
                              completion_tokens=3, served_model=route.model)
            return
        raise self._error(outcome)

    def _next(self, provider):
        outcomes = self.script.get(provider) or ["ok"]
        return outcomes.pop(0) if len(outcomes) > 1 else outcomes[0]

    @staticmethod
    def _error(status):
        kind = {429: "quota", 401: "auth", 400: "validation"}.get(
            status, "transient")
        return ProviderError(status, kind, f"fake {status}")

    def live_calls(self, provider=None):
        return [c for c in self.calls
                if c[0] != "simulator"
                and (provider is None or c[0] == provider)]


@pytest.fixture()
def fake(monkeypatch):
    return FakeProviders(monkeypatch)


@pytest.fixture()
def live_env(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "account123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "owner-workers-token")
    monkeypatch.setenv("GROQ_API_KEY", "owner-groq-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "owner-openrouter-key")
    monkeypatch.setenv("GATEWAY_DEMO_RPM", "1000")


def attempts_in_db():
    with get_session() as session:
        return [(row.provider, row.outcome) for row in session.scalars(
            select(ProviderAttempt).order_by(ProviderAttempt.id)).all()]


def test_demo_without_provider_keys_serves_labelled_simulator(client, fake):
    response = client.post("/v1/chat/completions", json=DEMO_BODY)
    assert response.status_code == 200
    assert response.headers["x-gateway-provider"] == "simulator"
    assert response.headers["x-gateway-degraded"] == "no_provider_configured"
    assert fake.live_calls() == []


def test_failover_inside_equivalence_class(client, fake, live_env):
    fake.script = {"workers_ai": [500], "groq": ["ok"]}
    response = client.post("/v1/chat/completions", json=DEMO_BODY)
    assert response.status_code == 200
    assert response.headers["x-gateway-provider"] == "groq"
    assert response.json()["model"] == "openai/gpt-oss-20b"
    assert attempts_in_db() == [("workers_ai", "error"), ("groq", "ok")]


def test_validation_error_does_not_fail_over(client, fake, live_env):
    fake.script = {"workers_ai": [400], "groq": ["ok"]}
    response = client.post("/v1/chat/completions", json=DEMO_BODY)
    assert response.status_code == 400
    assert len(fake.live_calls()) == 1


def test_quota_exhaustion_degrades_to_simulator(client, fake, live_env):
    fake.script = {"workers_ai": [429], "groq": [429], "openrouter": [429]}
    response = client.post("/v1/chat/completions", json=DEMO_BODY)
    assert response.status_code == 200
    assert response.headers["x-gateway-provider"] == "simulator"
    assert response.headers["x-gateway-degraded"] == "quota_exhausted"


def test_demo_daily_budget_is_a_hard_cap(client, fake, live_env, monkeypatch):
    monkeypatch.setenv("GATEWAY_DEMO_DAILY_WORKERS_AI", "2")
    monkeypatch.setenv("GATEWAY_DEMO_DAILY_GROQ", "0")
    monkeypatch.setenv("GATEWAY_DEMO_DAILY_OPENROUTER", "0")
    monkeypatch.setenv("GATEWAY_DEMO_VISITOR_DAILY", "100")
    degraded = 0
    for i in range(10):
        response = client.post("/v1/chat/completions", json=demo_body(i))
        assert response.status_code == 200
        if response.headers.get("x-gateway-degraded"):
            degraded += 1
    assert len(fake.live_calls("workers_ai")) == 2
    assert degraded == 8
    status = client.get("/demo/status").json()
    assert status["providers"]["workers_ai"]["used_today"] == 2
    assert status["providers"]["workers_ai"]["remaining_today"] == 0


def test_visitor_daily_cap(client, fake, live_env, monkeypatch):
    monkeypatch.setenv("GATEWAY_DEMO_VISITOR_DAILY", "2")
    for i in range(5):
        client.post("/v1/chat/completions", json=demo_body(i))
    assert len(fake.live_calls()) == 2


def test_kill_switch(client, fake, live_env):
    response = client.post("/admin/demo/kill-switch", headers=ADMIN,
                           json={"enabled": True})
    assert response.json() == {"kill_switch": True}
    response = client.post("/v1/chat/completions", json=DEMO_BODY)
    assert response.headers["x-gateway-degraded"] == "kill_switch"
    assert fake.live_calls() == []
    client.post("/admin/demo/kill-switch", headers=ADMIN,
                json={"enabled": False})
    response = client.post("/v1/chat/completions", json=DEMO_BODY)
    assert response.headers["x-gateway-provider"] == "workers_ai"


def test_turnstile_required_for_live_calls(client, fake, live_env,
                                           monkeypatch):
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "turnstile-secret")
    response = client.post("/v1/chat/completions", json=DEMO_BODY)
    assert response.headers["x-gateway-degraded"] == "turnstile"
    assert fake.live_calls() == []

    def handler(request):
        payload = json.loads(request.content)
        ok = payload["response"] == "good-token"
        return httpx.Response(200, json={"success": ok})

    demo.set_turnstile_transport_for_tests(httpx.MockTransport(handler))
    try:
        response = client.post(
            "/v1/chat/completions", json=DEMO_BODY,
            headers={"x-turnstile-token": "good-token"})
        assert response.headers["x-gateway-provider"] == "workers_ai"
    finally:
        demo.set_turnstile_transport_for_tests(None)


def test_tools_rejected_before_any_live_call(client, fake, live_env):
    body = dict(DEMO_BODY)
    body["tools"] = [{"type": "function",
                      "function": {"name": "lookup", "parameters": {}}}]
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "capability_not_supported"
    assert fake.calls == []


def test_circuit_breaker_opens_after_repeated_failures(
        client, fake, live_env, monkeypatch):
    monkeypatch.setenv("GATEWAY_BREAKER_THRESHOLD", "2")
    monkeypatch.setenv("GATEWAY_DEMO_VISITOR_DAILY", "100")
    fake.script = {"workers_ai": [500], "groq": ["ok"]}
    for i in range(3):
        response = client.post("/v1/chat/completions", json=demo_body(i))
        assert response.headers["x-gateway-provider"] == "groq"
    # Third request skips the broken route instead of probing it.
    assert len(fake.live_calls("workers_ai")) == 2
    assert routing.breaker_states()[
        "workers_ai:@cf/meta/llama-3.1-8b-instruct-fp8-fast"] == "open"


def test_byok_uses_visitor_key_and_stores_nothing(
        client, fake, live_env, tmp_path):
    canary = "visitor-canary-key-1234567890"
    response = client.post(
        "/v1/chat/completions", json=DEMO_BODY,
        headers={"x-gateway-byok-provider": "groq",
                 "x-gateway-byok-key": canary})
    assert response.status_code == 200
    assert response.headers["x-gateway-billing-mode"] == "byok"
    assert fake.calls == [("groq", canary)]
    assert canary not in response.text
    db_path = os.environ["DATABASE_URL"].removeprefix("sqlite:///")
    with open(db_path, "rb") as handle:
        assert canary.encode() not in handle.read()
    with get_session() as session:
        row = session.scalars(select(GatewayRequest)).one()
        assert row.billing_mode == "byok"
        assert row.settled_microunits == 0


def test_byok_does_not_spend_demo_budget(client, fake, live_env):
    client.post("/v1/chat/completions", json=DEMO_BODY,
                headers={"x-gateway-byok-provider": "groq",
                         "x-gateway-byok-key": "visitor-key-123456"})
    status = client.get("/demo/status").json()
    assert status["providers"]["groq"]["used_today"] == 0


def test_byok_rejects_unknown_provider_and_simulator_alias(client, fake):
    response = client.post(
        "/v1/chat/completions", json=DEMO_BODY,
        headers={"x-gateway-byok-provider": "evil",
                 "x-gateway-byok-key": "visitor-key-123456"})
    assert response.status_code == 400
    response = client.post(
        "/v1/chat/completions",
        json={"model": "sim-fast",
              "messages": [{"role": "user", "content": "hi"}]},
        headers={"x-gateway-byok-provider": "groq",
                 "x-gateway-byok-key": "visitor-key-123456"})
    assert response.status_code == 400
    assert fake.calls == []


def test_allowlist_blocks_paid_models():
    for alias in ALIASES.values():
        for route in alias.routes:
            providers.assert_allowed(route)
            if route.provider == "openrouter":
                assert route.model.endswith(":free")
    with pytest.raises(ProviderError):
        providers.assert_allowed(
            Route("openrouter", "openai/gpt-5", SIM_CAPS))
    with pytest.raises(ProviderError):
        providers.assert_allowed(Route("groq", "some-paid-model", SIM_CAPS))


def test_streaming_fails_over_before_first_token(client, fake, live_env):
    fake.script = {"workers_ai": [500], "groq": ["ok"]}
    response = client.post("/v1/chat/completions",
                           json=dict(DEMO_BODY, stream=True))
    assert response.status_code == 200
    assert response.headers["x-gateway-provider"] == "groq"
    assert "reply from groq" in response.text
    assert response.text.rstrip().endswith("data: [DONE]")


def test_streaming_abort_after_commit_does_not_fail_over(
        client, fake, live_env):
    fake.script = {"workers_ai": [["partial ", 500]], "groq": ["ok"]}
    response = client.post("/v1/chat/completions",
                           json=dict(DEMO_BODY, stream=True))
    assert response.status_code == 200
    assert "partial" in response.text
    assert "stream_aborted" in response.text
    assert "reply from groq" not in response.text
    assert fake.live_calls("groq") == []
    with get_session() as session:
        rows = session.scalars(select(GatewayRequest)).all()
        assert len(rows) == 1
        assert rows[0].status == "settled"


def test_demo_status_shape(client):
    status = client.get("/demo/status").json()
    assert status["kill_switch"] is False
    assert set(status["providers"]) == {"workers_ai", "groq", "openrouter"}
    assert status["providers"]["groq"]["daily_cap"] == 20


def test_provider_http_adapter_maps_errors_and_never_leaks_body(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "owner-groq-key")

    def handler(request):
        assert request.headers["authorization"] == "Bearer owner-groq-key"
        assert str(request.url) == \
            "https://api.groq.com/openai/v1/chat/completions"
        return httpx.Response(429, json={"error": "account secret detail"},
                              headers={"retry-after": "30",
                                       "x-ratelimit-remaining-requests": "0"})

    providers.set_transport_for_tests(httpx.MockTransport(handler))
    from app.schemas import ChatRequest
    req = ChatRequest(model="demo-fast",
                      messages=[{"role": "user", "content": "hi"}])
    route = ALIASES["demo-fast"].routes[1]
    with pytest.raises(ProviderError) as caught:
        providers.complete(route, req, 100)
    assert caught.value.kind == "quota"
    assert caught.value.retry_after == 30
    assert "secret" not in caught.value.message


def test_openrouter_paid_answer_is_rejected(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "owner-openrouter-key")

    def handler(request):
        payload = json.loads(request.content)
        assert payload["model"].endswith(":free")
        assert "models" not in payload  # no fallback list, ever
        return httpx.Response(200, json={
            "model": "openai/gpt-5",
            "choices": [{"message": {"content": "hi"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    providers.set_transport_for_tests(httpx.MockTransport(handler))
    from app.schemas import ChatRequest
    req = ChatRequest(model="demo-fast",
                      messages=[{"role": "user", "content": "hi"}])
    route = ALIASES["demo-fast"].routes[2]
    with pytest.raises(ProviderError):
        providers.complete(route, req, 100)


def test_authenticated_demo_call_settles_once_with_attempts(
        client, fake, live_env, make_key):
    _tenant, api_key, _ = make_key(budget=100000, tenant_budget=100000)
    fake.script = {"workers_ai": [500], "groq": ["ok"]}
    response = client.post("/v1/chat/completions", json=DEMO_BODY,
                           headers=auth_headers(api_key))
    assert response.status_code == 200
    usage = client.get("/v1/usage", headers=auth_headers(api_key)).json()
    assert usage["settled_requests"] == 1
    assert usage["outstanding_reserved_microunits"] == 0
    assert attempts_in_db() == [("workers_ai", "error"), ("groq", "ok")]


def test_stream_cancellation_closes_upstream(monkeypatch):
    closed = {"value": False}

    def upstream(route, req, output_cap, api_key=None, fault=None,
                 timeout=30.0):
        try:
            yield StreamEvent(content="one", served_model=route.model)
            yield StreamEvent(content="two", served_model=route.model)
        finally:
            closed["value"] = True

    monkeypatch.setattr(providers, "stream", upstream)
    from app.schemas import ChatRequest
    req = ChatRequest(model="demo-fast",
                      messages=[{"role": "user", "content": "hi"}],
                      stream=True)
    outcome = routing.Outcome()
    gen = routing.stream(ALIASES["demo-fast"].routes[:1], req, 100, outcome)
    assert next(gen).content == "one"
    gen.close()
    assert closed["value"] is True
    assert outcome.attempts[0].outcome == "aborted"
    assert outcome.attempts[0].detail == "cancelled"


def test_demo_concurrency_cap_degrades(client, fake, live_env, monkeypatch):
    monkeypatch.setenv("GATEWAY_DEMO_CONCURRENCY", "1")
    assert demo.acquire_concurrency() is True
    try:
        response = client.post("/v1/chat/completions", json=DEMO_BODY)
        assert response.headers["x-gateway-degraded"] == "demo_busy"
        assert fake.live_calls() == []
    finally:
        demo.release_concurrency()
