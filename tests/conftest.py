import os

os.environ.setdefault("GATEWAY_ALLOW_FAULT_INJECTION", "1")

import pytest
from fastapi.testclient import TestClient

from app import demo, providers, ratelimit, routing
from app.db import reset_engine
from app.main import app

ADMIN = {"Authorization": "Bearer test-admin-token"}


@pytest.fixture(autouse=True)
def fresh_state(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/gateway.db")
    monkeypatch.setenv("GATEWAY_ADMIN_TOKEN", "test-admin-token")
    monkeypatch.setenv("GATEWAY_KEY_PEPPER", "test-pepper")
    monkeypatch.setenv("GATEWAY_AUTH_MODE", "off")
    monkeypatch.delenv("REDIS_URL", raising=False)
    for name in ("GROQ_API_KEY", "OPENROUTER_API_KEY",
                 "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID",
                 "TURNSTILE_SECRET_KEY", "TURNSTILE_SECRET", "TURNSTILE_SITE_KEY",
                 "GATEWAY_SEMANTIC_CACHE", "GATEWAY_EMBEDDER",
                 "GATEWAY_DEMO_KILL_SWITCH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GATEWAY_RETRY_BACKOFF_MS", "0")
    # Tests must not download an embedding model.
    monkeypatch.setenv("GATEWAY_EMBEDDER", "hashing")
    reset_engine()
    ratelimit.reset_local()
    routing.reset_state()
    demo.reset_state()
    providers.set_transport_for_tests(None)
    yield
    reset_engine()
    ratelimit.reset_local()
    routing.reset_state()
    demo.reset_state()
    providers.set_transport_for_tests(None)


@pytest.fixture()
def client():
    return TestClient(app)


@pytest.fixture()
def make_key(client):
    def _make(budget=None, tenant_budget=None, **key_options):
        tenant = client.post("/admin/tenants", headers=ADMIN, json={
            "name": "test tenant", "budget_microunits": tenant_budget}).json()
        body = {"budget_microunits": budget}
        body.update(key_options)
        created = client.post(f"/admin/tenants/{tenant['id']}/keys",
                              headers=ADMIN, json=body)
        assert created.status_code == 201, created.text
        payload = created.json()
        return tenant, payload["api_key"], payload["key"]

    return _make


def auth_headers(api_key, **extra):
    headers = {"Authorization": f"Bearer {api_key}"}
    headers.update(extra)
    return headers
