import os

os.environ.setdefault("GATEWAY_ALLOW_FAULT_INJECTION", "1")

import pytest
from fastapi.testclient import TestClient

from app import ratelimit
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
    reset_engine()
    ratelimit.reset_local()
    yield
    reset_engine()
    ratelimit.reset_local()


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
