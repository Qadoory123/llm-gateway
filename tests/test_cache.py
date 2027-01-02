import pytest

from app import cache
from app.db import normalise_database_url
from tests.conftest import ADMIN, auth_headers

CHAT = {"model": "sim-fast",
        "messages": [{"role": "user", "content": "hello cache"}]}


def test_database_url_normalisation():
    assert normalise_database_url(
        "postgresql://u:p@host/db?sslmode=require"
    ) == "postgresql+psycopg://u:p@host/db?sslmode=require"
    assert normalise_database_url(
        "postgres://u:p@host/db") == "postgresql+psycopg://u:p@host/db"
    assert normalise_database_url(
        "postgresql+psycopg://u:p@host/db"
    ) == "postgresql+psycopg://u:p@host/db"
    assert normalise_database_url(
        "sqlite:///./gateway.db") == "sqlite:///./gateway.db"


def test_exact_cache_hit_charges_nothing(client, make_key):
    _, api_key, _ = make_key(budget=100000)
    headers = auth_headers(api_key)
    first = client.post("/v1/chat/completions", headers=headers, json=CHAT)
    assert first.status_code == 200
    assert first.headers["x-gateway-cache"] == "miss"
    spent_after_first = client.get(
        "/v1/usage", headers=headers).json()["spent_microunits"]
    assert spent_after_first > 0

    second = client.post("/v1/chat/completions", headers=headers, json=CHAT)
    assert second.status_code == 200
    assert second.headers["x-gateway-cache"] == "exact"
    assert second.headers["x-gateway-attempts"] == "0"
    assert (second.json()["choices"][0]["message"]["content"]
            == first.json()["choices"][0]["message"]["content"])
    usage = client.get("/v1/usage", headers=headers).json()
    assert usage["spent_microunits"] == spent_after_first


def test_cache_is_isolated_per_tenant(client, make_key):
    _, key_a, _ = make_key(budget=100000)
    _, key_b, _ = make_key(budget=100000)
    client.post("/v1/chat/completions",
                headers=auth_headers(key_a), json=CHAT)
    other = client.post("/v1/chat/completions",
                        headers=auth_headers(key_b), json=CHAT)
    assert other.headers["x-gateway-cache"] == "miss"
    again = client.post("/v1/chat/completions",
                        headers=auth_headers(key_b), json=CHAT)
    assert again.headers["x-gateway-cache"] == "exact"


def test_cache_key_covers_sampling_and_system_prompt(client, make_key):
    _, api_key, _ = make_key(budget=100000)
    headers = auth_headers(api_key)
    client.post("/v1/chat/completions", headers=headers, json=CHAT)
    different_system = {"model": "sim-fast", "messages": [
        {"role": "system", "content": "Answer like a pirate."},
        {"role": "user", "content": "hello cache"}]}
    response = client.post("/v1/chat/completions", headers=headers,
                           json=different_system)
    assert response.headers["x-gateway-cache"] == "miss"


def test_high_temperature_without_seed_is_not_cached(client, make_key):
    _, api_key, _ = make_key(budget=100000)
    headers = auth_headers(api_key)
    body = {**CHAT, "temperature": 0.9}
    first = client.post("/v1/chat/completions", headers=headers, json=body)
    second = client.post("/v1/chat/completions", headers=headers, json=body)
    assert "x-gateway-cache" not in first.headers
    assert "x-gateway-cache" not in second.headers


def test_sensitive_prompt_is_not_cached(client, make_key):
    _, api_key, _ = make_key(budget=100000)
    headers = auth_headers(api_key)
    body = {"model": "sim-fast", "messages": [
        {"role": "user", "content": "my email is person@example.com, hi"}]}
    first = client.post("/v1/chat/completions", headers=headers, json=body)
    second = client.post("/v1/chat/completions", headers=headers, json=body)
    assert "x-gateway-cache" not in first.headers
    assert "x-gateway-cache" not in second.headers
    stats = client.get("/admin/cache/stats", headers=ADMIN).json()
    assert stats["exact_entries"] == 0


def test_anonymous_simulator_cache_and_purge(client):
    first = client.post("/v1/chat/completions", json=CHAT)
    second = client.post("/v1/chat/completions", json=CHAT)
    assert first.headers["x-gateway-cache"] == "miss"
    assert second.headers["x-gateway-cache"] == "exact"
    purged = client.post("/admin/cache/purge", headers=ADMIN, json={})
    assert purged.json()["purged"] == 1
    third = client.post("/v1/chat/completions", json=CHAT)
    assert third.headers["x-gateway-cache"] == "miss"


def test_semantic_shadow_logs_but_never_serves(client, monkeypatch):
    monkeypatch.setenv("GATEWAY_SEMANTIC_CACHE", "shadow")
    monkeypatch.setenv("GATEWAY_EMBEDDER", "hashing")
    monkeypatch.setenv("GATEWAY_SEMANTIC_THRESHOLD", "0.5")
    client.post("/v1/chat/completions", json=CHAT)
    near = {"model": "sim-fast", "messages": [
        {"role": "user", "content": "hello cache please"}]}
    response = client.post("/v1/chat/completions", json=near)
    # A near duplicate is a miss. Shadow mode only records that it
    # would have hit, the answer is still freshly served.
    assert response.headers["x-gateway-cache"] == "miss"
    stats = client.get("/admin/cache/stats", headers=ADMIN).json()
    assert stats["semantic_mode"] == "shadow"
    assert stats["shadow_decisions"] >= 1
    assert stats["shadow_would_hit"] >= 1


def test_shadow_off_by_default(client):
    client.post("/v1/chat/completions", json=CHAT)
    client.post("/v1/chat/completions", json=CHAT)
    stats = client.get("/demo/status").json()["cache"]
    assert stats["semantic_mode"] == "off"
    assert stats["shadow_decisions"] == 0
    assert stats["exact_hits"] == 1


def test_hashing_embedder_is_deterministic():
    a = cache.hashing_embed("the cat sat")
    b = cache.hashing_embed("the cat sat")
    c = cache.hashing_embed("quantum chromodynamics lecture notes")
    assert a == b
    assert cache.cosine(a, b) == pytest.approx(1.0)
    assert cache.cosine(a, c) < 0.5


def test_root_page_without_turnstile(client, monkeypatch):
    monkeypatch.delenv("TURNSTILE_SITE_KEY", raising=False)
    monkeypatch.delenv("TURNSTILE_SECRET_KEY", raising=False)
    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "LLM Gateway" in page.text
    assert "sim-fast" in page.text and "demo-fast" in page.text
    assert "class=\"cf-turnstile\"" not in page.text
    assert "challenges.cloudflare.com" not in page.text
    # The visitor key is sent per request and cleared, never stored.
    assert "x-gateway-byok-key" in page.text
    assert "localStorage" not in page.text


def test_root_page_with_turnstile(client, monkeypatch):
    monkeypatch.setenv("TURNSTILE_SITE_KEY", "test-site-key")
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "test-secret")
    page = client.get("/")
    assert page.status_code == 200
    assert 'data-sitekey="test-site-key"' in page.text
    assert "challenges.cloudflare.com/turnstile" in page.text
    assert "x-turnstile-token" in page.text
    assert "test-secret" not in page.text


def test_root_page_site_key_alone_renders_no_widget(client, monkeypatch):
    monkeypatch.setenv("TURNSTILE_SITE_KEY", "test-site-key")
    monkeypatch.delenv("TURNSTILE_SECRET_KEY", raising=False)
    page = client.get("/")
    assert "class=\"cf-turnstile\"" not in page.text
