import logging
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import ADMIN, auth_headers

CHAT = {"model": "sim-fast",
        "messages": [{"role": "user", "content": "hello gateway"}]}


def test_key_is_shown_once_and_only_prefix_is_listed(client, make_key):
    tenant, api_key, _key = make_key()
    listed = client.get(f"/admin/tenants/{tenant['id']}/keys",
                        headers=ADMIN).json()["data"]
    assert listed[0]["prefix"] in api_key
    assert api_key not in str(listed)
    assert "key_hash" not in listed[0]


def test_admin_needs_its_own_token(client, make_key):
    _, api_key, _ = make_key()
    assert client.get("/admin/tenants").status_code == 401
    # A tenant key is not an admin token.
    assert client.get("/admin/tenants",
                      headers=auth_headers(api_key)).status_code == 401


def test_authenticated_chat_settles_and_usage_matches(client, make_key):
    _, api_key, _ = make_key()
    resp = client.post("/v1/chat/completions", json=CHAT,
                       headers=auth_headers(api_key))
    assert resp.status_code == 200
    usage = resp.json()["usage"]
    expected = usage["prompt_tokens"] * 1 + usage["completion_tokens"] * 2
    summary = client.get("/v1/usage", headers=auth_headers(api_key)).json()
    assert summary["settled_requests"] == 1
    assert summary["spent_microunits"] == expected
    assert summary["outstanding_reserved_microunits"] == 0
    assert summary["recent_requests"][0]["status"] == "settled"


def test_invalid_revoked_and_expired_keys_are_rejected(client, make_key):
    _, api_key, key = make_key()
    bad = client.post("/v1/chat/completions", json=CHAT,
                      headers=auth_headers("gw_deadbeef_wrongsecret"))
    assert bad.status_code == 401
    client.post(f"/admin/keys/{key['id']}/revoke", headers=ADMIN)
    revoked = client.post("/v1/chat/completions", json=CHAT,
                          headers=auth_headers(api_key))
    assert revoked.status_code == 401
    assert revoked.json()["error"]["code"] == "revoked_api_key"

    _, expired_key, _ = make_key(expires_at="2020-01-01T00:00:00+00:00")
    expired = client.post("/v1/chat/completions", json=CHAT,
                          headers=auth_headers(expired_key))
    assert expired.status_code == 401
    assert expired.json()["error"]["code"] == "expired_api_key"


def test_rotate_replaces_the_key(client, make_key):
    _, old_key, key = make_key()
    rotated = client.post(f"/admin/keys/{key['id']}/rotate", headers=ADMIN)
    assert rotated.status_code == 201
    new_key = rotated.json()["api_key"]
    assert client.post("/v1/chat/completions", json=CHAT,
                       headers=auth_headers(old_key)).status_code == 401
    assert client.post("/v1/chat/completions", json=CHAT,
                       headers=auth_headers(new_key)).status_code == 200


def test_scopes_and_model_allowlist(client, make_key):
    _, usage_only, _ = make_key(scopes=["usage"])
    assert client.post("/v1/chat/completions", json=CHAT,
                       headers=auth_headers(usage_only)).status_code == 403
    _, limited, _ = make_key(models=["demo-fast"])
    assert client.post("/v1/chat/completions", json=CHAT,
                       headers=auth_headers(limited)).status_code == 403
    allowed = dict(CHAT, model="demo-fast")
    assert client.post("/v1/chat/completions", json=allowed,
                       headers=auth_headers(limited)).status_code == 200


def test_budget_blocks_before_dispatch(client, make_key):
    # Worst case for this request is well over 10 microunits.
    _, api_key, _ = make_key(budget=10)
    resp = client.post("/v1/chat/completions", json=CHAT,
                       headers=auth_headers(api_key))
    assert resp.status_code == 402
    assert resp.json()["error"]["code"] == "insufficient_budget"
    summary = client.get("/v1/usage", headers=auth_headers(api_key)).json()
    assert summary["settled_requests"] == 0
    assert summary["spent_microunits"] == 0


def test_provider_fault_releases_the_reservation(client, make_key):
    _, api_key, _ = make_key()
    resp = client.post("/v1/chat/completions", json=CHAT,
                       headers=auth_headers(api_key,
                                            **{"x-simulator-fault": "provider_error"}))
    assert resp.status_code == 502
    summary = client.get("/v1/usage", headers=auth_headers(api_key)).json()
    assert summary["spent_microunits"] == 0
    assert summary["outstanding_reserved_microunits"] == 0
    assert summary["recent_requests"][0]["status"] == "failed"


def test_idempotent_replay_charges_once(client, make_key):
    _, api_key, _ = make_key()
    headers = auth_headers(api_key, **{"Idempotency-Key": "order-1"})
    first = client.post("/v1/chat/completions", json=CHAT, headers=headers)
    second = client.post("/v1/chat/completions", json=CHAT, headers=headers)
    assert first.json()["id"] == second.json()["id"]
    assert second.headers["x-idempotent-replay"] == "true"
    summary = client.get("/v1/usage", headers=auth_headers(api_key)).json()
    assert summary["settled_requests"] == 1

    different = dict(CHAT, messages=[{"role": "user", "content": "other"}])
    conflict = client.post("/v1/chat/completions", json=different,
                           headers=headers)
    assert conflict.status_code == 409


def test_concurrent_duplicates_charge_once(make_key, client):
    _, api_key, _ = make_key(rpm_limit=1000)
    headers = auth_headers(api_key, **{"Idempotency-Key": "race-1"})
    barrier = threading.Barrier(10)

    def call():
        barrier.wait()
        with TestClient(app) as thread_client:
            return thread_client.post("/v1/chat/completions", json=CHAT,
                                      headers=headers)

    with ThreadPoolExecutor(max_workers=10) as pool:
        responses = list(pool.map(lambda _: call(), range(10)))
    assert {r.status_code for r in responses} == {200}
    assert len({r.json()["id"] for r in responses}) == 1
    summary = client.get("/v1/usage", headers=auth_headers(api_key)).json()
    assert summary["settled_requests"] == 1
    assert summary["outstanding_reserved_microunits"] == 0


def test_burst_hits_the_rate_limit_exactly(make_key, client):
    _, api_key, _ = make_key(rpm_limit=5, tpm_limit=1000000)
    barrier = threading.Barrier(20)

    def call():
        barrier.wait()
        with TestClient(app) as thread_client:
            return thread_client.post("/v1/chat/completions", json=CHAT,
                                      headers=auth_headers(api_key))

    with ThreadPoolExecutor(max_workers=20) as pool:
        responses = list(pool.map(lambda _: call(), range(20)))
    codes = [r.status_code for r in responses]
    assert codes.count(200) == 5
    assert codes.count(429) == 15
    limited = next(r for r in responses if r.status_code == 429)
    assert limited.headers["retry-after"]


def test_token_rate_limit(client, make_key):
    _, api_key, _ = make_key(rpm_limit=1000, tpm_limit=10)
    resp = client.post("/v1/chat/completions", json=CHAT,
                       headers=auth_headers(api_key))
    assert resp.status_code == 429


def test_auth_required_mode(client, make_key, monkeypatch):
    monkeypatch.setenv("GATEWAY_AUTH_MODE", "required")
    assert client.post("/v1/chat/completions", json=CHAT).status_code == 401
    _, api_key, _ = make_key()
    assert client.post("/v1/chat/completions", json=CHAT,
                       headers=auth_headers(api_key)).status_code == 200


def test_canary_key_is_absent_from_database_and_logs(client, make_key, tmp_path,
                                                     caplog):
    _, api_key, _ = make_key()
    secret_part = api_key.split("_", 2)[2]
    with caplog.at_level(logging.INFO, logger="gateway"):
        resp = client.post("/v1/chat/completions", json=CHAT,
                           headers=auth_headers(api_key))
    assert resp.status_code == 200
    assert api_key not in caplog.text
    assert secret_part not in caplog.text

    connection = sqlite3.connect(tmp_path / "gateway.db")
    dump = "\n".join(connection.iterdump())
    connection.close()
    assert api_key not in dump
    assert secret_part not in dump


def test_streaming_settles_once_and_abort_settles_partial(client, make_key):
    _, api_key, _ = make_key(rpm_limit=1000)
    body = dict(CHAT, stream=True)
    with client.stream("POST", "/v1/chat/completions", json=body,
                       headers=auth_headers(api_key)) as resp:
        assert resp.status_code == 200
        "".join(resp.iter_text())
    summary = client.get("/v1/usage", headers=auth_headers(api_key)).json()
    assert summary["settled_requests"] == 1
    assert summary["outstanding_reserved_microunits"] == 0

    abort_body = {"model": "sim-fast", "stream": True,
                  "messages": [{"role": "user",
                                "content": "one two three four five"}]}
    with client.stream("POST", "/v1/chat/completions", json=abort_body,
                       headers=auth_headers(
                           api_key, **{"x-simulator-fault": "abort_after_2"})) as resp:
        text = "".join(resp.iter_text())
    assert "stream_aborted" in text
    summary = client.get("/v1/usage", headers=auth_headers(api_key)).json()
    assert summary["settled_requests"] == 2
    assert summary["outstanding_reserved_microunits"] == 0


def test_redis_down_falls_back_locally_unless_fail_closed(client, make_key,
                                                          monkeypatch):
    _, api_key, _ = make_key()
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6399/0")
    resp = client.post("/v1/chat/completions", json=CHAT,
                       headers=auth_headers(api_key))
    assert resp.status_code == 200
    monkeypatch.setenv("GATEWAY_RATE_LIMIT_FAIL_CLOSED", "1")
    resp = client.post("/v1/chat/completions", json=CHAT,
                       headers=auth_headers(api_key))
    assert resp.status_code == 503


def test_stale_reservation_is_released(client, make_key):
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import select

    from app import ledger
    from app.db import GatewayRequest, get_session
    from app.security import verify_key

    _, api_key, _ = make_key()
    auth = verify_key(api_key)
    request_id = ledger.reserve(auth, "sim-fast", "simulator", "simulator-1",
                                5000, None, "digest", 10)
    with get_session() as session:
        row = session.scalar(select(GatewayRequest).where(
            GatewayRequest.id == request_id))
        row.created_at = datetime.now(UTC) - timedelta(hours=1)
        session.commit()
    assert ledger.reconcile_stale() == 1
    summary = client.get("/v1/usage", headers=auth_headers(api_key)).json()
    assert summary["outstanding_reserved_microunits"] == 0
    assert summary["spent_microunits"] == 0
