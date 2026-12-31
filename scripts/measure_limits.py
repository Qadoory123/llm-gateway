"""Measure the race behaviour that auth and the ledger claim.

Three checks against a throwaway SQLite database: concurrent duplicate
requests with one idempotency key, a burst against a small rate limit,
and ledger balance after a provider fault. Results land in
results/auth_ledger.json.

Run: python scripts/measure_limits.py
"""
import json
import os
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/measure.db"
os.environ["GATEWAY_ADMIN_TOKEN"] = "measure-admin"
os.environ["GATEWAY_KEY_PEPPER"] = "measure-pepper"
os.environ["GATEWAY_ALLOW_FAULT_INJECTION"] = "1"
os.environ.pop("REDIS_URL", None)

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import app

ADMIN = {"Authorization": "Bearer measure-admin"}
CHAT = {"model": "sim-fast",
        "messages": [{"role": "user", "content": "hello gateway"}]}


def make_key(client, **options):
    tenant = client.post("/admin/tenants", headers=ADMIN,
                         json={"name": "measure"}).json()
    created = client.post(f"/admin/tenants/{tenant['id']}/keys",
                          headers=ADMIN, json=options).json()
    return created["api_key"]


def concurrent(api_key, count, headers=None):
    barrier = threading.Barrier(count)
    all_headers = {"Authorization": f"Bearer {api_key}", **(headers or {})}

    def call():
        barrier.wait()
        with TestClient(app) as client:
            return client.post("/v1/chat/completions", json=CHAT,
                               headers=all_headers)

    with ThreadPoolExecutor(max_workers=count) as pool:
        return list(pool.map(lambda _: call(), range(count)))


def main() -> None:
    with TestClient(app) as client:
        duplicate_key = make_key(client, rpm_limit=1000)
        responses = concurrent(duplicate_key, 20,
                               {"Idempotency-Key": "measure-race"})
        usage = client.get("/v1/usage", headers={
            "Authorization": f"Bearer {duplicate_key}"}).json()
        duplicates = {
            "concurrent_requests": 20,
            "ok_responses": sum(r.status_code == 200 for r in responses),
            "distinct_completion_ids": len({r.json()["id"] for r in responses}),
            "settled_requests": usage["settled_requests"],
            "outstanding_reserved_microunits":
                usage["outstanding_reserved_microunits"],
        }

        burst_key = make_key(client, rpm_limit=10, tpm_limit=1000000)
        responses = concurrent(burst_key, 40)
        burst = {
            "concurrent_requests": 40,
            "rpm_limit": 10,
            "accepted": sum(r.status_code == 200 for r in responses),
            "rate_limited": sum(r.status_code == 429 for r in responses),
        }

        fault_key = make_key(client)
        client.post("/v1/chat/completions", json=CHAT, headers={
            "Authorization": f"Bearer {fault_key}",
            "x-simulator-fault": "provider_error"})
        usage = client.get("/v1/usage", headers={
            "Authorization": f"Bearer {fault_key}"}).json()
        fault = {
            "spent_microunits_after_provider_error": usage["spent_microunits"],
            "outstanding_reserved_microunits":
                usage["outstanding_reserved_microunits"],
        }

    result = {
        "workload": "simulator provider, SQLite, local rate limiter",
        "concurrent_duplicates": duplicates,
        "burst_rate_limit": burst,
        "provider_fault": fault,
    }
    out = Path("results/auth_ledger.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
