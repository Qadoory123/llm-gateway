"""Exact cache latency and quota saved, against the simulator.

A repeat request that hits the cache makes no provider call. On the
demo alias that is one live call of daily budget saved per hit, which
is the number that matters on free tiers. Latency here is gateway
processing through in-process ASGI transport, the same setup as
scripts/benchmark.py, so it says nothing about provider latency.
"""
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

os.environ["DATABASE_URL"] = (
    "sqlite:///" + str(Path(tempfile.mkdtemp()) / "cache.db"))
os.environ["GATEWAY_EMBEDDER"] = "hashing"

from fastapi.testclient import TestClient

from app.db import reset_engine
from app.main import app

ROOT = Path(__file__).resolve().parent.parent
BODY = {"model": "sim-fast",
        "messages": [{"role": "user", "content": "hello cache"}]}


def timed(client, body):
    started = time.perf_counter()
    response = client.post("/v1/chat/completions", json=body)
    return (time.perf_counter() - started) * 1000, response


def percentiles(values):
    ordered = sorted(values)
    def pick(q):
        return round(ordered[min(len(ordered) - 1,
                                 int(q * len(ordered)))], 3)
    return {"p50_ms": pick(0.50), "p95_ms": pick(0.95),
            "p99_ms": pick(0.99),
            "mean_ms": round(statistics.mean(values), 3)}


def main():
    reset_engine()
    client = TestClient(app)
    misses, hits = [], []
    for i in range(200):
        body = {"model": "sim-fast", "messages": [
            {"role": "user", "content": f"unique prompt {i}"}]}
        ms, response = timed(client, body)
        assert response.headers["x-gateway-cache"] == "miss"
        misses.append(ms)
    timed(client, BODY)  # warm the entry
    for _ in range(200):
        ms, response = timed(client, BODY)
        assert response.headers["x-gateway-cache"] == "exact"
        assert response.headers["x-gateway-attempts"] == "0"
        hits.append(ms)
    report = {
        "setup": "in-process ASGI, simulator route, SQLite, "
                 "200 misses and 200 exact hits after warm-up",
        "miss": percentiles(misses),
        "exact_hit": percentiles(hits),
        "provider_calls_per_hit": 0,
        "demo_budget_saved_per_hit": "1 live call",
    }
    out = ROOT / "results" / "cache_latency.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
