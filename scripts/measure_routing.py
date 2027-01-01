"""Measure routing and demo protection with fake providers.

No real provider is called and no quota is spent. The fakes count
every live call, so the numbers below are counts of what the gateway
actually dispatched under each scenario, not estimates. Real provider
latency is measured separately and only with the owner's keys.

Writes results/routing_demo.json.
"""
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

START = time.perf_counter()

os.environ.setdefault("GATEWAY_KEY_PEPPER", "measure-pepper")
os.environ.setdefault("GATEWAY_ADMIN_TOKEN", "measure-admin")
os.environ.setdefault("GATEWAY_RETRY_BACKOFF_MS", "0")
os.environ.setdefault("CLOUDFLARE_ACCOUNT_ID", "account123")
os.environ.setdefault("CLOUDFLARE_API_TOKEN", "fake-token")
os.environ.setdefault("GROQ_API_KEY", "fake-key")
os.environ.setdefault("OPENROUTER_API_KEY", "fake-key")
os.environ.setdefault("GATEWAY_DEMO_RPM", "10000")

from fastapi.testclient import TestClient

from app import demo, providers, ratelimit, routing
from app.db import reset_engine
from app.main import app
from app.providers import ProviderError, ProviderResult, StreamEvent

IMPORT_SECONDS = time.perf_counter() - START
BODY = {"model": "demo-fast",
        "messages": [{"role": "user", "content": "hello"}]}

calls = []
script = {}


def fake_complete(route, req, output_cap, api_key=None, fault=None,
                  timeout=30.0):
    calls.append(route.provider)
    if route.provider == "simulator":
        return ProviderResult(content="simulator reply", tool_calls=None,
                              finish_reason="stop", prompt_tokens=5,
                              completion_tokens=2, served_model=route.model)
    outcome = script.get(route.provider, "ok")
    if outcome == "ok":
        return ProviderResult(content="live reply", tool_calls=None,
                              finish_reason="stop", prompt_tokens=5,
                              completion_tokens=3, served_model=route.model)
    kind = "quota" if outcome == 429 else "transient"
    raise ProviderError(outcome, kind, f"fake {outcome}")


def fake_stream(route, req, output_cap, api_key=None, fault=None,
                timeout=30.0):
    calls.append(route.provider)
    if route.provider != "simulator" and script.get(route.provider) == "abort":
        yield StreamEvent(content="partial", served_model=route.model)
        raise ProviderError(502, "aborted", "fake abort")
    yield StreamEvent(content="reply", served_model=route.model)
    yield StreamEvent(finish_reason="stop", prompt_tokens=5,
                      completion_tokens=2, served_model=route.model)


providers.complete = fake_complete
providers.stream = fake_stream


def fresh(caps: dict | None = None) -> TestClient:
    tmp = tempfile.mkdtemp()
    os.environ["DATABASE_URL"] = f"sqlite:///{tmp}/measure.db"
    for name in ("GATEWAY_DEMO_DAILY_WORKERS_AI", "GATEWAY_DEMO_DAILY_GROQ",
                 "GATEWAY_DEMO_DAILY_OPENROUTER",
                 "GATEWAY_DEMO_VISITOR_DAILY"):
        os.environ.pop(name, None)
    for name, value in (caps or {}).items():
        os.environ[name] = str(value)
    reset_engine()
    ratelimit.reset_local()
    routing.reset_state()
    demo.reset_state()
    calls.clear()
    script.clear()
    return TestClient(app)


def live(provider=None):
    return len([c for c in calls if c != "simulator"
                and (provider is None or c == provider)])


def main() -> None:
    results = {"measured": "January 2027",
               "workload": "fake providers in-process, SQLite, local limiter"}

    client = fresh()
    script.update({"workers_ai": 500, "groq": "ok"})
    response = client.post("/v1/chat/completions", json=BODY)
    results["failover"] = {
        "first_route_status": 500,
        "served_by": response.headers["x-gateway-provider"],
        "live_calls": live(),
    }

    client = fresh()
    script.update({"workers_ai": 429, "groq": 429, "openrouter": 429})
    response = client.post("/v1/chat/completions", json=BODY)
    results["quota_exhaustion"] = {
        "served_by": response.headers["x-gateway-provider"],
        "degraded_reason": response.headers.get("x-gateway-degraded"),
        "live_calls": live(),
    }

    client = fresh({"GATEWAY_DEMO_DAILY_WORKERS_AI": 5,
                    "GATEWAY_DEMO_DAILY_GROQ": 0,
                    "GATEWAY_DEMO_DAILY_OPENROUTER": 0,
                    "GATEWAY_DEMO_VISITOR_DAILY": 1000})
    degraded = 0
    for _ in range(100):
        response = client.post("/v1/chat/completions", json=BODY)
        if response.headers.get("x-gateway-degraded"):
            degraded += 1
    results["abuse_against_daily_budget"] = {
        "requests": 100,
        "daily_cap_workers_ai": 5,
        "live_calls_dispatched": live("workers_ai"),
        "served_by_simulator": degraded,
    }

    client = fresh({"GATEWAY_DEMO_VISITOR_DAILY": 3})
    for _ in range(20):
        client.post("/v1/chat/completions", json=BODY)
    results["visitor_cap"] = {
        "requests_from_one_visitor": 20,
        "visitor_daily_cap": 3,
        "live_calls_dispatched": live(),
    }

    client = fresh()
    script.update({"workers_ai": "abort"})
    response = client.post("/v1/chat/completions",
                           json=dict(BODY, stream=True))
    results["mid_stream_abort"] = {
        "in_band_error": "stream_aborted" in response.text,
        "failed_over_after_commit": live("groq") > 0,
        "live_calls": live(),
    }

    client = fresh()
    ttft = []
    for _ in range(50):
        started = time.perf_counter()
        with client.stream("POST", "/v1/chat/completions",
                           json={"model": "sim-fast", "stream": True,
                                 "messages": [{"role": "user",
                                               "content": "hello"}]}) as resp:
            next(resp.iter_lines())
        ttft.append((time.perf_counter() - started) * 1000)
    ttft.sort()
    results["simulator_stream_ttft_ms"] = {
        "iterations": len(ttft),
        "p50": round(statistics.median(ttft), 3),
        "p95": round(ttft[int(len(ttft) * 0.95) - 1], 3),
        "note": "In-process ASGI transport, no network. Real provider "
                "latency is not measured here.",
    }
    results["local_cold_start"] = {
        "import_seconds": round(IMPORT_SECONDS, 3),
        "note": "Local interpreter importing the app. A hosted free "
                "instance waking from sleep is slower and is not "
                "measured until the demo is deployed.",
    }

    out = Path(__file__).resolve().parent.parent / "results" / "routing_demo.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
