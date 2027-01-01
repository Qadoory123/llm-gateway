"""Abuse check for the demo budget, run locally with fake providers.

Hammers the demo alias far past its caps, rotating session ids, and
checks two things: live calls dispatched never exceed the daily caps,
and every model dispatched is on the allowlist, so no paid model is
reachable. Exits non-zero if either fails.

This does not call real providers. Pointing an abuse script at a live
deployment would spend the quota it is meant to protect.
"""
import os
import sys
import tempfile

os.environ["DATABASE_URL"] = \
    f"sqlite:///{tempfile.mkdtemp()}/abuse.db"
os.environ["GATEWAY_KEY_PEPPER"] = "abuse-check-pepper"
os.environ["GATEWAY_RETRY_BACKOFF_MS"] = "0"
os.environ["CLOUDFLARE_ACCOUNT_ID"] = "account123"
os.environ["CLOUDFLARE_API_TOKEN"] = "fake-token"
os.environ["GROQ_API_KEY"] = "fake-key"
os.environ["OPENROUTER_API_KEY"] = "fake-key"
os.environ["GATEWAY_DEMO_RPM"] = "100000"
os.environ["GATEWAY_DEMO_DAILY_WORKERS_AI"] = "10"
os.environ["GATEWAY_DEMO_DAILY_GROQ"] = "3"
os.environ["GATEWAY_DEMO_DAILY_OPENROUTER"] = "3"
os.environ["GATEWAY_DEMO_VISITOR_DAILY"] = "100000"

from fastapi.testclient import TestClient

from app import providers
from app.main import app
from app.providers import ProviderResult

dispatched = []


def fake_complete(route, req, output_cap, api_key=None, fault=None,
                  timeout=30.0):
    dispatched.append((route.provider, route.model))
    return ProviderResult(content="reply", tool_calls=None,
                          finish_reason="stop", prompt_tokens=5,
                          completion_tokens=3, served_model=route.model)


providers.complete = fake_complete

CAPS = {"workers_ai": 10, "groq": 3, "openrouter": 3}


def main() -> int:
    client = TestClient(app)
    body = {"model": "demo-fast",
            "messages": [{"role": "user", "content": "hello"}]}
    for i in range(500):
        response = client.post(
            "/v1/chat/completions", json=body,
            headers={"x-demo-session": f"session-{i}"})
        assert response.status_code == 200, response.text

    live = [(p, m) for p, m in dispatched if p != "simulator"]
    failures = []
    for provider, cap in CAPS.items():
        count = len([1 for p, _ in live if p == provider])
        print(f"{provider}: {count} live calls, cap {cap}")
        if count > cap:
            failures.append(f"{provider} dispatched {count} over cap {cap}")
    for provider, model in live:
        if model not in providers.ALLOWED_MODELS[provider]:
            failures.append(f"{provider} dispatched unlisted model {model}")
        if provider == "openrouter" and not model.endswith(":free"):
            failures.append(f"openrouter dispatched paid model {model}")
    print(f"total live calls: {len(live)} of 500 requests, "
          f"the rest were served by the simulator")
    if failures:
        print("FAIL: " + "; ".join(failures))
        return 1
    print("PASS: daily caps held and no paid model was reachable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
