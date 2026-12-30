import os

os.environ["GATEWAY_ALLOW_FAULT_INJECTION"] = "1"

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def chat(**overrides):
    body = {"model": "sim-fast",
            "messages": [{"role": "user", "content": "hello gateway"}]}
    body.update(overrides)
    return client.post("/v1/chat/completions", json=body)


def test_health_and_models():
    assert client.get("/healthz").json() == {"status": "ok"}
    models = client.get("/v1/models").json()["data"]
    ids = {m["id"] for m in models}
    assert {"sim-fast", "demo-fast", "sim-embed"} <= ids
    sim = next(m for m in models if m["id"] == "sim-fast")
    assert sim["capabilities"]["tools"] is True


def test_chat_is_deterministic_and_discloses_served_model():
    first, second = chat(seed=7), chat(seed=7)
    assert first.status_code == 200
    assert first.headers["x-gateway-provider"] == "simulator"
    assert first.headers["x-gateway-served-model"] == "simulator-1"
    assert first.headers["x-request-id"]
    a = first.json()["choices"][0]["message"]["content"]
    b = second.json()["choices"][0]["message"]["content"]
    assert a == b == "Simulator reply (seed 7): hello gateway"
    usage = first.json()["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_unknown_model_and_unknown_field():
    missing = chat(model="nope")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "model_not_found"
    unknown = chat(logit_bias={"1": 2})
    assert unknown.status_code == 400
    assert unknown.json()["error"]["type"] == "invalid_request_error"


def test_capability_failures_happen_before_dispatch():
    assert chat(n=2).json()["error"]["code"] == "capability_not_supported"
    too_long = chat(max_tokens=99999)
    assert too_long.status_code == 400
    assert too_long.json()["error"]["code"] == "capability_not_supported"


def test_tool_call_and_tool_result_round_trip():
    tools = [{"type": "function", "function": {
        "name": "get_weather",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}]
    resp = chat(messages=[{"role": "user", "content": 'call get_weather {"city": "Sharjah"}'}],
                tools=tools)
    message = resp.json()["choices"][0]["message"]
    assert resp.json()["choices"][0]["finish_reason"] == "tool_calls"
    call = message["tool_calls"][0]
    assert call["function"]["name"] == "get_weather"
    assert '"Sharjah"' in call["function"]["arguments"]

    follow = chat(messages=[
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "sunny, 31C"},
    ], tools=tools)
    assert "sunny, 31C" in follow.json()["choices"][0]["message"]["content"]


def test_structured_output_matches_schema_shape():
    resp = chat(response_format={"type": "json_schema", "json_schema": {
        "name": "answer", "strict": True,
        "schema": {"type": "object",
                   "properties": {"city": {"type": "string"},
                                  "temp_c": {"type": "integer"}},
                   "required": ["city", "temp_c"],
                   "additionalProperties": False}}})
    import json
    parsed = json.loads(resp.json()["choices"][0]["message"]["content"])
    assert set(parsed) == {"city", "temp_c"}
    assert isinstance(parsed["temp_c"], int)


def test_embeddings_are_deterministic_unit_vectors():
    body = {"model": "sim-embed", "input": ["gateway", "gateway", "other"]}
    data = client.post("/v1/embeddings", json=body).json()["data"]
    assert data[0]["embedding"] == data[1]["embedding"]
    assert data[0]["embedding"] != data[2]["embedding"]
    assert len(data[0]["embedding"]) == 384
    norm = sum(v * v for v in data[0]["embedding"]) ** 0.5
    assert abs(norm - 1.0) < 1e-5
    short = client.post("/v1/embeddings",
                        json={"model": "sim-embed", "input": "x", "dimensions": 16})
    assert len(short.json()["data"][0]["embedding"]) == 16


def test_fault_injection_maps_to_error_taxonomy():
    resp = client.post("/v1/chat/completions",
                       json={"model": "sim-fast",
                             "messages": [{"role": "user", "content": "hi"}]},
                       headers={"x-simulator-fault": "rate_limit"})
    assert resp.status_code == 429
    assert resp.json()["error"]["type"] == "rate_limit_error"
