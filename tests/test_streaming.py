import json
import os

os.environ["GATEWAY_ALLOW_FAULT_INJECTION"] = "1"

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def stream_events(body, headers=None):
    with client.stream("POST", "/v1/chat/completions", json=body,
                       headers=headers or {}) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        raw = "".join(resp.iter_text())
    events = []
    for block in raw.strip().split("\n\n"):
        assert block.startswith("data: ")
        payload = block[len("data: "):]
        events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def test_streaming_chat_sse_framing_and_usage():
    events = stream_events({
        "model": "sim-fast", "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": "stream this please"}]})
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
    assert text == "Simulator reply: stream this please"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["usage"]["total_tokens"] > 0
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)


def test_streaming_tool_call_arguments_accumulate():
    tools = [{"type": "function", "function": {
        "name": "get_weather",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}]
    events = stream_events({
        "model": "sim-fast", "stream": True, "tools": tools,
        "messages": [{"role": "user",
                      "content": 'call get_weather {"city": "Dubai"}'}]})
    fragments, name = "", None
    for chunk in events[:-1]:
        for call in chunk["choices"][0]["delta"].get("tool_calls") or []:
            assert call["index"] == 0
            name = call["function"].get("name") or name
            fragments += call["function"].get("arguments") or ""
    assert name == "get_weather"
    assert json.loads(fragments) == {"city": "Dubai"}
    assert events[-2]["choices"][0]["finish_reason"] == "tool_calls"


def test_mid_stream_abort_is_one_in_band_error_and_no_done():
    events = stream_events({
        "model": "sim-fast", "stream": True,
        "messages": [{"role": "user", "content": "one two three four five"}]},
        headers={"x-simulator-fault": "abort_after_2"})
    assert events[-1]["error"]["code"] == "stream_aborted"
    assert "[DONE]" not in events
