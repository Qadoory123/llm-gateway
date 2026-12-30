"""The official OpenAI Python SDK against the gateway, simulator-backed.

This is the compatibility contract: if the SDK cannot parse a response,
the gateway is wrong, whatever the raw JSON looks like.
"""
import asyncio
import json

import httpx
from openai import AsyncOpenAI

from app.main import app


def make_client() -> AsyncOpenAI:
    transport = httpx.ASGITransport(app=app)
    return AsyncOpenAI(api_key="not-needed-for-simulator",
                       base_url="http://gateway.test/v1",
                       http_client=httpx.AsyncClient(transport=transport))


def test_sdk_chat_stream_tools_structured_and_embeddings():
    async def run():
        client = make_client()

        models = await client.models.list()
        assert "sim-fast" in {m.id for m in models.data}

        chat = await client.chat.completions.create(
            model="sim-fast",
            messages=[{"role": "user", "content": "hello sdk"}])
        assert chat.choices[0].message.content == "Simulator reply: hello sdk"
        assert chat.usage.total_tokens > 0

        pieces = []
        stream = await client.chat.completions.create(
            model="sim-fast", stream=True,
            messages=[{"role": "user", "content": "stream via sdk"}])
        async for chunk in stream:
            pieces.append(chunk.choices[0].delta.content or "")
        assert "".join(pieces) == "Simulator reply: stream via sdk"

        tool_chat = await client.chat.completions.create(
            model="sim-fast",
            messages=[{"role": "user",
                       "content": 'call get_weather {"city": "Sharjah"}'}],
            tools=[{"type": "function", "function": {
                "name": "get_weather",
                "parameters": {"type": "object",
                               "properties": {"city": {"type": "string"}},
                               "required": ["city"]}}}])
        call = tool_chat.choices[0].message.tool_calls[0]
        assert call.function.name == "get_weather"
        assert json.loads(call.function.arguments) == {"city": "Sharjah"}

        structured = await client.chat.completions.create(
            model="sim-fast",
            messages=[{"role": "user", "content": "structured please"}],
            response_format={"type": "json_schema", "json_schema": {
                "name": "answer", "strict": True,
                "schema": {"type": "object",
                           "properties": {"ok": {"type": "boolean"}},
                           "required": ["ok"],
                           "additionalProperties": False}}})
        assert json.loads(structured.choices[0].message.content) == {"ok": True}

        embedding = await client.embeddings.create(model="sim-embed",
                                                   input="gateway")
        assert len(embedding.data[0].embedding) == 384

    asyncio.run(run())
