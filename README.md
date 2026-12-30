# LLM Gateway

An OpenAI-compatible LLM gateway in Python and FastAPI. The point of the
project is control, not calling many providers: model aliases with
capability checks, honest disclosure of which model actually answered,
and a deterministic simulator provider so the whole API can be exercised
with no key and no quota.

This is an early, working slice. What exists today is the API contract
and the simulator. Auth, budgets, caching, guardrails and real provider
adapters are not built yet, and nothing here claims otherwise.

## What works now

- `POST /v1/chat/completions`, including streaming over SSE, tool calls
  and structured output (`json_object` and `json_schema`)
- `POST /v1/embeddings`
- `GET /v1/models` and `GET /v1/models/{id}`, with the capability matrix
  for each alias
- `GET /healthz` and `GET /readyz`
- Model aliases (`sim-fast`, `demo-fast`, `sim-embed`) mapped to provider
  and model pairs inside declared equivalence classes in `app/config.py`
- Served provider and model disclosed on every response through the
  `x-gateway-provider` and `x-gateway-served-model` headers
- Unknown request fields rejected with a 400 instead of silently ignored
- Capability failures (tools, strict schema, output limit, context limit,
  `n` other than 1) returned before any provider call
- OpenAI-shaped error envelope with request IDs on every response
- Simulator fault injection for tests (rate limit, provider error,
  mid-stream abort), off unless `GATEWAY_ALLOW_FAULT_INJECTION=1`

The simulator is not a language model. It replies deterministically from
the request, returns a tool call when one is forced or requested as
`call <tool_name> {json}`, builds JSON from a supplied schema, and
derives embedding vectors from a hash of the input. Identical requests
with the same seed produce identical replies, which is what makes it
useful in CI. Its embeddings carry no semantic similarity and should not
be used for retrieval.

## Compatibility

The official OpenAI Python SDK is tested against the gateway in CI:
model listing, chat, streaming, tool calls, structured output and
embeddings. See [docs/compatibility.md](docs/compatibility.md) for the
supported surface and the deliberate deviations.

## Measured results

Gateway overhead baseline, measured locally against the simulator with
`scripts/benchmark.py` (in-process ASGI transport, 300 iterations after
warm-up, raw output in `results/benchmark.json`):

| Path | p50 | p95 | p99 |
| --- | --- | --- | --- |
| Direct simulator call | 0.001 ms | 0.002 ms | 0.005 ms |
| Through the gateway (ASGI) | 0.864 ms | 1.069 ms | 1.507 ms |

These numbers cover gateway processing only. They say nothing about any
real provider's latency.

## Run it

With Docker Compose (gateway plus local Postgres and Redis):

```bash
docker compose up --build
```

Or directly:

```bash
pip install -e ".[dev]"
uvicorn app.main:app --port 8000
```

Then, with no key needed:

```bash
curl localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "sim-fast", "messages": [{"role": "user", "content": "hello"}]}'
```

The OpenAI Python SDK works by pointing `base_url` at
`http://localhost:8000/v1`.

## Tests

```bash
pytest -q
ruff check app tests scripts
```

## Limitations

- Simulator only. No real provider is called yet, so reply quality,
  token counts and embedding similarity are fixtures, not measurements
  of a model.
- No authentication, rate limiting or budgets yet. Do not expose this
  build publicly as an open endpoint.
- Token counts are a local approximation, used for sizing only.
- Streaming tool-call arguments and structured output follow the
  simulator rules above, not a model's judgement.

## Licence

MIT. See [LICENSE](LICENSE).
