# LLM Gateway

An OpenAI-compatible LLM gateway in Python and FastAPI. I am building
it to learn how the control side of a gateway works: who is allowed to
call which model, how much they can spend, and what happens when
requests race each other. Calling many providers is the easy part and
comes later.

Right now it serves a deterministic simulator provider. That sounds
like a toy, but it means the whole API, including streaming, tool calls
and structured output, can be tested in CI with no key and no quota.
Real provider adapters are not built yet. Caching and guardrails are
not built yet either, and nothing here claims otherwise.

## What works

Chat completions at `POST /v1/chat/completions`, with streaming over
SSE, tool calls and structured output. Embeddings at
`POST /v1/embeddings`. `GET /v1/models` lists the aliases
(`sim-fast`, `demo-fast`, `sim-embed`) with what each route supports.
Aliases map to provider and model pairs inside an equivalence class in
`app/config.py`, and every response says which provider and model
actually answered, in the body and in headers. Unknown request fields
are rejected with a 400. A request the model cannot do, like tools on
a route without them, fails before any provider call.

The simulator is not a language model. It echoes the last user message
in a fixed template, returns a tool call when one is forced or asked
for as `call <tool_name> {json}`, builds JSON from a supplied schema,
and derives embedding vectors from a hash of the input. Same request,
same seed, same reply. Its embeddings have no semantic similarity, so
do not use them for retrieval.

The official OpenAI Python SDK is tested against the gateway in CI.
[docs/compatibility.md](docs/compatibility.md) lists the supported
surface and where it deliberately differs from OpenAI.

## Keys, budgets and rate limits

Tenants get virtual API keys with scopes, a model allowlist, expiry,
revocation and rotation. Only a hash of each key is stored. Requests
reserve their worst-case cost before dispatch and settle actual usage
after, in an append-only ledger. Budgets are checked against spend
plus reservations still in flight. Idempotency keys replay the stored
response instead of charging twice. Rate limits are token buckets per
key, in Redis when configured and local otherwise.

Money is shadow money in integer microunits, priced for the simulator
so the budget logic can be tested before real providers exist. The
detail is in [docs/auth-and-ledger.md](docs/auth-and-ledger.md).

Measured with `scripts/measure_limits.py` against the simulator:
20 concurrent requests sharing one idempotency key produced 1 settled
request, a burst of 40 against a 10 requests-per-minute limit let
exactly 10 through, and a provider error after reservation left 0
spent and 0 reserved. Raw output is in `results/auth_ledger.json`.

## Measured overhead

Gateway overhead against the simulator, measured locally with
`scripts/benchmark.py` over in-process ASGI transport, 300 iterations
after warm-up. Raw output is in `results/benchmark.json`.

| Path | p50 | p95 | p99 |
| --- | --- | --- | --- |
| Direct simulator call | 0.001 ms | 0.002 ms | 0.005 ms |
| Through the gateway (ASGI) | 0.864 ms | 1.069 ms | 1.507 ms |

That is gateway processing only. It says nothing about any real
provider's latency.

## Run it

With Docker Compose, which also starts local Postgres and Redis:

```bash
docker compose up --build
```

Or directly, with SQLite and no Redis:

```bash
pip install -e ".[dev]"
uvicorn app.main:app --port 8000
```

No key is needed for the simulator:

```bash
curl localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "sim-fast", "messages": [{"role": "user", "content": "hello"}]}'
```

The OpenAI Python SDK works by pointing `base_url` at
`http://localhost:8000/v1`.

To try keys and budgets, set an admin token and create a tenant:

```bash
export GATEWAY_ADMIN_TOKEN=local-admin-token
export GATEWAY_KEY_PEPPER=local-dev-pepper
curl -X POST localhost:8000/admin/tenants \
  -H "Authorization: Bearer $GATEWAY_ADMIN_TOKEN" \
  -H 'content-type: application/json' \
  -d '{"name": "me", "budget_microunits": 100000}'
```

Then create a key under `/admin/tenants/{id}/keys`, use it as a bearer
token on `/v1` calls, and check `GET /v1/usage`. Set
`GATEWAY_AUTH_MODE=required` if anonymous calls should be refused.
Change the admin token and pepper before deploying anywhere. The
defaults in this repo are public.

## Tests

```bash
pytest -q
ruff check app tests scripts
```

## Limitations

Simulator only, so reply quality, token counts and embedding
similarity are fixtures. Token counts are a local approximation used
for sizing and shadow pricing. The budget check is serialised inside
one process; several processes on Postgres would need a tenant row
lock as well. Auth defaults to off for the demo, so do not expose a
deployment publicly without setting `GATEWAY_AUTH_MODE=required` and
real secrets.

## Licence

MIT. See [LICENSE](LICENSE).
