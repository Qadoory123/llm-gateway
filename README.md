# LLM Gateway

An OpenAI-compatible LLM gateway in Python and FastAPI. I am building
it to learn how the control side of a gateway works: who is allowed to
call which model, how much they can spend, and what happens when
requests race each other.

It serves a deterministic simulator by default, which needs no key and
no quota, so the whole API can be tested in CI. On top of that there
is a demo alias that can call real free providers inside a hard daily
budget, and a visitor can bring their own provider key for one
request. Repeat requests can be served from an exact cache. Semantic
caching only logs what it would have done, for reasons measured
below. Guardrails are not built yet.

Live demo: [llm-gateway-3ru5.onrender.com](https://llm-gateway-3ru5.onrender.com).
It runs on a free instance that spins down when idle, so the first
visit after a break can take about a minute. The page there can call
the simulator and the demo alias and shows which provider answered.

## What works

Chat completions at `POST /v1/chat/completions`, with streaming over
SSE, tool calls and structured output on the simulator route.
Embeddings at `POST /v1/embeddings`. `GET /v1/models` lists the
aliases (`sim-fast`, `demo-fast`, `sim-embed`), the routes behind each
one, and what each route supports. Aliases map to provider and model
pairs inside an equivalence class in `app/config.py`, and every
response says which provider and model actually answered, in the body
and in headers. Unknown request fields are rejected with a 400. A
request the model cannot do, like tools on a route without them,
fails before any provider call.

The simulator is not a language model. It echoes the last user message
in a fixed template, returns a tool call when one is forced or asked
for as `call <tool_name> {json}`, builds JSON from a supplied schema,
and derives embedding vectors from a hash of the input. Same request,
same seed, same reply. Its embeddings have no semantic similarity, so
do not use them for retrieval.

The official OpenAI Python SDK is tested against the gateway in CI.
[docs/compatibility.md](docs/compatibility.md) lists the supported
surface and where it deliberately differs from OpenAI.

## Real providers and the demo budget

`demo-fast` tries Workers AI, then Groq, then OpenRouter free models,
in that order so the scarcest quota is spent last. Only allowlisted
model IDs can be dispatched. OpenRouter models must end in `:free`,
and the gateway never sends a fallback list, so there is no path to a
paid model. Failover stays inside the alias's equivalence class. A
stream fails over only before the first event reaches the client.
After that, a provider failure is one in-band error and the partial
usage settles once.

Live demo calls are capped in the database before dispatch: 300
Workers AI calls a day, 20 Groq, 20 OpenRouter, 10 per visitor, 300
output tokens at most. Failed attempts count, because the providers
count them. When the budget is gone, or no provider is configured, or
the kill switch is on, the simulator answers instead and the response
says so in an `x-gateway-degraded` header. `GET /demo/status` shows
today's counts and caps. The detail, including visitor keys, is in
[docs/providers-and-demo.md](docs/providers-and-demo.md).

A visitor key is used for one request and never stored or logged.
The provider comes from a fixed list with fixed hosts. There is no
base URL input.

Measured with fake providers by `scripts/measure_routing.py`, so no
quota was spent: a 500 from the first route failed over to Groq in 2
live calls, quota exhaustion on every route degraded to the
simulator, 100 requests against a daily cap of 5 dispatched exactly 5
live calls, and 20 requests from one visitor against a cap of 3
dispatched 3. `scripts/abuse_check.py` sends 500 requests rotating
session ids and checks the caps hold and no paid model is reachable.
Raw output is in `results/routing_demo.json`.

Real provider latency is barely measured so far. Three short Groq
calls with `openai/gpt-oss-20b` took a median of 752 ms end to end
from my machine, process start included. That is a sanity check, not
a benchmark. The live demo has answered from Workers AI
(`@cf/meta/llama-3.1-8b-instruct-fp8-fast`), which is the only live
provider configured there, but its latency is not measured yet.
OpenRouter is not configured on the demo. Raw output is in
`results/provider_latency.json`.

## Caching

Repeat non-streaming requests can be served from an exact cache in
the database. The key covers the tenant scope, alias, messages,
tools, response format and sampling settings, so one tenant never
reads another tenant's answer. Visitor-key calls, tool calls,
streams and prompts that look like they carry a secret are never
cached. A hit spends no provider quota and charges nothing, which
means a repeat demo prompt does not eat the daily budget. Locally, a
miss took a median of 6.401 ms of gateway processing and an exact
hit 5.269 ms, measured with `scripts/measure_cache.py`. The provider
call that does not happen is the real saving.

Semantic caching does not serve answers. It can log would-hit
decisions in shadow mode, and I measured why serving stays off. On
2,000 held-out PAWS-Wiki pairs with bge-small embeddings, even a
0.999 similarity threshold gave a 1.01% false-hit rate, above the 1%
ceiling I set beforehand, while only 4.2% of paraphrases would have
hit. At 0.92 the validation false-hit rate was 95.8%, because those
pairs are long near-duplicates. The sweep and intervals are in
`results/cache_eval.json`, and [docs/caching.md](docs/caching.md)
explains the setup.

## Keys, budgets and rate limits

Tenants get virtual API keys with scopes, a model allowlist, expiry,
revocation and rotation. Only a hash of each key is stored. Requests
reserve their worst-case cost before dispatch and settle actual usage
after, in an append-only ledger. Every provider attempt is recorded
separately from the single client charge. Budgets are checked against
spend plus reservations still in flight. Idempotency keys replay the
stored response instead of charging twice. Rate limits are token
buckets per key, in Redis when configured and local otherwise.

Money is shadow money in integer microunits. Free providers are
priced in shadow units too, so budgets still bite. The detail is in
[docs/auth-and-ledger.md](docs/auth-and-ledger.md).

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

`demo-fast` answers from the simulator until provider keys are set in
the environment. See `.env.example` for the variables and
[docs/deployment.md](docs/deployment.md) for the free-tier deployment
setup the live demo uses.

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
defaults in this repo are public, and live demo calls refuse to run
with the default pepper.

## Tests

```bash
pytest -q
ruff check app tests scripts
python scripts/abuse_check.py
python scripts/measure_cache.py
```

## Limitations

The simulator's reply quality, token counts and embedding similarity
are fixtures. Token counts for it are a local approximation used for
sizing and shadow pricing. Real provider token counts come from the
provider when it reports them, and are marked estimated when it does
not. The budget check is serialised inside one process; several
processes on Postgres would need a tenant row lock as well. The demo
budget has the same shape, one process counting in the database.
Auth defaults to off for the demo, so do not expose a deployment
publicly without setting real secrets. The exact cache stores
response bodies for cacheable prompts, which is why sensitive-looking
prompts are skipped, but that check is pattern matching, not a
guarantee. Semantic lookup is shadow only and its hashing fallback
embedder is a lexical signal, not the evaluated model. Free provider limits change,
and the demo caps are settings chosen to sit inside them, not a
guarantee about any provider.

## Licence

MIT. See [LICENSE](LICENSE).
