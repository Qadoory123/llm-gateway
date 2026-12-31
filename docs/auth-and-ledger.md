# Auth, budgets and the ledger

Virtual API keys sit in front of the model aliases. A key belongs to a
tenant and can carry its own budget, rate limits, scopes and model
allowlist. Admin endpoints use a separate token from the environment,
never a tenant key.

## Keys

A key looks like `gw_<prefix>_<secret>`. It is shown once when created.
The database stores the prefix, which is just a lookup id, and an
HMAC-SHA-256 hash of the whole key made with a pepper from
`GATEWAY_KEY_PEPPER`. The secret part is never stored, and request logs
only carry method, path and status. A test sends a canary key through
the API and then greps the database dump and the logs for it.

Keys can be revoked, given an expiry, or rotated. Rotation issues a
replacement with the same settings and revokes the old key straight
away. There is no overlap window.

Set `GATEWAY_AUTH_MODE=required` to make every `/v1` call need a key.
The default is `off`, so the simulator demo runs with no key. A gateway
key sent in off mode is still checked and charged. An invalid one is
rejected rather than treated as anonymous.

## Money

Amounts are integer microunits. Prices are shadow prices, made up for
the simulator so budgets can be tested before real providers exist.
The current table charges 1 microunit per input token and 2 per output
token for `simulator-1`. It is versioned in `app/ledger.py`.

Each authenticated request reserves the worst case before dispatch:
prompt tokens plus the full output cap. After the provider answers,
the actual usage settles and the rest of the reservation is released.
If the provider fails first, the whole reservation is released and
nothing is charged. A stream that aborts part way settles for the
prompt and the text that was actually sent.

Ledger rows are append only, with `reserve`, `settle` and `release`
kinds. Spend is the sum of settle rows. Reservations still in flight
count against the budget, so two concurrent requests cannot spend the
same headroom. Tenant and key budgets are both checked, and a request
that would pass either one is refused with 402 before dispatch.

Reservations left in flight by a crashed process are released after
15 minutes, so they do not block the budget forever.

One honest limit: the budget check and reservation are serialised by a
lock in this process, with the database unique constraint on
idempotency as a backstop. Running several processes against Postgres
should also take a row lock on the tenant row. That is not built yet.

## Idempotency

Send an `Idempotency-Key` header on a non-streaming chat request and a
retry with the same body replays the stored response, marked with
`x-idempotent-replay: true`, without a second charge. The same key
with a different body returns 409. Keys are scoped per tenant. The
stored response is kept so it can be replayed, which means completion
text for idempotent requests lives in the database. Prompts are never
stored, only a hash of the body.

## Rate limits

Each key has a requests-per-minute and an estimated-tokens-per-minute
token bucket. The token estimate is prompt tokens plus the output cap,
taken before dispatch. Anonymous simulator calls are limited per IP.

With `REDIS_URL` set, buckets live in Redis and a Lua script does the
check and decrement atomically. Without Redis, or if Redis stops
answering, a local in-process bucket takes over. Set
`GATEWAY_RATE_LIMIT_FAIL_CLOSED=1` if a Redis outage should reject
requests instead. That setting is meant for traffic that spends real
quota.

## Measured behaviour

From `scripts/measure_limits.py`, simulator provider, SQLite, local
limiter. Raw output is in `results/auth_ledger.json`.

| Check | Result |
| --- | --- |
| 20 concurrent requests, one idempotency key | 20 ok, 1 completion id, 1 settled request |
| Burst of 40 against a 10 rpm limit | 10 accepted, 30 rate limited |
| Provider error after reservation | 0 spent, 0 left reserved |

## Usage

`GET /v1/usage` with a tenant key returns settled requests, token
totals, spend, outstanding reservations and recent requests for that
key. There is no usage UI.

## Database

SQLite by default, Postgres through `DATABASE_URL`. Tables are created
on first use for local runs. For a real deployment run the Alembic
migration instead:

```bash
DATABASE_URL=postgresql+psycopg://... alembic upgrade head
```
