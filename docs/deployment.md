# Deployment

The live demo is at
[llm-gateway-3ru5.onrender.com](https://llm-gateway-3ru5.onrender.com),
running on free tiers only: one free Render web service from
`render.yaml`, Neon Postgres for the database, Upstash Redis for rate
limits, and Workers AI as the only configured live provider. Groq,
OpenRouter and Turnstile are not configured there. Render free
services spin down after idle time and take about a minute to wake,
so a slow first visit is expected behaviour, not an outage. Local
filesystem changes are lost on spin-down, which is why the database
matters.

## What needs an account

To run your own copy, these accounts are yours to make, in this
order. The service runs simulator-only until they exist:

1. A Neon Postgres project on the free tier. Its connection string
   becomes `DATABASE_URL`. This is where the daily demo budget lives,
   so it has to exist before any provider key is set. Without
   `DATABASE_URL` the gateway refuses live demo calls rather than
   keeping the budget on an ephemeral disk.
2. An Upstash Redis database on the free tier, as `REDIS_URL`. Rate
   limits fall back to a local bucket without it, which is weaker
   across restarts.
3. A Cloudflare account on the free Workers plan, with a Workers AI
   token, for `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`.
   Stay on the free plan so usage past the free allocation fails
   instead of billing.
4. Groq and OpenRouter keys if wanted, as `GROQ_API_KEY` and
   `OPENROUTER_API_KEY`. OpenRouter needs no credit purchase for the
   free models used here. Do not add a payment method to raise the
   free cap.
5. A Turnstile widget if the demo page needs bot protection. The
   secret goes in `TURNSTILE_SECRET_KEY` and the site key in
   `TURNSTILE_SITE_KEY`. The page at `/` renders the widget only when
   both are set, and sends the token as `x-turnstile-token` with
   demo calls.

Render generates the admin token and key pepper from the Blueprint.
Read the admin token back from the Render dashboard when you need the
kill switch. Never reuse the defaults from this repo.

## Steps

Apply the Blueprint in Render and pick this repository. Fill in the
environment variables it asks for. A Neon connection string can be
pasted as it comes: the gateway rewrites the `postgresql://` scheme
to the psycopg driver it ships with. Run the migrations against the
database before the first live call:

```bash
DATABASE_URL=<neon connection string> alembic upgrade head
```

Then check the deployment itself:

```bash
curl https://llm-gateway-3ru5.onrender.com/healthz
curl https://llm-gateway-3ru5.onrender.com/demo/status
curl https://llm-gateway-3ru5.onrender.com/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "sim-fast", "messages": [{"role": "user", "content": "hello"}]}'
```

The first request after idle time can take about a minute. That wake
time has not been measured properly yet. The local import time in
`results/routing_demo.json` is not a substitute for it.

## Turning live calls off

Set `GATEWAY_DEMO_KILL_SWITCH=1` and restart, or call the admin
endpoint, which takes effect without a restart:

```bash
curl -X POST https://llm-gateway-3ru5.onrender.com/admin/demo/kill-switch \
  -H "Authorization: Bearer $GATEWAY_ADMIN_TOKEN" \
  -H 'content-type: application/json' \
  -d '{"enabled": true}'
```

The simulator and visitor keys keep working. Only owner-funded calls
stop.
