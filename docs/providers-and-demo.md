# Providers, routing and the demo budget

`demo-fast` is the only alias that can reach a real provider. It tries
Workers AI first, then Groq, then OpenRouter free models. That order
spends the scarcest quota last. Every route in the alias supports the
same declared features, so failover never lands a request on a model
that cannot do what was asked. Tools and strict schemas differ across
these providers, so the alias does not offer them and a request that
needs them fails at the gateway before any quota is spent.

Only allowlisted model IDs can be dispatched, checked again at call
time in `app/providers.py`. OpenRouter models must end in `:free`, and
the gateway never sends OpenRouter a fallback list, because a fallback
to a paid model would bill even when the first model was free. If
OpenRouter ever answers with a model that is not free, the gateway
treats it as a provider failure and stops using the route. That cannot
undo a call that already happened, but it stops the next one.

A quota, auth or transient failure moves to the next route. A
validation failure stops the request, because the request itself is
the problem. Repeated failures open a circuit breaker for that
provider and model. A 429 opens a quota breaker until the provider's
retry-after. There are no active health checks against real
providers, because a probe spends the same quota as a visitor.

Streaming fails over only before the first event reaches the client.
After that point a provider failure is one in-band error event, the
partial usage settles once, and output already sent is not replayed.
Closing the client stream closes the upstream call.

## Who pays

The simulator is free and unlimited. It is the default, and it is also
the fallback when live calls cannot happen. A degraded response says
so in the `x-gateway-degraded` header and in the `gateway` object in
the body. The simulator is never presented as a real model.

Owner-funded demo calls sit behind a daily budget per provider,
counted in the database before dispatch. Failed attempts count,
because the providers count them too. The starting caps are 300
Workers AI calls a day, 20 Groq and 20 OpenRouter. A visitor address
and a demo session each get 10 live calls a day, output is capped at
300 tokens, and only a few live calls run at once. With a Turnstile
secret configured, a live call also needs a fresh Turnstile token.
The kill switch stops owner-funded calls immediately, either through
`GATEWAY_DEMO_KILL_SWITCH=1` or `POST /admin/demo/kill-switch`.

These caps are settings, not a claim about what any provider allows.
Free limits change, and the exact numbers for an account are in that
account's console. The caps here are set well inside the free tiers
checked in January 2027, and the provider's own 429 is still handled
as quota exhaustion. Stay on free plans so usage past a free
allocation fails instead of billing.

`GET /demo/status` shows today's counts, caps, breaker states and
whether each provider is configured. It shows nothing about keys or
visitors.

## Visitor keys

A visitor can bring their own provider key with two headers:

```bash
curl localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -H 'x-gateway-byok-provider: groq' \
  -H 'x-gateway-byok-key: <visitor key>' \
  -d '{"model": "demo-fast", "messages": [{"role": "user", "content": "hello"}]}'
```

The provider is picked from a fixed list and maps to a fixed host.
There is no base URL input, redirects are not followed, and the model
still comes from the alias allowlist. The key is held in memory for
that one request. It is never stored, logged, cached or put in the
ledger. The request row records the provider, token counts and
`billing_mode: byok`, with zero settled against any tenant budget.
Rate limits still apply, because the gateway's egress is still the
gateway's problem.

Do not send anything sensitive to a free provider endpoint. Free
tiers can have different data terms from paid ones, and some free
models log prompts. Check the provider's terms for the model you use.
