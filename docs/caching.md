# Caching

The exact cache serves answers. The semantic cache does not, and the
measurement below is why.

## Exact cache

A repeat non-streaming request can be served from the database
instead of a provider. The key covers the scope, the alias and its
equivalence class version, the full message list, tools, response
format and sampling settings, under a cache policy version. Scope is
the tenant for authenticated calls. Anonymous simulator and demo
calls share a public scope, since those answers are not private to
anyone. One tenant can never read another tenant's entry, and there
are tests for that.

Some requests are never cached. Visitor-key calls, tool calls,
streams, errors, and prompts that look like they carry a secret or
personal data are all skipped. So is a temperature above zero with
no seed, because that is a request for a fresh sample. Entries expire
after an hour by default and stop matching when the policy version
moves. An admin can purge a tenant's entries, or the public scopes,
at `POST /admin/cache/purge`.

A hit spends no provider quota and charges the tenant nothing. It is
checked before budget is reserved or a demo call is counted, so a
repeat demo prompt does not eat the daily budget. Responses say
`x-gateway-cache: exact` or `miss`, and `GET /demo/status` includes
entry and hit counts. Degraded demo traffic is not served from
cache. When live calls are off, the simulator answers and says why,
instead of replaying an older real answer.

Measured locally with `scripts/measure_cache.py`, in-process ASGI
against the simulator, 200 misses and 200 hits: a miss took a median
of 6.401 ms of gateway processing, an exact hit 5.269 ms. The saving
that matters is not those milliseconds. It is the provider call that
does not happen, one demo budget call per hit. Raw output is in
`results/cache_latency.json`.

## Semantic cache, shadow only

Semantic lookup embeds the last user message and compares it with
entries in the same scope whose context also matches, meaning the
same system prompt, tools and response format. With
`GATEWAY_SEMANTIC_CACHE=shadow` it logs whether the nearest entry
would have been served at the configured threshold, and then serves
a fresh answer anyway. No prompt text is stored in the shadow log,
only the similarity, the threshold and which embedder produced it.

Embeddings come from FastEmbed with `BAAI/bge-small-en-v1.5` when
the optional semantic extra is installed
(`pip install -e ".[semantic]"`). Without it a small hashing
embedder runs instead, so shadow mode works in CI and on the free
demo instance. The hashing embedder only sees word overlap, so its
similarities are not comparable to the evaluated model, and every
shadow row records which one was used. Embeddings are stored as JSON
floats so the same schema runs on SQLite and Postgres. On Postgres
with pgvector available that column is the one to swap for a vector
column, and the lookup is a scan over one scope's entries either way
at this size.

## The evaluation

`scripts/evaluate_cache.py` measures false hits on two labelled sets
of prompt pairs. PAWS-Wiki `labeled_final` is the public one, pairs
with high word overlap labelled paraphrase or not. A seeded sample
of 2,000 validation pairs picked the threshold and 2,000 test pairs
were held out. The second set is 46 hand-written gateway pairs in
`eval/adversarial_pairs.jsonl`: negation flips, number and date
changes, entity swaps and task swaps. The embedder was FastEmbed
bge-small. PAWS data is downloaded at run time, not vendored. It may
be freely used for any purpose with acknowledgement of Google LLC
as the source, per the licence in the
[google-research-datasets/paws](https://github.com/google-research-datasets/paws)
repository, checked January 2027. PAWS-QQP is not used.

The result was not close. PAWS pairs are long near-duplicates, so
their similarities pile up near 1 for both classes. At a 0.92
threshold, a number that sounds strict, 95.8% of non-paraphrase
validation pairs would have been served a wrong cached answer. Even
at 0.999, the strictest threshold tried, the validation false-hit
rate was 1.6% and the held-out test rate was 1.01% (11 of 1,089,
95% interval 0.56% to 1.80%), above the 1% ceiling set before
running it. Only 4.2% of held-out paraphrases would have hit at
that threshold, so there is little quota to save either. None of the
34 adversarial negatives would have hit at 0.999, and none of the 12
paraphrases would have either. Short prompts sit at lower
similarities than PAWS sentences, which is its own warning about
picking one threshold for both.

So semantic serving stays off. Shadow logging is there to collect
would-hit rates on real traffic shapes, and the threshold sweep,
precision and false-hit rates with intervals are in
`results/cache_eval.json` for anyone who wants to argue with the
decision.
