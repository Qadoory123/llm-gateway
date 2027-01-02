"""Exact cache, plus semantic lookup in shadow mode.

The exact cache is the only cache that serves answers. A hit needs
the same scope, alias, equivalence class version, messages, tools,
response format and sampling settings, under the same cache policy
version. Scope is the tenant for authenticated calls. Anonymous
simulator and demo calls share a public scope, because those answers
are not private to anyone. Visitor-key calls are never cached, and
neither are tool calls, errors, streams, or prompts that look like
they carry a secret or personal data.

Semantic lookup never serves. When GATEWAY_SEMANTIC_CACHE=shadow it
embeds the last user message, finds the nearest entry in the same
scope and context, and logs whether it would have hit at the
configured threshold. The evaluation in scripts/evaluate_cache.py is
what decides whether serving is ever turned on, and the measured
false-hit rate is published in results/cache_eval.json either way.

Embeddings come from FastEmbed with bge-small when the optional
semantic extra is installed. Without it a small hashing embedder is
used so shadow mode still runs in CI and on the free demo instance.
The hashing embedder only sees word overlap, so its similarities are
not comparable to the evaluated model. Every shadow row records
which embedder produced it.
"""
import hashlib
import json
import math
import os
import re
from datetime import UTC, datetime, timedelta
from itertools import pairwise

from sqlalchemy import select

from .config import Alias
from .db import CacheEntry, SemanticShadow, get_session, utcnow
from .schemas import ChatRequest

# Bump this when the rules for what may be cached change. It is part
# of every key, so old entries stop matching instead of being served
# under rules they were not stored with.
POLICY_VERSION = 1
EMBEDDING_DIM = 384
DEFAULT_TTL_SECONDS = 3600
DEFAULT_THRESHOLD = 0.999

_SECRET_PATTERNS = (
    re.compile(r"\b(sk|gsk|ghp|github_pat|xox[baprs])[-_][A-Za-z0-9_-]{8,}"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    re.compile(r"\b(password|passwd|api[_ -]?key|secret)\s*[:=]\s*\S+", re.IGNORECASE),
)


def ttl_seconds() -> int:
    return int(os.environ.get("GATEWAY_CACHE_TTL_SECONDS",
                              str(DEFAULT_TTL_SECONDS)))


def exact_enabled() -> bool:
    return os.environ.get("GATEWAY_EXACT_CACHE", "on") != "off"


def semantic_mode() -> str:
    return os.environ.get("GATEWAY_SEMANTIC_CACHE", "off")


def semantic_threshold() -> float:
    return float(os.environ.get("GATEWAY_SEMANTIC_THRESHOLD",
                                str(DEFAULT_THRESHOLD)))


def scope_for(tenant_id: str | None, billing_mode: str) -> str:
    if tenant_id:
        return f"tenant:{tenant_id}"
    return "public:demo" if billing_mode == "demo" else "public:simulator"


def _looks_sensitive(req: ChatRequest) -> bool:
    for message in req.messages:
        text = message.content or ""
        if any(pattern.search(text) for pattern in _SECRET_PATTERNS):
            return True
    return False


def cacheable(req: ChatRequest, billing_mode: str) -> bool:
    """Whether this request may be served from or written to cache."""
    if not exact_enabled() or req.stream or billing_mode == "byok":
        return False
    if req.tools or req.tool_choice:
        return False
    # Sampling has to be pinned down. A temperature above zero with
    # no seed is a request for a fresh sample, so replaying an old
    # one would change what the client asked for.
    if req.temperature not in (None, 0) and req.seed is None:
        return False
    if any(message.role == "tool" for message in req.messages):
        return False
    return not _looks_sensitive(req)


def _canonical(req: ChatRequest, alias: Alias) -> dict:
    body = req.model_dump(mode="json", by_alias=True, exclude_none=True)
    body.pop("stream", None)
    body.pop("stream_options", None)
    body.pop("user", None)
    return {
        "policy": POLICY_VERSION,
        "alias": alias.name,
        "class": alias.equivalence_class,
        "class_version": alias.class_version,
        "request": body,
    }


def key_hash(req: ChatRequest, alias: Alias, scope: str) -> str:
    payload = {"scope": scope, **_canonical(req, alias)}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def context_hash(req: ChatRequest, alias: Alias) -> str:
    """Everything except the last user message. Semantic lookup only
    compares entries whose context matches, so a different system
    prompt or response format can never produce a hit."""
    body = _canonical(req, alias)
    messages = body["request"].get("messages", [])
    body["request"] = {**body["request"], "messages": messages[:-1]}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def last_user_text(req: ChatRequest) -> str:
    for message in reversed(req.messages):
        if message.role == "user" and message.content:
            return message.content
    return ""


def lookup(req: ChatRequest, alias: Alias, scope: str) -> dict | None:
    digest = key_hash(req, alias, scope)
    with get_session() as session:
        entry = session.get(CacheEntry, digest)
        if entry is None:
            return None
        if entry.expires_at is not None:
            expires = entry.expires_at
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=UTC)
            if expires < datetime.now(UTC):
                session.delete(entry)
                session.commit()
                return None
        entry.hits += 1
        body = json.loads(entry.response_json)
        session.commit()
        return body


def store(req: ChatRequest, alias: Alias, scope: str, body: dict,
          served_provider: str, served_model: str) -> None:
    if body.get("choices", [{}])[0].get("message", {}).get("tool_calls"):
        return
    digest = key_hash(req, alias, scope)
    embedding, embedder = embed_text(last_user_text(req))
    usage = body.get("usage") or {}
    with get_session() as session:
        entry = session.get(CacheEntry, digest) or CacheEntry(key_hash=digest)
        entry.scope = scope
        entry.alias = alias.name
        entry.policy_version = POLICY_VERSION
        entry.context_hash = context_hash(req, alias)
        entry.embedding_json = json.dumps([round(v, 6) for v in embedding])
        entry.embedder = embedder
        entry.response_json = json.dumps(body)
        entry.served_provider = served_provider
        entry.served_model = served_model
        entry.prompt_tokens = int(usage.get("prompt_tokens", 0))
        entry.completion_tokens = int(usage.get("completion_tokens", 0))
        entry.created_at = utcnow()
        entry.expires_at = utcnow() + timedelta(seconds=ttl_seconds())
        session.add(entry)
        session.commit()


def purge_scope(scope: str) -> int:
    with get_session() as session:
        rows = session.scalars(select(CacheEntry).where(
            CacheEntry.scope == scope)).all()
        for row in rows:
            session.delete(row)
        session.commit()
        return len(rows)


def stats() -> dict:
    with get_session() as session:
        entries = session.scalars(select(CacheEntry)).all()
        shadow = session.scalars(select(SemanticShadow)).all()
        return {
            "exact_entries": len(entries),
            "exact_hits": sum(entry.hits for entry in entries),
            "policy_version": POLICY_VERSION,
            "semantic_mode": semantic_mode(),
            "semantic_threshold": semantic_threshold(),
            "shadow_decisions": len(shadow),
            "shadow_would_hit": sum(1 for row in shadow if row.would_hit),
        }


# Embeddings. FastEmbed is optional and lazy, so the base install and
# the free demo instance stay small. The model downloads on first use
# when the extra is installed, which is why shadow mode is opt-in.

_fastembed_model = None
_fastembed_failed = False


def _fastembed(text: str) -> list[float] | None:
    global _fastembed_model, _fastembed_failed
    if _fastembed_failed:
        return None
    try:
        if _fastembed_model is None:
            from fastembed import TextEmbedding

            _fastembed_model = TextEmbedding(
                model_name="BAAI/bge-small-en-v1.5")
        vector = next(iter(_fastembed_model.embed([text])))
        return [float(v) for v in vector]
    except Exception:  # noqa: BLE001 - any load failure means fall back
        _fastembed_failed = True
        return None


def hashing_embed(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Word and character n-gram hashing. Deterministic, no download,
    and only a lexical signal. It exists so shadow mode and tests run
    anywhere, not as a substitute for the evaluated model."""
    vector = [0.0] * dim
    lowered = text.lower()
    words = re.findall(r"[a-z0-9]+", lowered)
    features = list(words)
    features += [f"{a} {b}" for a, b in pairwise(words)]
    features += [lowered[i:i + 4] for i in range(max(0, len(lowered) - 3))]
    for feature in features:
        digest = hashlib.sha256(feature.encode()).digest()
        index = int.from_bytes(digest[:4], "little") % dim
        vector[index] += 1.0 if digest[4] % 2 else -1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def embed_text(text: str) -> tuple[list[float], str]:
    if os.environ.get("GATEWAY_EMBEDDER") != "hashing":
        vector = _fastembed(text)
        if vector is not None:
            return vector, "fastembed:bge-small-en-v1.5"
    return hashing_embed(text), "hashing"


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (norm_a * norm_b)


def shadow_lookup(req: ChatRequest, alias: Alias, scope: str) -> float | None:
    """Log a would-hit decision. Returns the nearest similarity, or
    None when shadow mode is off or nothing is comparable. The caller
    always serves a fresh answer."""
    if semantic_mode() != "shadow":
        return None
    text = last_user_text(req)
    if not text:
        return None
    embedding, embedder = embed_text(text)
    ctx = context_hash(req, alias)
    best = 0.0
    with get_session() as session:
        rows = session.scalars(select(CacheEntry).where(
            CacheEntry.scope == scope,
            CacheEntry.alias == alias.name,
            CacheEntry.context_hash == ctx,
            CacheEntry.policy_version == POLICY_VERSION,
            CacheEntry.embedder == embedder)).all()
        for row in rows:
            if row.embedding_json:
                best = max(best, cosine(embedding,
                                        json.loads(row.embedding_json)))
        threshold = semantic_threshold()
        session.add(SemanticShadow(
            scope=scope, alias=alias.name, similarity=round(best, 6),
            threshold=threshold, would_hit=best >= threshold,
            embedder=embedder))
        session.commit()
    return best
