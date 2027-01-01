"""Reservation and settlement ledger.

Money here is shadow money in integer microunits, so free providers
still get priced and budgets can be tested honestly. Prices are per
token and versioned. They are made up for the simulator, not a claim
about any real provider.

Flow per request: reserve the worst case before dispatch, settle the
actual usage after, release whatever is left. Ledger rows are append
only. A tenant's spend is the sum of settle rows. Outstanding
reservations count against the budget too, so concurrent requests
cannot each spend the same headroom.
"""
import hashlib
import json
import os
import threading
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select

from .db import GatewayRequest, LedgerEntry, ProviderAttempt, get_session, utcnow
from .errors import GatewayError
from .security import AuthContext

PRICE_VERSION = "shadow-1"
# microunits per token: (input, output)
PRICES: dict[str, tuple[int, int]] = {
    "simulator-1": (1, 2),
    "simulator-embed-1": (1, 0),
}
DEFAULT_PRICE = (1, 2)


def price(model: str, prompt_tokens: int, completion_tokens: int) -> int:
    input_price, output_price = PRICES.get(model, DEFAULT_PRICE)
    return prompt_tokens * input_price + completion_tokens * output_price


def body_hash(body: dict) -> str:
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _spent(session, tenant_id: str, api_key_id: str | None = None) -> int:
    query = select(func.coalesce(func.sum(LedgerEntry.amount_microunits), 0)).where(
        LedgerEntry.tenant_id == tenant_id, LedgerEntry.kind == "settle")
    if api_key_id:
        query = query.where(LedgerEntry.api_key_id == api_key_id)
    return int(session.scalar(query) or 0)


def _outstanding(session, tenant_id: str, api_key_id: str | None = None) -> int:
    # Reservations still in flight. Settled requests are already counted
    # in spend, so they must not count here as well.
    query = select(
        func.coalesce(func.sum(GatewayRequest.reserved_microunits), 0)).where(
        GatewayRequest.tenant_id == tenant_id,
        GatewayRequest.status == "in_progress")
    if api_key_id:
        query = query.where(GatewayRequest.api_key_id == api_key_id)
    return int(session.scalar(query) or 0)



def reconcile_stale() -> int:
    """Release reservations left in flight by a crashed process.

    Without this, one dead request would count against the budget
    forever. Returns how many were released.
    """
    ttl = int(os.environ.get("GATEWAY_RESERVATION_TTL_SECONDS", "900"))
    cutoff = datetime.now(UTC) - timedelta(seconds=ttl)
    released = 0
    with get_session() as session:
        rows = session.scalars(select(GatewayRequest).where(
            GatewayRequest.status == "in_progress")).all()
        for row in rows:
            created = row.created_at
            if created is not None and created.tzinfo is None:
                created = created.replace(tzinfo=UTC)
            if created is not None and created < cutoff:
                row.status = "failed"
                row.finished_at = utcnow()
                row.idempotency_key = None
                if row.tenant_id:
                    session.add(LedgerEntry(
                        tenant_id=row.tenant_id, api_key_id=row.api_key_id,
                        request_id=row.id, kind="release",
                        amount_microunits=row.reserved_microunits,
                        price_version=PRICE_VERSION))
                released += 1
        if released:
            session.commit()
    return released


def usage_summary(tenant_id: str, api_key_id: str | None = None) -> dict:
    with get_session() as session:
        requests = session.scalar(
            select(func.count(GatewayRequest.id)).where(
                GatewayRequest.tenant_id == tenant_id,
                GatewayRequest.status == "settled")) or 0
        tokens = session.execute(
            select(func.coalesce(func.sum(GatewayRequest.prompt_tokens), 0),
                   func.coalesce(func.sum(GatewayRequest.completion_tokens), 0))
            .where(GatewayRequest.tenant_id == tenant_id,
                   GatewayRequest.status == "settled")).one()
        return {
            "tenant_id": tenant_id,
            "settled_requests": int(requests),
            "prompt_tokens": int(tokens[0]),
            "completion_tokens": int(tokens[1]),
            "spent_microunits": _spent(session, tenant_id, api_key_id),
            "outstanding_reserved_microunits": _outstanding(
                session, tenant_id, api_key_id),
        }


# One lock per process around reserve and idempotency claim. The database
# unique constraint on (tenant, idempotency key) is the backstop, and
# budget checks read committed ledger sums inside the same section, so
# two threads cannot reserve against the same headroom. A multi process
# deployment on Postgres should also take a row lock on the tenant;
# that is noted in docs/auth-and-ledger.md.
_reserve_lock = threading.Lock()


def find_replay(auth: AuthContext, idempotency_key: str,
                digest: str) -> dict | None:
    with get_session() as session:
        existing = session.scalar(select(GatewayRequest).where(
            GatewayRequest.tenant_id == auth.tenant.id,
            GatewayRequest.idempotency_key == idempotency_key))
        if existing is None:
            return None
        if existing.body_hash != digest:
            raise GatewayError(
                409, "Idempotency-Key was already used with a different body",
                "invalid_request_error", "idempotency_conflict")
        if existing.status == "settled" and existing.response_json:
            return json.loads(existing.response_json)
        return None


def reserve(auth: AuthContext, alias: str, served_provider: str,
            served_model: str, worst_case_microunits: int,
            idempotency_key: str | None, digest: str,
            prompt_tokens: int, billing_mode: str = "tenant") -> str:
    """Check budgets and write the reservation. Returns the request id.

    A visitor-key request reserves zero. The visitor pays the provider,
    so the tenant budget must not be charged for it, but the request and
    its attempts are still recorded.
    """
    reconcile_stale()
    with _reserve_lock, get_session() as session:
        for budget, spent, outstanding, label in (
            (auth.tenant.budget_microunits,
             _spent(session, auth.tenant.id),
             _outstanding(session, auth.tenant.id), "tenant"),
            (auth.key.budget_microunits,
             _spent(session, auth.tenant.id, auth.key.id),
             _outstanding(session, auth.tenant.id, auth.key.id), "key"),
        ):
            if budget is not None and spent + outstanding + worst_case_microunits > budget:
                raise GatewayError(
                    402, f"{label} budget exceeded", "billing_error",
                    "insufficient_budget")
        request = GatewayRequest(
            id=uuid.uuid4().hex, tenant_id=auth.tenant.id,
            api_key_id=auth.key.id, alias=alias,
            served_provider=served_provider, served_model=served_model,
            billing_mode=billing_mode,
            status="in_progress", idempotency_key=idempotency_key,
            body_hash=digest, prompt_tokens=prompt_tokens,
            reserved_microunits=worst_case_microunits)
        session.add(request)
        session.flush()
        session.add(LedgerEntry(
            tenant_id=auth.tenant.id, api_key_id=auth.key.id,
            request_id=request.id, kind="reserve",
            amount_microunits=worst_case_microunits,
            price_version=PRICE_VERSION))
        session.commit()
        return request.id


def start_anonymous(alias: str, billing_mode: str, digest: str,
                    prompt_tokens: int) -> str:
    """Record a request with no tenant, so demo and visitor-key calls
    still leave an attempt trail. No ledger entry is written, because
    no tenant budget is involved."""
    with get_session() as session:
        request = GatewayRequest(
            id=uuid.uuid4().hex, tenant_id=None, api_key_id=None,
            alias=alias, billing_mode=billing_mode, status="in_progress",
            body_hash=digest, prompt_tokens=prompt_tokens,
            reserved_microunits=0)
        session.add(request)
        session.commit()
        return request.id


def _add_attempts(session, request, attempts, fallback_outcome: str,
                  fallback_detail: str = "") -> None:
    if attempts:
        for attempt in attempts:
            data = attempt.as_dict() if hasattr(attempt, "as_dict") else attempt
            session.add(ProviderAttempt(
                request_id=request.id, provider=data["provider"],
                model=data["model"], outcome=data["outcome"],
                detail=(data.get("detail") or "")[:200],
                status_code=data.get("status_code"),
                latency_ms=data.get("latency_ms"),
                ttft_ms=data.get("ttft_ms")))
    elif request.served_provider:
        session.add(ProviderAttempt(
            request_id=request.id, provider=request.served_provider,
            model=request.served_model, outcome=fallback_outcome,
            detail=fallback_detail[:200]))


def settle(request_id: str, completion_tokens: int, actual_microunits: int,
           response: dict | None = None, outcome: str = "ok",
           attempts=None, served_provider: str | None = None,
           served_model: str | None = None,
           prompt_tokens: int | None = None) -> None:
    with get_session() as session:
        request = session.get(GatewayRequest, request_id)
        if request is None or request.status != "in_progress":
            return  # settling twice is a no-op, never a second charge
        if served_provider:
            request.served_provider = served_provider
        if served_model:
            request.served_model = served_model
        if prompt_tokens is not None:
            request.prompt_tokens = prompt_tokens
        request.completion_tokens = completion_tokens
        request.settled_microunits = actual_microunits
        request.status = "settled"
        request.finished_at = utcnow()
        if response is not None and request.idempotency_key:
            request.response_json = json.dumps(response)
        if request.tenant_id:
            session.add(LedgerEntry(
                tenant_id=request.tenant_id, api_key_id=request.api_key_id,
                request_id=request.id, kind="settle",
                amount_microunits=actual_microunits,
                price_version=PRICE_VERSION))
            remainder = request.reserved_microunits - actual_microunits
            if remainder > 0:
                session.add(LedgerEntry(
                    tenant_id=request.tenant_id,
                    api_key_id=request.api_key_id,
                    request_id=request.id, kind="release",
                    amount_microunits=remainder, price_version=PRICE_VERSION))
        _add_attempts(session, request, attempts, outcome)
        session.commit()


def release(request_id: str, detail: str = "", attempts=None,
            served_provider: str | None = None,
            served_model: str | None = None) -> None:
    """Provider failed before producing usage. Nothing is charged."""
    with get_session() as session:
        request = session.get(GatewayRequest, request_id)
        if request is None or request.status != "in_progress":
            return
        if served_provider:
            request.served_provider = served_provider
        if served_model:
            request.served_model = served_model
        request.status = "failed"
        request.finished_at = utcnow()
        # Drop the idempotency claim so the client can retry the same key.
        request.idempotency_key = None
        if request.tenant_id:
            session.add(LedgerEntry(
                tenant_id=request.tenant_id, api_key_id=request.api_key_id,
                request_id=request.id, kind="release",
                amount_microunits=request.reserved_microunits,
                price_version=PRICE_VERSION))
        _add_attempts(session, request, attempts, "error", detail)
        session.commit()


def recent_requests(tenant_id: str, limit: int = 20) -> list[dict]:
    with get_session() as session:
        rows = session.scalars(
            select(GatewayRequest)
            .where(GatewayRequest.tenant_id == tenant_id)
            .order_by(GatewayRequest.created_at.desc())
            .limit(limit)).all()
        return [{
            "id": row.id, "alias": row.alias,
            "served_provider": row.served_provider,
            "served_model": row.served_model, "status": row.status,
            "prompt_tokens": row.prompt_tokens,
            "completion_tokens": row.completion_tokens,
            "settled_microunits": row.settled_microunits,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        } for row in rows]
