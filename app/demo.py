"""Protection for the public demo.

The simulator needs no protection, it costs nothing. Owner-funded live
calls are the scarce thing, so they sit behind several independent
limits and any one of them can stop the spending:

- a hard daily budget per provider, counted in the database before
  dispatch, failed attempts included
- a daily cap per visitor address and per demo session
- a short output cap, so one call cannot burn much quota
- a concurrency cap
- an optional Turnstile check
- a kill switch, by environment or admin endpoint

When a limit bites, the request is served by the simulator and says so
in a header. It never falls through to a paid model, because there is
no paid model on the allowlist to fall through to.

Starting caps are deliberately small. Free provider limits change and
the exact numbers belong to the account owner, so these are settings,
not claims about what a provider allows.
"""
import hashlib
import os
import threading
from datetime import UTC, datetime

import httpx
from sqlalchemy import select

from .db import DemoUsage, DemoVisitor, GatewaySetting, get_session

_lock = threading.Lock()
_concurrency = threading.BoundedSemaphore(64)
_concurrency_limit = 64

DEFAULT_DAILY_CAPS = {
    "workers_ai": 300,
    "groq": 20,
    "openrouter": 20,
}

TURNSTILE_VERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
_turnstile_transport: httpx.BaseTransport | None = None


def set_turnstile_transport_for_tests(transport) -> None:
    global _turnstile_transport
    _turnstile_transport = transport


def reset_state() -> None:
    global _concurrency, _concurrency_limit
    _concurrency = threading.BoundedSemaphore(64)
    _concurrency_limit = 64


def today() -> str:
    return datetime.now(UTC).date().isoformat()


def daily_cap(provider: str) -> int:
    env_name = f"GATEWAY_DEMO_DAILY_{provider.upper()}"
    return int(os.environ.get(env_name, DEFAULT_DAILY_CAPS.get(provider, 0)))


def visitor_daily_cap() -> int:
    return int(os.environ.get("GATEWAY_DEMO_VISITOR_DAILY", "10"))


def output_cap() -> int:
    return int(os.environ.get("GATEWAY_DEMO_MAX_OUTPUT_TOKENS", "300"))


def kill_switch_on() -> bool:
    if os.environ.get("GATEWAY_DEMO_KILL_SWITCH", "").lower() in ("1", "true"):
        return True
    with get_session() as session:
        row = session.get(GatewaySetting, "demo_kill_switch")
        return bool(row and row.value == "1")


def set_kill_switch(enabled: bool) -> None:
    with get_session() as session:
        row = session.get(GatewaySetting, "demo_kill_switch")
        if row is None:
            row = GatewaySetting(key="demo_kill_switch")
            session.add(row)
        row.value = "1" if enabled else "0"
        session.commit()


def hash_visitor(value: str) -> str:
    salt = os.environ.get("GATEWAY_KEY_PEPPER", "local-dev-pepper")
    return hashlib.sha256(f"{salt}:{value}".encode()).hexdigest()


def reserve_provider_call(provider: str) -> bool:
    """Count one owner-funded call against today's budget. False when
    the budget is gone. Counted before dispatch, so a burst of
    concurrent visitors cannot overspend."""
    cap = daily_cap(provider)
    if cap <= 0:
        return False
    with _lock, get_session() as session:
        row = session.get(DemoUsage, (today(), provider))
        if row is None:
            row = DemoUsage(day=today(), provider=provider, requests=0)
            session.add(row)
            session.flush()
        if row.requests >= cap:
            return False
        row.requests += 1
        session.commit()
        return True


def reserve_visitor_call(visitor_hashes: list[str]) -> bool:
    """Count one live call against each visitor identity presented.
    All identities must have room, or none is counted."""
    cap = visitor_daily_cap()
    if cap <= 0:
        return False
    with _lock, get_session() as session:
        rows = []
        for visitor_hash in visitor_hashes:
            row = session.get(DemoVisitor, (today(), visitor_hash))
            if row is None:
                row = DemoVisitor(day=today(), visitor_hash=visitor_hash,
                                  requests=0)
                session.add(row)
                session.flush()
            if row.requests >= cap:
                session.rollback()
                return False
            rows.append(row)
        for row in rows:
            row.requests += 1
        session.commit()
        return True


def usage_today() -> dict[str, dict]:
    with get_session() as session:
        rows = session.scalars(select(DemoUsage).where(
            DemoUsage.day == today())).all()
        used = {row.provider: row.requests for row in rows}
    return {
        provider: {
            "used_today": used.get(provider, 0),
            "daily_cap": daily_cap(provider),
            "remaining_today": max(
                0, daily_cap(provider) - used.get(provider, 0)),
        }
        for provider in DEFAULT_DAILY_CAPS
    }


def acquire_concurrency() -> bool:
    """One slot per live demo call. The semaphore is sized on first use
    from the environment, capped at the preallocated maximum."""
    global _concurrency_limit
    limit = int(os.environ.get("GATEWAY_DEMO_CONCURRENCY", "4"))
    limit = max(1, min(limit, 64))
    with _lock:
        if limit != _concurrency_limit:
            # Drain the difference by holding permits. Simpler and safe
            # at this scale than replacing the semaphore under load.
            difference = _concurrency_limit - limit
            if difference > 0:
                held = 0
                for _ in range(difference):
                    if _concurrency.acquire(blocking=False):
                        held += 1
                _concurrency_limit -= held
            else:
                for _ in range(-difference):
                    try:
                        _concurrency.release()
                    except ValueError:
                        break
                _concurrency_limit = limit
    return _concurrency.acquire(blocking=False)


def release_concurrency() -> None:
    try:
        _concurrency.release()
    except ValueError:
        pass


def turnstile_secret() -> str:
    return (os.environ.get("TURNSTILE_SECRET_KEY")
            or os.environ.get("TURNSTILE_SECRET") or "")


def verify_turnstile(token: str | None, remote_ip: str | None) -> bool:
    """Check a Turnstile token with Cloudflare. Only called when a
    secret is configured. A token is single use and short lived, so
    the demo page needs a fresh one per live call."""
    secret = turnstile_secret()
    if not secret:
        return True
    if not token or len(token) > 2048:
        return False
    payload = {"secret": secret, "response": token}
    if remote_ip:
        payload["remoteip"] = remote_ip
    try:
        with httpx.Client(timeout=5.0, follow_redirects=False,
                          transport=_turnstile_transport) as client:
            response = client.post(TURNSTILE_VERIFY_URL, json=payload)
        return response.status_code == 200 and bool(
            response.json().get("success"))
    except (httpx.HTTPError, ValueError):
        return False


def reserve_live_call(provider: str, visitor_hashes: list[str],
                      count_visitor: bool = True) -> str | None:
    """Count one live call against the provider budget and, the first
    time a request goes live, the visitor cap. Both or neither, so a
    visitor is not charged for a call the budget refused and the
    budget is not spent on a visitor who is over their cap. Returns a
    skip reason, or None when the call may go ahead."""
    cap = daily_cap(provider)
    if cap <= 0:
        return "demo budget exhausted"
    visitor_cap = visitor_daily_cap()
    with _lock, get_session() as session:
        row = session.get(DemoUsage, (today(), provider))
        if row is None:
            row = DemoUsage(day=today(), provider=provider, requests=0)
            session.add(row)
            session.flush()
        if row.requests >= cap:
            session.rollback()
            return "demo budget exhausted"
        visitor_rows = []
        if count_visitor:
            if visitor_cap <= 0:
                session.rollback()
                return "visitor daily cap reached"
            for visitor_hash in visitor_hashes:
                vrow = session.get(DemoVisitor, (today(), visitor_hash))
                if vrow is None:
                    vrow = DemoVisitor(day=today(),
                                       visitor_hash=visitor_hash, requests=0)
                    session.add(vrow)
                    session.flush()
                if vrow.requests >= visitor_cap:
                    session.rollback()
                    return "visitor daily cap reached"
                visitor_rows.append(vrow)
        row.requests += 1
        for vrow in visitor_rows:
            vrow.requests += 1
        session.commit()
        return None
