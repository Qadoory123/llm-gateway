"""Routing across the routes in one equivalence class.

Failover stays inside the class the alias declares. A route that fails
with a quota, auth or transient error is recorded and the next route is
tried. A validation error stops the request, because the request
itself is the problem and sending it elsewhere would spend quota to
learn the same thing.

Streaming has a commit point. Failover is allowed until the first
event is handed to the client. After that, a provider failure is an
in-band error and the client decides whether to retry. Retrying
transparently after sending tokens would duplicate output.

Breakers are per provider and model. Repeated failures open a circuit
breaker for a cooldown. A 429 opens a quota breaker until the
provider's retry-after, or a short default, so a drained provider is
not probed by every visitor. Probes spend quota, so there are no
active health checks against real providers.
"""
import os
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from . import providers
from .config import Route
from .providers import ProviderError, ProviderResult
from .schemas import ChatRequest


@dataclass
class Attempt:
    provider: str
    model: str
    outcome: str  # ok, error, quota, aborted, skipped
    status_code: int | None = None
    latency_ms: int | None = None
    ttft_ms: int | None = None
    detail: str = ""

    def as_dict(self) -> dict:
        return {"provider": self.provider, "model": self.model,
                "outcome": self.outcome, "status_code": self.status_code,
                "latency_ms": self.latency_ms, "ttft_ms": self.ttft_ms,
                "detail": self.detail}


@dataclass
class Outcome:
    attempts: list[Attempt] = field(default_factory=list)
    served_provider: str = ""
    served_model: str = ""
    quota: dict = field(default_factory=dict)

    @property
    def all_quota(self) -> bool:
        real = [a for a in self.attempts if a.outcome != "skipped"]
        return bool(real) and all(a.outcome == "quota" for a in real)

    @property
    def all_unavailable(self) -> bool:
        # Every route was quota-exhausted or skipped by a breaker or the
        # demo budget. Nothing was served, and nothing can be right now.
        return bool(self.attempts) and all(
            a.outcome in ("quota", "skipped") for a in self.attempts)


class RoutingError(Exception):
    def __init__(self, error: ProviderError, outcome: Outcome):
        super().__init__(error.message)
        self.error = error
        self.outcome = outcome


class _Breaker:
    def __init__(self):
        self.consecutive_failures = 0
        self.open_until = 0.0
        self.quota_until = 0.0
        self.probe_in_flight = False


_lock = threading.Lock()
_breakers: dict[tuple[str, str], _Breaker] = {}
_last_quota: dict[str, dict] = {}


def reset_state() -> None:
    with _lock:
        _breakers.clear()
        _last_quota.clear()


def _breaker(route: Route) -> _Breaker:
    return _breakers.setdefault((route.provider, route.model), _Breaker())


def _failure_threshold() -> int:
    return int(os.environ.get("GATEWAY_BREAKER_THRESHOLD", "3"))


def _cooldown_seconds() -> float:
    return float(os.environ.get("GATEWAY_BREAKER_COOLDOWN_SECONDS", "60"))


def breaker_states() -> dict[str, str]:
    now = time.monotonic()
    states = {}
    with _lock:
        for (provider, model), breaker in _breakers.items():
            if breaker.quota_until > now:
                state = "quota_open"
            elif breaker.open_until > now:
                state = "open"
            elif breaker.consecutive_failures:
                state = "degraded"
            else:
                state = "closed"
            states[f"{provider}:{model}"] = state
    return states


def last_quota() -> dict[str, dict]:
    with _lock:
        return dict(_last_quota)


def _admit(route: Route) -> str | None:
    """Return a skip reason, or None if the route may be tried."""
    if route.provider == "simulator":
        return None
    now = time.monotonic()
    with _lock:
        breaker = _breaker(route)
        if breaker.quota_until > now:
            return "quota breaker open"
        if breaker.open_until > now:
            return "circuit breaker open"
        if breaker.open_until and breaker.probe_in_flight:
            return "half-open probe already running"
        if breaker.open_until:
            # Cooldown has passed. Let one request probe the route.
            breaker.probe_in_flight = True
    return None


def _record_success(route: Route, quota: dict | None = None) -> None:
    with _lock:
        breaker = _breaker(route)
        breaker.consecutive_failures = 0
        breaker.open_until = 0.0
        breaker.quota_until = 0.0
        breaker.probe_in_flight = False
        if quota:
            _last_quota[route.provider] = quota


def _record_failure(route: Route, error: ProviderError) -> None:
    if route.provider == "simulator":
        return
    now = time.monotonic()
    with _lock:
        breaker = _breaker(route)
        breaker.probe_in_flight = False
        if error.kind == "quota":
            wait = error.retry_after or int(
                os.environ.get("GATEWAY_QUOTA_BREAKER_SECONDS", "300"))
            breaker.quota_until = now + wait
            return
        if error.kind == "validation":
            return
        breaker.consecutive_failures += 1
        if error.kind == "auth" or \
                breaker.consecutive_failures >= _failure_threshold():
            breaker.open_until = now + _cooldown_seconds()


def _backoff(attempt_index: int) -> None:
    base_ms = float(os.environ.get("GATEWAY_RETRY_BACKOFF_MS", "200"))
    if base_ms <= 0:
        return
    delay = min(base_ms * (2 ** attempt_index), 2000) / 1000.0
    time.sleep(delay + random.uniform(0, delay))


def _deadline() -> float:
    return time.monotonic() + float(
        os.environ.get("GATEWAY_REQUEST_DEADLINE_SECONDS", "60"))


def _attempt_timeout(deadline: float) -> float:
    configured = float(os.environ.get("GATEWAY_PROVIDER_TIMEOUT_SECONDS", "30"))
    return max(1.0, min(configured, deadline - time.monotonic()))


def complete(routes: tuple[Route, ...], req: ChatRequest, output_cap: int,
             api_key: str | None = None, fault: str | None = None,
             before_attempt=None) -> tuple[ProviderResult, Outcome]:
    """Try each route in order. before_attempt(route) runs before a
    real dispatch and may return a skip reason, which is how the demo
    budget stops a route without the router knowing about budgets."""
    outcome = Outcome()
    deadline = _deadline()
    max_attempts = int(os.environ.get("GATEWAY_MAX_ATTEMPTS", "3"))
    last_error: ProviderError | None = None
    dispatched = 0
    for route in routes:
        if dispatched >= max_attempts or time.monotonic() > deadline:
            break
        skip = _admit(route)
        if skip is None and before_attempt is not None \
                and route.provider != "simulator":
            skip = before_attempt(route)
        if skip is not None:
            outcome.attempts.append(Attempt(
                route.provider, route.model, "skipped", detail=skip))
            if skip in ("demo budget exhausted", "visitor daily cap reached"):
                last_error = ProviderError(429, "quota", skip)
            continue
        dispatched += 1
        started = time.monotonic()
        try:
            result = providers.complete(
                route, req, output_cap, api_key=api_key, fault=fault,
                timeout=_attempt_timeout(deadline))
        except ProviderError as error:
            latency = int((time.monotonic() - started) * 1000)
            outcome.attempts.append(Attempt(
                route.provider, route.model,
                "quota" if error.kind == "quota" else "error",
                status_code=error.status, latency_ms=latency,
                detail=error.kind))
            _record_failure(route, error)
            last_error = error
            if error.kind == "validation":
                break
            _backoff(dispatched)
            continue
        latency = int((time.monotonic() - started) * 1000)
        outcome.attempts.append(Attempt(
            route.provider, route.model, "ok", status_code=200,
            latency_ms=latency))
        outcome.served_provider = route.provider
        outcome.served_model = result.served_model
        outcome.quota = result.quota
        _record_success(route, result.quota)
        return result, outcome
    if last_error is None:
        last_error = ProviderError(503, "transient",
                                   "no provider route is available")
    raise RoutingError(last_error, outcome)


def stream(routes: tuple[Route, ...], req: ChatRequest, output_cap: int,
           outcome: Outcome, api_key: str | None = None,
           fault: str | None = None, before_attempt=None):
    """Yield StreamEvents, failing over only before the first event.

    The caller pulls the first event before sending headers, so the
    served provider is known by the time anything reaches the client.
    Once an event has been yielded the stream is committed and a later
    ProviderError propagates to the caller for in-band reporting.
    """
    deadline = _deadline()
    max_attempts = int(os.environ.get("GATEWAY_MAX_ATTEMPTS", "3"))
    last_error: ProviderError | None = None
    dispatched = 0
    for route in routes:
        if dispatched >= max_attempts or time.monotonic() > deadline:
            break
        skip = _admit(route)
        if skip is None and before_attempt is not None \
                and route.provider != "simulator":
            skip = before_attempt(route)
        if skip is not None:
            outcome.attempts.append(Attempt(
                route.provider, route.model, "skipped", detail=skip))
            if skip in ("demo budget exhausted", "visitor daily cap reached"):
                last_error = ProviderError(429, "quota", skip)
            continue
        dispatched += 1
        started = time.monotonic()
        committed = False
        attempt = Attempt(route.provider, route.model, "ok", status_code=200)
        iterator = providers.stream(
            route, req, output_cap, api_key=api_key, fault=fault,
            timeout=_attempt_timeout(deadline))
        try:
            for event in iterator:
                if not committed:
                    committed = True
                    attempt.ttft_ms = int((time.monotonic() - started) * 1000)
                    outcome.served_provider = route.provider
                    outcome.served_model = event.served_model or route.model
                yield event
        except ProviderError as error:
            attempt.latency_ms = int((time.monotonic() - started) * 1000)
            attempt.status_code = error.status
            attempt.detail = error.kind
            if committed:
                attempt.outcome = "aborted"
                outcome.attempts.append(attempt)
                _record_failure(route, error)
                raise
            attempt.outcome = "quota" if error.kind == "quota" else "error"
            outcome.attempts.append(attempt)
            _record_failure(route, error)
            last_error = error
            if error.kind == "validation":
                break
            _backoff(dispatched)
            continue
        except GeneratorExit:
            # Client went away. Close the provider stream so the
            # upstream call is cancelled, and let the caller settle the
            # partial usage.
            iterator.close()
            attempt.outcome = "aborted"
            attempt.detail = "cancelled"
            attempt.latency_ms = int((time.monotonic() - started) * 1000)
            outcome.attempts.append(attempt)
            raise
        attempt.latency_ms = int((time.monotonic() - started) * 1000)
        outcome.attempts.append(attempt)
        _record_success(route)
        return
    if last_error is None:
        last_error = ProviderError(503, "transient",
                                   "no provider route is available")
    raise RoutingError(last_error, outcome)


def quota_reset_hint() -> str:
    """When daily free quotas generally reset, for the demo banner."""
    tomorrow = datetime.now(UTC).date() + timedelta(days=1)
    return f"{tomorrow.isoformat()}T00:00:00Z"
