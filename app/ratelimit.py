"""Token bucket rate limits, per key and per IP.

Redis is used when REDIS_URL is set, with a Lua script so the check and
the decrement happen as one atomic step. Without Redis, or if Redis is
unreachable, a local in-process bucket takes over. That fallback is
fine for the simulator demo. For owner-funded traffic, set
GATEWAY_RATE_LIMIT_FAIL_CLOSED=1 so a Redis outage rejects requests
instead of letting them through uncounted.

Limits are requests per minute and estimated tokens per minute. The
token estimate is prompt tokens plus the output cap, taken before
dispatch, because that is when the limit has to bite.
"""
import os
import threading
import time

from .errors import GatewayError

LUA_BUCKET = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_per_second = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])
local now = tonumber(ARGV[4])
local data = redis.call('HMGET', key, 'tokens', 'updated')
local tokens = tonumber(data[1])
local updated = tonumber(data[2])
if tokens == nil then
  tokens = capacity
  updated = now
end
tokens = math.min(capacity, tokens + (now - updated) * refill_per_second)
if tokens < cost then
  redis.call('HMSET', key, 'tokens', tokens, 'updated', now)
  redis.call('EXPIRE', key, 120)
  return {0, math.ceil((cost - tokens) / refill_per_second)}
end
tokens = tokens - cost
redis.call('HMSET', key, 'tokens', tokens, 'updated', now)
redis.call('EXPIRE', key, 120)
return {1, 0}
"""


class LocalBucket:
    def __init__(self):
        self._lock = threading.Lock()
        self._state: dict[str, tuple[float, float]] = {}

    def take(self, key: str, capacity: float, refill_per_second: float,
             cost: float, now: float | None = None) -> tuple[bool, int]:
        now = time.monotonic() if now is None else now
        with self._lock:
            tokens, updated = self._state.get(key, (capacity, now))
            tokens = min(capacity, tokens + (now - updated) * refill_per_second)
            if tokens < cost:
                self._state[key] = (tokens, now)
                retry_after = int((cost - tokens) / refill_per_second) + 1
                return False, retry_after
            self._state[key] = (tokens - cost, now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._state.clear()


_local = LocalBucket()
_redis_client = None
_redis_url = None


def reset_local() -> None:
    _local.reset()


def _redis():
    global _redis_client, _redis_url
    url = os.environ.get("REDIS_URL", "")
    if not url:
        return None
    if _redis_client is None or _redis_url != url:
        import redis

        _redis_client = redis.Redis.from_url(url, socket_connect_timeout=1,
                                             socket_timeout=1)
        _redis_url = url
    return _redis_client


def _take(key: str, per_minute: int, cost: int) -> tuple[bool, int]:
    capacity = float(per_minute)
    refill = per_minute / 60.0
    client = _redis()
    if client is not None:
        try:
            allowed, retry_after = client.eval(
                LUA_BUCKET, 1, f"ratelimit:{key}", capacity, refill, cost,
                time.time())
            return bool(allowed), int(retry_after)
        except Exception:  # noqa: BLE001, any Redis failure falls back
            if os.environ.get("GATEWAY_RATE_LIMIT_FAIL_CLOSED") == "1":
                raise GatewayError(503, "rate limiter unavailable",
                                   "server_error", "rate_limiter_unavailable")
            # fall through to the local bucket
    return _local.take(key, capacity, refill, float(cost))


def check_limits(bucket_id: str, rpm_limit: int | None,
                 tpm_limit: int | None, estimated_tokens: int) -> None:
    if rpm_limit:
        allowed, retry_after = _take(f"{bucket_id}:rpm", rpm_limit, 1)
        if not allowed:
            error = GatewayError(429, "request rate limit exceeded",
                                 "rate_limit_error", "rate_limit_exceeded")
            error.retry_after = retry_after
            raise error
    if tpm_limit:
        allowed, retry_after = _take(f"{bucket_id}:tpm", tpm_limit,
                                     max(1, estimated_tokens))
        if not allowed:
            error = GatewayError(429, "token rate limit exceeded",
                                 "rate_limit_error", "rate_limit_exceeded")
            error.retry_after = retry_after
            raise error
