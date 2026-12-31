"""API keys and admin auth.

A key looks like gw_<prefix>_<secret>. The prefix is a public lookup id
stored in plain text. Only an HMAC-SHA-256 of the whole key, keyed with
a pepper from the environment, is stored for the secret part. The full
key is shown once when it is created and cannot be read back.

Set GATEWAY_KEY_PEPPER in any real deployment. The default only exists
so local simulator runs work with no setup, and it is public in this
repo, so keys hashed with it are not protected against a database leak.
"""
import hashlib
import hmac
import os
import secrets
import uuid
from datetime import UTC, datetime

from sqlalchemy import select

from .db import ApiKey, Tenant, get_session, utcnow
from .errors import GatewayError

KEY_PREFIX = "gw_"


def _pepper() -> bytes:
    return os.environ.get("GATEWAY_KEY_PEPPER", "local-dev-pepper").encode()


def hash_key(full_key: str) -> str:
    return hmac.new(_pepper(), full_key.encode(), hashlib.sha256).hexdigest()


def generate_key() -> tuple[str, str]:
    """Return (full key, prefix)."""
    prefix = secrets.token_hex(4)
    secret = secrets.token_urlsafe(32)
    return f"{KEY_PREFIX}{prefix}_{secret}", prefix


def parse_prefix(full_key: str) -> str | None:
    if not full_key.startswith(KEY_PREFIX):
        return None
    rest = full_key[len(KEY_PREFIX):]
    prefix, sep, secret = rest.partition("_")
    if not sep or not prefix or not secret:
        return None
    return prefix


def create_tenant(name: str, budget_microunits: int | None) -> Tenant:
    with get_session() as session:
        tenant = Tenant(id=uuid.uuid4().hex, name=name,
                        budget_microunits=budget_microunits)
        session.add(tenant)
        session.commit()
        return tenant


def issue_key(tenant_id: str, name: str = "", scopes: list[str] | None = None,
              models: list[str] | None = None,
              budget_microunits: int | None = None,
              rpm_limit: int | None = None, tpm_limit: int | None = None,
              expires_at: datetime | None = None) -> tuple[str, ApiKey]:
    full_key, prefix = generate_key()
    with get_session() as session:
        if session.get(Tenant, tenant_id) is None:
            raise GatewayError(404, "tenant not found", "invalid_request_error",
                               "tenant_not_found", "tenant_id")
        record = ApiKey(
            id=uuid.uuid4().hex, tenant_id=tenant_id, prefix=prefix,
            key_hash=hash_key(full_key), name=name,
            scopes=",".join(scopes or ["chat", "embeddings", "usage"]),
            models=",".join(models or []),
            budget_microunits=budget_microunits,
            rpm_limit=rpm_limit, tpm_limit=tpm_limit, expires_at=expires_at)
        session.add(record)
        session.commit()
        return full_key, record


class AuthContext:
    def __init__(self, tenant: Tenant, key: ApiKey):
        self.tenant = tenant
        self.key = key

    @property
    def scopes(self) -> set[str]:
        return {s for s in self.key.scopes.split(",") if s}

    @property
    def models(self) -> set[str]:
        return {m for m in self.key.models.split(",") if m}


def verify_key(full_key: str) -> AuthContext:
    prefix = parse_prefix(full_key)
    if prefix is None:
        raise GatewayError(401, "invalid API key", "authentication_error",
                           "invalid_api_key")
    with get_session() as session:
        record = session.scalar(select(ApiKey).where(ApiKey.prefix == prefix))
        if record is None or not hmac.compare_digest(record.key_hash,
                                                     hash_key(full_key)):
            raise GatewayError(401, "invalid API key", "authentication_error",
                               "invalid_api_key")
        if record.revoked:
            raise GatewayError(401, "API key has been revoked",
                               "authentication_error", "revoked_api_key")
        if record.expires_at is not None:
            expires = record.expires_at
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=UTC)
            if expires <= datetime.now(UTC):
                raise GatewayError(401, "API key has expired",
                                   "authentication_error", "expired_api_key")
        tenant = session.get(Tenant, record.tenant_id)
        record.last_used_at = utcnow()
        session.commit()
        return AuthContext(tenant, record)


def require_scope(auth: AuthContext, scope: str) -> None:
    if scope not in auth.scopes:
        raise GatewayError(403, f"this key does not have the {scope} scope",
                           "permission_error", "missing_scope")


def require_model(auth: AuthContext, alias: str) -> None:
    if auth.models and alias not in auth.models:
        raise GatewayError(403, f"this key cannot use model {alias}",
                           "permission_error", "model_not_allowed", "model")


def check_admin(authorization: str | None) -> None:
    """Admin auth is a separate token, never a tenant key."""
    expected = os.environ.get("GATEWAY_ADMIN_TOKEN", "")
    if not expected:
        raise GatewayError(503, "admin endpoints are disabled, "
                           "GATEWAY_ADMIN_TOKEN is not set",
                           "server_error", "admin_disabled")
    supplied = ""
    if authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise GatewayError(401, "invalid admin token", "authentication_error",
                           "invalid_admin_token")


def key_view(record: ApiKey) -> dict:
    return {
        "id": record.id, "tenant_id": record.tenant_id,
        "prefix": KEY_PREFIX + record.prefix, "name": record.name,
        "scopes": [s for s in record.scopes.split(",") if s],
        "models": [m for m in record.models.split(",") if m],
        "budget_microunits": record.budget_microunits,
        "rpm_limit": record.rpm_limit, "tpm_limit": record.tpm_limit,
        "expires_at": record.expires_at.isoformat() if record.expires_at else None,
        "revoked": record.revoked,
        "created_at": record.created_at.isoformat() if record.created_at else None,
    }
