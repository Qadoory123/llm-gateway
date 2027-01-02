"""Database models and session handling.

SQLite is the default so the simulator demo runs with no setup. Set
DATABASE_URL to a Postgres URL for anything shared. Tables are created
on first use for local runs; Alembic migrations under migrations/ are
the path for a real deployment.

No prompt or completion text is stored here. A request row keeps token
counts, cost and hashes. The one exception is the stored response for
an idempotency key, which is needed to replay the same answer.
"""
import os
import threading
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Tenant(Base):
    __tablename__ = "tenants"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    # Shadow-money budget in microunits. None means no budget cap.
    budget_microunits: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("tenants.id"), index=True)
    # Public identifier part of the key. The secret part is never stored.
    prefix: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    key_hash: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(120), default="")
    scopes: Mapped[str] = mapped_column(String(200), default="chat,embeddings,usage")
    # Comma separated alias names. Empty means every alias.
    models: Mapped[str] = mapped_column(String(500), default="")
    budget_microunits: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rpm_limit: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tpm_limit: Mapped[int | None] = mapped_column(Integer, nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_used_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True)


class GatewayRequest(Base):
    __tablename__ = "requests"
    __table_args__ = (UniqueConstraint("tenant_id", "idempotency_key",
                                       name="uq_tenant_idempotency"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str | None] = mapped_column(
        ForeignKey("tenants.id"), nullable=True, index=True)
    api_key_id: Mapped[str | None] = mapped_column(
        ForeignKey("api_keys.id"), nullable=True)
    alias: Mapped[str] = mapped_column(String(80))
    served_provider: Mapped[str] = mapped_column(String(80), default="")
    served_model: Mapped[str] = mapped_column(String(120), default="")
    # simulator, demo, byok or tenant. Who paid for the provider call,
    # in quota terms. A visitor key itself is never stored anywhere.
    billing_mode: Mapped[str] = mapped_column(String(20), default="tenant")
    status: Mapped[str] = mapped_column(String(20), default="in_progress")
    idempotency_key: Mapped[str | None] = mapped_column(String(200), nullable=True)
    body_hash: Mapped[str] = mapped_column(String(64), default="")
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    reserved_microunits: Mapped[int] = mapped_column(Integer, default=0)
    settled_microunits: Mapped[int] = mapped_column(Integer, default=0)
    response_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True)


class LedgerEntry(Base):
    """Append only. Rows are never updated or deleted."""

    __tablename__ = "ledger_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(ForeignKey("tenants.id"), index=True)
    api_key_id: Mapped[str | None] = mapped_column(
        ForeignKey("api_keys.id"), nullable=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"), index=True)
    # reserve, settle or release
    kind: Mapped[str] = mapped_column(String(20))
    amount_microunits: Mapped[int] = mapped_column(Integer)
    price_version: Mapped[str] = mapped_column(String(40), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ProviderAttempt(Base):
    __tablename__ = "provider_attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(ForeignKey("requests.id"), index=True)
    provider: Mapped[str] = mapped_column(String(80))
    model: Mapped[str] = mapped_column(String(120))
    outcome: Mapped[str] = mapped_column(String(20))  # ok, error, aborted
    detail: Mapped[str] = mapped_column(String(200), default="")
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ttft_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DemoUsage(Base):
    """Owner-funded demo calls per UTC day and provider.

    This row is the hard budget. It is incremented before dispatch, so
    concurrent visitors cannot each spend the same remaining call, and
    a failed attempt still counts because the provider counts it too.
    """

    __tablename__ = "demo_usage"

    day: Mapped[str] = mapped_column(String(10), primary_key=True)
    provider: Mapped[str] = mapped_column(String(80), primary_key=True)
    requests: Mapped[int] = mapped_column(Integer, default=0)


class DemoVisitor(Base):
    """Live demo calls per visitor per UTC day. Only a salted hash of
    the address or session id is stored."""

    __tablename__ = "demo_visitors"

    day: Mapped[str] = mapped_column(String(10), primary_key=True)
    visitor_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    requests: Mapped[int] = mapped_column(Integer, default=0)


class CacheEntry(Base):
    """One exact-cache entry. The response body is stored, so entries
    are only written for requests that pass the cache policy in
    app/cache.py: no visitor keys, no tools, no detected secrets or
    personal data, and a pinned sampling setup. The embedding is for
    shadow semantic lookup and is stored as JSON floats so the same
    schema works on SQLite and Postgres. On Postgres with pgvector
    available this column is the one to swap for a vector column."""

    __tablename__ = "cache_entries"

    key_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    scope: Mapped[str] = mapped_column(String(80), index=True)
    alias: Mapped[str] = mapped_column(String(80), index=True)
    policy_version: Mapped[int] = mapped_column(Integer, default=1)
    context_hash: Mapped[str] = mapped_column(String(64), default="")
    embedding_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    embedder: Mapped[str] = mapped_column(String(80), default="")
    response_json: Mapped[str] = mapped_column(Text)
    served_provider: Mapped[str] = mapped_column(String(80), default="")
    served_model: Mapped[str] = mapped_column(String(120), default="")
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    hits: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True)


class SemanticShadow(Base):
    """A semantic lookup decision that was logged, not served.

    No prompt text is stored, only the similarity of the nearest
    entry in the same scope and whether it would have been served at
    the configured threshold."""

    __tablename__ = "semantic_shadow"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    scope: Mapped[str] = mapped_column(String(80), index=True)
    alias: Mapped[str] = mapped_column(String(80), index=True)
    similarity: Mapped[float] = mapped_column(default=0.0)
    threshold: Mapped[float] = mapped_column(default=0.0)
    would_hit: Mapped[bool] = mapped_column(Boolean, default=False)
    embedder: Mapped[str] = mapped_column(String(80), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class GatewaySetting(Base):
    __tablename__ = "gateway_settings"

    key: Mapped[str] = mapped_column(String(80), primary_key=True)
    value: Mapped[str] = mapped_column(String(200), default="")


_lock = threading.Lock()
_engine = None
_engine_url = None
_Session = None


def normalise_database_url(url: str) -> str:
    """Accept a Postgres connection string as providers hand it out.

    Neon and friends give postgresql:// URLs. SQLAlchemy reads that
    scheme as the psycopg2 dialect, which is not installed, so the
    scheme is rewritten to the psycopg 3 driver that is. Anything
    already naming a driver is left alone."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def database_url() -> str:
    return normalise_database_url(
        os.environ.get("DATABASE_URL", "sqlite:///./gateway.db"))


def get_session():
    """Return a new session, creating the engine and tables on first use."""
    global _engine, _engine_url, _Session
    url = database_url()
    with _lock:
        if _engine is None or _engine_url != url:
            connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
            _engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)
            if url.startswith("sqlite"):
                # WAL plus a busy timeout keeps concurrent writers from
                # failing with "database is locked" in local runs.
                from sqlalchemy import event

                @event.listens_for(_engine, "connect")
                def _sqlite_pragmas(dbapi_connection, _record):
                    cursor = dbapi_connection.cursor()
                    cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.execute("PRAGMA busy_timeout=10000")
                    cursor.close()

            Base.metadata.create_all(_engine)
            _Session = sessionmaker(bind=_engine, expire_on_commit=False)
            _engine_url = url
    return _Session()


def reset_engine() -> None:
    """Drop the cached engine. Used by tests after changing DATABASE_URL."""
    global _engine, _engine_url, _Session
    with _lock:
        if _engine is not None:
            _engine.dispose()
        _engine = None
        _engine_url = None
        _Session = None
