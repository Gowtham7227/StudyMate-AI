import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import datetime
import hashlib
import ipaddress
import logging
import os
import re
from typing import AsyncIterator, Callable, Dict, Optional, Sequence, Union
from weakref import WeakKeyDictionary
from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import case, delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.requests import HTTPConnection

from backend.app.api.security import get_current_student, get_db
from backend.app.config import get_trusted_proxy_networks, TrustedProxyNetwork
from backend.app.db.models.rate_limit import RateLimitRecord
from backend.app.db.models.student import Student
from backend.app.db.session import get_session_dialect_name

logger = logging.getLogger("uvicorn.error")

def _strip_port(raw: str) -> str:
    """
    Safely strip port notation from IPv4 and bracketed IPv6 strings.
    - '[2001:db8::1]:8080' -> '2001:db8::1'
    - '[2001:db8::1]' -> '2001:db8::1'
    - '192.0.2.1:8080' -> '192.0.2.1'
    - '192.0.2.1' -> '192.0.2.1'
    - '2001:db8::1' -> '2001:db8::1'
    """
    cleaned = raw.strip()
    if cleaned.startswith("["):
        closing = cleaned.find("]")
        if closing != -1:
            return cleaned[1:closing].strip()
    elif cleaned.count(":") == 1:
        host_part, _, _ = cleaned.partition(":")
        return host_part.strip()
    return cleaned

def _is_ip_trusted(
    ip_obj: Union[ipaddress.IPv4Address, ipaddress.IPv6Address],
    trusted_networks: Sequence[TrustedProxyNetwork],
) -> bool:
    """Check if an IP address belongs to any configured trusted proxy network."""
    for net in trusted_networks:
        if ip_obj in net:
            return True
    return False

def resolve_client_ip(
    request: HTTPConnection,
    trusted_networks: Optional[Sequence[TrustedProxyNetwork]] = None,
) -> str:
    """
    Resolve client IP address enforcing right-to-left trust-chain resolution.

    1. Direct peer is request.client.host. If absent, returns 'unknown'.
    2. Direct peer is checked against trusted_networks.
       If direct peer is untrusted, X-Forwarded-For is completely ignored.
    3. If direct peer is trusted, parses X-Forwarded-For from right to left.
       Stops at the first untrusted valid IP address (the legitimate client).
    4. If any entry in the traversed chain is malformed or invalid syntax,
       aborts chain trust and safely falls back to direct peer IP.
    5. Returns canonicalized IP string representation.
    """
    if not request.client or not request.client.host:
        return "unknown"

    direct_host_raw = _strip_port(request.client.host)
    try:
        direct_ip = ipaddress.ip_address(direct_host_raw)
    except ValueError:
        # Direct peer host is not a valid IP syntax
        return direct_host_raw

    # Resolve active trusted networks
    networks = trusted_networks if trusted_networks is not None else get_trusted_proxy_networks()
    if not networks or not _is_ip_trusted(direct_ip, networks):
        # Direct peer is not a trusted proxy: ignore X-Forwarded-For completely
        return str(direct_ip)

    # Direct peer IS trusted: inspect X-Forwarded-For
    forwarded_header = request.headers.get("x-forwarded-for")
    if not forwarded_header or not forwarded_header.strip():
        return str(direct_ip)

    # Split header by comma into non-empty entries
    raw_entries = [e.strip() for e in forwarded_header.split(",") if e.strip()]
    if not raw_entries:
        return str(direct_ip)

    # Walk chain right-to-left (from application-facing proxy towards the client)
    for entry in reversed(raw_entries):
        clean_entry = _strip_port(entry)
        try:
            entry_ip = ipaddress.ip_address(clean_entry)
        except ValueError:
            # Malformed entry encountered: abort chain trust safely
            logger.warning(
                "SECURITY: Malformed entry in X-Forwarded-For chain: '%s'. Aborting chain trust.",
                entry,
            )
            return str(direct_ip)

        if not _is_ip_trusted(entry_ip, networks):
            # First untrusted hop found: this is the real client!
            return str(entry_ip)

    # All entries in X-Forwarded-For were in trusted_networks: fall back to direct peer
    return str(direct_ip)

def _ensure_utc(dt: datetime.datetime) -> datetime.datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


def _get_session_dialect_name(db: AsyncSession) -> str:
    return get_session_dialect_name(db)


_SAFE_KEY_CHARS_RE = re.compile(r"[^A-Za-z0-9_.:-]+")
_LOOP_SEMAPHORES: "WeakKeyDictionary[asyncio.AbstractEventLoop, Dict[str, tuple[int, asyncio.Semaphore]]]" = (
    WeakKeyDictionary()
)


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of an atomic rate-limit check without leaking student content or secrets."""

    allowed: bool
    count: int
    limit: int
    retry_after_seconds: int
    key: str


def _format_rate_limit_key(key_prefix: str, scope: str, identifier: str) -> str:
    """Build a bounded (<= 128 chars), opaque rate-limit key with zero PII/prompt data."""
    safe_prefix = _SAFE_KEY_CHARS_RE.sub("_", (key_prefix or "rl").strip())[:40] or "rl"
    safe_id = _SAFE_KEY_CHARS_RE.sub("_", (identifier or "unknown").strip()) or "unknown"
    raw_key = f"{safe_prefix}:{safe_id}" if scope == "ip" else f"{safe_prefix}:{scope}:{safe_id}"
    if len(raw_key) <= 128:
        return raw_key
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:24]
    head = raw_key[:95]
    return f"{head}:{digest}"


def _read_positive_int_env(env_var: Optional[str], fallback: int) -> int:
    if not env_var:
        return fallback
    raw = os.getenv(env_var)
    if raw is None or not raw.strip():
        return fallback
    try:
        parsed = int(raw.strip())
        return parsed if parsed >= 1 else fallback
    except ValueError:
        return fallback


@asynccontextmanager
async def acquire_ai_concurrency_slot(
    provider_scope: str,
    *,
    max_concurrency: int = 16,
    env_var: Optional[str] = None,
    timeout_seconds: float = 5.0,
) -> AsyncIterator[None]:
    """
    Process-local per-worker concurrency guard using an event-loop-bound `asyncio.Semaphore`.

    ARCHITECTURAL NOTE:
    - Bounds in-flight simultaneous calls within a single Python worker process.
    - Does NOT enforce cluster-wide in-flight concurrency across separate workers/hosts
      without Redis; cross-worker request quotas are enforced separately in PostgreSQL/SQLite
      via `ProviderQuotaLimiter`.
    """
    effective_limit = _read_positive_int_env(env_var, max_concurrency)
    loop = asyncio.get_running_loop()
    bucket = _LOOP_SEMAPHORES.setdefault(loop, {})
    entry = bucket.get(provider_scope)
    if entry is None or entry[0] != effective_limit:
        sem = asyncio.Semaphore(effective_limit)
        bucket[provider_scope] = (effective_limit, sem)
    else:
        sem = entry[1]

    try:
        await asyncio.wait_for(sem.acquire(), timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"AI service ({provider_scope}) is temporarily busy. Please retry shortly.",
            headers={"Retry-After": "2"},
        ) from exc

    try:
        yield
    finally:
        sem.release()


async def cleanup_expired_rate_limits(
    db: AsyncSession,
    now: Optional[datetime.datetime] = None,
    *,
    batch_size: int = 500,
) -> int:
    """
    Delete up to `batch_size` expired `rate_limit_records` rows (`reset_at <= now`)
    using a single bounded subquery statement compatible with both SQLite and PostgreSQL.
    Returns number of pruned rows.
    """
    cutoff = _ensure_utc(now) if now is not None else datetime.datetime.now(datetime.timezone.utc)
    limit = max(1, int(batch_size))
    key_subq = (
        select(RateLimitRecord.key)
        .where(RateLimitRecord.reset_at <= cutoff)
        .order_by(RateLimitRecord.reset_at.asc())
        .limit(limit)
    )
    res = await db.execute(delete(RateLimitRecord).where(RateLimitRecord.key.in_(key_subq)))
    return int(res.rowcount or 0)


class RateLimiter:
    """
    Database-backed rate limiter for distributed / multi-worker deployments.
    Uses atomic dialect-aware SQL upsert (`ON CONFLICT ... DO UPDATE ... RETURNING`)
    so concurrent requests never lose counter increments under PostgreSQL READ COMMITTED
    or SQLite concurrency, avoiding check-then-act races.
    """
    def __init__(
        self,
        key_prefix: str,
        limit: int,
        window_seconds: int,
        trusted_proxies: Optional[Sequence[TrustedProxyNetwork]] = None,
        limit_env_var: Optional[str] = None,
        window_env_var: Optional[str] = None,
    ):
        self.key_prefix = key_prefix
        self.limit = limit
        self.window_seconds = window_seconds
        self.trusted_proxies = trusted_proxies
        self.limit_env_var = limit_env_var
        self.window_env_var = window_env_var

    def effective_limit(self) -> int:
        return _read_positive_int_env(self.limit_env_var, self.limit)

    def effective_window_seconds(self) -> int:
        return _read_positive_int_env(self.window_env_var, self.window_seconds)

    async def consume(
        self,
        db: AsyncSession,
        identifier: str,
        *,
        scope: str = "ip",
        error_detail: Optional[str] = None,
        raise_on_limit: bool = True,
    ) -> RateLimitDecision:
        key = _format_rate_limit_key(self.key_prefix, scope, identifier)
        limit_val = self.effective_limit()
        window_val = self.effective_window_seconds()
        now = datetime.datetime.now(datetime.timezone.utc)
        next_reset_at = now + datetime.timedelta(seconds=window_val)
        dialect_name = _get_session_dialect_name(db)
        insert_fn = pg_insert if dialect_name == "postgresql" else sqlite_insert

        stmt = insert_fn(RateLimitRecord).values(
            key=key,
            count=1,
            reset_at=next_reset_at,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[RateLimitRecord.key],
            set_={
                "count": case(
                    (RateLimitRecord.reset_at <= now, 1),
                    (RateLimitRecord.count <= limit_val, RateLimitRecord.count + 1),
                    else_=RateLimitRecord.count,
                ),
                "reset_at": case(
                    (RateLimitRecord.reset_at <= now, next_reset_at),
                    else_=RateLimitRecord.reset_at,
                ),
            },
        ).returning(RateLimitRecord.count, RateLimitRecord.reset_at)

        # Bounded retry loop on transient lock/constraint errors with explicit rollback
        for attempt in range(3):
            try:
                res = await db.execute(stmt)
                row = res.one()
                current_count = int(row[0])
                current_reset = _ensure_utc(row[1])
                await db.commit()

                # Keep any ORM identity-map instance in the caller's session synchronized
                sync_sess = getattr(db, "sync_session", None)
                identity_map = getattr(sync_sess, "identity_map", None) if sync_sess is not None else None
                if isinstance(db, AsyncSession) and identity_map is not None:
                    cached = identity_map.get((RateLimitRecord, (key,), None))
                    if isinstance(cached, RateLimitRecord):
                        db.expire(cached)

                retry_after = max(1, int((current_reset - now).total_seconds()))
                if current_count > limit_val:
                    if raise_on_limit:
                        detail = error_detail or (
                            f"Rate limit exceeded: maximum {limit_val} requests per {window_val}s."
                        )
                        raise HTTPException(
                            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                            detail=detail,
                            headers={"Retry-After": str(retry_after)},
                        )
                    return RateLimitDecision(
                        allowed=False,
                        count=current_count,
                        limit=limit_val,
                        retry_after_seconds=retry_after,
                        key=key,
                    )
                return RateLimitDecision(
                    allowed=True,
                    count=current_count,
                    limit=limit_val,
                    retry_after_seconds=retry_after,
                    key=key,
                )
            except (IntegrityError, OperationalError):
                await db.rollback()
                if attempt == 2:
                    raise

        raise RuntimeError("RateLimiter failed unexpectedly after retries.")

    async def __call__(
        self,
        request: Request,
        db: AsyncSession = Depends(get_db),
    ) -> None:
        client_ip = resolve_client_ip(request, self.trusted_proxies)
        await self.consume(db, client_ip, scope="ip", raise_on_limit=True)


class StudentRateLimiter(RateLimiter):
    """
    Database-backed per-student quota limiter keyed strictly by `student_id`.
    Isolates authenticated students sharing the same NAT/campus IP address.
    """

    async def consume_for_student(
        self,
        db: AsyncSession,
        student_id: str,
        *,
        error_detail: Optional[str] = None,
        raise_on_limit: bool = True,
    ) -> RateLimitDecision:
        return await self.consume(
            db,
            str(student_id),
            scope="std",
            error_detail=error_detail,
            raise_on_limit=raise_on_limit,
        )

    async def __call__(
        self,
        current_student: Student = Depends(get_current_student),
        db: AsyncSession = Depends(get_db),
    ) -> None:
        await self.consume_for_student(
            db,
            str(current_student.id),
            raise_on_limit=True,
        )


class ProviderQuotaLimiter(RateLimiter):
    """
    Database-backed request-window quota guard per upstream AI provider capability
    (`llm`, `stt`, `tts`), shared across workers connected to the same database.
    """

    def __init__(
        self,
        provider_scope: str,
        limit: int,
        window_seconds: int,
        limit_env_var: Optional[str] = None,
        window_env_var: Optional[str] = None,
    ):
        super().__init__(
            key_prefix="provider_quota",
            limit=limit,
            window_seconds=window_seconds,
            limit_env_var=limit_env_var,
            window_env_var=window_env_var,
        )
        self.provider_scope = provider_scope

    async def check(
        self,
        db: AsyncSession,
        *,
        raise_on_limit: bool = True,
    ) -> RateLimitDecision:
        detail = (
            f"AI provider request quota temporarily exceeded ({self.provider_scope}). "
            "Please retry shortly."
        )
        return await self.consume(
            db,
            self.provider_scope,
            scope="prov",
            error_detail=detail,
            raise_on_limit=raise_on_limit,
        )


# Shared database-backed upstream provider request-window quotas
llm_provider_quota = ProviderQuotaLimiter(
    "llm",
    limit=120,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_PROVIDER_LLM_PER_MIN",
)
stt_provider_quota = ProviderQuotaLimiter(
    "stt",
    limit=120,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_PROVIDER_STT_PER_MIN",
)
tts_provider_quota = ProviderQuotaLimiter(
    "tts",
    limit=120,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_PROVIDER_TTS_PER_MIN",
)
