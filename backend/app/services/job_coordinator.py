"""
Distributed Background Job and Maintenance Coordination Abstraction.

Provides:
1. `BackgroundJobCoordinator` contract supporting lease acquisition, renewal,
   safe fenced release, ownership validation, lease expiry, cancellation safety,
   and stable job identities.
2. `LocalBackgroundJobCoordinator` (and `MockBackgroundJobCoordinator` for tests):
   Thread-safe in-process lease + monotonic fencing implementation for local development.
   Explicitly single-process only (`is_distributed=False`); pair with host OS
   file locks (`AudioCleanupFileLock`) for single-host multi-worker coordination.
3. `PostgresAdvisoryJobCoordinator`:
   Uses PostgreSQL session-level advisory locks (`pg_try_advisory_lock` /
   `pg_advisory_unlock`) over a dedicated SQLAlchemy `AsyncConnection` held for
   the exact lifetime of the job lease. On cancellation or unlock failure, the
   owning connection is invalidated/closed so locked sessions never leak back into
   the connection pool.
4. Fail-closed factory (`get_job_coordinator`):
   Never silently falls back from `postgres` / `distributed` / `redis` modes to
   in-process coordination when required backends/drivers are missing.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import importlib.util
import logging
import os
import re
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Set, Tuple

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from backend.app.config import ConfigurationError, is_strict_environment
from backend.app.db.session import is_postgresql_url

logger = logging.getLogger("uvicorn.error")

VALID_JOB_COORDINATOR_MODES: Set[str] = {"local", "postgres", "postgresql", "redis", "distributed"}
_JOB_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")

# Stable documented singleton background job names
KNOWN_SINGLETON_JOBS: Tuple[str, ...] = (
    "audio_expired_cleanup",
    "audio_pending_retry",
    "audio_staging_sweep",
    "rate_limit_cleanup",
    "revoked_token_cleanup",
    "refresh_idempotency_cleanup",
    "maintenance_cleanup_cycle",
    "proactive_learning_reminders",
)


class JobCoordinatorError(RuntimeError):
    """Base error for background job coordination."""


class JobOwnershipError(JobCoordinatorError):
    """Raised when a job's lease has expired or been fenced/superseded by a newer owner."""


class JobCoordinatorConfigurationError(ConfigurationError):
    """Raised when JOB_COORDINATOR_MODE or its required backend dependencies are invalid/missing."""


@dataclass(frozen=True)
class JobLease:
    """Exclusive ownership lease with monotonic fencing token for a singleton background job."""

    job_name: str
    owner_id: str
    fencing_token: int
    acquired_at: float
    expires_at: float
    lock_id: Optional[int] = None
    backend: str = "local"


def validate_job_name(job_name: str) -> str:
    cleaned = (job_name or "").strip()
    if not _JOB_NAME_PATTERN.match(cleaned):
        raise ValueError(f"Invalid background job name: {job_name!r}")
    return cleaned


def stable_job_lock_id(job_name: str) -> int:
    """
    Compute a stable, deterministic signed 64-bit PostgreSQL advisory lock key
    from `job_name` using a namespaced SHA-256 prefix.
    """
    clean_name = validate_job_name(job_name)
    digest = hashlib.sha256(f"ai_tutor_bg_job_v1:{clean_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=True)


def default_worker_owner_id(prefix: str = "worker") -> str:
    return f"{prefix}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def _has_postgres_async_driver() -> bool:
    for mod in ("asyncpg", "psycopg"):
        try:
            if importlib.util.find_spec(mod) is not None:
                return True
        except ModuleNotFoundError:
            continue
    return False


class BackgroundJobCoordinator(ABC):
    """Provider-independent contract for singleton background job coordination."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier of the coordination backend ('local', 'postgres_advisory', ...)."""

    @property
    @abstractmethod
    def is_distributed(self) -> bool:
        """True only if leases coordinate safely across independent OS processes and hosts."""

    @abstractmethod
    async def acquire_job_lease(
        self,
        job_name: str,
        owner_id: str,
        *,
        ttl_seconds: float = 120.0,
    ) -> Optional[JobLease]:
        """Acquire exclusive lease for `job_name`, or return None if already held by an active owner."""

    @abstractmethod
    async def renew_job_lease(
        self,
        lease: JobLease,
        *,
        ttl_seconds: float = 120.0,
    ) -> Optional[JobLease]:
        """Extend an active lease only if `(owner_id, fencing_token)` is still the current non-expired owner."""

    @abstractmethod
    async def release_job_lease(self, lease: JobLease) -> bool:
        """
        Safely release `lease` ONLY if `(owner_id, fencing_token)` still holds it.
        Must NEVER release a newer owner's lease.
        """

    @abstractmethod
    async def validate_job_ownership(self, lease: JobLease) -> bool:
        """Return True iff `lease` is still the active, unexpired owner for `lease.job_name`."""

    @abstractmethod
    async def get_active_lease(self, job_name: str) -> Optional[JobLease]:
        """Return active unexpired lease for `job_name`, or None if free."""

    async def close(self) -> None:
        """Optional shutdown hook to release resources held by the coordinator."""
        return None

    @asynccontextmanager
    async def hold_job_lease(
        self,
        job_name: str,
        owner_id: str,
        *,
        ttl_seconds: float = 120.0,
    ) -> AsyncIterator[Optional[JobLease]]:
        """
        Acquire `job_name` lease for the duration of an `async with` block and
        guarantee ownership-checked release even on exceptions or cancellation.
        Yields `None` immediately when contended.
        """
        lease = await self.acquire_job_lease(job_name, owner_id, ttl_seconds=ttl_seconds)
        if lease is None:
            yield None
            return

        try:
            yield lease
        finally:
            try:
                await asyncio.shield(self.release_job_lease(lease))
            except (asyncio.CancelledError, Exception):
                try:
                    await self.release_job_lease(lease)
                except Exception as rel_err:
                    logger.warning(
                        "Failed releasing job lease '%s' during cleanup: %s",
                        lease.job_name,
                        type(rel_err).__name__,
                    )


class LocalBackgroundJobCoordinator(BackgroundJobCoordinator):
    """
    Process-local background job coordinator using thread-safe in-memory leases
    and monotonic fencing tokens.

    Single-process only (`is_distributed=False`). Does NOT provide cross-process or
    multi-host exclusion by itself; pair with host-local file locking when running
    multiple workers on one host.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic):
        self._lock = threading.Lock()
        self._clock = clock
        self._leases: Dict[str, JobLease] = {}
        self._fencing_counters: Dict[str, int] = {}

    @property
    def backend_name(self) -> str:
        return "local"

    @property
    def is_distributed(self) -> bool:
        return False

    def _evict_if_expired_locked(self, job_name: str, now: float) -> Optional[JobLease]:
        existing = self._leases.get(job_name)
        if existing is not None and now >= existing.expires_at:
            self._leases.pop(job_name, None)
            return None
        return existing

    async def acquire_job_lease(
        self,
        job_name: str,
        owner_id: str,
        *,
        ttl_seconds: float = 120.0,
    ) -> Optional[JobLease]:
        clean_job = validate_job_name(job_name)
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")

        with self._lock:
            now = self._clock()
            active = self._evict_if_expired_locked(clean_job, now)
            if active is not None:
                return None

            next_fence = self._fencing_counters.get(clean_job, 0) + 1
            self._fencing_counters[clean_job] = next_fence
            lease = JobLease(
                job_name=clean_job,
                owner_id=owner_id,
                fencing_token=next_fence,
                acquired_at=now,
                expires_at=now + float(ttl_seconds),
                lock_id=stable_job_lock_id(clean_job),
                backend=self.backend_name,
            )
            self._leases[clean_job] = lease
            return lease

    async def renew_job_lease(
        self,
        lease: JobLease,
        *,
        ttl_seconds: float = 120.0,
    ) -> Optional[JobLease]:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        with self._lock:
            now = self._clock()
            active = self._evict_if_expired_locked(lease.job_name, now)
            if (
                active is None
                or active.owner_id != lease.owner_id
                or active.fencing_token != lease.fencing_token
            ):
                return None
            renewed = JobLease(
                job_name=active.job_name,
                owner_id=active.owner_id,
                fencing_token=active.fencing_token,
                acquired_at=active.acquired_at,
                expires_at=now + float(ttl_seconds),
                lock_id=active.lock_id,
                backend=self.backend_name,
            )
            self._leases[lease.job_name] = renewed
            return renewed

    async def release_job_lease(self, lease: JobLease) -> bool:
        with self._lock:
            active = self._leases.get(lease.job_name)
            if (
                active is None
                or active.owner_id != lease.owner_id
                or active.fencing_token != lease.fencing_token
            ):
                return False
            self._leases.pop(lease.job_name, None)
            return True

    async def validate_job_ownership(self, lease: JobLease) -> bool:
        with self._lock:
            now = self._clock()
            active = self._evict_if_expired_locked(lease.job_name, now)
            return (
                active is not None
                and active.owner_id == lease.owner_id
                and active.fencing_token == lease.fencing_token
            )

    async def get_active_lease(self, job_name: str) -> Optional[JobLease]:
        clean_job = validate_job_name(job_name)
        with self._lock:
            now = self._clock()
            return self._evict_if_expired_locked(clean_job, now)


class MockBackgroundJobCoordinator(LocalBackgroundJobCoordinator):
    """Deterministic virtual-clock coordinator for testing lease expiry and contention races."""

    def __init__(self, initial_time: float = 1000.0):
        self._now = float(initial_time)
        super().__init__(clock=lambda: self._now)

    def advance_time(self, seconds: float) -> float:
        with self._lock:
            self._now += float(seconds)
            return self._now

    async def force_expire(self, job_name: str) -> None:
        clean_job = validate_job_name(job_name)
        with self._lock:
            self._leases.pop(clean_job, None)


@dataclass
class _HeldPgAdvisoryLock:
    lease: JobLease
    connection: AsyncConnection


class PostgresAdvisoryJobCoordinator(BackgroundJobCoordinator):
    """
    PostgreSQL session-level advisory lock job coordinator.

    Guarantees:
    - Holds a dedicated `AsyncConnection` pinned in memory for the exact lifetime
      of the lock; releasing returns the unlocked connection ONLY after
      `pg_advisory_unlock(:lock_id)` confirms `True`.
    - Never returns a potentially locked session to the pool: on unlock failure,
      unexpected exception, or cancellation before unlock completes, calls
      `await conn.invalidate()` and closes the connection.
    - Uses deterministic 64-bit signed lock IDs (`stable_job_lock_id(job_name)`).
    - Enforces `(job_name, owner_id, fencing_token)` ownership checks before unlock
      so an expired/previous owner can never unlock another job or newer owner.

    NOTE: Execution against a live PostgreSQL server requires `asyncpg` or `psycopg`
    to be installed and configured via PostgreSQL `DATABASE_URL`.
    """

    def __init__(self, engine: AsyncEngine, *, clock: Callable[[], float] = time.monotonic):
        dialect_name = (getattr(getattr(engine, "dialect", None), "name", "") or "").strip().lower()
        if dialect_name not in ("postgresql", "postgres"):
            raise JobCoordinatorConfigurationError(
                f"PostgresAdvisoryJobCoordinator requires a PostgreSQL AsyncEngine (got '{dialect_name or 'unknown'}')."
            )
        self._engine = engine
        self._clock = clock
        self._lock = threading.Lock()
        self._fencing_counters: Dict[str, int] = {}
        self._held: Dict[str, _HeldPgAdvisoryLock] = {}

    @property
    def backend_name(self) -> str:
        return "postgres_advisory"

    @property
    def is_distributed(self) -> bool:
        return True

    async def _discard_connection(self, conn: AsyncConnection) -> None:
        try:
            await conn.invalidate()
        except Exception:
            pass
        try:
            await conn.close()
        except Exception:
            pass

    async def acquire_job_lease(
        self,
        job_name: str,
        owner_id: str,
        *,
        ttl_seconds: float = 120.0,
    ) -> Optional[JobLease]:
        clean_job = validate_job_name(job_name)
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")

        lock_id = stable_job_lock_id(clean_job)

        with self._lock:
            now = self._clock()
            existing = self._held.get(clean_job)
            if existing is not None and now < existing.lease.expires_at:
                return None

        conn: Optional[AsyncConnection] = None
        try:
            conn = await self._engine.connect()
            res = await conn.execute(
                text("SELECT pg_try_advisory_lock(:lock_id) AS acquired"),
                {"lock_id": lock_id},
            )
            acquired = bool(res.scalar())
            if not acquired:
                await conn.close()
                conn = None
                return None

            # Ensure clean connection state without lingering open transaction
            if conn.in_transaction():
                await conn.commit()

            stale_conn: Optional[AsyncConnection] = None
            with self._lock:
                now = self._clock()
                existing_after = self._held.get(clean_job)
                if existing_after is not None and now < existing_after.lease.expires_at:
                    # Another coroutine acquired concurrently on same engine
                    await self._discard_connection(conn)
                    return None
                if existing_after is not None:
                    stale_conn = existing_after.connection
                    self._held.pop(clean_job, None)

                next_fence = self._fencing_counters.get(clean_job, 0) + 1
                self._fencing_counters[clean_job] = next_fence
                lease = JobLease(
                    job_name=clean_job,
                    owner_id=owner_id,
                    fencing_token=next_fence,
                    acquired_at=now,
                    expires_at=now + float(ttl_seconds),
                    lock_id=lock_id,
                    backend=self.backend_name,
                )
                self._held[clean_job] = _HeldPgAdvisoryLock(lease=lease, connection=conn)
                conn = None

            if stale_conn is not None:
                await self._discard_connection(stale_conn)
            return lease
        except BaseException:
            if conn is not None:
                await self._discard_connection(conn)
            raise

    async def renew_job_lease(
        self,
        lease: JobLease,
        *,
        ttl_seconds: float = 120.0,
    ) -> Optional[JobLease]:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")

        with self._lock:
            now = self._clock()
            held = self._held.get(lease.job_name)
            if (
                held is None
                or now >= held.lease.expires_at
                or held.lease.owner_id != lease.owner_id
                or held.lease.fencing_token != lease.fencing_token
                or held.connection.closed
                or held.connection.invalidated
            ):
                return None

            renewed = JobLease(
                job_name=held.lease.job_name,
                owner_id=held.lease.owner_id,
                fencing_token=held.lease.fencing_token,
                acquired_at=held.lease.acquired_at,
                expires_at=now + float(ttl_seconds),
                lock_id=held.lease.lock_id,
                backend=self.backend_name,
            )
            held.lease = renewed
            return renewed

    async def release_job_lease(self, lease: JobLease) -> bool:
        held: Optional[_HeldPgAdvisoryLock] = None
        with self._lock:
            current = self._held.get(lease.job_name)
            if (
                current is None
                or current.lease.owner_id != lease.owner_id
                or current.lease.fencing_token != lease.fencing_token
            ):
                return False
            held = self._held.pop(lease.job_name)

        conn = held.connection
        lock_id = held.lease.lock_id if held.lease.lock_id is not None else stable_job_lock_id(lease.job_name)
        unlocked = False
        try:
            res = await conn.execute(
                text("SELECT pg_advisory_unlock(:lock_id) AS unlocked"),
                {"lock_id": lock_id},
            )
            unlocked = bool(res.scalar())
            if conn.in_transaction():
                await conn.commit()
        except BaseException:
            await self._discard_connection(conn)
            return False

        if not unlocked:
            # Never pool a connection whose unlock returned False
            await self._discard_connection(conn)
            return False

        try:
            await conn.close()
        except Exception:
            await self._discard_connection(conn)
        return True

    async def validate_job_ownership(self, lease: JobLease) -> bool:
        with self._lock:
            now = self._clock()
            held = self._held.get(lease.job_name)
            return (
                held is not None
                and now < held.lease.expires_at
                and held.lease.owner_id == lease.owner_id
                and held.lease.fencing_token == lease.fencing_token
                and not held.connection.closed
                and not held.connection.invalidated
            )

    async def get_active_lease(self, job_name: str) -> Optional[JobLease]:
        clean_job = validate_job_name(job_name)
        with self._lock:
            now = self._clock()
            held = self._held.get(clean_job)
            if held is None or now >= held.lease.expires_at:
                return None
            if held.connection.closed or held.connection.invalidated:
                return None
            return held.lease

    async def close(self) -> None:
        with self._lock:
            pending_leases = [held.lease for held in self._held.values()]
        for lease in pending_leases:
            try:
                await self.release_job_lease(lease)
            except Exception:
                pass


def validate_job_coordinator_config(
    mode: Optional[str] = None,
    *,
    strict: Optional[bool] = None,
    database_url: Optional[str] = None,
) -> str:
    """
    Validate JOB_COORDINATOR_MODE configuration without connecting to live databases.
    Fails closed for non-local modes when prerequisites/drivers are unavailable.
    """
    raw_mode = (mode if mode is not None else os.getenv("JOB_COORDINATOR_MODE", "local") or "local").strip().lower()
    if raw_mode not in VALID_JOB_COORDINATOR_MODES:
        raise JobCoordinatorConfigurationError(
            f"Unsupported JOB_COORDINATOR_MODE='{raw_mode}'. "
            f"Allowed values: {sorted(VALID_JOB_COORDINATOR_MODES)}."
        )

    _ = is_strict_environment() if strict is None else strict
    if raw_mode in ("redis", "distributed"):
        raise JobCoordinatorConfigurationError(
            f"JOB_COORDINATOR_MODE='{raw_mode}' cannot be enabled because a distributed Redis/cloud "
            "job coordinator backend is not configured in this build. Set JOB_COORDINATOR_MODE='local' "
            "or 'postgres' (with PostgreSQL configured)."
        )

    if raw_mode in ("postgres", "postgresql"):
        db_url = (database_url if database_url is not None else os.getenv("DATABASE_URL") or "").strip()
        if not db_url or not is_postgresql_url(db_url):
            raise JobCoordinatorConfigurationError(
                f"JOB_COORDINATOR_MODE='{raw_mode}' requires a PostgreSQL DATABASE_URL."
            )
        if not _has_postgres_async_driver():
            raise JobCoordinatorConfigurationError(
                f"JOB_COORDINATOR_MODE='{raw_mode}' requires an installed PostgreSQL async driver "
                "(asyncpg or psycopg)."
            )

    return raw_mode


def get_job_coordinator(
    mode: Optional[str] = None,
    *,
    strict: Optional[bool] = None,
    engine: Optional[AsyncEngine] = None,
    database_url: Optional[str] = None,
) -> BackgroundJobCoordinator:
    """
    Construct the configured `BackgroundJobCoordinator`.
    Always fails closed when distributed modes (`postgres`, `redis`, `distributed`)
    are requested without required drivers or database configuration.
    """
    raw_mode = (mode if mode is not None else os.getenv("JOB_COORDINATOR_MODE", "local") or "local").strip().lower()
    if raw_mode == "local":
        return LocalBackgroundJobCoordinator()

    if raw_mode in ("postgres", "postgresql") and engine is not None:
        return PostgresAdvisoryJobCoordinator(engine=engine)

    validated = validate_job_coordinator_config(raw_mode, strict=strict, database_url=database_url)
    if validated in ("postgres", "postgresql"):
        from backend.app.db.session import engine as default_engine
        return PostgresAdvisoryJobCoordinator(engine=engine or default_engine)

    raise JobCoordinatorConfigurationError(f"Unsupported job coordinator mode: '{validated}'.")
