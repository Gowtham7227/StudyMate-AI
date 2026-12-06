"""
Provider-Independent Voice Session Coordination Contract and Adapters.

Provides deterministic abstractions for:
- Exclusive `(student_id, session_id)` ownership leases with TTL expiry.
- Monotonic fencing versions preventing old workers from releasing or corrupting
  a newer owner's lease.
- Monotonically increasing `turn_gen_id` assignment across reconnects.
- Stale turn generation rejection prior to durable commits.
- Barge-in / cancellation notifications.

IMPORTANT ARCHITECTURAL BOUNDARY:
- `LocalVoiceSessionCoordinator` and `MockVoiceSessionCoordinator` store state in-memory
  inside a single Python process and DO NOT provide multi-process or multi-host
  coordination.
- Multi-worker / multi-instance production deployments require a real Redis-backed
  `VoiceSessionCoordinator` implementation (future step). Requesting distributed mode
  without a registered distributed backend fails closed with `CoordinatorConfigurationError`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from dataclasses import dataclass, field
import logging
import os
import threading
import time
from typing import Awaitable, Callable, Dict, List, Optional, Tuple
import uuid

from backend.app.config import ConfigurationError, is_strict_environment

logger = logging.getLogger("uvicorn.error")

DEFAULT_LEASE_TTL_SECONDS: float = 60.0
VALID_COORDINATOR_MODES = {"local", "mock", "distributed", "redis"}
DISTRIBUTED_COORDINATOR_MODES = {"distributed", "redis"}


class CoordinatorConfigurationError(ConfigurationError):
    """Raised when distributed voice coordination is requested without a distributed backend."""


class StaleTurnGenerationError(RuntimeError):
    """Raised when a superseded or stale turn attempts a guarded state mutation."""


@dataclass(frozen=True)
class SessionLease:
    """Fenced ownership lease for a `(student_id, session_id)` voice connection."""

    student_id: str
    session_id: str
    worker_id: str
    lease_token: str
    fencing_version: int
    expires_at: float


@dataclass(frozen=True)
class BargeInNotification:
    """Cancellation / barge-in control notification emitted for an active voice turn."""

    student_id: str
    session_id: str
    turn_id: str
    turn_gen_id: Optional[int]
    fencing_version: Optional[int]
    reason: str
    source_worker_id: str
    timestamp: float = field(default_factory=time.time)


BargeInCallback = Callable[[BargeInNotification], Awaitable[None] | None]


class VoiceSessionCoordinator(ABC):
    """Abstract coordination contract for voice session ownership, fencing, and barge-in."""

    @property
    @abstractmethod
    def is_distributed(self) -> bool:
        """Return True only when backed by a real cross-process/cross-host store (e.g. Redis)."""

    @abstractmethod
    async def acquire_lease(
        self,
        student_id: str,
        session_id: str,
        *,
        worker_id: Optional[str] = None,
        ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
    ) -> Optional[SessionLease]:
        """Acquire ownership lease if unowned or expired; return None if actively owned."""

    @abstractmethod
    async def renew_lease(
        self,
        lease: SessionLease,
        *,
        ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
    ) -> Optional[SessionLease]:
        """Renew lease only if `lease.lease_token` still matches the active unexpired owner."""

    @abstractmethod
    async def release_lease(self, lease: SessionLease) -> bool:
        """Compare-and-delete lease only if `lease.lease_token` still matches current owner."""

    @abstractmethod
    async def get_active_lease(
        self,
        student_id: str,
        session_id: str,
    ) -> Optional[SessionLease]:
        """Return current non-expired lease for `(student_id, session_id)` if one exists."""

    @abstractmethod
    async def verify_ownership(self, lease: SessionLease) -> bool:
        """Return True iff `lease` is still the current unexpired owner."""

    @abstractmethod
    async def next_turn_generation(self, lease: SessionLease) -> Optional[int]:
        """
        Verify ownership and allocate a strictly monotonic `turn_gen_id` for the session.
        Generation counters remain monotonic across disconnects/reconnects.
        """

    @abstractmethod
    async def validate_turn_generation(
        self,
        student_id: str,
        session_id: str,
        turn_gen_id: Optional[int],
        *,
        lease: Optional[SessionLease] = None,
    ) -> bool:
        """
        Return True iff `turn_gen_id` is current (not superseded or cancelled) and,
        when `lease` is provided, `lease` still holds active session ownership.
        """

    @abstractmethod
    async def publish_barge_in(
        self,
        student_id: str,
        session_id: str,
        turn_id: str,
        *,
        turn_gen_id: Optional[int] = None,
        reason: str = "client_barge_in",
        source_worker_id: Optional[str] = None,
    ) -> BargeInNotification:
        """Mark `turn_gen_id` cancelled/superseded and dispatch barge-in notification."""

    @abstractmethod
    async def subscribe_barge_in(
        self,
        student_id: str,
        session_id: str,
        callback: BargeInCallback,
    ) -> str:
        """Register a barge-in listener and return a subscription handle ID."""

    @abstractmethod
    async def unsubscribe_barge_in(self, subscription_id: str) -> None:
        """Remove a previously registered barge-in listener."""


class LocalVoiceSessionCoordinator(VoiceSessionCoordinator):
    """
    Process-local in-memory coordinator for single-worker development and tests.
    NOT safe across separate OS worker processes or separate hosts.
    """

    def __init__(
        self,
        *,
        worker_id: Optional[str] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._worker_id = worker_id or f"local_{uuid.uuid4().hex[:8]}"
        self._clock = clock
        self._lock = threading.Lock()
        self._leases: Dict[Tuple[str, str], SessionLease] = {}
        self._fencing_versions: Dict[Tuple[str, str], int] = {}
        self._turn_generations: Dict[Tuple[str, str], int] = {}
        self._cancelled_generations: Dict[Tuple[str, str], int] = {}
        self._subscribers: Dict[str, Tuple[Tuple[str, str], BargeInCallback]] = {}

    @property
    def is_distributed(self) -> bool:
        return False

    def _evict_if_expired(self, key: Tuple[str, str], now: float) -> Optional[SessionLease]:
        existing = self._leases.get(key)
        if existing is not None and existing.expires_at <= now:
            self._leases.pop(key, None)
            return None
        return existing

    async def acquire_lease(
        self,
        student_id: str,
        session_id: str,
        *,
        worker_id: Optional[str] = None,
        ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
    ) -> Optional[SessionLease]:
        ttl = max(0.001, float(ttl_seconds))
        key = (student_id, session_id)
        with self._lock:
            now = self._clock()
            existing = self._evict_if_expired(key, now)
            if existing is not None:
                return None

            next_version = self._fencing_versions.get(key, 0) + 1
            self._fencing_versions[key] = next_version
            lease = SessionLease(
                student_id=student_id,
                session_id=session_id,
                worker_id=worker_id or self._worker_id,
                lease_token=f"lease_{uuid.uuid4().hex}",
                fencing_version=next_version,
                expires_at=now + ttl,
            )
            self._leases[key] = lease
            return lease

    async def renew_lease(
        self,
        lease: SessionLease,
        *,
        ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
    ) -> Optional[SessionLease]:
        ttl = max(0.001, float(ttl_seconds))
        key = (lease.student_id, lease.session_id)
        with self._lock:
            now = self._clock()
            existing = self._evict_if_expired(key, now)
            if (
                existing is None
                or existing.lease_token != lease.lease_token
                or existing.fencing_version != lease.fencing_version
            ):
                return None
            renewed = SessionLease(
                student_id=existing.student_id,
                session_id=existing.session_id,
                worker_id=existing.worker_id,
                lease_token=existing.lease_token,
                fencing_version=existing.fencing_version,
                expires_at=now + ttl,
            )
            self._leases[key] = renewed
            return renewed

    async def release_lease(self, lease: SessionLease) -> bool:
        key = (lease.student_id, lease.session_id)
        with self._lock:
            existing = self._leases.get(key)
            if (
                existing is None
                or existing.lease_token != lease.lease_token
                or existing.fencing_version != lease.fencing_version
            ):
                return False
            self._leases.pop(key, None)
            return True

    async def get_active_lease(
        self,
        student_id: str,
        session_id: str,
    ) -> Optional[SessionLease]:
        key = (student_id, session_id)
        with self._lock:
            return self._evict_if_expired(key, self._clock())

    async def verify_ownership(self, lease: SessionLease) -> bool:
        key = (lease.student_id, lease.session_id)
        with self._lock:
            existing = self._evict_if_expired(key, self._clock())
            return (
                existing is not None
                and existing.lease_token == lease.lease_token
                and existing.fencing_version == lease.fencing_version
            )

    async def next_turn_generation(self, lease: SessionLease) -> Optional[int]:
        key = (lease.student_id, lease.session_id)
        with self._lock:
            existing = self._evict_if_expired(key, self._clock())
            if (
                existing is None
                or existing.lease_token != lease.lease_token
                or existing.fencing_version != lease.fencing_version
            ):
                return None
            next_gen = self._turn_generations.get(key, 0) + 1
            self._turn_generations[key] = next_gen
            return next_gen

    async def validate_turn_generation(
        self,
        student_id: str,
        session_id: str,
        turn_gen_id: Optional[int],
        *,
        lease: Optional[SessionLease] = None,
    ) -> bool:
        if turn_gen_id is None:
            return False
        key = (student_id, session_id)
        with self._lock:
            if lease is not None:
                existing = self._evict_if_expired(key, self._clock())
                if (
                    existing is None
                    or existing.lease_token != lease.lease_token
                    or existing.fencing_version != lease.fencing_version
                ):
                    return False

            latest_gen = self._turn_generations.get(key, 0)
            if turn_gen_id < latest_gen:
                return False
            cancelled_up_to = self._cancelled_generations.get(key, 0)
            if turn_gen_id <= cancelled_up_to:
                return False
            return True

    async def publish_barge_in(
        self,
        student_id: str,
        session_id: str,
        turn_id: str,
        *,
        turn_gen_id: Optional[int] = None,
        reason: str = "client_barge_in",
        source_worker_id: Optional[str] = None,
    ) -> BargeInNotification:
        key = (student_id, session_id)
        callbacks: List[BargeInCallback] = []
        with self._lock:
            existing = self._evict_if_expired(key, self._clock())
            effective_gen = (
                turn_gen_id if turn_gen_id is not None else self._turn_generations.get(key)
            )
            if effective_gen is not None:
                prev_cancelled = self._cancelled_generations.get(key, 0)
                if effective_gen > prev_cancelled:
                    self._cancelled_generations[key] = effective_gen
            note = BargeInNotification(
                student_id=student_id,
                session_id=session_id,
                turn_id=turn_id,
                turn_gen_id=effective_gen,
                fencing_version=existing.fencing_version if existing else self._fencing_versions.get(key),
                reason=reason,
                source_worker_id=source_worker_id or self._worker_id,
            )
            callbacks = [cb for _, (sub_key, cb) in self._subscribers.items() if sub_key == key]

        for cb in callbacks:
            res = cb(note)
            if asyncio.iscoroutine(res):
                await res
        return note

    async def subscribe_barge_in(
        self,
        student_id: str,
        session_id: str,
        callback: BargeInCallback,
    ) -> str:
        sub_id = f"sub_{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._subscribers[sub_id] = ((student_id, session_id), callback)
        return sub_id

    async def unsubscribe_barge_in(self, subscription_id: str) -> None:
        with self._lock:
            self._subscribers.pop(subscription_id, None)


class MockVoiceSessionCoordinator(LocalVoiceSessionCoordinator):
    """
    Deterministic in-memory mock coordinator with virtual clock advancement and
    simulated disconnect/expiry controls for tests. Does not provide cross-process coordination.
    """

    def __init__(self, *, worker_id: str = "mock_worker", start_time: float = 1000.0) -> None:
        self._virtual_now = float(start_time)
        self.published_barge_ins: List[BargeInNotification] = []
        super().__init__(worker_id=worker_id, clock=lambda: self._virtual_now)

    def advance_time(self, seconds: float) -> float:
        """Advance virtual monotonic clock deterministically for lease-expiry testing."""
        self._virtual_now += max(0.0, float(seconds))
        return self._virtual_now

    async def force_expire(self, student_id: str, session_id: str) -> None:
        """Simulate abrupt worker crash/expiry by removing an active lease without release."""
        key = (student_id, session_id)
        with self._lock:
            self._leases.pop(key, None)

    async def publish_barge_in(
        self,
        student_id: str,
        session_id: str,
        turn_id: str,
        *,
        turn_gen_id: Optional[int] = None,
        reason: str = "client_barge_in",
        source_worker_id: Optional[str] = None,
    ) -> BargeInNotification:
        note = await super().publish_barge_in(
            student_id,
            session_id,
            turn_id,
            turn_gen_id=turn_gen_id,
            reason=reason,
            source_worker_id=source_worker_id,
        )
        self.published_barge_ins.append(note)
        return note


def get_voice_session_coordinator(
    mode: Optional[str] = None,
    *,
    distributed_backend: Optional[VoiceSessionCoordinator] = None,
    strict: Optional[bool] = None,
) -> VoiceSessionCoordinator:
    """
    Resolve configured `VoiceSessionCoordinator` adapter cleanly and fail closed.
    Never silently falls back to local coordination when distributed/Redis mode is requested.
    """
    raw_mode = mode if mode is not None else os.getenv("VOICE_COORDINATOR_MODE", "local")
    norm_mode = (raw_mode or "local").strip().lower()
    use_strict = is_strict_environment() if strict is None else bool(strict)
    require_dist = (os.getenv("REQUIRE_DISTRIBUTED_VOICE_COORDINATOR") or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

    if norm_mode not in VALID_COORDINATOR_MODES:
        raise CoordinatorConfigurationError(
            f"Invalid VOICE_COORDINATOR_MODE '{norm_mode}'. Expected one of {sorted(VALID_COORDINATOR_MODES)}."
        )

    if use_strict and norm_mode == "mock":
        raise CoordinatorConfigurationError(
            "SECURITY VIOLATION: Mock voice coordinator cannot be selected in staging/production."
        )

    if require_dist and norm_mode not in DISTRIBUTED_COORDINATOR_MODES:
        raise CoordinatorConfigurationError(
            "REQUIRE_DISTRIBUTED_VOICE_COORDINATOR=true requires VOICE_COORDINATOR_MODE to be "
            "'distributed' or 'redis' backed by a real distributed coordinator."
        )

    if norm_mode in DISTRIBUTED_COORDINATOR_MODES:
        if distributed_backend is None or not distributed_backend.is_distributed:
            raise CoordinatorConfigurationError(
                f"Distributed voice coordinator mode ('{norm_mode}') requested, "
                "but no real distributed (Redis) VoiceSessionCoordinator backend is configured."
            )
        return distributed_backend

    if norm_mode == "mock":
        return MockVoiceSessionCoordinator()

    return LocalVoiceSessionCoordinator()
