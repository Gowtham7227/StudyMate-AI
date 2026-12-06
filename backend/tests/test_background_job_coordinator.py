"""
Phase 6.5C — Step 6: Distributed Background Job & Cleanup Coordination Tests.

Deterministic offline tests covering:
1. Competing workers attempting the same singleton job.
2. Lease expiry & fencing token monotonicity.
3. Safe ownership release.
4. Previous/expired owner cannot release or renew a newer lease.
5. Cancellation during job execution cleanly releases locks and rolls back DB state.
6. Scheduler lifecycle & graceful shutdown.
7. Cleanup idempotency & bounded batch sizing.
8. Expired rate-limit record pruning (active records preserved).
9. Revoked-token retention cleanup (unexpired JWT revocations preserved).
10. Refresh idempotency retention cleanup (active idempotency & RefreshToken preserved).
11. Stale audio staging & temp synthesis cleanup.
12. Active audio reference preservation across cleanup cycles.
13. Failure recovery, job isolation, max_attempts cap, and pre-commit fencing.
14. PostgreSQL advisory-lock SQL/lifecycle behavior via mocked PostgreSQL AsyncEngine
    and fail-closed configuration validation (no live PostgreSQL connection required).
"""

from __future__ import annotations

import asyncio
import datetime
import os
import time
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession, async_sessionmaker

from backend.app.api.rate_limiter import cleanup_expired_rate_limits
from backend.app.config import validate_config
from backend.app.db.models.audio import AudioArtifact, PendingAudioCleanup
from backend.app.db.models.rate_limit import RateLimitRecord
from backend.app.db.models.student import Student
from backend.app.db.models.token import RefreshIdempotencyRecord, RefreshToken, RevokedToken
from backend.app.services.audio_cleanup_scheduler import (
    AudioCleanupScheduler,
    AudioCleanupSchedulerConfig,
    run_coordinated_maintenance_cycle,
)
from backend.app.services.audio_cleanup_service import AudioCleanupService
from backend.app.services.audio_storage import LocalAudioStorageProvider
from backend.app.services.job_coordinator import (
    JobCoordinatorConfigurationError,
    LocalBackgroundJobCoordinator,
    MockBackgroundJobCoordinator,
    PostgresAdvisoryJobCoordinator,
    get_job_coordinator,
    stable_job_lock_id,
)
from backend.app.services.token_service import (
    cleanup_expired_refresh_idempotency,
    cleanup_expired_revoked_tokens,
)


# ============================================================================
# 1, 2, 3, 4. Contention, Lease Expiry, Safe Release & Stale-Owner Fencing
# ============================================================================


@pytest.mark.asyncio
async def test_competing_workers_exclusion_and_lease_expiry_fencing():
    coord = MockBackgroundJobCoordinator(initial_time=100.0)

    lease_w1 = await coord.acquire_job_lease("revoked_token_cleanup", "worker-1", ttl_seconds=30.0)
    assert lease_w1 is not None
    assert lease_w1.fencing_token == 1

    # Competing worker cannot acquire active lease
    assert await coord.acquire_job_lease("revoked_token_cleanup", "worker-2", ttl_seconds=30.0) is None
    # Unrelated singleton job remains independently acquirable
    other_lease = await coord.acquire_job_lease("rate_limit_cleanup", "worker-2", ttl_seconds=30.0)
    assert other_lease is not None

    # Advance virtual clock past expiry -> worker-2 acquires with higher fencing token
    coord.advance_time(31.0)
    lease_w2 = await coord.acquire_job_lease("revoked_token_cleanup", "worker-2", ttl_seconds=30.0)
    assert lease_w2 is not None
    assert lease_w2.owner_id == "worker-2"
    assert lease_w2.fencing_token > lease_w1.fencing_token

    # Expired/previous owner cannot renew or release worker-2's newer lease
    assert await coord.renew_job_lease(lease_w1, ttl_seconds=30.0) is None
    assert await coord.release_job_lease(lease_w1) is False
    assert await coord.validate_job_ownership(lease_w2) is True

    # Current owner can renew and release cleanly
    renewed_w2 = await coord.renew_job_lease(lease_w2, ttl_seconds=60.0)
    assert renewed_w2 is not None and renewed_w2.expires_at > lease_w2.expires_at
    assert await coord.release_job_lease(renewed_w2) is True
    assert await coord.get_active_lease("revoked_token_cleanup") is None


# ============================================================================
# 5 & 6. Cancellation During Job Execution & Graceful Scheduler Shutdown
# ============================================================================


@pytest.mark.asyncio
async def test_cancellation_during_job_execution_releases_lease_and_stops_cleanly(tmp_path):
    coord = LocalBackgroundJobCoordinator()
    started = asyncio.Event()
    release_observed = False

    async def _cancellable_job():
        async with coord.hold_job_lease("proactive_learning_reminders", "worker-cancel", ttl_seconds=60.0) as lease:
            assert lease is not None
            started.set()
            await asyncio.sleep(10.0)

    task = asyncio.create_task(_cancellable_job())
    await started.wait()
    assert await coord.get_active_lease("proactive_learning_reminders") is not None

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert await coord.get_active_lease("proactive_learning_reminders") is None

    # Scheduler shutdown with distributed/custom coordinator leaves no running task
    cfg = AudioCleanupSchedulerConfig(
        enabled=True,
        interval_seconds=60.0,
        startup_jitter_seconds=0.0,
        storage_dir=str(tmp_path / "sched_shutdown"),
    )
    sched = AudioCleanupScheduler(cfg, job_coordinator=coord, owner_id="worker-sched")
    bg_task = sched.start()
    assert bg_task is not None and not bg_task.done()
    await sched.stop(timeout=2.0)
    assert sched.is_running is False
    assert bg_task.done() is True
    release_observed = (await coord.get_active_lease("maintenance_cleanup_cycle")) is None
    assert release_observed is True


# ============================================================================
# 7, 8, 9, 10, 11, 12. Retention Cleanup, Bounded Batches, Active Protection
# ============================================================================


@pytest.mark.asyncio
async def test_coordinated_cleanup_retention_policies_idempotency_and_staging_sweep(db_session, tmp_path):
    storage_dir = str(tmp_path / "maint_store")
    os.makedirs(storage_dir, exist_ok=True)
    provider = LocalAudioStorageProvider(storage_dir, opaque_db_keys=True)
    now = datetime.datetime.now(datetime.timezone.utc)

    student = Student(
        id="std_maint_1",
        nickname="MaintStudent",
        education_level="school",
        grade_or_year=9,
        recovery_code_hash="hash",
    )
    db_session.add(student)

    # Active & expired audio artifacts
    active_key = "audio/std_maint_1/aud_active.wav"
    expired_key = "audio/std_maint_1/aud_expired.wav"
    await provider.put(active_key, b"RIFF1234WAVE_ACTIVE", content_type="audio/wav")
    await provider.put(expired_key, b"RIFF1234WAVE_EXPIRED", content_type="audio/wav")

    db_session.add_all(
        [
            AudioArtifact(
                id="aud_active",
                student_id=student.id,
                file_path=active_key,
                mime_type="audio/wav",
                byte_size=19,
                expires_at=now + datetime.timedelta(days=5),
            ),
            AudioArtifact(
                id="aud_expired",
                student_id=student.id,
                file_path=expired_key,
                mime_type="audio/wav",
                byte_size=20,
                expires_at=now - datetime.timedelta(hours=1),
            ),
        ]
    )

    # Rate limits: 3 expired, 1 active
    db_session.add_all(
        [
            RateLimitRecord(key=f"rl:exp:{i}", count=5, reset_at=now - datetime.timedelta(minutes=5 + i))
            for i in range(3)
        ]
        + [RateLimitRecord(key="rl:active", count=1, reset_at=now + datetime.timedelta(minutes=10))]
    )

    # Revoked tokens: 1 past grace window, 1 within grace window, 1 unexpired
    db_session.add_all(
        [
            RevokedToken(
                jti="jti_old_expired",
                student_id=student.id,
                revoked_at=now - datetime.timedelta(hours=2),
                expires_at=now - datetime.timedelta(minutes=20),
            ),
            RevokedToken(
                jti="jti_within_grace",
                student_id=student.id,
                revoked_at=now - datetime.timedelta(minutes=2),
                expires_at=now - datetime.timedelta(seconds=30),
            ),
            RevokedToken(
                jti="jti_unexpired",
                student_id=student.id,
                revoked_at=now,
                expires_at=now + datetime.timedelta(minutes=30),
            ),
        ]
    )

    # Refresh token (must NEVER be deleted by idempotency cleanup) & idempotency entries
    rt = RefreshToken(
        id=str(uuid.uuid4()),
        family_id="fam_1",
        student_id=student.id,
        token_hash="hash_rt_1",
        jti="jti_rt_1",
        expires_at=now + datetime.timedelta(days=7),
    )
    db_session.add(rt)
    db_session.add_all(
        [
            RefreshIdempotencyRecord(
                key_hash="idemp_old_expired",
                family_id="fam_1",
                student_id=student.id,
                encrypted_response_payload="ct",
                nonce_hex="00" * 12,
                auth_tag_hex="11" * 16,
                created_at=now - datetime.timedelta(minutes=10),
                expires_at=now - datetime.timedelta(minutes=5),
            ),
            RefreshIdempotencyRecord(
                key_hash="idemp_active",
                family_id="fam_1",
                student_id=student.id,
                encrypted_response_payload="ct2",
                nonce_hex="00" * 12,
                auth_tag_hex="22" * 16,
                created_at=now,
                expires_at=now + datetime.timedelta(seconds=10),
            ),
        ]
    )
    await db_session.commit()

    # Bounded batch checks on rate_limits directly first (limit=2 out of 3 expired)
    batch_one = await cleanup_expired_rate_limits(db_session, now=now, batch_size=2)
    await db_session.commit()
    assert batch_one == 2

    # Stale staging file older than cutoff (> 3600s) and fresh staging file (< 10s)
    stale_stage = provider.allocate_staging_path(".wav")
    fresh_stage = provider.allocate_staging_path(".wav")
    old_mtime = time.time() - 7200.0
    os.utime(stale_stage, (old_mtime, old_mtime))

    session_maker = async_sessionmaker(db_session.bind, class_=AsyncSession, expire_on_commit=False)
    coord = LocalBackgroundJobCoordinator()

    first_counts = await run_coordinated_maintenance_cycle(
        storage_dir=storage_dir,
        job_coordinator=coord,
        owner_id="worker-maint-1",
        storage_provider=provider,
        session_factory=session_maker,
        revoked_token_grace_seconds=300,
        refresh_idempotency_grace_seconds=60,
    )
    assert first_counts["audio_expired_cleanup"] == 1
    assert first_counts["rate_limit_cleanup"] == 1  # remaining 1 expired row
    assert first_counts["revoked_token_cleanup"] == 1
    assert first_counts["refresh_idempotency_cleanup"] == 1
    assert first_counts["audio_staging_sweep"] >= 1

    # Verify active/grace/unexpired records and files remain untouched
    assert await provider.exists(active_key) is True
    assert await provider.exists(expired_key) is False
    assert os.path.exists(stale_stage) is False
    assert os.path.exists(fresh_stage) is True
    provider._safe_unlink_staging(fresh_stage)

    assert (await db_session.execute(select(RateLimitRecord))).scalars().all().__len__() == 1
    remaining_jtis = set((await db_session.execute(select(RevokedToken.jti))).scalars().all())
    assert remaining_jtis == {"jti_within_grace", "jti_unexpired"}
    remaining_idemp = set((await db_session.execute(select(RefreshIdempotencyRecord.key_hash))).scalars().all())
    assert remaining_idemp == {"idemp_active"}
    assert (await db_session.execute(select(RefreshToken))).scalar_one_or_none() is not None

    # Idempotent second run changes nothing
    second_counts = await run_coordinated_maintenance_cycle(
        storage_dir=storage_dir,
        job_coordinator=coord,
        owner_id="worker-maint-2",
        storage_provider=provider,
        session_factory=session_maker,
    )
    assert second_counts["audio_expired_cleanup"] == 0
    assert second_counts["rate_limit_cleanup"] == 0
    assert second_counts["revoked_token_cleanup"] == 0
    assert second_counts["refresh_idempotency_cleanup"] == 0


# ============================================================================
# 13. Pre-Commit Fencing, Job Failure Isolation & Bounded Pending Retries
# ============================================================================


@pytest.mark.asyncio
async def test_fenced_owner_blocked_from_commit_and_failure_isolation_and_max_attempts(db_session, tmp_path, monkeypatch):
    storage_dir = str(tmp_path / "fence_fail_store")
    os.makedirs(storage_dir, exist_ok=True)
    provider = LocalAudioStorageProvider(storage_dir, opaque_db_keys=True)
    now = datetime.datetime.now(datetime.timezone.utc)

    db_session.add(
        RateLimitRecord(key="rl:fenced", count=1, reset_at=now - datetime.timedelta(minutes=10))
    )
    # Seed 1 retry-eligible pending item and 1 exhausted item (>= max_attempts=3)
    locked_file = os.path.join(storage_dir, "aud_locked_retry.wav")
    with open(locked_file, "wb") as f:
        f.write(b"LOCKED")
    exhausted_file = os.path.join(storage_dir, "aud_exhausted.wav")
    with open(exhausted_file, "wb") as f:
        f.write(b"EXHAUSTED")

    db_session.add_all(
        [
            PendingAudioCleanup(id="p_retry", file_path=locked_file, attempts=1, last_error="locked"),
            PendingAudioCleanup(id="p_exhausted", file_path=exhausted_file, attempts=3, last_error="locked"),
        ]
    )
    await db_session.commit()

    # 1. Verify max_attempts cap skips already-exhausted item and cleans eligible item cleanly
    resolved = await AudioCleanupService.process_pending_cleanups(
        db_session, storage_dir, storage_provider=provider, max_attempts=3
    )
    assert resolved == 1
    assert not os.path.exists(locked_file)
    assert os.path.exists(exhausted_file)

    # 2. Verify fenced owner cannot commit deletions if lease expired mid-job
    coord = MockBackgroundJobCoordinator(initial_time=500.0)
    session_maker = async_sessionmaker(db_session.bind, class_=AsyncSession, expire_on_commit=False)

    orig_cleanup_rl = cleanup_expired_rate_limits

    async def _slow_rl_cleanup(sess, **kwargs):
        res = await orig_cleanup_rl(sess, **kwargs)
        # Simulate Worker-1 stalling past lease expiry -> Worker-2 takes lease
        coord.advance_time(500.0)
        return res

    monkeypatch.setattr("backend.app.api.rate_limiter.cleanup_expired_rate_limits", _slow_rl_cleanup)
    counts = await run_coordinated_maintenance_cycle(
        storage_dir=storage_dir,
        job_coordinator=coord,
        owner_id="stalled-worker",
        storage_provider=provider,
        session_factory=session_maker,
        lease_ttl_seconds=10.0,
    )
    assert counts["rate_limit_cleanup"] == 0
    # Rate limit row must still exist because transaction rolled back when fenced!
    assert (await db_session.execute(select(RateLimitRecord).where(RateLimitRecord.key == "rl:fenced"))).scalar_one_or_none() is not None


# ============================================================================
# 14. PostgreSQL Advisory Lock Adapter & Fail-Closed Configuration Guard
# ============================================================================


@pytest.mark.asyncio
async def test_postgres_advisory_lock_lifecycle_leak_prevention_and_fail_closed_config(monkeypatch):
    # Deterministic signed 64-bit lock IDs across workers
    id1 = stable_job_lock_id("revoked_token_cleanup")
    id2 = stable_job_lock_id("rate_limit_cleanup")
    assert id1 == stable_job_lock_id("revoked_token_cleanup")
    assert id1 != id2
    assert -(2**63) <= id1 < 2**63

    # Non-PostgreSQL engine rejected fail-closed
    sqlite_eng = MagicMock(spec=AsyncEngine)
    sqlite_eng.dialect = MagicMock()
    sqlite_eng.dialect.name = "sqlite"
    with pytest.raises(JobCoordinatorConfigurationError, match="PostgreSQL AsyncEngine"):
        PostgresAdvisoryJobCoordinator(sqlite_eng)

    # Mock PostgreSQL AsyncEngine verifying SQL, pinned connection, fencing, and unlock-failure invalidation
    executed_sql = []
    lock_state = {"held": True, "unlock_returns": True, "raise_on_unlock": False}

    class _MockResult:
        def __init__(self, val):
            self._val = val

        def scalar(self):
            return self._val

    def _make_conn():
        conn = AsyncMock(spec=AsyncConnection)
        conn.closed = False
        conn.invalidated = False
        conn.in_transaction = MagicMock(return_value=False)

        async def _execute(stmt, params=None):
            compiled = str(stmt.compile(dialect=postgresql.dialect()))
            executed_sql.append((compiled, dict(params or {})))
            if "pg_try_advisory_lock" in compiled:
                return _MockResult(lock_state["held"])
            if "pg_advisory_unlock" in compiled:
                if lock_state["raise_on_unlock"]:
                    raise RuntimeError("socket reset during unlock")
                return _MockResult(lock_state["unlock_returns"])
            return _MockResult(None)

        async def _close():
            conn.closed = True

        async def _invalidate():
            conn.invalidated = True

        conn.execute = AsyncMock(side_effect=_execute)
        conn.close = AsyncMock(side_effect=_close)
        conn.invalidate = AsyncMock(side_effect=_invalidate)
        return conn

    conns = []
    pg_eng = MagicMock(spec=AsyncEngine)
    pg_eng.dialect = MagicMock()
    pg_eng.dialect.name = "postgresql"

    async def _connect():
        c = _make_conn()
        conns.append(c)
        return c

    pg_eng.connect = AsyncMock(side_effect=_connect)

    now_box = [100.0]
    pg_coord = PostgresAdvisoryJobCoordinator(pg_eng, clock=lambda: now_box[0])

    # 1. Contended acquire (pg_try_advisory_lock returns False) -> closes conn immediately, returns None
    lock_state["held"] = False
    assert await pg_coord.acquire_job_lease("revoked_token_cleanup", "w-remote") is None
    assert conns[-1].closed is True

    # 2. Successful acquire pins connection, normal release unlocks with matching lock_id and closes cleanly
    lock_state["held"] = True
    lease = await pg_coord.acquire_job_lease("revoked_token_cleanup", "w-1", ttl_seconds=60.0)
    assert lease is not None and lease.backend == "postgres_advisory"
    conn1 = conns[-1]
    assert conn1.closed is False
    assert "pg_try_advisory_lock(%(lock_id)s)" in executed_sql[-1][0]
    assert executed_sql[-1][1]["lock_id"] == id1

    # Previous/forged fence cannot release active lease
    stale_lease = type(lease)(
        job_name=lease.job_name,
        owner_id=lease.owner_id,
        fencing_token=lease.fencing_token - 1,
        acquired_at=lease.acquired_at,
        expires_at=lease.expires_at,
        lock_id=lease.lock_id,
        backend=lease.backend,
    )
    assert await pg_coord.release_job_lease(stale_lease) is False
    assert conn1.closed is False

    assert await pg_coord.release_job_lease(lease) is True
    assert "pg_advisory_unlock(%(lock_id)s)" in executed_sql[-1][0]
    assert conn1.closed is True
    assert conn1.invalidated is False

    # 3. Session lock leak guard: if pg_advisory_unlock fails/returns False, connection MUST be invalidated
    lock_state["unlock_returns"] = False
    lease2 = await pg_coord.acquire_job_lease("rate_limit_cleanup", "w-2", ttl_seconds=60.0)
    conn2 = conns[-1]
    assert await pg_coord.release_job_lease(lease2) is False
    assert conn2.invalidated is True
    assert conn2.closed is True

    # 3b. Cancellation during hold_job_lease executes unlock and closes connection cleanly
    lock_state["unlock_returns"] = True
    pg_started = asyncio.Event()

    async def _cancel_pg():
        async with pg_coord.hold_job_lease("proactive_learning_reminders", "w-pg-cancel", ttl_seconds=60.0) as pg_l:
            assert pg_l is not None
            pg_started.set()
            await asyncio.sleep(10.0)

    pg_task = asyncio.create_task(_cancel_pg())
    await pg_started.wait()
    conn3 = conns[-1]
    pg_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pg_task
    assert conn3.closed is True
    assert await pg_coord.get_active_lease("proactive_learning_reminders") is None

    # 4. Fail-closed factory & startup validation checks
    monkeypatch.setenv("JOB_COORDINATOR_MODE", "redis")
    with pytest.raises(JobCoordinatorConfigurationError, match="JOB_COORDINATOR_MODE='redis'"):
        get_job_coordinator()

    monkeypatch.setenv("JOB_COORDINATOR_MODE", "postgres")
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///local.db")
    with pytest.raises(JobCoordinatorConfigurationError, match="PostgreSQL DATABASE_URL"):
        get_job_coordinator()

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("SECRET_KEY", "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8s9T0")
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://tutor.example.com")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://user:pass@db.internal:5432/tutor")
    monkeypatch.setenv("GEMINI_API_KEY", "test_gemini_key")
    monkeypatch.setenv("GNANI_API_KEY", "test_gnani_key")
    monkeypatch.setenv("AUDIO_STORAGE_PROVIDER", "local")
    monkeypatch.setenv("JOB_COORDINATOR_MODE", "distributed")
    with pytest.raises(JobCoordinatorConfigurationError):
        validate_config(raise_error=True)
