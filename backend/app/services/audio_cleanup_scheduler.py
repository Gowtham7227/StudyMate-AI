"""
Audio Cleanup Scheduler & OS-Level FileLock Service.

Provides:
1. Cross-platform OS-level advisory file locking (Windows msvcrt / POSIX fcntl).
2. Configuration loading and validation for the background cleanup scheduler.
3. Lifecycle management for the periodic FastAPI background task.
4. Coordination with CLI cleanup sweep script (backend/scripts/cleanup_audio.py).

Limitations:
- Coordinates processes on the SAME machine/host only.
- Does not support distributed multi-host locking (requires external scheduler or DB locks).
"""

import os
import sys
import logging
import asyncio
from dataclasses import dataclass
from typing import Awaitable, Callable, Dict, Optional
from fastapi import FastAPI

from backend.app.config import ConfigurationError
from backend.app.db.session import async_session_maker
from backend.app.services.audio_cleanup_service import AudioCleanupService
from backend.app.services.audio_storage import (
    AudioStorageProvider,
    LocalAudioStorageProvider,
    get_audio_storage_provider,
)
from backend.app.services.job_coordinator import (
    BackgroundJobCoordinator,
    JobLease,
    JobOwnershipError,
    default_worker_owner_id,
    get_job_coordinator,
)
from backend.app.api.routes.audio import STORAGE_DIR

logger = logging.getLogger("uvicorn.error")

DEFAULT_INTERVAL_SECONDS: float = 3600.0  # 1 hour
DEFAULT_JITTER_SECONDS: float = 0.0
DEFAULT_LEASE_TTL_SECONDS: float = 300.0
DEFAULT_CLEANUP_BATCH_SIZE: int = 100
DEFAULT_REVOKED_TOKEN_GRACE_SECONDS: int = 300
DEFAULT_REFRESH_IDEMPOTENCY_GRACE_SECONDS: int = 60
LOCK_FILENAME: str = ".cleanup.lock"


@dataclass(frozen=True)
class AudioCleanupSchedulerConfig:
    enabled: bool
    interval_seconds: float
    startup_jitter_seconds: float
    storage_dir: str
    lease_ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS
    batch_size: int = DEFAULT_CLEANUP_BATCH_SIZE
    revoked_token_grace_seconds: int = DEFAULT_REVOKED_TOKEN_GRACE_SECONDS
    refresh_idempotency_grace_seconds: int = DEFAULT_REFRESH_IDEMPOTENCY_GRACE_SECONDS


def get_scheduler_config(storage_dir: Optional[str] = None) -> AudioCleanupSchedulerConfig:
    """
    Parses and validates audio cleanup scheduler configuration from environment.

    - AUDIO_CLEANUP_SCHEDULER_ENABLED: boolean ('true', '1', 'yes', 't'). Default: False.
    - AUDIO_CLEANUP_INTERVAL_SECONDS: positive float/int. Default: 3600.
    - AUDIO_CLEANUP_STARTUP_JITTER_SECONDS: non-negative float/int. Default: 0.
    """
    raw_enabled = os.getenv("AUDIO_CLEANUP_SCHEDULER_ENABLED", "false").strip().lower()
    enabled = raw_enabled in ("true", "1", "yes", "t")

    raw_interval = os.getenv("AUDIO_CLEANUP_INTERVAL_SECONDS")
    interval = DEFAULT_INTERVAL_SECONDS
    if raw_interval is not None and raw_interval.strip():
        try:
            interval = float(raw_interval.strip())
        except (ValueError, TypeError) as e:
            raise ConfigurationError(
                "AUDIO_CLEANUP_INTERVAL_SECONDS must be a valid positive number."
            ) from e
        if interval <= 0:
            raise ConfigurationError(
                "AUDIO_CLEANUP_INTERVAL_SECONDS must be a positive number greater than 0."
            )

    raw_jitter = os.getenv("AUDIO_CLEANUP_STARTUP_JITTER_SECONDS")
    jitter = DEFAULT_JITTER_SECONDS
    if raw_jitter is not None and raw_jitter.strip():
        try:
            jitter = float(raw_jitter.strip())
        except (ValueError, TypeError) as e:
            raise ConfigurationError(
                "AUDIO_CLEANUP_STARTUP_JITTER_SECONDS must be a valid non-negative number."
            ) from e
        if jitter < 0:
            raise ConfigurationError(
                "AUDIO_CLEANUP_STARTUP_JITTER_SECONDS must be a non-negative number."
            )

    resolved_storage = os.path.realpath(storage_dir or STORAGE_DIR)

    lease_ttl = DEFAULT_LEASE_TTL_SECONDS
    raw_lease = os.getenv("AUDIO_CLEANUP_LEASE_TTL_SECONDS")
    if raw_lease is not None and raw_lease.strip():
        try:
            lease_ttl = float(raw_lease.strip())
        except (ValueError, TypeError) as e:
            raise ConfigurationError("AUDIO_CLEANUP_LEASE_TTL_SECONDS must be a positive number.") from e
        if lease_ttl <= 0:
            raise ConfigurationError("AUDIO_CLEANUP_LEASE_TTL_SECONDS must be greater than 0.")

    batch_size = DEFAULT_CLEANUP_BATCH_SIZE
    raw_batch = os.getenv("MAINTENANCE_CLEANUP_BATCH_SIZE")
    if raw_batch is not None and raw_batch.strip():
        try:
            batch_size = int(raw_batch.strip())
        except ValueError as e:
            raise ConfigurationError("MAINTENANCE_CLEANUP_BATCH_SIZE must be a positive integer.") from e
        if batch_size <= 0:
            raise ConfigurationError("MAINTENANCE_CLEANUP_BATCH_SIZE must be >= 1.")

    return AudioCleanupSchedulerConfig(
        enabled=enabled,
        interval_seconds=interval,
        startup_jitter_seconds=jitter,
        storage_dir=resolved_storage,
        lease_ttl_seconds=lease_ttl,
        batch_size=batch_size,
    )


class AudioCleanupFileLock:
    """
    OS-level advisory file lock coordinator for single-host processes.
    - Windows: Uses msvcrt.locking with LK_NBLCK on byte 0.
    - POSIX: Uses fcntl.flock with LOCK_EX | LOCK_NB.
    - Non-blocking: Returns False immediately if held by another process.
    - Guarantees: Never unlinks or deletes the lock file. File descriptor closed on all paths.
    """

    def __init__(self, storage_dir: str, lock_filename: str = LOCK_FILENAME):
        self.storage_dir = os.path.realpath(storage_dir)
        self.lock_path = os.path.join(self.storage_dir, lock_filename)
        self._fd: Optional[int] = None
        self._is_locked: bool = False

    @property
    def is_locked(self) -> bool:
        return self._is_locked

    def acquire(self) -> bool:
        """
        Attempts non-blocking acquisition of the OS-level file lock.
        Returns True if lock acquired, False if locked by another process.
        """
        if self._is_locked:
            return True

        os.makedirs(self.storage_dir, exist_ok=True)
        try:
            fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        except OSError as e:
            logger.warning("Failed to open audio cleanup lock file: %s", e)
            return False

        try:
            if sys.platform == "win32":
                import msvcrt
                # Windows msvcrt requires file to contain at least 1 byte before locking
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\0")
                    os.fsync(fd)
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                except OSError:
                    os.close(fd)
                    return False
            else:
                import fcntl
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except (BlockingIOError, OSError):
                    os.close(fd)
                    return False

            self._fd = fd
            self._is_locked = True
            return True
        except Exception as exc:
            logger.warning("Unexpected error during file lock acquisition: %s", exc)
            try:
                os.close(fd)
            except OSError:
                pass
            return False

    def release(self) -> None:
        """
        Releases the OS-level file lock and closes file descriptor.
        Never unlinks the lock file.
        """
        if not self._is_locked or self._fd is None:
            return
        fd = self._fd
        self._fd = None
        self._is_locked = False

        try:
            if sys.platform == "win32":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError as e:
                    logger.warning("Error unlocking descriptor on Windows: %s", e)
            else:
                import fcntl
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError as e:
                    logger.warning("Error unlocking descriptor on POSIX: %s", e)
        finally:
            try:
                os.close(fd)
            except OSError as e:
                logger.warning("Error closing lock file descriptor: %s", e)

    def __enter__(self):
        return self.acquire()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()


async def run_coordinated_maintenance_cycle(
    *,
    storage_dir: str,
    job_coordinator: BackgroundJobCoordinator,
    owner_id: str,
    storage_provider: Optional[AudioStorageProvider] = None,
    session_factory=None,
    lease_ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
    batch_size: int = DEFAULT_CLEANUP_BATCH_SIZE,
    revoked_token_grace_seconds: int = DEFAULT_REVOKED_TOKEN_GRACE_SECONDS,
    refresh_idempotency_grace_seconds: int = DEFAULT_REFRESH_IDEMPOTENCY_GRACE_SECONDS,
) -> Dict[str, int]:
    """
    Execute bounded, idempotent singleton maintenance jobs under distributed/local
    job-lease ownership and pre-commit fencing checks.

    Jobs:
    - audio_expired_cleanup
    - audio_pending_retry
    - rate_limit_cleanup
    - revoked_token_cleanup
    - refresh_idempotency_cleanup
    - audio_staging_sweep
    """
    from backend.app.api.rate_limiter import cleanup_expired_rate_limits
    from backend.app.services.token_service import (
        cleanup_expired_refresh_idempotency,
        cleanup_expired_revoked_tokens,
    )
    from backend.app.services.tts_service import cleanup_abandoned_temp_files

    maker = session_factory or async_session_maker
    provider = storage_provider or get_audio_storage_provider(storage_dir=storage_dir)
    bounded_audio = max(1, int(batch_size))
    bounded_db = max(bounded_audio, 500)

    counts: Dict[str, int] = {
        "audio_expired_cleanup": 0,
        "audio_pending_retry": 0,
        "rate_limit_cleanup": 0,
        "revoked_token_cleanup": 0,
        "refresh_idempotency_cleanup": 0,
        "audio_staging_sweep": 0,
    }

    async def _run_db_job(job_name: str, fn: Callable[[object, JobLease], Awaitable[int]]) -> int:
        async with job_coordinator.hold_job_lease(job_name, owner_id, ttl_seconds=lease_ttl_seconds) as lease:
            if lease is None:
                logger.info("Skipping singleton job '%s': lease held by another worker.", job_name)
                return 0
            try:
                async with maker() as session:
                    if not await job_coordinator.validate_job_ownership(lease):
                        raise JobOwnershipError(f"Lost ownership before starting '{job_name}'.")
                    affected = await fn(session, lease)
                    if not await job_coordinator.validate_job_ownership(lease):
                        await session.rollback()
                        raise JobOwnershipError(f"Lost ownership prior to committing '{job_name}'.")
                    await session.commit()
                    return int(affected or 0)
            except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
                raise
            except JobOwnershipError as own_err:
                logger.warning("Singleton job '%s' fenced before commit: %s", job_name, own_err)
                return 0
            except Exception as exc:
                logger.error("Error executing maintenance job '%s': %s", job_name, type(exc).__name__)
                return 0

    counts["audio_expired_cleanup"] = await _run_db_job(
        "audio_expired_cleanup",
        lambda session, _lease: AudioCleanupService.cleanup_expired_audio(
            session,
            storage_dir,
            storage_provider=provider,
            batch_size=bounded_audio,
        ),
    )
    counts["audio_pending_retry"] = await _run_db_job(
        "audio_pending_retry",
        lambda session, _lease: AudioCleanupService.process_pending_cleanups(
            session,
            storage_dir,
            storage_provider=provider,
            batch_size=bounded_audio,
        ),
    )
    counts["rate_limit_cleanup"] = await _run_db_job(
        "rate_limit_cleanup",
        lambda session, _lease: cleanup_expired_rate_limits(session, batch_size=bounded_db),
    )
    counts["revoked_token_cleanup"] = await _run_db_job(
        "revoked_token_cleanup",
        lambda session, _lease: cleanup_expired_revoked_tokens(
            session,
            grace_seconds=revoked_token_grace_seconds,
            batch_size=bounded_db,
        ),
    )
    counts["refresh_idempotency_cleanup"] = await _run_db_job(
        "refresh_idempotency_cleanup",
        lambda session, _lease: cleanup_expired_refresh_idempotency(
            session,
            grace_seconds=refresh_idempotency_grace_seconds,
            batch_size=bounded_db,
        ),
    )

    async with job_coordinator.hold_job_lease(
        "audio_staging_sweep", owner_id, ttl_seconds=lease_ttl_seconds
    ) as sweep_lease:
        if sweep_lease is not None:
            try:
                purged = cleanup_abandoned_temp_files(
                    temp_dir=os.path.join(storage_dir, "tmp_synthesis")
                )
                if isinstance(provider, LocalAudioStorageProvider):
                    purged += provider.cleanup_stale_staging()
                counts["audio_staging_sweep"] = purged
            except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
                raise
            except Exception as exc:
                logger.error("Error executing maintenance job 'audio_staging_sweep': %s", type(exc).__name__)

    return counts


class AudioCleanupScheduler:
    """
    Manages the lifecycle of the background periodic maintenance & audio cleanup task.
    Coordinates singleton jobs across workers through `BackgroundJobCoordinator` (and
    host OS advisory file locks when using local single-host coordination).
    """

    def __init__(
        self,
        config: AudioCleanupSchedulerConfig,
        *,
        job_coordinator: Optional[BackgroundJobCoordinator] = None,
        owner_id: Optional[str] = None,
        session_factory=None,
    ):
        self.config = config
        self.job_coordinator = job_coordinator or get_job_coordinator()
        self.owner_id = owner_id or default_worker_owner_id("scheduler")
        self._session_factory = session_factory
        self._stop_event = asyncio.Event()
        self._task: Optional[asyncio.Task] = None
        self._is_running = False

    @property
    def is_running(self) -> bool:
        return self._is_running

    def start(self) -> Optional[asyncio.Task]:
        if not self.config.enabled:
            logger.info("Audio cleanup scheduler is disabled (AUDIO_CLEANUP_SCHEDULER_ENABLED=false).")
            return None

        if self._is_running and self._task is not None and not self._task.done():
            return self._task

        self._stop_event.clear()
        self._is_running = True
        logger.info(
            "Starting Audio Cleanup Scheduler (interval=%.1fs, jitter=%.1fs, storage=%s)",
            self.config.interval_seconds,
            self.config.startup_jitter_seconds,
            self.config.storage_dir,
        )
        self._task = asyncio.create_task(self._run_loop())
        return self._task

    async def stop(self, timeout: float = 10.0) -> None:
        """
        Signals the scheduler to stop, wakes the sleeping loop, and awaits task completion.
        """
        self._is_running = False
        self._stop_event.set()
        if self._task is None:
            return
        if self._task.done():
            self._task = None
            return

        try:
            await asyncio.wait_for(asyncio.shield(self._task), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Audio cleanup scheduler task did not terminate within timeout; cancelling.")
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        except (asyncio.CancelledError, Exception):
            pass
        finally:
            self._task = None

    async def run_coordinated_job(
        self,
        job_name: str,
        fn: Callable[[JobLease], Awaitable[None]],
    ) -> bool:
        """
        Extensible helper to run a singleton periodic job (e.g. 'proactive_learning_reminders')
        under exclusive `BackgroundJobCoordinator` lease protection.
        """
        async with self.job_coordinator.hold_job_lease(
            job_name,
            self.owner_id,
            ttl_seconds=self.config.lease_ttl_seconds,
        ) as lease:
            if lease is None:
                return False
            await fn(lease)
            return True

    async def execute_cleanup_cycle(self) -> None:
        """
        Execute one maintenance cycle under job coordination (and OS-level file lock
        when using local single-host coordination).
        """
        lock: Optional[AudioCleanupFileLock] = None
        if not self.job_coordinator.is_distributed:
            lock = AudioCleanupFileLock(self.config.storage_dir)
            if not lock.acquire():
                logger.info("Audio cleanup lock is held by another process; skipping cycle.")
                return

        try:
            logger.info(
                "Running coordinated maintenance cycle (backend=%s, owner=%s).",
                self.job_coordinator.backend_name,
                self.owner_id,
            )
            counts = await run_coordinated_maintenance_cycle(
                storage_dir=self.config.storage_dir,
                job_coordinator=self.job_coordinator,
                owner_id=self.owner_id,
                session_factory=self._session_factory,
                lease_ttl_seconds=self.config.lease_ttl_seconds,
                batch_size=self.config.batch_size,
                revoked_token_grace_seconds=self.config.revoked_token_grace_seconds,
                refresh_idempotency_grace_seconds=self.config.refresh_idempotency_grace_seconds,
            )
            logger.info(
                "Scheduled maintenance complete: expired_audio=%d, pending_audio=%d, "
                "rate_limits=%d, revoked_tokens=%d, refresh_idempotency=%d, staging_temp=%d.",
                counts["audio_expired_cleanup"],
                counts["audio_pending_retry"],
                counts["rate_limit_cleanup"],
                counts["revoked_token_cleanup"],
                counts["refresh_idempotency_cleanup"],
                counts["audio_staging_sweep"],
            )
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            raise
        except Exception as exc:
            logger.error("Error during scheduled audio cleanup execution: %s", exc)
        finally:
            if lock is not None:
                lock.release()

    async def _run_loop(self) -> None:
        # 1. Startup jitter
        if self.config.startup_jitter_seconds > 0:
            logger.info("Applying startup jitter of %.2fs", self.config.startup_jitter_seconds)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.config.startup_jitter_seconds)
                return  # stop was signaled during jitter
            except asyncio.TimeoutError:
                pass

        # 2. Main periodic loop
        while not self._stop_event.is_set():
            if self._stop_event.is_set():
                break

            try:
                await self.execute_cleanup_cycle()
            except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
                raise
            except Exception as exc:
                logger.error("Unexpected error in audio cleanup execution loop: %s", exc)

            if self._stop_event.is_set():
                break

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.config.interval_seconds)
                break  # stop_event was signaled
            except asyncio.TimeoutError:
                continue


def start_audio_cleanup_scheduler(
    app: FastAPI,
    storage_dir: Optional[str] = None,
    job_coordinator: Optional[BackgroundJobCoordinator] = None,
) -> Optional[AudioCleanupScheduler]:
    """
    Initializes and starts the coordinated cleanup scheduler on FastAPI application startup
    if AUDIO_CLEANUP_SCHEDULER_ENABLED=true. Retains a strong reference on app.state.
    """
    if getattr(getattr(app, "state", None), "shutting_down", False):
        app.state.audio_cleanup_scheduler = None
        app.state.audio_cleanup_task = None
        return None

    config = get_scheduler_config(storage_dir=storage_dir)
    if not config.enabled:
        app.state.audio_cleanup_scheduler = None
        app.state.audio_cleanup_task = None
        return None

    coord = job_coordinator or getattr(app.state, "job_coordinator", None) or get_job_coordinator()
    scheduler = AudioCleanupScheduler(config, job_coordinator=coord)
    task = scheduler.start()
    app.state.audio_cleanup_scheduler = scheduler
    app.state.audio_cleanup_task = task
    return scheduler


async def stop_audio_cleanup_scheduler(app: FastAPI) -> None:
    """
    Stops the audio cleanup scheduler on FastAPI application shutdown.
    """
    scheduler: Optional[AudioCleanupScheduler] = getattr(app.state, "audio_cleanup_scheduler", None)
    if scheduler:
        try:
            await scheduler.stop()
        finally:
            app.state.audio_cleanup_scheduler = None
            app.state.audio_cleanup_task = None
