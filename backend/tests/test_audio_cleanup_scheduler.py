import os
import sys
import time
import asyncio
import subprocess
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from backend.app.config import ConfigurationError
from backend.app.services.audio_cleanup_scheduler import (
    AudioCleanupSchedulerConfig,
    AudioCleanupScheduler,
    AudioCleanupFileLock,
    get_scheduler_config,
    start_audio_cleanup_scheduler,
    stop_audio_cleanup_scheduler,
)
from backend.app.main import create_app
from backend.app.services.audio_cleanup_service import AudioCleanupService

# ==============================================================================
# 1. Configuration Tests
# ==============================================================================

def test_scheduler_disabled_by_default(monkeypatch):
    """Requirement 1: Scheduler is disabled by default."""
    monkeypatch.delenv("AUDIO_CLEANUP_SCHEDULER_ENABLED", raising=False)
    monkeypatch.delenv("AUDIO_CLEANUP_INTERVAL_SECONDS", raising=False)
    monkeypatch.delenv("AUDIO_CLEANUP_STARTUP_JITTER_SECONDS", raising=False)

    config = get_scheduler_config()
    assert config.enabled is False
    assert config.interval_seconds == 3600.0
    assert config.startup_jitter_seconds == 0.0


def test_scheduler_enabled_explicitly(monkeypatch):
    """Requirement 2: Scheduler can be enabled explicitly with custom interval & jitter."""
    monkeypatch.setenv("AUDIO_CLEANUP_SCHEDULER_ENABLED", "true")
    monkeypatch.setenv("AUDIO_CLEANUP_INTERVAL_SECONDS", "1800")
    monkeypatch.setenv("AUDIO_CLEANUP_STARTUP_JITTER_SECONDS", "30")

    config = get_scheduler_config()
    assert config.enabled is True
    assert config.interval_seconds == 1800.0
    assert config.startup_jitter_seconds == 30.0


def test_invalid_interval_rejected(monkeypatch):
    """Requirement 3: Invalid intervals (<= 0 or non-numeric) are rejected."""
    monkeypatch.setenv("AUDIO_CLEANUP_SCHEDULER_ENABLED", "true")

    # Negative interval
    monkeypatch.setenv("AUDIO_CLEANUP_INTERVAL_SECONDS", "-10")
    with pytest.raises(ConfigurationError):
        get_scheduler_config()

    # Zero interval
    monkeypatch.setenv("AUDIO_CLEANUP_INTERVAL_SECONDS", "0")
    with pytest.raises(ConfigurationError):
        get_scheduler_config()

    # Non-numeric interval
    monkeypatch.setenv("AUDIO_CLEANUP_INTERVAL_SECONDS", "invalid_number")
    with pytest.raises(ConfigurationError):
        get_scheduler_config()


def test_invalid_jitter_rejected(monkeypatch):
    """Requirement 4: Invalid jitter (< 0 or non-numeric) is rejected."""
    monkeypatch.setenv("AUDIO_CLEANUP_SCHEDULER_ENABLED", "true")

    # Negative jitter
    monkeypatch.setenv("AUDIO_CLEANUP_STARTUP_JITTER_SECONDS", "-5")
    with pytest.raises(ConfigurationError):
        get_scheduler_config()

    # Non-numeric jitter
    monkeypatch.setenv("AUDIO_CLEANUP_STARTUP_JITTER_SECONDS", "invalid_jitter")
    with pytest.raises(ConfigurationError):
        get_scheduler_config()


# ==============================================================================
# 2. FileLock Tests
# ==============================================================================

def test_file_lock_acquisition_succeeds_when_free(tmp_path):
    """Requirement 5: Lock acquisition succeeds when free."""
    storage_dir = str(tmp_path / "lock_free")
    lock = AudioCleanupFileLock(storage_dir)

    assert lock.acquire() is True
    assert lock.is_locked is True
    lock.release()
    assert lock.is_locked is False


def test_file_lock_second_process_cannot_acquire_simultaneously(tmp_path):
    """Requirement 6: Second process cannot acquire the same lock simultaneously."""
    storage_dir = str(tmp_path / "contention_test")
    os.makedirs(storage_dir, exist_ok=True)

    # Launch a child process that acquires the lock and holds it for 2 seconds
    child_code = (
        "import sys, time\n"
        "from backend.app.services.audio_cleanup_scheduler import AudioCleanupFileLock\n"
        f"lock = AudioCleanupFileLock(r'{storage_dir}')\n"
        "if lock.acquire():\n"
        "    sys.stdout.write('LOCKED\\n')\n"
        "    sys.stdout.flush()\n"
        "    time.sleep(1.5)\n"
        "    lock.release()\n"
        "    sys.stdout.write('RELEASED\\n')\n"
        "    sys.stdout.flush()\n"
        "else:\n"
        "    sys.stdout.write('FAILED\\n')\n"
        "    sys.stdout.flush()\n"
    )

    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        # Wait until child acquires the lock
        first_line = proc.stdout.readline().strip()
        assert first_line == "LOCKED", f"Child process failed to acquire lock: {first_line}"

        # Main process attempts non-blocking acquire
        lock2 = AudioCleanupFileLock(storage_dir)
        acquired = lock2.acquire()
        assert acquired is False, "Second process must NOT acquire lock while held by first process!"

        # Wait for child process to release lock
        proc.wait(timeout=5.0)

        # Now main process can acquire
        assert lock2.acquire() is True
        lock2.release()
    finally:
        if proc.poll() is None:
            proc.kill()


def test_file_lock_releases_after_normal_completion(tmp_path):
    """Requirement 7: Lock releases after normal context manager completion."""
    storage_dir = str(tmp_path / "cm_release")
    with AudioCleanupFileLock(storage_dir) as acquired:
        assert acquired is True

    # After exit, lock is immediately available
    lock2 = AudioCleanupFileLock(storage_dir)
    assert lock2.acquire() is True
    lock2.release()


def test_file_lock_releases_after_cleanup_exception(tmp_path):
    """Requirement 8: Lock releases after cleanup exception."""
    storage_dir = str(tmp_path / "exc_release")
    lock = AudioCleanupFileLock(storage_dir)

    try:
        assert lock.acquire() is True
        raise RuntimeError("Simulated cleanup crash")
    except RuntimeError:
        pass
    finally:
        lock.release()

    # Must be free
    lock2 = AudioCleanupFileLock(storage_dir)
    assert lock2.acquire() is True
    lock2.release()


@pytest.mark.asyncio
async def test_file_lock_releases_after_cancellation(tmp_path):
    """Requirement 9: Lock releases after cancellation."""
    storage_dir = str(tmp_path / "cancel_release")
    lock = AudioCleanupFileLock(storage_dir)

    async def long_op():
        if lock.acquire():
            try:
                await asyncio.sleep(10.0)
            finally:
                lock.release()

    t = asyncio.create_task(long_op())
    await asyncio.sleep(0.02)
    assert lock.is_locked is True

    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t

    assert lock.is_locked is False
    lock2 = AudioCleanupFileLock(storage_dir)
    assert lock2.acquire() is True
    lock2.release()


def test_file_lock_file_is_not_deleted(tmp_path):
    """Requirement 10: Lock file is never deleted after release."""
    storage_dir = str(tmp_path / "lock_persist")
    lock = AudioCleanupFileLock(storage_dir)

    assert lock.acquire() is True
    lock.release()

    lock_file = tmp_path / "lock_persist" / ".cleanup.lock"
    assert lock_file.exists(), "The .cleanup.lock file must persist and never be deleted!"


def test_windows_locking_behavior_on_windows(tmp_path):
    """Requirement 11: Windows msvcrt locking behavior verified on Windows."""
    if sys.platform != "win32":
        pytest.skip("Windows-specific locking test")

    import msvcrt
    storage_dir = str(tmp_path / "win_lock")
    lock = AudioCleanupFileLock(storage_dir)

    assert lock.acquire() is True
    assert os.path.getsize(lock.lock_path) >= 1, "Lock file must contain at least 1 byte on Windows"

    # Second handle cannot lock byte 0
    fd2 = os.open(lock.lock_path, os.O_RDWR)
    try:
        os.lseek(fd2, 0, os.SEEK_SET)
        with pytest.raises(OSError):
            msvcrt.locking(fd2, msvcrt.LK_NBLCK, 1)
    finally:
        os.close(fd2)

    lock.release()


def test_posix_locking_behavior_on_posix(tmp_path):
    """Requirement 12: POSIX fcntl locking behavior verified on POSIX."""
    if sys.platform == "win32":
        pytest.skip("POSIX-specific locking test (running on Windows)")

    import fcntl
    storage_dir = str(tmp_path / "posix_lock")
    lock = AudioCleanupFileLock(storage_dir)

    assert lock.acquire() is True

    # Second handle cannot flock with LOCK_EX | LOCK_NB
    fd2 = os.open(lock.lock_path, os.O_RDWR)
    try:
        with pytest.raises((BlockingIOError, OSError)):
            fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(fd2)

    lock.release()


# ==============================================================================
# 3. Scheduler Lifecycle Tests
# ==============================================================================

def test_disabled_scheduler_creates_no_task(monkeypatch):
    """Requirement 13: Disabled scheduler creates no background task."""
    monkeypatch.setenv("AUDIO_CLEANUP_SCHEDULER_ENABLED", "false")
    test_app = create_app()

    scheduler = start_audio_cleanup_scheduler(test_app)
    assert scheduler is None
    assert test_app.state.audio_cleanup_scheduler is None
    assert test_app.state.audio_cleanup_task is None


@pytest.mark.asyncio
async def test_enabled_scheduler_executes_cleanup_at_configured_interval(tmp_path):
    """Requirement 14: Enabled scheduler executes cleanup at configured interval."""
    storage_dir = str(tmp_path / "interval_test")
    config = AudioCleanupSchedulerConfig(
        enabled=True,
        interval_seconds=0.03,
        startup_jitter_seconds=0.0,
        storage_dir=storage_dir,
    )
    scheduler = AudioCleanupScheduler(config)

    cycle_count = 0
    async def mock_cycle():
        nonlocal cycle_count
        cycle_count += 1

    scheduler.execute_cleanup_cycle = mock_cycle
    scheduler.start()

    await asyncio.sleep(0.10)
    await scheduler.stop()

    assert cycle_count >= 2, f"Expected at least 2 cycles, got {cycle_count}"


@pytest.mark.asyncio
async def test_lock_contention_skips_cleanup_cycle(tmp_path):
    """Requirement 15: Lock contention skips a cleanup cycle."""
    storage_dir = str(tmp_path / "contention_skip")
    # Hold the lock externally
    external_lock = AudioCleanupFileLock(storage_dir)
    assert external_lock.acquire() is True

    config = AudioCleanupSchedulerConfig(
        enabled=True,
        interval_seconds=10.0,
        startup_jitter_seconds=0.0,
        storage_dir=storage_dir,
    )
    scheduler = AudioCleanupScheduler(config)

    with patch.object(AudioCleanupService, "cleanup_expired_audio", new_callable=AsyncMock) as mock_cleanup:
        await scheduler.execute_cleanup_cycle()
        assert mock_cleanup.call_count == 0, "Cleanup must NOT be invoked when lock is held!"

    external_lock.release()


@pytest.mark.asyncio
async def test_cleanup_exception_does_not_permanently_stop_subsequent_cycles(tmp_path):
    """Requirement 16: Exception during cleanup does not permanently stop subsequent cycles."""
    storage_dir = str(tmp_path / "recovery_cycle")
    config = AudioCleanupSchedulerConfig(
        enabled=True,
        interval_seconds=0.03,
        startup_jitter_seconds=0.0,
        storage_dir=storage_dir,
    )
    scheduler = AudioCleanupScheduler(config)

    attempts = 0
    async def flaky_cycle():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("Database connection dropped")

    with patch.object(scheduler, "execute_cleanup_cycle", side_effect=flaky_cycle):
        scheduler.start()
        await asyncio.sleep(0.10)
        await scheduler.stop()

    assert attempts >= 2, f"Expected scheduler to retry in next cycle, executed {attempts} times."


@pytest.mark.asyncio
async def test_shutdown_leaves_no_scheduler_task_running(tmp_path):
    """Requirement 17: Shutdown leaves no scheduler task running."""
    storage_dir = str(tmp_path / "shutdown_clean")
    config = AudioCleanupSchedulerConfig(
        enabled=True,
        interval_seconds=100.0,
        startup_jitter_seconds=0.0,
        storage_dir=storage_dir,
    )
    scheduler = AudioCleanupScheduler(config)
    task = scheduler.start()

    assert scheduler.is_running is True
    assert task is not None and not task.done()

    await scheduler.stop()

    assert scheduler.is_running is False
    assert task.done() is True


@pytest.mark.asyncio
async def test_shutdown_during_active_cleanup_safely_releases_resources(tmp_path):
    """Requirement 18: Shutdown during active cleanup safely releases resources."""
    storage_dir = str(tmp_path / "shutdown_active")
    config = AudioCleanupSchedulerConfig(
        enabled=True,
        interval_seconds=10.0,
        startup_jitter_seconds=0.0,
        storage_dir=storage_dir,
    )
    scheduler = AudioCleanupScheduler(config)

    in_cleanup = asyncio.Event()
    finish_cleanup = asyncio.Event()

    async def slow_cleanup():
        lock = AudioCleanupFileLock(storage_dir)
        if lock.acquire():
            try:
                in_cleanup.set()
                await finish_cleanup.wait()
            finally:
                lock.release()

    scheduler.execute_cleanup_cycle = slow_cleanup
    scheduler.start()

    # Wait until cleanup is active
    await in_cleanup.wait()

    # Signal finish and stop concurrently
    finish_cleanup.set()
    await scheduler.stop()

    # Lock must be completely free
    lock_verify = AudioCleanupFileLock(storage_dir)
    assert lock_verify.acquire() is True
    lock_verify.release()


@pytest.mark.asyncio
async def test_scheduler_does_not_run_cleanup_after_shutdown_begins(tmp_path):
    """Requirement 19: Scheduler does not run cleanup after shutdown begins."""
    storage_dir = str(tmp_path / "post_shutdown")
    config = AudioCleanupSchedulerConfig(
        enabled=True,
        interval_seconds=0.02,
        startup_jitter_seconds=0.0,
        storage_dir=storage_dir,
    )
    scheduler = AudioCleanupScheduler(config)
    scheduler.start()
    await scheduler.stop()

    count_after_stop = 0
    scheduler.execute_cleanup_cycle = AsyncMock()

    await asyncio.sleep(0.06)
    assert scheduler.execute_cleanup_cycle.call_count == 0
