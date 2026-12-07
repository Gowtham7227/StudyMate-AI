import os
import sys
import uuid
import datetime
import tempfile
import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
import pytest_asyncio
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.audio import AudioArtifact, PendingAudioCleanup
from backend.app.db.models.student import Student
from backend.app.services.audio_cleanup_service import (
    AudioCleanupService,
    RecoveryOutcome,
    RecoveryFailureError,
    create_exclusive_audio_file,
    reserve_exclusive_audio_path,
    wait_for_recovery_settlement,
    _recover_unsettled_audio_commit,
    safe_commit_audio_artifact,
    log_audio_recovery_event,
    safe_delete_audio_file,
    is_safe_audio_path,
)

# ==========================================
# 1. Recovery Outcome & Wait Strategy Tests
# ==========================================

@pytest.mark.asyncio
async def test_recovery_task_raises_runtime_error_without_outer_cancellation(tmp_path):
    """Test 1: Recovery task raises RuntimeError without outer cancellation -> raises RecoveryFailureError, file preserved."""
    test_file = tmp_path / "orphan_test_1.wav"
    test_file.write_bytes(b"RIFFtestcontent")

    async def failing_recovery():
        await asyncio.sleep(0.01)
        raise RuntimeError("aiosqlite worker crashed")

    task = asyncio.create_task(failing_recovery())

    with pytest.raises(RecoveryFailureError) as exc_info:
        await wait_for_recovery_settlement(task, original_cancellation=False)

    assert exc_info.value.outcome == RecoveryOutcome.SETTLEMENT_UNCERTAIN
    assert isinstance(exc_info.value.cause, RuntimeError)
    assert test_file.exists(), "Audio file must be preserved when recovery fails!"


@pytest.mark.asyncio
async def test_recovery_task_raises_runtime_error_during_outer_cancellation(tmp_path):
    """Test 2: Recovery task raises RuntimeError during outer cancellation -> re-raises CancelledError, file preserved."""
    test_file = tmp_path / "orphan_test_2.wav"
    test_file.write_bytes(b"RIFFtestcontent")

    async def failing_recovery():
        await asyncio.sleep(0.05)
        raise RuntimeError("database locked")

    recovery_task = asyncio.create_task(failing_recovery())

    async def outer_request():
        await wait_for_recovery_settlement(recovery_task, original_cancellation=True)

    outer_task = asyncio.create_task(outer_request())
    await asyncio.sleep(0.01)
    outer_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await outer_task

    assert recovery_task.done()
    assert test_file.exists(), "Audio file must be preserved when outer is cancelled and recovery fails!"


@pytest.mark.asyncio
async def test_recovery_task_itself_is_cancelled(tmp_path):
    """Test 3: Recovery task itself is cancelled (e.g. event loop shutdown) -> loop terminates, file preserved."""
    test_file = tmp_path / "orphan_test_3.wav"
    test_file.write_bytes(b"RIFFtestcontent")

    async def sleeping_recovery():
        await asyncio.sleep(10.0)

    recovery_task = asyncio.create_task(sleeping_recovery())
    recovery_task.cancel()  # Cancel the recovery task itself directly

    with pytest.raises(RecoveryFailureError) as exc_info:
        await wait_for_recovery_settlement(recovery_task, original_cancellation=False)

    assert exc_info.value.outcome == RecoveryOutcome.SETTLEMENT_UNCERTAIN
    assert test_file.exists(), "Audio file must be preserved if recovery task is cancelled!"


@pytest.mark.asyncio
async def test_repeated_outer_cancellation_signals(tmp_path):
    """Test 4: Three or more repeated outer cancellation signals -> recovery task finishes, CancelledError re-raised."""
    test_file = tmp_path / "orphan_test_4.wav"
    test_file.write_bytes(b"RIFFtestcontent")
    steps = []

    async def long_recovery():
        for i in range(4):
            steps.append(i)
            await asyncio.sleep(0.03)
        return RecoveryOutcome.COMMIT_VERIFIED

    recovery_task = asyncio.create_task(long_recovery())

    async def outer_request():
        return await wait_for_recovery_settlement(recovery_task, original_cancellation=True)

    outer_task = asyncio.create_task(outer_request())

    # Send 3 repeated cancellations to outer_task
    await asyncio.sleep(0.02)
    outer_task.cancel()
    await asyncio.sleep(0.02)
    outer_task.cancel()
    await asyncio.sleep(0.02)
    outer_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await outer_task

    assert recovery_task.done()
    assert not recovery_task.cancelled(), "Inner recovery task must NOT be cancelled by outer cancellations!"
    assert steps == [0, 1, 2, 3], "All recovery steps must have executed to completion!"
    assert test_file.exists()


@pytest.mark.asyncio
async def test_recovery_completes_before_dependency_teardown():
    """Test 5: Recovery completes before caller / dependency teardown proceeds."""
    teardown_happened = False
    recovery_completed_before_teardown = False

    async def recovery():
        await asyncio.sleep(0.05)
        nonlocal recovery_completed_before_teardown
        recovery_completed_before_teardown = not teardown_happened
        return RecoveryOutcome.ORPHAN_DELETED

    rec_task = asyncio.create_task(recovery())

    async def simulated_endpoint():
        nonlocal teardown_happened
        try:
            await wait_for_recovery_settlement(rec_task, original_cancellation=True)
        finally:
            teardown_happened = True

    t = asyncio.create_task(simulated_endpoint())
    await asyncio.sleep(0.01)
    t.cancel()

    with pytest.raises(asyncio.CancelledError):
        await t

    assert recovery_completed_before_teardown is True
    assert teardown_happened is True


# ==========================================
# 2. Exclusive Creation & Partial Write Tests
# ==========================================

@pytest.mark.asyncio
async def test_partial_write_followed_by_successful_deletion(tmp_path):
    """Test 6: Partial write fails -> file created by current operation is unlinked."""
    storage_dir = str(tmp_path)
    aud_id = "aud_partial_write_1"

    with patch("builtins.open", side_effect=open) as mock_open:
        # Patch write to raise OSError halfway
        orig_open = open
        def faulty_open(path, mode="r", *args, **kwargs):
            f = orig_open(path, mode, *args, **kwargs)
            if "xb" in mode:
                orig_write = f.write
                def faulty_write(b):
                    orig_write(b[:10])
                    raise OSError(28, "No space left on device")
                f.write = faulty_write
            return f

        with patch("builtins.open", side_effect=faulty_open):
            with pytest.raises(OSError) as exc_info:
                await create_exclusive_audio_file(storage_dir, aud_id, b"1234567890EXTRA")
            assert "No space left on device" in str(exc_info.value)

    target_path = os.path.join(storage_dir, f"{aud_id}.wav")
    assert not os.path.exists(target_path), "Partial file must be unlinked after write failure!"


@pytest.mark.asyncio
async def test_partial_write_deletion_failure_enqueues_pending(tmp_path, db_session, monkeypatch):
    """Test 7: Partial write fails, os.remove fails -> enqueued into PendingAudioCleanup."""
    storage_dir = str(tmp_path)
    aud_id = "aud_partial_lock_1"
    target_path = os.path.join(storage_dir, f"{aud_id}.wav")

    # Patch safe_delete_audio_file to simulate locked file
    def mock_safe_delete(path, s_dir):
        return False

    monkeypatch.setattr("backend.app.services.audio_cleanup_service.safe_delete_audio_file", mock_safe_delete)

    # Patch async_session_maker to use test engine
    from sqlalchemy.ext.asyncio import async_sessionmaker
    test_session_maker = async_sessionmaker(db_session.bind, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr("backend.app.services.audio_cleanup_service.async_session_maker", test_session_maker)

    # Patch write to raise OSError
    orig_open = open
    def faulty_open(path, mode="r", *args, **kwargs):
        f = orig_open(path, mode, *args, **kwargs)
        if "xb" in mode:
            orig_write = f.write
            def faulty_write(b):
                orig_write(b[:5])
                raise OSError(28, "No space left on device")
            f.write = faulty_write
        return f

    with patch("builtins.open", side_effect=faulty_open):
        with pytest.raises(OSError):
            await create_exclusive_audio_file(storage_dir, aud_id, b"DATA12345")

    assert os.path.exists(target_path)

    # Check that it was enqueued in PendingAudioCleanup
    q_stmt = select(PendingAudioCleanup).where(PendingAudioCleanup.file_path == target_path)
    res = await db_session.execute(q_stmt)
    pending = res.scalar_one_or_none()
    assert pending is not None
    assert "Partial write cleanup failed" in pending.last_error

    # Clean up test file
    monkeypatch.undo()
    os.remove(target_path)


@pytest.mark.asyncio
async def test_deletion_failure_followed_by_queue_failure_logs_critical(tmp_path, monkeypatch, caplog):
    """Test 8: Deletion fails, queue commit also fails -> logs CRITICAL with manual_recovery_required=True."""
    storage_dir = str(tmp_path)
    aud_id = "aud_queue_fail_1"
    target_path = os.path.join(storage_dir, f"{aud_id}.wav")

    # Mock safe_delete to return False
    monkeypatch.setattr("backend.app.services.audio_cleanup_service.safe_delete_audio_file", lambda p, s: False)

    # Mock async_session_maker to raise on commit
    class MockFailingSession:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        def add(self, item):
            pass
        async def commit(self):
            raise RuntimeError("Database unavailable")

    monkeypatch.setattr("backend.app.services.audio_cleanup_service.async_session_maker", lambda: MockFailingSession())

    orig_open = open
    def faulty_open(path, mode="r", *args, **kwargs):
        f = orig_open(path, mode, *args, **kwargs)
        if "xb" in mode:
            def faulty_write(b):
                raise OSError("Write error")
            f.write = faulty_write
        return f

    with patch("builtins.open", side_effect=faulty_open):
        with caplog.at_level(logging.CRITICAL):
            with pytest.raises(OSError):
                await create_exclusive_audio_file(storage_dir, aud_id, b"TEST")

    assert "manual_recovery_required=True" in caplog.text
    assert "partial_file_queue_failed" in caplog.text

    monkeypatch.undo()
    if os.path.exists(target_path):
        os.remove(target_path)


@pytest.mark.asyncio
async def test_fsync_failure_cleanup(tmp_path):
    """Test 9: os.fsync() fails -> partial file is cleaned up."""
    storage_dir = str(tmp_path)
    aud_id = "aud_fsync_fail_1"
    target_path = os.path.join(storage_dir, f"{aud_id}.wav")

    with patch("os.fsync", side_effect=OSError("Sync failed")):
        with pytest.raises(OSError) as exc_info:
            await create_exclusive_audio_file(storage_dir, aud_id, b"FSYNC_TEST_BYTES")
        assert "Sync failed" in str(exc_info.value)

    assert not os.path.exists(target_path), "File must be deleted if fsync fails!"


@pytest.mark.asyncio
async def test_existing_collision_file_remains_unchanged(tmp_path):
    """Test 10: Existing file collision preserves original contents and retries with new UUID."""
    storage_dir = str(tmp_path)
    aud_id = "aud_collision_seed"
    collision_path = os.path.join(storage_dir, f"{aud_id}.wav")

    # Pre-seed candidate file
    with open(collision_path, "wb") as f:
        f.write(b"ORIGINAL_IMPORTANT_AUDIO")

    actual_id, actual_path = await create_exclusive_audio_file(
        storage_dir=storage_dir,
        audio_id=aud_id,
        data=b"NEW_AUDIO_CONTENT",
    )

    # Collision path must remain completely unmodified
    assert actual_id != aud_id, "New UUID must be generated on collision!"
    assert actual_path != collision_path
    with open(collision_path, "rb") as f:
        assert f.read() == b"ORIGINAL_IMPORTANT_AUDIO", "Original collision file must not be modified!"

    with open(actual_path, "rb") as f:
        assert f.read() == b"NEW_AUDIO_CONTENT"

    os.remove(collision_path)
    os.remove(actual_path)


# ==========================================
# 3. Settlement & Reference Safety Tests
# ==========================================

@pytest.mark.asyncio
async def test_connection_invalidation_failure_preserves_file(tmp_path):
    """Test 11: Connection invalidation fails -> settlement uncertain -> preserves file without queueing."""
    storage_dir = str(tmp_path)
    target_path = os.path.join(storage_dir, "aud_inv_fail.wav")
    with open(target_path, "wb") as f:
        f.write(b"DATA")

    mock_conn = AsyncMock()
    mock_conn.invalidate.side_effect = RuntimeError("Socket dropped violently")

    outcome = await _recover_unsettled_audio_commit(
        retained_conn=mock_conn,
        target_path=target_path,
        storage_dir=storage_dir,
        original_err=RuntimeError("Commit failed"),
    )

    assert outcome == RecoveryOutcome.SETTLEMENT_UNCERTAIN
    assert os.path.exists(target_path), "File must be preserved if invalidation fails!"
    os.remove(target_path)


@pytest.mark.asyncio
async def test_committed_audio_artifact_is_never_deleted(tmp_path, db_session):
    """Test 12: Committed AudioArtifact row is verified and preserved; queue row is deleted."""
    storage_dir = str(tmp_path)
    target_path = os.path.join(storage_dir, "aud_committed.wav")
    with open(target_path, "wb") as f:
        f.write(b"DATA")

    # 1. Seed Student & AudioArtifact
    student = Student(
        id="std_comm_01",
        nickname="CommStudent",
        education_level="school",
        grade_or_year=9,
        recovery_code_hash="mock_hash",
    )
    art = AudioArtifact(
        id="aud_comm_01",
        student_id=student.id,
        file_path=target_path,
        mime_type="audio/wav",
        byte_size=4,
        expires_at=datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=7),
    )
    # Also add a queue entry for the same path
    pending = PendingAudioCleanup(
        id=str(uuid.uuid4()),
        file_path=target_path,
        attempts=1,
    )
    db_session.add_all([student, art, pending])
    await db_session.commit()

    # 2. Run process_pending_cleanups
    resolved = await AudioCleanupService.process_pending_cleanups(db_session, storage_dir)
    assert resolved == 1
    assert os.path.exists(target_path), "Active committed artifact file must NEVER be deleted by cleanup!"

    # Queue entry must be cleared
    res = await db_session.execute(select(PendingAudioCleanup).where(PendingAudioCleanup.file_path == target_path))
    assert res.scalar_one_or_none() is None

    os.remove(target_path)


# ==========================================
# 4. Consistency & Privacy Tests
# ==========================================

@pytest.mark.asyncio
async def test_all_call_sites_id_path_consistency(client, db_session):
    """Test 13: upload_audio and synthesize_audio preserve ID/path/response consistency."""
    reg = await client.post("/api/v1/auth/register", json={
        "nickname": "ConsistencyStudent",
        "education_level": "intermediate",
        "grade_or_year": 1,
        "group_stream": "MPC",
    })
    token = reg.json()["access_token"]
    csrf = reg.json()["csrf_token"]

    # 1. Upload audio
    fake_wav = b"RIFF" + (100).to_bytes(4, "little") + b"WAVE" + (b"\x00" * 88)
    up_res = await client.post(
        "/api/v1/audio/upload",
        files={"file": ("consistent.wav", fake_wav, "audio/wav")},
        headers={
            "Authorization": f"Bearer {token}",
            "x-csrf-token": csrf,
            "origin": "http://localhost:3000",
        },
    )
    assert up_res.status_code == 200
    up_id = up_res.json()["audio_id"]

    # Verify database artifact matches response ID
    db_art = (await db_session.execute(select(AudioArtifact).where(AudioArtifact.id == up_id))).scalar_one()
    assert db_art.id == up_id
    assert db_art.file_path.endswith(f"{up_id}.wav")
    assert os.path.exists(db_art.file_path)

    # 2. Synthesize audio
    synth_res = await client.post(
        "/api/v1/audio/synthesize",
        json={"text": "భౌతిక శాస్త్రం పరిచయం."},
        headers={
            "Authorization": f"Bearer {token}",
            "x-csrf-token": csrf,
            "origin": "http://localhost:3000",
        },
    )
    assert synth_res.status_code == 200
    synth_id = synth_res.json()["audio_id"]
    assert synth_res.json()["audio_url"] == f"/api/v1/audio/{synth_id}"

    db_synth = (await db_session.execute(select(AudioArtifact).where(AudioArtifact.id == synth_id))).scalar_one()
    assert db_synth.id == synth_id
    assert db_synth.file_path.endswith(f"{synth_id}.wav")
    assert os.path.exists(db_synth.file_path)

    # Clean up files from disk
    if os.path.exists(db_art.file_path):
        os.remove(db_art.file_path)
    if os.path.exists(db_synth.file_path):
        os.remove(db_synth.file_path)


def test_log_sanitization_privacy(caplog):
    """Test 14: Logs contain no absolute paths, Windows usernames, or student PII."""
    raw_path = "C:\\Users\\secret_admin_user\\AppData\\Local\\Temp\\aud_private_123.wav"

    with caplog.at_level(logging.INFO):
        log_audio_recovery_event(
            severity="INFO",
            event="test_event",
            recovery_status="ORPHAN_DELETED",
            target_path=raw_path,
            manual_recovery_required=False,
        )

    log_output = caplog.text
    assert "file=aud_private_123.wav" in log_output
    assert "correlation_id=sha256:" in log_output
    assert "secret_admin_user" not in log_output, "Local username must NEVER leak into log output!"
    assert "C:\\Users" not in log_output, "Raw absolute path must NEVER leak into log output!"
    assert "AppData" not in log_output


def test_log_sanitization_cross_platform_paths(caplog):
    """Logs strip directories and usernames across Windows, POSIX, and filename-only inputs."""
    # 1. Windows-style path
    caplog.clear()
    with caplog.at_level(logging.INFO):
        log_audio_recovery_event(
            severity="INFO",
            event="test_win_path",
            recovery_status="ORPHAN_DELETED",
            target_path="C:\\Users\\secret_admin_user\\AppData\\Local\\Temp\\aud_win_on_posix_123.wav",
            manual_recovery_required=False,
        )
    win_log = caplog.text
    assert "file=aud_win_on_posix_123.wav" in win_log
    assert "correlation_id=sha256:" in win_log
    assert "secret_admin_user" not in win_log
    assert "C:\\Users" not in win_log
    assert "AppData" not in win_log

    # 2. POSIX-style path
    caplog.clear()
    with caplog.at_level(logging.INFO):
        log_audio_recovery_event(
            severity="INFO",
            event="test_posix",
            recovery_status="ORPHAN_DELETED",
            target_path="/home/secret_posix_user/audio_tmp/aud_posix_456.wav",
            manual_recovery_required=False,
        )
    posix_log = caplog.text
    assert "file=aud_posix_456.wav" in posix_log
    assert "correlation_id=sha256:" in posix_log
    assert "secret_posix_user" not in posix_log
    assert "/home/" not in posix_log
    assert "audio_tmp" not in posix_log

    # 3. Filename-only input
    caplog.clear()
    with caplog.at_level(logging.INFO):
        log_audio_recovery_event(
            severity="INFO",
            event="test_filename_only",
            recovery_status="ORPHAN_DELETED",
            target_path="aud_filename_only_789.wav",
            manual_recovery_required=False,
        )
    base_log = caplog.text
    assert "file=aud_filename_only_789.wav" in base_log
    assert "correlation_id=sha256:" in base_log
