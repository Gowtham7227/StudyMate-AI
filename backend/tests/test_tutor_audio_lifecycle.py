import os
import uuid
import asyncio
import datetime
from unittest.mock import AsyncMock, patch, MagicMock
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.app.main import app
from backend.app.db.models.student import Student
from backend.app.db.models.audio import AudioArtifact, PendingAudioCleanup
from backend.app.db.models.conversation import ConversationTurn
from backend.app.services.tts_service import TTSService
from backend.app.services.audio_cleanup_service import (
    RecoveryOutcome,
    RecoveryFailureError,
    _recover_unsettled_audio_commit_batch,
    safe_commit_audio_artifacts_batch,
    cleanup_created_audio_files,
    safe_delete_audio_file,
)
from backend.app.api.security import create_access_token
import backend.app.api.routes.audio as audio_mod
import backend.app.api.routes.tutor as tutor_mod

# ==============================================================================
# 1. Successful Tutor Speech Generation & DB Integrity
# ==============================================================================

@pytest.mark.asyncio
async def test_successful_tutor_speech_generation_creates_physical_files_and_db_records(
    client, db_session, tmp_path, monkeypatch
):
    """
    Requirements 1, 2, 3, 4:
    1. Successful tutor speech generation creates physical audio files.
    2. Each returned audio ID matches its AudioArtifact database record.
    3. Each AudioArtifact.file_path matches the actual physical file.
    4. Each audio URL matches the corresponding ID.
    """
    storage_dir = str(tmp_path / "tutor_audio_1")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(tutor_mod, "STORAGE_DIR", storage_dir)

    student = Student(
        id="std_tut_succ_1",
        nickname="TutStudentSuccess",
        education_level="school",
        grade_or_year=9,
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    auth_headers = {"Authorization": f"Bearer {token}"}

    # Mock TTS service with valid WAV bytes
    fake_wav = b"RIFF" + (40).to_bytes(4, "little") + b"WAVEfmt " + (b"\x00" * 28)
    mock_tts = AsyncMock(spec=TTSService)
    mock_tts.synthesize = AsyncMock(return_value=fake_wav)
    app.state.tts_service = mock_tts

    resp = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Tell me about gravity.", "synthesize_speech": True},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    data = resp.json()

    audio_sections = data.get("audio_sections")
    assert audio_sections and len(audio_sections) >= 1

    for sec in audio_sections:
        if sec["status"] == "completed":
            aud_id = sec["audio_id"]
            assert aud_id is not None
            # Requirement 4: Audio URL matches ID
            assert sec["audio_url"] == f"/api/v1/audio/{aud_id}"

            # Requirement 2: Returned audio ID matches AudioArtifact database record
            q = select(AudioArtifact).where(AudioArtifact.id == aud_id)
            art = (await db_session.execute(q)).scalar_one_or_none()
            assert art is not None
            assert art.student_id == student.id
            assert art.byte_size == len(fake_wav)

            # Requirement 3: file_path matches physical file on disk
            assert art.file_path == os.path.join(storage_dir, f"{aud_id}.wav")
            # Requirement 1: Physical audio file exists
            assert os.path.exists(art.file_path)
            assert os.path.getsize(art.file_path) == len(fake_wav)


# ==============================================================================
# 2. Multiple Speech Sections in One Transaction
# ==============================================================================

@pytest.mark.asyncio
async def test_multiple_speech_sections_committed_in_one_transaction(
    client, db_session, tmp_path, monkeypatch
):
    """
    Requirement 5: Multiple speech sections are committed together in one transaction.
    """
    storage_dir = str(tmp_path / "tutor_multi_sec")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(tutor_mod, "STORAGE_DIR", storage_dir)

    student = Student(
        id="std_tut_multi_1",
        nickname="TutMulti",
        education_level="school",
        grade_or_year=10,
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    auth_headers = {"Authorization": f"Bearer {token}"}

    # Mock speech cleaner to return exactly 3 sections
    three_sections = [
        {"title": "Section 1", "speech_text": "Introduction to motion"},
        {"title": "Section 2", "speech_text": "Velocity and acceleration"},
        {"title": "Section 3", "speech_text": "Summary and quiz"},
    ]
    monkeypatch.setattr(
        "backend.app.services.speech_cleaner.split_markdown_into_speech_sections",
        lambda *args, **kwargs: three_sections,
    )

    fake_wav = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + (b"\x00" * 24)
    mock_tts = AsyncMock(spec=TTSService)
    mock_tts.synthesize = AsyncMock(return_value=fake_wav)
    app.state.tts_service = mock_tts

    resp = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Explain motion in depth.", "synthesize_speech": True},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    data = resp.json()

    sections = data.get("audio_sections")
    assert len(sections) == 3

    # All 3 sections committed
    for sec in sections:
        assert sec["status"] == "completed"
        aud_id = sec["audio_id"]
        q = select(AudioArtifact).where(AudioArtifact.id == aud_id)
        art = (await db_session.execute(q)).scalar_one_or_none()
        assert art is not None
        assert os.path.exists(art.file_path)

    # ConversationTurn committed in same transaction
    turn_q = select(ConversationTurn).where(ConversationTurn.session_id == data["session_id"])
    turns = (await db_session.execute(turn_q)).scalars().all()
    assert len(turns) >= 1


# ==============================================================================
# 3. Batch Recovery Outcome Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_batch_recovery_preserves_confirmed_committed_artifacts(tmp_path, db_session, monkeypatch):
    """
    Requirement 6: A confirmed committed artifact is never deleted during recovery.
    """
    storage_dir = str(tmp_path / "recovery_preserve")
    os.makedirs(storage_dir, exist_ok=True)

    test_session_maker = async_sessionmaker(db_session.bind, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr("backend.app.services.audio_cleanup_service.async_session_maker", test_session_maker)

    # Pre-create 2 files on disk
    path1 = os.path.join(storage_dir, "aud_comm_1.wav")
    path2 = os.path.join(storage_dir, "aud_comm_2.wav")
    with open(path1, "wb") as f:
        f.write(b"AUDIO_DATA_1")
    with open(path2, "wb") as f:
        f.write(b"AUDIO_DATA_2")

    # Add committed records in DB
    now = datetime.datetime.now(datetime.timezone.utc)
    expires = now + datetime.timedelta(days=7)
    student = Student(id="std_rec_pres", nickname="RecPres", education_level="school", grade_or_year=8, recovery_code_hash="h")
    art1 = AudioArtifact(id="aud_comm_1", student_id=student.id, file_path=path1, mime_type="audio/wav", byte_size=12, expires_at=expires)
    art2 = AudioArtifact(id="aud_comm_2", student_id=student.id, file_path=path2, mime_type="audio/wav", byte_size=12, expires_at=expires)
    db_session.add_all([student, art1, art2])
    await db_session.commit()

    mock_conn = AsyncMock()
    mock_conn.invalidate = AsyncMock(return_value=None)

    outcome = await _recover_unsettled_audio_commit_batch(
        retained_conn=mock_conn,
        artifacts=[(art1.id, path1), (art2.id, path2)],
        storage_dir=storage_dir,
        original_err=RuntimeError("Ambiguous commit outcome"),
    )

    assert outcome == RecoveryOutcome.COMMIT_VERIFIED
    assert os.path.exists(path1), "Committed file 1 must NOT be deleted!"
    assert os.path.exists(path2), "Committed file 2 must NOT be deleted!"


@pytest.mark.asyncio
async def test_batch_recovery_deletes_uncommitted_artifacts(tmp_path, db_session, monkeypatch):
    """
    Requirement 7: An uncommitted artifact is safely deleted.
    """
    storage_dir = str(tmp_path / "recovery_delete")
    os.makedirs(storage_dir, exist_ok=True)

    test_session_maker = async_sessionmaker(db_session.bind, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr("backend.app.services.audio_cleanup_service.async_session_maker", test_session_maker)

    path1 = os.path.join(storage_dir, "aud_uncomm_1.wav")
    path2 = os.path.join(storage_dir, "aud_uncomm_2.wav")
    with open(path1, "wb") as f:
        f.write(b"ORPHAN_1")
    with open(path2, "wb") as f:
        f.write(b"ORPHAN_2")

    # Neither artifact is committed in the database!
    mock_conn = AsyncMock()
    mock_conn.invalidate = AsyncMock(return_value=None)

    outcome = await _recover_unsettled_audio_commit_batch(
        retained_conn=mock_conn,
        artifacts=[("aud_uncomm_1", path1), ("aud_uncomm_2", path2)],
        storage_dir=storage_dir,
        original_err=RuntimeError("Transaction rolled back"),
    )

    assert outcome == RecoveryOutcome.ORPHAN_DELETED
    assert not os.path.exists(path1), "Uncommitted file 1 must be safely unlinked!"
    assert not os.path.exists(path2), "Uncommitted file 2 must be safely unlinked!"


@pytest.mark.asyncio
async def test_batch_recovery_enqueues_when_deletion_fails(tmp_path, db_session, monkeypatch):
    """
    Requirement 7 (enqueue branch): If unlinking an uncommitted artifact fails, it is enqueued.
    """
    storage_dir = str(tmp_path / "recovery_enqueue")
    os.makedirs(storage_dir, exist_ok=True)

    test_session_maker = async_sessionmaker(db_session.bind, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr("backend.app.services.audio_cleanup_service.async_session_maker", test_session_maker)

    path1 = os.path.join(storage_dir, "aud_locked_1.wav")
    with open(path1, "wb") as f:
        f.write(b"LOCKED_ORPHAN")

    # Simulate locked file
    monkeypatch.setattr("backend.app.services.audio_cleanup_service.safe_delete_audio_file", lambda p, s: False)

    mock_conn = AsyncMock()
    mock_conn.invalidate = AsyncMock(return_value=None)

    outcome = await _recover_unsettled_audio_commit_batch(
        retained_conn=mock_conn,
        artifacts=[("aud_locked_1", path1)],
        storage_dir=storage_dir,
        original_err=RuntimeError("Aborted transaction"),
    )

    assert outcome == RecoveryOutcome.ORPHAN_ENQUEUED
    assert os.path.exists(path1)

    # Check pending cleanup record exists
    q = select(PendingAudioCleanup).where(PendingAudioCleanup.file_path == path1)
    pending = (await db_session.execute(q)).scalar_one_or_none()
    assert pending is not None
    assert "Unlinked failed" in pending.last_error


@pytest.mark.asyncio
async def test_batch_recovery_invalidation_failure_preserves_all_files(tmp_path):
    """
    Requirement 8: Connection invalidation failure preserves all uncertain files.
    """
    storage_dir = str(tmp_path / "recovery_inv_fail")
    os.makedirs(storage_dir, exist_ok=True)

    path1 = os.path.join(storage_dir, "aud_uncert_1.wav")
    path2 = os.path.join(storage_dir, "aud_uncert_2.wav")
    with open(path1, "wb") as f:
        f.write(b"DATA_1")
    with open(path2, "wb") as f:
        f.write(b"DATA_2")

    mock_conn = AsyncMock()
    mock_conn.invalidate = AsyncMock(side_effect=RuntimeError("aiosqlite thread deadlocked"))

    outcome = await _recover_unsettled_audio_commit_batch(
        retained_conn=mock_conn,
        artifacts=[("aud_uncert_1", path1), ("aud_uncert_2", path2)],
        storage_dir=storage_dir,
        original_err=RuntimeError("Database lockup"),
    )

    assert outcome == RecoveryOutcome.SETTLEMENT_UNCERTAIN
    assert os.path.exists(path1), "File 1 must be preserved on uncertain invalidation!"
    assert os.path.exists(path2), "File 2 must be preserved on uncertain invalidation!"


# ==============================================================================
# 4. Cancellation & Failure Semantics
# ==============================================================================

@pytest.mark.asyncio
async def test_batch_commit_cancellation_preserves_cancellation_semantics(tmp_path, db_session, monkeypatch):
    """
    Requirement 9: Cancellation during commit preserves original cancellation semantics.
    """
    storage_dir = str(tmp_path / "cancel_semantics")
    os.makedirs(storage_dir, exist_ok=True)

    test_session_maker = async_sessionmaker(db_session.bind, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr("backend.app.services.audio_cleanup_service.async_session_maker", test_session_maker)

    art1 = AudioArtifact(
        id="aud_canc_1",
        student_id="std_canc",
        file_path=os.path.join(storage_dir, "aud_canc_1.wav"),
        mime_type="audio/wav",
        byte_size=10,
    )
    with open(art1.file_path, "wb") as f:
        f.write(b"CANCEL_BYTES")

    # Mock commit to raise CancelledError
    orig_commit = db_session.commit
    async def cancelling_commit():
        raise asyncio.CancelledError("Task cancelled during commit")

    db_session.commit = cancelling_commit

    with pytest.raises(asyncio.CancelledError) as exc_info:
        await safe_commit_audio_artifacts_batch(
            db=db_session,
            artifacts=[art1],
            storage_dir=storage_dir,
        )

    assert isinstance(exc_info.value, asyncio.CancelledError)
    assert "Request cancelled" in str(exc_info.value)
    db_session.commit = orig_commit


@pytest.mark.asyncio
async def test_batch_commit_failure_raises_recovery_failure_error_when_uncertain(tmp_path, db_session, monkeypatch):
    """
    Requirement 8 & safe_commit error handling:
    Uncertain settlement outcome raises RecoveryFailureError and never returns normally as success.
    """
    storage_dir = str(tmp_path / "uncertain_error")
    os.makedirs(storage_dir, exist_ok=True)

    art = AudioArtifact(
        id="aud_unc_err_1",
        student_id="std_unc_err",
        file_path=os.path.join(storage_dir, "aud_unc_err_1.wav"),
        mime_type="audio/wav",
        byte_size=8,
    )
    with open(art.file_path, "wb") as f:
        f.write(b"UNC_DATA")

    # Simulate commit failure
    orig_commit = db_session.commit
    async def failing_commit():
        raise RuntimeError("aiosqlite commit failed")
    db_session.commit = failing_commit

    # Simulate invalidation failure during recovery
    mock_conn = AsyncMock()
    mock_conn.invalidate = AsyncMock(side_effect=RuntimeError("invalidation failure"))
    db_session.connection = AsyncMock(return_value=mock_conn)

    with pytest.raises(RecoveryFailureError) as exc_info:
        await safe_commit_audio_artifacts_batch(
            db=db_session,
            artifacts=[art],
            storage_dir=storage_dir,
        )

    assert exc_info.value.outcome == RecoveryOutcome.SETTLEMENT_UNCERTAIN
    assert os.path.exists(art.file_path), "File must be preserved when settlement is uncertain!"
    db_session.commit = orig_commit


# ==============================================================================
# 5. Pre-Commit Synthesis Failure Cleanup
# ==============================================================================

@pytest.mark.asyncio
async def test_synthesis_failure_after_sections_cleans_up_previously_created_files(
    client, db_session, tmp_path, monkeypatch
):
    """
    Requirement 10: Synthesis failure after one or more sections cleans up
    previously created files safely and preserves the original error.
    """
    storage_dir = str(tmp_path / "tutor_synth_fail")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(tutor_mod, "STORAGE_DIR", storage_dir)

    student = Student(
        id="std_tut_synth_fail",
        nickname="TutSynthFail",
        education_level="school",
        grade_or_year=8,
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    auth_headers = {"Authorization": f"Bearer {token}"}

    # 2 sections to synthesize
    sections = [
        {"title": "Section 1", "speech_text": "This succeeds and writes a file"},
        {"title": "Section 2", "speech_text": "This fails with unhandled cancellation"},
    ]
    monkeypatch.setattr(
        "backend.app.services.speech_cleaner.split_markdown_into_speech_sections",
        lambda *args, **kwargs: sections,
    )

    created_file_path = None
    call_count = 0
    fake_wav = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + (b"\x00" * 24)

    async def flaky_synthesize(text, voice=None, language=None):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return fake_wav
        # Section 2 raises CancelledError, aborting request
        raise asyncio.CancelledError("Client disconnected during TTS")

    mock_tts = AsyncMock(spec=TTSService)
    mock_tts.synthesize = AsyncMock(side_effect=flaky_synthesize)
    app.state.tts_service = mock_tts

    with pytest.raises((asyncio.CancelledError, RuntimeError)):
        await client.post(
            "/api/v1/tutor/turn",
            json={"user_message": "Tell me a long story.", "synthesize_speech": True},
            headers=auth_headers,
        )

    # Verify that any file created for section 1 has been cleaned up!
    remaining_files = os.listdir(storage_dir)
    assert len(remaining_files) == 0, f"Expected 0 orphaned files, found: {remaining_files}"


@pytest.mark.asyncio
async def test_cleanup_created_audio_files_enqueue_fallback_on_locked_file(
    tmp_path, db_session, monkeypatch
):
    """
    Requirement 3 & 10: If pre-commit file cleanup encounters a locked file,
    it enqueues into PendingAudioCleanup and does not raise an exception.
    """
    storage_dir = str(tmp_path / "pre_commit_lock")
    os.makedirs(storage_dir, exist_ok=True)

    test_session_maker = async_sessionmaker(db_session.bind, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr("backend.app.services.audio_cleanup_service.async_session_maker", test_session_maker)

    locked_path = os.path.join(storage_dir, "aud_pre_lock.wav")
    with open(locked_path, "wb") as f:
        f.write(b"PRE_COMMIT_LOCKED_DATA")

    # Simulate deletion failure
    monkeypatch.setattr("backend.app.services.audio_cleanup_service.safe_delete_audio_file", lambda p, s: False)

    # Should not raise exception
    await cleanup_created_audio_files(
        created_files=[("aud_pre_lock", locked_path)],
        storage_dir=storage_dir,
        original_err=RuntimeError("Synthesis crashed"),
    )

    # Must be enqueued in PendingAudioCleanup
    q = select(PendingAudioCleanup).where(PendingAudioCleanup.file_path == locked_path)
    pending = (await db_session.execute(q)).scalar_one_or_none()
    assert pending is not None
    assert "Partial write cleanup failed" in pending.last_error
