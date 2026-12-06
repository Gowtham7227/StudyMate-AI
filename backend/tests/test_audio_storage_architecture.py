"""
Phase 6.5C — Step 5: Shared Audio Storage Architecture & Lifecycle Tests.

Verifies:
1. Local storage put (bytes & streamed), get, open_stream, exists, get_metadata, delete, put_exclusive.
2. Atomic upload publication (staging-before-publish, mid-stream failure leaves no partial object).
3. Path traversal rejection & symlink containment on storage provider and HTTP routes.
4. Missing object behavior on provider, HTTP routes, and expired retention cleanup.
5. Concurrent reads and streaming playback.
6. Concurrent cleanup, retryable deletion errors -> PendingAudioCleanup, and active artifact preservation.
7. Partial/staging upload protection (_staging, *.part, *.tmp blocked from serving).
8. Database metadata consistency with opaque object keys and multi-instance shared mock provider.
9. Legacy local path & existing audio ID backwards compatibility, and zero path/credential leakage.
10. Object storage readiness configuration validation & fail-closed behavior when S3 SDK is absent.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import os
import sys
import uuid
from collections.abc import AsyncIterator
from typing import Dict, Optional, Tuple
from unittest.mock import AsyncMock

import httpx
import pytest
from sqlalchemy import select

import backend.app.api.routes.audio as audio_mod
import backend.app.api.routes.auth as auth_mod
import backend.app.api.routes.tutor as tutor_mod
from backend.app.api.security import create_access_token, get_db
from backend.app.config import validate_config
from backend.app.db.models.audio import AudioArtifact, PendingAudioCleanup
from backend.app.db.models.curriculum import CurriculumSource, Subject, Topic
from backend.app.db.models.quiz import Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.main import app, create_app
from backend.app.services.audio_cleanup_service import AudioCleanupService
from backend.app.services.audio_storage import (
    AudioStorageProvider,
    LocalAudioStorageProvider,
    StorageAccessDeniedError,
    StorageConfigurationError,
    StorageKeyExistsError,
    StorageNotFoundError,
    StorageOperationFailedError,
    StoredObjectData,
    StoredObjectMetadata,
    generate_object_key,
    get_audio_storage_provider,
    get_missing_s3_sdk_packages,
    validate_object_key,
)


# ============================================================================
# Shared Test-Only In-Memory Storage Provider (Simulates Cross-Instance Bucket)
# ============================================================================

class SharedTestObjectStorageProvider(AudioStorageProvider):
    """
    In-memory shared storage test implementation simulating a bucket accessible
    from multiple FastAPI instances. Uses only opaque object keys.
    """

    def __init__(self, *, fail_next_delete_for: Optional[set[str]] = None):
        self._objects: Dict[str, Tuple[bytes, StoredObjectMetadata]] = {}
        self._lock = asyncio.Lock()
        self.fail_delete_keys: set[str] = fail_next_delete_for or set()

    @property
    def provider_name(self) -> str:
        return "shared_test_object_store"

    @property
    def is_distributed(self) -> bool:
        return True

    @property
    def uses_opaque_db_keys(self) -> bool:
        return True

    async def put(
        self,
        object_key: str,
        data: bytes | AsyncIterator[bytes],
        *,
        content_type: str = "application/octet-stream",
        overwrite: bool = False,
        metadata: Optional[Dict[str, str]] = None,
        media_kind: str = "audio",
    ) -> StoredObjectMetadata:
        clean_key = validate_object_key(object_key)
        if isinstance(data, (bytes, bytearray)):
            raw = bytes(data)
        else:
            buf = bytearray()
            async for chunk in data:
                if chunk:
                    buf.extend(chunk)
            raw = bytes(buf)

        if not raw:
            raise StorageOperationFailedError("Empty payload rejected.")

        async with self._lock:
            if not overwrite and clean_key in self._objects:
                raise StorageKeyExistsError(f"Key '{clean_key}' already exists.")
            meta = StoredObjectMetadata(
                object_key=clean_key,
                byte_size=len(raw),
                content_type=content_type,
                etag=hashlib.sha256(raw).hexdigest(),
                last_modified=datetime.datetime.now(datetime.timezone.utc),
                provider_name=self.provider_name,
                media_kind=media_kind,
            )
            self._objects[clean_key] = (raw, meta)
            return meta

    async def put_exclusive(
        self,
        artifact_id: str,
        data: bytes | AsyncIterator[bytes],
        *,
        extension: str = ".wav",
        content_type: str = "audio/wav",
        media_kind: str = "audio",
        student_scope: Optional[str] = None,
        structured: bool = False,
        max_retries: int = 3,
    ) -> Tuple[str, str, StoredObjectMetadata]:
        raw = bytes(data) if isinstance(data, (bytes, bytearray)) else b"".join([c async for c in data if c])
        for attempt in range(max_retries):
            cid = f"aud_{uuid.uuid4().hex[:12]}" if attempt > 0 else artifact_id
            key = generate_object_key(
                cid,
                extension=extension,
                media_kind=media_kind,
                student_scope=student_scope,
                structured=structured,
            )
            try:
                meta = await self.put(key, raw, content_type=content_type, overwrite=False, media_kind=media_kind)
                return cid, key, meta
            except StorageKeyExistsError:
                continue
        raise StorageOperationFailedError("Exhausted key collision retries.")

    async def get(self, object_key: str) -> StoredObjectData:
        clean_key = validate_object_key(object_key)
        async with self._lock:
            entry = self._objects.get(clean_key)
        if entry is None:
            raise StorageNotFoundError(f"Object '{clean_key}' not found.")
        return StoredObjectData(object_key=clean_key, data=entry[0], metadata=entry[1])

    async def open_stream(
        self,
        object_key: str,
        *,
        chunk_size: int = 65536,
    ) -> Tuple[StoredObjectMetadata, AsyncIterator[bytes]]:
        obj = await self.get(object_key)

        async def _iter() -> AsyncIterator[bytes]:
            step = max(4, int(chunk_size))
            for idx in range(0, len(obj.data), step):
                yield obj.data[idx : idx + step]

        return obj.metadata, _iter()

    async def exists(self, object_key: str) -> bool:
        try:
            clean_key = validate_object_key(object_key)
        except StorageAccessDeniedError:
            return False
        async with self._lock:
            return clean_key in self._objects

    async def delete(self, object_key: str) -> bool:
        clean_key = validate_object_key(object_key)
        async with self._lock:
            if clean_key in self.fail_delete_keys:
                raise StorageOperationFailedError(f"Simulated transient delete lock for '{clean_key}'.")
            return self._objects.pop(clean_key, None) is not None

    async def get_metadata(self, object_key: str) -> StoredObjectMetadata:
        clean_key = validate_object_key(object_key)
        async with self._lock:
            entry = self._objects.get(clean_key)
        if entry is None:
            raise StorageNotFoundError(f"Object '{clean_key}' not found.")
        return entry[1]

    def db_reference_for_key(self, object_key: str) -> str:
        return validate_object_key(object_key)

    def key_from_db_reference(self, db_ref: str) -> str:
        return validate_object_key(db_ref)


def _make_fake_wav(payload_len: int = 128) -> bytes:
    return b"RIFF" + (payload_len + 36).to_bytes(4, "little") + b"WAVEfmt " + (b"\x00" * (payload_len + 24))


# ============================================================================
# 1 & 2. Local Put/Get/Delete + Atomic Publication & Partial Failure Cleanup
# ============================================================================


@pytest.mark.asyncio
async def test_local_storage_put_get_stream_metadata_delete_and_exclusive_collision(tmp_path):
    provider = LocalAudioStorageProvider(str(tmp_path / "audio_root"), opaque_db_keys=True)
    key = generate_object_key("aud_unit_01", extension=".wav", media_kind="audio", student_scope="std_1", structured=True)
    assert key == "audio/std_1/aud_unit_01.wav"

    payload = _make_fake_wav(2048)
    meta = await provider.put(key, payload, content_type="audio/wav", overwrite=False)
    assert meta.object_key == key
    assert meta.byte_size == len(payload)
    assert meta.content_type == "audio/wav"
    assert await provider.exists(key) is True

    head = await provider.get_metadata(key)
    assert head.byte_size == len(payload)

    got = await provider.get(key)
    assert got.data == payload

    stream_meta, stream_iter = await provider.open_stream(key, chunk_size=1024)
    assert stream_meta.byte_size == len(payload)
    chunks = [chunk async for chunk in stream_iter]
    assert len(chunks) >= 2
    assert b"".join(chunks) == payload

    # Collision check with overwrite=False preserves original bytes
    with pytest.raises(StorageKeyExistsError):
        await provider.put(key, b"OVERWRITE_ATTEMPT", overwrite=False)
    assert (await provider.get(key)).data == payload

    # put_exclusive retries cleanly on collision without touching pre-existing key
    new_id, new_key, _ = await provider.put_exclusive(
        "aud_unit_01",
        b"NEW_EXCLUSIVE_BYTES",
        extension=".wav",
        student_scope="std_1",
        structured=True,
    )
    assert new_id != "aud_unit_01"
    assert new_key != key
    assert (await provider.get(key)).data == payload
    assert (await provider.get(new_key)).data == b"NEW_EXCLUSIVE_BYTES"

    assert await provider.delete(key) is True
    assert await provider.exists(key) is False
    assert await provider.delete(key) is False


@pytest.mark.asyncio
async def test_atomic_publication_leaves_no_partial_object_on_stream_failure(tmp_path):
    provider = LocalAudioStorageProvider(str(tmp_path / "atomic_root"), opaque_db_keys=True)
    target_key = "audio/std_atomic/aud_stream_abort.wav"

    async def _failing_stream() -> AsyncIterator[bytes]:
        yield b"RIFF1234WAVE"
        await asyncio.sleep(0.01)
        raise RuntimeError("Simulated mid-upload client disconnect")

    with pytest.raises(RuntimeError, match="mid-upload client disconnect"):
        await provider.put(target_key, _failing_stream(), content_type="audio/wav")

    # Partial upload must NEVER be published or visible at target_key or inside _staging
    assert await provider.exists(target_key) is False
    with pytest.raises(StorageNotFoundError):
        await provider.get(target_key)
    if os.path.isdir(provider.staging_dir):
        assert os.listdir(provider.staging_dir) == []


# ============================================================================
# 3 & 7. Path Traversal Rejection & Staging/Partial Artifact Serving Protection
# ============================================================================


@pytest.mark.asyncio
async def test_path_traversal_symlink_escape_and_staging_access_blocked(tmp_path):
    storage_root = tmp_path / "safe_store"
    outside_secret = tmp_path / "outside_secret.wav"
    outside_secret.write_bytes(b"TOP_SECRET_DATA")
    provider = LocalAudioStorageProvider(str(storage_root), opaque_db_keys=True)

    malicious_keys = [
        "../outside_secret.wav",
        "audio/../../outside_secret.wav",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "file:///etc/passwd",
        "aud\x00evil.wav",
        "CON.wav",
        "_staging/stage_123.wav",
        "partial_upload.part",
        "temp_write.tmp",
        "tmp_synthesis/tts_slot_00.lock",
        str(outside_secret),
    ]
    for bad in malicious_keys:
        with pytest.raises(StorageAccessDeniedError):
            provider.key_from_db_reference(bad)
        assert await provider.exists(bad) is False
        with pytest.raises(StorageAccessDeniedError):
            await provider.get(bad)

    # Staging files actually existing on disk cannot be served via exists/get/open_stream
    stage_path = provider.allocate_staging_path(extension=".wav")
    with open(stage_path, "wb") as f:
        f.write(b"PARTIAL_UNPUBLISHED_AUDIO")
    rel_stage = os.path.relpath(stage_path, provider.root_dir).replace("\\", "/")
    assert await provider.exists(rel_stage) is False
    with pytest.raises(StorageAccessDeniedError):
        await provider.open_stream(rel_stage)
    provider._safe_unlink_staging(stage_path)


@pytest.mark.asyncio
async def test_symlink_escape_containment_rejected(tmp_path, monkeypatch):
    storage_root = tmp_path / "symlink_safe_store"
    outside_secret = tmp_path / "outside_symlink_target.wav"
    outside_secret.write_bytes(b"SECRET")
    os.makedirs(storage_root, exist_ok=True)
    provider = LocalAudioStorageProvider(str(storage_root), opaque_db_keys=True)

    link_path = storage_root / "escape_link.wav"
    link_path.write_bytes(b"PLACEHOLDER")
    orig_islink = os.path.islink
    orig_realpath = os.path.realpath

    def _sim_islink(p):
        if os.path.normcase(os.path.abspath(str(p))) == os.path.normcase(os.path.abspath(str(link_path))):
            return True
        return orig_islink(p)

    def _sim_realpath(p):
        if os.path.normcase(os.path.abspath(str(p))) == os.path.normcase(os.path.abspath(str(link_path))):
            return orig_realpath(str(outside_secret))
        return orig_realpath(p)

    monkeypatch.setattr(os.path, "islink", _sim_islink)
    monkeypatch.setattr(os.path, "realpath", _sim_realpath)

    with pytest.raises(StorageAccessDeniedError):
        await provider.get("escape_link.wav")
    assert await provider.exists("escape_link.wav") is False


@pytest.mark.asyncio
async def test_http_routes_reject_traversal_and_staging_db_references(client, db_session, tmp_path, monkeypatch):
    storage_dir = str(tmp_path / "http_traversal_root")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)

    outside_file = tmp_path / "outside.wav"
    outside_file.write_bytes(_make_fake_wav(64))

    student = Student(
        id="std_trav_http",
        nickname="TravHttp",
        education_level="school",
        grade_or_year=9,
        recovery_code_hash="hash",
    )
    db_session.add(student)

    # Record pointing outside storage root and record pointing to internal staging file
    art_escape = AudioArtifact(
        id="aud_http_escape",
        student_id=student.id,
        file_path=str(outside_file),
        mime_type="audio/wav",
        byte_size=64,
        expires_at=datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1),
    )
    art_staging = AudioArtifact(
        id="aud_http_staging",
        student_id=student.id,
        file_path="_staging/stage_incomplete.wav",
        mime_type="audio/wav",
        byte_size=64,
        expires_at=datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1),
    )
    art_missing = AudioArtifact(
        id="aud_http_missing",
        student_id=student.id,
        file_path="aud_never_written.wav",
        mime_type="audio/wav",
        byte_size=64,
        expires_at=datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1),
    )
    db_session.add_all([art_escape, art_staging, art_missing])
    await db_session.commit()

    token, _ = create_access_token(student.id)
    headers = {"Authorization": f"Bearer {token}"}

    res_escape = await client.get("/api/v1/audio/aud_http_escape", headers=headers)
    assert res_escape.status_code == 403

    res_staging = await client.get("/api/v1/audio/aud_http_staging", headers=headers)
    assert res_staging.status_code == 403

    res_missing = await client.get("/api/v1/audio/aud_http_missing", headers=headers)
    assert res_missing.status_code == 404


# ============================================================================
# 4, 5 & 6. Missing Object Behavior, Concurrent Reads & Concurrent Cleanup
# ============================================================================


@pytest.mark.asyncio
async def test_concurrent_reads_and_cleanup_retry_and_missing_object_consistency(tmp_path, db_session, monkeypatch):
    storage_dir = str(tmp_path / "conc_root")
    provider = LocalAudioStorageProvider(storage_dir, opaque_db_keys=True)
    key = "audio/std_conc/aud_conc_read.wav"
    payload = _make_fake_wav(8192)
    await provider.put(key, payload, content_type="audio/wav")

    # 1. Concurrent reads (20 simultaneous readers)
    async def _read_once():
        _, stream_iter = await provider.open_stream(key, chunk_size=1024)
        return b"".join([chunk async for chunk in stream_iter])

    results = await asyncio.gather(*[_read_once() for _ in range(20)])
    assert all(r == payload for r in results)

    # 2. Missing object cleanup clears expired AudioArtifact & unlinks StudentAnswer cleanly
    student = Student(
        id="std_conc_1",
        nickname="ConcStudent",
        education_level="school",
        grade_or_year=10,
        recovery_code_hash="hash",
    )
    source = CurriculumSource(
        id="src_conc_1",
        board_or_state="TS",
        academic_year="2026",
        textbook_title="Physics 10",
        textbook_edition="1st",
        publication_source="SCERT",
        document_ref="doc_conc_1",
    )
    subject = Subject(
        id="subj_conc_1",
        name="Physics",
        education_level="school",
    )
    topic = Topic(
        id="top_conc_1",
        source_id=source.id,
        subject_id=subject.id,
        grade_or_year=10,
        chapter_number=1,
        chapter_title="Laws of Motion",
        learning_objectives_json='["Understand motion"]',
    )
    quiz = Quiz(
        id="quiz_conc_1",
        student_id=student.id,
        topic_id=topic.id,
        difficulty="easy",
        score_percentage=0.0,
    )
    q_row = QuizQuestion(
        id="qq_conc_1",
        quiz_id=quiz.id,
        student_id=student.id,
        question_text="Q1?",
        expected_answer="A1",
        hint="H1",
        difficulty="easy",
    )
    expired_missing = AudioArtifact(
        id="aud_exp_missing",
        student_id=student.id,
        file_path="audio/std_conc/aud_already_deleted.wav",
        mime_type="audio/wav",
        byte_size=100,
        expires_at=datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1),
    )
    expired_locked = AudioArtifact(
        id="aud_exp_locked",
        student_id=student.id,
        file_path=key,
        mime_type="audio/wav",
        byte_size=len(payload),
        expires_at=datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1),
    )
    db_session.add_all([student, source, subject, topic, quiz, q_row, expired_missing, expired_locked])
    await db_session.commit()

    answer = StudentAnswer(
        id="ans_conc_1",
        quiz_id=quiz.id,
        question_id=q_row.id,
        student_id=student.id,
        transcript="ans",
        audio_file_id=expired_missing.id,
    )
    db_session.add(answer)
    await db_session.commit()

    # Simulate transient lock on `key` during expired cleanup
    local_target = provider.get_local_path_if_supported(key)
    monkeypatch.setattr(
        "backend.app.services.audio_cleanup_service.safe_delete_audio_file",
        lambda path, sdir: False if os.path.realpath(path) == os.path.realpath(local_target) else True,
    )

    cleaned = await AudioCleanupService.cleanup_expired_audio(
        db_session, storage_dir, storage_provider=provider
    )
    assert cleaned == 2

    await db_session.refresh(answer)
    assert answer.audio_file_id is None
    assert (await db_session.execute(select(AudioArtifact).where(AudioArtifact.id == "aud_exp_missing"))).scalar_one_or_none() is None
    # Missing object must NOT enqueue a bogus PendingAudioCleanup row; locked existing file MUST enqueue
    pending_rows = (await db_session.execute(select(PendingAudioCleanup))).scalars().all()
    assert len(pending_rows) == 1
    assert pending_rows[0].file_path == key

    # Restore real unlink and test concurrent cleanup calls safely
    monkeypatch.undo()
    resolved = await AudioCleanupService.process_pending_cleanups(
        db_session, storage_dir, storage_provider=provider
    )
    assert resolved == 1
    assert await provider.exists(key) is False
    assert (await db_session.execute(select(PendingAudioCleanup))).scalars().all() == []


# ============================================================================
# 8 & 9. Shared Multi-Instance Opaque Keys & Legacy Audio ID Compatibility
# ============================================================================


@pytest.mark.asyncio
async def test_shared_storage_cross_instance_opaque_keys_and_no_leakage(db_session):
    """
    Simulate two distinct FastAPI app instances sharing a SharedTestObjectStorageProvider.
    Upload on Instance A -> DB stores opaque object key -> Playback & Transcribe succeed on Instance B.
    """
    shared_store = SharedTestObjectStorageProvider()
    mock_stt = AsyncMock()
    mock_stt.transcribe = AsyncMock(return_value="Cross-instance transcript")

    app_a = create_app()
    app_b = create_app()

    async def override_get_db():
        yield db_session

    for instance in (app_a, app_b):
        instance.dependency_overrides[get_db] = override_get_db
        instance.state.audio_storage = shared_store
        instance.state.stt_service = mock_stt

    student = Student(
        id="std_shared_1",
        nickname="SharedStudent",
        education_level="school",
        grade_or_year=8,
        recovery_code_hash="hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    headers = {"Authorization": f"Bearer {token}"}

    wav_bytes = _make_fake_wav(512)
    transport_a = httpx.ASGITransport(app=app_a)
    transport_b = httpx.ASGITransport(app=app_b)

    try:
        async with httpx.AsyncClient(transport=transport_a, base_url="http://worker-a") as client_a, \
                   httpx.AsyncClient(transport=transport_b, base_url="http://worker-b") as client_b:
            up_res = await client_a.post(
                "/api/v1/audio/upload",
                files={"file": ("android_rec.wav", wav_bytes, "audio/wav")},
                headers=headers,
            )
            assert up_res.status_code == 200
            audio_id = up_res.json()["audio_id"]

            # Inspect DB row: must store opaque object key, zero host paths or temp dirs
            art = (await db_session.execute(select(AudioArtifact).where(AudioArtifact.id == audio_id))).scalar_one()
            assert art.file_path == f"audio/{student.id}/{audio_id}.wav"
            assert not os.path.isabs(art.file_path)
            assert "\\" not in art.file_path

            # Playback from Instance B streams full bytes and does not leak internal bucket key or path
            play_res = await client_b.get(f"/api/v1/audio/{audio_id}", headers=headers)
            assert play_res.status_code == 200
            assert play_res.content == wav_bytes
            assert play_res.headers["content-type"].startswith("audio/wav")
            assert f"audio/{student.id}/" not in play_res.headers.get("content-disposition", "")

            # Transcribe from Instance B materializes stream to temp file, transcribes, and cleans up
            tx_res = await client_b.post(f"/api/v1/audio/{audio_id}/transcribe", headers=headers)
            assert tx_res.status_code == 200
            assert tx_res.json()["transcript"] == "Cross-instance transcript"

            # Account deletion removes object from shared store cleanly
            del_res = await client_b.delete("/api/v1/auth/delete-account", headers=headers)
            assert del_res.status_code == 200
            assert await shared_store.exists(art.file_path) is False
    finally:
        app_a.dependency_overrides.clear()
        app_b.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_legacy_stored_path_and_opaque_key_backwards_compatibility(client, db_session, tmp_path, monkeypatch):
    storage_dir = str(tmp_path / "compat_root")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)

    student = Student(
        id="std_compat_1",
        nickname="CompatStudent",
        education_level="school",
        grade_or_year=7,
        recovery_code_hash="hash",
    )
    db_session.add(student)

    legacy_bytes = _make_fake_wav(256)
    legacy_path = os.path.join(storage_dir, "aud_legacy_compat.wav")
    with open(legacy_path, "wb") as f:
        f.write(legacy_bytes)

    legacy_art = AudioArtifact(
        id="aud_legacy_compat",
        student_id=student.id,
        file_path=legacy_path,
        mime_type="audio/wav",
        byte_size=len(legacy_bytes),
        expires_at=datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=5),
    )
    db_session.add(legacy_art)
    await db_session.commit()

    token, _ = create_access_token(student.id)
    headers = {"Authorization": f"Bearer {token}"}
    res = await client.get("/api/v1/audio/aud_legacy_compat", headers=headers)
    assert res.status_code == 200
    assert res.content == legacy_bytes

    # Simulate mixed reference pending cleanup protection: opaque key in queue protects active legacy DB row
    pending_opaque = PendingAudioCleanup(
        id=str(uuid.uuid4()),
        file_path="aud_legacy_compat.wav",
        attempts=1,
        last_error="transient",
    )
    db_session.add(pending_opaque)
    await db_session.commit()

    resolved = await AudioCleanupService.process_pending_cleanups(db_session, storage_dir)
    assert resolved == 1
    assert os.path.exists(legacy_path), "Active legacy artifact must be preserved across mixed key references!"


# ============================================================================
# 10. Storage Contract Keys & S3 Readiness Fail-Closed Configuration
# ============================================================================


def test_object_key_generation_for_future_android_and_camera_uploads():
    audio_key = generate_object_key(
        "aud_android_99",
        extension=".m4a",
        media_kind="voice_recording",
        student_scope="std_42",
        structured=True,
    )
    camera_key = generate_object_key(
        "img_page_07",
        extension="jpg",
        media_kind="camera_image",
        student_scope="std_42",
        structured=True,
    )
    assert audio_key == "voice_recording/std_42/aud_android_99.m4a"
    assert camera_key == "camera_image/std_42/img_page_07.jpg"


def test_object_storage_mode_fails_closed_without_sdk_or_config(monkeypatch, tmp_path):
    assert "boto3" in get_missing_s3_sdk_packages()

    monkeypatch.setenv("AUDIO_STORAGE_PROVIDER", "s3")
    monkeypatch.setenv("AUDIO_S3_BUCKET", "tutor-media-prod")
    monkeypatch.setenv("AUDIO_S3_REGION", "ap-south-1")
    with pytest.raises(StorageConfigurationError, match="boto3"):
        get_audio_storage_provider()

    monkeypatch.setenv("AUDIO_STORAGE_PROVIDER", "s3_compatible")
    monkeypatch.setenv("AUDIO_S3_ENDPOINT_URL", "https://user:pass@s3.example.internal")
    with pytest.raises(StorageConfigurationError, match="embed credentials"):
        get_audio_storage_provider()

    monkeypatch.setenv("AUDIO_STORAGE_PROVIDER", "unknown_backend")
    with pytest.raises(StorageConfigurationError, match="Unsupported AUDIO_STORAGE_PROVIDER"):
        get_audio_storage_provider()

    # Local provider with explicit opaque DB key mode works cleanly
    monkeypatch.setenv("AUDIO_STORAGE_PROVIDER", "local")
    monkeypatch.setenv("AUDIO_STORAGE_KEY_FORMAT", "opaque")
    monkeypatch.delenv("AUDIO_S3_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("AUDIO_S3_BUCKET", raising=False)
    monkeypatch.delenv("AUDIO_S3_REGION", raising=False)
    provider = get_audio_storage_provider(storage_dir=str(tmp_path / "local_opaque"))
    assert isinstance(provider, LocalAudioStorageProvider)
    assert provider.uses_opaque_db_keys is True
    assert provider.db_reference_for_key("audio/std_1/aud_1.wav") == "audio/std_1/aud_1.wav"

    # Startup config validation blocks invalid distributed storage config in strict mode
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("SECRET_KEY", "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8s9T0")
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://tutor.example.com")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://user:pass@db.internal:5432/tutor")
    monkeypatch.setenv("GEMINI_API_KEY", "test_gemini_key")
    monkeypatch.setenv("GNANI_API_KEY", "test_gnani_key")
    monkeypatch.setenv("AUDIO_STORAGE_PROVIDER", "s3")
    monkeypatch.setenv("AUDIO_S3_BUCKET", "tutor-media-prod")
    monkeypatch.setenv("AUDIO_S3_REGION", "ap-south-1")
    with pytest.raises(StorageConfigurationError):
        validate_config(raise_error=True)
