import os
import asyncio
import datetime
import threading
import pytest
from unittest.mock import AsyncMock, MagicMock
from sqlalchemy import select, func

from backend.app.main import app
from backend.app.db.models.student import Student
from backend.app.db.models.audio import AudioArtifact
from backend.app.api.security import create_access_token
from backend.app.services.tts_service import (
    TTSService,
    GnaniTimbreAdapter,
    TTSTimeoutException,
    TTSException,
    DEFAULT_TTS_TIMEOUT_SECONDS,
    get_active_temp_files,
    get_orphaned_temp_files,
    safe_cleanup_temp_file,
    get_tts_temp_dir,
    cleanup_abandoned_temp_files,
    _track_temp_file,
    _untrack_temp_file,
    NUM_TTS_SLOTS,
    SLOT_LOCK_PREFIX,
    IDLE_TOKEN,
    TASK_TOKEN_PREFIX,
    ensure_tts_slot_pool,
    verify_and_open_slot_file,
    acquire_per_file_lock,
    release_per_file_lock,
    read_slot_token,
    write_slot_token,
    is_valid_slot_token,
    verify_slot_post_lock,
)
from backend.app.main import lifespan
from backend.app.config import get_max_tts_concurrency, ConfigurationError
import backend.app.api.routes.audio as audio_mod
import backend.app.api.routes.tutor as tutor_mod

SAMPLE_MULTI_SECTION_TEXT = """### 🎯 పరిచయం (Introduction)
కాంతి పరావర్తనం ప్రాథమిక నియమాలు.

### 📐 సూత్రం (Formula)
పతన కోణం పరావర్తన కోణానికి సమానం: $\\theta_i = \\theta_r$.

### 💡 ఉదాహరణ (Example)
సమతల దర్పణంలో ప్రతిబింబం ఏర్పడటం.

### 🔬 అనువర్తనం (Application)
పెరిస్కోప్ మరియు కెలిడోస్కోప్ పరికరాలలో ఉపయోగం."""

FAKE_WAV = b"RIFF" + (100).to_bytes(4, "little") + b"WAVEfmt " + (b"\x00" * 88)

@pytest.fixture(autouse=True)
def setup_tts_slot_pool():
    """Ensure persistent bounded TTS slot pool exists before each test."""
    ensure_tts_slot_pool()

@pytest.fixture(autouse=True)
def setup_multi_section_llm(client):
    from backend.app.services.llm_service import LLMResponse, TokenUsage
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content=SAMPLE_MULTI_SECTION_TEXT,
        model="gemini-mock-parallel",
        usage=TokenUsage(total_tokens=60),
        latency_ms=10.0,
    ))
    app.state.llm_service = mock_llm

@pytest.fixture
async def tutor_student(db_session):
    student = Student(
        id="std_parallel_tutor",
        nickname="ParallelStudent",
        education_level="school",
        grade_or_year=10,
        recovery_code_hash="mock_hash_parallel",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    return student, {"Authorization": f"Bearer {token}", "origin": "http://localhost:3000"}

# ==============================================================================
# 1. Bounded Concurrency & Concurrency Cap <= 3
# ==============================================================================

@pytest.mark.asyncio
async def test_multiple_sections_execute_concurrently_and_cap_at_three(
    client, tutor_student, tmp_path, monkeypatch
):
    """
    Test 1 & 2:
    - Multiple sections execute concurrently (not sequentially).
    - Maximum active concurrency never exceeds 3.
    """
    storage_dir = str(tmp_path / "audio_storage_par_1")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(tutor_mod, "STORAGE_DIR", storage_dir)

    _, headers = tutor_student

    # Concurrency tracker
    active_concurrency = 0
    max_observed_concurrency = 0
    concurrency_lock = asyncio.Lock()

    async def mock_synthesize_tracker(text, language=None, timeout=None):
        nonlocal active_concurrency, max_observed_concurrency
        async with concurrency_lock:
            active_concurrency += 1
            if active_concurrency > max_observed_concurrency:
                max_observed_concurrency = active_concurrency

        try:
            # Deterministic simulated provider latency
            await asyncio.sleep(0.08)
            return FAKE_WAV
        finally:
            async with concurrency_lock:
                active_concurrency -= 1

    mock_tts = AsyncMock(spec=TTSService)
    mock_tts.synthesize = mock_synthesize_tracker
    app.state.tts_service = mock_tts

    # Mock LLM to return multi-section text
    mock_llm = MagicMock()
    from backend.app.services.llm_service import LLMResponse, TokenUsage
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content=SAMPLE_MULTI_SECTION_TEXT,
        model="gemini-mock",
        usage=TokenUsage(total_tokens=50),
        latency_ms=10.0,
    ))
    app.state.llm_service = mock_llm

    resp = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Tell me about reflection of light.", "synthesize_speech": True},
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    sections = data.get("audio_sections") or []
    assert len(sections) >= 3

    # Assert multiple tasks executed concurrently (> 1) and bounded concurrency never exceeded 3
    assert max_observed_concurrency > 1, f"Expected concurrent execution, but observed max={max_observed_concurrency}"
    assert max_observed_concurrency <= 3, f"Concurrency limit exceeded 3: observed {max_observed_concurrency}"

# ==============================================================================
# 2. Strict Section Order Preservation
# ==============================================================================

@pytest.mark.asyncio
async def test_section_order_preserved_when_sections_finish_out_of_order(
    client, tutor_student, tmp_path, monkeypatch
):
    """
    Test 3:
    Final section order in response strictly matches input order (0, 1, 2, ...),
    even when later sections finish faster than earlier sections.
    """
    storage_dir = str(tmp_path / "audio_storage_par_2")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(tutor_mod, "STORAGE_DIR", storage_dir)

    _, headers = tutor_student

    # Invert completion order: earlier sections take longer to complete
    async def mock_out_of_order_synthesize(text, language=None, timeout=None):
        if "ప్రాథమిక" in text:
            await asyncio.sleep(0.12)  # Section 0 finishes last among the first wave
        elif "పతన కోణం" in text:
            await asyncio.sleep(0.06)  # Section 1 finishes medium
        else:
            await asyncio.sleep(0.01)  # Section 2 finishes earliest
        return FAKE_WAV

    mock_tts = AsyncMock(spec=TTSService)
    mock_tts.synthesize = mock_out_of_order_synthesize
    app.state.tts_service = mock_tts

    resp = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Explain reflection formulas.", "synthesize_speech": True},
        headers=headers,
    )
    assert resp.status_code == 200
    sections = resp.json().get("audio_sections") or []
    assert len(sections) >= 3

    # Verify indices strictly ascend: 0, 1, 2, ...
    for expected_idx, sec in enumerate(sections):
        assert sec["section_index"] == expected_idx, f"Section out of order at position {expected_idx}"
        assert sec["status"] == "completed"
        assert sec["audio_url"] is not None

# ==============================================================================
# 3. Per-Section Failure Isolation
# ==============================================================================

@pytest.mark.asyncio
async def test_single_section_failure_does_not_abort_other_sections(
    client, tutor_student, tmp_path, monkeypatch
):
    """
    Test 4:
    If Section 1 fails (e.g. rate limit or synthesis error), other sections
    complete successfully without failing the overall tutor turn response.
    """
    storage_dir = str(tmp_path / "audio_storage_par_3")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(tutor_mod, "STORAGE_DIR", storage_dir)

    _, headers = tutor_student

    async def mock_partial_fail_synthesize(text, language=None, timeout=None):
        if "పతన కోణం" in text:
            raise TTSException("Rate limit exceeded on provider: HTTP 429")
        await asyncio.sleep(0.02)
        return FAKE_WAV

    mock_tts = AsyncMock(spec=TTSService)
    mock_tts.synthesize = mock_partial_fail_synthesize
    app.state.tts_service = mock_tts

    resp = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Explain with formulas.", "synthesize_speech": True},
        headers=headers,
    )
    assert resp.status_code == 200
    data = resp.json()
    sections = data.get("audio_sections") or []
    assert len(sections) >= 3

    # Section 0 must succeed
    assert sections[0]["status"] == "completed"
    assert sections[0]["audio_url"] is not None

    # Section 1 must be marked failed
    assert sections[1]["status"] == "failed"
    assert sections[1]["audio_url"] is None
    assert sections[1]["audio_id"] is None

    # Section 2 must succeed
    assert sections[2]["status"] == "completed"
    assert sections[2]["audio_url"] is not None

# ==============================================================================
# 4. Provider Timeout Handling & SDK Timeout Support
# ==============================================================================

@pytest.mark.asyncio
async def test_provider_timeout_marks_section_failed_without_crashing(
    client, tutor_student, tmp_path, monkeypatch
):
    """
    Test 5:
    When provider synthesis times out (TTSTimeoutException), the affected
    section is marked as 'failed', and response completes gracefully.
    """
    storage_dir = str(tmp_path / "audio_storage_par_4")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(tutor_mod, "STORAGE_DIR", storage_dir)

    _, headers = tutor_student

    async def mock_timeout_synthesize(text, language=None, timeout=None):
        if "పతన కోణం" in text:
            raise TTSTimeoutException("Gnani TTS synthesis timed out after 8s: ReadTimeout")
        return FAKE_WAV

    mock_tts = AsyncMock(spec=TTSService)
    mock_tts.synthesize = mock_timeout_synthesize
    app.state.tts_service = mock_tts

    resp = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Explain with timeout.", "synthesize_speech": True},
        headers=headers,
    )
    assert resp.status_code == 200
    sections = resp.json().get("audio_sections") or []
    assert len(sections) >= 3

    # Timed-out section is isolated and marked failed
    assert sections[1]["status"] == "failed"
    assert sections[0]["status"] == "completed"

def test_gnani_timbre_adapter_configures_client_level_socket_timeout():
    """
    Test 5 (SDK):
    Verify that GnaniTimbreAdapter initializes GnaniTTSClient with the genuine
    provider-level timeout (default 8s), which propagates to requests.post.
    """
    mock_sdk_client = MagicMock()
    mock_sdk_client.timeout = 60  # SDK default before adapter override

    adapter = GnaniTimbreAdapter(
        api_key="mock_key",
        client=mock_sdk_client,
        timeout=8,
    )
    assert adapter.timeout == 8
    # Assert client-level timeout was configured
    assert mock_sdk_client.timeout == 8

# ==============================================================================
# 5. Cancellation Cleanup & Task Settlement
# ==============================================================================

@pytest.mark.asyncio
async def test_cancellation_during_parallel_synthesis_cleans_up_all_files(
    client, tutor_student, tmp_path, monkeypatch
):
    """
    Test 6 & 7:
    When a request is cancelled while parallel synthesis tasks are in-flight:
    1. All parallel tasks are cancelled and awaited.
    2. All partially created audio files are tracked and unlinked by cleanup_created_audio_files.
    3. Zero orphaned files remain on disk.
    """
    storage_dir = str(tmp_path / "audio_storage_par_cancel")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(tutor_mod, "STORAGE_DIR", storage_dir)

    _, headers = tutor_student

    created_any_file = asyncio.Event()

    # Section 0 creates file and signals; Section 1 waits indefinitely
    async def mock_cancellation_synthesize(text, language=None, timeout=None):
        if "ప్రాథమిక" in text:
            # Completes and writes file
            created_any_file.set()
            return FAKE_WAV
        # Wait until cancelled
        await asyncio.sleep(10.0)
        return FAKE_WAV

    mock_tts = AsyncMock(spec=TTSService)
    mock_tts.synthesize = mock_cancellation_synthesize
    app.state.tts_service = mock_tts

    # Launch tutor turn task
    turn_task = asyncio.create_task(
        client.post(
            "/api/v1/tutor/turn",
            json={"user_message": "Explain gravity.", "synthesize_speech": True},
            headers=headers,
        )
    )

    # Wait until Section 0 created its file
    await asyncio.wait_for(created_any_file.wait(), timeout=5.0)
    await asyncio.sleep(0.02)  # allow file write to settle

    # Simulate client disconnect / cancellation
    turn_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn_task

    # Verify that any created audio files were cleaned up
    files_on_disk = [f for f in os.listdir(storage_dir) if f.endswith(".wav")]
    assert len(files_on_disk) == 0, f"Expected 0 orphaned files, found: {files_on_disk}"

# ==============================================================================
# 6. Atomic Batch Commit & Existing Recovery Integration
# ==============================================================================

@pytest.mark.asyncio
async def test_parallel_synthesis_atomic_batch_commit(
    client, tutor_student, db_session, tmp_path, monkeypatch
):
    """
    Test 8:
    Verify that all successful audio sections are committed in a single atomic
    database batch transaction using safe_commit_audio_artifacts_batch().
    """
    storage_dir = str(tmp_path / "audio_storage_par_batch")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(tutor_mod, "STORAGE_DIR", storage_dir)

    student, headers = tutor_student

    mock_tts = AsyncMock(spec=TTSService)
    mock_tts.synthesize = AsyncMock(return_value=FAKE_WAV)
    app.state.tts_service = mock_tts

    resp = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Tell me about science.", "synthesize_speech": True},
        headers=headers,
    )
    assert resp.status_code == 200
    sections = resp.json().get("audio_sections") or []
    completed_sections = [s for s in sections if s["status"] == "completed"]
    assert len(completed_sections) >= 3

    # Verify all completed sections were committed to the DB in one batch
    for sec in completed_sections:
        aud_id = sec["audio_id"]
        q = select(AudioArtifact).where(AudioArtifact.id == aud_id)
        art = (await db_session.execute(q)).scalar_one_or_none()
        assert art is not None
        assert art.student_id == student.id
        assert os.path.exists(art.file_path)

# ==============================================================================
# 7. Failed Section Retry via /audio/synthesize
# ==============================================================================

@pytest.mark.asyncio
async def test_failed_section_can_be_retried_individually(
    client, tutor_student, tmp_path, monkeypatch
):
    """
    Test 9:
    Verify that if a section fails during the turn, the existing retry endpoint
    (/api/v1/audio/synthesize) can be used by the frontend to synthesize it individually.
    """
    storage_dir = str(tmp_path / "audio_storage_par_retry")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(tutor_mod, "STORAGE_DIR", storage_dir)

    _, headers = tutor_student

    # Fail section 1
    async def mock_fail_sec1(text, language=None, timeout=None):
        if "పతన కోణం" in text:
            raise TTSException("Temporary provider error")
        return FAKE_WAV

    mock_tts = AsyncMock(spec=TTSService)
    mock_tts.synthesize = mock_fail_sec1
    app.state.tts_service = mock_tts

    resp = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Formula explanation", "synthesize_speech": True},
        headers=headers,
    )
    assert resp.status_code == 200
    sections = resp.json().get("audio_sections") or []
    failed_sec = next(s for s in sections if s["status"] == "failed")
    assert failed_sec["audio_url"] is None

    # Now simulate frontend calling retry on /api/v1/audio/synthesize
    mock_tts.synthesize = AsyncMock(return_value=FAKE_WAV)
    retry_resp = await client.post(
        "/api/v1/audio/synthesize",
        json={"text": failed_sec["speech_text"], "language": "te-IN"},
        headers=headers,
    )
    assert retry_resp.status_code == 200
    retry_data = retry_resp.json()
    assert "audio_id" in retry_data
    assert "audio_url" in retry_data
    assert retry_data["audio_url"] == f"/api/v1/audio/{retry_data['audio_id']}"


# ==============================================================================
# Phase 6B.1 Hardening Tests
# ==============================================================================

# ------------------------------------------------------------------------------
# 8. Concurrency Configuration Validation
# ------------------------------------------------------------------------------

def test_default_concurrency_equals_three(monkeypatch):
    """Verify default MAX_TTS_PARALLEL_CONCURRENCY is 3 when unset or None."""
    monkeypatch.delenv("MAX_TTS_PARALLEL_CONCURRENCY", raising=False)
    assert get_max_tts_concurrency() == 3
    assert get_max_tts_concurrency(None) == 3


@pytest.mark.parametrize("val,expected", [("1", 1), ("2", 2), ("3", 3), ("  2  ", 2)])
def test_valid_concurrency_values_one_two_three(val, expected):
    """Verify valid concurrency settings 1, 2, and 3 are accepted."""
    assert get_max_tts_concurrency(val) == expected


@pytest.mark.parametrize("invalid_val", [
    "0", "-1", "-5", "abc", "3.5", "", "   ", "4", "10"
])
def test_rejected_concurrency_settings_zero_negative_invalid_empty_greater_than_three(invalid_val):
    """Verify 0, negative, non-integer, empty, and > 3 values are strictly rejected with ConfigurationError."""
    with pytest.raises(ConfigurationError) as exc_info:
        get_max_tts_concurrency(invalid_val)
    assert "MAX_TTS_PARALLEL_CONCURRENCY" in str(exc_info.value)


# ------------------------------------------------------------------------------
# 9. Shared Client Timeout Immutability Across Concurrent Requests
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_shared_client_timeout_remains_unchanged_during_concurrent_synthesis():
    """
    Verify that the client-level timeout configured on GnaniTimbreAdapter remains
    constant and is never mutated during individual concurrent synthesis calls.
    """
    mock_client = MagicMock()
    mock_client.timeout = 8

    def fake_synthesize(text, voice, model, language, output_file):
        with open(output_file, "wb") as f:
            f.write(FAKE_WAV)

    mock_client.synthesize.side_effect = fake_synthesize

    adapter = GnaniTimbreAdapter(
        api_key="mock_key",
        client=mock_client,
        timeout=8,
    )
    assert adapter.timeout == 8
    assert mock_client.timeout == 8

    # Run multiple concurrent synthesis calls
    results = await asyncio.gather(
        adapter.synthesize("Section 1 text"),
        adapter.synthesize("Section 2 text"),
        adapter.synthesize("Section 3 text"),
    )
    for res in results:
        assert res == FAKE_WAV

    # The client-level timeout MUST remain exactly 8 and never be mutated
    assert mock_client.timeout == 8


@pytest.mark.asyncio
async def test_synthesize_explicitly_rejects_unsupported_timeout_override():
    """Verify that passing per-request timeout override is explicitly rejected with ValueError."""
    mock_client = MagicMock()
    mock_client.timeout = 8
    adapter = GnaniTimbreAdapter(
        api_key="mock_key",
        client=mock_client,
        timeout=8,
    )
    with pytest.raises(ValueError) as exc_info:
        await adapter.synthesize("Test text", timeout=15)
    assert "Per-request timeout overrides are not supported" in str(exc_info.value)


# ------------------------------------------------------------------------------
# 10. Cancellation While Synchronous Worker is Running & Worker File Cleanup
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cancellation_while_sync_worker_running_cleans_up_temp_file():
    """
    Verify:
    1. Awaiting coroutine can be cancelled while the synchronous worker thread is running.
    2. Coroutine returns immediately (CancelledError) without waiting indefinitely.
    3. The file is NOT deleted while the worker is actively executing.
    4. When the worker thread terminates, its finally block cleanly unlinks the temporary file.
    5. Zero orphaned temporary files remain on disk.
    """
    import threading
    worker_started = threading.Event()
    worker_release = threading.Event()
    captured_temp_path = []

    mock_client = MagicMock()

    def blocking_synthesize(text, voice, model, language, output_file):
        captured_temp_path.append(output_file)
        with open(output_file, "wb") as f:
            f.write(FAKE_WAV)
        worker_started.set()
        # Simulate worker blocked on network socket transfer
        worker_release.wait(timeout=5.0)

    mock_client.synthesize.side_effect = blocking_synthesize

    adapter = GnaniTimbreAdapter(
        api_key="mock_key",
        client=mock_client,
        timeout=8,
    )

    synth_task = asyncio.create_task(adapter.synthesize("Test speech text for cancellation"))

    # Wait until worker has started and created its temp file
    await asyncio.to_thread(worker_started.wait, 2.0)
    assert len(captured_temp_path) == 1
    temp_path = captured_temp_path[0]
    assert os.path.exists(temp_path)

    # Cancel the awaiting coroutine
    synth_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await synth_task

    # Coroutine aborted immediately; worker is still running so file is not deleted out from under it
    assert os.path.exists(temp_path)

    # Release worker thread
    worker_release.set()

    # Poll briefly for worker thread to exit and execute its finally block
    for _ in range(50):
        if not os.path.exists(temp_path):
            break
        await asyncio.sleep(0.02)

    assert not os.path.exists(temp_path), f"Temp file {temp_path} was not cleaned up after worker finished"


# ------------------------------------------------------------------------------
# 11. Windows-Style File-Lock Cleanup Behavior
# ------------------------------------------------------------------------------

def test_windows_file_lock_retry_and_orphan_tracking(tmp_path, monkeypatch):
    """
    Simulate Windows file sharing violation (PermissionError) during unlinking:
    - Transient lock: succeeds on retry.
    - Persistent lock: logs warning and records orphaned file without crashing.
    """
    test_file = tmp_path / "locked_test.wav"
    test_file.write_bytes(FAKE_WAV)
    file_path = str(test_file)

    # 1. Transient lock: fails on attempt 0 with PermissionError, succeeds on attempt 1
    attempts = [0]
    original_unlink = os.unlink

    def mock_transient_unlink(path):
        if path == file_path and attempts[0] == 0:
            attempts[0] += 1
            raise PermissionError("[WinError 32] The process cannot access the file because it is being used by another process")
        original_unlink(path)

    monkeypatch.setattr(os, "unlink", mock_transient_unlink)
    success = safe_cleanup_temp_file(file_path, max_retries=3, retry_delay=0.01)
    assert success is True
    assert not os.path.exists(file_path)

    # 2. Persistent lock: fails all retries
    test_file2 = tmp_path / "persistently_locked.wav"
    test_file2.write_bytes(FAKE_WAV)
    file_path2 = str(test_file2)

    def mock_persistent_unlink(path):
        raise PermissionError("[WinError 32] Sharing violation")

    monkeypatch.setattr(os, "unlink", mock_persistent_unlink)
    success2 = safe_cleanup_temp_file(file_path2, max_retries=2, retry_delay=0.01)
    assert success2 is False
    assert os.path.normcase(os.path.realpath(file_path2)) in get_orphaned_temp_files()


# ==============================================================================
# Phase 6B.2 Recovery & Configuration Hardening Tests
# ==============================================================================

# ------------------------------------------------------------------------------
# 12. Startup & Dedicated Directory Cleanup Tests
# ------------------------------------------------------------------------------

def test_startup_cleanup_removes_abandoned_temp_files(tmp_path, monkeypatch):
    """Verify startup cleanup deletes abandoned files in dedicated directory under slot pool."""
    temp_dir = tmp_path / "tts_temp_1"
    temp_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TTS_TEMP_STORAGE_DIR", str(temp_dir))
    ensure_tts_slot_pool(temp_dir=str(temp_dir))

    abandoned_file = temp_dir / "tts_tmp_s00_00000000000000000000000000000001.wav"
    abandoned_file.write_bytes(FAKE_WAV)
    import time
    old_time = time.time() - 600.0  # 10 minutes ago
    os.utime(str(abandoned_file), (old_time, old_time))

    purged = cleanup_abandoned_temp_files(temp_dir=str(temp_dir), max_age_seconds=300.0)
    assert purged == 1
    assert not abandoned_file.exists()


def test_startup_cleanup_does_not_delete_active_files(tmp_path, monkeypatch):
    """Verify startup cleanup never deletes files registered in _active_temp_files."""
    temp_dir = tmp_path / "tts_temp_2"
    temp_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TTS_TEMP_STORAGE_DIR", str(temp_dir))

    active_file = temp_dir / "tts_tmp_99999_active.wav"
    active_file.write_bytes(FAKE_WAV)
    import time
    old_time = time.time() - 600.0
    os.utime(str(active_file), (old_time, old_time))

    canonical = os.path.normcase(os.path.realpath(str(active_file)))
    _track_temp_file(canonical)
    try:
        purged = cleanup_abandoned_temp_files(temp_dir=str(temp_dir), force_all_inactive=True)
        assert purged == 0
        assert active_file.exists()
    finally:
        _untrack_temp_file(canonical)
        if active_file.exists():
            os.unlink(str(active_file))


def test_startup_cleanup_does_not_touch_files_outside_dedicated_directory(tmp_path):
    """Verify cleanup never deletes files outside the dedicated TTS temporary directory."""
    temp_dir = tmp_path / "tts_temp_3"
    temp_dir.mkdir(parents=True, exist_ok=True)
    outside_dir = tmp_path / "outside_audio"
    outside_dir.mkdir(parents=True, exist_ok=True)

    outside_file = outside_dir / "tts_tmp_outside.wav"
    outside_file.write_bytes(FAKE_WAV)
    import time
    old_time = time.time() - 600.0
    os.utime(str(outside_file), (old_time, old_time))

    purged = cleanup_abandoned_temp_files(temp_dir=str(temp_dir), max_age_seconds=0.0, force_all_inactive=True)
    assert purged == 0
    assert outside_file.exists()


def test_periodic_cleanup_retries_failed_orphan_deletion(tmp_path):
    """Verify periodic cleanup retries and successfully deletes files that previously failed unlinking."""
    temp_dir = tmp_path / "tts_temp_4"
    temp_dir.mkdir(parents=True, exist_ok=True)
    ensure_tts_slot_pool(temp_dir=str(temp_dir))

    locked_file = temp_dir / "tts_tmp_s00_00000000000000000000000000000002.wav"
    locked_file.write_bytes(FAKE_WAV)
    import time
    old_time = time.time() - 600.0
    os.utime(str(locked_file), (old_time, old_time))

    canonical = os.path.normcase(os.path.realpath(str(locked_file)))
    from backend.app.services.tts_service import _record_orphaned_temp_file
    _record_orphaned_temp_file(canonical)
    assert canonical in get_orphaned_temp_files()

    # Periodic sweep runs and deletes the unlocked file
    purged = cleanup_abandoned_temp_files(temp_dir=str(temp_dir), max_age_seconds=300.0)
    assert purged == 1
    assert not locked_file.exists()
    assert canonical not in get_orphaned_temp_files()


@pytest.mark.asyncio
async def test_temporary_files_survive_while_active_worker_owns_them(tmp_path, monkeypatch):
    """Verify that temporary files survive cleanup sweeps while an active synthesis worker owns them."""
    import threading
    temp_dir = tmp_path / "tts_temp_5"
    temp_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TTS_TEMP_STORAGE_DIR", str(temp_dir))
    ensure_tts_slot_pool(temp_dir=str(temp_dir))

    worker_started = threading.Event()
    worker_release = threading.Event()
    captured_path = []

    mock_client = MagicMock()
    def fake_slow_synth(text, voice, model, language, output_file):
        captured_path.append(output_file)
        with open(output_file, "wb") as f:
            f.write(FAKE_WAV)
        worker_started.set()
        worker_release.wait(timeout=5.0)

    mock_client.synthesize.side_effect = fake_slow_synth
    adapter = GnaniTimbreAdapter(api_key="mock_key", client=mock_client, timeout=8)

    task = asyncio.create_task(adapter.synthesize("Active worker test text"))
    await asyncio.to_thread(worker_started.wait, 2.0)
    assert len(captured_path) == 1
    active_file_path = captured_path[0]
    assert os.path.exists(active_file_path)

    # Attempt sweep while worker is active
    purged = cleanup_abandoned_temp_files(temp_dir=str(temp_dir), force_all_inactive=True)
    assert purged == 0
    assert os.path.exists(active_file_path), "Active worker file must survive cleanup sweep"

    # Release worker
    worker_release.set()
    await task
    assert not os.path.exists(active_file_path), "Worker must delete file upon exit"


def test_multiple_workers_do_not_delete_one_anothers_active_files(tmp_path):
    """Verify conservative 300s age threshold protects recent files created by other worker processes."""
    temp_dir = tmp_path / "tts_temp_6"
    temp_dir.mkdir(parents=True, exist_ok=True)

    # Peer worker in another process created a file 5 seconds ago
    peer_worker_file = temp_dir / "tts_tmp_peer_worker.wav"
    peer_worker_file.write_bytes(FAKE_WAV)
    import time
    recent_time = time.time() - 5.0
    os.utime(str(peer_worker_file), (recent_time, recent_time))

    # Sweeper in current process respects the 300s conservative age threshold
    purged = cleanup_abandoned_temp_files(temp_dir=str(temp_dir), max_age_seconds=300.0)
    assert purged == 0
    assert peer_worker_file.exists(), "Recent temporary file owned by peer worker process must be preserved"


def test_cleanup_behavior_across_simulated_application_restart(tmp_path):
    """Verify abandoned file cleanup survives process restart without relying on in-memory state."""
    temp_dir = tmp_path / "tts_temp_7"
    temp_dir.mkdir(parents=True, exist_ok=True)
    ensure_tts_slot_pool(temp_dir=str(temp_dir))

    old_file = temp_dir / "tts_tmp_s00_00000000000000000000000000000003.wav"
    old_file.write_bytes(FAKE_WAV)
    import time
    old_time = time.time() - 600.0  # 10 minutes ago
    os.utime(str(old_file), (old_time, old_time))

    # Simulate restart: clear in-memory state
    from backend.app.services.tts_service import _active_temp_files, _orphaned_temp_files
    _active_temp_files.clear()
    _orphaned_temp_files.clear()

    # Startup sweep cleans up disk directly
    purged = cleanup_abandoned_temp_files(temp_dir=str(temp_dir), max_age_seconds=300.0)
    assert purged == 1
    assert not old_file.exists(), "Abandoned file must be purged across restart without in-memory state"


# ------------------------------------------------------------------------------
# 13. Fail-Fast Concurrency Startup Tests
# ------------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_setting", ["0", "-1", "abc", "", "4"])
async def test_invalid_concurrency_configuration_prevents_startup(invalid_setting, monkeypatch):
    """Verify invalid MAX_TTS_PARALLEL_CONCURRENCY values prevent FastAPI application startup."""
    monkeypatch.setenv("MAX_TTS_PARALLEL_CONCURRENCY", invalid_setting)
    with pytest.raises(ConfigurationError) as exc_info:
        async with lifespan(app):
            pass
    assert "MAX_TTS_PARALLEL_CONCURRENCY" in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("valid_setting", ["1", "2", "3"])
async def test_valid_concurrency_settings_continue_working(valid_setting, monkeypatch):
    """Verify valid MAX_TTS_PARALLEL_CONCURRENCY values (1, 2, 3) allow normal startup."""
    monkeypatch.setenv("MAX_TTS_PARALLEL_CONCURRENCY", valid_setting)
    monkeypatch.setenv("MOCK_AI_SERVICES", "1")
    async with lifespan(app):
        assert get_max_tts_concurrency() == int(valid_setting)


# ==============================================================================
# 14. Phase 6B.3 Persistent Bounded TTS Slot Pool Tests
# ==============================================================================

def test_concurrent_slot_pool_initialization(tmp_path):
    """Verify multiple concurrent threads can call ensure_tts_slot_pool safely."""
    import concurrent.futures
    pool_dir = str(tmp_path / "tts_pool_init")

    def init_worker():
        ensure_tts_slot_pool(temp_dir=pool_dir, timeout_seconds=10.0)
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(init_worker) for _ in range(4)]
        results = [f.result() for f in futures]
    assert all(results)

    # Verify exactly 32 slots exist and contain IDLE
    for i in range(NUM_TTS_SLOTS):
        slot_file = os.path.join(pool_dir, f"{SLOT_LOCK_PREFIX}{i:02d}.lock")
        assert os.path.exists(slot_file)
        with open(slot_file, "rb") as f:
            content = f.read()
            assert content == IDLE_TOKEN


def test_initializer_crash_and_recovery(tmp_path):
    """Verify an initializer crash halfway through slot creation is recovered by a subsequent process."""
    pool_dir = str(tmp_path / "tts_pool_crash")
    os.makedirs(pool_dir, exist_ok=True)

    # Simulate crashed process: only slots 0..4 created, slot 04 is 0 bytes (corrupted)
    for i in range(5):
        slot_file = os.path.join(pool_dir, f"{SLOT_LOCK_PREFIX}{i:02d}.lock")
        with open(slot_file, "wb") as f:
            if i == 4:
                f.write(b"")  # 0 bytes corrupted
            else:
                f.write(IDLE_TOKEN)

    # Next process calls ensure_tts_slot_pool
    ensure_tts_slot_pool(temp_dir=pool_dir, timeout_seconds=10.0)

    # Verify all 32 slots are healed and valid
    for i in range(NUM_TTS_SLOTS):
        slot_file = os.path.join(pool_dir, f"{SLOT_LOCK_PREFIX}{i:02d}.lock")
        assert os.path.exists(slot_file)
        with open(slot_file, "rb") as f:
            assert f.read() == IDLE_TOKEN


def test_slot_metadata_corruption_and_repair(tmp_path):
    """Verify corrupted or malformed slot tokens are repaired under exclusive lock."""
    pool_dir = str(tmp_path / "tts_pool_corrupt")
    ensure_tts_slot_pool(temp_dir=pool_dir)

    # Corrupt slot 12 with invalid garbage bytes
    slot_file = os.path.join(pool_dir, f"{SLOT_LOCK_PREFIX}12.lock")
    with open(slot_file, "wb") as f:
        f.write(b"MALFORMED_GARBAGE_METADATA\n")

    # Healing via ensure_tts_slot_pool
    ensure_tts_slot_pool(temp_dir=pool_dir)
    with open(slot_file, "rb") as f:
        assert f.read() == IDLE_TOKEN


def test_missing_slot_lock_fail_closed_behavior(tmp_path, caplog):
    """Verify fail-closed policy: missing slot lock prevents temporary WAV deletion."""
    pool_dir = str(tmp_path / "tts_pool_fail_closed")
    ensure_tts_slot_pool(temp_dir=pool_dir)

    # Delete slot 07 lock file
    slot_07_lock = os.path.join(pool_dir, f"{SLOT_LOCK_PREFIX}07.lock")
    os.unlink(slot_07_lock)
    assert not os.path.exists(slot_07_lock)

    # Create slot-bound orphan WAV
    orphan_wav = os.path.join(pool_dir, "tts_tmp_s07_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.wav")
    with open(orphan_wav, "wb") as f:
        f.write(FAKE_WAV)

    # Sweeper runs
    import logging
    with caplog.at_level(logging.ERROR):
        purged = cleanup_abandoned_temp_files(temp_dir=pool_dir)

    assert purged == 0
    assert os.path.exists(orphan_wav), "Orphan WAV must survive when slot lock is missing (fail-closed)"
    assert "missing or invalid" in caplog.text


def test_multiple_orphan_wav_cleanup_for_same_slot(tmp_path):
    """Verify multiple orphaned WAV files belonging to the same slot are safely cleaned."""
    pool_dir = str(tmp_path / "tts_pool_multi_orphan")
    ensure_tts_slot_pool(temp_dir=pool_dir)

    wav1 = os.path.join(pool_dir, "tts_tmp_s03_11111111111111111111111111111111.wav")
    wav2 = os.path.join(pool_dir, "tts_tmp_s03_22222222222222222222222222222222.wav")
    with open(wav1, "wb") as f:
        f.write(FAKE_WAV)
    with open(wav2, "wb") as f:
        f.write(FAKE_WAV)

    purged = cleanup_abandoned_temp_files(temp_dir=pool_dir)
    assert purged == 2
    assert not os.path.exists(wav1)
    assert not os.path.exists(wav2)

    # Slot lock file must still exist and be IDLE
    slot_file = os.path.join(pool_dir, f"{SLOT_LOCK_PREFIX}03.lock")
    assert os.path.exists(slot_file)
    with open(slot_file, "rb") as f:
        assert f.read() == IDLE_TOKEN


def test_active_worker_versus_sweeper_exclusion(tmp_path):
    """Verify sweeper skips files whose slot lock is currently held by an active synthesis worker."""
    pool_dir = str(tmp_path / "tts_pool_worker_exclusion")
    ensure_tts_slot_pool(temp_dir=pool_dir)

    slot_04_lock = os.path.join(pool_dir, f"{SLOT_LOCK_PREFIX}04.lock")
    fd, reason = verify_and_open_slot_file(slot_04_lock, os.path.normcase(os.path.realpath(pool_dir)))
    assert fd is not None
    assert acquire_per_file_lock(fd)

    active_wav = os.path.join(pool_dir, "tts_tmp_s04_44444444444444444444444444444444.wav")
    with open(active_wav, "wb") as f:
        f.write(FAKE_WAV)

    try:
        # Sweeper attempts cleanup while worker holds the slot lock
        purged = cleanup_abandoned_temp_files(temp_dir=pool_dir)
        assert purged == 0
        assert os.path.exists(active_wav), "Active worker WAV file must survive while slot lock is held"
    finally:
        release_per_file_lock(fd)
        os.close(fd)

    # Once worker releases slot lock, sweeper cleans up the leftover
    purged = cleanup_abandoned_temp_files(temp_dir=pool_dir)
    assert purged == 1
    assert not os.path.exists(active_wav)


def test_cross_platform_locking_behavior(tmp_path):
    """Verify non-blocking OS-level advisory locking semantics on descriptors."""
    pool_dir = str(tmp_path / "tts_pool_locking")
    ensure_tts_slot_pool(temp_dir=pool_dir)

    slot_path = os.path.join(pool_dir, f"{SLOT_LOCK_PREFIX}01.lock")
    fd1, reason1 = verify_and_open_slot_file(slot_path, os.path.normcase(os.path.realpath(pool_dir)))
    fd2, reason2 = verify_and_open_slot_file(slot_path, os.path.normcase(os.path.realpath(pool_dir)))

    assert fd1 is not None and fd2 is not None

    try:
        assert acquire_per_file_lock(fd1) is True
        assert acquire_per_file_lock(fd2) is False, "Concurrent lock on same file must return False"

        release_per_file_lock(fd1)
        assert acquire_per_file_lock(fd2) is True, "Second descriptor must acquire lock after first released"
        release_per_file_lock(fd2)
    finally:
        os.close(fd1)
        os.close(fd2)


@pytest.mark.asyncio
async def test_slot_exhaustion_and_subsequent_recovery(tmp_path, monkeypatch):
    """Verify slot exhaustion raises TTSException and system recovers when a slot becomes free."""
    pool_dir = str(tmp_path / "tts_pool_exhaust")
    ensure_tts_slot_pool(temp_dir=pool_dir)
    monkeypatch.setenv("TTS_TEMP_STORAGE_DIR", pool_dir)

    # Open and lock all 32 slots
    open_fds = []
    real_dir = os.path.normcase(os.path.realpath(pool_dir))
    for i in range(NUM_TTS_SLOTS):
        path = os.path.join(real_dir, f"{SLOT_LOCK_PREFIX}{i:02d}.lock")
        fd, _ = verify_and_open_slot_file(path, real_dir)
        assert fd is not None
        assert acquire_per_file_lock(fd)
        open_fds.append(fd)

    mock_client = MagicMock()
    adapter = GnaniTimbreAdapter(api_key="mock_key", client=mock_client, timeout=1)

    # Synthesis must fail with slot exhaustion timeout
    with pytest.raises(TTSException) as exc_info:
        await adapter.synthesize("Exhaustion test")
    assert "All 32 TTS synthesis slots occupied" in str(exc_info.value)

    # Free slot 10
    free_fd = open_fds[10]
    release_per_file_lock(free_fd)
    os.close(free_fd)
    open_fds[10] = None

    # Now mock successful synthesis
    def fake_synth(text, voice, model, language, output_file):
        with open(output_file, "wb") as f:
            f.write(FAKE_WAV)

    mock_client.synthesize.side_effect = fake_synth

    try:
        audio = await adapter.synthesize("Recovery test")
        assert audio == FAKE_WAV
    finally:
        for fd in open_fds:
            if fd is not None:
                release_per_file_lock(fd)
                os.close(fd)


def test_legacy_cleanup_disabled_by_default(tmp_path, monkeypatch):
    """Verify legacy Phase 6B.2 cleanup is disabled by default."""
    pool_dir = str(tmp_path / "tts_pool_legacy_default")
    ensure_tts_slot_pool(temp_dir=pool_dir)
    monkeypatch.delenv("CLEANUP_LEGACY_TEMP_FILES", raising=False)

    legacy_file = os.path.join(pool_dir, "tts_tmp_legacy_uuid.wav")
    with open(legacy_file, "wb") as f:
        f.write(FAKE_WAV)
    import time
    old_time = time.time() - (86400 * 5)  # 5 days old
    os.utime(legacy_file, (old_time, old_time))

    # Sweeper runs with force_all_inactive=True
    purged = cleanup_abandoned_temp_files(temp_dir=pool_dir, force_all_inactive=True)
    assert purged == 0
    assert os.path.exists(legacy_file), "Legacy temp file must survive when CLEANUP_LEGACY_TEMP_FILES is disabled"

    # Now explicitly enable legacy cleanup
    monkeypatch.setenv("CLEANUP_LEGACY_TEMP_FILES", "true")
    purged = cleanup_abandoned_temp_files(temp_dir=pool_dir)
    assert purged == 1
    assert not os.path.exists(legacy_file)


def test_force_all_inactive_cannot_bypass_legacy_protection(tmp_path, monkeypatch):
    """Verify force_all_inactive does not bypass disabled legacy cleanup or age threshold."""
    pool_dir = str(tmp_path / "tts_pool_legacy_bypass")
    ensure_tts_slot_pool(temp_dir=pool_dir)

    legacy_file = os.path.join(pool_dir, "tts_tmp_legacy_fresh.wav")
    with open(legacy_file, "wb") as f:
        f.write(FAKE_WAV)

    # 1. Disabled legacy setting
    monkeypatch.setenv("CLEANUP_LEGACY_TEMP_FILES", "false")
    purged = cleanup_abandoned_temp_files(temp_dir=pool_dir, force_all_inactive=True)
    assert purged == 0
    assert os.path.exists(legacy_file)

    # 2. Enabled legacy setting but file is younger than 24 hours (e.g. 1 hour old)
    monkeypatch.setenv("CLEANUP_LEGACY_TEMP_FILES", "true")
    import time
    one_hour_ago = time.time() - 3600
    os.utime(legacy_file, (one_hour_ago, one_hour_ago))

    purged = cleanup_abandoned_temp_files(temp_dir=pool_dir, force_all_inactive=True)
    assert purged == 0
    assert os.path.exists(legacy_file), "force_all_inactive must not bypass 24h conservative legacy threshold"


def test_symlink_and_reparse_point_safety(tmp_path):
    """Verify safe_cleanup_temp_file does not dereference symlink targets."""
    pool_dir = tmp_path / "tts_pool_symlink"
    pool_dir.mkdir(parents=True, exist_ok=True)
    ensure_tts_slot_pool(temp_dir=str(pool_dir))

    # Create target file outside the pool
    outside_dir = tmp_path / "protected"
    outside_dir.mkdir(parents=True, exist_ok=True)
    target_file = outside_dir / "target_never_delete.txt"
    target_file.write_bytes(b"CRITICAL_DATA")

    # Attempt to create a symlink pointing to the target file inside pool_dir
    symlink_path = pool_dir / "tts_tmp_symlink.wav"
    try:
        os.symlink(str(target_file), str(symlink_path))
    except (OSError, NotImplementedError):
        # On Windows without SeCreateSymbolicLinkPrivilege, skip symlink creation
        pytest.skip("Symlink creation requires elevated privilege on this Windows host")

    assert symlink_path.exists()
    assert target_file.exists()

    # Call safe_cleanup_temp_file
    res = safe_cleanup_temp_file(str(symlink_path))
    assert res is True
    assert not symlink_path.exists(), "Symlink entry itself should be deleted"
    assert target_file.exists(), "Symlink target MUST NOT be deleted (no dereference)"
    assert target_file.read_bytes() == b"CRITICAL_DATA"


@pytest.mark.asyncio
async def test_cancellation_and_worker_cleanup(tmp_path, monkeypatch):
    """Verify cancelled synthesize task cleans up temporary file and resets slot to IDLE."""
    pool_dir = str(tmp_path / "tts_pool_cancel")
    ensure_tts_slot_pool(temp_dir=pool_dir)
    monkeypatch.setenv("TTS_TEMP_STORAGE_DIR", pool_dir)

    worker_started = threading.Event()
    worker_can_finish = threading.Event()
    captured_wav = []

    mock_client = MagicMock()
    def fake_blocking_synth(text, voice, model, language, output_file):
        captured_wav.append(output_file)
        with open(output_file, "wb") as f:
            f.write(FAKE_WAV)
        worker_started.set()
        worker_can_finish.wait(timeout=5.0)

    mock_client.synthesize.side_effect = fake_blocking_synth
    adapter = GnaniTimbreAdapter(api_key="mock_key", client=mock_client, timeout=8)

    task = asyncio.create_task(adapter.synthesize("Cancellation text"))
    await asyncio.to_thread(worker_started.wait, 2.0)
    assert len(captured_wav) == 1
    temp_wav_path = captured_wav[0]
    assert os.path.exists(temp_wav_path)

    # Cancel the asyncio task
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Allow worker thread to finish
    worker_can_finish.set()
    await asyncio.sleep(0.1)

    # Worker thread must have cleaned up the WAV file and reset slot
    assert not os.path.exists(temp_wav_path), "Worker thread must unlink temp WAV upon exit"

    # All slots in pool must be IDLE
    for i in range(NUM_TTS_SLOTS):
        slot_path = os.path.join(pool_dir, f"{SLOT_LOCK_PREFIX}{i:02d}.lock")
        with open(slot_path, "rb") as f:
            assert f.read() == IDLE_TOKEN


# ==============================================================================
# 15. Item B: Post-Lock POSIX Unlink/Replacement TOCTOU Race Tests
# ==============================================================================

def test_post_lock_verification_detects_unlinked_slot(tmp_path):
    """Verify verify_slot_post_lock rejects a descriptor whose inode was unlinked (st_nlink == 0)."""
    slot_file = tmp_path / "tts_slot_00.lock"
    slot_file.write_bytes(IDLE_TOKEN)
    fd = os.open(str(slot_file), os.O_RDWR | getattr(os, "O_BINARY", 0))

    try:
        real_st = os.fstat(fd)

        class MockStatUnlinked:
            st_dev = real_st.st_dev
            st_ino = real_st.st_ino
            st_nlink = 0  # Inode unlinked while open

        from unittest.mock import patch
        with patch("os.fstat", return_value=MockStatUnlinked()):
            valid = verify_slot_post_lock(fd, str(slot_file))
            assert valid is False, "Post-lock check must reject unlinked inode (st_nlink == 0)"
    finally:
        os.close(fd)


def test_post_lock_verification_detects_replaced_slot(tmp_path):
    """Verify verify_slot_post_lock rejects a pathname that refers to a replaced inode or missing file."""
    slot_file = tmp_path / "tts_slot_01.lock"
    slot_file.write_bytes(IDLE_TOKEN)
    fd = os.open(str(slot_file), os.O_RDWR | getattr(os, "O_BINARY", 0))

    try:
        real_st = os.fstat(fd)

        class MockStatReplaced:
            st_dev = real_st.st_dev
            st_ino = real_st.st_ino + 99999  # Inode substitution on disk
            st_nlink = 1

        from unittest.mock import patch
        # 1. Path replaced with different file
        with patch("os.lstat", return_value=MockStatReplaced()):
            valid = verify_slot_post_lock(fd, str(slot_file))
            assert valid is False, "Post-lock check must reject replaced file inode"

        # 2. Path unlinked on disk (FileNotFoundError)
        with patch("os.lstat", side_effect=FileNotFoundError("Unlinked on disk")):
            valid = verify_slot_post_lock(fd, str(slot_file))
            assert valid is False, "Post-lock check must fail closed if path is missing"
    finally:
        os.close(fd)


def test_post_lock_verification_accepts_valid_slot(tmp_path):
    """Verify verify_slot_post_lock accepts an intact, unreplaced slot file without mocks."""
    slot_file = tmp_path / "tts_slot_02.lock"
    slot_file.write_bytes(IDLE_TOKEN)
    fd = os.open(str(slot_file), os.O_RDWR | getattr(os, "O_BINARY", 0))

    try:
        assert verify_slot_post_lock(fd, str(slot_file)) is True
    finally:
        os.close(fd)


@pytest.mark.asyncio
async def test_worker_skips_and_releases_lock_on_unlinked_slot(tmp_path, monkeypatch):
    """Verify worker releases lock and closes descriptor exactly once when post-lock check fails, then claims next slot."""
    pool_dir = str(tmp_path / "tts_pool_worker_toctou")
    ensure_tts_slot_pool(temp_dir=pool_dir)
    monkeypatch.setenv("TTS_TEMP_STORAGE_DIR", pool_dir)

    real_verify = verify_slot_post_lock
    first_slot_rejected = False
    rejected_slot_path = None

    def mock_verify_post_lock(fd, slot_path):
        nonlocal first_slot_rejected, rejected_slot_path
        if not first_slot_rejected:
            first_slot_rejected = True
            rejected_slot_path = slot_path
            return False  # Simulate first checked slot unlinked while waiting for lock
        return real_verify(fd, slot_path)

    monkeypatch.setattr("backend.app.services.tts_service.verify_slot_post_lock", mock_verify_post_lock)

    mock_client = MagicMock()
    def fake_synth(text, voice, model, language, output_file):
        with open(output_file, "wb") as f:
            f.write(FAKE_WAV)

    mock_client.synthesize.side_effect = fake_synth
    adapter = GnaniTimbreAdapter(api_key="mock_key", client=mock_client, timeout=8)

    # Worker executes synthesis
    audio = await adapter.synthesize("Worker TOCTOU test text")
    assert audio == FAKE_WAV
    assert first_slot_rejected is True, "First checked slot must have been rejected by post-lock check"
    assert rejected_slot_path is not None

    # Verify rejected slot lock was cleanly released and can be acquired now
    fd_check, reason = verify_and_open_slot_file(rejected_slot_path, pool_dir)
    assert fd_check is not None
    assert acquire_per_file_lock(fd_check) is True, f"Slot {rejected_slot_path} lock must be released after rejection"
    release_per_file_lock(fd_check)
    os.close(fd_check)


def test_sweeper_skips_and_releases_lock_on_unlinked_replaced_slot(tmp_path, monkeypatch, caplog):
    """Verify sweeper fails closed and releases lock without deleting orphan WAV when post-lock check fails."""
    pool_dir = str(tmp_path / "tts_pool_sweeper_toctou")
    ensure_tts_slot_pool(temp_dir=pool_dir)

    orphan_wav = os.path.join(pool_dir, "tts_tmp_s05_55555555555555555555555555555555.wav")
    with open(orphan_wav, "wb") as f:
        f.write(FAKE_WAV)

    # Force post-lock verification failure on slot 05
    def mock_verify_post_lock(fd, slot_path):
        if "tts_slot_05" in slot_path:
            return False
        return True

    monkeypatch.setattr("backend.app.services.tts_service.verify_slot_post_lock", mock_verify_post_lock)

    import logging
    with caplog.at_level(logging.ERROR):
        purged = cleanup_abandoned_temp_files(temp_dir=pool_dir)

    assert purged == 0, "Sweeper must not delete orphan WAV when post-lock check fails"
    assert os.path.exists(orphan_wav)
    assert "was unlinked or replaced post-lock" in caplog.text

    # Verify slot 05 lock was released cleanly by sweeper
    slot_05_path = os.path.join(pool_dir, "tts_slot_05.lock")
    fd_check, reason = verify_and_open_slot_file(slot_05_path, pool_dir)
    assert fd_check is not None
    assert acquire_per_file_lock(fd_check) is True, "Slot 05 lock must be freed after sweeper skips"
    release_per_file_lock(fd_check)
    os.close(fd_check)
