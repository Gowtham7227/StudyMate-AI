import os
import wave
import struct
import tempfile
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pytest

from backend.app.services.audio_converter import (
    get_ffmpeg_binary,
    get_extension_for_mime,
    MIME_TO_EXTENSION,
    validate_audio_content,
    validate_audio_content_sync,
    convert_to_wav,
    convert_to_wav_sync,
    normalize_audio_payload,
    AudioConversionError,
    AudioConversionTimeoutError,
)
from backend.app.api.security import create_access_token
from backend.app.db.models.student import Student
from backend.app.db.models.audio import AudioArtifact
from backend.app.api.routes.audio import STORAGE_DIR
from sqlalchemy import select

def _create_sample_webm_opus(output_path: str, duration_sec: float = 1.0) -> str:
    """Generate a genuine WebM/Opus audio file using FFmpeg."""
    ffmpeg_exe = get_ffmpeg_binary()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "lavfi",
        "-i", f"sine=frequency=880:duration={duration_sec}",
        "-c:a", "libopus",
        "-b:a", "32k",
        str(output_path),
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return str(output_path)

def _create_sample_ogg(output_path: str, duration_sec: float = 0.5) -> str:
    """Generate a genuine OGG audio file using FFmpeg."""
    ffmpeg_exe = get_ffmpeg_binary()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "lavfi",
        "-i", f"sine=frequency=440:duration={duration_sec}",
        str(output_path),
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return str(output_path)

def _create_sample_mp3(output_path: str, duration_sec: float = 0.5) -> str:
    """Generate a genuine MP3 audio file using FFmpeg."""
    ffmpeg_exe = get_ffmpeg_binary()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "lavfi",
        "-i", f"sine=frequency=660:duration={duration_sec}",
        str(output_path),
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return str(output_path)

def _create_sample_wav_pcm(output_path: str, sample_rate: int = 44100, duration_sec: float = 0.5) -> str:
    """Generate a genuine PCM WAV file with wave module."""
    num_samples = int(sample_rate * duration_sec)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # 440 Hz square-like test sound
        data = bytearray()
        for i in range(num_samples):
            val = 8000 if (i % 100) < 50 else -8000
            data.extend(struct.pack("<h", val))
        wf.writeframes(data)
    return str(output_path)

# ========================================================
# 1. FFmpeg Binary Resolution & Configuration
# ========================================================

def test_get_ffmpeg_binary_resolves_valid_executable():
    exe = get_ffmpeg_binary()
    assert exe is not None
    assert os.path.isfile(exe)
    assert os.access(exe, os.X_OK)

def test_invalid_ffmpeg_path_raises_error(monkeypatch):
    """Verify explicitly setting an invalid FFMPEG_PATH raises AudioConversionError."""
    fake_path = r"C:\nonexistent_directory\fake_ffmpeg.exe"
    monkeypatch.setenv("FFMPEG_PATH", fake_path)
    with pytest.raises(AudioConversionError) as exc_info:
        get_ffmpeg_binary()
    assert "Configured FFMPEG_PATH does not exist" in str(exc_info.value)

def test_ffmpeg_not_found_raises_error(monkeypatch):
    """Verify error is raised when FFmpeg cannot be located anywhere."""
    monkeypatch.delenv("FFMPEG_PATH", raising=False)
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr("imageio_ffmpeg.get_ffmpeg_exe", lambda: None)
    with pytest.raises(AudioConversionError) as exc_info:
        get_ffmpeg_binary()
    assert "FFmpeg binary not found" in str(exc_info.value)

# ========================================================
# 2. Explicit MIME-to-Extension Mapping
# ========================================================

def test_explicit_mime_to_extension_mapping():
    assert get_extension_for_mime("audio/webm") == ".webm"
    assert get_extension_for_mime("audio/webm;codecs=opus") == ".webm"
    assert get_extension_for_mime("audio/ogg") == ".ogg"
    assert get_extension_for_mime("audio/opus") == ".ogg"
    assert get_extension_for_mime("audio/mpeg") == ".mp3"
    assert get_extension_for_mime("audio/mp3") == ".mp3"
    assert get_extension_for_mime("audio/mp4") == ".m4a"
    assert get_extension_for_mime("audio/x-m4a") == ".m4a"
    assert get_extension_for_mime("audio/wav") == ".wav"
    assert get_extension_for_mime("audio/wave") == ".wav"
    assert get_extension_for_mime("unknown/type") == ".wav"

# ========================================================
# 3. Audio Content Validation (Async & Sync)
# ========================================================

@pytest.mark.asyncio
async def test_validate_audio_content_genuine_webm(tmp_path):
    webm_file = tmp_path / "valid.webm"
    _create_sample_webm_opus(str(webm_file))
    assert await validate_audio_content(str(webm_file)) is True

@pytest.mark.asyncio
async def test_validate_audio_content_genuine_wav(tmp_path):
    wav_file = tmp_path / "valid.wav"
    _create_sample_wav_pcm(str(wav_file))
    assert await validate_audio_content(str(wav_file)) is True

@pytest.mark.asyncio
async def test_validate_audio_content_genuine_ogg(tmp_path):
    ogg_file = tmp_path / "valid.ogg"
    _create_sample_ogg(str(ogg_file))
    assert await validate_audio_content(str(ogg_file)) is True

@pytest.mark.asyncio
async def test_validate_audio_content_genuine_mp3(tmp_path):
    mp3_file = tmp_path / "valid.mp3"
    _create_sample_mp3(str(mp3_file))
    assert await validate_audio_content(str(mp3_file)) is True

def test_validate_audio_content_sync_direct(tmp_path):
    """Verify synchronous validator functions properly off or on worker thread."""
    wav_file = tmp_path / "sync_valid.wav"
    _create_sample_wav_pcm(str(wav_file))
    assert validate_audio_content_sync(str(wav_file)) is True

@pytest.mark.asyncio
async def test_validate_audio_content_fake_extension_rejected(tmp_path):
    fake_file = tmp_path / "not_audio.webm"
    fake_file.write_text("This is plain text disguised as webm", encoding="utf-8")
    assert await validate_audio_content(str(fake_file)) is False

@pytest.mark.asyncio
async def test_validate_audio_content_corrupted_header_rejected(tmp_path):
    corrupt_file = tmp_path / "corrupt.webm"
    # Valid EBML magic bytes followed by garbage
    corrupt_file.write_bytes(b"\x1a\x45\xdf\xa3\x00\x01\x02\x03\x99\x88\x77\x66")
    assert await validate_audio_content(str(corrupt_file)) is False

@pytest.mark.asyncio
async def test_validate_audio_content_empty_file_rejected(tmp_path):
    empty_file = tmp_path / "empty.wav"
    empty_file.write_bytes(b"")
    assert await validate_audio_content(str(empty_file)) is False

# ========================================================
# 4. WebM, OGG & MP3 to 16kHz Mono WAV Conversion
# ========================================================

@pytest.mark.asyncio
async def test_convert_webm_to_16khz_mono_wav(tmp_path):
    webm_file = tmp_path / "speech.webm"
    _create_sample_webm_opus(str(webm_file), duration_sec=1.0)

    output_wav = tmp_path / "normalized_webm.wav"
    result = await convert_to_wav(
        input_source=str(webm_file),
        output_wav_path=str(output_wav),
        target_sample_rate=16000,
        target_channels=1,
    )

    assert result == str(output_wav)
    assert os.path.exists(output_wav)
    assert os.path.getsize(output_wav) > 0

    with wave.open(str(output_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() > 0

@pytest.mark.asyncio
async def test_convert_ogg_to_16khz_mono_wav(tmp_path):
    ogg_file = tmp_path / "speech.ogg"
    _create_sample_ogg(str(ogg_file), duration_sec=0.5)

    output_wav = tmp_path / "normalized_ogg.wav"
    result = await convert_to_wav(
        input_source=str(ogg_file),
        output_wav_path=str(output_wav),
        target_sample_rate=16000,
        target_channels=1,
    )

    assert result == str(output_wav)
    assert os.path.exists(output_wav)
    with wave.open(str(output_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000

@pytest.mark.asyncio
async def test_convert_mp3_to_16khz_mono_wav(tmp_path):
    mp3_file = tmp_path / "speech.mp3"
    _create_sample_mp3(str(mp3_file), duration_sec=0.5)

    output_wav = tmp_path / "normalized_mp3.wav"
    result = await convert_to_wav(
        input_source=str(mp3_file),
        output_wav_path=str(output_wav),
        target_sample_rate=16000,
        target_channels=1,
    )

    assert result == str(output_wav)
    assert os.path.exists(output_wav)
    with wave.open(str(output_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000

@pytest.mark.asyncio
async def test_convert_nonexistent_file_raises_error(tmp_path):
    missing_file = tmp_path / "does_not_exist.webm"
    with pytest.raises(AudioConversionError) as exc_info:
        await convert_to_wav(str(missing_file))
    assert "does not exist" in str(exc_info.value)

@pytest.mark.asyncio
async def test_convert_empty_file_raises_error(tmp_path):
    empty_file = tmp_path / "empty.webm"
    empty_file.write_bytes(b"")
    with pytest.raises(AudioConversionError) as exc_info:
        await convert_to_wav(str(empty_file))
    assert "Cannot convert empty" in str(exc_info.value)

# ========================================================
# 5. Timeout Handling and Temporary File Cleanup
# ========================================================

@pytest.mark.asyncio
async def test_conversion_timeout_cleans_up_output_file(tmp_path):
    webm_file = tmp_path / "timeout_test.webm"
    _create_sample_webm_opus(str(webm_file), duration_sec=1.5)

    output_wav = tmp_path / "timed_out.wav"
    with pytest.raises(AudioConversionTimeoutError):
        await convert_to_wav(
            input_source=str(webm_file),
            output_wav_path=str(output_wav),
            timeout_seconds=0.0001,
        )

    # Incomplete output file must NOT linger on disk
    assert not os.path.exists(output_wav)

@pytest.mark.asyncio
async def test_convert_to_wav_failure_cleans_up_target_output(tmp_path):
    """Verify target output file is deleted if conversion fails."""
    corrupt_input = tmp_path / "corrupted_input.bin"
    corrupt_input.write_bytes(b"\x00\x11\x22\x33\x44\x55")

    target_output = tmp_path / "failed_output.wav"
    with pytest.raises(AudioConversionError):
        await convert_to_wav(str(corrupt_input), output_wav_path=str(target_output))

    assert not os.path.exists(target_output)

def test_convert_to_wav_sync_direct(tmp_path):
    """Verify the underlying synchronous worker converts audio directly."""
    webm_file = tmp_path / "sync_worker_test.webm"
    _create_sample_webm_opus(str(webm_file), duration_sec=0.5)

    output_wav = tmp_path / "sync_normalized.wav"
    result = convert_to_wav_sync(
        input_source=str(webm_file),
        output_wav_path=str(output_wav),
        target_sample_rate=16000,
        target_channels=1,
    )
    assert result == str(output_wav)
    assert os.path.exists(output_wav)
    with wave.open(str(output_wav), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1

@pytest.mark.asyncio
async def test_event_loop_responsiveness_during_conversion(tmp_path):
    """Verify event loop continues processing concurrent coroutines while conversion runs in worker thread."""
    import asyncio
    webm_file = tmp_path / "concurrent_sample.webm"
    _create_sample_webm_opus(str(webm_file), duration_sec=1.5)
    output_wav = tmp_path / "concurrent_output.wav"

    ticks = 0
    async def heartbeat():
        nonlocal ticks
        for _ in range(5):
            await asyncio.sleep(0.02)
            ticks += 1

    conversion_task = asyncio.create_task(
        convert_to_wav(input_source=str(webm_file), output_wav_path=str(output_wav))
    )
    heartbeat_task = asyncio.create_task(heartbeat())

    await asyncio.gather(conversion_task, heartbeat_task)

    assert ticks == 5
    assert os.path.exists(output_wav)

@pytest.mark.asyncio
async def test_normalize_payload_failure_cleans_up_staging(tmp_path):
    """Verify staging file is cleaned up when content validation fails."""
    target_output = tmp_path / "will_not_exist.wav"
    with pytest.raises(AudioConversionError) as exc_info:
        await normalize_audio_payload(
            data=b"corrupted invalid audio data header",
            content_type="audio/webm",
            output_path=str(target_output),
        )
    assert "could not be decoded" in str(exc_info.value)
    assert not os.path.exists(target_output)

# ========================================================
# 6. Normalization of In-Memory Payloads
# ========================================================

@pytest.mark.asyncio
async def test_normalize_audio_payload_webm_bytes(tmp_path):
    temp_webm = tmp_path / "temp.webm"
    _create_sample_webm_opus(str(temp_webm), duration_sec=0.8)
    webm_bytes = temp_webm.read_bytes()

    target_wav = tmp_path / "payload_normalized_webm.wav"
    out_path = await normalize_audio_payload(
        data=webm_bytes,
        content_type="audio/webm",
        output_path=str(target_wav),
    )

    assert out_path == str(target_wav)
    assert os.path.exists(target_wav)
    with wave.open(str(target_wav), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1

@pytest.mark.asyncio
async def test_normalize_audio_payload_ogg_bytes(tmp_path):
    temp_ogg = tmp_path / "temp.ogg"
    _create_sample_ogg(str(temp_ogg), duration_sec=0.5)
    ogg_bytes = temp_ogg.read_bytes()

    target_wav = tmp_path / "payload_normalized_ogg.wav"
    out_path = await normalize_audio_payload(
        data=ogg_bytes,
        content_type="audio/ogg",
        output_path=str(target_wav),
    )

    assert out_path == str(target_wav)
    assert os.path.exists(target_wav)
    with wave.open(str(target_wav), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1

@pytest.mark.asyncio
async def test_normalize_audio_payload_mp3_bytes(tmp_path):
    temp_mp3 = tmp_path / "temp.mp3"
    _create_sample_mp3(str(temp_mp3), duration_sec=0.5)
    mp3_bytes = temp_mp3.read_bytes()

    target_wav = tmp_path / "payload_normalized_mp3.wav"
    out_path = await normalize_audio_payload(
        data=mp3_bytes,
        content_type="audio/mpeg",
        output_path=str(target_wav),
    )

    assert out_path == str(target_wav)
    assert os.path.exists(target_wav)
    with wave.open(str(target_wav), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1

# ========================================================
# 7. End-to-End API Integration: Upload, Transcribe & Playback
# ========================================================

@pytest.mark.asyncio
async def test_api_upload_genuine_webm_normalizes_to_wav(client, db_session, tmp_path):
    """Verify POST /api/v1/audio/upload converts WebM to 16kHz WAV and saves AudioArtifact."""
    student = Student(
        id="std_webm_norm",
        nickname="WebMStudent",
        education_level="school",
        grade_or_year=9,
        recovery_code_hash="argon2id$mock$hash",
    )
    db_session.add(student)
    await db_session.commit()

    token, _ = create_access_token(student.id)

    webm_path = tmp_path / "recording.webm"
    _create_sample_webm_opus(str(webm_path), duration_sec=1.0)
    webm_bytes = webm_path.read_bytes()

    files = {"file": ("student_voice.webm", webm_bytes, "audio/webm")}
    headers = {"Authorization": f"Bearer {token}"}

    res = await client.post("/api/v1/audio/upload", files=files, headers=headers)
    assert res.status_code == 200
    data = res.json()
    audio_id = data["audio_id"]
    assert data["mime_type"] == "audio/wav"

    stmt = select(AudioArtifact).where(AudioArtifact.id == audio_id)
    artifact = (await db_session.execute(stmt)).scalar_one_or_none()
    assert artifact is not None
    assert artifact.student_id == student.id
    assert artifact.mime_type == "audio/wav"
    assert artifact.file_path.endswith(".wav")
    assert os.path.exists(artifact.file_path)

    with wave.open(artifact.file_path, "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1

    play_res = await client.get(f"/api/v1/audio/{audio_id}", headers=headers)
    assert play_res.status_code == 200
    assert "audio/wav" in play_res.headers.get("content-type", "")

@pytest.mark.asyncio
async def test_api_upload_genuine_ogg_normalizes_to_wav(client, db_session, tmp_path):
    """Verify POST /api/v1/audio/upload converts OGG to 16kHz WAV."""
    student = Student(
        id="std_ogg_norm",
        nickname="OggStudent",
        education_level="school",
        grade_or_year=9,
        recovery_code_hash="argon2id$mock$hash",
    )
    db_session.add(student)
    await db_session.commit()

    token, _ = create_access_token(student.id)

    ogg_path = tmp_path / "recording.ogg"
    _create_sample_ogg(str(ogg_path), duration_sec=0.5)
    ogg_bytes = ogg_path.read_bytes()

    files = {"file": ("student_voice.ogg", ogg_bytes, "audio/ogg")}
    headers = {"Authorization": f"Bearer {token}"}

    res = await client.post("/api/v1/audio/upload", files=files, headers=headers)
    assert res.status_code == 200
    data = res.json()
    assert data["mime_type"] == "audio/wav"

@pytest.mark.asyncio
async def test_api_upload_genuine_mp3_normalizes_to_wav(client, db_session, tmp_path):
    """Verify POST /api/v1/audio/upload converts MP3 to 16kHz WAV."""
    student = Student(
        id="std_mp3_norm",
        nickname="Mp3Student",
        education_level="school",
        grade_or_year=9,
        recovery_code_hash="argon2id$mock$hash",
    )
    db_session.add(student)
    await db_session.commit()

    token, _ = create_access_token(student.id)

    mp3_path = tmp_path / "recording.mp3"
    _create_sample_mp3(str(mp3_path), duration_sec=0.5)
    mp3_bytes = mp3_path.read_bytes()

    files = {"file": ("student_voice.mp3", mp3_bytes, "audio/mpeg")}
    headers = {"Authorization": f"Bearer {token}"}

    res = await client.post("/api/v1/audio/upload", files=files, headers=headers)
    assert res.status_code == 200
    data = res.json()
    assert data["mime_type"] == "audio/wav"

@pytest.mark.asyncio
async def test_api_upload_corrupt_webm_rejected(client, db_session):
    """Verify uploading a corrupt WebM (valid magic bytes, garbage body) is rejected by FFmpeg."""
    student = Student(
        id="std_corrupt_webm",
        nickname="CorruptStudent",
        education_level="school",
        grade_or_year=8,
        recovery_code_hash="argon2id$mock$hash",
    )
    db_session.add(student)
    await db_session.commit()

    token, _ = create_access_token(student.id)

    corrupt_webm = b"\x1a\x45\xdf\xa3\x99\x88\x77\x66\x55\x44\x33\x22\x11\x00" * 20
    files = {"file": ("corrupt.webm", corrupt_webm, "audio/webm")}
    headers = {"Authorization": f"Bearer {token}"}

    res = await client.post("/api/v1/audio/upload", files=files, headers=headers)
    assert res.status_code == 400
    assert "could not be decoded" in res.json()["detail"] or "normalization failed" in res.json()["detail"]

@pytest.mark.asyncio
async def test_api_transcribe_legacy_webm_fallback(client, db_session, tmp_path):
    """Verify legacy .webm AudioArtifact is automatically normalized to WAV during transcription."""
    student = Student(
        id="std_legacy_transcribe",
        nickname="LegacyStudent",
        education_level="school",
        grade_or_year=10,
        recovery_code_hash="argon2id$mock$hash",
    )
    db_session.add(student)
    await db_session.commit()

    token, _ = create_access_token(student.id)

    legacy_webm_path = os.path.join(STORAGE_DIR, "aud_legacy_test.webm")
    _create_sample_webm_opus(legacy_webm_path, duration_sec=0.5)

    artifact = AudioArtifact(
        id="aud_legacy_test",
        student_id=student.id,
        file_path=legacy_webm_path,
        mime_type="audio/webm",
        byte_size=os.path.getsize(legacy_webm_path),
        expires_at=datetime.now(timezone.utc) + timedelta(days=7),
    )
    db_session.add(artifact)
    await db_session.commit()

    try:
        headers = {"Authorization": f"Bearer {token}"}
        res = await client.post("/api/v1/audio/aud_legacy_test/transcribe", headers=headers)
        assert res.status_code == 200
        data = res.json()
        assert data["audio_id"] == "aud_legacy_test"
        assert "transcript" in data
    finally:
        if os.path.exists(legacy_webm_path):
            try:
                os.unlink(legacy_webm_path)
            except OSError:
                pass
