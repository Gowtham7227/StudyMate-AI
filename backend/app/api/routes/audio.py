import logging
import os
import uuid
import tempfile
from datetime import datetime, timezone, timedelta
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Request, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.config import format_client_error, make_correlation_id, sanitize_error_for_log
from backend.app.db.models.student import Student
from backend.app.db.models.audio import AudioArtifact
from backend.app.api.security import get_db, get_current_student
from backend.app.api.rate_limiter import (
    RateLimiter,
    StudentRateLimiter,
    acquire_ai_concurrency_slot,
    stt_provider_quota,
    tts_provider_quota,
)
from backend.app.services.audio_cleanup_service import (
    AudioCleanupService,
    is_safe_audio_path,
    safe_delete_audio_file,
    create_exclusive_audio_file,
    reserve_exclusive_audio_path,
    safe_commit_audio_artifact,
)
from backend.app.services.audio_storage import (
    AudioStorageProvider,
    LocalAudioStorageProvider,
    StorageAccessDeniedError,
    StorageNotFoundError,
    extension_from_content_type,
    get_audio_storage_provider,
)
from backend.app.services.audio_converter import (
    normalize_audio_payload,
    convert_to_wav,
    validate_audio_content,
    AudioConversionError,
    AudioConversionTimeoutError,
)

logger = logging.getLogger("uvicorn.error")

router = APIRouter(prefix="/audio", tags=["Audio"])

MAX_AUDIO_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_MIME_TYPES = {
    "audio/wav", "audio/wave", "audio/x-wav",
    "audio/webm", "audio/ogg",
    "audio/mpeg", "audio/mp3",
    "audio/mp4", "audio/x-m4a",
}

STORAGE_DIR = os.getenv("AUDIO_STORAGE_DIR", tempfile.gettempdir())
_DEFAULT_STORAGE_DIR = STORAGE_DIR


def _get_audio_storage(request: Optional[Request] = None) -> AudioStorageProvider:
    """Resolve active AudioStorageProvider, respecting test overrides on STORAGE_DIR and app.state."""
    if STORAGE_DIR != _DEFAULT_STORAGE_DIR:
        return get_audio_storage_provider(storage_dir=STORAGE_DIR)
    if request is not None:
        app_obj = getattr(request, "app", None)
        state_obj = getattr(app_obj, "state", None)
        injected = getattr(state_obj, "audio_storage", None) if state_obj is not None else None
        if injected is not None:
            return injected
    return get_audio_storage_provider(storage_dir=STORAGE_DIR)


async def _materialize_stream_to_temp(
    storage: AudioStorageProvider,
    object_key: str,
    suffix: str = ".wav",
) -> str:
    """Stream object payload into a private temporary file for external CLI tools (e.g. FFmpeg/STT)."""
    _, stream_iter = await storage.open_stream(object_key)
    tmp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_path = tmp_file.name
    try:
        async for chunk in stream_iter:
            if chunk:
                tmp_file.write(chunk)
        tmp_file.flush()
        os.fsync(tmp_file.fileno())
        tmp_file.close()
        return tmp_path
    except Exception:
        try:
            tmp_file.close()
        except OSError:
            pass
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
upload_limiter = RateLimiter(
    "audio_upload",
    limit=30,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_AUDIO_UPLOAD_IP_PER_MIN",
)
upload_student_limiter = StudentRateLimiter(
    "audio_upload",
    limit=30,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_AUDIO_UPLOAD_PER_MIN",
)
transcribe_ip_limiter = RateLimiter(
    "audio_transcribe_ip",
    limit=120,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_AUDIO_TRANSCRIBE_IP_PER_MIN",
)
transcribe_student_limiter = StudentRateLimiter(
    "audio_transcribe",
    limit=30,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_AUDIO_TRANSCRIBE_PER_MIN",
)
synth_ip_limiter = RateLimiter(
    "audio_synth_ip",
    limit=120,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_AUDIO_SYNTH_IP_PER_MIN",
)
synth_student_limiter = StudentRateLimiter(
    "audio_synth",
    limit=30,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_AUDIO_SYNTH_PER_MIN",
)

class TranscribeResponse(BaseModel):
    audio_id: str
    transcript: str
    language: Optional[str] = None

class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1)
    language: Optional[str] = None

class SynthesizeResponse(BaseModel):
    audio_id: str
    audio_url: str
    byte_size: int
    mime_type: str

def validate_audio_magic_bytes(data: bytes, content_type: str) -> bool:
    """
    Validate binary magic bytes signature to ensure uploaded payload is authentic audio.
    """
    if len(data) < 4:
        return False
    # WAV: starts with RIFF and contains WAVE at offset 8
    if "wav" in content_type:
        return data[:4] == b"RIFF" and (len(data) < 12 or data[8:12] == b"WAVE")
    # WebM / Matroska EBML: \x1a\x45\xdf\xa3
    if "webm" in content_type:
        return data[:4] == b"\x1a\x45\xdf\xa3"
    # Ogg: OggS
    if "ogg" in content_type:
        return data[:4] == b"OggS"
    # MP3: ID3 or frame sync (0xFF 0xFB/F3/F2)
    if "mp3" in content_type or "mpeg" in content_type:
        return data[:3] == b"ID3" or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)
    # MP4 / M4A: ftyp box at offset 4
    if "mp4" in content_type or "m4a" in content_type:
        return len(data) >= 8 and data[4:8] == b"ftyp"
    return False

@router.post("/upload")
async def upload_audio(
    request: Request,
    file: UploadFile = File(...),
    transcribe: bool = Query(default=False),
    _limiter: None = Depends(upload_limiter),
    current_student: Student = Depends(get_current_student),
    _student_limiter: None = Depends(upload_student_limiter),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload and validate an audio artifact.
    Enforces 5MB size limit, content-type checks, magic byte verification, and student ownership.
    Optionally transcribes audio via Gnani Prisma STT if transcribe=True.
    """
    raw_content_type = (file.content_type or "audio/wav").lower()
    base_content_type = raw_content_type.split(";")[0].strip()
    if base_content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported audio format: {raw_content_type}. Allowed: WAV, WebM, MP3, OGG, M4A.",
        )

    # Read audio with chunked size limit check
    data = bytearray()
    chunk_size = 1024 * 64  # 64 KB
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > MAX_AUDIO_SIZE_BYTES:
            raise HTTPException(
                status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
                detail="Audio file exceeds 5MB size limit.",
            )

    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Empty audio file provided.")

    # Validate audio magic bytes
    if not validate_audio_magic_bytes(bytes(data), base_content_type):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid audio signature: file content does not match audio format.",
        )

    storage = _get_audio_storage(request)
    use_structured = storage.uses_opaque_db_keys
    audio_id = f"aud_{uuid.uuid4().hex[:12]}"
    is_webm_or_non_wav = (
        "webm" in base_content_type
        or "ogg" in base_content_type
        or "mp3" in base_content_type
        or "mpeg" in base_content_type
        or "mp4" in base_content_type
        or "m4a" in base_content_type
        or data[:4] == b"\x1a\x45\xdf\xa3"
    )

    if is_webm_or_non_wav:
        staging_path = None
        is_local_provider = isinstance(storage, LocalAudioStorageProvider)
        if is_local_provider:
            try:
                staging_path = storage.allocate_staging_path(extension=".wav")
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to allocate storage path for audio upload.",
                ) from e
        else:
            tmp_stage = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp_stage.close()
            staging_path = tmp_stage.name

        try:
            await normalize_audio_payload(
                data=bytes(data),
                content_type=base_content_type,
                output_path=staging_path,
            )
            if is_local_provider:
                audio_id, object_key, obj_meta = await storage.publish_staging_exclusive(
                    staging_path=staging_path,
                    artifact_id=audio_id,
                    extension=".wav",
                    content_type="audio/wav",
                    media_kind="audio",
                    student_scope=current_student.id,
                    structured=use_structured,
                )
            else:
                with open(staging_path, "rb") as norm_f:
                    normalized_bytes = norm_f.read()
                audio_id, object_key, obj_meta = await storage.put_exclusive(
                    artifact_id=audio_id,
                    data=normalized_bytes,
                    extension=".wav",
                    content_type="audio/wav",
                    media_kind="audio",
                    student_scope=current_student.id,
                    structured=use_structured,
                )
        except AudioConversionTimeoutError:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Audio normalization timed out.",
            )
        except AudioConversionError as e:
            corr_id = make_correlation_id()
            logger.warning("Audio normalization error [ref=%s]: %s", corr_id, sanitize_error_for_log(e))
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=format_client_error("Audio normalization failed. Please provide valid audio input.", corr_id),
            )
        finally:
            if staging_path and os.path.exists(staging_path):
                if is_local_provider:
                    storage._safe_unlink_staging(staging_path)
                else:
                    try:
                        os.unlink(staging_path)
                    except OSError:
                        pass

        artifact_mime = "audio/wav"
        artifact_bytes = obj_meta.byte_size
    else:
        # Standard WAV input: stage and publish atomically under exclusive object key
        try:
            audio_id, object_key, obj_meta = await storage.put_exclusive(
                artifact_id=audio_id,
                data=bytes(data),
                extension=".wav",
                content_type="audio/wav",
                media_kind="audio",
                student_scope=current_student.id,
                structured=use_structured,
            )
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to save audio artifact.",
            ) from e
        artifact_mime = "audio/wav"
        artifact_bytes = obj_meta.byte_size

    db_ref = storage.db_reference_for_key(object_key)
    expires_at = datetime.now(timezone.utc) + timedelta(days=7)
    audio_artifact = AudioArtifact(
        id=audio_id,
        student_id=current_student.id,
        file_path=db_ref,
        mime_type=artifact_mime,
        byte_size=artifact_bytes,
        expires_at=expires_at,
    )
    await safe_commit_audio_artifact(db, audio_artifact, db_ref, STORAGE_DIR, storage_provider=storage)

    transcript = None
    if transcribe:
        stt_svc = getattr(request.app.state, "stt_service", None)
        if stt_svc:
            await stt_provider_quota.check(db)
            async with acquire_ai_concurrency_slot("stt", max_concurrency=16, env_var="MAX_CONCURRENT_STT_PER_WORKER"):
                temp_stt_file = None
                try:
                    stt_input = storage.get_local_path_if_supported(object_key)
                    if stt_input is None:
                        temp_stt_file = await _materialize_stream_to_temp(storage, object_key, suffix=".wav")
                        stt_input = temp_stt_file
                    transcript = await stt_svc.transcribe(stt_input, lang_hints=["te-IN", "en-IN"])
                except Exception:
                    transcript = ""
                finally:
                    if temp_stt_file and os.path.exists(temp_stt_file):
                        try:
                            os.unlink(temp_stt_file)
                        except OSError:
                            pass

    resp = {
        "audio_id": audio_artifact.id,
        "byte_size": audio_artifact.byte_size,
        "mime_type": audio_artifact.mime_type,
    }
    if transcribe:
        resp["transcript"] = transcript or ""
    return resp

@router.post("/{audio_id}/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(
    audio_id: str,
    request: Request,
    _ip_limiter: None = Depends(transcribe_ip_limiter),
    current_student: Student = Depends(get_current_student),
    _student_limiter: None = Depends(transcribe_student_limiter),
    db: AsyncSession = Depends(get_db),
):
    """
    Transcribe an uploaded audio artifact using Gnani Prisma STT adapter.
    Enforces student ownership and boundary safety.
    """
    stmt = select(AudioArtifact).where(
        AudioArtifact.id == audio_id,
        AudioArtifact.student_id == current_student.id,
    )
    res = await db.execute(stmt)
    audio = res.scalar_one_or_none()

    if not audio:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audio artifact not found or access denied.",
        )

    storage = _get_audio_storage(request)
    try:
        object_key = storage.key_from_db_reference(audio.file_path)
    except StorageAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access to audio path denied.",
        )

    try:
        await storage.get_metadata(object_key)
    except StorageNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audio file missing from storage.",
        )
    except StorageAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access to audio path denied.",
        )

    stt_svc = getattr(request.app.state, "stt_service", None)
    if not stt_svc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Speech-to-text service is currently unavailable.",
        )

    temp_source_file = None
    temp_transcribe_wav = None
    try:
        input_audio_path = storage.get_local_path_if_supported(object_key)
        if input_audio_path is None:
            ext = extension_from_content_type(audio.mime_type, fallback=".wav")
            if object_key.lower().endswith(".webm") or (audio.mime_type and "webm" in audio.mime_type):
                ext = ".webm"
            temp_source_file = await _materialize_stream_to_temp(storage, object_key, suffix=ext)
            input_audio_path = temp_source_file

        if object_key.lower().endswith(".webm") or (audio.mime_type and "webm" in audio.mime_type):
            try:
                temp_transcribe_wav = await convert_to_wav(input_audio_path)
                input_audio_path = temp_transcribe_wav
            except Exception as e:
                corr_id = make_correlation_id()
                logger.warning("WebM transcription normalization failed [ref=%s]: %s", corr_id, sanitize_error_for_log(e))
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=format_client_error("Failed to normalize WebM audio for transcription.", corr_id),
                )

        await stt_provider_quota.check(db)

        async with acquire_ai_concurrency_slot("stt", max_concurrency=16, env_var="MAX_CONCURRENT_STT_PER_WORKER"):
            transcript = await stt_svc.transcribe(input_audio_path, lang_hints=["te-IN", "en-IN"])
        return TranscribeResponse(
            audio_id=audio.id,
            transcript=transcript or "",
            language=current_student.preferred_language,
        )
    except HTTPException:
        raise
    except Exception as e:
        corr_id = make_correlation_id()
        logger.error("STT transcription error [ref=%s]: %s", corr_id, sanitize_error_for_log(e))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=format_client_error("STT transcription failed. Please try again later.", corr_id),
        )
    finally:
        for tmp_path in (temp_transcribe_wav, temp_source_file):
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

@router.post("/synthesize", response_model=SynthesizeResponse)
async def synthesize_audio(
    req: SynthesizeRequest,
    request: Request,
    _ip_limiter: None = Depends(synth_ip_limiter),
    current_student: Student = Depends(get_current_student),
    _student_limiter: None = Depends(synth_student_limiter),
    db: AsyncSession = Depends(get_db),
):
    """
    Synthesize speech from text using Gnani Timbre TTS adapter.
    Stores audio under safe STORAGE_DIR, records ownership and expiry, and returns authenticated playback URL.
    """
    tts_svc = getattr(request.app.state, "tts_service", None)
    if not tts_svc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Text-to-speech service is currently unavailable.",
        )

    await tts_provider_quota.check(db)

    target_lang = req.language or current_student.preferred_language or "te-IN"
    try:
        async with acquire_ai_concurrency_slot("tts", max_concurrency=16, env_var="MAX_CONCURRENT_TTS_PER_WORKER"):
            audio_bytes = await tts_svc.synthesize(text=req.text, language=target_lang)
    except HTTPException:
        raise
    except Exception as e:
        corr_id = make_correlation_id()
        logger.error("TTS synthesis error [ref=%s]: %s", corr_id, sanitize_error_for_log(e))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=format_client_error("TTS synthesis failed. Please try again later.", corr_id),
        )

    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="TTS service returned empty audio data.",
        )

    storage = _get_audio_storage(request)
    audio_id = f"aud_{uuid.uuid4().hex[:12]}"
    try:
        audio_id, object_key, obj_meta = await storage.put_exclusive(
            artifact_id=audio_id,
            data=audio_bytes,
            extension=".wav",
            content_type="audio/wav",
            media_kind="audio",
            student_scope=current_student.id,
            structured=storage.uses_opaque_db_keys,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save synthesized audio artifact.",
        ) from e

    db_ref = storage.db_reference_for_key(object_key)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(days=7)
    audio_artifact = AudioArtifact(
        id=audio_id,
        student_id=current_student.id,
        file_path=db_ref,
        mime_type="audio/wav",
        byte_size=obj_meta.byte_size,
        expires_at=expires_at,
    )
    await safe_commit_audio_artifact(db, audio_artifact, db_ref, STORAGE_DIR, storage_provider=storage)

    return SynthesizeResponse(
        audio_id=audio_artifact.id,
        audio_url=f"/api/v1/audio/{audio_artifact.id}",
        byte_size=obj_meta.byte_size,
        mime_type="audio/wav",
    )

@router.get("/{audio_id}")
async def get_audio_playback(
    audio_id: str,
    request: Request,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
):
    """
    Stream audio artifact with strict student authorization.
    Rejects cross-student audio playback attempts and traversal/staging references.
    """
    stmt = select(AudioArtifact).where(
        AudioArtifact.id == audio_id,
        AudioArtifact.student_id == current_student.id,
    )
    res = await db.execute(stmt)
    audio = res.scalar_one_or_none()

    if not audio:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audio artifact not found or access denied.",
        )

    storage = _get_audio_storage(request)
    try:
        object_key = storage.key_from_db_reference(audio.file_path)
        meta, stream_iter = await storage.open_stream(object_key)
    except StorageAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access to audio path denied.",
        )
    except StorageNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audio file missing from storage.",
        )

    ext = extension_from_content_type(audio.mime_type or meta.content_type, fallback=".wav")
    return StreamingResponse(
        stream_iter,
        media_type=audio.mime_type or meta.content_type,
        headers={
            "Content-Length": str(meta.byte_size),
            "Content-Disposition": f'inline; filename="{audio.id}{ext}"',
        },
    )
