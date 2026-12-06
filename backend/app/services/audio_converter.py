"""
Audio Normalization & Conversion Service using FFmpeg.
Converts browser recordings (WebM/Opus, OGG, MP3, etc.) into
standard 16kHz 16-bit mono PCM WAV for Gnani Prisma STT.
"""

import os
import shutil
import asyncio
import logging
import tempfile
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger("uvicorn.error")

DEFAULT_FFMPEG_TIMEOUT_SECONDS: float = float(
    os.getenv("AUDIO_CONVERSION_TIMEOUT_SECONDS", "15.0")
)

MIME_TO_EXTENSION: dict[str, str] = {
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/opus": ".ogg",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/m4a": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/wav": ".wav",
    "audio/wave": ".wav",
    "audio/x-wav": ".wav",
}

class AudioConversionError(Exception):
    """Raised when audio conversion or validation fails."""
    pass

class AudioConversionTimeoutError(AudioConversionError):
    """Raised when FFmpeg conversion times out."""
    pass

def get_extension_for_mime(content_type: str) -> str:
    """Return explicit file extension based on MIME type, defaulting to .wav."""
    base_type = (content_type or "").split(";")[0].strip().lower()
    return MIME_TO_EXTENSION.get(base_type, ".wav")

def get_ffmpeg_binary() -> str:
    """
    Resolve FFmpeg executable path.
    Checks FFMPEG_PATH env var, system PATH, and imageio_ffmpeg bundled binary.
    If FFMPEG_PATH is explicitly set but invalid, raises AudioConversionError.
    """
    custom_path = os.getenv("FFMPEG_PATH")
    if custom_path:
        if os.path.isfile(custom_path):
            return custom_path
        raise AudioConversionError(
            f"Configured FFMPEG_PATH does not exist or is not a valid file: {custom_path}"
        )

    which_path = shutil.which("ffmpeg")
    if which_path:
        return which_path

    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except (ImportError, Exception):
        pass

    raise AudioConversionError(
        "FFmpeg binary not found. Please install FFmpeg or set FFMPEG_PATH."
    )

def validate_audio_content_sync(file_path: str, timeout_seconds: float = 5.0) -> bool:
    """
    Synchronous validation that the file contains actual decodable audio using FFmpeg,
    not just valid container headers or matching file extension.
    """
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        return False

    try:
        ffmpeg_exe = get_ffmpeg_binary()
    except AudioConversionError:
        logger.warning("FFmpeg not available for content validation.")
        return False

    cmd = [
        ffmpeg_exe,
        "-v", "error",
        "-nostdin",
        "-t", "5",
        "-i", str(file_path),
        "-f", "null",
        "-",
    ]

    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_seconds,
            check=False,
        )
        if res.returncode != 0:
            err_msg = res.stderr.decode("utf-8", errors="ignore").strip()
            logger.warning("FFmpeg audio validation failed: %s", err_msg)
            return False
        return True
    except subprocess.TimeoutExpired:
        logger.warning("FFmpeg audio validation timed out after %s seconds", timeout_seconds)
        return False
    except Exception as e:
        logger.warning("FFmpeg audio validation exception: %s", e)
        return False

async def validate_audio_content(file_path: str, timeout_seconds: float = 5.0) -> bool:
    """
    Validate that the file contains actual decodable audio using FFmpeg off the main event loop.
    Runs validate_audio_content_sync in a worker thread via asyncio.to_thread to prevent
    blocking the FastAPI asyncio event loop.
    """
    return await asyncio.to_thread(validate_audio_content_sync, file_path, timeout_seconds)

def convert_to_wav_sync(
    input_source: str,
    output_wav_path: Optional[str] = None,
    target_sample_rate: int = 16000,
    target_channels: int = 1,
    timeout_seconds: float = DEFAULT_FFMPEG_TIMEOUT_SECONDS,
) -> str:
    """
    Synchronously convert input audio file to standard 16-bit PCM mono WAV.
    Designed to run inside a worker thread via asyncio.to_thread, bypassing
    Windows SelectorEventLoop NotImplementedError with create_subprocess_exec.

    - Validates actual input audio exists and is non-empty.
    - Uses argument vector execution without shell=True.
    - Applies strict timeout via subprocess.run.
    - Terminates subprocess and cleans up partial output on failure/timeout.
    - Returns destination path of the normalized WAV.
    """
    if not os.path.exists(input_source):
        raise AudioConversionError(f"Input audio file does not exist: {input_source}")

    if os.path.getsize(input_source) == 0:
        raise AudioConversionError("Cannot convert empty audio file.")

    ffmpeg_exe = get_ffmpeg_binary()

    if output_wav_path is None:
        temp_out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        temp_out.close()
        target_output = temp_out.name
    else:
        target_output = output_wav_path

    cmd = [
        ffmpeg_exe,
        "-y",
        "-nostdin",
        "-loglevel", "error",
        "-i", str(input_source),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(target_sample_rate),
        "-ac", str(target_channels),
        str(target_output),
    ]

    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_seconds,
            check=False,
        )
        if res.returncode != 0:
            err_msg = res.stderr.decode("utf-8", errors="ignore").strip()
            raise AudioConversionError(
                f"FFmpeg conversion failed (exit code {res.returncode}): {err_msg}"
            )

        if not os.path.exists(target_output) or os.path.getsize(target_output) == 0:
            raise AudioConversionError("FFmpeg produced an empty or missing output WAV file.")

        return target_output

    except subprocess.TimeoutExpired:
        # Guarantee cleanup of failed output file on timeout
        if os.path.exists(target_output) and target_output != input_source:
            try:
                os.unlink(target_output)
            except OSError:
                pass
        raise AudioConversionTimeoutError(
            f"Audio conversion timed out after {timeout_seconds} seconds."
        )
    except Exception:
        # Guarantee cleanup of failed output file on any error
        if os.path.exists(target_output) and target_output != input_source:
            try:
                os.unlink(target_output)
            except OSError:
                pass
        raise

async def convert_to_wav(
    input_source: str,
    output_wav_path: Optional[str] = None,
    target_sample_rate: int = 16000,
    target_channels: int = 1,
    timeout_seconds: float = DEFAULT_FFMPEG_TIMEOUT_SECONDS,
) -> str:
    """
    Asynchronously convert input audio file to standard 16-bit PCM mono WAV.
    Dispatches synchronous worker convert_to_wav_sync to a worker thread via asyncio.to_thread,
    preventing Windows SelectorEventLoop NotImplementedError while keeping the FastAPI event loop unblocked.
    """
    return await asyncio.to_thread(
        convert_to_wav_sync,
        input_source,
        output_wav_path,
        target_sample_rate,
        target_channels,
        timeout_seconds,
    )

async def normalize_audio_payload(
    data: bytes,
    content_type: str,
    output_path: str,
    timeout_seconds: float = DEFAULT_FFMPEG_TIMEOUT_SECONDS,
) -> str:
    """
    Stage raw uploaded audio bytes, validate decodable audio content with FFmpeg,
    and convert into normalized 16kHz mono WAV at output_path.
    Guarantees cleanup of temporary staging files.
    """
    suffix = get_extension_for_mime(content_type)
    temp_stage = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    temp_stage_path = temp_stage.name

    try:
        temp_stage.write(data)
        temp_stage.flush()
        temp_stage.close()

        # Validate actual decodable audio stream off the event loop
        is_valid = await validate_audio_content(temp_stage_path, timeout_seconds=min(5.0, timeout_seconds))
        if not is_valid:
            raise AudioConversionError(
                "Invalid audio payload: content could not be decoded as valid audio."
            )

        # Convert to 16kHz mono PCM WAV off the event loop
        return await convert_to_wav(
            input_source=temp_stage_path,
            output_wav_path=output_path,
            target_sample_rate=16000,
            target_channels=1,
            timeout_seconds=timeout_seconds,
        )
    finally:
        if os.path.exists(temp_stage_path):
            try:
                os.unlink(temp_stage_path)
            except OSError:
                pass
