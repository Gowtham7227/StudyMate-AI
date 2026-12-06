import os
import sys
import stat
import re
import time
import uuid
import logging
import asyncio
import tempfile
import threading
from abc import ABC, abstractmethod
from typing import Optional, Set, Tuple, Any, List, Union, AsyncIterator

from backend.app.services.voice_contracts import (
    BaseTTSAdapter,
    TTSCapabilities,
    SynthesisRequest,
    SynthesisResponse,
    VoiceProviderException,
    TTSException,
    TTSTimeoutException,
    TTSAuthenticationException,
    TTSUnsupportedLanguageException,
    TTSRateLimitException,
    AudioChunkStarted,
    AudioChunkReady,
    AudioChunkFailed,
    AudioStreamCompleted,
    AudioStreamCancelled,
    TTSStreamEvent,
    UnsupportedVoiceCapabilityException,
)
from backend.app.services.voice_framing import apply_raised_cosine_envelope

logger = logging.getLogger("uvicorn.error")

DEFAULT_TTS_TIMEOUT_SECONDS = int(os.getenv("TTS_TIMEOUT_SECONDS", "8"))

# Backward-compatible alias for existing imports
TTSService = BaseTTSAdapter

# Persistent Slot Pool Specifications
NUM_TTS_SLOTS: int = 32
SLOT_LOCK_PREFIX: str = "tts_slot_"
POOL_INIT_LOCK_FILE: str = ".pool_init.lock"
IDLE_TOKEN: bytes = b"IDLE\n"
TASK_TOKEN_PREFIX: bytes = b"TASK:"
TASK_TOKEN_REGEX = re.compile(rb"^TASK:[a-f0-9]{32}\n$")

DEFAULT_TEMP_FILE_MAX_AGE_SECONDS: float = 300.0  # 5 minutes age threshold
DEFAULT_LEGACY_TEMP_FILE_MAX_AGE_SECONDS: float = 86400.0  # 24 hours conservative threshold

# Thread-safe tracking of active and orphaned temporary synthesis files
_active_temp_files: Set[str] = set()
_temp_files_lock = threading.Lock()
_orphaned_temp_files: Set[str] = set()

def acquire_per_file_lock(fd: int) -> bool:
    """
    Attempts non-blocking acquisition of an exclusive OS-level advisory lock.
    - Windows: Uses msvcrt.locking with LK_NBLCK on byte 0.
    - POSIX: Uses fcntl.flock with LOCK_EX | LOCK_NB.
    Returns True if acquired, False if locked by another process or on error.
    """
    try:
        if sys.platform == "win32":
            import msvcrt
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
                os.fsync(fd)
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
    except (BlockingIOError, OSError):
        return False
    except Exception as ex:
        logger.warning("Unexpected error during per-file lock acquisition: %s", ex)
        return False

def release_per_file_lock(fd: int) -> None:
    """
    Releases an OS-level advisory lock on the descriptor.
    """
    try:
        if sys.platform == "win32":
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    except Exception as ex:
        logger.warning("Unexpected error releasing per-file lock: %s", ex)

def write_slot_token(fd: int, token_bytes: bytes) -> None:
    """
    Truncates and writes exact token bytes to slot descriptor, handling EINTR and partial writes.
    """
    os.ftruncate(fd, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    total = 0
    while total < len(token_bytes):
        try:
            n = os.write(fd, token_bytes[total:])
            if n == 0:
                raise OSError("Zero bytes written to slot descriptor")
            total += n
        except InterruptedError:
            continue
    os.fsync(fd)

def read_slot_token(fd: int, max_len: int = 64) -> bytes:
    """
    Reads slot token from descriptor, handling EINTR and partial reads up to newline or max_len.
    """
    os.lseek(fd, 0, os.SEEK_SET)
    buf = b""
    while len(buf) < max_len:
        try:
            chunk = os.read(fd, max_len - len(buf))
            if not chunk:
                break
            buf += chunk
            if b"\n" in chunk:
                break
        except InterruptedError:
            continue
    return buf

def is_valid_slot_token(buf: bytes) -> bool:
    """
    Validates token format: exactly b"IDLE\n" (5 bytes) or b"TASK:<32 hex>\n" (38 bytes).
    """
    if buf == IDLE_TOKEN:
        return True
    return bool(TASK_TOKEN_REGEX.match(buf))

def verify_and_open_slot_file(slot_path: str, real_target_dir: str) -> Tuple[Optional[int], str]:
    """
    Performs strict security checks on a slot file:
    1. lstat rejects symlinks and Windows reparse points.
    2. Must be a regular file (stat.S_ISREG).
    3. Opens with O_NOFOLLOW where supported.
    4. Post-open fstat identity matches pre-open lstat.
    5. Path containment check against real_target_dir.
    Returns (fd, "OK") or (None, failure_reason).
    """
    try:
        st_raw = os.lstat(slot_path)
    except FileNotFoundError:
        return None, "FILE_NOT_FOUND"
    except OSError as e:
        return None, f"LSTAT_FAILED: {e}"

    # Symlink and Windows reparse point rejection
    if stat.S_ISLNK(st_raw.st_mode) or (
        hasattr(st_raw, "st_file_attributes")
        and bool(st_raw.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    ):
        return None, "REPARSE_POINT_REJECTED"

    # Regular file check
    if not stat.S_ISREG(st_raw.st_mode):
        return None, "NON_REGULAR_FILE"

    # Path containment check
    canonical_slot = os.path.normcase(os.path.realpath(slot_path))
    canonical_dir = os.path.normcase(os.path.realpath(real_target_dir))
    try:
        if os.path.commonpath([canonical_slot, canonical_dir]) != canonical_dir:
            return None, "PATH_CONTAINMENT_FAILED"
    except Exception:
        return None, "PATH_CONTAINMENT_FAILED"

    open_flags = os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        open_flags |= os.O_NOFOLLOW
    if hasattr(os, "O_BINARY"):
        open_flags |= os.O_BINARY

    try:
        fd = os.open(slot_path, open_flags, 0o644)
    except OSError as e:
        return None, f"OPEN_FAILED: {e}"

    # Post-open fstat identity verification
    try:
        st_fd = os.fstat(fd)
        if (st_raw.st_dev, st_raw.st_ino) != (st_fd.st_dev, st_fd.st_ino):
            os.close(fd)
            return None, "INODE_SUBSTITUTION_DETECTED"
    except OSError as e:
        try:
            os.close(fd)
        except OSError:
            pass
        return None, f"FSTAT_FAILED: {e}"

    return fd, "OK"

def verify_slot_post_lock(fd: int, slot_path: str) -> bool:
    """
    Post-lock verification to prevent POSIX TOCTOU unlink/replacement races.
    Validates that:
    1. Inode has not been unlinked while waiting for the lock (st_nlink > 0).
    2. Path still refers to the exact same device and inode as the locked descriptor.
    Returns True if valid, False if unlinked, replaced, or on error.
    """
    try:
        st_post = os.fstat(fd)
        if hasattr(st_post, "st_nlink") and st_post.st_nlink == 0:
            return False

        st_disk = os.lstat(slot_path)
        if (st_post.st_dev, st_post.st_ino) != (st_disk.st_dev, st_disk.st_ino):
            return False

        return True
    except OSError:
        return False

def ensure_tts_slot_pool(temp_dir: Optional[str] = None, timeout_seconds: float = 10.0) -> None:
    """
    Atomically allocates and verifies the 32 persistent slot lock files.
    - Uses master initialization lock (.pool_init.lock) with bounded polling retry (10s).
    - Heals any 0-byte or corrupted slot files under exclusive lock.
    - Executes mandatory 32-slot post-verification check before returning.
    - Halts application startup by raising ConfigurationError if pool not ready.
    """
    target_dir = temp_dir or get_tts_temp_dir()
    real_target_dir = os.path.normcase(os.path.realpath(target_dir))
    os.makedirs(real_target_dir, exist_ok=True)

    from backend.app.services.audio_cleanup_scheduler import AudioCleanupFileLock
    from backend.app.config import ConfigurationError

    init_lock = AudioCleanupFileLock(real_target_dir, lock_filename=POOL_INIT_LOCK_FILE)
    start_time = time.time()

    while (time.time() - start_time) < timeout_seconds:
        if init_lock.acquire():
            try:
                for i in range(NUM_TTS_SLOTS):
                    slot_name = f"{SLOT_LOCK_PREFIX}{i:02d}.lock"
                    slot_path = os.path.join(real_target_dir, slot_name)
                    # Check if file exists, if not create atomically
                    if not os.path.exists(slot_path):
                        try:
                            create_flags = os.O_CREAT | os.O_EXCL | os.O_RDWR
                            if hasattr(os, "O_NOFOLLOW"):
                                create_flags |= os.O_NOFOLLOW
                            if hasattr(os, "O_BINARY"):
                                create_flags |= os.O_BINARY
                            fd = os.open(slot_path, create_flags, 0o644)
                            try:
                                if acquire_per_file_lock(fd):
                                    try:
                                        write_slot_token(fd, IDLE_TOKEN)
                                    finally:
                                        release_per_file_lock(fd)
                            finally:
                                os.close(fd)
                        except FileExistsError:
                            pass
                        except OSError as ex_create:
                            logger.warning("Error creating slot file %s: %s", slot_name, ex_create)

                    # Now verify and heal if needed under exclusive lock
                    fd, reason = verify_and_open_slot_file(slot_path, real_target_dir)
                    if fd is not None:
                        try:
                            if acquire_per_file_lock(fd):
                                try:
                                    token = read_slot_token(fd)
                                    if not is_valid_slot_token(token) or os.fstat(fd).st_size < 5:
                                        write_slot_token(fd, IDLE_TOKEN)
                                finally:
                                    release_per_file_lock(fd)
                        finally:
                            os.close(fd)
                break
            finally:
                init_lock.release()
        else:
            time.sleep(0.1)

    # Mandatory 32-Slot Post-Verification Loop
    for i in range(NUM_TTS_SLOTS):
        slot_name = f"{SLOT_LOCK_PREFIX}{i:02d}.lock"
        slot_path = os.path.join(real_target_dir, slot_name)
        fd, reason = verify_and_open_slot_file(slot_path, real_target_dir)
        if fd is None:
            raise ConfigurationError(
                f"TTS slot pool initialization failed: slot {i:02d} ({slot_name}) failed verification ({reason}) after {timeout_seconds:.1f}s timeout."
            )
        try:
            st = os.fstat(fd)
            if st.st_size < 5:
                raise ConfigurationError(
                    f"TTS slot pool initialization failed: slot {i:02d} ({slot_name}) is truncated (< 5 bytes)."
                )
            token = read_slot_token(fd)
            if not is_valid_slot_token(token):
                raise ConfigurationError(
                    f"TTS slot pool initialization failed: slot {i:02d} ({slot_name}) contains invalid token ({token!r})."
                )
        finally:
            os.close(fd)

def get_tts_temp_dir(storage_dir: Optional[str] = None) -> str:
    """
    Returns the dedicated application-owned temporary synthesis directory.
    Defaults to <STORAGE_DIR>/tmp_synthesis or TTS_TEMP_STORAGE_DIR env override.
    Guarantees isolation from the OS-wide temporary directory.
    """
    override = os.getenv("TTS_TEMP_STORAGE_DIR")
    if override and override.strip():
        base_dir = override.strip()
    else:
        from backend.app.api.routes.audio import STORAGE_DIR
        base_dir = os.path.join(storage_dir or STORAGE_DIR, "tmp_synthesis")

    os.makedirs(base_dir, exist_ok=True)
    return os.path.normcase(os.path.realpath(base_dir))

def _track_temp_file(file_path: str) -> None:
    canonical = os.path.normcase(os.path.realpath(file_path))
    with _temp_files_lock:
        _active_temp_files.add(canonical)

def _untrack_temp_file(file_path: str) -> None:
    canonical = os.path.normcase(os.path.realpath(file_path))
    with _temp_files_lock:
        _active_temp_files.discard(canonical)

def _record_orphaned_temp_file(file_path: str) -> None:
    canonical = os.path.normcase(os.path.realpath(file_path))
    with _temp_files_lock:
        _orphaned_temp_files.add(canonical)

def get_active_temp_files() -> Set[str]:
    with _temp_files_lock:
        return set(_active_temp_files)

def get_orphaned_temp_files() -> Set[str]:
    with _temp_files_lock:
        return set(_orphaned_temp_files)

def safe_cleanup_temp_file(
    file_path: str,
    max_retries: int = 3,
    retry_delay: float = 0.05,
    temp_dir: Optional[str] = None,
) -> bool:
    """
    Safely delete a temporary WAV file without following symlinks or reparse points.
    Handles Windows file locking (sharing violations) with bounded retries.
    If unlinking fails repeatedly, records the path as an orphaned temporary file
    for deferred cleanup and logs a sanitized warning without crashing.
    """
    if not file_path:
        return True

    norm_path = os.path.normcase(os.path.abspath(file_path))
    parent_dir = os.path.dirname(norm_path)
    if temp_dir is not None:
        try:
            real_parent = os.path.normcase(os.path.realpath(parent_dir))
            real_temp_dir = os.path.normcase(os.path.realpath(temp_dir))
            if os.path.commonpath([real_parent, real_temp_dir]) != real_temp_dir:
                logger.warning("Temp file cleanup rejected outside temporary directory: %s", os.path.basename(norm_path))
                return False
        except Exception:
            return False

    for attempt in range(max_retries):
        try:
            try:
                st = os.lstat(norm_path)
            except FileNotFoundError:
                with _temp_files_lock:
                    _orphaned_temp_files.discard(norm_path)
                return True
            except OSError as ex:
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    continue
                logger.warning("Error inspecting temp file %s: %s", os.path.basename(norm_path), ex)
                return False

            # If it's a symlink or Windows reparse point, unlinking the link entry directly
            # without following the target prevents target-dereferencing deletion.
            if stat.S_ISLNK(st.st_mode) or (
                hasattr(st, "st_file_attributes")
                and bool(st.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
            ):
                try:
                    os.unlink(norm_path)
                except OSError:
                    try:
                        os.rmdir(norm_path)
                    except OSError:
                        raise
                with _temp_files_lock:
                    _orphaned_temp_files.discard(norm_path)
                return True

            # Regular file deletion
            os.unlink(norm_path)
            with _temp_files_lock:
                _orphaned_temp_files.discard(norm_path)
            return True
        except PermissionError as pe:
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
                continue
            logger.warning(
                "Windows file lock prevented immediate temp file removal for %s after %d retries: %s",
                os.path.basename(norm_path),
                max_retries,
                pe,
            )
            _record_orphaned_temp_file(norm_path)
            return False
        except Exception as ex:
            logger.warning("Unexpected error deleting temporary file %s: %s", os.path.basename(norm_path), ex)
            _record_orphaned_temp_file(norm_path)
            return False
    return False

def cleanup_abandoned_temp_files(
    temp_dir: Optional[str] = None,
    max_age_seconds: float = DEFAULT_TEMP_FILE_MAX_AGE_SECONDS,
    force_all_inactive: bool = False,
    legacy_max_age_seconds: float = DEFAULT_LEGACY_TEMP_FILE_MAX_AGE_SECONDS,
) -> int:
    """
    Sweeps abandoned application-owned temporary synthesis WAV files under the persistent slot pool.

    Guarantees:
    - Scans ONLY the dedicated TTS temporary directory (never the OS-wide temp directory).
    - Slot lock files (*.lock) are NEVER deleted under any circumstances.
    - Slot-based temporary files (tts_tmp_sNN_<uuid>.wav) are deleted ONLY after acquiring
      their corresponding slot lock (tts_slot_NN.lock).
    - If a slot lock file is missing or invalid: FAILS CLOSED (skips deletion and logs an error).
      Never falls back to age check for slot-based files.
    - Active worker protection: If slot lock is held by a worker, sweeper skips deletion.
    - When slot lock is acquired, resets orphaned TASK tokens to IDLE before/after deleting orphan WAVs.
    - Supports multiple orphan WAV files for a single slot.
    - Legacy Phase 6B.2 cleanup (tts_tmp_*.wav not matching slot pattern) defaults to DISABLED.
      Controlled strictly via CLEANUP_LEGACY_TEMP_FILES environment variable.
      force_all_inactive and max_age_seconds NEVER bypass legacy protection or the conservative 24h threshold.
    - Path containment verification ensures no symlink or traversal attack outside temp_dir.
    - Symlink target-dereference protection: deletes symlinks/reparse points directly without following targets.
    - Sanitized logging without exposing usernames or sensitive paths.
    """
    target_dir = temp_dir or get_tts_temp_dir()
    if not os.path.exists(target_dir):
        return 0

    real_target_dir = os.path.normcase(os.path.realpath(target_dir))
    now = time.time()
    active_snapshot = get_active_temp_files()
    purged_count = 0

    legacy_enabled = os.getenv("CLEANUP_LEGACY_TEMP_FILES", "false").strip().lower() in ("true", "1", "yes")

    try:
        entries = os.listdir(real_target_dir)
    except Exception as e:
        logger.warning("Could not list temporary synthesis directory for cleanup: %s", type(e).__name__)
        return 0

    slot_wav_pattern = re.compile(r"^tts_tmp_s(?P<slot>\d{2})_(?P<uuid>[a-f0-9]{32})\.wav$", re.IGNORECASE)

    for entry in entries:
        # Slot lock files and init locks are NEVER deleted
        if entry.endswith(".lock") or entry.startswith("."):
            continue

        if not (entry.startswith("tts_tmp_") and entry.endswith(".wav")):
            continue

        file_path = os.path.join(real_target_dir, entry)
        norm_path = os.path.normcase(os.path.abspath(file_path))

        # 1. Path containment check
        try:
            if os.path.commonpath([norm_path, real_target_dir]) != real_target_dir:
                continue
        except Exception:
            continue

        # 2. Never delete active files owned by in-flight workers in this process
        if norm_path in active_snapshot:
            continue

        # 3. Check if slot-bound temporary file
        slot_match = slot_wav_pattern.match(entry)
        if slot_match:
            slot_idx = int(slot_match.group("slot"))
            if not (0 <= slot_idx < NUM_TTS_SLOTS):
                logger.warning("Found slot temp file with invalid slot index %d: %s", slot_idx, entry)
                continue

            slot_lock_name = f"{SLOT_LOCK_PREFIX}{slot_idx:02d}.lock"
            slot_lock_path = os.path.join(real_target_dir, slot_lock_name)

            # Strict verification of the corresponding slot lock file
            fd, reason = verify_and_open_slot_file(slot_lock_path, real_target_dir)
            if fd is None:
                # FAIL-CLOSED: Missing or invalid slot lock file prevents deletion!
                logger.error(
                    "TTS cleanup skipping slot file %s: slot lock file %s missing or invalid (%s). Skipping deletion.",
                    entry,
                    slot_lock_name,
                    reason,
                )
                continue

            try:
                # Attempt non-blocking lock acquisition on the slot
                if not acquire_per_file_lock(fd):
                    # Slot is locked by an active worker; skip deletion
                    continue

                try:
                    # Post-lock POSIX unlink/replacement verification
                    if not verify_slot_post_lock(fd, slot_lock_path):
                        logger.error(
                            "TTS cleanup skipping slot file %s: slot lock file %s was unlinked or replaced post-lock.",
                            entry,
                            slot_lock_name,
                        )
                        continue

                    token = read_slot_token(fd)
                    # Heal corrupted or truncated token under exclusive lock
                    if not is_valid_slot_token(token) or os.fstat(fd).st_size < 5:
                        write_slot_token(fd, IDLE_TOKEN)
                    elif token.startswith(TASK_TOKEN_PREFIX):
                        # Lock acquired by sweeper means no worker owns the slot; worker died
                        write_slot_token(fd, IDLE_TOKEN)

                    # Safely delete the orphaned WAV file under exclusive slot lock
                    if safe_cleanup_temp_file(norm_path, max_retries=2, retry_delay=0.02, temp_dir=real_target_dir):
                        purged_count += 1
                        logger.info("Purged abandoned slot temporary TTS file: %s", entry)
                finally:
                    release_per_file_lock(fd)
            finally:
                os.close(fd)

        else:
            # 4. Legacy temporary file (Phase 6B.2 pattern)
            if not legacy_enabled:
                # Legacy cleanup disabled by default; force_all_inactive cannot bypass this
                continue

            try:
                mtime = os.path.getmtime(norm_path)
                age = now - mtime
                if age < legacy_max_age_seconds:
                    # Conservative 24-hour threshold cannot be bypassed even by force_all_inactive
                    continue
            except OSError:
                continue

            if safe_cleanup_temp_file(norm_path, max_retries=2, retry_delay=0.02, temp_dir=real_target_dir):
                purged_count += 1
                logger.info("Purged abandoned legacy temporary TTS file: %s", entry)

    return purged_count

def clean_text_for_speech(text: str) -> str:
    """
    Sanitize text by removing markdown symbols, backticks, and headers for smooth audio playback,
    while strictly preserving mathematical multiplication ('2*x', '3 * y'),
    negative signs (e.g. '(-g, -f)', 'x - h'), formulas, and mathematical operators.
    """
    if not text:
        return ""

    # 1. Strip markdown headers at line start (e.g. # Header, ## Header, ### Header)
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s*", "", text)

    # 2. Strip code blocks and backticks
    cleaned = re.sub(r"```[a-zA-Z]*\n?([\s\S]*?)```", r"\1", cleaned)
    cleaned = cleaned.replace("`", "")

    # 3. Strip list bullets at start of line (*, -, •) followed by space
    cleaned = re.sub(r"(?m)^\s*[-•*]\s+", "", cleaned)

    # 4. Handle LaTeX wrappers and symbols
    cleaned = re.sub(r"\$\$([\s\S]*?)\$\$", r" \1 ", cleaned)
    cleaned = re.sub(r"\$([^\$]+)\$", r" \1 ", cleaned)
    cleaned = re.sub(r"\\\[([\s\S]*?)\\\]", r" \1 ", cleaned)
    cleaned = re.sub(r"\\\(([\s\S]*?)\\\)", r" \1 ", cleaned)
    cleaned = re.sub(r"\\times\b", " * ", cleaned)
    cleaned = re.sub(r"\\cdot\b", " * ", cleaned)
    cleaned = re.sub(r"\\pm\b", " plus or minus ", cleaned)
    cleaned = re.sub(r"\\leq\b", " <= ", cleaned)
    cleaned = re.sub(r"\\geq\b", " >= ", cleaned)
    cleaned = re.sub(r"\\neq\b", " != ", cleaned)
    cleaned = re.sub(r"\\approx\b", " approx ", cleaned)
    cleaned = re.sub(r"\\sqrt\{([^}]+)\}", r"sqrt(\1)", cleaned)
    cleaned = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"(\1)/(\2)", cleaned)

    # 5. Handle Markdown bold (***text*** or **text**)
    cleaned = re.sub(r"\*\*\*(.*?)\*\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)

    # 6. Protect multiplication operators:
    # Match multiplication like '2*x', 'a*b', '3 * 4', '(x+1)*(x-1)', 'x * (y + z)', '2 * x'
    MULT_PLACEHOLDER = " __MATH_MULT__ "
    cleaned = re.sub(
        r"(?<=[\w\)\d])\s*\*\s*(?=[\w\(\-\d])",
        MULT_PLACEHOLDER,
        cleaned
    )

    # 7. Strip Markdown italics (*italic*)
    # In Markdown, italics have non-whitespace immediately following opening * and preceding closing *
    cleaned = re.sub(r"(?<!\S)\*([^\s*][^*]*?[^\s*])\*(?!\S)", r"\1", cleaned)
    cleaned = re.sub(r"(?<!\S)\*([^\s*]+)\*(?!\S)", r"\1", cleaned)
    # Also clean unclosed/unmatched markdown asterisks that are not multiplication
    cleaned = re.sub(r"(?<!\S)\*|\*(?!\S)", "", cleaned)

    # 8. Restore multiplication operator as ' * '
    cleaned = cleaned.replace(MULT_PLACEHOLDER.strip(), "*")

    # 9. Collapse multiple spaces and trim
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()

def detect_tts_language(text: str) -> str:
    """
    Determine the appropriate TTS language code for Gnani Timbre.
    If text contains Telugu Unicode characters, use 'te-IN'.
    Otherwise use 'en-IN' for clear English pronunciation.
    """
    if not text:
        return "te-IN"
    has_telugu = any("\u0c00" <= char <= "\u0c7f" for char in text)
    return "te-IN" if has_telugu else "en-IN"

class GnaniTimbreAdapter(BaseTTSAdapter):
    """
    Decoupled adapter wrapping GnaniTTSClient conforming to BaseTTSAdapter contract.
    Configured with model 'timbre-v2.5', voice 'Pranav', automatic script detection,
    and text sanitization for educational math and bilingual speech.

    TIMEOUT SEMANTICS:
    - The timeout configured on the Gnani client is an HTTP socket connect/read timeout
      (maximum allowed time to connect or between bytes received on the socket).
    - It is NOT a guaranteed wall-clock deadline for the overall synthesis request.
    - The client-level timeout is set strictly at initialization and is immutable during
      individual synthesis calls to ensure thread-safety across concurrent requests.

    CANCELLATION & WORKER LIFECYCLE:
    - In CPython, synchronous worker threads executing in a ThreadPoolExecutor cannot be
      forcibly terminated from another thread or coroutine.
    - To prevent file corruption or orphaned files during cancellation, the synchronous
      worker thread alone owns the lifecycle of the temporary WAV file.
    - When a caller cancels the synthesize() coroutine, the coroutine returns immediately
      with asyncio.CancelledError without waiting or blocking indefinitely.
    - The background worker thread continues until socket timeout or completion, and then
      safely unlinks the temporary file in its finally block.
    - The background worker thread NEVER creates permanent audio artifacts in STORAGE_DIR;
      permanent artifacts are created solely by the coroutine upon successful return.
    """

    @property
    def provider_name(self) -> str:
        """Name of the TTS provider."""
        return "gnani"

    @property
    def capabilities(self) -> TTSCapabilities:
        """Supported capabilities for Gnani Timbre TTS."""
        return TTSCapabilities(
            provider_name="gnani",
            supported_languages=["te-IN", "en-IN", "hi-IN", "ta-IN", "kn-IN"],
            supported_voices=["Pranav", "Ananya", "Chitanya", "Kavya"],
            supported_output_formats=["audio/wav"],
        )

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "timbre-v2.5",
        default_voice: str = "Pranav",
        client: Optional[object] = None,
        timeout: int = DEFAULT_TTS_TIMEOUT_SECONDS,
        temp_dir: Optional[str] = None,
        metrics_collector: Optional[object] = None,
    ):
        self.api_key = api_key or os.getenv("GNANI_API_KEY")
        self.model = model
        self.default_voice = default_voice
        self.timeout = timeout
        self.temp_dir = temp_dir
        self.metrics_collector = metrics_collector

        if client is not None:
            self._client = client
            if hasattr(self._client, "timeout"):
                try:
                    self._client.timeout = self.timeout
                except Exception:
                    pass
        else:
            if not self.api_key:
                raise RuntimeError("GNANI_API_KEY missing. Cannot initialize GnaniTimbreAdapter.")
            try:
                from gnani.tts import GnaniTTSClient
                self._client = GnaniTTSClient(api_key=self.api_key, timeout=self.timeout)
            except ImportError:
                raise RuntimeError("gnani-vachana package is required for GnaniTimbreAdapter.")

    def _sync_synthesize(self, text: str, voice: str, language: str, output_path: str) -> None:
        """Legacy synchronous synthesis call to Gnani TTS client directly to a target file path."""
        try:
            self._client.synthesize(
                text=text,
                voice=voice,
                model=self.model,
                language=language,
                output_file=output_path,
            )
        except Exception as e:
            if "timeout" in str(e).lower() or isinstance(e, TimeoutError):
                raise TTSTimeoutException(f"Gnani TTS socket timeout after {self.timeout}s: {e}") from e
            if isinstance(e, TTSException):
                raise
            raise TTSException(f"Gnani TTS synthesis failed: {e}") from e

    def _sync_synthesize_worker(
        self,
        text: str,
        voice: str,
        language: str,
        collector: Optional[object] = None,
    ) -> bytes:
        """
        Synchronous worker function executing in a background thread via asyncio.to_thread().

        PERSISTENT BOUNDED SLOT POOL & FILE LIFECYCLE:
        - Claims an available persistent slot lock (tts_slot_00.lock .. tts_slot_31.lock)
          using non-blocking OS-level locking (msvcrt / flock).
        - Holds the slot lock for the entire duration of synthesis and file reading.
        - Writes TASK:<uuid> token to the slot descriptor upon claim.
        - Generates slot-bound temporary WAV file: tts_tmp_s{slot:02d}_{uuid}.wav.
        - Upon completion, error, or cancellation:
          * Safely unlinks the temporary WAV file.
          * Resets slot token to IDLE.
          * Releases per-file lock and closes file descriptor.
        """
        temp_dir = self.temp_dir or get_tts_temp_dir()
        real_target_dir = os.path.normcase(os.path.realpath(temp_dir))
        effective_collector = collector if collector is not None else getattr(self, "metrics_collector", None)

        claimed_slot: Optional[int] = None
        claimed_fd: Optional[int] = None
        temp_path: Optional[str] = None

        claim_timeout = float(self.timeout)
        start_claim = time.time()
        start_claim_perf = time.perf_counter()
        start_offset = (os.getpid() + threading.get_ident()) % NUM_TTS_SLOTS

        while claimed_slot is None:
            for offset in range(NUM_TTS_SLOTS):
                i = (start_offset + offset) % NUM_TTS_SLOTS
                slot_name = f"{SLOT_LOCK_PREFIX}{i:02d}.lock"
                slot_path = os.path.join(real_target_dir, slot_name)

                fd, reason = verify_and_open_slot_file(slot_path, real_target_dir)
                if fd is None:
                    continue

                if acquire_per_file_lock(fd):
                    # Post-lock POSIX unlink/replacement verification
                    if not verify_slot_post_lock(fd, slot_path):
                        release_per_file_lock(fd)
                        os.close(fd)
                        continue
                    claimed_slot = i
                    claimed_fd = fd
                    break
                else:
                    os.close(fd)

            if claimed_slot is not None:
                break

            if (time.time() - start_claim) >= claim_timeout:
                raise TTSException(
                    f"All {NUM_TTS_SLOTS} TTS synthesis slots occupied after {claim_timeout:.1f}s timeout."
                )
            time.sleep(0.05)

        slot_wait_sec = time.perf_counter() - start_claim_perf
        prov_latency_sec = 0.0

        try:
            task_uuid = uuid.uuid4().hex  # 32 lowercase hex characters
            token_bytes = f"TASK:{task_uuid}\n".encode("ascii")
            write_slot_token(claimed_fd, token_bytes)

            wav_name = f"tts_tmp_s{claimed_slot:02d}_{task_uuid}.wav"
            temp_path = os.path.normcase(os.path.realpath(os.path.join(real_target_dir, wav_name)))
            _track_temp_file(temp_path)

            t0_prov = time.perf_counter()
            try:
                self._client.synthesize(
                    text=text,
                    voice=voice,
                    model=self.model,
                    language=language,
                    output_file=temp_path,
                )
            except Exception as e:
                prov_latency_sec = time.perf_counter() - t0_prov
                health_reg = getattr(self, "_health_registry", None)
                if health_reg is not None:
                    health_reg.record_failure_sync("tts:gnani", error_code=type(e).__name__)
                if effective_collector is not None and hasattr(effective_collector, "record_worker_timing"):
                    try:
                        effective_collector.record_worker_timing(
                            slot_wait_sec=slot_wait_sec,
                            provider_latency_sec=prov_latency_sec,
                            success=False,
                        )
                    except Exception:
                        pass
                if "timeout" in str(e).lower() or isinstance(e, TimeoutError):
                    raise TTSTimeoutException(f"Gnani TTS socket timeout after {self.timeout}s: {e}") from e
                if isinstance(e, TTSException):
                    raise
                raise TTSException(f"Gnani TTS synthesis failed: {e}") from e

            prov_latency_sec = time.perf_counter() - t0_prov
            health_reg = getattr(self, "_health_registry", None)
            if health_reg is not None:
                health_reg.record_success_sync("tts:gnani", latency_ms=round(prov_latency_sec * 1000.0, 2))
            if effective_collector is not None and hasattr(effective_collector, "record_worker_timing"):
                try:
                    effective_collector.record_worker_timing(
                        slot_wait_sec=slot_wait_sec,
                        provider_latency_sec=prov_latency_sec,
                        success=True,
                    )
                except Exception:
                    pass

            if not os.path.exists(temp_path) or os.path.getsize(temp_path) == 0:
                raise TTSException("TTS client generated an empty or non-existent audio file.")

            with open(temp_path, "rb") as f:
                raw_bytes = f.read()

            return SynthesisResponse(
                audio_bytes=raw_bytes,
                mime_type="audio/wav",
                language=language,
                voice=voice,
                provider="gnani",
                model=self.model,
            )

        finally:
            if temp_path:
                cleanup_ok = safe_cleanup_temp_file(temp_path, temp_dir=real_target_dir)
                _untrack_temp_file(temp_path)
                if effective_collector is not None and hasattr(effective_collector, "record_cleanup"):
                    try:
                        effective_collector.record_cleanup(cleanup_ok)
                    except Exception:
                        pass

            if claimed_fd is not None:
                try:
                    write_slot_token(claimed_fd, IDLE_TOKEN)
                except Exception as ex:
                    logger.warning("Failed to reset slot %02d to IDLE: %s", claimed_slot, ex)
                finally:
                    release_per_file_lock(claimed_fd)
                    os.close(claimed_fd)

    async def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        language: Optional[str] = None,
        timeout: Optional[int] = None,
        metrics_collector: Optional[object] = None,
    ) -> bytes:
        """
        Asynchronously clean text, detect language, and synthesize audio to WAV bytes.

        TIMEOUT SPECIFICATION:
        - Client timeout is immutable after adapter initialization (default 8s socket timeout).
        - Per-request timeout overrides are explicitly rejected (raising ValueError) to
          guarantee thread-safety across concurrent student requests.
        - The timeout is an HTTP socket connect/read timeout, not a hard total wall-clock deadline.
        """
        if timeout is not None:
            raise ValueError(
                "Per-request timeout overrides are not supported on GnaniTimbreAdapter "
                "to guarantee thread-safety across concurrent requests. "
                "Configure timeout during adapter initialization."
            )

        cleaned = clean_text_for_speech(text)
        if not cleaned:
            return b""

        # Bound synthesis length to safe provider limits while preserving complete concepts
        from backend.app.services.speech_cleaner import truncate_speech_text_safely
        cleaned = truncate_speech_text_safely(cleaned)

        tts_lang = language or detect_tts_language(cleaned)
        tts_voice = voice or self.default_voice

        # Execute synthesis in synchronous worker thread that owns temporary file lifecycle
        return await asyncio.to_thread(
            self._sync_synthesize_worker,
            cleaned,
            tts_voice,
            tts_lang,
            metrics_collector,
        )


def split_sentences_for_speech(text: str) -> List[str]:
    """
    Conservative sentence segmentation for educational speech synthesis:
    - Protects inline LaTeX ($...$) and display LaTeX ($$...$$).
    - Protects decimal numbers (e.g. 9.8, 3.14).
    - Protects common abbreviations (e.g., i.e., Fig., Eq., Dr., Prof., vs.).
    - Splits on [.?!।॥] followed by whitespace.
    - Merges short fragments (<15 chars) to prevent unnatural cadence.
    """
    clean = text.strip()
    if not clean:
        return []

    # 1. Shield LaTeX math environments
    math_placeholders: List[str] = []
    def _math_sub(match):
        token = f"__MATH_BLOCK_{len(math_placeholders)}__"
        math_placeholders.append(match.group(0))
        return token

    shielded = re.sub(r"\$\$[\s\S]*?\$\$|\$[^\$]+?\$", _math_sub, clean)

    # 2. Shield decimals (\d+\.\d+)
    shielded = re.sub(r"(\d+)\.(\d+)", r"\1__DECIMAL_DOT__\2", shielded)

    # 3. Shield abbreviations (Dr., Prof., Eq., Fig., e.g., i.e., etc.)
    abbr_pattern = re.compile(
        r"\b(e\.g|i\.e|eq|fig|dr|mr|mrs|prof|vs|approx|etc)\.", re.IGNORECASE
    )
    shielded = abbr_pattern.sub(r"\1__ABBR_DOT__", shielded)

    # Shield single letter initials like "A. Rao"
    initial_pattern = re.compile(r"\b([A-Za-z])\.", re.UNICODE)
    shielded = initial_pattern.sub(r"\1__INIT_DOT__", shielded)

    # 4. Split on [.?!।॥] followed by whitespace using fixed-width look-behind
    pattern = re.compile(r"(?<=[\.\?!।॥])\s+", re.UNICODE)
    raw_sentences = pattern.split(shielded)

    # 5. Restore placeholders and filter empty
    restored: List[str] = []
    for s in raw_sentences:
        s_clean = s.strip()
        if not s_clean:
            continue
        s_clean = s_clean.replace("__DECIMAL_DOT__", ".").replace("__ABBR_DOT__", ".").replace("__INIT_DOT__", ".")
        for idx, m_text in enumerate(math_placeholders):
            s_clean = s_clean.replace(f"__MATH_BLOCK_{idx}__", m_text)
        restored.append(s_clean)

    # 4. Merge very short fragments (<15 chars) with next sentence
    merged: List[str] = []
    curr = ""
    for s in restored:
        if curr:
            curr = curr + " " + s
            if len(curr) >= 15:
                merged.append(curr)
                curr = ""
        else:
            if len(s) < 15 and s is not restored[-1]:
                curr = s
            else:
                merged.append(s)
    if curr:
        merged.append(curr)

    return merged or [clean]


class MockStreamingTTSAdapter(BaseTTSAdapter):
    """
    Reference streaming TTS adapter for testing, staging, and local development.
    Conforms to BaseTTSAdapter with supports_streaming=True and supports_sentence_chunking=True.
    Generates deterministic 16kHz 16-bit mono raw PCM chunks.
    """

    def __init__(
        self,
        provider_name: str = "mock_stream",
        supported_languages: Optional[List[str]] = None,
        supported_voices: Optional[List[str]] = None,
        sample_rate: int = 16000,
        chunk_duration_ms: float = 250.0,
        simulate_error: Optional[Exception] = None,
        error_at_sentence: Optional[int] = None,
        **kwargs: Any,
    ):
        self._provider_name = provider_name
        self._supported_languages = supported_languages or ["en-IN", "te-IN", "hi-IN"]
        self._supported_voices = supported_voices or ["Pranav", "Ananya"]
        self._sample_rate = sample_rate
        self._chunk_duration_ms = chunk_duration_ms
        self._simulate_error = simulate_error
        self._error_at_sentence = error_at_sentence

    @property
    def provider_name(self) -> str:
        """Name of the TTS provider."""
        return self._provider_name

    @property
    def capabilities(self) -> TTSCapabilities:
        """Supported capabilities for MockStreamingTTSAdapter."""
        return TTSCapabilities(
            provider_name=self._provider_name,
            supported_languages=self._supported_languages,
            supported_voices=self._supported_voices,
            supported_output_formats=["audio/pcm", "audio/wav"],
            supports_streaming=True,
            supports_native_streaming=False,
            supports_sentence_chunking=True,
            supports_chunk_streaming=True,
            streaming_sample_rates=[self._sample_rate],
        )

    async def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        language: Optional[str] = None,
        **kwargs: Any,
    ) -> SynthesisResponse:
        """Batch synthesis fallback returning SynthesisResponse with valid WAV header."""
        if self._simulate_error and self._error_at_sentence is None:
            raise self._simulate_error

        # Generate 0.5s of mock audio (16kHz 16-bit mono = 16,000 bytes PCM)
        raw_pcm = b"\x00\x00" * int(self._sample_rate * 0.5)
        wav_header = (
            b"RIFF" + (36 + len(raw_pcm)).to_bytes(4, "little") +
            b"WAVEfmt " + (16).to_bytes(4, "little") +
            (1).to_bytes(2, "little") + (1).to_bytes(2, "little") +
            self._sample_rate.to_bytes(4, "little") +
            (self._sample_rate * 2).to_bytes(4, "little") +
            (2).to_bytes(2, "little") + (16).to_bytes(2, "little") +
            b"data" + len(raw_pcm).to_bytes(4, "little")
        )
        return SynthesisResponse(
            wav_header + raw_pcm,
            mime_type="audio/wav",
            language=language or "en-IN",
            voice=voice or "Pranav",
            provider=self._provider_name,
            duration_seconds=0.5,
        )

    def _build_pcm_chunk(self, c_idx: int, chunks_in_sentence: int) -> bytes:
        """Synthesize one deterministic 16kHz 16-bit mono PCM audio chunk with boundary smoothing."""
        import math
        import struct

        bytes_per_chunk = int(self._sample_rate * 2 * (self._chunk_duration_ms / 1000.0))
        num_samples = bytes_per_chunk // 2
        sine_samples = [
            int(3000.0 * math.sin(2.0 * math.pi * 440.0 * (n / self._sample_rate)))
            for n in range(num_samples)
        ]
        pcm_chunk = struct.pack(f"<{num_samples}h", *sine_samples)
        fade_in = c_idx == 0
        fade_out = c_idx == chunks_in_sentence - 1
        return apply_raised_cosine_envelope(pcm_chunk, fade_in=fade_in, fade_out=fade_out)

    async def _iter_cleaned_sentences(
        self,
        text_stream: Union[AsyncIterator[str], str],
    ) -> AsyncIterator[str]:
        """
        Yield non-empty, speech-cleaned sentences from either a batch string or
        an AsyncIterator[str] without eagerly materializing async iterators.
        """
        if isinstance(text_stream, str):
            clean_text = clean_text_for_speech(text_stream)
            for s in split_sentences_for_speech(clean_text):
                stripped = s.strip()
                if stripped:
                    yield stripped
            return

        async for raw_segment in text_stream:
            if not raw_segment or not raw_segment.strip():
                continue
            cleaned = clean_text_for_speech(raw_segment).strip()
            if not cleaned:
                continue
            for part in split_sentences_for_speech(cleaned):
                stripped = part.strip()
                if stripped:
                    yield stripped

    async def stream_synthesize(
        self,
        text_stream: Union[AsyncIterator[str], str],
        voice: Optional[str] = None,
        language: Optional[str] = None,
        session_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        turn_gen_id: Optional[int] = None,
        **kwargs: Any,
    ) -> AsyncIterator[TTSStreamEvent]:
        """
        Incrementally stream synthesized raw PCM audio chunks for sentences.
        Consumes AsyncIterator[str] sentence-by-sentence via `async for` without
        eagerly buffering the full upstream iterator, emitting AudioChunkStarted
        and initial AudioChunkReady immediately as each sentence arrives.
        """
        sent_iter = self._iter_cleaned_sentences(text_stream)
        seq = 0
        total_chunks = 0
        total_duration_ms = 0.0
        chunks_in_sentence = 2

        try:
            try:
                current_sentence: Optional[str] = await anext(sent_iter)
            except StopAsyncIteration:
                return

            s_idx = 0
            while current_sentence is not None:
                if self._error_at_sentence is not None and s_idx >= self._error_at_sentence:
                    if self._simulate_error:
                        raise self._simulate_error
                    raise TTSException(
                        f"Simulated TTS synthesis failure at sentence {s_idx}.",
                        provider=self._provider_name,
                    )

                seq += 1
                yield AudioChunkStarted(
                    section_index=0,
                    sentence_index=s_idx,
                    text=current_sentence,
                    voice=voice or "Pranav",
                    language=language or "en-IN",
                    session_id=session_id,
                    turn_id=turn_id,
                    turn_gen_id=turn_gen_id,
                    sequence_number=seq,
                    provider=self._provider_name,
                )

                # Emit chunk 0 immediately BEFORE peeking next sentence so sentence 0
                # audio is never blocked waiting on delayed sentence 1+.
                seq += 1
                total_chunks += 1
                total_duration_ms += self._chunk_duration_ms
                yield AudioChunkReady(
                    section_index=0,
                    sentence_index=s_idx,
                    chunk_index=0,
                    audio_bytes=self._build_pcm_chunk(0, chunks_in_sentence),
                    mime_type="audio/pcm",
                    duration_ms=self._chunk_duration_ms,
                    is_final_chunk=False,
                    is_sentence_end=False,
                    session_id=session_id,
                    turn_id=turn_id,
                    turn_gen_id=turn_gen_id,
                    sequence_number=seq,
                    provider=self._provider_name,
                )
                await asyncio.sleep(0.01)

                try:
                    next_sentence: Optional[str] = await anext(sent_iter)
                except StopAsyncIteration:
                    next_sentence = None

                is_final = next_sentence is None
                seq += 1
                total_chunks += 1
                total_duration_ms += self._chunk_duration_ms
                yield AudioChunkReady(
                    section_index=0,
                    sentence_index=s_idx,
                    chunk_index=1,
                    audio_bytes=self._build_pcm_chunk(1, chunks_in_sentence),
                    mime_type="audio/pcm",
                    duration_ms=self._chunk_duration_ms,
                    is_final_chunk=is_final,
                    is_sentence_end=True,
                    session_id=session_id,
                    turn_id=turn_id,
                    turn_gen_id=turn_gen_id,
                    sequence_number=seq,
                    provider=self._provider_name,
                )
                await asyncio.sleep(0.01)

                current_sentence = next_sentence
                s_idx += 1

            seq += 1
            yield AudioStreamCompleted(
                total_chunks=total_chunks,
                total_duration_ms=total_duration_ms,
                session_id=session_id,
                turn_id=turn_id,
                turn_gen_id=turn_gen_id,
                sequence_number=seq,
                provider=self._provider_name,
            )

        except asyncio.CancelledError:
            raise
        finally:
            if hasattr(sent_iter, "aclose"):
                try:
                    await sent_iter.aclose()
                except Exception:
                    pass
            if not isinstance(text_stream, str) and hasattr(text_stream, "aclose"):
                try:
                    await text_stream.aclose()
                except Exception:
                    pass
