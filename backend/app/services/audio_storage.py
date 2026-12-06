"""
Provider-Independent Audio & Media Storage Contract and Local Adapter.

Provides:
1. `AudioStorageProvider` abstract interface supporting:
   - put / put_exclusive / publish_file_atomic
   - get / open_stream (chunked streaming reads/writes)
   - exists / delete / get_metadata
   - Safe opaque object-key generation & strict traversal validation
   - Cleanup/retention integration via opaque DB references
2. `LocalAudioStorageProvider` preserving local development compatibility:
   - Staging-before-publish (`_staging/`) so partial/incomplete uploads are never served
   - Containment checks blocking path traversal and escaping symlinks
   - Backwards-compatible resolution of legacy `AudioArtifact.file_path` rows
3. S3-Compatible Object Storage Readiness Contract (`ObjectStorageConfig`):
   - Checks SDK availability (`boto3` / `botocore`) without importing or installing missing SDKs
   - Fails closed with `StorageConfigurationError` when distributed object storage is configured
     without required SDK/configuration (never silently falling back to local disk or using a fake adapter).
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import importlib.util
import logging
import os
import re
import tempfile
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Dict, Optional, Set, Tuple, Union
from urllib.parse import urlparse

from backend.app.config import ConfigurationError, is_strict_environment

logger = logging.getLogger("uvicorn.error")

STAGING_DIR_NAME: str = "_staging"
TEMP_SYNTHESIS_DIR_NAME: str = "tmp_synthesis"
DEFAULT_KEY_FORMAT: str = "auto"

REQUIRED_S3_SDK_PACKAGES: Tuple[str, ...] = ("boto3", "botocore")
SUPPORTED_STORAGE_PROVIDERS: Set[str] = {"local", "s3", "s3_compatible", "r2", "minio"}
OBJECT_STORAGE_PROVIDERS: Set[str] = {"s3", "s3_compatible", "r2", "minio"}
VALID_KEY_FORMATS: Set[str] = {"auto", "legacy_compatible", "opaque"}

ALLOWED_MEDIA_KINDS: Set[str] = {"audio", "voice_recording", "camera_image"}
ALLOWED_OBJECT_EXTENSIONS: Set[str] = {
    ".wav",
    ".mp3",
    ".webm",
    ".ogg",
    ".m4a",
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}

_ARTIFACT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_SCOPE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_KEY_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_DRIVE_OR_SCHEME_PATTERN = re.compile(r"^(?:[A-Za-z]:|[A-Za-z][A-Za-z0-9+.-]*://)")
_WINDOWS_RESERVED_NAMES: Set[str] = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}

_CONTENT_TYPE_TO_EXT: Dict[str, str] = {
    "audio/wav": ".wav",
    "audio/wave": ".wav",
    "audio/x-wav": ".wav",
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/m4a": ".m4a",
    "audio/x-m4a": ".m4a",
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}


class StorageError(RuntimeError):
    """Base exception for storage provider operations."""


class StorageNotFoundError(StorageError):
    """Raised when the requested object key does not exist in storage."""


class StorageAccessDeniedError(StorageError):
    """Raised when an object key violates containment or targets internal staging/temp storage."""


class StorageKeyExistsError(StorageError):
    """Raised when exclusive write/publish encounters a pre-existing object key."""


class StorageOperationFailedError(StorageError):
    """Raised when a storage read/write/delete fails due to retryable I/O or lock contention."""


class StorageConfigurationError(ConfigurationError):
    """Raised when audio storage configuration or required SDK dependencies are invalid/missing."""


@dataclass(frozen=True)
class StoredObjectMetadata:
    """Provider-independent metadata describing a published stored object."""

    object_key: str
    byte_size: int
    content_type: str
    etag: Optional[str] = None
    last_modified: Optional[datetime.datetime] = None
    provider_name: str = "local"
    media_kind: str = "audio"


@dataclass(frozen=True)
class StoredObjectData:
    """Complete object payload + metadata returned by buffered reads."""

    object_key: str
    data: bytes
    metadata: StoredObjectMetadata


@dataclass(frozen=True)
class ObjectStorageConfig:
    """
    Validated storage configuration contract supporting local development
    and S3-compatible shared object storage readiness.

    Credentials are never included in this config object or logged.
    """

    provider: str
    key_format: str
    local_dir: str
    bucket: Optional[str] = None
    region: Optional[str] = None
    endpoint_url: Optional[str] = None
    key_prefix: str = ""
    use_path_style: bool = False
    sse_algorithm: Optional[str] = "AES256"
    presign_ttl_seconds: int = 300

    @property
    def is_object_storage(self) -> bool:
        return self.provider in OBJECT_STORAGE_PROVIDERS

    @property
    def uses_opaque_db_keys(self) -> bool:
        if self.is_object_storage:
            return True
        return self.key_format == "opaque"


def _has_python_package(package_name: str) -> bool:
    try:
        return importlib.util.find_spec(package_name) is not None
    except ModuleNotFoundError:
        return False


def get_missing_s3_sdk_packages() -> Tuple[str, ...]:
    """Return tuple of missing S3 SDK packages required for S3-compatible adapters."""
    return tuple(pkg for pkg in REQUIRED_S3_SDK_PACKAGES if not _has_python_package(pkg))


def is_staging_or_temp_key(key: str) -> bool:
    """Return True if an object key or path segment references internal staging or temp files."""
    if not key:
        return False
    normalized = key.replace("\\", "/").strip("/")
    segments = [seg for seg in normalized.split("/") if seg]
    if not segments:
        return False
    lowered = [seg.lower() for seg in segments]
    if STAGING_DIR_NAME.lower() in lowered or TEMP_SYNTHESIS_DIR_NAME.lower() in lowered:
        return True
    last = lowered[-1]
    if last.startswith(".cleanup") or last.startswith("tts_slot_") or last.startswith("stage_"):
        return True
    if last.endswith(".tmp") or last.endswith(".part") or ".tmp." in last:
        return True
    return False


def validate_object_key(object_key: str, *, allow_staging: bool = False) -> str:
    """
    Validate and normalize an opaque relative object key using POSIX separators.
    Blocks traversal ('..'), drive letters, URI schemes, NUL bytes, reserved names,
    and unservable internal staging/temp artifacts unless explicitly requested.
    """
    if not isinstance(object_key, str) or not object_key.strip():
        raise StorageAccessDeniedError("Object key cannot be empty.")

    raw = object_key.strip()
    if "\x00" in raw or raw.startswith("/") or raw.startswith("\\"):
        raise StorageAccessDeniedError("Invalid object key format.")
    if _DRIVE_OR_SCHEME_PATTERN.match(raw):
        raise StorageAccessDeniedError("Absolute drive paths and URI schemes are not valid object keys.")

    normalized = raw.replace("\\", "/")
    if "//" in normalized or normalized.endswith("/"):
        raise StorageAccessDeniedError("Object key contains empty path segments.")

    segments = normalized.split("/")
    for seg in segments:
        if seg in (".", "..") or ".." in seg:
            raise StorageAccessDeniedError("Path traversal segments are prohibited in object keys.")
        if not _KEY_SEGMENT_PATTERN.match(seg):
            raise StorageAccessDeniedError(f"Invalid object key segment: '{seg}'.")
        stem = seg.split(".", 1)[0].lower()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise StorageAccessDeniedError("Reserved device name is prohibited in object key.")

    if not allow_staging and is_staging_or_temp_key(normalized):
        raise StorageAccessDeniedError("Temporary or staging artifacts cannot be accessed directly.")

    return "/".join(segments)


def generate_object_key(
    artifact_id: str,
    *,
    extension: str = ".wav",
    media_kind: str = "audio",
    student_scope: Optional[str] = None,
    structured: bool = False,
) -> str:
    """
    Generate a validated, provider-independent opaque object key.

    - `structured=False` (default for audio backwards compatibility): `<artifact_id><extension>`
    - `structured=True` (recommended for shared buckets / Android voice & camera uploads):
      `<media_kind>/<student_scope_or_shared>/<artifact_id><extension>`
    """
    clean_id = (artifact_id or "").strip()
    if not _ARTIFACT_ID_PATTERN.match(clean_id):
        raise StorageAccessDeniedError("Invalid artifact identifier for object key generation.")

    clean_kind = (media_kind or "audio").strip().lower()
    if clean_kind not in ALLOWED_MEDIA_KINDS:
        raise StorageAccessDeniedError(f"Unsupported media_kind: '{media_kind}'.")

    clean_ext = (extension or ".wav").strip().lower()
    if not clean_ext.startswith("."):
        clean_ext = f".{clean_ext}"
    if clean_ext not in ALLOWED_OBJECT_EXTENSIONS:
        raise StorageAccessDeniedError(f"Unsupported object extension: '{extension}'.")

    filename = f"{clean_id}{clean_ext}"
    if not structured:
        return validate_object_key(filename)

    if student_scope:
        scope = student_scope.strip()
        if not _SCOPE_PATTERN.match(scope):
            raise StorageAccessDeniedError("Invalid student scope for structured object key.")
    else:
        scope = "shared"

    return validate_object_key(f"{clean_kind}/{scope}/{filename}")


def extension_from_content_type(content_type: Optional[str], fallback: str = ".wav") -> str:
    base = (content_type or "").split(";")[0].strip().lower()
    return _CONTENT_TYPE_TO_EXT.get(base, fallback)


def compute_bytes_etag(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class AudioStorageProvider(ABC):
    """
    Provider-independent contract for storing, streaming, checking, and deleting
    audio and media artifacts across local development disks or shared object storage.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short identifier of the active storage backend ('local', 's3', ...)."""

    @property
    @abstractmethod
    def is_distributed(self) -> bool:
        """True if stored objects are accessible across separate hosts/instances."""

    @property
    @abstractmethod
    def uses_opaque_db_keys(self) -> bool:
        """True when database records must store opaque object keys rather than local filesystem paths."""

    @abstractmethod
    async def put(
        self,
        object_key: str,
        data: Union[bytes, AsyncIterator[bytes]],
        *,
        content_type: str = "application/octet-stream",
        overwrite: bool = False,
        metadata: Optional[Dict[str, str]] = None,
    ) -> StoredObjectMetadata:
        """Atomically stage and publish payload under `object_key`."""

    @abstractmethod
    async def put_exclusive(
        self,
        artifact_id: str,
        data: Union[bytes, AsyncIterator[bytes]],
        *,
        extension: str = ".wav",
        content_type: str = "audio/wav",
        media_kind: str = "audio",
        student_scope: Optional[str] = None,
        structured: bool = False,
        max_retries: int = 3,
    ) -> Tuple[str, str, StoredObjectMetadata]:
        """
        Atomically publish without overwriting pre-existing objects.
        On key collision, retries with fresh UUIDs up to `max_retries`.
        Returns `(final_artifact_id, object_key, metadata)`.
        """

    @abstractmethod
    async def get(self, object_key: str) -> StoredObjectData:
        """Read entire object payload and metadata. Raises StorageNotFoundError if absent."""

    @abstractmethod
    async def open_stream(
        self,
        object_key: str,
        *,
        chunk_size: int = 65536,
    ) -> Tuple[StoredObjectMetadata, AsyncIterator[bytes]]:
        """Open a streaming reader returning `(metadata, async_chunk_iterator)`."""

    @abstractmethod
    async def exists(self, object_key: str) -> bool:
        """Return True if a published (non-staging) object exists at `object_key`."""

    @abstractmethod
    async def delete(self, object_key: str) -> bool:
        """
        Delete object at `object_key`.
        Returns True if deleted, False if already absent.
        Raises StorageOperationFailedError on retryable/locked failures.
        """

    @abstractmethod
    async def get_metadata(self, object_key: str) -> StoredObjectMetadata:
        """Retrieve size, content type, and timestamps without downloading full payload."""

    @abstractmethod
    def db_reference_for_key(self, object_key: str) -> str:
        """Convert validated `object_key` to the value stored in AudioArtifact / PendingAudioCleanup."""

    @abstractmethod
    def key_from_db_reference(self, db_ref: str) -> str:
        """
        Resolve a stored DB reference (opaque object key or legacy local path) to a validated `object_key`.
        Raises StorageAccessDeniedError on unsafe traversal or out-of-bounds paths.
        """

    def references_match(self, left_ref: str, right_ref: str) -> bool:
        """Compare two stored DB references canonically across opaque keys or legacy paths."""
        try:
            left_key = self.key_from_db_reference(left_ref)
            right_key = self.key_from_db_reference(right_ref)
            return left_key.lower() == right_key.lower()
        except StorageAccessDeniedError:
            return False

    def get_local_path_if_supported(self, object_key: str) -> Optional[str]:
        """Return safe local path only when backend is filesystem-backed; otherwise None."""
        return None


class LocalAudioStorageProvider(AudioStorageProvider):
    """
    Local filesystem implementation of `AudioStorageProvider`.

    Features:
    - Enforces realpath containment under `root_dir` (blocking path traversal and symlink escapes).
    - Isolates incomplete uploads and transcodes in `<root_dir>/_staging/` and blocks serving them.
    - Publishes completed writes atomically (`flush` + `fsync` in `_staging/` then publish).
    - Supports both opaque object keys (`aud_<id>.wav`, `audio/<scope>/<id>.wav`) and
      legacy local `file_path` records strictly contained within `root_dir`.
    """

    def __init__(self, storage_dir: str, *, opaque_db_keys: bool = False):
        if not storage_dir or not str(storage_dir).strip():
            raise StorageConfigurationError("Local audio storage directory cannot be empty.")
        self._raw_root = str(storage_dir)
        self._root_dir = os.path.realpath(self._raw_root)
        self._staging_dir = os.path.realpath(os.path.join(self._root_dir, STAGING_DIR_NAME))
        self._opaque_db_keys = bool(opaque_db_keys)

    @property
    def provider_name(self) -> str:
        return "local"

    @property
    def is_distributed(self) -> bool:
        return False

    @property
    def uses_opaque_db_keys(self) -> bool:
        return self._opaque_db_keys

    @property
    def root_dir(self) -> str:
        return self._root_dir

    @property
    def staging_dir(self) -> str:
        return self._staging_dir

    def _is_contained_path(self, candidate_path: str) -> bool:
        try:
            real_candidate = os.path.realpath(candidate_path)
            if os.path.islink(candidate_path):
                # Also verify raw link parent stays inside root and target doesn't escape root
                parent_real = os.path.realpath(os.path.dirname(os.path.abspath(candidate_path)))
                if os.path.commonpath([parent_real, self._root_dir]) != self._root_dir:
                    return False
            return (
                os.path.commonpath([real_candidate, self._root_dir]) == self._root_dir
                and real_candidate != self._root_dir
            )
        except Exception:
            return False

    def _resolve_key_path(self, object_key: str, *, allow_staging: bool = False) -> Tuple[str, str]:
        normalized_key = validate_object_key(object_key, allow_staging=allow_staging)
        candidate = os.path.join(self._root_dir, *normalized_key.split("/"))
        if not self._is_contained_path(candidate):
            raise StorageAccessDeniedError("Resolved storage path escapes configured root directory.")
        real_path = os.path.realpath(candidate)
        if not allow_staging:
            rel_from_root = os.path.relpath(real_path, self._root_dir).replace("\\", "/")
            if is_staging_or_temp_key(rel_from_root):
                raise StorageAccessDeniedError("Temporary or staging artifacts cannot be accessed directly.")
        return normalized_key, real_path

    def allocate_staging_path(self, extension: str = ".wav") -> str:
        """
        Atomically claim a private staging file inside `<root_dir>/_staging/`.
        Guaranteed invisible to object reads/serving until published via `publish_file_atomic`.
        """
        clean_ext = (extension or ".wav").strip().lower()
        if not clean_ext.startswith("."):
            clean_ext = f".{clean_ext}"
        if clean_ext not in ALLOWED_OBJECT_EXTENSIONS and clean_ext != ".part":
            raise StorageAccessDeniedError(f"Unsupported staging extension: '{extension}'.")

        os.makedirs(self._staging_dir, exist_ok=True)
        for _ in range(5):
            stage_name = f"stage_{uuid.uuid4().hex}{clean_ext}"
            stage_path = os.path.join(self._staging_dir, stage_name)
            try:
                with open(stage_path, "xb"):
                    pass
                return os.path.realpath(stage_path)
            except FileExistsError:
                continue
        raise StorageOperationFailedError("Failed to allocate unique staging file path.")

    def _cleanup_empty_staging_dir(self) -> None:
        try:
            if os.path.isdir(self._staging_dir):
                os.rmdir(self._staging_dir)
        except OSError:
            pass

    def _safe_unlink_staging(self, path: str) -> None:
        try:
            real_p = os.path.realpath(path)
            if os.path.commonpath([real_p, self._staging_dir]) == self._staging_dir and os.path.exists(real_p):
                os.unlink(real_p)
        except OSError:
            pass
        self._cleanup_empty_staging_dir()

    def _publish_staging_sync(
        self,
        staging_path: str,
        target_path: str,
        *,
        overwrite: bool,
    ) -> StoredObjectMetadata:
        real_stage = os.path.realpath(staging_path)
        if os.path.commonpath([real_stage, self._staging_dir]) != self._staging_dir:
            raise StorageAccessDeniedError("Staging path is outside local staging directory.")
        if not os.path.isfile(real_stage):
            raise StorageNotFoundError("Staging file does not exist for publication.")
        if os.path.getsize(real_stage) == 0:
            raise StorageOperationFailedError("Refusing to publish empty staging file.")

        parent_dir = os.path.dirname(target_path)
        if not self._is_contained_path(parent_dir) and os.path.realpath(parent_dir) != self._root_dir:
            raise StorageAccessDeniedError("Target parent directory escapes storage root.")
        os.makedirs(parent_dir, exist_ok=True)

        # Ensure data written by external subprocesses/streams is synced before rename
        try:
            with open(real_stage, "r+b") as sync_f:
                sync_f.flush()
                os.fsync(sync_f.fileno())
        except OSError as sync_err:
            raise StorageOperationFailedError(f"Failed syncing staging file: {type(sync_err).__name__}") from sync_err

        if overwrite:
            os.replace(real_stage, target_path)
        else:
            if hasattr(os, "link"):
                try:
                    os.link(real_stage, target_path)
                except FileExistsError as exists_err:
                    raise StorageKeyExistsError("Object key already exists in storage.") from exists_err
                except OSError:
                    # Fallback if filesystem disallows hardlinks (e.g., cross-device)
                    if os.path.exists(target_path):
                        raise StorageKeyExistsError("Object key already exists in storage.")
                    os.replace(real_stage, target_path)
                else:
                    try:
                        os.unlink(real_stage)
                    except OSError:
                        pass
            else:
                if os.path.exists(target_path):
                    raise StorageKeyExistsError("Object key already exists in storage.")
                os.replace(real_stage, target_path)

        st = os.stat(target_path)
        self._cleanup_empty_staging_dir()
        rel_key = os.path.relpath(target_path, self._root_dir).replace("\\", "/")
        return StoredObjectMetadata(
            object_key=rel_key,
            byte_size=int(st.st_size),
            content_type="audio/wav",
            last_modified=datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc),
            provider_name=self.provider_name,
        )

    async def publish_file_atomic(
        self,
        staging_path: str,
        object_key: str,
        *,
        content_type: str = "audio/wav",
        overwrite: bool = False,
        media_kind: str = "audio",
    ) -> StoredObjectMetadata:
        """
        Atomically publish a completed staging file from `_staging/` to `object_key`.
        Cleans up the staging file on error unless publication fails due to `StorageKeyExistsError`.
        """
        clean_key, target_path = self._resolve_key_path(object_key)
        try:
            meta = await asyncio.to_thread(
                self._publish_staging_sync,
                staging_path,
                target_path,
                overwrite=overwrite,
            )
            return StoredObjectMetadata(
                object_key=clean_key,
                byte_size=meta.byte_size,
                content_type=content_type,
                etag=meta.etag,
                last_modified=meta.last_modified,
                provider_name=self.provider_name,
                media_kind=media_kind,
            )
        except BaseException:
            self._safe_unlink_staging(staging_path)
            raise

    async def publish_staging_exclusive(
        self,
        staging_path: str,
        artifact_id: str,
        *,
        extension: str = ".wav",
        content_type: str = "audio/wav",
        media_kind: str = "audio",
        student_scope: Optional[str] = None,
        structured: bool = False,
        max_retries: int = 3,
    ) -> Tuple[str, str, StoredObjectMetadata]:
        """
        Atomically publish a pre-created staging file to an exclusive collision-free key,
        retrying with fresh UUIDs on collision.
        """
        try:
            for attempt in range(max_retries):
                candidate_id = f"aud_{uuid.uuid4().hex[:12]}" if attempt > 0 else artifact_id
                candidate_key = generate_object_key(
                    candidate_id,
                    extension=extension,
                    media_kind=media_kind,
                    student_scope=student_scope,
                    structured=structured,
                )
                _, target_path = self._resolve_key_path(candidate_key)
                try:
                    meta = await asyncio.to_thread(
                        self._publish_staging_sync,
                        staging_path,
                        target_path,
                        overwrite=False,
                    )
                    return (
                        candidate_id,
                        candidate_key,
                        StoredObjectMetadata(
                            object_key=candidate_key,
                            byte_size=meta.byte_size,
                            content_type=content_type,
                            last_modified=meta.last_modified,
                            provider_name=self.provider_name,
                            media_kind=media_kind,
                        ),
                    )
                except StorageKeyExistsError:
                    logger.warning("Local storage key collision on '%s'; retrying with fresh ID.", candidate_key)
                    continue
            raise StorageOperationFailedError("Failed to publish unique object key after maximum retries.")
        finally:
            self._safe_unlink_staging(staging_path)

    async def put(
        self,
        object_key: str,
        data: Union[bytes, AsyncIterator[bytes]],
        *,
        content_type: str = "application/octet-stream",
        overwrite: bool = False,
        metadata: Optional[Dict[str, str]] = None,
        media_kind: str = "audio",
    ) -> StoredObjectMetadata:
        clean_key, target_path = self._resolve_key_path(object_key)
        if not overwrite and os.path.exists(target_path):
            raise StorageKeyExistsError(f"Object key '{clean_key}' already exists.")

        stage_path = self.allocate_staging_path(extension=".part")
        hasher = hashlib.sha256()
        total_bytes = 0
        try:
            if isinstance(data, (bytes, bytearray)):
                raw_bytes = bytes(data)
                if not raw_bytes:
                    raise StorageOperationFailedError("Cannot store empty object payload.")
                total_bytes = len(raw_bytes)
                hasher.update(raw_bytes)

                def _write_bytes_sync() -> None:
                    with open(stage_path, "wb") as f:
                        f.write(raw_bytes)
                        f.flush()
                        os.fsync(f.fileno())

                write_task = asyncio.ensure_future(asyncio.to_thread(_write_bytes_sync))
                try:
                    await asyncio.shield(write_task)
                except asyncio.CancelledError:
                    # Wait for worker thread to close file handle before unlinking staging file on Windows
                    try:
                        await write_task
                    except BaseException:
                        pass
                    raise
            else:
                with open(stage_path, "wb") as f:
                    async for chunk in data:
                        if chunk:
                            total_bytes += len(chunk)
                            hasher.update(chunk)
                            f.write(chunk)
                    if total_bytes == 0:
                        raise StorageOperationFailedError("Cannot store empty streamed payload.")
                    f.flush()
                    os.fsync(f.fileno())

            published = await self.publish_file_atomic(
                stage_path,
                clean_key,
                content_type=content_type,
                overwrite=overwrite,
                media_kind=media_kind,
            )
            return StoredObjectMetadata(
                object_key=clean_key,
                byte_size=total_bytes,
                content_type=content_type,
                etag=hasher.hexdigest(),
                last_modified=published.last_modified,
                provider_name=self.provider_name,
                media_kind=media_kind,
            )
        except BaseException:
            self._safe_unlink_staging(stage_path)
            raise

    async def put_exclusive(
        self,
        artifact_id: str,
        data: Union[bytes, AsyncIterator[bytes]],
        *,
        extension: str = ".wav",
        content_type: str = "audio/wav",
        media_kind: str = "audio",
        student_scope: Optional[str] = None,
        structured: bool = False,
        max_retries: int = 3,
    ) -> Tuple[str, str, StoredObjectMetadata]:
        if isinstance(data, (bytes, bytearray)):
            buffered_or_stream: Union[bytes, AsyncIterator[bytes]] = bytes(data)
        else:
            # Materialize stream once to staging so retries can re-use without exhausting iterator
            chunks: list[bytes] = []
            async for chunk in data:
                if chunk:
                    chunks.append(chunk)
            buffered_or_stream = b"".join(chunks)

        for attempt in range(max_retries):
            candidate_id = f"aud_{uuid.uuid4().hex[:12]}" if attempt > 0 else artifact_id
            candidate_key = generate_object_key(
                candidate_id,
                extension=extension,
                media_kind=media_kind,
                student_scope=student_scope,
                structured=structured,
            )
            try:
                meta = await self.put(
                    candidate_key,
                    buffered_or_stream,
                    content_type=content_type,
                    overwrite=False,
                    media_kind=media_kind,
                )
                return candidate_id, candidate_key, meta
            except StorageKeyExistsError:
                logger.warning("Local storage key collision on '%s'; retrying with fresh ID.", candidate_key)
                continue
        raise StorageOperationFailedError("Failed to allocate unique object key after maximum retries.")

    async def get(self, object_key: str) -> StoredObjectData:
        clean_key, real_path = self._resolve_key_path(object_key)

        def _read_sync() -> Tuple[bytes, int, float]:
            try:
                with open(real_path, "rb") as f:
                    payload = f.read()
                    st = os.fstat(f.fileno())
                    return payload, int(st.st_size), st.st_mtime
            except FileNotFoundError as exc:
                raise StorageNotFoundError(f"Object '{clean_key}' not found in storage.") from exc
            except OSError as exc:
                raise StorageOperationFailedError(f"Failed reading object '{clean_key}'.") from exc

        payload, byte_size, mtime = await asyncio.to_thread(_read_sync)
        ext = os.path.splitext(clean_key)[1].lower()
        inferred_ct = next((ct for ct, e in _CONTENT_TYPE_TO_EXT.items() if e == ext), "application/octet-stream")
        meta = StoredObjectMetadata(
            object_key=clean_key,
            byte_size=byte_size,
            content_type=inferred_ct,
            etag=compute_bytes_etag(payload),
            last_modified=datetime.datetime.fromtimestamp(mtime, tz=datetime.timezone.utc),
            provider_name=self.provider_name,
        )
        return StoredObjectData(object_key=clean_key, data=payload, metadata=meta)

    async def open_stream(
        self,
        object_key: str,
        *,
        chunk_size: int = 65536,
    ) -> Tuple[StoredObjectMetadata, AsyncIterator[bytes]]:
        clean_key, real_path = self._resolve_key_path(object_key)
        effective_chunk = max(1024, int(chunk_size))

        try:
            fh = open(real_path, "rb")
        except FileNotFoundError as exc:
            raise StorageNotFoundError(f"Object '{clean_key}' not found in storage.") from exc
        except OSError as exc:
            raise StorageOperationFailedError(f"Failed opening stream for '{clean_key}'.") from exc

        try:
            st = os.fstat(fh.fileno())
        except Exception as exc:
            fh.close()
            raise StorageOperationFailedError(f"Failed inspecting stream metadata for '{clean_key}'.") from exc

        ext = os.path.splitext(clean_key)[1].lower()
        inferred_ct = next((ct for ct, e in _CONTENT_TYPE_TO_EXT.items() if e == ext), "application/octet-stream")
        meta = StoredObjectMetadata(
            object_key=clean_key,
            byte_size=int(st.st_size),
            content_type=inferred_ct,
            last_modified=datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc),
            provider_name=self.provider_name,
        )

        async def _chunk_iterator() -> AsyncIterator[bytes]:
            try:
                while True:
                    chunk = await asyncio.to_thread(fh.read, effective_chunk)
                    if not chunk:
                        break
                    yield chunk
            finally:
                try:
                    fh.close()
                except OSError:
                    pass

        return meta, _chunk_iterator()

    async def exists(self, object_key: str) -> bool:
        try:
            _, real_path = self._resolve_key_path(object_key)
        except StorageAccessDeniedError:
            return False
        return os.path.isfile(real_path)

    async def delete(self, object_key: str) -> bool:
        clean_key, real_path = self._resolve_key_path(object_key)
        if not os.path.exists(real_path):
            return False
        try:
            os.remove(real_path)
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise StorageOperationFailedError(f"Failed deleting object '{clean_key}'.") from exc

    async def get_metadata(self, object_key: str) -> StoredObjectMetadata:
        clean_key, real_path = self._resolve_key_path(object_key)
        try:
            st = os.stat(real_path)
        except FileNotFoundError as exc:
            raise StorageNotFoundError(f"Object '{clean_key}' not found in storage.") from exc
        except OSError as exc:
            raise StorageOperationFailedError(f"Failed inspecting metadata for '{clean_key}'.") from exc

        ext = os.path.splitext(clean_key)[1].lower()
        inferred_ct = next((ct for ct, e in _CONTENT_TYPE_TO_EXT.items() if e == ext), "application/octet-stream")
        return StoredObjectMetadata(
            object_key=clean_key,
            byte_size=int(st.st_size),
            content_type=inferred_ct,
            last_modified=datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc),
            provider_name=self.provider_name,
        )

    def db_reference_for_key(self, object_key: str) -> str:
        clean_key, real_path = self._resolve_key_path(object_key)
        if self._opaque_db_keys:
            return clean_key
        # Backwards-compatible local reference preserving existing local path expectations
        return os.path.join(self._raw_root, *clean_key.split("/")) if os.path.isabs(self._raw_root) else real_path

    def key_from_db_reference(self, db_ref: str) -> str:
        if not isinstance(db_ref, str) or not db_ref.strip():
            raise StorageAccessDeniedError("Empty database audio reference.")

        cleaned = db_ref.strip()
        # Case 1: Looks like a local filesystem path (absolute, backslash, or explicit drive)
        if os.path.isabs(cleaned) or _DRIVE_OR_SCHEME_PATTERN.match(cleaned):
            if not self._is_contained_path(cleaned):
                raise StorageAccessDeniedError("Legacy filesystem reference escapes configured audio storage root.")
            rel = os.path.relpath(os.path.realpath(cleaned), self._root_dir).replace("\\", "/")
            return validate_object_key(rel)

        # Case 2: Relative/opaque object key
        return validate_object_key(cleaned)

    def get_local_path_if_supported(self, object_key: str) -> Optional[str]:
        _, real_path = self._resolve_key_path(object_key)
        return real_path

    def cleanup_stale_staging(self, max_age_seconds: float = 3600.0) -> int:
        """Sweep abandoned temporary files inside `<root_dir>/_staging/` older than `max_age_seconds`."""
        if not os.path.isdir(self._staging_dir):
            return 0
        now_ts = datetime.datetime.now(datetime.timezone.utc).timestamp()
        purged = 0
        try:
            entries = os.listdir(self._staging_dir)
        except OSError:
            return 0

        for name in entries:
            candidate = os.path.join(self._staging_dir, name)
            try:
                real_candidate = os.path.realpath(candidate)
                if os.path.commonpath([real_candidate, self._staging_dir]) != self._staging_dir:
                    continue
                if not os.path.isfile(real_candidate):
                    continue
                age = now_ts - os.stat(real_candidate).st_mtime
                if age >= max_age_seconds:
                    os.unlink(real_candidate)
                    purged += 1
            except OSError:
                continue
        self._cleanup_empty_staging_dir()
        return purged


def get_object_storage_config(
    storage_dir: Optional[str] = None,
    *,
    strict: Optional[bool] = None,
) -> ObjectStorageConfig:
    """
    Parse and validate audio/media storage configuration without ever printing credentials.
    Fails closed when non-local object storage is requested without required settings/SDKs.
    """
    raw_provider = (os.getenv("AUDIO_STORAGE_PROVIDER", "local") or "local").strip().lower()
    if raw_provider not in SUPPORTED_STORAGE_PROVIDERS:
        raise StorageConfigurationError(
            f"Unsupported AUDIO_STORAGE_PROVIDER '{raw_provider}'. "
            f"Allowed values: {sorted(SUPPORTED_STORAGE_PROVIDERS)}."
        )

    raw_key_format = (os.getenv("AUDIO_STORAGE_KEY_FORMAT", DEFAULT_KEY_FORMAT) or DEFAULT_KEY_FORMAT).strip().lower()
    if raw_key_format not in VALID_KEY_FORMATS:
        raise StorageConfigurationError(
            f"Invalid AUDIO_STORAGE_KEY_FORMAT '{raw_key_format}'. "
            f"Allowed values: {sorted(VALID_KEY_FORMATS)}."
        )

    resolved_local_dir = (
        storage_dir
        if storage_dir is not None
        else os.getenv("AUDIO_STORAGE_DIR") or tempfile.gettempdir()
    )
    if not str(resolved_local_dir).strip():
        raise StorageConfigurationError("AUDIO_STORAGE_DIR cannot be empty.")

    bucket = (os.getenv("AUDIO_S3_BUCKET") or "").strip() or None
    region = (os.getenv("AUDIO_S3_REGION") or "").strip() or None
    endpoint_url = (os.getenv("AUDIO_S3_ENDPOINT_URL") or "").strip() or None
    key_prefix = (os.getenv("AUDIO_S3_PREFIX") or "").strip().strip("/")
    use_path_style = (os.getenv("AUDIO_S3_PATH_STYLE", "false") or "false").strip().lower() in ("1", "true", "yes")
    sse_algo = (os.getenv("AUDIO_S3_SSE_ALGORITHM", "AES256") or "").strip() or None

    raw_ttl = (os.getenv("AUDIO_S3_PRESIGN_TTL_SECONDS", "300") or "300").strip()
    try:
        presign_ttl = int(raw_ttl)
    except ValueError as exc:
        raise StorageConfigurationError("AUDIO_S3_PRESIGN_TTL_SECONDS must be a positive integer.") from exc
    if presign_ttl <= 0 or presign_ttl > 86400:
        raise StorageConfigurationError("AUDIO_S3_PRESIGN_TTL_SECONDS must be between 1 and 86400.")

    if endpoint_url is not None:
        parsed = urlparse(endpoint_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise StorageConfigurationError("AUDIO_S3_ENDPOINT_URL must be a valid http:// or https:// URL.")
        if parsed.username or parsed.password:
            raise StorageConfigurationError(
                "AUDIO_S3_ENDPOINT_URL must not embed credentials; use IAM roles or standard credential env vars."
            )

    if raw_provider in OBJECT_STORAGE_PROVIDERS:
        if raw_key_format == "legacy_compatible":
            raise StorageConfigurationError(
                "AUDIO_STORAGE_KEY_FORMAT='legacy_compatible' is incompatible with distributed object storage; use 'opaque' or 'auto'."
            )
        missing_sdk = get_missing_s3_sdk_packages()
        if missing_sdk:
            raise StorageConfigurationError(
                f"AUDIO_STORAGE_PROVIDER='{raw_provider}' requires missing SDK package(s): {', '.join(missing_sdk)}. "
                "Install the required S3 SDK or set AUDIO_STORAGE_PROVIDER='local' for single-host development."
            )
        if not bucket:
            raise StorageConfigurationError(
                f"AUDIO_STORAGE_PROVIDER='{raw_provider}' requires AUDIO_S3_BUCKET to be configured."
            )
        if not region and not endpoint_url:
            raise StorageConfigurationError(
                f"AUDIO_STORAGE_PROVIDER='{raw_provider}' requires AUDIO_S3_REGION or AUDIO_S3_ENDPOINT_URL."
            )

    _ = is_strict_environment() if strict is None else strict
    return ObjectStorageConfig(
        provider=raw_provider,
        key_format=raw_key_format,
        local_dir=os.path.realpath(resolved_local_dir),
        bucket=bucket,
        region=region,
        endpoint_url=endpoint_url,
        key_prefix=key_prefix,
        use_path_style=use_path_style,
        sse_algorithm=sse_algo,
        presign_ttl_seconds=presign_ttl,
    )


def validate_audio_storage_config(
    storage_dir: Optional[str] = None,
    *,
    strict: Optional[bool] = None,
) -> ObjectStorageConfig:
    """Validate storage configuration cleanly during startup config validation."""
    return get_object_storage_config(storage_dir=storage_dir, strict=strict)


def get_audio_storage_provider(
    storage_dir: Optional[str] = None,
    *,
    strict: Optional[bool] = None,
) -> AudioStorageProvider:
    """
    Construct the configured `AudioStorageProvider`.
    Fails closed for non-local providers if SDK dependencies or bucket config are unavailable.
    """
    cfg = get_object_storage_config(storage_dir=storage_dir, strict=strict)
    if cfg.provider == "local":
        return LocalAudioStorageProvider(
            storage_dir=storage_dir or cfg.local_dir,
            opaque_db_keys=cfg.uses_opaque_db_keys,
        )

    raise StorageConfigurationError(
        f"Object storage adapter for provider '{cfg.provider}' is not enabled in this build "
        f"(S3 SDK readiness check: missing {', '.join(get_missing_s3_sdk_packages()) or 'adapter registration'})."
    )
