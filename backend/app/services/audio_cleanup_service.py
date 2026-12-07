import ntpath
import os
import uuid
import hashlib
import logging
import asyncio
import datetime
from enum import Enum
from typing import Optional, Tuple, List
from sqlalchemy import select, delete, func, update
from sqlalchemy.ext.asyncio import AsyncSession, AsyncConnection

from backend.app.db.models.audio import AudioArtifact, PendingAudioCleanup
from backend.app.db.models.quiz import StudentAnswer
from backend.app.db.session import async_session_maker
from backend.app.services.audio_storage import (
    AudioStorageProvider,
    LocalAudioStorageProvider,
    StorageAccessDeniedError,
    StorageOperationFailedError,
)

logger = logging.getLogger("uvicorn.error")

def log_audio_recovery_event(
    severity: str,
    event: str,
    recovery_status: str,
    target_path: str,
    manual_recovery_required: bool = False,
) -> None:
    """
    Sanitized structured logging for audio lifecycle events.
    Guarantees zero leakage of raw absolute paths, Windows usernames, or student PII.
    Logs opaque base filename and a truncated SHA-256 pseudonymous correlation identifier.
    """
    # Extract base filename across both Windows (\) and POSIX (/) separators regardless of host OS.
    file_identifier = ntpath.basename((target_path or "").strip()) or "unknown"
    canonical = os.path.normcase(os.path.realpath(target_path))
    correlation_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    log_msg = (
        f"AudioLifecycleEvent: event={event} "
        f"status={recovery_status} "
        f"file={file_identifier} "
        f"correlation_id=sha256:{correlation_id} "
        f"manual_recovery_required={manual_recovery_required}"
    )
    if severity == "CRITICAL":
        logger.critical(log_msg)
    elif severity == "WARNING":
        logger.warning(log_msg)
    else:
        logger.info(log_msg)

class RecoveryOutcome(Enum):
    COMMIT_VERIFIED = "COMMIT_VERIFIED"
    ORPHAN_DELETED = "ORPHAN_DELETED"
    ORPHAN_ENQUEUED = "ORPHAN_ENQUEUED"
    SETTLEMENT_UNCERTAIN = "SETTLEMENT_UNCERTAIN"

class RecoveryFailureError(RuntimeError):
    """Raised when recovery settlement fails or outcome is uncertain."""
    def __init__(self, message: str, outcome: RecoveryOutcome, cause: Optional[BaseException] = None):
        super().__init__(message)
        self.outcome = outcome
        self.cause = cause

def is_safe_audio_path(target_path: str, storage_dir: str) -> bool:
    """
    Ensure target path is strictly contained within storage_dir.
    Prevents path traversal outside audio storage root.
    """
    try:
        real_target = os.path.realpath(target_path)
        real_storage = os.path.realpath(storage_dir)
        return os.path.commonpath([real_target, real_storage]) == real_storage
    except Exception:
        return False

def safe_delete_audio_file(file_path: str, storage_dir: str) -> bool:
    """
    Safely delete a physical audio file from disk after verifying path boundary.
    """
    if not is_safe_audio_path(file_path, storage_dir):
        return False
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
            return True
        except OSError:
            return False
    return False

def _resolve_storage_provider(
    storage_dir: str,
    storage_provider: Optional[AudioStorageProvider] = None,
) -> AudioStorageProvider:
    if storage_provider is not None:
        return storage_provider
    return LocalAudioStorageProvider(storage_dir)


def _is_valid_storage_ref(
    target_ref: str,
    storage_dir: str,
    storage_provider: Optional[AudioStorageProvider] = None,
) -> bool:
    if storage_provider is None or storage_provider.provider_name == "local":
        if is_safe_audio_path(target_ref, storage_dir):
            return True
        provider = _resolve_storage_provider(storage_dir, storage_provider)
        try:
            provider.key_from_db_reference(target_ref)
            return True
        except StorageAccessDeniedError:
            return False
    try:
        storage_provider.key_from_db_reference(target_ref)
        return True
    except StorageAccessDeniedError:
        return False


async def _delete_storage_ref(
    target_ref: str,
    storage_dir: str,
    storage_provider: Optional[AudioStorageProvider] = None,
) -> Tuple[bool, bool]:
    """
    Delete a stored audio artifact referenced by `target_ref`.
    Returns `(deleted, still_exists_for_retry)`.
    Preserves `safe_delete_audio_file` and `os.remove` behavior for local storage
    while supporting provider-independent deletion/retry for shared object stores.
    """
    provider = _resolve_storage_provider(storage_dir, storage_provider)
    if provider.provider_name == "local":
        try:
            key = provider.key_from_db_reference(target_ref)
        except StorageAccessDeniedError:
            return False, False
        local_path = provider.get_local_path_if_supported(key) or target_ref
        if safe_delete_audio_file(local_path, provider.root_dir):
            if isinstance(provider, LocalAudioStorageProvider):
                provider._cleanup_empty_staging_dir()
            return True, False
        if os.path.exists(local_path):
            return False, True
        return False, False

    try:
        key = provider.key_from_db_reference(target_ref)
    except StorageAccessDeniedError:
        return False, False

    try:
        deleted = await provider.delete(key)
        return deleted, False
    except StorageOperationFailedError:
        return False, True


async def _enqueue_partial_cleanup_fallback(
    target_path: str,
    storage_dir: str,
    write_err: BaseException,
    storage_provider: Optional[AudioStorageProvider] = None,
) -> None:
    """Fallback helper when immediate deletion of partial file fails."""
    if not _is_valid_storage_ref(target_path, storage_dir, storage_provider):
        return
    try:
        async with async_session_maker() as queue_session:
            pending = PendingAudioCleanup(
                file_path=target_path,
                attempts=1,
                last_error=f"Partial write cleanup failed: {type(write_err).__name__}",
            )
            queue_session.add(pending)
            await queue_session.commit()
    except Exception:
        log_audio_recovery_event(
            severity="CRITICAL",
            event="partial_file_queue_failed",
            recovery_status="MANUAL_RECOVERY_REQUIRED",
            target_path=target_path,
            manual_recovery_required=True,
        )

async def create_exclusive_audio_file(
    storage_dir: str,
    audio_id: str,
    data: bytes,
    max_retries: int = 3,
) -> Tuple[str, str]:
    """
    Atomically creates an audio file with exclusive creation (O_CREAT | O_EXCL).
    Guarantees:
    - Pre-existing collision files are never overwritten or deleted.
    - On collision (FileExistsError), retries up to max_retries with a fresh UUID.
    - If write, flush, or fsync fails, safely cleans up ONLY the file created by this operation.
    - If cleanup fails, enqueues to PendingAudioCleanup via a fresh session.
    - If queue insertion fails, logs sanitized CRITICAL alert.
    """
    for attempt in range(max_retries):
        current_id = f"aud_{uuid.uuid4().hex[:12]}" if attempt > 0 else audio_id
        target_path = os.path.join(storage_dir, f"{current_id}.wav")

        if not is_safe_audio_path(target_path, storage_dir):
            raise ValueError(f"Invalid storage path traversal detected for {target_path}")

        f = None
        file_created_by_us = False
        try:
            f = open(target_path, "xb")
            file_created_by_us = True

            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            return current_id, target_path

        except FileExistsError:
            # Collision with pre-existing file: NEVER touch or delete
            logger.warning("Audio path collision on %s; retrying with fresh UUID.", current_id)
            continue

        except Exception as write_err:
            if f and not f.closed:
                try:
                    f.close()
                except Exception:
                    pass

            # Only delete if created and owned by this operation
            if file_created_by_us and os.path.exists(target_path):
                if not safe_delete_audio_file(target_path, storage_dir):
                    await _enqueue_partial_cleanup_fallback(target_path, storage_dir, write_err)

            raise write_err

    raise RuntimeError("Failed to allocate unique audio artifact storage path after maximum retries.")

async def reserve_exclusive_audio_path(
    storage_dir: str,
    audio_id: str,
    max_retries: int = 3,
) -> Tuple[str, str]:
    """
    Atomically claims a unique audio file path using exclusive creation ('xb').
    Useful for converters/transcoders (e.g. ffmpeg) requiring a pre-claimed output path.
    """
    for attempt in range(max_retries):
        current_id = f"aud_{uuid.uuid4().hex[:12]}" if attempt > 0 else audio_id
        target_path = os.path.join(storage_dir, f"{current_id}.wav")
        if not is_safe_audio_path(target_path, storage_dir):
            raise ValueError(f"Invalid storage path traversal detected for {target_path}")
        try:
            with open(target_path, "xb"):
                pass  # create 0-byte placeholder
            return current_id, target_path
        except FileExistsError:
            logger.warning("Audio path collision on %s; retrying with fresh UUID.", current_id)
            continue
    raise RuntimeError("Failed to allocate unique audio artifact storage path after maximum retries.")

async def _recover_unsettled_audio_commit(
    retained_conn: AsyncConnection,
    target_path: str,
    storage_dir: str,
    original_err: BaseException,
    storage_provider: Optional[AudioStorageProvider] = None,
) -> RecoveryOutcome:
    """
    Executes fail-closed recovery for an unsettled audio commit:
    1. Invalidates the retained connection to force the aiosqlite worker thread to join.
    2. Opens a fresh database session to verify if AudioArtifact actually committed.
    3. If committed -> PRESERVES file (COMMIT_VERIFIED).
    4. If confirmed absent -> safely deletes orphan file (ORPHAN_DELETED) or enqueues (ORPHAN_ENQUEUED).
    5. If invalidation or verification fails -> SETTLEMENT_UNCERTAIN (preserves file on disk).
    """
    invalidation_ok = False
    try:
        await retained_conn.invalidate()
        invalidation_ok = True
    except Exception as inv_err:
        logger.warning("Retained connection invalidation failed during recovery: %s", type(inv_err).__name__)

    if not invalidation_ok:
        log_audio_recovery_event(
            severity="CRITICAL",
            event="commit_invalidation_failed",
            recovery_status="SETTLEMENT_UNCERTAIN",
            target_path=target_path,
            manual_recovery_required=True,
        )
        return RecoveryOutcome.SETTLEMENT_UNCERTAIN

    try:
        async with async_session_maker() as verify_session:
            stmt = select(AudioArtifact).where(
                func.replace(func.lower(AudioArtifact.file_path), "/", "\\") ==
                func.replace(func.lower(target_path), "/", "\\")
            )
            res = await verify_session.execute(stmt)
            committed_artifact = res.scalar_one_or_none()

            if committed_artifact:
                log_audio_recovery_event(
                    severity="WARNING",
                    event="commit_ambiguity_resolved",
                    recovery_status="COMMIT_VERIFIED",
                    target_path=target_path,
                    manual_recovery_required=False,
                )
                return RecoveryOutcome.COMMIT_VERIFIED

            deleted, still_exists = await _delete_storage_ref(
                target_path,
                storage_dir,
                storage_provider=storage_provider,
            )
            if deleted:
                log_audio_recovery_event(
                    severity="INFO",
                    event="orphan_audio_removed",
                    recovery_status="ORPHAN_DELETED",
                    target_path=target_path,
                    manual_recovery_required=False,
                )
                return RecoveryOutcome.ORPHAN_DELETED

            if still_exists and _is_valid_storage_ref(target_path, storage_dir, storage_provider):
                pending = PendingAudioCleanup(
                    file_path=target_path,
                    attempts=1,
                    last_error=f"Unlinked failed after verified abort: {type(original_err).__name__}",
                )
                verify_session.add(pending)
                await verify_session.commit()
                log_audio_recovery_event(
                    severity="WARNING",
                    event="orphan_audio_enqueued",
                    recovery_status="ORPHAN_ENQUEUED",
                    target_path=target_path,
                    manual_recovery_required=False,
                )
                return RecoveryOutcome.ORPHAN_ENQUEUED

            return RecoveryOutcome.ORPHAN_DELETED
    except Exception:
        log_audio_recovery_event(
            severity="CRITICAL",
            event="commit_verification_failed",
            recovery_status="SETTLEMENT_UNCERTAIN",
            target_path=target_path,
            manual_recovery_required=True,
        )
        return RecoveryOutcome.SETTLEMENT_UNCERTAIN

async def wait_for_recovery_settlement(
    recovery_task: asyncio.Task,
    original_cancellation: bool,
) -> RecoveryOutcome:
    """
    Waits for recovery_task to complete under shielding across repeated cancellations.
    Guarantees:
    - Outer task cannot return before recovery_task completes.
    - Outer cancellation signals are intercepted and re-raised at the end.
    - Recovery failures raise RecoveryFailureError and never return normally as success.
    - Process termination signals (KeyboardInterrupt, SystemExit) are never swallowed.
    """
    outer_cancellation_count = 1 if original_cancellation else 0
    recovery_exception: Optional[BaseException] = None

    while not recovery_task.done():
        try:
            await asyncio.shield(recovery_task)
        except asyncio.CancelledError:
            if recovery_task.done() and recovery_task.cancelled():
                break
            outer_cancellation_count += 1
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            recovery_exception = exc
            break

    assert recovery_task.done(), "recovery_task must be complete before returning"

    outcome: RecoveryOutcome
    if recovery_task.cancelled():
        outcome = RecoveryOutcome.SETTLEMENT_UNCERTAIN
    elif recovery_exception is not None or recovery_task.exception() is not None:
        exc = recovery_exception or recovery_task.exception()
        outcome = RecoveryOutcome.SETTLEMENT_UNCERTAIN
    else:
        outcome = recovery_task.result()

    if outer_cancellation_count > 0:
        raise asyncio.CancelledError(f"Request cancelled ({outer_cancellation_count} signals handled)")

    if outcome == RecoveryOutcome.SETTLEMENT_UNCERTAIN:
        err = recovery_exception or (recovery_task.exception() if not recovery_task.cancelled() else None)
        raise RecoveryFailureError(
            "Settlement recovery failed or outcome uncertain; file preserved.",
            outcome=outcome,
            cause=err,
        ) from err

    return outcome

async def safe_commit_audio_artifact(
    db: AsyncSession,
    artifact: AudioArtifact,
    target_path: str,
    storage_dir: str,
    storage_provider: Optional[AudioStorageProvider] = None,
) -> None:
    """
    Safely commits an AudioArtifact with guaranteed settlement on failure or cancellation.
    Retains the exact connection identity before commit and ensures fail-closed recovery.
    """
    conn = await db.connection()
    db.add(artifact)

    recovery_task: Optional[asyncio.Task] = None
    try:
        await db.commit()
        return
    except (Exception, asyncio.CancelledError) as original_err:
        is_cancelled = isinstance(original_err, asyncio.CancelledError)

        recovery_task = asyncio.create_task(
            _recover_unsettled_audio_commit(
                retained_conn=conn,
                target_path=target_path,
                storage_dir=storage_dir,
                original_err=original_err,
                storage_provider=storage_provider,
            )
        )

        try:
            await wait_for_recovery_settlement(
                recovery_task=recovery_task,
                original_cancellation=is_cancelled,
            )
        except asyncio.CancelledError:
            raise
        except RecoveryFailureError as rec_err:
            if not is_cancelled:
                raise rec_err from original_err
            raise

        if not is_cancelled:
            raise original_err

async def cleanup_created_audio_files(
    created_files: List[Tuple[str, str]],
    storage_dir: str,
    original_err: Optional[BaseException] = None,
    storage_provider: Optional[AudioStorageProvider] = None,
) -> None:
    """
    Cleans up stored audio objects created during a request when the request
    aborts before committing to the database.
    Guarantees:
    - Safely deletes uncommitted files/objects using the active storage provider.
    - If deletion fails, enqueues to PendingAudioCleanup via a fresh session.
    - If enqueue fails, logs sanitized CRITICAL alert.
    - Never raises an exception, ensuring original error is not masked.
    """
    if not created_files:
        return
    for aud_id, file_path in created_files:
        try:
            deleted, still_exists = await _delete_storage_ref(
                file_path,
                storage_dir,
                storage_provider=storage_provider,
            )
            if deleted:
                log_audio_recovery_event(
                    severity="INFO",
                    event="pre_commit_cleanup_removed",
                    recovery_status="ORPHAN_DELETED",
                    target_path=file_path,
                )
            elif still_exists and _is_valid_storage_ref(file_path, storage_dir, storage_provider):
                await _enqueue_partial_cleanup_fallback(
                    target_path=file_path,
                    storage_dir=storage_dir,
                    write_err=original_err or RuntimeError("Pre-commit cleanup failed"),
                    storage_provider=storage_provider,
                )
        except Exception as cleanup_err:
            logger.warning("Error during pre-commit cleanup for %s: %s", aud_id, cleanup_err)

async def _recover_unsettled_audio_commit_batch(
    retained_conn: AsyncConnection,
    artifacts: List[Tuple[str, str]],
    storage_dir: str,
    original_err: BaseException,
    storage_provider: Optional[AudioStorageProvider] = None,
) -> RecoveryOutcome:
    """
    Executes fail-closed recovery for an unsettled audio commit involving multiple artifacts:
    1. Invalidates the retained connection to force the aiosqlite worker thread to join.
    2. Opens a fresh database session to verify each AudioArtifact by exact ID and file path.
    3. If committed -> PRESERVES file (COMMIT_VERIFIED).
    4. If confirmed absent -> safely deletes orphan file (ORPHAN_DELETED) or enqueues (ORPHAN_ENQUEUED).
    5. If invalidation or verification fails -> SETTLEMENT_UNCERTAIN (preserves files on disk).
    """
    invalidation_ok = False
    try:
        await retained_conn.invalidate()
        invalidation_ok = True
    except Exception as inv_err:
        logger.warning("Retained connection invalidation failed during batch recovery: %s", type(inv_err).__name__)

    if not invalidation_ok:
        for aud_id, target_path in artifacts:
            log_audio_recovery_event(
                severity="CRITICAL",
                event="batch_commit_invalidation_failed",
                recovery_status="SETTLEMENT_UNCERTAIN",
                target_path=target_path,
                manual_recovery_required=True,
            )
        return RecoveryOutcome.SETTLEMENT_UNCERTAIN

    try:
        async with async_session_maker() as verify_session:
            any_uncertain = False
            all_committed = True
            all_deleted = True

            for aud_id, target_path in artifacts:
                try:
                    stmt = select(AudioArtifact).where(
                        AudioArtifact.id == aud_id,
                        func.replace(func.lower(AudioArtifact.file_path), "/", "\\") ==
                        func.replace(func.lower(target_path), "/", "\\")
                    )
                    res = await verify_session.execute(stmt)
                    committed_artifact = res.scalar_one_or_none()

                    if committed_artifact:
                        log_audio_recovery_event(
                            severity="WARNING",
                            event="batch_commit_ambiguity_resolved",
                            recovery_status="COMMIT_VERIFIED",
                            target_path=target_path,
                            manual_recovery_required=False,
                        )
                        all_deleted = False
                        continue

                    # Confirmed uncommitted
                    all_committed = False
                    deleted, still_exists = await _delete_storage_ref(
                        target_path,
                        storage_dir,
                        storage_provider=storage_provider,
                    )
                    if deleted:
                        log_audio_recovery_event(
                            severity="INFO",
                            event="batch_orphan_audio_removed",
                            recovery_status="ORPHAN_DELETED",
                            target_path=target_path,
                            manual_recovery_required=False,
                        )
                    elif still_exists and _is_valid_storage_ref(target_path, storage_dir, storage_provider):
                        pending = PendingAudioCleanup(
                            file_path=target_path,
                            attempts=1,
                            last_error=f"Unlinked failed after verified batch abort: {type(original_err).__name__}",
                        )
                        verify_session.add(pending)
                        await verify_session.commit()
                        log_audio_recovery_event(
                            severity="WARNING",
                            event="batch_orphan_audio_enqueued",
                            recovery_status="ORPHAN_ENQUEUED",
                            target_path=target_path,
                            manual_recovery_required=False,
                        )
                        all_deleted = False
                except Exception as item_err:
                    logger.warning("Verification error for artifact %s: %s", aud_id, item_err)
                    log_audio_recovery_event(
                        severity="CRITICAL",
                        event="batch_artifact_verification_failed",
                        recovery_status="SETTLEMENT_UNCERTAIN",
                        target_path=target_path,
                        manual_recovery_required=True,
                    )
                    any_uncertain = True

            if any_uncertain:
                return RecoveryOutcome.SETTLEMENT_UNCERTAIN
            if all_committed:
                return RecoveryOutcome.COMMIT_VERIFIED
            if all_deleted:
                return RecoveryOutcome.ORPHAN_DELETED
            return RecoveryOutcome.ORPHAN_ENQUEUED
    except Exception:
        for aud_id, target_path in artifacts:
            log_audio_recovery_event(
                severity="CRITICAL",
                event="batch_commit_verification_failed",
                recovery_status="SETTLEMENT_UNCERTAIN",
                target_path=target_path,
                manual_recovery_required=True,
            )
        return RecoveryOutcome.SETTLEMENT_UNCERTAIN

async def safe_commit_audio_artifacts_batch(
    db: AsyncSession,
    artifacts: List[AudioArtifact],
    storage_dir: str,
    storage_provider: Optional[AudioStorageProvider] = None,
) -> None:
    """
    Safely commits a database transaction containing multiple AudioArtifact rows,
    guaranteeing atomic batch settlement on commit failure or cancellation.
    """
    if not artifacts:
        await db.commit()
        return

    conn = await db.connection()
    for art in artifacts:
        db.add(art)

    recovery_task: Optional[asyncio.Task] = None
    try:
        await db.commit()
        return
    except (Exception, asyncio.CancelledError) as original_err:
        is_cancelled = isinstance(original_err, asyncio.CancelledError)

        artifact_pairs = [(art.id, art.file_path) for art in artifacts]
        recovery_task = asyncio.create_task(
            _recover_unsettled_audio_commit_batch(
                retained_conn=conn,
                artifacts=artifact_pairs,
                storage_dir=storage_dir,
                original_err=original_err,
                storage_provider=storage_provider,
            )
        )

        try:
            await wait_for_recovery_settlement(
                recovery_task=recovery_task,
                original_cancellation=is_cancelled,
            )
        except asyncio.CancelledError:
            raise
        except RecoveryFailureError as rec_err:
            if not is_cancelled:
                raise rec_err from original_err
            raise

        if not is_cancelled:
            raise original_err

class AudioCleanupService:
    @staticmethod
    async def delete_student_audio_files(
        db: AsyncSession,
        student_id: str,
        storage_dir: str,
        storage_provider: Optional[AudioStorageProvider] = None,
    ) -> int:
        """
        Delete all stored audio objects associated with a student before database record deletion.
        If deletion fails (e.g. file locked or transient storage error), enqueues the reference
        into PendingAudioCleanup so the system never silently loses track of orphaned objects.
        """
        stmt = select(AudioArtifact).where(AudioArtifact.student_id == student_id)
        res = await db.execute(stmt)
        artifacts = res.scalars().all()

        deleted_count = 0
        for art in artifacts:
            deleted, still_exists = await _delete_storage_ref(
                art.file_path,
                storage_dir,
                storage_provider=storage_provider,
            )
            if deleted:
                deleted_count += 1
            elif still_exists:
                pending = PendingAudioCleanup(
                    file_path=art.file_path,
                    attempts=1,
                    last_error="Initial deletion failed during account deletion (locked or permission error)",
                )
                db.add(pending)
        return deleted_count

    @staticmethod
    async def cleanup_expired_audio(
        db: AsyncSession,
        storage_dir: str,
        storage_provider: Optional[AudioStorageProvider] = None,
        *,
        batch_size: int = 100,
    ) -> int:
        """
        Query and delete up to `batch_size` expired audio artifacts (`expires_at <= now`).
        Deletes stored objects and database artifact records; enqueues retryable deletion failures.
        Missing storage objects are handled cleanly so stale DB metadata still clears.
        """
        now = datetime.datetime.now(datetime.timezone.utc)
        limit = max(1, int(batch_size))
        stmt = (
            select(AudioArtifact)
            .where(AudioArtifact.expires_at <= now)
            .order_by(AudioArtifact.expires_at.asc())
            .limit(limit)
        )
        res = await db.execute(stmt)
        expired_artifacts = res.scalars().all()

        if not expired_artifacts:
            return 0

        cleaned_count = 0
        for art in expired_artifacts:
            deleted, still_exists = await _delete_storage_ref(
                art.file_path,
                storage_dir,
                storage_provider=storage_provider,
            )
            if not deleted and still_exists:
                pending = PendingAudioCleanup(
                    file_path=art.file_path,
                    attempts=1,
                    last_error="Retention deletion failed (file locked or permission error)",
                )
                db.add(pending)
            await db.execute(
                update(StudentAnswer)
                .where(
                    StudentAnswer.audio_file_id == art.id,
                    StudentAnswer.student_id == art.student_id,
                )
                .values(audio_file_id=None)
            )
            await db.delete(art)
            cleaned_count += 1

        await db.commit()
        return cleaned_count

    @staticmethod
    async def process_pending_cleanups(
        db: AsyncSession,
        storage_dir: str,
        storage_provider: Optional[AudioStorageProvider] = None,
        *,
        batch_size: int = 100,
        max_attempts: int = 10,
    ) -> int:
        """
        Retry deletion for up to `batch_size` references in the pending cleanup queue
        below `max_attempts`. Preserves active referenced artifacts and clears queue rows
        only after confirmed deletion or absence.
        """
        limit = max(1, int(batch_size))
        attempt_cap = max(1, int(max_attempts))
        stmt = (
            select(PendingAudioCleanup)
            .where(PendingAudioCleanup.attempts < attempt_cap)
            .order_by(PendingAudioCleanup.created_at.asc())
            .limit(limit)
        )
        res = await db.execute(stmt)
        pending_items = res.scalars().all()

        if not pending_items:
            return 0

        provider = _resolve_storage_provider(storage_dir, storage_provider)
        resolved_count = 0
        for item in pending_items:
            # 1. Active artifact check (slash/case tolerant, plus canonical key fallback)
            ref_stmt = select(AudioArtifact).where(
                func.replace(func.lower(AudioArtifact.file_path), "/", "\\") ==
                func.replace(func.lower(item.file_path), "/", "\\")
            )
            try:
                ref_res = await db.execute(ref_stmt)
                artifact = ref_res.scalar_one_or_none()
                if artifact is None:
                    # Fallback check for mixed opaque/legacy references sharing the same object key
                    try:
                        pending_key = provider.key_from_db_reference(item.file_path)
                        key_suffix = f"%{pending_key}"
                        cand_res = await db.execute(
                            select(AudioArtifact).where(
                                func.replace(AudioArtifact.file_path, "\\", "/").ilike(key_suffix)
                            )
                        )
                        for cand in cand_res.scalars().all():
                            if provider.references_match(cand.file_path, item.file_path):
                                artifact = cand
                                break
                    except StorageAccessDeniedError:
                        artifact = None
            except Exception as query_err:
                logger.warning("Active artifact check failed for queue item %s: %s", item.id, query_err)
                continue

            if artifact:
                # Active artifact references this object! PRESERVE object, delete queue row
                await db.delete(item)
                resolved_count += 1
                continue

            # 2. Object is truly unreferenced: attempt provider-independent deletion
            deleted, still_exists = await _delete_storage_ref(
                item.file_path,
                storage_dir,
                storage_provider=provider,
            )
            if deleted or not still_exists:
                await db.delete(item)
                resolved_count += 1
            else:
                item.attempts += 1
                item.last_error = "Retry deletion failed: file still locked or inaccessible"
                if item.attempts >= attempt_cap:
                    log_audio_recovery_event(
                        severity="WARNING",
                        event="pending_cleanup_max_attempts_reached",
                        recovery_status="MAX_ATTEMPTS_REACHED",
                        target_path=item.file_path,
                        manual_recovery_required=True,
                    )

        await db.commit()
        return resolved_count
