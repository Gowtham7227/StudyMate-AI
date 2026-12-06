"""
Safe SQLite Online Backup, Integrity Verification, and Non-Destructive Restore Utility.

Design guarantees:
- Uses SQLite's online backup API (`sqlite3.Connection.backup`), capturing WAL-mode
  committed transactions consistently without requiring offline file stops.
- Never modifies or checkpoints the live source database in place (`PRAGMA query_only = ON`).
- Never overwrites existing backup files or existing restore destinations.
- Rejects any restore attempt targeting the default live `backend/tutor_app.db`.
- Verifies `PRAGMA integrity_check` on backups before and after restore, and reconciles
  restored schema tables and row counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path
import sqlite3
import uuid
from typing import Dict, Optional, Set

from backend.app.db.session import DEFAULT_DB_PATH

logger = logging.getLogger("uvicorn.error")


class BackupRestoreError(RuntimeError):
    """Base error for backup, verification, or restore failures."""
    pass


class BackupError(BackupRestoreError):
    """Raised when backup creation or integrity verification fails."""
    pass


class RestoreError(BackupRestoreError):
    """Raised when restore preconditions, safety checks, or verification fail."""
    pass


@dataclass(frozen=True)
class BackupVerificationResult:
    file_path: Path
    integrity_status: str
    foreign_key_issues: int
    byte_size: int
    sha256: str
    table_row_counts: Dict[str, int]


@dataclass(frozen=True)
class BackupResult:
    source_path: Path
    backup_path: Path
    created_at_utc: str
    byte_size: int
    sha256: str
    integrity_status: str
    table_row_counts: Dict[str, int]


@dataclass(frozen=True)
class RestoreResult:
    backup_path: Path
    destination_path: Path
    integrity_status: str
    byte_size: int
    sha256: str
    table_row_counts: Dict[str, int]


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def generate_unique_backup_filename(source_path: Path, now_utc: Optional[datetime] = None) -> str:
    """Generate a unique UTC-timestamped SQLite backup filename."""
    ts = (now_utc or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%S%fZ")
    suffix = uuid.uuid4().hex[:8]
    stem = source_path.stem or "database"
    return f"{stem}_backup_{ts}_{suffix}.db"


def _quote_sqlite_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _inspect_sqlite_sync(conn: sqlite3.Connection) -> tuple[str, int, Dict[str, int]]:
    """
    Run PRAGMA integrity_check, PRAGMA foreign_key_check, and exact per-table row counts.
    """
    integrity_rows = conn.execute("PRAGMA integrity_check;").fetchall()
    integrity_vals = [str(row[0]) for row in integrity_rows]
    if integrity_vals != ["ok"]:
        raise BackupError(f"SQLite PRAGMA integrity_check failed: {'; '.join(integrity_vals)}")

    fk_rows = conn.execute("PRAGMA foreign_key_check;").fetchall()

    table_rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
    ).fetchall()
    counts: Dict[str, int] = {}
    for (table_name,) in table_rows:
        quoted = _quote_sqlite_ident(table_name)
        row_count = conn.execute(f"SELECT COUNT(*) FROM {quoted};").fetchone()[0]
        counts[table_name] = int(row_count)

    return "ok", len(fk_rows), counts


def verify_sqlite_integrity(db_path: Path | str) -> BackupVerificationResult:
    """
    Verify SQLite file existence, header validity, PRAGMA integrity_check == 'ok',
    and collect table row counts without mutating the file.
    """
    target = Path(db_path)
    if not target.is_file():
        raise FileNotFoundError(f"SQLite file does not exist: '{target}'")
    if target.stat().st_size < 100:
        raise BackupError(f"SQLite file is too small or truncated: '{target}'")

    with open(target, "rb") as fh:
        magic = fh.read(16)
    if magic != b"SQLite format 3\x00":
        raise BackupError(f"Invalid SQLite file header in '{target}'")

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(str(target), timeout=30.0)
        conn.execute("PRAGMA query_only = ON;")
        status_str, fk_issues, counts = _inspect_sqlite_sync(conn)
    except sqlite3.DatabaseError as exc:
        raise BackupError(f"Corrupt SQLite database '{target}': {type(exc).__name__}") from exc
    finally:
        if conn is not None:
            conn.close()

    return BackupVerificationResult(
        file_path=target.resolve(),
        integrity_status=status_str,
        foreign_key_issues=fk_issues,
        byte_size=target.stat().st_size,
        sha256=compute_file_sha256(target),
        table_row_counts=counts,
    )


def create_sqlite_backup(
    source_db_path: Path | str,
    backup_dir: Optional[Path | str] = None,
    *,
    backup_path: Optional[Path | str] = None,
) -> BackupResult:
    """
    Create a consistent, timestamped SQLite snapshot using SQLite's online backup API.

    - Reads cleanly from WAL-mode databases without modifying the source DB (`query_only=ON`).
    - Never overwrites an existing backup file.
    - Writes to an exclusive staging file and verifies `PRAGMA integrity_check` before
      publishing to the final backup path; cleans up staging files on any failure/interruption.
    """
    src = Path(source_db_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source SQLite database not found: '{src}'")

    if backup_path is not None:
        dest = Path(backup_path)
        dest_parent = dest.parent
    else:
        dest_parent = Path(backup_dir) if backup_dir is not None else src.parent / "backups"
        dest = dest_parent / generate_unique_backup_filename(src)

    dest_parent.mkdir(parents=True, exist_ok=True)

    if os.path.realpath(dest) == os.path.realpath(src):
        raise BackupError("Backup path cannot be identical to source database path.")
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing backup file: '{dest}'")

    staging = dest_parent / f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp"
    # Reserve exclusive staging file upfront so no collision is possible
    with open(staging, "xb"):
        pass

    src_conn: Optional[sqlite3.Connection] = None
    dst_conn: Optional[sqlite3.Connection] = None
    try:
        src_conn = sqlite3.connect(str(src), timeout=30.0)
        src_conn.execute("PRAGMA query_only = ON;")

        dst_conn = sqlite3.connect(str(staging), timeout=30.0)
        src_conn.backup(dst_conn)
        dst_conn.commit()
        dst_conn.close()
        dst_conn = None

        src_conn.close()
        src_conn = None

        verification = verify_sqlite_integrity(staging)

        if dest.exists():
            raise FileExistsError(f"Refusing to overwrite existing backup file: '{dest}'")
        os.replace(staging, dest)

        created_ts = datetime.now(timezone.utc).isoformat()
        logger.info(
            "Created verified SQLite backup '%s' (%d bytes, tables=%d)",
            dest.name,
            verification.byte_size,
            len(verification.table_row_counts),
        )
        return BackupResult(
            source_path=src.resolve(),
            backup_path=dest.resolve(),
            created_at_utc=created_ts,
            byte_size=verification.byte_size,
            sha256=verification.sha256,
            integrity_status=verification.integrity_status,
            table_row_counts=verification.table_row_counts,
        )
    except Exception:
        if dst_conn is not None:
            try:
                dst_conn.close()
            except Exception:
                pass
        if src_conn is not None:
            try:
                src_conn.close()
            except Exception:
                pass
        if staging.exists():
            try:
                os.unlink(staging)
            except OSError:
                pass
        raise


def restore_sqlite_backup(
    backup_path: Path | str,
    destination_path: Path | str,
    *,
    protected_paths: Optional[Set[str]] = None,
) -> RestoreResult:
    """
    Restore a verified SQLite backup ONLY into a separate, non-existent destination path.

    Safety checks:
    - Refuses to restore over default `backend/tutor_app.db` or any caller-specified protected path.
    - Refuses to overwrite an existing file at `destination_path`.
    - Validates `PRAGMA integrity_check` on `backup_path` BEFORE writing destination.
    - Validates restored schema tables and exact per-table row counts against the backup.
    """
    bkp = Path(backup_path)
    dest = Path(destination_path)

    if not bkp.is_file():
        raise FileNotFoundError(f"Backup file not found: '{bkp}'")

    protected_real = {os.path.realpath(DEFAULT_DB_PATH)}
    if protected_paths:
        for p in protected_paths:
            protected_real.add(os.path.realpath(p))

    dest_real = os.path.realpath(dest)
    bkp_real = os.path.realpath(bkp)

    if dest_real in protected_real:
        raise RestoreError(
            "SAFETY VIOLATION: Refusing destructive restore onto protected live database path. "
            "Specify a separate isolated recovery destination path."
        )
    if dest_real == bkp_real:
        raise RestoreError("Destination path cannot match the backup file path.")
    if dest.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing destination file: '{dest}'. Choose a new destination."
        )

    # Verify backup integrity before creating/writing anything
    bkp_ver = verify_sqlite_integrity(bkp)

    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / f".{dest.name}.{uuid.uuid4().hex[:8]}.restore.tmp"
    with open(staging, "xb"):
        pass

    bkp_conn: Optional[sqlite3.Connection] = None
    dst_conn: Optional[sqlite3.Connection] = None
    try:
        bkp_conn = sqlite3.connect(str(bkp), timeout=30.0)
        bkp_conn.execute("PRAGMA query_only = ON;")

        dst_conn = sqlite3.connect(str(staging), timeout=30.0)
        bkp_conn.backup(dst_conn)
        dst_conn.commit()
        dst_conn.close()
        dst_conn = None

        bkp_conn.close()
        bkp_conn = None

        restored_ver = verify_sqlite_integrity(staging)
        if restored_ver.table_row_counts != bkp_ver.table_row_counts:
            raise RestoreError(
                "Restored table/row-count mismatch against backup! Aborting restore."
            )

        if dest.exists():
            raise FileExistsError(f"Refusing to overwrite existing destination file: '{dest}'")
        os.replace(staging, dest)

        return RestoreResult(
            backup_path=bkp.resolve(),
            destination_path=dest.resolve(),
            integrity_status=restored_ver.integrity_status,
            byte_size=restored_ver.byte_size,
            sha256=restored_ver.sha256,
            table_row_counts=restored_ver.table_row_counts,
        )
    except Exception:
        if dst_conn is not None:
            try:
                dst_conn.close()
            except Exception:
                pass
        if bkp_conn is not None:
            try:
                bkp_conn.close()
            except Exception:
                pass
        if staging.exists():
            try:
                os.unlink(staging)
            except OSError:
                pass
        raise
