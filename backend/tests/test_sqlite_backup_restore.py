"""
Phase 6.5B Step 3: SQLite Online Backup, Verification & Isolated Restore Tests.

All tests operate strictly on temporary disposable `tmp_path` SQLite databases
and NEVER modify or restore onto `backend/tutor_app.db`.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, text

from backend.app.db.backup import (
    BackupError,
    RestoreError,
    compute_file_sha256,
    create_sqlite_backup,
    restore_sqlite_backup,
    verify_sqlite_integrity,
)
from backend.app.db.models import Base
from backend.app.db.session import DEFAULT_DB_PATH
from backend.scripts.backup_restore_sqlite import main as backup_cli_main


def _create_seeded_temp_db(db_path: Path) -> Path:
    """Create a disposable SQLite WAL database populated with realistic multi-table rows."""
    eng = create_engine(f"sqlite:///{db_path}")
    with eng.begin() as conn:
        conn.execute(text("PRAGMA journal_mode=WAL;"))
        conn.execute(text("PRAGMA foreign_keys=ON;"))
        Base.metadata.create_all(conn)

        now = datetime.now(timezone.utc).isoformat()
        exp = (datetime.now(timezone.utc) + timedelta(days=7)).isoformat()
        conn.execute(
            text(
                "INSERT INTO students (id, nickname, education_level, grade_or_year, preferred_language, "
                "recovery_code_hash, parent_acknowledged, created_at, updated_at) "
                "VALUES ('stu_bkp_1', 'Ananya', 'school', 9, 'te-IN', 'argon2id$hash1', 1, :now, :now)"
            ),
            {"now": now},
        )
        conn.execute(
            text(
                "INSERT INTO curriculum_sources (id, board_or_state, academic_year, textbook_title, textbook_edition, publication_source, document_ref) "
                "VALUES ('src_1', 'SCERT', '2025', 'Physics 9', '1st', 'SCERT', 'REF-9')"
            )
        )
        conn.execute(
            text("INSERT INTO subjects (id, name, education_level) VALUES ('sub_1', 'Physics', 'school')")
        )
        conn.execute(
            text(
                "INSERT INTO topics (id, source_id, subject_id, grade_or_year, chapter_number, chapter_title, learning_objectives_json) "
                "VALUES ('top_1', 'src_1', 'sub_1', 9, 2, 'Laws of Motion', '[\"Understand inertia\"]')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO audio_artifacts (id, student_id, file_path, mime_type, byte_size, created_at, expires_at) "
                "VALUES ('aud_1', 'stu_bkp_1', '/tmp/bkp_sample.wav', 'audio/wav', 2048, :now, :exp)"
            ),
            {"now": now, "exp": exp},
        )
    eng.dispose()
    return db_path


def test_backup_creation_captures_wal_and_verifies_integrity(tmp_path):
    src_db = _create_seeded_temp_db(tmp_path / "source.db")
    backup_dir = tmp_path / "backups"

    # Keep an active WAL connection open adding a committed frame not yet checkpointed
    wal_conn = sqlite3.connect(str(src_db))
    wal_conn.execute("PRAGMA journal_mode=WAL;")
    now = datetime.now(timezone.utc).isoformat()
    wal_conn.execute(
        "INSERT INTO students (id, nickname, education_level, grade_or_year, preferred_language, "
        "recovery_code_hash, parent_acknowledged, created_at, updated_at) "
        "VALUES ('stu_wal_2', 'Vikram', 'school', 10, 'en-IN', 'hash2', 1, ?, ?)",
        (now, now),
    )
    wal_conn.commit()

    src_hash_before = compute_file_sha256(src_db)
    bkp_res = create_sqlite_backup(src_db, backup_dir=backup_dir)
    # Source main DB file was neither mutated nor checkpointed by create_sqlite_backup itself
    assert compute_file_sha256(src_db) == src_hash_before
    wal_conn.close()

    assert bkp_res.backup_path.is_file()
    assert bkp_res.backup_path.parent == backup_dir.resolve()
    assert bkp_res.backup_path.name.startswith("source_backup_")
    assert bkp_res.integrity_status == "ok"
    assert bkp_res.table_row_counts["students"] == 2
    assert bkp_res.table_row_counts["topics"] == 1
    assert bkp_res.table_row_counts["audio_artifacts"] == 1
    assert len(bkp_res.sha256) == 64

    # Verify independent verification matches
    ver = verify_sqlite_integrity(bkp_res.backup_path)
    assert ver.integrity_status == "ok"
    assert ver.foreign_key_issues == 0
    assert ver.sha256 == bkp_res.sha256
    assert ver.table_row_counts["students"] == 2


def test_restore_into_separate_destination_preserves_original_and_validates_data(tmp_path):
    src_db = _create_seeded_temp_db(tmp_path / "orig.db")
    src_hash = compute_file_sha256(src_db)

    bkp_res = create_sqlite_backup(src_db, backup_dir=tmp_path / "bkp")
    restore_dest = tmp_path / "recovery" / "restored_copy.db"

    res = restore_sqlite_backup(bkp_res.backup_path, restore_dest)
    assert res.destination_path == restore_dest.resolve()
    assert res.integrity_status == "ok"
    assert res.table_row_counts == bkp_res.table_row_counts

    # Confirm actual rows in restored DB match
    rconn = sqlite3.connect(str(restore_dest))
    nickname = rconn.execute("SELECT nickname FROM students WHERE id = 'stu_bkp_1'").fetchone()[0]
    rconn.close()
    assert nickname == "Ananya"

    # Original source DB completely unchanged
    assert compute_file_sha256(src_db) == src_hash


def test_restore_blocks_live_default_db_and_existing_destinations(tmp_path):
    src_db = _create_seeded_temp_db(tmp_path / "orig2.db")
    bkp_res = create_sqlite_backup(src_db, backup_dir=tmp_path / "bkp2")

    # 1. Attempting to overwrite protected backend/tutor_app.db MUST raise RestoreError
    with pytest.raises(RestoreError, match="SAFETY VIOLATION"):
        restore_sqlite_backup(bkp_res.backup_path, DEFAULT_DB_PATH)

    # 2. Attempting to overwrite custom protected path raises RestoreError
    custom_live = tmp_path / "live_prod.db"
    with pytest.raises(RestoreError, match="SAFETY VIOLATION"):
        restore_sqlite_backup(bkp_res.backup_path, custom_live, protected_paths={str(custom_live)})

    # 3. Attempting to overwrite an existing destination file raises FileExistsError cleanly
    existing_dest = tmp_path / "already_exists.db"
    existing_dest.write_bytes(b"existing-content")
    with pytest.raises(FileExistsError):
        restore_sqlite_backup(bkp_res.backup_path, existing_dest)
    assert existing_dest.read_bytes() == b"existing-content"


def test_corrupt_and_missing_backups_rejected(tmp_path):
    dest = tmp_path / "should_not_exist.db"

    # 1. Missing backup file
    with pytest.raises(FileNotFoundError):
        restore_sqlite_backup(tmp_path / "missing_backup.db", dest)
    assert not dest.exists()

    # 2. Truncated / non-SQLite header file
    bad_header = tmp_path / "corrupt_header.db"
    bad_header.write_bytes(b"NOT_A_VALID_SQLITE_FILE_" * 10)
    with pytest.raises(BackupError, match="Invalid SQLite file header"):
        restore_sqlite_backup(bad_header, dest)
    assert not dest.exists()

    # 3. Valid SQLite header with corrupted page payload -> fails PRAGMA integrity_check
    src_db = _create_seeded_temp_db(tmp_path / "valid_for_corrupt.db")
    bkp_res = create_sqlite_backup(src_db, backup_dir=tmp_path / "bkp_c")
    corrupt_bytes = bytearray(bkp_res.backup_path.read_bytes())
    # Corrupt B-tree / page data beyond header offset 100
    for idx in range(200, min(len(corrupt_bytes), 4096)):
        corrupt_bytes[idx] ^= 0xFF
    bkp_res.backup_path.write_bytes(bytes(corrupt_bytes))

    with pytest.raises(BackupError):
        restore_sqlite_backup(bkp_res.backup_path, dest)
    assert not dest.exists()

    # 4. Missing source DB
    with pytest.raises(FileNotFoundError):
        create_sqlite_backup(tmp_path / "no_such_source.db", backup_dir=tmp_path / "bkp_missing")


def test_existing_backup_preserved_without_overwrite(tmp_path):
    src_db = _create_seeded_temp_db(tmp_path / "src_pres.db")
    explicit_backup = tmp_path / "backups" / "fixed_snapshot.db"

    first = create_sqlite_backup(src_db, backup_path=explicit_backup)
    hash_before = compute_file_sha256(explicit_backup)

    with pytest.raises(FileExistsError):
        create_sqlite_backup(src_db, backup_path=explicit_backup)

    assert compute_file_sha256(explicit_backup) == hash_before
    assert explicit_backup.stat().st_size == first.byte_size


def test_interrupted_backup_cleans_up_staging_files_and_leaves_no_partial_backup(tmp_path):
    src_db = _create_seeded_temp_db(tmp_path / "src_interrupt.db")
    bkp_dir = tmp_path / "bkp_interrupt"
    explicit_backup = bkp_dir / "interrupted_snapshot.db"

    with patch("backend.app.db.backup.verify_sqlite_integrity", side_effect=RuntimeError("Simulated interruption")):
        with pytest.raises(RuntimeError, match="Simulated interruption"):
            create_sqlite_backup(src_db, backup_path=explicit_backup)

    assert not explicit_backup.exists()
    leftover_files = list(bkp_dir.glob("*")) if bkp_dir.exists() else []
    assert leftover_files == []


def test_sqlite_backup_verify_restore_cli_roundtrip(tmp_path, capsys):
    src_db = _create_seeded_temp_db(tmp_path / "cli_src.db")
    bkp_dir = tmp_path / "cli_bkps"
    restore_dest = tmp_path / "cli_restored" / "restored.db"

    assert backup_cli_main(["backup", "--source", str(src_db), "--backup-dir", str(bkp_dir)]) == 0
    created_bkps = list(bkp_dir.glob("cli_src_backup_*.db"))
    assert len(created_bkps) == 1

    assert backup_cli_main(["verify", "--backup", str(created_bkps[0])]) == 0
    assert backup_cli_main(["restore", "--backup", str(created_bkps[0]), "--dest", str(restore_dest)]) == 0
    assert restore_dest.is_file()
