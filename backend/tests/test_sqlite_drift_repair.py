"""
Phase 6.5B Step 4: Safe SQLite Historical Foreign-Key Drift Repair Tests.

Tests exclusively on disposable `tmp_path` SQLite copies; never touches `backend/tutor_app.db`.
Covers all 7 required scenarios:
1. Correct schema (no-op + idempotent migration run).
2. Missing `topics.translation_source_id` foreign key.
3. Missing `quizzes.session_id` foreign key.
4. Both foreign keys missing simultaneously.
5. Orphaned foreign-key values rejected cleanly before rebuild.
6. Interrupted migration / repair rollback (zero partial state, zero stamped revisions).
7. Duplicate migration execution after repair.
Plus protected live path refusal and child-row / index / constraint preservation.
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.ext.asyncio import create_async_engine

from backend.app.db.migrations import (
    SchemaDriftError,
    check_migration_status,
    run_migrations,
)
from backend.app.db.migrations.schema_audit import verify_schema_parity
from backend.app.db.models import Base
from backend.app.db.session import DEFAULT_DB_PATH
from backend.app.db.sqlite_drift_repair import (
    OrphanedForeignKeyError,
    SchemaRepairError,
    inspect_sqlite_fk_drift,
    repair_sqlite_fk_drift,
)
from backend.scripts.repair_sqlite_fk_drift import main as repair_cli_main


def _build_disposable_db(
    db_path: Path,
    *,
    drop_topics_fk: bool = False,
    drop_quizzes_fk: bool = False,
    orphan_topic_ref: bool = False,
    orphan_quiz_ref: bool = False,
) -> Path:
    """Create an isolated temporary SQLite database with optional simulated FK drift & orphans."""
    eng = create_engine(f"sqlite:///{db_path}")
    with eng.begin() as conn:
        Base.metadata.create_all(conn)
    eng.dispose()

    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        now = datetime.now(timezone.utc).isoformat()
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.execute("BEGIN;")

        if drop_topics_fk:
            conn.execute(
                """
                CREATE TABLE __legacy_topics (
                    id VARCHAR(36) NOT NULL PRIMARY KEY,
                    source_id VARCHAR(36) NOT NULL REFERENCES curriculum_sources (id) ON DELETE RESTRICT,
                    translation_source_id VARCHAR(36),
                    subject_id VARCHAR(36) NOT NULL REFERENCES subjects (id) ON DELETE CASCADE,
                    grade_or_year INTEGER NOT NULL,
                    chapter_number INTEGER NOT NULL,
                    chapter_title VARCHAR(150) NOT NULL,
                    chapter_title_telugu VARCHAR(150),
                    section_name VARCHAR(150),
                    verified_formulas_json TEXT,
                    learning_objectives_json TEXT NOT NULL,
                    concept_summary_json TEXT
                );
                """
            )
            conn.execute("DROP TABLE topics;")
            conn.execute("ALTER TABLE __legacy_topics RENAME TO topics;")
            conn.execute("CREATE INDEX idx_topics_subject_grade ON topics (subject_id, grade_or_year);")

        if drop_quizzes_fk:
            conn.execute(
                """
                CREATE TABLE __legacy_quizzes (
                    id VARCHAR(36) NOT NULL PRIMARY KEY,
                    session_id VARCHAR(36),
                    student_id VARCHAR(36) NOT NULL REFERENCES students (id) ON DELETE CASCADE,
                    topic_id VARCHAR(36) NOT NULL REFERENCES topics (id) ON DELETE CASCADE,
                    difficulty VARCHAR(20) NOT NULL CONSTRAINT chk_quiz_difficulty CHECK (difficulty IN ('easy', 'medium', 'challenging')),
                    score_percentage FLOAT NOT NULL,
                    status VARCHAR(20) NOT NULL CONSTRAINT chk_quiz_status CHECK (status IN ('in_progress', 'completed', 'abandoned')),
                    created_at DATETIME NOT NULL,
                    CONSTRAINT uq_quiz_student UNIQUE (id, student_id)
                );
                """
            )
            conn.execute("DROP TABLE quizzes;")
            conn.execute("ALTER TABLE __legacy_quizzes RENAME TO quizzes;")
            conn.execute("CREATE INDEX idx_quizzes_student ON quizzes (student_id);")
            conn.execute("CREATE INDEX idx_quizzes_session ON quizzes (session_id);")

        # Seed consistent baseline data across parents and children
        conn.execute(
            "INSERT INTO students (id, nickname, education_level, grade_or_year, preferred_language, recovery_code_hash, parent_acknowledged, created_at, updated_at) "
            "VALUES ('stu_1', 'Arjun', 'school', 9, 'te-IN', 'h1', 1, ?, ?)",
            (now, now),
        )
        conn.execute(
            "INSERT INTO curriculum_sources (id, board_or_state, academic_year, textbook_title, textbook_edition, publication_source, document_ref) "
            "VALUES ('src_en', 'NCERT', '2024', 'Science 9', '1st', 'NCERT', 'REF1'), "
            "('src_te', 'SCERT', '2024', 'Science 9 TE', '1st', 'SCERT', 'REF2')"
        )
        conn.execute("INSERT INTO subjects (id, name, education_level) VALUES ('sub_sci', 'Science', 'school')")
        conn.execute(
            "INSERT INTO conversation_sessions (id, student_id, active_subject, active_topic, remediation_count, is_paused, started_at) "
            "VALUES ('sess_1', 'stu_1', 'Science', 'Motion', 0, 0, ?)",
            (now,),
        )

        t_trans_ref = "missing_source_999" if orphan_topic_ref else "src_te"
        conn.execute(
            "INSERT INTO topics (id, source_id, translation_source_id, subject_id, grade_or_year, chapter_number, chapter_title, learning_objectives_json) "
            "VALUES ('top_1', 'src_en', ?, 'sub_sci', 9, 1, 'Motion', '[\"Learn kinematics\"]')",
            (t_trans_ref,),
        )
        conn.execute(
            "INSERT INTO topic_aliases (id, topic_id, language, alias_text, alias_type, normalized_text, created_at) "
            "VALUES ('al_1', 'top_1', 'te-IN', 'చలనం', 'title', 'చలనం', ?)",
            (now,),
        )

        q_sess_ref = "missing_sess_999" if orphan_quiz_ref else "sess_1"
        conn.execute(
            "INSERT INTO quizzes (id, session_id, student_id, topic_id, difficulty, score_percentage, status, created_at) "
            "VALUES ('quiz_1', ?, 'stu_1', 'top_1', 'medium', 75.0, 'completed', ?)",
            (q_sess_ref, now),
        )
        conn.execute(
            "INSERT INTO quiz_questions (id, quiz_id, student_id, question_text, expected_answer, hint, difficulty) "
            "VALUES ('qq_1', 'quiz_1', 'stu_1', 'Define speed?', 'Distance/Time', 'd/t', 'easy')"
        )
        conn.execute("COMMIT;")
        conn.execute("PRAGMA foreign_keys = ON;")
    finally:
        conn.close()

    return db_path


def _snapshot_rows(db_path: Path) -> dict[str, list[tuple]]:
    conn = sqlite3.connect(str(db_path))
    try:
        out = {}
        for tbl in ("students", "curriculum_sources", "subjects", "conversation_sessions", "topics", "topic_aliases", "quizzes", "quiz_questions"):
            out[tbl] = conn.execute(f"SELECT * FROM {tbl} ORDER BY id;").fetchall()
        return out
    finally:
        conn.close()


# ============================================================================
# Scenarios 1-4: Correct Schema, Missing One FK, Missing Both FKs
# ============================================================================


@pytest.mark.asyncio
async def test_correct_schema_is_noop_and_passes_migrations(tmp_path):
    db_file = _build_disposable_db(tmp_path / "clean.db")
    before = _snapshot_rows(db_file)

    insp = inspect_sqlite_fk_drift(db_file)
    assert insp.needs_repair is False
    assert insp.missing_topics_fk is False
    assert insp.missing_quizzes_fk is False

    res = repair_sqlite_fk_drift(db_file)
    assert res.repaired_tables == ()
    assert res.foreign_key_violations == 0
    assert res.integrity_status == "ok"

    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})
    applied = await run_migrations(target_engine=eng)
    assert applied == [
        "0001_initial_schema",
        "0002_portable_indexes_and_triggers",
        "0003_autonomous_learning_runtime",
        "0004_personal_teacher_memory",
        "0005_curriculum_intelligence",
        "0006_curriculum_ingestion",
        "0007_question_intelligence",
        "0008_textbook_knowledge_engine",
    ]
    await eng.dispose()

    assert _snapshot_rows(db_file) == before


@pytest.mark.parametrize(
    ("drop_topics", "drop_quizzes", "expected_repaired"),
    [
        (True, False, ("topics",)),
        (False, True, ("quizzes",)),
        (True, True, ("topics", "quizzes")),
    ],
)
@pytest.mark.asyncio
async def test_missing_fk_drift_repaired_preserving_data_constraints_and_indexes(
    tmp_path, drop_topics, drop_quizzes, expected_repaired
):
    db_file = _build_disposable_db(
        tmp_path / f"drift_{drop_topics}_{drop_quizzes}.db",
        drop_topics_fk=drop_topics,
        drop_quizzes_fk=drop_quizzes,
    )
    before_rows = _snapshot_rows(db_file)

    # Prior to repair, run_migrations MUST fail closed with SchemaDriftError and zero history stamped
    eng_pre = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})
    with pytest.raises(SchemaDriftError):
        await run_migrations(target_engine=eng_pre)
    applied_pre, _ = await check_migration_status(target_engine=eng_pre)
    assert applied_pre == []
    await eng_pre.dispose()

    # Run safe table-rebuild repair
    res = repair_sqlite_fk_drift(db_file)
    assert res.repaired_tables == expected_repaired
    assert res.foreign_key_violations == 0
    assert res.integrity_status == "ok"
    assert res.pre_row_counts == res.post_row_counts

    # Verify exact row equality across parent and child tables
    assert _snapshot_rows(db_file) == before_rows

    # Verify FKs, UNIQUE constraints, CHECK constraints, and indexes preserved
    sync_eng = create_engine(f"sqlite:///{db_file}")
    with sync_eng.connect() as sc:
        verify_schema_parity(sc)
        insp = inspect(sc)
        topic_idx = {i["name"] for i in insp.get_indexes("topics")}
        quiz_idx = {i["name"] for i in insp.get_indexes("quizzes")}
        assert "idx_topics_subject_grade" in topic_idx
        assert "idx_quizzes_student" in quiz_idx
        assert "idx_quizzes_session" in quiz_idx
    sync_eng.dispose()

    # Now run_migrations succeeds cleanly and stamps revisions
    eng_post = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})
    applied = await run_migrations(target_engine=eng_post)
    assert applied == [
        "0001_initial_schema",
        "0002_portable_indexes_and_triggers",
        "0003_autonomous_learning_runtime",
        "0004_personal_teacher_memory",
        "0005_curriculum_intelligence",
        "0006_curriculum_ingestion",
        "0007_question_intelligence",
        "0008_textbook_knowledge_engine",
    ]
    await eng_post.dispose()


# ============================================================================
# Scenarios 5-7: Orphaned Refs, Interrupted Migration & Duplicate Execution
# ============================================================================


@pytest.mark.asyncio
async def test_orphaned_fk_values_fail_closed_before_modifying_tables(tmp_path):
    db_file = _build_disposable_db(
        tmp_path / "orphan_drift.db",
        drop_topics_fk=True,
        drop_quizzes_fk=True,
        orphan_topic_ref=True,
        orphan_quiz_ref=True,
    )
    before_rows = _snapshot_rows(db_file)

    with pytest.raises(OrphanedForeignKeyError) as exc_info:
        repair_sqlite_fk_drift(db_file)

    msg = str(exc_info.value)
    assert "topics.translation_source_id" in msg
    assert "quizzes.session_id" in msg
    assert "missing_source_999" in msg
    assert "missing_sess_999" in msg

    # Verify data completely preserved and schema untouched
    assert _snapshot_rows(db_file) == before_rows

    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})
    applied, _ = await check_migration_status(target_engine=eng)
    assert applied == []
    await eng.dispose()


@pytest.mark.asyncio
async def test_interrupted_repair_rolls_back_completely_and_leaves_no_history(tmp_path):
    db_file = _build_disposable_db(
        tmp_path / "interrupted.db",
        drop_topics_fk=True,
        drop_quizzes_fk=True,
    )
    before_rows = _snapshot_rows(db_file)

    def _boom(table_name: str, temp_name: str) -> None:
        if table_name == "quizzes":
            raise RuntimeError("Simulated power/process interruption mid-rebuild")

    with pytest.raises(RuntimeError, match="Simulated power/process interruption"):
        repair_sqlite_fk_drift(db_file, _test_fail_after_copy_hook=_boom)

    # Confirm complete transaction rollback: BOTH tables remain in pre-repair state, no temp tables left
    conn = sqlite3.connect(str(db_file))
    temp_tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '__repair_%';"
    ).fetchall()
    fk_flag = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
    conn.close()
    assert temp_tables == []
    assert _snapshot_rows(db_file) == before_rows
    assert inspect_sqlite_fk_drift(db_file).missing_topics_fk is True

    # Confirm no migrations stamped
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})
    applied, _ = await check_migration_status(target_engine=eng)
    assert applied == []
    await eng.dispose()


@pytest.mark.asyncio
async def test_duplicate_repair_and_duplicate_migration_execution_are_idempotent(tmp_path):
    db_file = _build_disposable_db(
        tmp_path / "duplicate.db",
        drop_topics_fk=True,
        drop_quizzes_fk=True,
    )

    first = repair_sqlite_fk_drift(db_file)
    assert first.repaired_tables == ("topics", "quizzes")

    second = repair_sqlite_fk_drift(db_file)
    assert second.repaired_tables == ()
    assert second.post_row_counts == first.post_row_counts

    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})
    run1 = await run_migrations(target_engine=eng)
    run2 = await run_migrations(target_engine=eng)
    assert run1 == [
        "0001_initial_schema",
        "0002_portable_indexes_and_triggers",
        "0003_autonomous_learning_runtime",
        "0004_personal_teacher_memory",
        "0005_curriculum_intelligence",
        "0006_curriculum_ingestion",
        "0007_question_intelligence",
        "0008_textbook_knowledge_engine",
    ]
    assert run2 == []
    await eng.dispose()


def test_repair_refuses_protected_live_database_and_cli_works_on_copy(tmp_path):
    with pytest.raises(SchemaRepairError, match="SAFETY VIOLATION"):
        inspect_sqlite_fk_drift(DEFAULT_DB_PATH)

    with pytest.raises(SchemaRepairError, match="SAFETY VIOLATION"):
        repair_sqlite_fk_drift(DEFAULT_DB_PATH)

    copy_db = _build_disposable_db(
        tmp_path / "cli_copy.db",
        drop_topics_fk=True,
        drop_quizzes_fk=True,
    )
    assert repair_cli_main(["inspect", "--db", str(copy_db)]) == 0
    assert repair_cli_main(["repair", "--db", str(copy_db)]) == 0
    assert inspect_sqlite_fk_drift(copy_db).needs_repair is False


def test_triggers_indexes_and_constraints_survive_repair_with_identical_behavior(tmp_path):
    db_file = _build_disposable_db(
        tmp_path / "triggers_and_indexes.db",
        drop_topics_fk=True,
        drop_quizzes_fk=True,
    )

    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute(
            "CREATE TABLE trigger_audit_log (id INTEGER PRIMARY KEY AUTOINCREMENT, evt TEXT NOT NULL);"
        )
        conn.execute(
            "CREATE UNIQUE INDEX idx_topics_custom_chapter ON topics (subject_id, grade_or_year, chapter_number);"
        )
        conn.execute(
            "CREATE INDEX idx_quizzes_completed ON quizzes (status) WHERE status = 'completed';"
        )
        conn.execute(
            """
            CREATE TRIGGER trg_topics_after_insert AFTER INSERT ON topics
            BEGIN
                INSERT INTO trigger_audit_log (evt) VALUES ('topic_ins:' || NEW.id);
            END;
            """
        )
        conn.execute(
            """
            CREATE TRIGGER trg_topics_after_update AFTER UPDATE OF chapter_title ON topics
            BEGIN
                INSERT INTO trigger_audit_log (evt) VALUES ('topic_upd:' || OLD.chapter_title || '->' || NEW.chapter_title);
            END;
            """
        )
        conn.execute(
            """
            CREATE TRIGGER trg_quizzes_after_insert AFTER INSERT ON quizzes
            BEGIN
                INSERT INTO trigger_audit_log (evt) VALUES ('quiz_ins:' || NEW.id);
            END;
            """
        )
        conn.execute(
            """
            CREATE TRIGGER trg_quizzes_after_update AFTER UPDATE OF status ON quizzes
            BEGIN
                INSERT INTO trigger_audit_log (evt) VALUES ('quiz_upd:' || OLD.status || '->' || NEW.status);
            END;
            """
        )
        conn.commit()

        pre_triggers = {
            r[0]: r[1]
            for r in conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='trigger' AND tbl_name IN ('topics', 'quizzes');"
            ).fetchall()
        }
        pre_custom_idx = {
            r[0]: r[1]
            for r in conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='index' AND tbl_name IN ('topics', 'quizzes') AND sql IS NOT NULL;"
            ).fetchall()
        }
    finally:
        conn.close()

    res = repair_sqlite_fk_drift(db_file)
    assert res.repaired_tables == ("topics", "quizzes")
    assert res.integrity_status == "ok"
    assert res.foreign_key_violations == 0
    assert set(res.preserved_triggers["topics"]) == {"trg_topics_after_insert", "trg_topics_after_update"}
    assert set(res.preserved_triggers["quizzes"]) == {"trg_quizzes_after_insert", "trg_quizzes_after_update"}
    assert "idx_topics_custom_chapter" in res.preserved_indexes["topics"]
    assert "idx_quizzes_completed" in res.preserved_indexes["quizzes"]

    # Idempotency: second pass is a clean no-op
    res2 = repair_sqlite_fk_drift(db_file)
    assert res2.repaired_tables == ()

    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        assert [r[0] for r in conn.execute("PRAGMA integrity_check;").fetchall()] == ["ok"]
        assert conn.execute("PRAGMA foreign_key_check;").fetchall() == []

        post_triggers = {
            r[0]: r[1]
            for r in conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='trigger' AND tbl_name IN ('topics', 'quizzes');"
            ).fetchall()
        }
        assert post_triggers == pre_triggers

        post_idx = {
            r[0]: r[1]
            for r in conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='index' AND tbl_name IN ('topics', 'quizzes') AND sql IS NOT NULL;"
            ).fetchall()
        }
        for idx_name, idx_sql in pre_custom_idx.items():
            assert post_idx.get(idx_name) == idx_sql
        assert {"idx_topics_subject_grade", "idx_quizzes_student", "idx_quizzes_session"}.issubset(post_idx.keys())

        # Verify restored triggers fire identically on post-repair INSERT and UPDATE
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO topics (
                id, source_id, translation_source_id, subject_id, grade_or_year,
                chapter_number, chapter_title, learning_objectives_json
            ) VALUES ('topic-2', 'src_en', 'src_te', 'sub_sci', 6, 2, 'Fractions', '[]');
            """
        )
        conn.execute("UPDATE topics SET chapter_title = 'Advanced Fractions' WHERE id = 'topic-2';")
        conn.execute(
            """
            INSERT INTO quizzes (
                id, session_id, student_id, topic_id, difficulty, score_percentage, status, created_at
            ) VALUES ('quiz-2', 'sess_1', 'stu_1', 'topic-2', 'medium', 50.0, 'in_progress', ?);
            """,
            (now,),
        )
        conn.execute("UPDATE quizzes SET status = 'completed' WHERE id = 'quiz-2';")
        conn.commit()

        events = [r[0] for r in conn.execute("SELECT evt FROM trigger_audit_log ORDER BY id;").fetchall()]
        assert events == [
            "topic_ins:topic-2",
            "topic_upd:Fractions->Advanced Fractions",
            "quiz_ins:quiz-2",
            "quiz_upd:in_progress->completed",
        ]

        # CHECK constraint enforcement remains intact after repair
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO quizzes (
                    id, session_id, student_id, topic_id, difficulty, score_percentage, status, created_at
                ) VALUES ('quiz-bad', 'sess_1', 'stu_1', 'topic-2', 'invalid_diff', 0.0, 'in_progress', ?);
                """,
                (now,),
            )
    finally:
        conn.close()


def test_trigger_recreation_failure_rolls_back_entire_repair(tmp_path):
    db_file = _build_disposable_db(
        tmp_path / "trigger_rollback.db",
        drop_topics_fk=True,
        drop_quizzes_fk=True,
    )

    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute(
            "CREATE TABLE trigger_audit_log (id INTEGER PRIMARY KEY AUTOINCREMENT, evt TEXT NOT NULL);"
        )
        conn.execute(
            """
            CREATE TRIGGER trg_topics_keep AFTER INSERT ON topics
            BEGIN
                INSERT INTO trigger_audit_log (evt) VALUES ('topic:' || NEW.id);
            END;
            """
        )
        conn.execute(
            """
            CREATE TRIGGER trg_quizzes_keep AFTER INSERT ON quizzes
            BEGIN
                INSERT INTO trigger_audit_log (evt) VALUES ('quiz:' || NEW.id);
            END;
            """
        )
        conn.commit()
        pre_schema = conn.execute(
            "SELECT type, name, sql FROM sqlite_master WHERE tbl_name IN ('topics', 'quizzes') ORDER BY type, name;"
        ).fetchall()
    finally:
        conn.close()

    def _fail_on_quizzes_trigger(table_name: str, trig_name: str) -> None:
        if table_name == "quizzes" and trig_name == "trg_quizzes_keep":
            raise RuntimeError("simulated trigger restoration failure")

    with pytest.raises(RuntimeError, match="simulated trigger restoration failure"):
        repair_sqlite_fk_drift(db_file, _test_fail_trigger_hook=_fail_on_quizzes_trigger)

    # Verify complete rollback across both tables & triggers
    insp = inspect_sqlite_fk_drift(db_file)
    assert insp.missing_topics_fk is True
    assert insp.missing_quizzes_fk is True

    conn = sqlite3.connect(str(db_file))
    try:
        assert [r[0] for r in conn.execute("PRAGMA integrity_check;").fetchall()] == ["ok"]
        post_schema = conn.execute(
            "SELECT type, name, sql FROM sqlite_master WHERE tbl_name IN ('topics', 'quizzes') ORDER BY type, name;"
        ).fetchall()
        assert post_schema == pre_schema
        assert conn.execute("SELECT COUNT(*) FROM topics;").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM quizzes;").fetchone()[0] == 1
    finally:
        conn.close()


def test_protected_path_validation_rejects_equivalent_and_uri_forms(tmp_path, monkeypatch):
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    prot_db = _build_disposable_db(
        sub_dir / "LiveGuard.db",
        drop_topics_fk=True,
        drop_quizzes_fk=True,
    )
    wal_file = Path(f"{prot_db}-wal")
    shm_file = Path(f"{prot_db}-shm")
    wal_file.write_bytes(b"")
    shm_file.write_bytes(b"")

    hardlink_alias = tmp_path / "hardlink_guard.db"
    os.link(prot_db, hardlink_alias)

    protected = {str(prot_db)}

    # Relative & traversal forms
    monkeypatch.chdir(tmp_path)
    candidates = [
        "sub/LiveGuard.db",
        "./sub/../sub/LiveGuard.db",
        str(prot_db).replace("\\", "/"),
        f"file:{prot_db}?mode=rw",
        f"FILE:///{str(prot_db).replace(os.sep, '/')}",
        str(wal_file),
        str(shm_file),
        str(hardlink_alias),
        "   ",
    ]
    if os.name == "nt":
        candidates.append(str(sub_dir / "liveguard.DB"))

    for bad_target in candidates:
        with pytest.raises(SchemaRepairError, match="SAFETY VIOLATION"):
            inspect_sqlite_fk_drift(bad_target, protected_paths=protected)
        with pytest.raises(SchemaRepairError, match="SAFETY VIOLATION"):
            repair_sqlite_fk_drift(bad_target, protected_paths=protected)

    # Also verify relative / URI / companion variants targeting DEFAULT_DB_PATH fail before opening SQLite
    default_db = Path(DEFAULT_DB_PATH)
    live_root = default_db.parent.parent
    monkeypatch.chdir(live_root)
    rel_live = os.path.join(".", default_db.parent.name, "..", default_db.parent.name, default_db.name)
    for live_alias in (
        rel_live,
        str(default_db).replace("\\", "/"),
        f"{default_db}-wal",
        f"{default_db}-shm",
        f"file:{default_db}",
    ):
        with pytest.raises(SchemaRepairError, match="SAFETY VIOLATION"):
            repair_sqlite_fk_drift(live_alias)


def test_unsupported_generated_column_extra_column_and_table_options_fail_closed(tmp_path):
    # 1. Unexpected extra column should fail closed instead of silently dropping data
    extra_db = _build_disposable_db(tmp_path / "extra_col.db", drop_topics_fk=True)
    conn = sqlite3.connect(str(extra_db))
    conn.execute("ALTER TABLE topics ADD COLUMN custom_note TEXT;")
    conn.commit()
    conn.close()

    with pytest.raises(SchemaRepairError, match="unexpected extra columns"):
        repair_sqlite_fk_drift(extra_db)

    # 2. WITHOUT ROWID table option should fail closed
    without_rowid_db = _build_disposable_db(tmp_path / "without_rowid.db", drop_topics_fk=True)
    conn = sqlite3.connect(str(without_rowid_db), isolation_level=None)
    try:
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.execute("BEGIN;")
        conn.execute(
            """
            CREATE TABLE __wo_topics (
                id VARCHAR(36) NOT NULL PRIMARY KEY,
                source_id VARCHAR(36) NOT NULL,
                translation_source_id VARCHAR(36),
                subject_id VARCHAR(36) NOT NULL,
                grade_or_year INTEGER NOT NULL,
                chapter_number INTEGER NOT NULL,
                chapter_title VARCHAR(150) NOT NULL,
                chapter_title_telugu VARCHAR(150),
                section_name VARCHAR(150),
                verified_formulas_json TEXT,
                learning_objectives_json TEXT NOT NULL,
                concept_summary_json TEXT
            ) WITHOUT ROWID;
            """
        )
        conn.execute("INSERT INTO __wo_topics SELECT * FROM topics;")
        conn.execute("DROP TABLE topics;")
        conn.execute("ALTER TABLE __wo_topics RENAME TO topics;")
        conn.execute("COMMIT;")
    finally:
        conn.close()

    with pytest.raises(SchemaRepairError, match="unsupported SQLite table options"):
        repair_sqlite_fk_drift(without_rowid_db)

    # 3. Generated columns fail closed (SQLite >= 3.31.0)
    if sqlite3.sqlite_version_info >= (3, 31, 0):
        gen_db = _build_disposable_db(tmp_path / "generated_col.db", drop_topics_fk=True)
        conn = sqlite3.connect(str(gen_db), isolation_level=None)
        try:
            conn.execute("PRAGMA foreign_keys = OFF;")
            conn.execute("BEGIN;")
            conn.execute(
                """
                CREATE TABLE __gen_topics (
                    id VARCHAR(36) NOT NULL PRIMARY KEY,
                    source_id VARCHAR(36) NOT NULL,
                    translation_source_id VARCHAR(36),
                    subject_id VARCHAR(36) NOT NULL,
                    grade_or_year INTEGER NOT NULL,
                    chapter_number INTEGER NOT NULL,
                    chapter_title VARCHAR(150) NOT NULL,
                    chapter_title_telugu VARCHAR(150),
                    section_name VARCHAR(150),
                    verified_formulas_json TEXT,
                    learning_objectives_json TEXT NOT NULL,
                    concept_summary_json TEXT,
                    title_len INTEGER GENERATED ALWAYS AS (length(chapter_title)) VIRTUAL
                );
                """
            )
            conn.execute(
                """
                INSERT INTO __gen_topics (
                    id, source_id, translation_source_id, subject_id, grade_or_year,
                    chapter_number, chapter_title, chapter_title_telugu, section_name,
                    verified_formulas_json, learning_objectives_json, concept_summary_json
                ) SELECT
                    id, source_id, translation_source_id, subject_id, grade_or_year,
                    chapter_number, chapter_title, chapter_title_telugu, section_name,
                    verified_formulas_json, learning_objectives_json, concept_summary_json
                FROM topics;
                """
            )
            conn.execute("DROP TABLE topics;")
            conn.execute("ALTER TABLE __gen_topics RENAME TO topics;")
            conn.execute("COMMIT;")
        finally:
            conn.close()

        with pytest.raises(SchemaRepairError, match="unsupported generated or hidden column"):
            repair_sqlite_fk_drift(gen_db)
