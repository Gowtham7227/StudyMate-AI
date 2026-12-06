"""
Safe, Non-Destructive SQLite Historical Foreign-Key Drift Repair Utility.

Addresses the historical SQLite `ALTER TABLE ADD COLUMN` drift where:
- `topics.translation_source_id` lacks FOREIGN KEY -> `curriculum_sources(id) ON DELETE SET NULL`
- `quizzes.session_id` lacks FOREIGN KEY -> `conversation_sessions(id) ON DELETE SET NULL`

Safety Guarantees:
- Operates ONLY on an explicitly supplied SQLite file path and refuses
  protected live database paths (`backend/tutor_app.db` and caller-supplied protected paths).
- Inspects orphaned foreign-key values BEFORE modifying schema; fails closed if any exist.
- Disables and re-enables `PRAGMA foreign_keys` strictly OUTSIDE active transactions.
- Performs atomic SQLite table rebuilds inside `BEGIN IMMEDIATE ... COMMIT` with complete rollback
  on any failure, error, or mid-migration interruption.
- Preserves all existing rows, columns, CHECK constraints, UNIQUE constraints, and indexes.
- Validates `PRAGMA foreign_key_check` and `PRAGMA integrity_check` before commit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import re
import sqlite3
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple
import uuid

from backend.app.db.migrations.schema_audit import detect_schema_drift
from backend.app.db.session import DEFAULT_DB_PATH

logger = logging.getLogger("uvicorn.error")


class SchemaRepairError(RuntimeError):
    """Raised when SQLite schema drift repair cannot safely proceed."""
    pass


class OrphanedForeignKeyError(SchemaRepairError):
    """Raised when orphaned foreign-key references are present prior to rebuild."""
    pass


@dataclass(frozen=True)
class OrphanCheckIssue:
    table: str
    column: str
    parent_table: str
    orphan_count: int
    sample_values: Tuple[str, ...]


@dataclass(frozen=True)
class SQLiteDriftInspection:
    db_path: Path
    missing_topics_fk: bool
    missing_quizzes_fk: bool
    orphan_issues: Tuple[OrphanCheckIssue, ...]
    drift_messages: Tuple[str, ...]

    @property
    def needs_repair(self) -> bool:
        return self.missing_topics_fk or self.missing_quizzes_fk


@dataclass(frozen=True)
class SQLiteRepairResult:
    db_path: Path
    repaired_tables: Tuple[str, ...]
    pre_row_counts: Dict[str, int]
    post_row_counts: Dict[str, int]
    foreign_key_violations: int
    integrity_status: str
    preserved_indexes: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    preserved_triggers: Dict[str, Tuple[str, ...]] = field(default_factory=dict)


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _normalize_fs_variants(raw_path: Path | str) -> Tuple[str, Set[str]]:
    raw_str = os.fspath(raw_path)
    stripped = raw_str.strip()
    if not stripped:
        raise SchemaRepairError("SAFETY VIOLATION: Empty database path is not allowed.")
    if stripped.lower().startswith("file:"):
        raise SchemaRepairError(
            "SAFETY VIOLATION: Refusing SQLite URI paths; supply a direct isolated filesystem path instead."
        )
    expanded = os.path.expanduser(stripped)
    variants = {
        os.path.normcase(os.path.abspath(expanded)),
        os.path.normcase(os.path.realpath(expanded)),
    }
    return expanded, variants


def _check_protected_path(target: Path | str, protected_paths: Optional[Set[str | Path]]) -> None:
    target_expanded, target_variants = _normalize_fs_variants(target)

    protected_sources: List[Path | str] = [DEFAULT_DB_PATH]
    if protected_paths:
        protected_sources.extend(protected_paths)

    protected_expanded_candidates: List[str] = []
    protected_variants: Set[str] = set()

    for prot in protected_sources:
        raw_prot = os.fspath(prot).strip()
        if not raw_prot or raw_prot.lower().startswith("file:"):
            continue
        p_exp, p_vars = _normalize_fs_variants(raw_prot)
        protected_expanded_candidates.append(p_exp)
        protected_variants.update(p_vars)
        for suffix in ("-wal", "-shm", "-journal"):
            s_exp, s_vars = _normalize_fs_variants(f"{p_exp}{suffix}")
            protected_expanded_candidates.append(s_exp)
            protected_variants.update(s_vars)
            for base_var in list(p_vars):
                protected_variants.add(os.path.normcase(f"{base_var}{suffix}"))

    if target_variants & protected_variants:
        raise SchemaRepairError(
            "SAFETY VIOLATION: Refusing to execute schema repair against protected live database path. "
            "Supply an isolated backup or temporary database copy instead."
        )

    if os.path.exists(target_expanded):
        for prot_exp in protected_expanded_candidates:
            if os.path.exists(prot_exp):
                try:
                    if os.path.samefile(target_expanded, prot_exp):
                        raise SchemaRepairError(
                            "SAFETY VIOLATION: Refusing to execute schema repair against protected live database path. "
                            "Supply an isolated backup or temporary database copy instead."
                        )
                except OSError:
                    continue


def _has_fk(conn: sqlite3.Connection, table_name: str, from_col: str, ref_table: str) -> bool:
    rows = conn.execute(f"PRAGMA foreign_key_list({_quote_ident(table_name)});").fetchall()
    for row in rows:
        # PRAGMA foreign_key_list columns: (id, seq, table, from, to, on_update, on_delete, match)
        if row[2] == ref_table and row[3] == from_col:
            return True
    return False


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?;",
        (table_name,),
    ).fetchone()
    return row is not None


def _count_orphans(
    conn: sqlite3.Connection,
    table: str,
    col: str,
    parent_table: str,
    parent_col: str = "id",
) -> Optional[OrphanCheckIssue]:
    if not (_table_exists(conn, table) and _table_exists(conn, parent_table)):
        return None
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({_quote_ident(table)});").fetchall()}
    if col not in cols:
        return None

    t_q = _quote_ident(table)
    c_q = _quote_ident(col)
    p_q = _quote_ident(parent_table)
    pc_q = _quote_ident(parent_col)

    count_sql = (
        f"SELECT COUNT(*) FROM {t_q} "
        f"WHERE {c_q} IS NOT NULL AND NOT EXISTS ("
        f"SELECT 1 FROM {p_q} WHERE {p_q}.{pc_q} = {t_q}.{c_q});"
    )
    orphan_count = int(conn.execute(count_sql).fetchone()[0])
    if orphan_count <= 0:
        return None

    sample_sql = (
        f"SELECT DISTINCT CAST({c_q} AS TEXT) FROM {t_q} "
        f"WHERE {c_q} IS NOT NULL AND NOT EXISTS ("
        f"SELECT 1 FROM {p_q} WHERE {p_q}.{pc_q} = {t_q}.{c_q}) LIMIT 5;"
    )
    samples = tuple(str(r[0]) for r in conn.execute(sample_sql).fetchall())
    return OrphanCheckIssue(
        table=table,
        column=col,
        parent_table=parent_table,
        orphan_count=orphan_count,
        sample_values=samples,
    )


def inspect_sqlite_fk_drift(
    db_path: Path | str,
    *,
    protected_paths: Optional[Set[str | Path]] = None,
) -> SQLiteDriftInspection:
    """Inspect a SQLite database copy for missing topics/quizzes foreign keys and orphaned references."""
    _check_protected_path(db_path, protected_paths)
    target = Path(os.path.expanduser(os.fspath(db_path).strip()))
    if not target.is_file():
        raise FileNotFoundError(f"Target SQLite copy not found: '{target}'")

    conn = sqlite3.connect(str(target), timeout=30.0)
    try:
        conn.execute("PRAGMA query_only = ON;")
        missing_topics_fk = _table_exists(conn, "topics") and not _has_fk(
            conn, "topics", "translation_source_id", "curriculum_sources"
        )
        missing_quizzes_fk = _table_exists(conn, "quizzes") and not _has_fk(
            conn, "quizzes", "session_id", "conversation_sessions"
        )

        orphan_checks = [
            _count_orphans(conn, "topics", "translation_source_id", "curriculum_sources"),
            _count_orphans(conn, "topics", "source_id", "curriculum_sources"),
            _count_orphans(conn, "topics", "subject_id", "subjects"),
            _count_orphans(conn, "quizzes", "session_id", "conversation_sessions"),
            _count_orphans(conn, "quizzes", "student_id", "students"),
            _count_orphans(conn, "quizzes", "topic_id", "topics"),
        ]
        orphans = tuple(o for o in orphan_checks if o is not None)
    finally:
        conn.close()

    # Also collect full SQLAlchemy schema drift inspection messages
    from sqlalchemy import create_engine
    sync_eng = create_engine(f"sqlite:///{target}")
    try:
        with sync_eng.connect() as sc:
            drift = tuple(detect_schema_drift(sc, allow_upgradeable_additive=False))
    finally:
        sync_eng.dispose()

    return SQLiteDriftInspection(
        db_path=target.resolve(),
        missing_topics_fk=missing_topics_fk,
        missing_quizzes_fk=missing_quizzes_fk,
        orphan_issues=orphans,
        drift_messages=drift,
    )


def _rebuild_topics_table_ddl(table_name: str) -> str:
    t_q = _quote_ident(table_name)
    return f"""
    CREATE TABLE {t_q} (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        source_id VARCHAR(36) NOT NULL REFERENCES curriculum_sources (id) ON DELETE RESTRICT,
        translation_source_id VARCHAR(36) REFERENCES curriculum_sources (id) ON DELETE SET NULL,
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


def _rebuild_quizzes_table_ddl(table_name: str) -> str:
    t_q = _quote_ident(table_name)
    return f"""
    CREATE TABLE {t_q} (
        id VARCHAR(36) NOT NULL PRIMARY KEY,
        session_id VARCHAR(36) REFERENCES conversation_sessions (id) ON DELETE SET NULL,
        student_id VARCHAR(36) NOT NULL REFERENCES students (id) ON DELETE CASCADE,
        topic_id VARCHAR(36) NOT NULL REFERENCES topics (id) ON DELETE CASCADE,
        difficulty VARCHAR(20) NOT NULL CONSTRAINT chk_quiz_difficulty CHECK (difficulty IN ('easy', 'medium', 'challenging')),
        score_percentage FLOAT NOT NULL DEFAULT 0.0,
        status VARCHAR(20) NOT NULL DEFAULT 'in_progress' CONSTRAINT chk_quiz_status CHECK (status IN ('in_progress', 'completed', 'abandoned')),
        created_at DATETIME NOT NULL,
        CONSTRAINT uq_quiz_student UNIQUE (id, student_id)
    );
    """


def _rebuild_single_table(
    conn: sqlite3.Connection,
    table_name: str,
    ddl_builder,
    default_index_sqls: Sequence[str],
    pre_hook=None,
    trigger_hook=None,
) -> Tuple[int, Tuple[str, ...], Tuple[str, ...]]:
    """
    Atomically rebuild a single SQLite table inside an already-open transaction:
    - Fails closed on unsupported table options (`STRICT` / `WITHOUT ROWID`),
      generated/hidden columns, or unexpected missing/extra columns.
    - Captures existing explicit indexes (`sqlite_master` type='index', sql IS NOT NULL)
      and table-associated triggers (`sqlite_master` type='trigger', sql IS NOT NULL).
    - Creates staging temp table with full constraints & FKs.
    - Copies all rows preserving exact values and verifies row count parity.
    - Drops old table, renames staging table, restores indexes + model indexes,
      then recreates captured triggers verbatim ONLY after the rebuilt table is ready.
    - Verifies restored index and trigger names/definitions before returning.
    """
    orig_q = _quote_ident(table_name)
    temp_name = f"__repair_{table_name}_{uuid.uuid4().hex[:8]}"
    temp_q = _quote_ident(temp_name)

    table_sql_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?;",
        (table_name,),
    ).fetchone()
    if table_sql_row and table_sql_row[0]:
        tail_match = re.search(r"\)\s*([^)]*)$", table_sql_row[0], flags=re.IGNORECASE | re.DOTALL)
        if tail_match:
            tail_opts = tail_match.group(1)
            if re.search(r"\bSTRICT\b", tail_opts, flags=re.IGNORECASE) or re.search(
                r"\bWITHOUT\s+ROWID\b", tail_opts, flags=re.IGNORECASE
            ):
                raise SchemaRepairError(
                    f"Cannot safely rebuild '{table_name}': unsupported SQLite table options (STRICT / WITHOUT ROWID)."
                )

    orig_count = int(conn.execute(f"SELECT COUNT(*) FROM {orig_q};").fetchone()[0])

    xinfo_rows = conn.execute(f"PRAGMA table_xinfo({orig_q});").fetchall()
    if not xinfo_rows:
        raise SchemaRepairError(f"Cannot rebuild table '{table_name}': no columns found.")

    for col_row in xinfo_rows:
        # PRAGMA table_xinfo columns: (cid, name, type, notnull, dflt_value, pk, hidden)
        if col_row[6] != 0:
            raise SchemaRepairError(
                f"Cannot safely rebuild '{table_name}': unsupported generated or hidden column '{col_row[1]}'."
            )
    existing_cols = [r[1] for r in xinfo_rows]

    # Capture non-auto indexes and table-associated triggers before dropping original table
    existing_idx_rows = conn.execute(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type='index' AND tbl_name=? AND sql IS NOT NULL "
        "ORDER BY rowid;",
        (table_name,),
    ).fetchall()

    existing_trigger_rows = conn.execute(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type='trigger' AND tbl_name=? AND sql IS NOT NULL "
        "ORDER BY rowid;",
        (table_name,),
    ).fetchall()

    conn.execute(ddl_builder(temp_name))
    target_cols = {r[1] for r in conn.execute(f"PRAGMA table_info({temp_q});").fetchall()}

    missing_required = target_cols - set(existing_cols)
    if missing_required:
        raise SchemaRepairError(
            f"Cannot safely rebuild '{table_name}': source table is missing columns {sorted(missing_required)}."
        )
    extra_cols = set(existing_cols) - target_cols
    if extra_cols:
        raise SchemaRepairError(
            f"Cannot safely rebuild '{table_name}': source table has unexpected extra columns {sorted(extra_cols)}."
        )

    copy_cols_list = [c for c in existing_cols if c in target_cols]
    cols_csv = ", ".join(_quote_ident(c) for c in copy_cols_list)
    conn.execute(f"INSERT INTO {temp_q} ({cols_csv}) SELECT {cols_csv} FROM {orig_q};")

    if pre_hook is not None:
        pre_hook(table_name, temp_name)

    copied_count = int(conn.execute(f"SELECT COUNT(*) FROM {temp_q};").fetchone()[0])
    if copied_count != orig_count:
        raise SchemaRepairError(
            f"Row count mismatch while copying '{table_name}': expected {orig_count}, copied {copied_count}."
        )

    conn.execute(f"DROP TABLE {orig_q};")
    conn.execute(f"ALTER TABLE {temp_q} RENAME TO {orig_q};")

    # Recreate original custom/explicit indexes verbatim first, then ensure model indexes exist
    for _, idx_sql in existing_idx_rows:
        conn.execute(idx_sql)
    for idx_sql in default_index_sqls:
        conn.execute(idx_sql)

    restored_idx_map = dict(
        conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='index' AND tbl_name=? AND sql IS NOT NULL;",
            (table_name,),
        ).fetchall()
    )
    for idx_name, idx_sql in existing_idx_rows:
        if restored_idx_map.get(idx_name) != idx_sql:
            raise SchemaRepairError(
                f"Post-rebuild index verification failed on '{table_name}' for index '{idx_name}'."
            )

    # Restore table-associated triggers ONLY after the rebuilt table & indexes are ready
    for trig_name, trig_sql in existing_trigger_rows:
        try:
            conn.execute(trig_sql)
        except Exception as exc:
            raise SchemaRepairError(
                f"Failed to recreate trigger '{trig_name}' on table '{table_name}': {exc}"
            ) from exc
        if trigger_hook is not None:
            trigger_hook(table_name, trig_name)

    restored_trigger_rows = conn.execute(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type='trigger' AND tbl_name=? AND sql IS NOT NULL "
        "ORDER BY rowid;",
        (table_name,),
    ).fetchall()
    if [(r[0], r[1]) for r in restored_trigger_rows] != [(r[0], r[1]) for r in existing_trigger_rows]:
        raise SchemaRepairError(
            f"Post-rebuild trigger verification failed on '{table_name}': "
            f"expected {[r[0] for r in existing_trigger_rows]}, "
            f"got {[r[0] for r in restored_trigger_rows]}."
        )

    return (
        copied_count,
        tuple(r[0] for r in existing_idx_rows),
        tuple(r[0] for r in existing_trigger_rows),
    )


def repair_sqlite_fk_drift(
    db_path: Path | str,
    *,
    protected_paths: Optional[Set[str | Path]] = None,
    _test_fail_after_copy_hook=None,
    _test_fail_trigger_hook=None,
) -> SQLiteRepairResult:
    """
    Safely repair missing historical foreign-key constraints on `topics` and/or
    `quizzes` in an isolated SQLite database copy.

    - Refuses protected live database paths (`backend/tutor_app.db`).
    - Rejects corrupted source files or orphaned FK values before altering tables.
    - Toggles `PRAGMA foreign_keys` outside the active transaction.
    - Wraps rebuilds in `BEGIN IMMEDIATE ... COMMIT` and rolls back on any error.
    - Preserves rows, constraints, indexes, and table-associated triggers.
    - Verifies `PRAGMA foreign_key_check` and `PRAGMA integrity_check` after rebuild.
    """
    _check_protected_path(db_path, protected_paths)
    target = Path(os.path.expanduser(os.fspath(db_path).strip()))
    if not target.is_file():
        raise FileNotFoundError(f"SQLite copy not found: '{target}'")

    inspection = inspect_sqlite_fk_drift(db_path, protected_paths=protected_paths)
    if inspection.orphan_issues:
        details = "; ".join(
            f"{o.table}.{o.column} -> {o.parent_table}: {o.orphan_count} orphan(s) (samples={list(o.sample_values)})"
            for o in inspection.orphan_issues
        )
        raise OrphanedForeignKeyError(
            f"Cannot add foreign keys due to orphaned references: {details}. "
            "Clean up or nullify orphaned references before repairing schema."
        )

    # Use isolation_level=None (autocommit) so PRAGMA foreign_keys toggles run OUTSIDE transactions
    conn = sqlite3.connect(str(target), timeout=30.0, isolation_level=None)
    repaired: List[str] = []
    pre_counts: Dict[str, int] = {}
    post_counts: Dict[str, int] = {}
    preserved_indexes: Dict[str, Tuple[str, ...]] = {}
    preserved_triggers: Dict[str, Tuple[str, ...]] = {}

    try:
        integrity_pre = [r[0] for r in conn.execute("PRAGMA integrity_check;").fetchall()]
        if integrity_pre != ["ok"]:
            raise SchemaRepairError(f"Source copy failed pre-repair integrity_check: {integrity_pre}")

        for tbl in ("topics", "quizzes"):
            if _table_exists(conn, tbl):
                pre_counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {_quote_ident(tbl)};").fetchone()[0])

        if not inspection.needs_repair:
            conn.execute("PRAGMA foreign_keys = ON;")
            fk_issues = conn.execute("PRAGMA foreign_key_check;").fetchall()
            if fk_issues:
                raise SchemaRepairError(f"Existing foreign_key_check violations detected: {fk_issues}")
            return SQLiteRepairResult(
                db_path=target.resolve(),
                repaired_tables=(),
                pre_row_counts=pre_counts,
                post_row_counts=dict(pre_counts),
                foreign_key_violations=0,
                integrity_status="ok",
                preserved_indexes=preserved_indexes,
                preserved_triggers=preserved_triggers,
            )

        # PRAGMA foreign_keys MUST be changed outside an active transaction
        if conn.in_transaction:
            raise SchemaRepairError("Unexpected active transaction before disabling foreign_keys.")
        conn.execute("PRAGMA foreign_keys = OFF;")
        if conn.execute("PRAGMA foreign_keys;").fetchone()[0] != 0:
            raise SchemaRepairError("Failed to disable PRAGMA foreign_keys before rebuild.")

        conn.execute("BEGIN IMMEDIATE;")
        try:
            if inspection.missing_topics_fk:
                _, idx_names, trig_names = _rebuild_single_table(
                    conn,
                    "topics",
                    _rebuild_topics_table_ddl,
                    default_index_sqls=(
                        "CREATE INDEX IF NOT EXISTS idx_topics_subject_grade ON topics (subject_id, grade_or_year);",
                    ),
                    pre_hook=_test_fail_after_copy_hook,
                    trigger_hook=_test_fail_trigger_hook,
                )
                repaired.append("topics")
                preserved_indexes["topics"] = idx_names
                preserved_triggers["topics"] = trig_names

            if inspection.missing_quizzes_fk:
                _, idx_names, trig_names = _rebuild_single_table(
                    conn,
                    "quizzes",
                    _rebuild_quizzes_table_ddl,
                    default_index_sqls=(
                        "CREATE INDEX IF NOT EXISTS idx_quizzes_student ON quizzes (student_id);",
                        "CREATE INDEX IF NOT EXISTS idx_quizzes_session ON quizzes (session_id);",
                    ),
                    pre_hook=_test_fail_after_copy_hook,
                    trigger_hook=_test_fail_trigger_hook,
                )
                repaired.append("quizzes")
                preserved_indexes["quizzes"] = idx_names
                preserved_triggers["quizzes"] = trig_names

            fk_violations_in_tx = conn.execute("PRAGMA foreign_key_check;").fetchall()
            if fk_violations_in_tx:
                raise OrphanedForeignKeyError(
                    f"Post-rebuild PRAGMA foreign_key_check failed: {fk_violations_in_tx[:5]}"
                )

            integrity_in_tx = [r[0] for r in conn.execute("PRAGMA integrity_check;").fetchall()]
            if integrity_in_tx != ["ok"]:
                raise SchemaRepairError(f"Post-rebuild integrity_check failed: {integrity_in_tx}")

            for tbl in ("topics", "quizzes"):
                if _table_exists(conn, tbl):
                    post_counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {_quote_ident(tbl)};").fetchone()[0])
                    if post_counts[tbl] != pre_counts[tbl]:
                        raise SchemaRepairError(
                            f"Row count mismatch on '{tbl}' after rebuild: {pre_counts[tbl]} vs {post_counts[tbl]}"
                        )

            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            # Re-enable PRAGMA foreign_keys OUTSIDE transaction boundary
            if not conn.in_transaction:
                conn.execute("PRAGMA foreign_keys = ON;")

        # Final post-commit verification with foreign_keys=ON
        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        if fk_enabled != 1:
            raise SchemaRepairError("Failed to re-enable PRAGMA foreign_keys after repair.")
        post_fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if post_fk_violations:
            raise SchemaRepairError(f"Post-commit foreign_key_check violations: {post_fk_violations[:5]}")

        return SQLiteRepairResult(
            db_path=target.resolve(),
            repaired_tables=tuple(repaired),
            pre_row_counts=pre_counts,
            post_row_counts=post_counts,
            foreign_key_violations=0,
            integrity_status="ok",
            preserved_indexes=preserved_indexes,
            preserved_triggers=preserved_triggers,
        )
    finally:
        conn.close()
