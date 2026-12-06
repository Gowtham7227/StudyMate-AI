"""
Non-destructive schema drift detection and model-parity verification.

Compares live database tables, columns, primary keys, unique constraints, and
foreign keys against SQLAlchemy `Base.metadata` without dropping or modifying
existing data. Fails closed with actionable manual migration instructions when
an existing database cannot be safely upgraded automatically.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Set, Tuple

from sqlalchemy import inspect
from sqlalchemy.engine import Connection

from backend.app.db.migrations.base import SchemaDriftError
from backend.app.db.models import Base

# Additive columns explicitly known to be safely backfilled by rev_0002
UPGRADEABLE_MISSING_COLUMNS: Dict[str, Set[str]] = {
    "conversation_sessions": {
        "active_quiz_id",
        "active_question_id",
        "remediation_count",
        "remediation_topic_id",
    },
    "quizzes": {"session_id"},
    "topics": {
        "chapter_title_telugu",
        "concept_summary_json",
        "translation_source_id",
    },
    "learning_progress": {
        "retention_interval_days",
        "next_review_due_at",
        "successful_recalls",
        "last_reviewed_at",
    },
}

# Unique indexes/constraints explicitly added by rev_0002
UPGRADEABLE_UNIQUE_COLUMNS: Dict[str, Set[Tuple[str, ...]]] = {
    "student_answers": {("question_id", "student_id")},
}


def _collect_existing_unique_column_sets(insp, table_name: str) -> Set[Tuple[str, ...]]:
    unique_sets: Set[Tuple[str, ...]] = set()
    for uc in insp.get_unique_constraints(table_name):
        cols = tuple(uc.get("column_names") or ())
        if cols:
            unique_sets.add(tuple(sorted(cols)))
    for idx in insp.get_indexes(table_name):
        if idx.get("unique"):
            cols = tuple(idx.get("column_names") or ())
            if cols:
                unique_sets.add(tuple(sorted(cols)))
    # Primary keys also imply uniqueness
    pk = insp.get_pk_constraint(table_name) or {}
    pk_cols = tuple(pk.get("constrained_columns") or ())
    if pk_cols:
        unique_sets.add(tuple(sorted(pk_cols)))
    return unique_sets


def _collect_expected_unique_column_sets(table) -> Set[Tuple[str, ...]]:
    expected: Set[Tuple[str, ...]] = set()
    for col in table.columns:
        if col.unique:
            expected.add((col.name,))
    for constraint in table.constraints:
        if constraint.__class__.__name__ == "UniqueConstraint":
            cols = tuple(sorted(c.name for c in constraint.columns))
            if cols:
                expected.add(cols)
    return expected


def _collect_existing_fk_targets(insp, table_name: str) -> Set[Tuple[Tuple[str, ...], str]]:
    fks: Set[Tuple[Tuple[str, ...], str]] = set()
    for fk in insp.get_foreign_keys(table_name):
        cols = tuple(sorted(fk.get("constrained_columns") or ()))
        ref_table = fk.get("referred_table") or ""
        if cols and ref_table:
            fks.add((cols, ref_table))
    return fks


def _collect_expected_fk_targets(table) -> Set[Tuple[Tuple[str, ...], str]]:
    expected: Set[Tuple[Tuple[str, ...], str]] = set()
    for fkc in table.foreign_key_constraints:
        cols = tuple(sorted(c.name for c in fkc.columns))
        ref_table = fkc.referred_table.name
        if cols and ref_table:
            expected.add((cols, ref_table))
    return expected


def detect_schema_drift(
    sync_conn: Connection,
    *,
    allow_upgradeable_additive: bool = True,
) -> List[str]:
    """
    Inspect every table declared in `Base.metadata` that already exists in the
    target database and return human-readable drift descriptions.

    Never drops tables or alters data. Returns empty list if existing tables are
    compatible with the current models (accounting for rev_0002 when allowed).
    """
    insp = inspect(sync_conn)
    existing_tables = set(insp.get_table_names())
    drift_issues: List[str] = []

    for table in Base.metadata.sorted_tables:
        tname = table.name
        if tname not in existing_tables:
            continue

        actual_cols_info = insp.get_columns(tname)
        actual_cols = {c["name"]: c for c in actual_cols_info}
        expected_cols = {c.name: c for c in table.columns}

        upgradeable_cols = UPGRADEABLE_MISSING_COLUMNS.get(tname, set()) if allow_upgradeable_additive else set()

        # 1. Missing columns
        for col_name, col_obj in expected_cols.items():
            if col_name not in actual_cols:
                if col_name in upgradeable_cols:
                    continue
                drift_issues.append(
                    f"Table '{tname}' is missing column '{col_name}' (nullable={col_obj.nullable})."
                )
            else:
                # 2. Check non-nullable vs nullable discrepancy for critical required columns
                actual_nullable = bool(actual_cols[col_name].get("nullable", True))
                if (not col_obj.nullable) and actual_nullable:
                    drift_issues.append(
                        f"Table '{tname}.{col_name}' is NULLABLE in database but NOT NULL in model."
                    )

        # 3. Primary key parity
        actual_pk = tuple((insp.get_pk_constraint(tname) or {}).get("constrained_columns") or ())
        expected_pk = tuple(c.name for c in table.primary_key.columns)
        if expected_pk and actual_pk != expected_pk:
            drift_issues.append(
                f"Table '{tname}' primary key mismatch: expected {expected_pk}, found {actual_pk}."
            )

        # 4. Unique constraints / unique indexes parity
        actual_uniques = _collect_existing_unique_column_sets(insp, tname)
        expected_uniques = _collect_expected_unique_column_sets(table)
        upgradeable_uniques = (
            {tuple(sorted(cols)) for cols in UPGRADEABLE_UNIQUE_COLUMNS.get(tname, set())}
            if allow_upgradeable_additive
            else set()
        )
        for uq_cols in sorted(expected_uniques):
            if uq_cols not in actual_uniques and uq_cols not in upgradeable_uniques:
                drift_issues.append(
                    f"Table '{tname}' is missing expected UNIQUE constraint/index on columns {uq_cols}."
                )

        # 5. Foreign key constraints parity
        actual_fks = _collect_existing_fk_targets(insp, tname)
        expected_fks = _collect_expected_fk_targets(table)
        for fk_cols, ref_table in sorted(expected_fks):
            if (fk_cols, ref_table) not in actual_fks:
                drift_issues.append(
                    f"Table '{tname}' is missing expected FOREIGN KEY ({', '.join(fk_cols)}) -> '{ref_table}'."
                )

    return drift_issues


def verify_schema_parity(sync_conn: Connection, required_tables: Iterable[str] | None = None) -> None:
    """
    Post-migration parity verification: confirms all expected ORM tables and
    non-upgradeable + additive columns/constraints are present without drift.
    Raises SchemaDriftError with manual remediation guidance on mismatch.
    """
    insp = inspect(sync_conn)
    existing_tables = set(insp.get_table_names())
    expected_tables = set(required_tables or Base.metadata.tables.keys())
    missing_tables = sorted(expected_tables - existing_tables)
    issues = detect_schema_drift(sync_conn, allow_upgradeable_additive=False)

    if missing_tables or issues:
        details = []
        if missing_tables:
            details.append(f"Missing tables: {', '.join(missing_tables)}")
        details.extend(issues)
        raise SchemaDriftError(
            "Schema parity check failed after migration. Manual non-destructive DBA remediation required "
            "(backfill/add constraints manually; do NOT drop production tables): "
            + " | ".join(details)
        )
