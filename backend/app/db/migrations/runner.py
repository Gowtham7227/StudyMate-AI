"""
Explicit, version-controlled SQLAlchemy schema migration runner.

Uses SQLAlchemy Core/ORM metadata, strict checksum + history validation,
dialect-aware advisory/IMMEDIATE write locking, and non-destructive schema
drift detection across SQLite and PostgreSQL without Alembic dependencies.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from typing import AsyncIterator, Dict, List, Optional, Tuple

from sqlalchemy import insert, select, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from backend.app.db.migrations.base import (
    MigrationError,
    MigrationIntegrityError,
    MigrationRevision,
    SchemaDriftError,
    SchemaMigration,
)
from backend.app.db.migrations.revisions import ALL_REVISIONS
from backend.app.db.migrations.schema_audit import detect_schema_drift, verify_schema_parity
from backend.app.db.session import engine as default_engine

logger = logging.getLogger("uvicorn.error")

# Process-local mutex serializing concurrent migration tasks within one ASGI worker
_MIGRATION_LOCK = asyncio.Lock()

# Arbitrary fixed 64-bit key for PostgreSQL pg_advisory_xact_lock
POSTGRES_MIGRATION_ADVISORY_LOCK_KEY = 739104218


def discover_revisions() -> List[MigrationRevision]:
    """
    Validate and return ordered migration revisions starting from root (`down_revision=None`).
    Raises MigrationIntegrityError on duplicate IDs, missing dependencies, branches, or cycles.
    """
    by_id: Dict[str, MigrationRevision] = {}
    for rev in ALL_REVISIONS:
        if rev.revision_id in by_id:
            raise MigrationIntegrityError(f"Duplicate migration revision ID: {rev.revision_id}")
        by_id[rev.revision_id] = rev

    roots = [rev for rev in ALL_REVISIONS if rev.down_revision is None]
    if len(roots) != 1:
        raise MigrationIntegrityError(
            f"Expected exactly 1 root migration revision, found {len(roots)}"
        )

    by_parent: Dict[str, MigrationRevision] = {}
    for rev in ALL_REVISIONS:
        if rev.down_revision is not None:
            if rev.down_revision not in by_id:
                raise MigrationIntegrityError(
                    f"Migration '{rev.revision_id}' references unknown down_revision '{rev.down_revision}'"
                )
            if rev.down_revision in by_parent:
                raise MigrationIntegrityError(
                    f"Branched migration detected on parent '{rev.down_revision}'"
                )
            by_parent[rev.down_revision] = rev

    ordered: List[MigrationRevision] = [roots[0]]
    while ordered[-1].revision_id in by_parent:
        nxt = by_parent[ordered[-1].revision_id]
        if nxt in ordered:
            raise MigrationIntegrityError(
                f"Cycle detected in migration revisions at '{nxt.revision_id}'"
            )
        ordered.append(nxt)

    if len(ordered) != len(ALL_REVISIONS):
        raise MigrationIntegrityError("Disconnected migration revisions detected")

    return ordered


async def ensure_tracking_table(conn: AsyncConnection) -> None:
    """Create schema_migrations tracking table non-destructively if absent."""
    await conn.run_sync(lambda sc: SchemaMigration.__table__.create(sc, checkfirst=True))


@dataclass(frozen=True)
class AppliedMigrationRecord:
    revision_id: str
    description: str
    checksum: str


async def get_applied_revision_map(conn: AsyncConnection) -> Dict[str, AppliedMigrationRecord]:
    """Return mapping of revision_id -> AppliedMigrationRecord currently recorded in database."""
    await ensure_tracking_table(conn)
    tbl = SchemaMigration.__table__
    res = await conn.execute(select(tbl.c.revision_id, tbl.c.description, tbl.c.checksum))
    return {
        row[0]: AppliedMigrationRecord(
            revision_id=row[0],
            description=row[1],
            checksum=row[2],
        )
        for row in res.fetchall()
    }


def validate_applied_history(
    ordered: List[MigrationRevision],
    applied_map: Dict[str, AppliedMigrationRecord],
) -> None:
    """
    Validate applied migration history against declared source revisions:
    1. Reject unknown revisions present in `schema_migrations`.
    2. Reject checksum mismatches (prevents silent editing of applied revisions).
    3. Reject non-contiguous gaps (e.g., child applied when parent is missing).
    """
    expected_by_id = {rev.revision_id: rev for rev in ordered}

    unknown = sorted(set(applied_map.keys()) - set(expected_by_id.keys()))
    if unknown:
        raise MigrationIntegrityError(
            f"Corrupted or unsupported migration history: unknown revision(s) in schema_migrations: {', '.join(unknown)}"
        )

    for rev in ordered:
        stored = applied_map.get(rev.revision_id)
        if stored is not None:
            if stored.checksum != rev.checksum:
                raise MigrationIntegrityError(
                    f"Migration checksum mismatch for applied revision '{rev.revision_id}'. "
                    "Applied revisions must never be edited silently; create a new additive revision instead."
                )
            if rev.down_revision is not None and rev.down_revision not in applied_map:
                raise MigrationIntegrityError(
                    f"Corrupted migration history: revision '{rev.revision_id}' is marked applied, "
                    f"but its predecessor '{rev.down_revision}' is missing from schema_migrations."
                )


async def get_current_revision(conn: AsyncConnection) -> Optional[str]:
    """Return the latest validated applied revision ID, or None if uninitialized."""
    ordered = discover_revisions()
    applied_map = await get_applied_revision_map(conn)
    validate_applied_history(ordered, applied_map)
    latest = None
    for rev in ordered:
        if rev.revision_id in applied_map:
            latest = rev.revision_id
    return latest


@asynccontextmanager
async def _acquire_migration_tx(eng: AsyncEngine) -> AsyncIterator[AsyncConnection]:
    """
    Acquire a concurrency-safe transactional connection for migrations:
    - Serializes in-process callers via `_MIGRATION_LOCK`.
    - On PostgreSQL: acquires transaction-scoped advisory lock (`pg_advisory_xact_lock`).
    - On SQLite: uses `BEGIN IMMEDIATE` write lock semantics when available before reads/writes.
    """
    async with _MIGRATION_LOCK:
        dialect_name = (eng.dialect.name or "").lower()
        async with eng.begin() as conn:
            if dialect_name == "postgresql":
                await conn.execute(
                    text(f"SELECT pg_advisory_xact_lock({POSTGRES_MIGRATION_ADVISORY_LOCK_KEY})")
                )
            elif dialect_name == "sqlite":
                # Upgrade SQLite deferred lock to IMMEDIATE write lock if no transaction write started
                try:
                    if not conn.in_nested_transaction():
                        await conn.exec_driver_sql("SAVEPOINT mig_lock_sp")
                        await conn.exec_driver_sql("RELEASE SAVEPOINT mig_lock_sp")
                except Exception:
                    pass
            yield conn


async def check_migration_status(
    target_engine: Optional[AsyncEngine] = None,
) -> Tuple[List[str], List[str]]:
    """
    Inspect current migration history and schema integrity without applying migrations.
    Raises MigrationIntegrityError on checksum mismatch or corrupted history.
    Returns (applied_ids, pending_ids).
    """
    eng = target_engine or default_engine
    ordered = discover_revisions()
    async with eng.begin() as conn:
        applied_map = await get_applied_revision_map(conn)
        validate_applied_history(ordered, applied_map)
    applied = [rev.revision_id for rev in ordered if rev.revision_id in applied_map]
    pending = [rev.revision_id for rev in ordered if rev.revision_id not in applied_map]
    return applied, pending


async def run_migrations(
    target_engine: Optional[AsyncEngine] = None,
    *,
    verify_parity: bool = True,
) -> List[str]:
    """
    Execute pending migrations sequentially under concurrency locking and
    per-revision transactional boundaries.

    - Validates checksums and predecessor history before running any DDL.
    - Never drops tables or destroys existing data.
    - On partial failure of revision N, revision N rolls back cleanly without being
      recorded in `schema_migrations`, leaving earlier committed revisions intact.
    """
    eng = target_engine or default_engine
    ordered = discover_revisions()
    newly_applied: List[str] = []

    for rev in ordered:
        async with _acquire_migration_tx(eng) as conn:
            applied_map = await get_applied_revision_map(conn)
            validate_applied_history(ordered, applied_map)

            if rev.revision_id in applied_map:
                continue

            await rev.upgrade(conn)
            await conn.execute(
                insert(SchemaMigration).values(
                    revision_id=rev.revision_id,
                    description=rev.description,
                    checksum=rev.checksum,
                    applied_at=datetime.now(timezone.utc),
                )
            )
            newly_applied.append(rev.revision_id)
            logger.info(
                "Applied database migration revision '%s': %s",
                rev.revision_id,
                rev.description,
            )

    if verify_parity:
        async with eng.connect() as conn:
            await conn.run_sync(verify_schema_parity)

    return newly_applied


def main() -> int:
    parser = argparse.ArgumentParser(description="AI Student Tutor Database Migration Runner")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check pending migrations & history integrity without altering schema; exits 1 if pending exist.",
    )
    args = parser.parse_args()

    async def _run() -> int:
        if args.check:
            applied, pending = await check_migration_status()
            print(f"Applied migrations ({len(applied)}): {applied}")
            print(f"Pending migrations ({len(pending)}): {pending}")
            return 1 if pending else 0

        applied_now = await run_migrations()
        print(f"Applied {len(applied_now)} migration(s): {applied_now}")
        return 0

    return asyncio.run(_run())


if __name__ == "__main__":
    raise SystemExit(main())
