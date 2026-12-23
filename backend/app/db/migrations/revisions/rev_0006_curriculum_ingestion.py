"""
Revision 0006: Official Curriculum Ingestion, Verification Ledger & Version Diff Schema.

Additive-only, backward-compatible migration adding:
- `curriculum_ingestion_records`
- `curriculum_version_diffs`

Preserves all Phase A–P tables and student progress/curriculum history.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncConnection

from backend.app.db.migrations.base import MigrationRevision
from backend.app.db.models.curriculum_registry import (
    CurriculumIngestionRecord,
    CurriculumVersionDiff,
)


def _create_ingestion_tables_sync(sync_conn) -> None:
    CurriculumIngestionRecord.__table__.create(sync_conn, checkfirst=True)
    CurriculumVersionDiff.__table__.create(sync_conn, checkfirst=True)


async def upgrade_0006(conn: AsyncConnection) -> None:
    """Create Phase Q ingestion and diff ledger tables idempotently."""
    await conn.run_sync(_create_ingestion_tables_sync)


REVISION = MigrationRevision(
    revision_id="0006_curriculum_ingestion",
    down_revision="0005_curriculum_intelligence",
    description="Add curriculum_ingestion_records and curriculum_version_diffs for auditable official ingestion",
    upgrade=upgrade_0006,
)
