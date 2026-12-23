"""
Revision 0005: Multi-Board Versioned Curriculum Intelligence Schema.

Additive-only, backward-compatible migration adding:
- `curriculum_documents`
- `curriculum_entries`
- `student_curriculum_profiles`

Preserves all existing tables, constraints, and historical student progress records.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncConnection

from backend.app.db.migrations.base import MigrationRevision
from backend.app.db.models.curriculum_registry import (
    CurriculumDocument,
    CurriculumEntry,
    StudentCurriculumProfile,
)


def _create_curriculum_registry_tables_sync(sync_conn) -> None:
    CurriculumDocument.__table__.create(sync_conn, checkfirst=True)
    CurriculumEntry.__table__.create(sync_conn, checkfirst=True)
    StudentCurriculumProfile.__table__.create(sync_conn, checkfirst=True)


async def upgrade_0005(conn: AsyncConnection) -> None:
    """Create Phase P curriculum intelligence tables idempotently."""
    await conn.run_sync(_create_curriculum_registry_tables_sync)


REVISION = MigrationRevision(
    revision_id="0005_curriculum_intelligence",
    down_revision="0004_personal_teacher_memory",
    description="Add versioned multi-board curriculum_documents, curriculum_entries, and student_curriculum_profiles",
    upgrade=upgrade_0005,
)
