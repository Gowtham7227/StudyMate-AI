"""
Revision 0007: Curriculum-Grounded Assessment Blueprints & Question Provenance Schema.

Additive-only, backward-compatible migration adding:
- `assessment_blueprints`
- `question_provenance_records`

Preserves all Phase A–Q tables, quizzes, student answers, and learning progress.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncConnection

from backend.app.db.migrations.base import MigrationRevision
from backend.app.db.models.question_intelligence import (
    AssessmentBlueprint,
    QuestionProvenanceRecord,
)


def _create_question_intelligence_tables_sync(sync_conn) -> None:
    AssessmentBlueprint.__table__.create(sync_conn, checkfirst=True)
    QuestionProvenanceRecord.__table__.create(sync_conn, checkfirst=True)


async def upgrade_0007(conn: AsyncConnection) -> None:
    """Create Phase R blueprint and provenance tables idempotently."""
    await conn.run_sync(_create_question_intelligence_tables_sync)


REVISION = MigrationRevision(
    revision_id="0007_question_intelligence",
    down_revision="0006_curriculum_ingestion",
    description="Add assessment_blueprints and question_provenance_records for curriculum-grounded QA",
    upgrade=upgrade_0007,
)
