"""
Revision 0008: Official Textbook Knowledge & Passage Retrieval Schema.

Additive-only, backward-compatible migration adding:
- `textbook_passages`

Preserves all Phase A–Z tables, curriculum documents, quizzes, and student progress.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncConnection

from backend.app.db.migrations.base import MigrationRevision
from backend.app.db.models.curriculum_registry import TextbookPassage


def _create_textbook_knowledge_tables_sync(sync_conn) -> None:
    TextbookPassage.__table__.create(sync_conn, checkfirst=True)


async def upgrade_0008(conn: AsyncConnection) -> None:
    """Create Phase AA textbook_passages table idempotently."""
    await conn.run_sync(_create_textbook_knowledge_tables_sync)


REVISION = MigrationRevision(
    revision_id="0008_textbook_knowledge_engine",
    down_revision="0007_question_intelligence",
    description="Add textbook_passages for structured curriculum-isolated passage retrieval",
    upgrade=upgrade_0008,
)
