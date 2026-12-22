"""
Revision 0004: Persistent Personal AI Teacher Memory & Strategy Effectiveness Schema.

Additive-only, backward-compatible migration adding `student_learning_memories`
with strict student foreign-key cascade, unique deduplication keys, expiry
indexes, and CHECK constraints matching ORM definitions.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncConnection

from backend.app.db.migrations.base import MigrationRevision
from backend.app.db.models.personal_memory import StudentLearningMemory


def _create_personal_memory_table_sync(sync_conn) -> None:
    StudentLearningMemory.__table__.create(sync_conn, checkfirst=True)


async def upgrade_0004(conn: AsyncConnection) -> None:
    """Create `student_learning_memories` idempotently without altering existing tables."""
    await conn.run_sync(_create_personal_memory_table_sync)


REVISION = MigrationRevision(
    revision_id="0004_personal_teacher_memory",
    down_revision="0003_autonomous_learning_runtime",
    description="Add student_learning_memories for personal AI teacher continuity and strategy effectiveness",
    upgrade=upgrade_0004,
)
