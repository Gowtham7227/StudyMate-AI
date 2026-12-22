from sqlalchemy.ext.asyncio import AsyncConnection

from backend.app.db.migrations.base import MigrationRevision
from backend.app.db.models.learning_runtime import LearningEvent, LearningTask

REVISION_ID = "0003_autonomous_learning_runtime"
DOWN_REVISION = "0002_portable_indexes_and_triggers"
DESCRIPTION = "Add student-scoped learning_events and learning_tasks tables for Phase F runtime"


def _create_runtime_tables_sync(sync_conn) -> None:
    LearningEvent.__table__.create(sync_conn, checkfirst=True)
    LearningTask.__table__.create(sync_conn, checkfirst=True)


async def upgrade(conn: AsyncConnection) -> None:
    """Create persistent learning event & task lifecycle tables non-destructively."""
    await conn.run_sync(_create_runtime_tables_sync)


REVISION = MigrationRevision(
    revision_id=REVISION_ID,
    down_revision=DOWN_REVISION,
    description=DESCRIPTION,
    upgrade=upgrade,
)
