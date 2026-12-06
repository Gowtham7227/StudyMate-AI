from sqlalchemy.ext.asyncio import AsyncConnection

from backend.app.db.migrations.base import MigrationRevision

REVISION_ID = "0002_portable_indexes_and_triggers"
DOWN_REVISION = "0001_initial_schema"
DESCRIPTION = "Apply dialect-portable additive columns, indexes, and audio cleanup triggers"


async def upgrade(conn: AsyncConnection) -> None:
    """Apply portable additive schema evolutions and dialect-safe triggers."""
    from backend.app.db.init_db import ensure_additive_migrations, ensure_audio_cleanup_trigger

    await ensure_additive_migrations(conn)
    await ensure_audio_cleanup_trigger(conn)


REVISION = MigrationRevision(
    revision_id=REVISION_ID,
    down_revision=DOWN_REVISION,
    description=DESCRIPTION,
    upgrade=upgrade,
)
