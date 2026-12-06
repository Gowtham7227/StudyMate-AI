from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import AsyncConnection

from backend.app.db.migrations.base import MigrationRevision, SchemaDriftError
from backend.app.db.migrations.schema_audit import detect_schema_drift
from backend.app.db.models import Base

REVISION_ID = "0001_initial_schema"
DOWN_REVISION = None
DESCRIPTION = "Create baseline ORM tables non-destructively after schema-drift verification"


def _initialize_baseline_sync(sync_conn) -> None:
    """
    Safely initialize baseline schema without ever silently treating an
    incompatible pre-existing database as migrated.

    - Empty database: creates all baseline ORM tables via checkfirst=True.
    - Existing un-versioned tables present: fails closed with SchemaDriftError if
      existing tables differ in non-upgradeable columns, primary keys, unique
      constraints, or foreign keys from current ORM models.
    """
    insp = inspect(sync_conn)
    existing_model_tables = set(insp.get_table_names()) & set(Base.metadata.tables.keys())

    if existing_model_tables:
        drift_issues = detect_schema_drift(sync_conn, allow_upgradeable_additive=True)
        if drift_issues:
            raise SchemaDriftError(
                "Refusing to stamp/initialize existing database without migration history due to "
                "detected schema drift. Take a backup and apply a manual non-destructive ALTER/backfill "
                "script (never drop tables or delete data). Differences: " + " | ".join(drift_issues)
            )

    Base.metadata.create_all(sync_conn, checkfirst=True)


async def upgrade(conn: AsyncConnection) -> None:
    """Verify legacy schema compatibility if tables already exist, then create missing tables."""
    await conn.run_sync(_initialize_baseline_sync)


REVISION = MigrationRevision(
    revision_id=REVISION_ID,
    down_revision=DOWN_REVISION,
    description=DESCRIPTION,
    upgrade=upgrade,
)
