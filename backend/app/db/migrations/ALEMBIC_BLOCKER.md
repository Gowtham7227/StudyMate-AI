# Alembic Availability Blocker Note (Phase 6.5B Step 1)

During Phase 6.5B Step 1 environment verification (local workspace `.venv`):

- `alembic` is **not installed** in the virtual environment (`importlib.util.find_spec("alembic") == False`) and is omitted from root `requirements.txt`.
- `asyncpg`, `psycopg`, and `psycopg2` PostgreSQL client drivers are **not installed** in the virtual environment.

Per Phase 6.5B Step 1 rules (no package installations or dependency upgrades permitted), Alembic was not installed. Instead:

1. Engine/session configuration in `backend/app/db/session.py` has been made PostgreSQL-compatible (`normalize_database_url`, `build_engine_kwargs` removing `check_same_thread=False` for PostgreSQL, configuring `pool_size`, `max_overflow`, `pool_timeout`, `pool_recycle`, and `pool_pre_ping=True`).
2. ORM timestamps were updated to `UTCDateTime = DateTime(timezone=True)` in `backend/app/db/base.py` and models for PostgreSQL `TIMESTAMPTZ` compatibility.
3. Explicit, version-controlled SQLAlchemy revision tracking was implemented in `backend/app/db/migrations/` using only installed `sqlalchemy`, without SQLite-only `PRAGMA`/`sqlite_master` queries on PostgreSQL.

## Recommended Next Dependency Additions (Deferred)
When dependency installation is authorized in a subsequent infrastructure step, add:
- `alembic>=1.13`
- `asyncpg>=0.29` (or `psycopg[binary]>=3.1`)
and optionally generate matching Alembic `env.py` / `alembic.ini` pointing at `Base.metadata` and `normalize_database_url`.
