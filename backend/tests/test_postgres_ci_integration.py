"""
Phase 6.5E — Step 3: Live PostgreSQL CI Service Integration Smoke Tests.

Explicitly marked with both `integration` and `postgres_integration` so:
- Offline CI runs (`-m "not integration"`) exclude this module cleanly.
- CI `backend-postgres-migrations` job explicitly runs `-m postgres_integration`
  against the isolated CI-local `postgres:16-alpine` service container.
- Local runs without PostgreSQL + `asyncpg` skip cleanly without external calls.
"""

from __future__ import annotations

import importlib.util
import os
import re
import uuid

import pytest
from sqlalchemy import text

from backend.app.db.migrations.runner import check_migration_status
from backend.app.db.migrations.schema_audit import verify_schema_parity
from backend.app.db.session import create_configured_async_engine, is_postgresql_url
from backend.app.services.job_coordinator import PostgresAdvisoryJobCoordinator


def _has_live_postgres_env() -> bool:
    url = (os.getenv("DATABASE_URL") or "").strip()
    if not url or not is_postgresql_url(url):
        return False
    return importlib.util.find_spec("asyncpg") is not None


pytestmark = [
    pytest.mark.integration,
    pytest.mark.postgres_integration,
    pytest.mark.skipif(
        not _has_live_postgres_env(),
        reason="Live PostgreSQL DATABASE_URL and asyncpg are required.",
    ),
]


def _safe_ident(prefix: str) -> str:
    suffix = uuid.uuid4().hex[:12]
    ident = f"{prefix}_{suffix}"
    assert re.fullmatch(r"[a-z][a-z0-9_]*", ident)
    return ident


@pytest.mark.asyncio
async def test_postgresql_connection_transaction_and_for_update():
    """Verify real PostgreSQL connection, disposable schema CRUD, rollback, and FOR UPDATE."""
    eng = create_configured_async_engine(os.getenv("DATABASE_URL"), strict=False)
    schema_name = _safe_ident("ci_smoke")
    try:
        async with eng.begin() as conn:
            await conn.execute(text(f'CREATE SCHEMA "{schema_name}"'))
            await conn.execute(
                text(
                    f'CREATE TABLE "{schema_name}".items ('
                    "id TEXT PRIMARY KEY, counter INTEGER NOT NULL)"
                )
            )
            await conn.execute(
                text(f'INSERT INTO "{schema_name}".items (id, counter) VALUES (:id, :c)'),
                {"id": "row1", "c": 1},
            )

        # Verify rollback isolation leaves counter unchanged
        async with eng.connect() as conn:
            tx = await conn.begin()
            await conn.execute(
                text(f'UPDATE "{schema_name}".items SET counter = 999 WHERE id = :id'),
                {"id": "row1"},
            )
            await tx.rollback()

        # Verify SELECT ... FOR UPDATE + UPDATE + COMMIT persists increment
        async with eng.begin() as conn:
            row = (
                await conn.execute(
                    text(f'SELECT counter FROM "{schema_name}".items WHERE id = :id FOR UPDATE'),
                    {"id": "row1"},
                )
            ).one()
            assert row[0] == 1
            await conn.execute(
                text(f'UPDATE "{schema_name}".items SET counter = :c WHERE id = :id'),
                {"id": "row1", "c": row[0] + 1},
            )

        async with eng.connect() as conn:
            final_val = (
                await conn.execute(
                    text(f'SELECT counter FROM "{schema_name}".items WHERE id = :id'),
                    {"id": "row1"},
                )
            ).scalar_one()
            assert final_val == 2
    finally:
        async with eng.begin() as conn:
            await conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE'))
        await eng.dispose()


@pytest.mark.asyncio
async def test_postgresql_schema_migrations_and_parity_applied():
    """Verify live CI PostgreSQL database has all revisions applied and matches ORM metadata."""
    eng = create_configured_async_engine(os.getenv("DATABASE_URL"), strict=False)
    try:
        applied, pending = await check_migration_status(target_engine=eng)
        assert len(applied) >= 2
        assert pending == []
        async with eng.connect() as conn:
            await conn.run_sync(verify_schema_parity)
    finally:
        await eng.dispose()


@pytest.mark.asyncio
async def test_postgresql_advisory_job_coordinator_live_exclusion_and_release():
    """Verify real pg_try_advisory_lock mutual exclusion across independent connections."""
    eng = create_configured_async_engine(os.getenv("DATABASE_URL"), strict=False)
    coord_a = PostgresAdvisoryJobCoordinator(engine=eng)
    coord_b = PostgresAdvisoryJobCoordinator(engine=eng)
    job_name = _safe_ident("ci_adv_job")
    try:
        lease_a = await coord_a.acquire_job_lease(job_name, "ci_worker_a", ttl_seconds=30.0)
        assert lease_a is not None
        assert lease_a.backend == "postgres_advisory"
        assert await coord_a.validate_job_ownership(lease_a) is True
        assert await coord_a.get_active_lease(job_name) == lease_a

        # Competing independent coordinator/connection MUST be blocked by PostgreSQL pg_try_advisory_lock
        lease_b_blocked = await coord_b.acquire_job_lease(job_name, "ci_worker_b", ttl_seconds=30.0)
        assert lease_b_blocked is None

        assert await coord_a.release_job_lease(lease_a) is True
        assert await coord_a.validate_job_ownership(lease_a) is False
        assert await coord_a.get_active_lease(job_name) is None

        # Once released, competing worker acquires the advisory lock cleanly on its own connection
        lease_b = await coord_b.acquire_job_lease(job_name, "ci_worker_b", ttl_seconds=30.0)
        assert lease_b is not None
        assert await coord_b.validate_job_ownership(lease_b) is True
        assert await coord_b.release_job_lease(lease_b) is True
        assert await coord_b.validate_job_ownership(lease_b) is False
    finally:
        try:
            await coord_a.close()
        finally:
            try:
                await coord_b.close()
            finally:
                await eng.dispose()
