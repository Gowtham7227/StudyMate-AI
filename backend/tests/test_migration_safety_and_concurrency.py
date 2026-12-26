"""
Phase 6.5B Step 2: Migration Safety, Upgrade Integrity & Database Concurrency Tests.

Deterministic offline tests using real temporary SQLite files and mocked PostgreSQL
dialects/engines (never connects to a live PostgreSQL server).
"""

import asyncio
import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from sqlalchemy import insert, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from starlette.requests import Request

from backend.app.api.rate_limiter import RateLimiter
from backend.app.db.migrations import (
    MigrationIntegrityError,
    MigrationRevision,
    SchemaDriftError,
    SchemaMigration,
    check_migration_status,
    discover_revisions,
    run_migrations,
)
from backend.app.db.migrations.schema_audit import verify_schema_parity
from backend.app.db.models import Base, RefreshToken, Student
from backend.app.services.token_service import (
    SecurityBreachException,
    hash_token,
    rotate_refresh_token,
)


def _mock_request(host: str = "203.0.113.55") -> Request:
    req = MagicMock(spec=Request)
    req.client = MagicMock()
    req.client.host = host
    req.headers = {}
    return req


# ============================================================================
# 1. Revision Ordering, Stability, Tampering & History Integrity
# ============================================================================


def test_revision_chain_validation_rejects_corrupted_graphs():
    valid = discover_revisions()
    assert [r.revision_id for r in valid] == [
        "0001_initial_schema",
        "0002_portable_indexes_and_triggers",
        "0003_autonomous_learning_runtime",
        "0004_personal_teacher_memory",
        "0005_curriculum_intelligence",
        "0006_curriculum_ingestion",
        "0007_question_intelligence",
        "0008_textbook_knowledge_engine",
    ]

    # Checksum stability across repeated property evaluations
    assert valid[0].checksum == valid[0].checksum
    assert valid[1].checksum == valid[1].checksum

    async def _noop(conn):
        return None

    dup = [
        MigrationRevision("0001_initial_schema", None, "a", _noop),
        MigrationRevision("0001_initial_schema", "0001_initial_schema", "b", _noop),
    ]
    with patch("backend.app.db.migrations.runner.ALL_REVISIONS", dup):
        with pytest.raises(MigrationIntegrityError, match="Duplicate"):
            discover_revisions()

    missing_parent = [
        MigrationRevision("0001_initial_schema", None, "a", _noop),
        MigrationRevision("0002_next", "does_not_exist", "b", _noop),
    ]
    with patch("backend.app.db.migrations.runner.ALL_REVISIONS", missing_parent):
        with pytest.raises(MigrationIntegrityError, match="unknown down_revision"):
            discover_revisions()


@pytest.mark.asyncio
async def test_checksum_mismatch_and_gapped_history_rejected(tmp_path):
    db_file = tmp_path / "integrity.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})

    await run_migrations(target_engine=eng)

    # 1. Tamper with stored checksum -> detected on check & run
    async with eng.begin() as conn:
        await conn.execute(
            text("UPDATE schema_migrations SET checksum = 'tampered_0000' WHERE revision_id = '0001_initial_schema'")
        )

    with pytest.raises(MigrationIntegrityError, match="checksum mismatch"):
        await check_migration_status(target_engine=eng)

    with pytest.raises(MigrationIntegrityError, match="checksum mismatch"):
        await run_migrations(target_engine=eng)

    # 2. Restore checksum and delete predecessor 0001 (gap corruption) -> detected
    revs = discover_revisions()
    async with eng.begin() as conn:
        await conn.execute(text("DELETE FROM schema_migrations WHERE revision_id = '0001_initial_schema'"))

    with pytest.raises(MigrationIntegrityError, match="predecessor '0001_initial_schema' is missing"):
        await check_migration_status(target_engine=eng)

    # 3. Unknown revision ID in DB -> rejected
    async with eng.begin() as conn:
        await conn.execute(
            insert(SchemaMigration).values(
                revision_id="9999_rogue_revision",
                description="rogue",
                checksum="abc",
                applied_at=datetime.datetime.now(datetime.timezone.utc),
            )
        )
    with pytest.raises(MigrationIntegrityError, match="unknown revision"):
        await check_migration_status(target_engine=eng)

    await eng.dispose()


@pytest.mark.asyncio
async def test_partial_migration_failure_rolls_back_and_recovers(tmp_path):
    db_file = tmp_path / "partial_fail.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})

    revs = discover_revisions()
    rev1 = revs[0]
    rev2 = revs[1]

    calls = 0

    async def _flaky_rev2(conn):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("Simulated mid-migration failure in rev 0002")
        await rev2.upgrade(conn)

    flaky_revs = [
        rev1,
        MigrationRevision(rev2.revision_id, rev2.down_revision, rev2.description, _flaky_rev2),
    ]

    with patch("backend.app.db.migrations.runner.ALL_REVISIONS", flaky_revs):
        with pytest.raises(RuntimeError, match="Simulated mid-migration failure"):
            await run_migrations(target_engine=eng)

        # Verify 0001 succeeded & stayed recorded, while failed 0002 was NOT recorded
        applied, pending = await check_migration_status(target_engine=eng)
        assert applied == ["0001_initial_schema"]
        assert pending == ["0002_portable_indexes_and_triggers"]

        # Retry succeeds cleanly applying only 0002
        retried = await run_migrations(target_engine=eng)
        assert retried == ["0002_portable_indexes_and_triggers"]

    await eng.dispose()


@pytest.mark.asyncio
async def test_concurrent_migration_runner_prevents_duplicates(tmp_path):
    db_file = tmp_path / "conc_mig.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})

    res_a, res_b = await asyncio.gather(
        run_migrations(target_engine=eng),
        run_migrations(target_engine=eng),
    )

    total_applied = res_a + res_b
    assert sorted(total_applied) == [
        "0001_initial_schema",
        "0002_portable_indexes_and_triggers",
        "0003_autonomous_learning_runtime",
        "0004_personal_teacher_memory",
        "0005_curriculum_intelligence",
        "0006_curriculum_ingestion",
        "0007_question_intelligence",
        "0008_textbook_knowledge_engine",
    ]

    applied, pending = await check_migration_status(target_engine=eng)
    assert applied == [
        "0001_initial_schema",
        "0002_portable_indexes_and_triggers",
        "0003_autonomous_learning_runtime",
        "0004_personal_teacher_memory",
        "0005_curriculum_intelligence",
        "0006_curriculum_ingestion",
        "0007_question_intelligence",
        "0008_textbook_knowledge_engine",
    ]
    assert pending == []

    await eng.dispose()


@pytest.mark.asyncio
async def test_postgresql_advisory_lock_used_during_migration_tx():
    from backend.app.db.migrations.runner import (
        POSTGRES_MIGRATION_ADVISORY_LOCK_KEY,
        _acquire_migration_tx,
    )

    mock_conn = AsyncMock()
    mock_conn.execute = AsyncMock()

    mock_ctx = MagicMock()
    mock_ctx.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_ctx.__aexit__ = AsyncMock(return_value=None)

    mock_pg_engine = MagicMock()
    mock_pg_engine.dialect = MagicMock()
    mock_pg_engine.dialect.name = "postgresql"
    mock_pg_engine.begin = MagicMock(return_value=mock_ctx)

    async with _acquire_migration_tx(mock_pg_engine) as conn:
        assert conn is mock_conn

    mock_conn.execute.assert_awaited()
    lock_sql = str(mock_conn.execute.call_args[0][0].text)
    assert f"pg_advisory_xact_lock({POSTGRES_MIGRATION_ADVISORY_LOCK_KEY})" in lock_sql


# ============================================================================
# 2. Existing Database Upgrade Safety & Drift Detection
# ============================================================================


@pytest.mark.asyncio
async def test_existing_drifted_database_fails_closed_preserving_data(tmp_path):
    db_file = tmp_path / "drifted_legacy.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})

    # Pre-existing legacy table missing required non-additive column `recovery_code_hash` & constraints
    async with eng.begin() as conn:
        await conn.execute(
            text(
                "CREATE TABLE students ("
                "id VARCHAR(36) PRIMARY KEY, "
                "nickname VARCHAR(50) NOT NULL, "
                "education_level VARCHAR(20) NOT NULL)"
            )
        )
        await conn.execute(
            text("INSERT INTO students (id, nickname, education_level) VALUES ('legacy_1', 'Rohan', 'school')")
        )

    # rev_0001 MUST detect drift and fail closed rather than silently stamping schema_migrations
    with pytest.raises(SchemaDriftError) as exc_info:
        await run_migrations(target_engine=eng)

    err_msg = str(exc_info.value)
    assert "students" in err_msg
    assert "recovery_code_hash" in err_msg

    # Verify schema_migrations does NOT mark 0001 applied and legacy row is untouched
    applied, pending = await check_migration_status(target_engine=eng)
    assert applied == []
    assert "0001_initial_schema" in pending

    async with eng.connect() as conn:
        row = (await conn.execute(text("SELECT id, nickname FROM students WHERE id = 'legacy_1'"))).fetchone()
        assert row is not None and row[1] == "Rohan"

    await eng.dispose()


@pytest.mark.asyncio
async def test_existing_compatible_database_without_history_upgrades_safely(tmp_path):
    db_file = tmp_path / "compatible_legacy.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})

    # Simulate database initialized before schema_migrations table existed, holding existing rows
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(
            text(
                "INSERT INTO students (id, nickname, education_level, grade_or_year, preferred_language, "
                "recovery_code_hash, parent_acknowledged, created_at, updated_at) "
                "VALUES ('stu_pre_1', 'Meera', 'school', 9, 'te-IN', 'h_pre', 1, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )
        )

    ran = await run_migrations(target_engine=eng)
    assert ran == [
        "0001_initial_schema",
        "0002_portable_indexes_and_triggers",
        "0003_autonomous_learning_runtime",
        "0004_personal_teacher_memory",
        "0005_curriculum_intelligence",
        "0006_curriculum_ingestion",
        "0007_question_intelligence",
        "0008_textbook_knowledge_engine",
    ]

    async with eng.connect() as conn:
        await conn.run_sync(verify_schema_parity)
        row = (await conn.execute(text("SELECT nickname FROM students WHERE id = 'stu_pre_1'"))).fetchone()
        assert row is not None and row[0] == "Meera"

    await eng.dispose()


# ============================================================================
# 3. RateLimiter & TokenService Concurrency Safety
# ============================================================================


@pytest.mark.asyncio
async def test_rate_limiter_concurrent_requests_sqlite_atomic_no_lost_updates(tmp_path):
    db_file = tmp_path / "ratelimit_conc.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    maker = async_sessionmaker(eng, class_=AsyncSession, expire_on_commit=False)
    limiter = RateLimiter(key_prefix="conc_auth", limit=3, window_seconds=60, trusted_proxies=[])

    async def _hit():
        async with maker() as s:
            try:
                await limiter(_mock_request("198.51.100.44"), db=s)
                return "allowed"
            except HTTPException as exc:
                return f"blocked:{exc.status_code}"

    # 5 concurrent calls against separate sessions with limit=3 -> strictly 3 allowed, 2 blocked (429)
    outcomes = await asyncio.gather(*[_hit() for _ in range(5)])
    assert outcomes.count("allowed") == 3
    assert outcomes.count("blocked:429") == 2

    await eng.dispose()


@pytest.mark.asyncio
async def test_rate_limiter_emits_postgresql_atomic_on_conflict_sql():
    limiter = RateLimiter(key_prefix="pg_test", limit=5, window_seconds=60, trusted_proxies=[])
    compiled_sql: list[str] = []

    mock_session = AsyncMock()
    mock_session.bind = MagicMock()
    mock_session.bind.dialect = postgresql.dialect()

    async def _capture_execute(stmt):
        compiled_sql.append(str(stmt.compile(dialect=postgresql.dialect())))
        res = MagicMock()
        res.one.return_value = (1, datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=60))
        return res

    mock_session.execute = AsyncMock(side_effect=_capture_execute)
    mock_session.commit = AsyncMock()

    await limiter(_mock_request("203.0.113.10"), db=mock_session)

    assert len(compiled_sql) == 1
    sql = compiled_sql[0].upper()
    assert "ON CONFLICT" in sql
    assert "DO UPDATE SET" in sql
    assert "RETURNING" in sql


@pytest.mark.asyncio
async def test_token_service_concurrent_sessions_and_postgres_for_update(tmp_path):
    db_file = tmp_path / "token_conc.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    maker = async_sessionmaker(eng, class_=AsyncSession, expire_on_commit=False)
    t0_raw = "rt_conc_race_0000000000000001"
    now = datetime.datetime.now(datetime.timezone.utc)

    async with maker() as setup_s:
        setup_s.add(
            Student(
                id="stu_tok_conc",
                nickname="TokenRace",
                education_level="school",
                grade_or_year=10,
                recovery_code_hash="h_race",
            )
        )
        setup_s.add(
            RefreshToken(
                id="rt_row_0",
                family_id="fam_race_1",
                student_id="stu_tok_conc",
                token_hash=hash_token(t0_raw),
                jti="jti_race_0",
                is_revoked=0,
                issued_at=now,
                expires_at=now + datetime.timedelta(days=7),
            )
        )
        await setup_s.commit()

    async def _rotate():
        async with maker() as s:
            return await rotate_refresh_token(s, t0_raw, idempotency_ttl_seconds=10)

    r1, r2 = await asyncio.gather(_rotate(), _rotate())
    assert r1["refresh_token"] == r2["refresh_token"]
    assert r1["access_token"] == r2["access_token"]

    async with maker() as verify_s:
        rows = (
            await verify_s.execute(select(RefreshToken).where(RefreshToken.family_id == "fam_race_1"))
        ).scalars().all()
        assert len(rows) == 2

    # Mocked PostgreSQL session check: verifies SELECT ... FOR UPDATE is emitted cleanly
    pg_sql: list[str] = []
    mock_pg_session = AsyncMock()
    mock_pg_session.bind = MagicMock()
    mock_pg_session.bind.dialect = postgresql.dialect()

    async def _pg_execute(stmt):
        pg_sql.append(str(stmt.compile(dialect=postgresql.dialect())))
        res = MagicMock()
        res.scalar_one_or_none.return_value = None
        return res

    mock_pg_session.execute = AsyncMock(side_effect=_pg_execute)
    with pytest.raises(Exception):
        await rotate_refresh_token(mock_pg_session, "rt_missing")

    assert any("FOR UPDATE" in q.upper() for q in pg_sql)

    # Also verify replay after CAS loss with no valid idempotency entry revokes family
    mock_cas_session = AsyncMock()
    mock_cas_session.bind = MagicMock()
    mock_cas_session.bind.dialect = postgresql.dialect()
    fake_tok = MagicMock(
        id="tok_cas",
        family_id="fam_cas",
        student_id="stu_cas",
        is_revoked=0,
        expires_at=now + datetime.timedelta(days=1),
    )

    call_idx = 0

    async def _cas_loss_execute(stmt):
        nonlocal call_idx
        call_idx += 1
        res = MagicMock()
        if call_idx == 1:
            res.scalar_one_or_none.return_value = None  # no cached idemp before lock
        elif call_idx == 2:
            res.scalar_one_or_none.return_value = fake_tok  # SELECT ... FOR UPDATE returns unrevoked
        elif call_idx == 3:
            res.rowcount = 0  # CAS failed!
        elif call_idx == 4:
            res.scalar_one_or_none.return_value = None  # still no cached idemp
        return res

    mock_cas_session.execute = AsyncMock(side_effect=_cas_loss_execute)
    mock_cas_session.rollback = AsyncMock()
    mock_cas_session.commit = AsyncMock()

    with pytest.raises(SecurityBreachException, match="Concurrent replay detected"):
        await rotate_refresh_token(mock_cas_session, "rt_cas_loss")

    await eng.dispose()
