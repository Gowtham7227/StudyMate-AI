"""
Phase 6.5B Step 1: PostgreSQL Compatibility, Connection Pooling & Schema Migration Tests.

Deterministic offline test suite using SQLite + mocked PostgreSQL connections/dialects.
Zero live PostgreSQL server or package installation required.
"""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import inspect, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.schema import CreateTable

from backend.app.api.security import get_db
from backend.app.config import ConfigurationError, validate_database_url
from backend.app.db.init_db import (
    ensure_additive_migrations,
    ensure_audio_cleanup_trigger,
    init_db,
    verify_database_ready,
)
from backend.app.db.migrations import (
    SchemaMigration,
    check_migration_status,
    discover_revisions,
    get_current_revision,
    run_migrations,
)
from backend.app.db.models import AudioArtifact, Base, Student, StudentAnswer, CurriculumSource, Subject, Topic, Quiz, QuizQuestion
from backend.app.db.session import (
    build_engine_kwargs,
    create_configured_async_engine,
    get_async_session,
    get_pool_settings_from_env,
    is_postgresql_url,
    is_sqlite_url,
    normalize_database_url,
    redact_database_url,
    resolve_database_url,
)
from backend.app.main import app, lifespan
from backend.app.services.audio_cleanup_service import AudioCleanupService


# ============================================================================
# 1. URL Normalization, Redaction & No Silent Fallback to SQLite
# ============================================================================


def test_postgresql_and_sqlite_url_normalization():
    assert normalize_database_url("postgres://u:p@db.internal:5432/tutor") == (
        "postgresql+asyncpg://u:p@db.internal:5432/tutor"
    )
    assert normalize_database_url("postgresql://u:p@db.internal:5432/tutor") == (
        "postgresql+asyncpg://u:p@db.internal:5432/tutor"
    )
    assert normalize_database_url("postgresql+psycopg://u:p@db.internal/tutor") == (
        "postgresql+psycopg://u:p@db.internal/tutor"
    )
    assert normalize_database_url("postgresql://u:p@db.internal/tutor", is_async=False) == (
        "postgresql://u:p@db.internal/tutor"
    )
    assert normalize_database_url("sqlite:///./local.db", is_async=True) == "sqlite+aiosqlite:///./local.db"
    assert normalize_database_url("sqlite+aiosqlite:///./local.db", is_async=False) == "sqlite:///./local.db"

    assert is_postgresql_url("postgresql+asyncpg://u:p@host/db") is True
    assert is_sqlite_url("postgresql+asyncpg://u:p@host/db") is False
    assert is_sqlite_url("sqlite+aiosqlite:///local.db") is True

    masked = redact_database_url("postgresql+asyncpg://admin:SuperSecretPass@db.internal/tutor")
    assert "SuperSecretPass" not in masked
    assert "db.internal/tutor" in masked


def test_production_never_falls_back_to_sqlite_when_database_url_missing_or_invalid(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(ConfigurationError, match="DATABASE_URL"):
        resolve_database_url(strict=True)

    with pytest.raises(ConfigurationError, match="DATABASE_URL"):
        validate_database_url()

    monkeypatch.setenv("DATABASE_URL", "mysql+aiomysql://u:p@host/db")
    with pytest.raises(ConfigurationError, match="Unsupported"):
        resolve_database_url(strict=True)


# ============================================================================
# 2. Dialect-Specific Engine Args & PostgreSQL Connection Pool Settings
# ============================================================================


def test_sqlite_engine_kwargs_only_apply_check_same_thread_to_sqlite():
    sqlite_kwargs = build_engine_kwargs("sqlite+aiosqlite:///./dev.db")
    assert sqlite_kwargs["connect_args"] == {"check_same_thread": False}
    assert sqlite_kwargs["pool_pre_ping"] is True
    assert "pool_size" not in sqlite_kwargs


def test_postgresql_engine_kwargs_and_mocked_factory_exclude_sqlite_args(monkeypatch):
    monkeypatch.setenv("DB_POOL_SIZE", "15")
    monkeypatch.setenv("DB_MAX_OVERFLOW", "25")
    monkeypatch.setenv("DB_POOL_TIMEOUT_SECONDS", "20")
    monkeypatch.setenv("DB_POOL_RECYCLE_SECONDS", "900")

    pg_url = "postgresql+asyncpg://user:pass@pg.internal:5432/tutor"
    pg_kwargs = build_engine_kwargs(pg_url)

    assert "connect_args" not in pg_kwargs or "check_same_thread" not in pg_kwargs.get("connect_args", {})
    assert pg_kwargs["pool_pre_ping"] is True
    assert pg_kwargs["pool_size"] == 15
    assert pg_kwargs["max_overflow"] == 25
    assert pg_kwargs["pool_timeout"] == 20.0
    assert pg_kwargs["pool_recycle"] == 900

    mock_engine_factory = MagicMock(return_value="mock_pg_engine")
    eng = create_configured_async_engine(
        "postgres://user:pass@pg.internal:5432/tutor",
        strict=True,
        engine_factory=mock_engine_factory,
    )
    assert eng == "mock_pg_engine"
    mock_engine_factory.assert_called_once()
    called_url, called_kwargs = mock_engine_factory.call_args[0][0], mock_engine_factory.call_args[1]
    assert called_url == "postgresql+asyncpg://user:pass@pg.internal:5432/tutor"
    assert called_kwargs["pool_pre_ping"] is True
    assert called_kwargs["pool_size"] == 15


def test_invalid_pool_settings_rejected(monkeypatch):
    monkeypatch.setenv("DB_POOL_SIZE", "0")
    with pytest.raises(ConfigurationError, match="DB_POOL_SIZE"):
        get_pool_settings_from_env()


# ============================================================================
# 3. Reliable Session Rollback & Cleanup
# ============================================================================


@pytest.mark.asyncio
async def test_session_generators_rollback_and_close_on_exception(monkeypatch):
    mock_session = AsyncMock()
    mock_session.rollback = AsyncMock()
    mock_session.close = AsyncMock()

    mock_ctx = MagicMock()
    mock_ctx.__aenter__ = AsyncMock(return_value=mock_session)
    mock_ctx.__aexit__ = AsyncMock(return_value=None)

    with patch("backend.app.db.session.async_session_maker", return_value=mock_ctx):
        gen = get_async_session()
        yielded = await gen.__anext__()
        assert yielded is mock_session
        with pytest.raises(RuntimeError, match="boom"):
            await gen.athrow(RuntimeError("boom"))
        mock_session.rollback.assert_awaited_once()
        mock_session.close.assert_awaited_once()

    mock_session.reset_mock()
    with patch("backend.app.api.security.async_session_maker", return_value=mock_ctx):
        gen_api = get_db()
        yielded_api = await gen_api.__anext__()
        assert yielded_api is mock_session
        with pytest.raises(ValueError, match="bad"):
            await gen_api.athrow(ValueError("bad"))
        mock_session.rollback.assert_awaited_once()
        mock_session.close.assert_awaited_once()


# ============================================================================
# 4. Schema Migrations, PostgreSQL DDL Compilation & Trigger Portability
# ============================================================================


def test_migration_revision_discovery_and_postgresql_ddl_compilation():
    revs = discover_revisions()
    assert len(revs) >= 2
    assert revs[0].revision_id == "0001_initial_schema"
    assert revs[0].down_revision is None
    assert revs[1].revision_id == "0002_portable_indexes_and_triggers"
    assert revs[1].down_revision == "0001_initial_schema"

    # Verify PostgreSQL DDL compilation emits TIMESTAMPTZ (with time zone) for all models
    pg_dialect = postgresql.dialect()
    student_ddl = str(CreateTable(Student.__table__).compile(dialect=pg_dialect))
    assert "TIMESTAMP WITH TIME ZONE" in student_ddl

    mig_ddl = str(CreateTable(SchemaMigration.__table__).compile(dialect=pg_dialect))
    assert "schema_migrations" in mig_ddl


@pytest.mark.asyncio
async def test_migration_runner_applies_once_and_preserves_data(tmp_path):
    db_file = tmp_path / "mig_test.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})

    applied, pending = await check_migration_status(target_engine=eng)
    assert applied == []
    assert pending == [
        "0001_initial_schema",
        "0002_portable_indexes_and_triggers",
        "0003_autonomous_learning_runtime",
        "0004_personal_teacher_memory",
        "0005_curriculum_intelligence",
        "0006_curriculum_ingestion",
        "0007_question_intelligence",
        "0008_textbook_knowledge_engine",
    ]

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

    # Insert sample record and confirm re-running migrations is a safe no-op preserving data
    async with eng.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO students (id, nickname, education_level, grade_or_year, preferred_language, "
                "recovery_code_hash, parent_acknowledged, created_at, updated_at) "
                "VALUES ('stu_mig_1', 'Kavya', 'school', 8, 'te-IN', 'hash_x', 0, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )
        )
        cur = await get_current_revision(conn)
        assert cur == "0008_textbook_knowledge_engine"

    ran_again = await run_migrations(target_engine=eng)
    assert ran_again == []

    async with eng.connect() as conn:
        row = (await conn.execute(text("SELECT nickname FROM students WHERE id='stu_mig_1'"))).fetchone()
        assert row is not None and row[0] == "Kavya"

    await eng.dispose()


@pytest.mark.asyncio
async def test_postgresql_additive_migrations_and_trigger_avoid_sqlite_pragma():
    executed_sql: list[str] = []

    mock_conn = AsyncMock()
    mock_conn.dialect = MagicMock()
    mock_conn.dialect.name = "postgresql"

    async def _fake_run_sync(fn, *args):
        name = getattr(fn, "__name__", "")
        if name == "_get_table_columns_sync":
            return {"id"}  # trigger additive branches
        if name == "_has_table_sync":
            return False   # exercise CREATE TABLE branches with PostgreSQL types
        return None

    async def _fake_execute(stmt):
        executed_sql.append(str(stmt.text))
        return MagicMock()

    mock_conn.run_sync = AsyncMock(side_effect=_fake_run_sync)
    mock_conn.execute = AsyncMock(side_effect=_fake_execute)

    await ensure_additive_migrations(mock_conn)
    await ensure_audio_cleanup_trigger(mock_conn)

    joined = "\n".join(executed_sql)
    assert "PRAGMA" not in joined.upper()
    assert "sqlite_master" not in joined
    assert "TIMESTAMP WITH TIME ZONE" in joined
    assert "DOUBLE PRECISION" in joined
    assert "LANGUAGE plpgsql" in joined


# ============================================================================
# 5. Production Startup Failure Semantics & Portable Audio Cleanup
# ============================================================================


@pytest.mark.asyncio
async def test_production_startup_fails_when_schema_missing_or_db_unreachable(monkeypatch, tmp_path):
    empty_db = tmp_path / "uninitialized_prod.db"
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("ALLOW_SQLITE_IN_STRICT_ENV", "true")
    monkeypatch.setenv("SECRET_KEY", "ValidProdSecretKey_0123456789_AbCdEfGh!")
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://tutor.example.com")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{empty_db}")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy_gemini")
    monkeypatch.setenv("GNANI_API_KEY", "dummy_gnani")
    monkeypatch.delenv("MOCK_AI_SERVICES", raising=False)

    # 1. Unmigrated DB MUST fail readiness verification rather than auto-creating or swallowing error
    with pytest.raises(RuntimeError, match="Database schema is incomplete"):
        async with lifespan(app):
            pass

    # Confirm empty DB was not silently mutated on failed production boot
    check_eng = create_async_engine(f"sqlite+aiosqlite:///{empty_db}")
    async with check_eng.connect() as conn:
        tables = await conn.run_sync(lambda sc: inspect(sc).get_table_names())
        assert tables == []
    await check_eng.dispose()

    # 2. Once explicit migrations are run, verify_database_ready and lifespan succeed
    mig_eng = create_async_engine(f"sqlite+aiosqlite:///{empty_db}")
    await init_db(target_engine=mig_eng)
    await verify_database_ready(target_engine=mig_eng)
    await mig_eng.dispose()

    async with lifespan(app):
        pass


@pytest.mark.asyncio
async def test_portable_expired_audio_cleanup_nullifies_student_answer(tmp_path):
    db_file = tmp_path / "cleanup_portable.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}")
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)  # Deliberately no SQLite trigger installed!

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
    maker = async_sessionmaker(eng, class_=AsyncSession, expire_on_commit=False)

    aud_file = tmp_path / "expired.wav"
    aud_file.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    async with maker() as session:
        st = Student(id="st_p1", nickname="P1", education_level="school", grade_or_year=7, recovery_code_hash="h")
        src = CurriculumSource(id="s_p1", board_or_state="NCERT", academic_year="2024", textbook_title="Sci", textbook_edition="2024", publication_source="NCERT", document_ref="R")
        sub = Subject(id="sub_p1", name="Sci", education_level="school")
        top = Topic(id="top_p1", source_id="s_p1", subject_id="sub_p1", grade_or_year=7, chapter_number=1, chapter_title="Light", learning_objectives_json="[]")
        q = Quiz(id="q_p1", student_id="st_p1", topic_id="top_p1", difficulty="easy")
        qq = QuizQuestion(id="qq_p1", quiz_id="q_p1", student_id="st_p1", question_text="Q", expected_answer="A", hint="H", difficulty="easy")
        aud = AudioArtifact(
            id="aud_p1",
            student_id="st_p1",
            file_path=str(aud_file),
            mime_type="audio/wav",
            byte_size=12,
            expires_at=datetime.now(timezone.utc) - timedelta(minutes=5),
        )
        ans = StudentAnswer(id="ans_p1", quiz_id="q_p1", question_id="qq_p1", student_id="st_p1", transcript="A", audio_file_id="aud_p1")
        session.add_all([st, src, sub, top, q, qq, aud, ans])
        await session.commit()

        cleaned = await AudioCleanupService.cleanup_expired_audio(session, str(tmp_path))
        assert cleaned == 1

        session.expire_all()
        refreshed = await session.get(StudentAnswer, "ans_p1")
        assert refreshed is not None
        assert refreshed.audio_file_id is None

    await eng.dispose()
