import asyncio
import logging
from typing import Optional, Set

from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from backend.app.db.migrations.runner import run_migrations
from backend.app.db.models import Base
from backend.app.db.session import (
    DEFAULT_SQLITE_URL,
    create_configured_async_engine,
    engine as default_engine,
    normalize_database_url,
)

logger = logging.getLogger("uvicorn.error")

CREATE_AUDIO_TRIGGER_SQL = """
CREATE TRIGGER IF NOT EXISTS trg_cleanup_audio_before_delete
BEFORE DELETE ON audio_artifacts
FOR EACH ROW
BEGIN
    UPDATE student_answers
    SET audio_file_id = NULL
    WHERE audio_file_id = OLD.id AND student_id = OLD.student_id;
END;
"""

POSTGRES_CREATE_AUDIO_TRIGGER_FN_SQL = """
CREATE OR REPLACE FUNCTION trg_fn_cleanup_audio_before_delete()
RETURNS TRIGGER AS $$
BEGIN
    UPDATE student_answers
    SET audio_file_id = NULL
    WHERE audio_file_id = OLD.id AND student_id = OLD.student_id;
    RETURN OLD;
END;
$$ LANGUAGE plpgsql;
"""

POSTGRES_DROP_AUDIO_TRIGGER_SQL = """
DROP TRIGGER IF EXISTS trg_cleanup_audio_before_delete ON audio_artifacts;
"""

POSTGRES_CREATE_AUDIO_TRIGGER_SQL = """
CREATE TRIGGER trg_cleanup_audio_before_delete
BEFORE DELETE ON audio_artifacts
FOR EACH ROW
EXECUTE FUNCTION trg_fn_cleanup_audio_before_delete();
"""

REQUIRED_CORE_TABLES: Set[str] = {
    "students",
    "refresh_tokens",
    "revoked_tokens",
    "curriculum_sources",
    "subjects",
    "topics",
    "audio_artifacts",
    "conversation_sessions",
    "conversation_turns",
    "quizzes",
    "quiz_questions",
    "student_answers",
    "evaluation_results",
    "learning_progress",
    "rate_limit_records",
}


def _get_table_columns_sync(sync_conn, table_name: str) -> Set[str]:
    insp = inspect(sync_conn)
    if not insp.has_table(table_name):
        return set()
    return {col["name"] for col in insp.get_columns(table_name)}


def _has_table_sync(sync_conn, table_name: str) -> bool:
    return bool(inspect(sync_conn).has_table(table_name))


async def ensure_audio_cleanup_trigger(conn: AsyncConnection) -> None:
    """Install dialect-appropriate audio artifact pre-delete trigger cleanly."""
    dialect_name = conn.dialect.name.lower()
    if dialect_name == "sqlite":
        await conn.execute(text(CREATE_AUDIO_TRIGGER_SQL))
    elif dialect_name == "postgresql":
        await conn.execute(text(POSTGRES_CREATE_AUDIO_TRIGGER_FN_SQL))
        await conn.execute(text(POSTGRES_DROP_AUDIO_TRIGGER_SQL))
        await conn.execute(text(POSTGRES_CREATE_AUDIO_TRIGGER_SQL))


async def ensure_additive_migrations(conn: AsyncConnection) -> None:
    """
    Safely apply non-destructive additive migrations across SQLite and PostgreSQL
    using portable SQLAlchemy inspection (no raw PRAGMA/sqlite_master queries).
    """
    is_pg = conn.dialect.name.lower() == "postgresql"
    dt_type = "TIMESTAMP WITH TIME ZONE" if is_pg else "DATETIME"
    float_type = "DOUBLE PRECISION" if is_pg else "FLOAT"

    # 1. conversation_sessions additive columns
    existing_cols = await conn.run_sync(_get_table_columns_sync, "conversation_sessions")
    if existing_cols:
        if "active_quiz_id" not in existing_cols:
            await conn.execute(text("ALTER TABLE conversation_sessions ADD COLUMN active_quiz_id VARCHAR(36);"))
        if "active_question_id" not in existing_cols:
            await conn.execute(text("ALTER TABLE conversation_sessions ADD COLUMN active_question_id VARCHAR(36);"))
        if "remediation_count" not in existing_cols:
            await conn.execute(text("ALTER TABLE conversation_sessions ADD COLUMN remediation_count INTEGER NOT NULL DEFAULT 0;"))
        if "remediation_topic_id" not in existing_cols:
            await conn.execute(text("ALTER TABLE conversation_sessions ADD COLUMN remediation_topic_id VARCHAR(50);"))

    # 2. quizzes: session_id
    existing_q_cols = await conn.run_sync(_get_table_columns_sync, "quizzes")
    if existing_q_cols and "session_id" not in existing_q_cols:
        await conn.execute(text("ALTER TABLE quizzes ADD COLUMN session_id VARCHAR(36);"))
        await conn.execute(text("CREATE INDEX IF NOT EXISTS idx_quizzes_session ON quizzes (session_id);"))

    # 3. topics: chapter_title_telugu, concept_summary_json, translation_source_id
    existing_top_cols = await conn.run_sync(_get_table_columns_sync, "topics")
    if existing_top_cols:
        if "chapter_title_telugu" not in existing_top_cols:
            await conn.execute(text("ALTER TABLE topics ADD COLUMN chapter_title_telugu VARCHAR(150);"))
        if "concept_summary_json" not in existing_top_cols:
            await conn.execute(text("ALTER TABLE topics ADD COLUMN concept_summary_json TEXT;"))
        if "translation_source_id" not in existing_top_cols:
            await conn.execute(text("ALTER TABLE topics ADD COLUMN translation_source_id VARCHAR(36);"))

    # 4. topic_aliases: table & indexes
    if not await conn.run_sync(_has_table_sync, "topic_aliases"):
        await conn.execute(text(f"""
        CREATE TABLE IF NOT EXISTS topic_aliases (
            id VARCHAR(36) NOT NULL PRIMARY KEY,
            topic_id VARCHAR(36) NOT NULL,
            language VARCHAR(10) NOT NULL,
            alias_text VARCHAR(150) NOT NULL,
            alias_type VARCHAR(30) NOT NULL,
            normalized_text VARCHAR(150) NOT NULL,
            created_at {dt_type} NOT NULL,
            CONSTRAINT fk_alias_topic FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE CASCADE,
            CONSTRAINT chk_alias_language CHECK (language IN ('en-IN', 'te-IN', 'tanglish')),
            CONSTRAINT chk_alias_type CHECK (alias_type IN ('title', 'synonym', 'concept', 'transliteration')),
            CONSTRAINT uq_topic_alias_lang_norm UNIQUE (topic_id, language, normalized_text)
        );
        """))
    await conn.execute(text("CREATE INDEX IF NOT EXISTS idx_aliases_norm_lang ON topic_aliases (normalized_text, language);"))
    await conn.execute(text("CREATE INDEX IF NOT EXISTS idx_aliases_topic ON topic_aliases (topic_id);"))

    # 5. topic_stream_mappings: table & indexes for cross-stream curriculum access
    if not await conn.run_sync(_has_table_sync, "topic_stream_mappings"):
        await conn.execute(text(f"""
        CREATE TABLE IF NOT EXISTS topic_stream_mappings (
            id VARCHAR(36) NOT NULL PRIMARY KEY,
            topic_id VARCHAR(36) NOT NULL,
            target_stream VARCHAR(10) NOT NULL,
            target_subject_id VARCHAR(36) NOT NULL,
            created_at {dt_type} NOT NULL,
            CONSTRAINT fk_stream_mapping_topic FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE CASCADE,
            CONSTRAINT fk_stream_mapping_subject FOREIGN KEY (target_subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
            CONSTRAINT chk_mapping_stream CHECK (target_stream IN ('MPC', 'BiPC')),
            CONSTRAINT uq_topic_stream_target UNIQUE (topic_id, target_stream)
        );
        """))
    await conn.execute(text("CREATE INDEX IF NOT EXISTS idx_stream_mapping_topic ON topic_stream_mappings (topic_id);"))
    await conn.execute(text("CREATE INDEX IF NOT EXISTS idx_stream_mapping_target ON topic_stream_mappings (target_stream, target_subject_id);"))

    # 6. student_answers: unique constraint uq_answer_question_student
    if await conn.run_sync(_has_table_sync, "student_answers"):
        await conn.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS uq_answer_question_student ON student_answers (question_id, student_id);"))

    # 7. learning_progress: retention_interval_days, next_review_due_at, successful_recalls, last_reviewed_at
    existing_lp_cols = await conn.run_sync(_get_table_columns_sync, "learning_progress")
    if existing_lp_cols:
        if "retention_interval_days" not in existing_lp_cols:
            await conn.execute(text("ALTER TABLE learning_progress ADD COLUMN retention_interval_days INTEGER NOT NULL DEFAULT 1;"))
        if "next_review_due_at" not in existing_lp_cols:
            await conn.execute(text(f"ALTER TABLE learning_progress ADD COLUMN next_review_due_at {dt_type};"))
        if "successful_recalls" not in existing_lp_cols:
            await conn.execute(text("ALTER TABLE learning_progress ADD COLUMN successful_recalls INTEGER NOT NULL DEFAULT 0;"))
        if "last_reviewed_at" not in existing_lp_cols:
            await conn.execute(text(f"ALTER TABLE learning_progress ADD COLUMN last_reviewed_at {dt_type};"))
        await conn.execute(text("CREATE INDEX IF NOT EXISTS idx_progress_review_due ON learning_progress (student_id, next_review_due_at);"))

    # 8. student_misconceptions: table & indexes
    if not await conn.run_sync(_has_table_sync, "student_misconceptions"):
        await conn.execute(text(f"""
        CREATE TABLE IF NOT EXISTS student_misconceptions (
            id VARCHAR(36) NOT NULL PRIMARY KEY,
            student_id VARCHAR(36) NOT NULL,
            topic_id VARCHAR(36) NOT NULL,
            concept_key VARCHAR(100) NOT NULL,
            title VARCHAR(200) NOT NULL,
            description TEXT NOT NULL,
            category VARCHAR(50) NOT NULL,
            occurrence_count INTEGER NOT NULL DEFAULT 1,
            evidence_snippets_json TEXT,
            status VARCHAR(20) NOT NULL DEFAULT 'active',
            confidence_score {float_type} NOT NULL DEFAULT 0.8,
            first_detected_at {dt_type} NOT NULL,
            last_observed_at {dt_type} NOT NULL,
            resolved_at {dt_type},
            resolution_evidence TEXT,
            CONSTRAINT fk_misconception_student FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            CONSTRAINT fk_misconception_topic FOREIGN KEY (topic_id) REFERENCES topics(id) ON DELETE CASCADE,
            CONSTRAINT chk_misconception_category CHECK (category IN ('calculation', 'formula_misuse', 'conceptual_confusion', 'notation', 'sign_error', 'unit_error', 'general')),
            CONSTRAINT chk_misconception_status CHECK (status IN ('active', 'resolved', 'revisiting')),
            CONSTRAINT chk_misconception_confidence CHECK (confidence_score BETWEEN 0.0 AND 1.0),
            CONSTRAINT uq_student_topic_misconception UNIQUE (student_id, topic_id, concept_key)
        );
        """))
    await conn.execute(text("CREATE INDEX IF NOT EXISTS idx_misconception_student ON student_misconceptions (student_id);"))
    await conn.execute(text("CREATE INDEX IF NOT EXISTS idx_misconception_topic ON student_misconceptions (topic_id);"))
    await conn.execute(text("CREATE INDEX IF NOT EXISTS idx_misconception_status ON student_misconceptions (student_id, status);"))

    # 9. learner_preferences: table & index
    if not await conn.run_sync(_has_table_sync, "learner_preferences"):
        await conn.execute(text(f"""
        CREATE TABLE IF NOT EXISTS learner_preferences (
            id VARCHAR(36) NOT NULL PRIMARY KEY,
            student_id VARCHAR(36) NOT NULL UNIQUE,
            preferred_language VARCHAR(10) NOT NULL DEFAULT 'te-IN',
            explanation_depth VARCHAR(30) NOT NULL DEFAULT 'standard',
            learning_style VARCHAR(30) NOT NULL DEFAULT 'concept_first',
            revision_style VARCHAR(30) NOT NULL DEFAULT 'spaced_quiz',
            is_explicit INTEGER NOT NULL DEFAULT 0,
            created_at {dt_type} NOT NULL,
            updated_at {dt_type} NOT NULL,
            CONSTRAINT fk_preferences_student FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            CONSTRAINT chk_pref_language CHECK (preferred_language IN ('te-IN', 'en-IN', 'tanglish')),
            CONSTRAINT chk_pref_depth CHECK (explanation_depth IN ('concise', 'standard', 'detailed_step_by_step')),
            CONSTRAINT chk_pref_style CHECK (learning_style IN ('concept_first', 'example_first', 'formula_rigorous')),
            CONSTRAINT chk_pref_revision_style CHECK (revision_style IN ('spaced_quiz', 'socratic_review', 'flashcard_prompt')),
            CONSTRAINT chk_pref_is_explicit CHECK (is_explicit IN (0, 1))
        );
        """))
    await conn.execute(text("CREATE INDEX IF NOT EXISTS idx_preferences_student ON learner_preferences (student_id);"))


async def _resolve_runtime_engine(target_engine: Optional[AsyncEngine] = None):
    """
    Use provided engine or runtime-configured default engine; if DATABASE_URL env var
    changed at runtime (e.g. strict/test overrides), construct a temporary engine cleanly.
    Returns (engine, should_dispose).
    """
    if target_engine is not None:
        return getattr(target_engine, "real_engine", target_engine), False

    from backend.app.db.session import engine as session_engine, get_engine, resolve_database_url

    effective_url = resolve_database_url(is_async=True)
    candidate = default_engine
    if candidate is session_engine or getattr(candidate, "_is_lazy_engine_proxy", False):
        candidate = get_engine()
    else:
        candidate = getattr(candidate, "real_engine", candidate)

    default_url = candidate.url.render_as_string(hide_password=False)
    if effective_url == default_url:
        return candidate, False
    return create_configured_async_engine(effective_url), True


async def verify_database_ready(target_engine: Optional[AsyncEngine] = None) -> None:
    """
    Non-destructive readiness check for staging/production startup:
    1. Verifies database connectivity (`SELECT 1`).
    2. Verifies core schema tables exist without automatically executing DDL.
    """
    eng, should_dispose = await _resolve_runtime_engine(target_engine)
    try:
        async with eng.connect() as conn:
            await conn.execute(text("SELECT 1"))
            existing_tables = await conn.run_sync(lambda sc: set(inspect(sc).get_table_names()))
            missing_tables = sorted(REQUIRED_CORE_TABLES - existing_tables)
            if missing_tables:
                raise RuntimeError(
                    "Database schema is incomplete (missing tables: "
                    f"{', '.join(missing_tables)}). Run explicit migrations "
                    "('python -m backend.app.db.migrations.runner') before starting in production."
                )
    finally:
        if should_dispose:
            await eng.dispose()


async def init_db(target_engine: Optional[AsyncEngine] = None) -> None:
    """
    Explicit non-destructive database initialization & versioned migration execution.
    Applies SQLite WAL/foreign-key PRAGMAs only when running on SQLite.
    """
    eng, should_dispose = await _resolve_runtime_engine(target_engine)
    try:
        async with eng.begin() as conn:
            if conn.dialect.name.lower() == "sqlite":
                await conn.execute(text("PRAGMA journal_mode=WAL;"))
                await conn.execute(text("PRAGMA foreign_keys=ON;"))

        await run_migrations(target_engine=eng)
    finally:
        if should_dispose:
            await eng.dispose()


if __name__ == "__main__":
    asyncio.run(init_db())
