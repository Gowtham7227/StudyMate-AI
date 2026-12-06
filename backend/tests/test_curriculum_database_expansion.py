import json
import os
import uuid
import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker

from backend.app.db.models.curriculum import CurriculumSource, Subject, Topic, TopicAlias
from backend.app.db.models.student import Student
from backend.app.db.models.conversation import ConversationSession
from backend.app.db.models.quiz import Quiz
from backend.app.db.init_db import ensure_additive_migrations, init_db
from backend.app.db.seed_curriculum import seed_curriculum, VERIFIED_TOPICS, VERIFIED_ALIASES
from backend.app.services.curriculum_coverage import (
    generate_curriculum_coverage_report,
    format_coverage_table,
    TARGET_CURRICULUM_SPECS,
)


@pytest.fixture
async def seeded_test_env(db_session: AsyncSession):
    """Seed test curriculum source, subject, and topic."""
    source = CurriculumSource(
        id="src_test_ncert",
        board_or_state="NCERT",
        academic_year="2024-2025",
        textbook_title="Test NCERT Mathematics",
        textbook_edition="2024 Edition",
        publication_source="NCERT",
        document_ref="NCERT-TEST-REF",
    )
    subject = Subject(
        id="subj_test_math",
        name="Mathematics",
        education_level="school",
        group_stream=None,
    )
    topic = Topic(
        id="top_test_quad",
        source_id="src_test_ncert",
        subject_id="subj_test_math",
        grade_or_year=10,
        chapter_number=4,
        chapter_title="Quadratic Equations",
        chapter_title_telugu="వర్గ సమీకరణాలు",
        section_name="Quadratic Formula",
        verified_formulas_json=json.dumps(["ax^2 + bx + c = 0"]),
        learning_objectives_json=json.dumps(["Solve quadratic equations"]),
        concept_summary_json=json.dumps([{"concept": "Standard Form", "summary": "ax^2 + bx + c = 0"}]),
    )
    db_session.add_all([source, subject, topic])
    await db_session.commit()
    return topic


# ============================================================================
# 1. TopicAlias Model & Constraints Tests
# ============================================================================

@pytest.mark.asyncio
async def test_topic_alias_creation_and_relationship(db_session: AsyncSession, seeded_test_env: Topic):
    """Verify TopicAlias fields, relationship to Topic, and timestamps."""
    alias = TopicAlias(
        id="alias_test_001",
        topic_id=seeded_test_env.id,
        language="en-IN",
        alias_text="Quadratic Equations",
        alias_type="title",
        normalized_text="quadratic equations",
    )
    db_session.add(alias)
    await db_session.commit()

    # Query back
    stmt = select(TopicAlias).where(TopicAlias.id == "alias_test_001")
    result = await db_session.execute(stmt)
    saved = result.scalar_one()

    assert saved.id == "alias_test_001"
    assert saved.topic_id == seeded_test_env.id
    assert saved.language == "en-IN"
    assert saved.alias_text == "Quadratic Equations"
    assert saved.alias_type == "title"
    assert saved.normalized_text == "quadratic equations"
    assert saved.created_at is not None
    assert saved.topic.chapter_title == "Quadratic Equations"


@pytest.mark.asyncio
async def test_topic_alias_language_constraint(db_session: AsyncSession, seeded_test_env: Topic):
    """Verify chk_alias_language allows only ('en-IN', 'te-IN', 'tanglish')."""
    # Valid languages
    for idx, lang in enumerate(["en-IN", "te-IN", "tanglish"]):
        valid_alias = TopicAlias(
            id=f"alias_lang_valid_{idx}",
            topic_id=seeded_test_env.id,
            language=lang,
            alias_text=f"Alias {lang}",
            alias_type="title",
            normalized_text=f"alias {lang.lower()}",
        )
        db_session.add(valid_alias)
    await db_session.commit()

    # Invalid language must fail CheckConstraint
    invalid_alias = TopicAlias(
        id="alias_lang_invalid",
        topic_id=seeded_test_env.id,
        language="fr-FR",  # Invalid
        alias_text="Équation quadratique",
        alias_type="title",
        normalized_text="equation quadratique",
    )
    db_session.add(invalid_alias)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()


@pytest.mark.asyncio
async def test_topic_alias_type_constraint(db_session: AsyncSession, seeded_test_env: Topic):
    """Verify chk_alias_type allows only ('title', 'synonym', 'concept', 'transliteration')."""
    # Valid alias types
    for idx, a_type in enumerate(["title", "synonym", "concept", "transliteration"]):
        valid_alias = TopicAlias(
            id=f"alias_type_valid_{idx}",
            topic_id=seeded_test_env.id,
            language="en-IN",
            alias_text=f"Alias {a_type}",
            alias_type=a_type,
            normalized_text=f"alias {a_type}",
        )
        db_session.add(valid_alias)
    await db_session.commit()

    # Invalid alias type must fail CheckConstraint
    invalid_alias = TopicAlias(
        id="alias_type_invalid",
        topic_id=seeded_test_env.id,
        language="en-IN",
        alias_text="Invalid Type",
        alias_type="slang",  # Invalid
        normalized_text="invalid type",
    )
    db_session.add(invalid_alias)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()


@pytest.mark.asyncio
async def test_topic_alias_cascade_delete(db_session: AsyncSession, seeded_test_env: Topic):
    """Verify deleting Topic cascades and deletes all associated TopicAlias records."""
    alias = TopicAlias(
        id="alias_cascade_001",
        topic_id=seeded_test_env.id,
        language="te-IN",
        alias_text="వర్గ సమీకరణాలు",
        alias_type="title",
        normalized_text="వర్గ సమీకరణాలు",
    )
    db_session.add(alias)
    await db_session.commit()

    # Verify alias exists
    res = await db_session.execute(select(TopicAlias).where(TopicAlias.id == "alias_cascade_001"))
    assert res.scalar_one_or_none() is not None

    # Delete parent Topic
    await db_session.delete(seeded_test_env)
    await db_session.commit()

    # Verify alias was cascade deleted
    res_after = await db_session.execute(select(TopicAlias).where(TopicAlias.id == "alias_cascade_001"))
    assert res_after.scalar_one_or_none() is None


@pytest.mark.asyncio
async def test_topic_alias_duplicate_prevention(db_session: AsyncSession, seeded_test_env: Topic):
    """Verify uq_topic_alias_lang_norm prevents duplicate aliases for same topic, language, and normalized text."""
    alias1 = TopicAlias(
        id="alias_dup_1",
        topic_id=seeded_test_env.id,
        language="tanglish",
        alias_text="vargasameekaranalu",
        alias_type="transliteration",
        normalized_text="vargasameekaranalu",
    )
    db_session.add(alias1)
    await db_session.commit()

    # Attempt inserting identical (topic_id, language, normalized_text)
    alias2 = TopicAlias(
        id="alias_dup_2",
        topic_id=seeded_test_env.id,
        language="tanglish",
        alias_text="VargaSameekaranalu",
        alias_type="title",
        normalized_text="vargasameekaranalu",  # Matches alias1
    )
    db_session.add(alias2)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()


@pytest.mark.asyncio
async def test_topic_alias_indexes_exist(db_session: AsyncSession):
    """Verify indexes idx_aliases_norm_lang and idx_aliases_topic exist."""
    res = await db_session.execute(text("PRAGMA index_list(topic_aliases);"))
    index_names = {row[1] for row in res.fetchall()}
    assert "idx_aliases_norm_lang" in index_names
    assert "idx_aliases_topic" in index_names


# ============================================================================
# 2. Expanded Topic Model (Telugu Title & Concept Summary Validation)
# ============================================================================

@pytest.mark.asyncio
async def test_topic_telugu_title_persistence(db_session: AsyncSession, seeded_test_env: Topic):
    """Verify chapter_title_telugu persistence and retrieval."""
    assert seeded_test_env.chapter_title_telugu == "వర్గ సమీకరణాలు"

    # Update title
    seeded_test_env.chapter_title_telugu = "వర్గ సమీకరణములు (నూతన సిలబస్)"
    await db_session.commit()

    stmt = select(Topic).where(Topic.id == seeded_test_env.id)
    res = await db_session.execute(stmt)
    updated = res.scalar_one()
    assert updated.chapter_title_telugu == "వర్గ సమీకరణములు (నూతన సిలబస్)"


def test_topic_concept_summary_json_validation():
    """Verify validate_concept_summary() on Topic model."""
    topic = Topic(
        id="top_val_test",
        source_id="src_1",
        subject_id="subj_1",
        grade_or_year=10,
        chapter_number=1,
        chapter_title="Test Topic",
        learning_objectives_json='["Objective 1"]',
    )
    # 1. Null concept summary returns None
    assert topic.validate_concept_summary() is None

    # 2. Valid concept summary returns parsed list of dicts
    topic.concept_summary_json = json.dumps([
        {"concept": "Definition", "summary": "Core scientific definition."},
        {"concept": "Application", "summary": "Real-world engineering application."},
    ])
    validated = topic.validate_concept_summary()
    assert len(validated) == 2
    assert validated[0]["concept"] == "Definition"

    # 3. Invalid JSON string raises ValueError
    topic.concept_summary_json = "{bad_json"
    with pytest.raises(ValueError, match="invalid JSON"):
        topic.validate_concept_summary()

    # 4. JSON not a list raises ValueError
    topic.concept_summary_json = json.dumps({"concept": "Single object not list"})
    with pytest.raises(ValueError, match="JSON array"):
        topic.validate_concept_summary()

    # 5. List with non-dict items raises ValueError
    topic.concept_summary_json = json.dumps(["string item instead of dict"])
    with pytest.raises(ValueError, match="JSON object/dict"):
        topic.validate_concept_summary()


# ============================================================================
# 3. Database Migration & Idempotency Tests
# ============================================================================

@pytest.mark.asyncio
async def test_fresh_database_initialization(tmp_path):
    """Verify fresh database initialization creates all tables including topic_aliases and expanded topic columns."""
    db_file = tmp_path / "fresh_test.db"
    test_db_url = f"sqlite+aiosqlite:///{db_file}"
    engine = create_async_engine(test_db_url)

    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA foreign_keys=ON;"))
        from backend.app.db.models import Base
        await conn.run_sync(Base.metadata.create_all)
        await ensure_additive_migrations(conn)

        # Verify tables exist
        res = await conn.execute(text("SELECT name FROM sqlite_master WHERE type='table';"))
        tables = {row[0] for row in res.fetchall()}
        assert "topic_aliases" in tables
        assert "topics" in tables

        # Verify topic columns
        res_cols = await conn.execute(text("PRAGMA table_info(topics);"))
        topic_cols = {row[1] for row in res_cols.fetchall()}
        assert "chapter_title_telugu" in topic_cols
        assert "concept_summary_json" in topic_cols

    await engine.dispose()


@pytest.mark.asyncio
async def test_existing_database_migration_additive_safety(tmp_path):
    """
    Verify additive migration against an existing database created under an older schema.
    Ensures existing data in students, topics, conversation sessions, and quizzes is preserved.
    """
    db_file = tmp_path / "existing_test.db"
    test_db_url = f"sqlite+aiosqlite:///{db_file}"
    engine = create_async_engine(test_db_url)

    # 1. Simulate legacy database schema without topic_aliases, chapter_title_telugu, concept_summary_json
    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA foreign_keys=OFF;"))
        await conn.execute(text("""
        CREATE TABLE students (
            id VARCHAR(36) PRIMARY KEY,
            nickname VARCHAR(50) NOT NULL,
            education_level VARCHAR(20) NOT NULL,
            grade_or_year INTEGER NOT NULL,
            group_stream VARCHAR(10),
            preferred_language VARCHAR(10) NOT NULL,
            recovery_code_hash VARCHAR(128) NOT NULL,
            parent_acknowledged INTEGER DEFAULT 0 NOT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL
        );
        """))
        await conn.execute(text("""
        CREATE TABLE curriculum_sources (
            id VARCHAR(36) PRIMARY KEY,
            board_or_state VARCHAR(50) NOT NULL,
            academic_year VARCHAR(20) NOT NULL,
            textbook_title VARCHAR(150) NOT NULL,
            textbook_edition VARCHAR(50) NOT NULL,
            publication_source VARCHAR(150) NOT NULL,
            document_ref VARCHAR(100) NOT NULL
        );
        """))
        await conn.execute(text("""
        CREATE TABLE subjects (
            id VARCHAR(36) PRIMARY KEY,
            name VARCHAR(50) NOT NULL,
            education_level VARCHAR(20) NOT NULL,
            group_stream VARCHAR(10)
        );
        """))
        await conn.execute(text("""
        CREATE TABLE topics (
            id VARCHAR(36) PRIMARY KEY,
            source_id VARCHAR(36) NOT NULL,
            subject_id VARCHAR(36) NOT NULL,
            grade_or_year INTEGER NOT NULL,
            chapter_number INTEGER NOT NULL,
            chapter_title VARCHAR(150) NOT NULL,
            section_name VARCHAR(150),
            verified_formulas_json TEXT,
            learning_objectives_json TEXT NOT NULL
        );
        """))
        await conn.execute(text("""
        CREATE TABLE conversation_sessions (
            id VARCHAR(36) PRIMARY KEY,
            student_id VARCHAR(36) NOT NULL,
            active_subject VARCHAR(50) NOT NULL,
            active_topic VARCHAR(100) NOT NULL,
            is_paused INTEGER DEFAULT 0 NOT NULL,
            started_at DATETIME NOT NULL,
            ended_at DATETIME
        );
        """))
        await conn.execute(text("""
        CREATE TABLE quizzes (
            id VARCHAR(36) PRIMARY KEY,
            student_id VARCHAR(36) NOT NULL,
            topic_id VARCHAR(36) NOT NULL,
            difficulty VARCHAR(20) NOT NULL,
            score_percentage FLOAT NOT NULL,
            status VARCHAR(20) NOT NULL,
            created_at DATETIME NOT NULL
        );
        """))

        # Seed existing data
        await conn.execute(text("""
        INSERT INTO students (id, nickname, education_level, grade_or_year, group_stream, preferred_language, recovery_code_hash, created_at, updated_at)
        VALUES ('stu_legacy_001', 'Arjun', 'school', 10, NULL, 'te-IN', 'hash_rec', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP);
        """))
        await conn.execute(text("""
        INSERT INTO curriculum_sources (id, board_or_state, academic_year, textbook_title, textbook_edition, publication_source, document_ref)
        VALUES ('src_leg', 'NCERT', '2024', 'Science 10', 'Ed 1', 'Pub', 'Ref');
        """))
        await conn.execute(text("""
        INSERT INTO subjects (id, name, education_level, group_stream)
        VALUES ('subj_leg', 'Science', 'school', NULL);
        """))
        await conn.execute(text("""
        INSERT INTO topics (id, source_id, subject_id, grade_or_year, chapter_number, chapter_title, learning_objectives_json)
        VALUES ('top_leg_001', 'src_leg', 'subj_leg', 10, 1, 'Light', '["Learn light"]');
        """))
        await conn.execute(text("""
        INSERT INTO conversation_sessions (id, student_id, active_subject, active_topic, started_at)
        VALUES ('sess_leg_001', 'stu_legacy_001', 'Science', 'Light', CURRENT_TIMESTAMP);
        """))
        await conn.execute(text("""
        INSERT INTO quizzes (id, student_id, topic_id, difficulty, score_percentage, status, created_at)
        VALUES ('quiz_leg_001', 'stu_legacy_001', 'top_leg_001', 'medium', 80.0, 'completed', CURRENT_TIMESTAMP);
        """))

    # 2. Run additive migrations on the existing database
    async with engine.begin() as conn:
        await ensure_additive_migrations(conn)

    # 3. Verify data preservation and schema evolution
    async with engine.begin() as conn:
        # Verify existing student intact
        s_res = await conn.execute(text("SELECT id, nickname FROM students WHERE id='stu_legacy_001';"))
        student = s_res.fetchone()
        assert student[0] == "stu_legacy_001"
        assert student[1] == "Arjun"

        # Verify existing topic intact
        t_res = await conn.execute(text("SELECT id, chapter_title FROM topics WHERE id='top_leg_001';"))
        topic = t_res.fetchone()
        assert topic[0] == "top_leg_001"
        assert topic[1] == "Light"

        # Verify existing session and quiz intact
        q_res = await conn.execute(text("SELECT id, score_percentage FROM quizzes WHERE id='quiz_leg_001';"))
        quiz = q_res.fetchone()
        assert quiz[0] == "quiz_leg_001"
        assert quiz[1] == 80.0

        # Verify new columns added
        res_cols = await conn.execute(text("PRAGMA table_info(topics);"))
        topic_cols = {row[1] for row in res_cols.fetchall()}
        assert "chapter_title_telugu" in topic_cols
        assert "concept_summary_json" in topic_cols

        # Verify topic_aliases table exists and works
        res_tbl = await conn.execute(text("SELECT name FROM sqlite_master WHERE type='table' AND name='topic_aliases';"))
        assert res_tbl.scalar_one_or_none() == "topic_aliases"

        # Test inserting an alias into the migrated database
        await conn.execute(text("""
        INSERT INTO topic_aliases (id, topic_id, language, alias_text, alias_type, normalized_text, created_at)
        VALUES ('alias_leg_001', 'top_leg_001', 'te-IN', 'కాంతి', 'title', 'కాంతి', CURRENT_TIMESTAMP);
        """))
        a_res = await conn.execute(text("SELECT alias_text FROM topic_aliases WHERE id='alias_leg_001';"))
        assert a_res.fetchone()[0] == "కాంతి"

    await engine.dispose()


@pytest.mark.asyncio
async def test_repeated_migration_execution_idempotency(tmp_path):
    """Verify running ensure_additive_migrations multiple times is completely idempotent."""
    db_file = tmp_path / "idempotent_test.db"
    test_db_url = f"sqlite+aiosqlite:///{db_file}"
    engine = create_async_engine(test_db_url)

    from backend.app.db.models import Base
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # Execute migration 3 times back-to-back
        await ensure_additive_migrations(conn)
        await ensure_additive_migrations(conn)
        await ensure_additive_migrations(conn)

        # Confirm table still exists and indexes are healthy
        res = await conn.execute(text("PRAGMA index_list(topic_aliases);"))
        idx_names = {row[1] for row in res.fetchall()}
        assert "idx_aliases_norm_lang" in idx_names
        assert "idx_aliases_topic" in idx_names

    await engine.dispose()


# ============================================================================
# 4. Curriculum Knowledge Expansion & Coverage Report Tests
# ============================================================================

@pytest.mark.asyncio
async def test_curriculum_coverage_report_structure(db_session: AsyncSession, seeded_test_env: Topic):
    """Verify generate_curriculum_coverage_report returns accurate metrics and separates verified from pending."""
    report = await generate_curriculum_coverage_report(db_session)

    assert "summary" in report
    assert "verified_coverage" in report
    assert "pending_coverage" in report

    summ = report["summary"]
    assert summ["total_sources"] >= 1
    assert summ["total_subjects"] >= 1
    assert summ["total_topics"] >= 1
    assert summ["seeded_subject_nodes"] >= 1
    assert summ["pending_subject_nodes"] >= 1

    # Verify formatting output
    table_text = format_coverage_table(report)
    assert "# Curriculum Coverage Matrix" in table_text
    assert "VERIFIED" in table_text
    assert "PENDING CURRICULUM CONTENT" in table_text


@pytest.mark.asyncio
async def test_curriculum_seeds_content_integrity():
    """Verify all VERIFIED_TOPICS and VERIFIED_ALIASES in seed data conform to strict schema rules."""
    assert len(VERIFIED_TOPICS) >= 15
    assert len(VERIFIED_ALIASES) >= 100

    topic_ids = {t["id"] for t in VERIFIED_TOPICS}

    for topic in VERIFIED_TOPICS:
        assert topic["grade_or_year"] in [1, 2, 8, 9, 10]
        assert len(topic["chapter_title"]) > 0
        assert topic["chapter_title_telugu"] is not None and len(topic["chapter_title_telugu"]) > 0
        assert topic["source_id"] in ["src_ncert_school_2024", "src_scert_telangana_2024", "src_telugu_akademi_inter_2024"]

        # Learning objectives must be valid non-empty JSON list
        objs = json.loads(topic["learning_objectives_json"])
        assert isinstance(objs, list) and len(objs) > 0

        # Concept summary must be valid non-empty JSON list of objects
        concepts = json.loads(topic["concept_summary_json"])
        assert isinstance(concepts, list) and len(concepts) > 0
        for c in concepts:
            assert "concept" in c and "summary" in c

        # Formulas can be None (biology) or valid JSON list
        if topic["verified_formulas_json"] is not None:
            forms = json.loads(topic["verified_formulas_json"])
            assert isinstance(forms, list) and len(forms) > 0

    # Verify all aliases reference valid topic IDs
    for alias in VERIFIED_ALIASES:
        assert alias["topic_id"] in topic_ids
        assert alias["language"] in ["en-IN", "te-IN", "tanglish"]
        assert alias["alias_type"] in ["title", "synonym", "concept", "transliteration"]
        assert len(alias["normalized_text"]) > 0
