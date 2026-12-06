"""
Phase 6.5C Step 2: Durable Database Concurrency Hardening Tests.

Exercises isolated temporary WAL-mode SQLite databases and mocked PostgreSQL
dialect compilation for:
1. Simultaneous writes to the same learner misconception.
2. Concurrent learner preference creation & disjoint partial updates.
3. Concurrent learning progress updates.
4. Duplicate voice evaluation submissions & atomic recovery.
5. Concurrent logout / JWT revocation.
6. Full transaction rollback on simulated database errors.
7. PostgreSQL dialect SQL compilation (ON CONFLICT & SELECT ... FOR UPDATE).
"""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from sqlalchemy import func, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from backend.app.api.routes.auth import login_student  # noqa: F401
from backend.app.api.routes.tutor import is_duplicate_answer_unique_violation
from backend.app.api.routes.voice import commit_cognitive_turn_atomic, commit_evaluation_and_memory_atomic
from backend.app.api.security import create_access_token, get_db
from backend.app.db.models import (
    Base,
    ConversationSession,
    CurriculumSource,
    EvaluationResult,
    LearnerPreference,
    LearningProgress,
    Quiz,
    QuizQuestion,
    RefreshToken,
    RevokedToken,
    Student,
    StudentAnswer,
    StudentMisconception,
    Subject,
    Topic,
)
from backend.app.main import app
from backend.app.services.learner_memory_service import LearnerMemoryService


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


async def _create_isolated_wal_engine(db_path: Path):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA journal_mode=WAL;"))
        await conn.execute(text("PRAGMA foreign_keys=ON;"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text(CREATE_AUDIO_TRIGGER_SQL))
    return engine


async def _seed_baseline_entities(session_maker, *, with_quiz: bool = False):
    now = datetime.now(timezone.utc)
    async with session_maker() as session:
        async with session.begin():
            session.add(
                Student(
                    id="std_conc_1",
                    nickname="Kavya",
                    education_level="school",
                    grade_or_year=10,
                    preferred_language="te-IN",
                    recovery_code_hash="hash_1",
                    parent_acknowledged=1,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                CurriculumSource(
                    id="src_ncert",
                    board_or_state="NCERT",
                    academic_year="2024",
                    textbook_title="Science 10",
                    textbook_edition="1st",
                    publication_source="NCERT",
                    document_ref="DOC-1",
                )
            )
            session.add(Subject(id="sub_phy", name="Science", education_level="school"))
            session.add(
                Topic(
                    id="top_quad",
                    source_id="src_ncert",
                    subject_id="sub_phy",
                    grade_or_year=10,
                    chapter_number=4,
                    chapter_title="Quadratic Equations",
                    learning_objectives_json='["Find roots"]',
                )
            )
            if with_quiz:
                session.add(
                    ConversationSession(
                        id="sess_voice_1",
                        student_id="std_conc_1",
                        active_subject="Science",
                        active_topic="Quadratic Equations",
                        remediation_count=0,
                        is_paused=0,
                        started_at=now,
                    )
                )
                session.add(
                    Quiz(
                        id="quiz_voice_1",
                        session_id="sess_voice_1",
                        student_id="std_conc_1",
                        topic_id="top_quad",
                        difficulty="medium",
                        score_percentage=0.0,
                        status="in_progress",
                        created_at=now,
                    )
                )
                session.add(
                    QuizQuestion(
                        id="qq_voice_1",
                        quiz_id="quiz_voice_1",
                        student_id="std_conc_1",
                        question_text="What is the discriminant?",
                        expected_answer="b^2 - 4ac",
                        hint="Inside the square root",
                        difficulty="medium",
                    )
                )


async def _assert_sqlite_integrity(engine):
    async with engine.connect() as conn:
        integ = [r[0] for r in (await conn.execute(text("PRAGMA integrity_check;"))).fetchall()]
        assert integ == ["ok"]
        fk_rows = (await conn.execute(text("PRAGMA foreign_key_check;"))).fetchall()
        assert fk_rows == []


@pytest.mark.asyncio
async def test_simultaneous_writes_same_learner_misconception(tmp_path):
    engine = await _create_isolated_wal_engine(tmp_path / "misc_conc.db")
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        await _seed_baseline_entities(maker)

        async def _write_misc(idx: int):
            for attempt in range(3):
                try:
                    async with maker() as s:
                        async with s.begin():
                            await LearnerMemoryService.record_or_update_misconception(
                                db=s,
                                student_id="std_conc_1",
                                topic_id="top_quad",
                                misconception_text="Sign error in discriminant: used b^2 + 4ac instead of b^2 - 4ac.",
                                student_answer_text=f"attempt_{idx}: b^2 + 4ac",
                            )
                    return
                except Exception as exc:
                    if "locked" in str(exc).lower() and attempt < 2:
                        await asyncio.sleep(0.02 * (2 ** attempt))
                        continue
                    raise

        await asyncio.gather(_write_misc(1), _write_misc(2))

        async with maker() as s:
            rows = (
                await s.execute(
                    select(StudentMisconception).where(
                        StudentMisconception.student_id == "std_conc_1",
                        StudentMisconception.topic_id == "top_quad",
                    )
                )
            ).scalars().all()
            assert len(rows) == 1
            assert rows[0].occurrence_count == 2
            assert rows[0].status == "active"
            assert sorted(rows[0].evidence_snippets) == ["attempt_1: b^2 + 4ac", "attempt_2: b^2 + 4ac"]

        await _assert_sqlite_integrity(engine)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_learner_preference_creation_and_partial_updates(tmp_path):
    engine = await _create_isolated_wal_engine(tmp_path / "pref_conc.db")
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        await _seed_baseline_entities(maker)

        async def _update_pref(prefs: dict):
            for attempt in range(3):
                try:
                    async with maker() as s:
                        async with s.begin():
                            return await LearnerMemoryService.update_learner_preferences(
                                db=s,
                                student_id="std_conc_1",
                                prefs=prefs,
                                is_explicit=True,
                            )
                except Exception as exc:
                    if "locked" in str(exc).lower() and attempt < 2:
                        await asyncio.sleep(0.02 * (2 ** attempt))
                        continue
                    raise

        # Simultaneous disjoint partial updates on brand-new preference row
        r1, r2 = await asyncio.gather(
            _update_pref({"preferred_language": "en-IN"}),
            _update_pref({"explanation_depth": "concise"}),
        )
        assert r1["student_id"] == "std_conc_1"
        assert r2["student_id"] == "std_conc_1"

        async with maker() as s:
            pref_rows = (
                await s.execute(
                    select(LearnerPreference).where(LearnerPreference.student_id == "std_conc_1")
                )
            ).scalars().all()
            assert len(pref_rows) == 1
            # Both disjoint fields must be preserved cleanly without overwriting each other!
            assert pref_rows[0].preferred_language == "en-IN"
            assert pref_rows[0].explanation_depth == "concise"
            assert pref_rows[0].is_explicit == 1

        await _assert_sqlite_integrity(engine)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_learning_progress_updates_prevent_lost_increments(tmp_path):
    engine = await _create_isolated_wal_engine(tmp_path / "prog_conc.db")
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        await _seed_baseline_entities(maker)

        async def _update_prog(score_val: float):
            for attempt in range(3):
                try:
                    async with maker() as s:
                        async with s.begin():
                            return await LearnerMemoryService.upsert_learning_progress(
                                db=s,
                                student_id="std_conc_1",
                                topic_id="top_quad",
                                new_mastery=0.65,
                                score=score_val,
                                is_correct=True,
                                has_active_misconceptions=False,
                            )
                except Exception as exc:
                    if "locked" in str(exc).lower() and attempt < 2:
                        await asyncio.sleep(0.02 * (2 ** attempt))
                        continue
                    raise

        await asyncio.gather(_update_prog(0.9), _update_prog(0.85))

        async with maker() as s:
            prog_rows = (
                await s.execute(
                    select(LearningProgress).where(
                        LearningProgress.student_id == "std_conc_1",
                        LearningProgress.topic_id == "top_quad",
                    )
                )
            ).scalars().all()
            assert len(prog_rows) == 1
            assert prog_rows[0].practice_count == 2
            assert prog_rows[0].successful_recalls == 2
            assert prog_rows[0].mastery_score == 0.65

        await _assert_sqlite_integrity(engine)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_duplicate_voice_evaluation_submissions_recover_atomically(tmp_path, monkeypatch):
    engine = await _create_isolated_wal_engine(tmp_path / "voice_dup.db")
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr("backend.app.api.routes.voice.async_session_maker", maker)
    try:
        await _seed_baseline_entities(maker, with_quiz=True)

        async def _submit(turn_id: str, ans_text: str):
            return await commit_evaluation_and_memory_atomic(
                student_id="std_conc_1",
                session_id="sess_voice_1",
                turn_id=turn_id,
                user_message=ans_text,
                eval_res={
                    "is_correct": False,
                    "score": 0.2,
                    "misconception": "Used b^2 + 4ac instead of b^2 - 4ac",
                    "feedback": "Check the sign before 4ac.",
                },
                perf_data={"new_mastery": 0.41},
                pending_quiz_meta={
                    "question_id": "qq_voice_1",
                    "quiz_id": "quiz_voice_1",
                    "topic_id": "top_quad",
                    "question_text": "What is the discriminant?",
                },
                explicit_topic_id="top_quad",
                fallback_mastery=0.5,
            )

        res1, res2 = await asyncio.gather(
            _submit("turn_v1", "b^2 + 4ac"),
            _submit("turn_v2", "b^2 + 4ac"),
        )
        assert res1 is False and res2 is False

        async with maker() as s:
            answers = (await s.execute(select(StudentAnswer))).scalars().all()
            evals = (await s.execute(select(EvaluationResult))).scalars().all()
            progs = (await s.execute(select(LearningProgress))).scalars().all()
            miscs = (await s.execute(select(StudentMisconception))).scalars().all()
            sess_row = await s.get(ConversationSession, "sess_voice_1")

            assert len(answers) == 1
            assert len(evals) == 1
            assert len(progs) == 1 and progs[0].practice_count == 1
            assert len(miscs) == 1 and miscs[0].occurrence_count == 1
            assert sess_row is not None and sess_row.remediation_count == 1

        # Concurrent cognitive session auto-create should also stay atomic
        await asyncio.gather(
            commit_cognitive_turn_atomic(
                student_id="std_conc_1",
                session_id="sess_auto_shared",
                turn_id="turn_a1",
                user_message="Hello",
                agent_response="Hi",
                spoken_response="Hi",
                agent_name="TeacherAgent",
                intent="DIRECT_TEACHING",
            ),
            commit_cognitive_turn_atomic(
                student_id="std_conc_1",
                session_id="sess_auto_shared",
                turn_id="turn_a2",
                user_message="Explain",
                agent_response="Sure",
                spoken_response="Sure",
                agent_name="TeacherAgent",
                intent="DIRECT_TEACHING",
            ),
        )
        async with maker() as s:
            sess_count = (
                await s.execute(
                    select(func.count(ConversationSession.id)).where(
                        ConversationSession.id == "sess_auto_shared"
                    )
                )
            ).scalar_one()
            assert sess_count == 1

        await _assert_sqlite_integrity(engine)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_logout_revocation_is_idempotent(tmp_path):
    engine = await _create_isolated_wal_engine(tmp_path / "logout_conc.db")
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        await _seed_baseline_entities(maker)
        now = datetime.now(timezone.utc)
        raw_refresh = "rt_concurrent_logout_test_token"
        from backend.app.services.token_service import hash_token

        async with maker() as s:
            async with s.begin():
                s.add(
                    RefreshToken(
                        id="rt_row_1",
                        family_id="fam_logout_1",
                        student_id="std_conc_1",
                        token_hash=hash_token(raw_refresh),
                        jti="rt_jti_1",
                        is_revoked=0,
                        issued_at=now,
                        expires_at=now.replace(year=now.year + 1),
                    )
                )

        access_token, access_jti = create_access_token("std_conc_1")

        async def _override_get_db():
            async with maker() as session:
                try:
                    yield session
                except Exception:
                    await session.rollback()
                    raise
                finally:
                    await session.close()

        app.dependency_overrides[get_db] = _override_get_db
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://localhost:8000") as client:
                headers = {"Authorization": f"Bearer {access_token}"}
                client.cookies.set("refresh_token", raw_refresh)
                r1, r2 = await asyncio.gather(
                    client.post("/api/v1/auth/logout", headers=headers),
                    client.post("/api/v1/auth/logout", headers=headers),
                )
            assert r1.status_code == 200
            assert r2.status_code == 200
        finally:
            app.dependency_overrides.clear()

        async with maker() as s:
            revoked = (
                await s.execute(select(RevokedToken).where(RevokedToken.jti == access_jti))
            ).scalars().all()
            assert len(revoked) == 1
            rt_row = await s.get(RefreshToken, "rt_row_1")
            assert rt_row is not None and rt_row.is_revoked == 1

        await _assert_sqlite_integrity(engine)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_transaction_rollback_after_simulated_database_error(tmp_path, monkeypatch):
    engine = await _create_isolated_wal_engine(tmp_path / "rollback_err.db")
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr("backend.app.api.routes.voice.async_session_maker", maker)
    try:
        await _seed_baseline_entities(maker, with_quiz=True)

        async def _explode_on_progress(*args, **kwargs):
            raise RuntimeError("Simulated mid-transaction DB failure")

        monkeypatch.setattr(
            LearnerMemoryService,
            "upsert_learning_progress",
            _explode_on_progress,
        )

        with pytest.raises(RuntimeError, match="Simulated mid-transaction DB failure"):
            await commit_evaluation_and_memory_atomic(
                student_id="std_conc_1",
                session_id="sess_voice_1",
                turn_id="turn_err",
                user_message="b^2 + 4ac",
                eval_res={
                    "is_correct": False,
                    "score": 0.1,
                    "misconception": "Sign confusion",
                    "feedback": "Try again.",
                },
                perf_data={"new_mastery": 0.35},
                pending_quiz_meta={
                    "question_id": "qq_voice_1",
                    "quiz_id": "quiz_voice_1",
                    "topic_id": "top_quad",
                    "question_text": "What is the discriminant?",
                },
                explicit_topic_id="top_quad",
                fallback_mastery=0.5,
            )

        # Entire transaction (StudentAnswer, EvaluationResult, StudentMisconception, Quiz, Session) must roll back cleanly
        async with maker() as s:
            assert (await s.execute(select(func.count(StudentAnswer.id)))).scalar_one() == 0
            assert (await s.execute(select(func.count(EvaluationResult.id)))).scalar_one() == 0
            assert (await s.execute(select(func.count(StudentMisconception.id)))).scalar_one() == 0
            assert (await s.execute(select(func.count(LearningProgress.id)))).scalar_one() == 0
            q_row = await s.get(Quiz, "quiz_voice_1")
            sess_row = await s.get(ConversationSession, "sess_voice_1")
            assert q_row is not None and q_row.status == "in_progress"
            assert sess_row is not None and sess_row.remediation_count == 0

        await _assert_sqlite_integrity(engine)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_postgresql_dialect_sql_compilation_for_atomic_upserts():
    """
    Verify PostgreSQL dialect compiles ON CONFLICT DO UPDATE / DO NOTHING and FOR UPDATE
    statements cleanly without requiring a live PostgreSQL server.
    """
    mock_pg_session = AsyncMock(spec=AsyncSession)
    mock_pg_bind = MagicMock()
    mock_pg_bind.dialect = postgresql.dialect()
    mock_pg_session.bind = mock_pg_bind
    mock_pg_session.sync_session = MagicMock()

    compiled_sqls = []

    async def _capture_execute(stmt, *args, **kwargs):
        sql_str = str(stmt.compile(dialect=postgresql.dialect()))
        compiled_sqls.append(sql_str)
        res = MagicMock()
        if "SELECT" in sql_str and "student_misconceptions" in sql_str:
            res.scalar_one.return_value = StudentMisconception(
                id="misc_pg_1",
                student_id="std_pg",
                topic_id="top_pg",
                concept_key="sign_error",
                title="Sign error",
                description="Sign error",
                category="sign_error",
                occurrence_count=2,
                evidence_snippets_json='["ans"]',
                status="active",
                confidence_score=0.85,
                first_detected_at=datetime.now(timezone.utc),
                last_observed_at=datetime.now(timezone.utc),
            )
        elif "SELECT" in sql_str and "learning_progress" in sql_str:
            res.scalar_one.return_value = LearningProgress(
                id="prog_pg_1",
                student_id="std_pg",
                topic_id="top_pg",
                mastery_score=0.7,
                practice_count=2,
                needs_revision=0,
                retention_interval_days=1,
                successful_recalls=1,
            )
        return res

    mock_pg_session.execute.side_effect = _capture_execute
    mock_pg_session.flush = AsyncMock()

    await LearnerMemoryService.record_or_update_misconception(
        db=mock_pg_session,
        student_id="std_pg",
        topic_id="top_pg",
        misconception_text="Sign error",
        student_answer_text="ans",
    )
    await LearnerMemoryService.upsert_learning_progress(
        db=mock_pg_session,
        student_id="std_pg",
        topic_id="top_pg",
        new_mastery=0.7,
        score=0.9,
        is_correct=True,
        has_active_misconceptions=False,
    )

    assert any("ON CONFLICT (student_id, topic_id, concept_key) DO UPDATE" in s for s in compiled_sqls)
    assert any("ON CONFLICT (student_id, topic_id) DO UPDATE" in s for s in compiled_sqls)
    assert any("FOR UPDATE" in s for s in compiled_sqls)

    # Also verify PostgreSQL SQLSTATE 23505 classifier recognizes duplicate answer constraint
    pg_orig = MagicMock()
    pg_orig.pgcode = "23505"
    pg_orig.diag.constraint_name = "uq_answer_question_student"
    pg_orig.diag.table_name = "student_answers"
    assert is_duplicate_answer_unique_violation(IntegrityError("INSERT", {}, pg_orig)) is True
