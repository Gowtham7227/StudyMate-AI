import asyncio
import datetime
from datetime import timezone
import json
import sqlite3
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import httpx
from sqlalchemy import select, func, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession

import tempfile
import os
from backend.app.main import app
from backend.app.api.security import create_access_token, get_db
from backend.app.api.routes.tutor import is_duplicate_answer_unique_violation
from backend.app.db.models import Base
from backend.app.db.models.student import Student
from backend.app.db.models.curriculum import CurriculumSource, Subject, Topic
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.quiz import Quiz, QuizQuestion, StudentAnswer, EvaluationResult
from backend.app.db.models.progress import LearningProgress
from backend.app.agents.quiz import QuizQuestionSchema
from backend.app.agents.evaluation import EvaluationResultSchema
from backend.app.services.llm_service import LLMResponse, TokenUsage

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

def dynamic_llm_handler(*args, **kwargs):
    """Dynamic LLM mock returning structured responses matching requesting agent."""
    prompt = ""
    if args:
        prompt = str(args[0])
    for v in kwargs.values():
        prompt += " " + str(v)
    prompt_lower = prompt.lower()

    if "evaluation" in prompt_lower or "evaluate" in prompt_lower or "score" in prompt_lower:
        return LLMResponse(
            content='{"is_correct": false, "score": 0.0, "misconception": "Wrong formula", "feedback": "Incorrect. Discriminant is b^2 - 4ac."}',
            parsed_json=EvaluationResultSchema(
                is_correct=False,
                score=0.0,
                misconception="Wrong formula",
                feedback="Incorrect. Discriminant is b^2 - 4ac.",
            ),
            usage=TokenUsage(total_tokens=25),
            model="gemini-3.5-flash-lite",
            latency_ms=50.0,
        )
    elif "quiz" in prompt_lower or "question" in prompt_lower:
        return LLMResponse(
            content='{"question_text": "What is the discriminant formula?", "expected_answer": "b^2 - 4ac", "hint": "4ac", "difficulty": "easy"}',
            parsed_json=QuizQuestionSchema(
                question_text="What is the discriminant formula?",
                expected_answer="b^2 - 4ac",
                hint="4ac",
                difficulty="easy",
            ),
            usage=TokenUsage(total_tokens=25),
            model="gemini-3.5-flash-lite",
            latency_ms=50.0,
        )
    return LLMResponse(
        content="సరియైన వివరణ: వర్గ సమీకరణ విచక్షణి b^2 - 4ac.",
        usage=TokenUsage(total_tokens=30),
        model="gemini-3.5-flash-lite",
        latency_ms=50.0,
    )


@pytest.fixture
async def concurrency_engine():
    """Isolated file-based SQLite engine with WAL mode and foreign keys for genuine multi-connection concurrency."""
    temp_dir = tempfile.mkdtemp()
    db_path = os.path.join(temp_dir, "test_concurrency.db")
    db_url = f"sqlite+aiosqlite:///{db_path}"

    engine = create_async_engine(
        db_url,
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA journal_mode=WAL;"))
        await conn.execute(text("PRAGMA foreign_keys=ON;"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text(CREATE_AUDIO_TRIGGER_SQL))
        await conn.execute(text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_answer_question_student ON student_answers (question_id, student_id);"
        ))
    yield engine
    await engine.dispose()
    try:
        for f in [db_path, f"{db_path}-wal", f"{db_path}-shm"]:
            if os.path.exists(f):
                os.remove(f)
        os.rmdir(temp_dir)
    except Exception:
        pass


@pytest.fixture
def concurrency_session_maker(concurrency_engine):
    return async_sessionmaker(
        concurrency_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )


@pytest.fixture
async def setup_curriculum(concurrency_session_maker):
    async with concurrency_session_maker() as session:
        src = CurriculumSource(
            id="src_conc_01",
            board_or_state="NCERT",
            academic_year="2024-25",
            textbook_title="Class 10 Mathematics",
            textbook_edition="2024",
            publication_source="NCERT",
            document_ref="REF-M10",
        )
        sub = Subject(
            id="sub_conc_math",
            name="Mathematics",
            education_level="school",
            group_stream=None,
        )
        top = Topic(
            id="top_conc_quad",
            source_id="src_conc_01",
            subject_id="sub_conc_math",
            grade_or_year=10,
            chapter_number=4,
            chapter_title="Quadratic Equations",
            verified_formulas_json="b^2 - 4ac",
            learning_objectives_json='["Discriminant"]',
        )
        session.add_all([src, sub, top])
        await session.commit()
    return top


@pytest.fixture
async def student_a(concurrency_session_maker):
    async with concurrency_session_maker() as session:
        st = Student(
            id="std_conc_a",
            nickname="Ravi",
            education_level="school",
            grade_or_year=10,
            group_stream=None,
            preferred_language="te-IN",
            recovery_code_hash="hash_a",
        )
        session.add(st)
        await session.commit()
    return st


@pytest.fixture
async def student_b(concurrency_session_maker):
    async with concurrency_session_maker() as session:
        st = Student(
            id="std_conc_b",
            nickname="Sita",
            education_level="school",
            grade_or_year=10,
            group_stream=None,
            preferred_language="te-IN",
            recovery_code_hash="hash_b",
        )
        session.add(st)
        await session.commit()
    return st


@pytest.fixture
def concurrent_client(concurrency_session_maker):
    """
    HTTP client configured so each concurrent request receives its own AsyncSession
    connected to the shared in-memory database engine, matching production behavior.
    """
    async def override_get_db():
        async with concurrency_session_maker() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db

    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(side_effect=dynamic_llm_handler)
    app.state.llm_service = mock_llm

    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://test")
    yield client
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_concurrent_identical_submissions_same_session(
    concurrent_client, concurrency_session_maker, student_a, setup_curriculum
):
    """
    Test 1: asyncio.gather() sending two identical answer submissions to the same session & active question.
    Verify: exactly 1 StudentAnswer row created in DB, remediation_count incremented at most once,
    both HTTP responses are 200 OK with valid response text.
    """
    token, _ = create_access_token(student_a.id)
    headers = {"Authorization": f"Bearer {token}"}

    # Setup active quiz question and session in DB
    async with concurrency_session_maker() as session:
        quiz = Quiz(
            id="quiz_conc_1",
            session_id="sess_conc_1",
            student_id=student_a.id,
            topic_id=setup_curriculum.id,
            difficulty="medium",
            status="in_progress",
        )
        qq = QuizQuestion(
            id="qq_conc_1",
            quiz_id=quiz.id,
            student_id=student_a.id,
            question_text="What is the discriminant formula?",
            expected_answer="b^2 - 4ac",
            hint="4ac",
            difficulty="medium",
        )
        conv_session = ConversationSession(
            id="sess_conc_1",
            student_id=student_a.id,
            active_subject="Mathematics",
            active_topic=setup_curriculum.chapter_title,
            active_quiz_id=quiz.id,
            active_question_id=qq.id,
            remediation_count=0,
            remediation_topic_id=setup_curriculum.id,
        )
        session.add_all([quiz, qq, conv_session])
        await session.commit()

    # Dispatch two concurrent identical answer submissions
    req_payload = {
        "session_id": "sess_conc_1",
        "user_message": "D = b^2 + 4ac",
        "active_topic_id": setup_curriculum.id,
    }
    r1, r2 = await asyncio.gather(
        concurrent_client.post("/api/v1/tutor/turn", json=req_payload, headers=headers),
        concurrent_client.post("/api/v1/tutor/turn", json=req_payload, headers=headers),
    )

    assert r1.status_code == 200, f"r1 failed: {r1.text}"
    assert r2.status_code == 200, f"r2 failed: {r2.text}"

    data1 = r1.json()
    data2 = r2.json()
    assert data1["session_id"] == "sess_conc_1"
    assert data2["session_id"] == "sess_conc_1"
    assert data1["response_text"]
    assert data2["response_text"]

    # Verify Database Invariants
    async with concurrency_session_maker() as session:
        # Exactly 1 StudentAnswer row created
        ans_rows = (await session.execute(
            select(StudentAnswer).where(StudentAnswer.question_id == "qq_conc_1")
        )).scalars().all()
        assert len(ans_rows) == 1, f"Expected exactly 1 answer row, got {len(ans_rows)}"

        # Exactly 1 EvaluationResult created
        eval_rows = (await session.execute(
            select(EvaluationResult).where(EvaluationResult.student_id == student_a.id)
        )).scalars().all()
        assert len(eval_rows) == 1, f"Expected exactly 1 evaluation row, got {len(eval_rows)}"

        # remediation_count incremented at most once
        sess_db = (await session.execute(
            select(ConversationSession).where(ConversationSession.id == "sess_conc_1")
        )).scalar_one()
        assert sess_db.remediation_count == 1, f"Expected remediation_count 1, got {sess_db.remediation_count}"

        # LearningProgress practice_count updated exactly once
        prog = (await session.execute(
            select(LearningProgress).where(
                LearningProgress.student_id == student_a.id,
                LearningProgress.topic_id == setup_curriculum.id,
            )
        )).scalar_one_or_none()
        assert prog is not None
        assert prog.practice_count == 1


@pytest.mark.asyncio
async def test_concurrent_different_submissions_same_question(
    concurrent_client, concurrency_session_maker, student_a, setup_curriculum
):
    """
    Test 2: Concurrent submissions with different answers for same question.
    Verify: exactly 1 StudentAnswer row created, losing request safely rolled back,
    both HTTP responses are 200 OK.
    """
    token, _ = create_access_token(student_a.id)
    headers = {"Authorization": f"Bearer {token}"}

    async with concurrency_session_maker() as session:
        quiz = Quiz(
            id="quiz_conc_2",
            session_id="sess_conc_2",
            student_id=student_a.id,
            topic_id=setup_curriculum.id,
            difficulty="medium",
            status="in_progress",
        )
        qq = QuizQuestion(
            id="qq_conc_2",
            quiz_id=quiz.id,
            student_id=student_a.id,
            question_text="What is D?",
            expected_answer="b^2 - 4ac",
            hint="formula",
            difficulty="medium",
        )
        conv_session = ConversationSession(
            id="sess_conc_2",
            student_id=student_a.id,
            active_subject="Mathematics",
            active_topic=setup_curriculum.chapter_title,
            active_quiz_id=quiz.id,
            active_question_id=qq.id,
            remediation_count=0,
            remediation_topic_id=setup_curriculum.id,
        )
        session.add_all([quiz, qq, conv_session])
        await session.commit()

    # Two concurrent requests with different messages
    r1, r2 = await asyncio.gather(
        concurrent_client.post(
            "/api/v1/tutor/turn",
            json={"session_id": "sess_conc_2", "user_message": "Answer Alpha", "active_topic_id": setup_curriculum.id},
            headers=headers,
        ),
        concurrent_client.post(
            "/api/v1/tutor/turn",
            json={"session_id": "sess_conc_2", "user_message": "Answer Beta", "active_topic_id": setup_curriculum.id},
            headers=headers,
        ),
    )

    assert r1.status_code == 200
    assert r2.status_code == 200

    async with concurrency_session_maker() as session:
        ans_rows = (await session.execute(
            select(StudentAnswer).where(StudentAnswer.question_id == "qq_conc_2")
        )).scalars().all()
        assert len(ans_rows) == 1

        sess_db = (await session.execute(
            select(ConversationSession).where(ConversationSession.id == "sess_conc_2")
        )).scalar_one()
        assert sess_db.remediation_count == 1


@pytest.mark.asyncio
async def test_sequential_duplicate_submission_after_concurrency(
    concurrent_client, concurrency_session_maker, student_a, setup_curriculum
):
    """
    Test 3: Subsequent sequential duplicate submission remains idempotent after a concurrent run.
    Verify: 3rd sequential duplicate submission does not double-increment remediation_count or practice_count.
    """
    token, _ = create_access_token(student_a.id)
    headers = {"Authorization": f"Bearer {token}"}

    async with concurrency_session_maker() as session:
        quiz = Quiz(
            id="quiz_conc_3",
            session_id="sess_conc_3",
            student_id=student_a.id,
            topic_id=setup_curriculum.id,
            difficulty="medium",
            status="in_progress",
        )
        qq = QuizQuestion(
            id="qq_conc_3",
            quiz_id=quiz.id,
            student_id=student_a.id,
            question_text="What is D?",
            expected_answer="b^2 - 4ac",
            hint="formula",
            difficulty="medium",
        )
        conv_session = ConversationSession(
            id="sess_conc_3",
            student_id=student_a.id,
            active_subject="Mathematics",
            active_topic=setup_curriculum.chapter_title,
            active_quiz_id=quiz.id,
            active_question_id=qq.id,
            remediation_count=0,
            remediation_topic_id=setup_curriculum.id,
        )
        session.add_all([quiz, qq, conv_session])
        await session.commit()

    payload = {
        "session_id": "sess_conc_3",
        "user_message": "D = 2a + 2b",
        "active_topic_id": setup_curriculum.id,
    }

    # 1. Concurrent requests
    r1, r2 = await asyncio.gather(
        concurrent_client.post("/api/v1/tutor/turn", json=payload, headers=headers),
        concurrent_client.post("/api/v1/tutor/turn", json=payload, headers=headers),
    )
    assert r1.status_code == 200
    assert r2.status_code == 200

    # 2. Subsequent sequential duplicate request
    r3 = await concurrent_client.post("/api/v1/tutor/turn", json=payload, headers=headers)
    assert r3.status_code == 200

    async with concurrency_session_maker() as session:
        # StudentAnswer still exactly 1
        ans_rows = (await session.execute(
            select(StudentAnswer).where(StudentAnswer.question_id == "qq_conc_3")
        )).scalars().all()
        assert len(ans_rows) == 1

        # remediation_count remains 1
        sess_db = (await session.execute(
            select(ConversationSession).where(ConversationSession.id == "sess_conc_3")
        )).scalar_one()
        assert sess_db.remediation_count == 1


@pytest.mark.asyncio
async def test_concurrent_submissions_different_students_isolated(
    concurrent_client, concurrency_session_maker, student_a, student_b, setup_curriculum
):
    """
    Test 4: Concurrent requests for different students remain completely isolated.
    Verify: both submissions succeed independently without false collisions.
    """
    token_a, _ = create_access_token(student_a.id)
    token_b, _ = create_access_token(student_b.id)

    async with concurrency_session_maker() as session:
        # Student A setup
        quiz_a = Quiz(id="quiz_std_a", session_id="sess_std_a", student_id=student_a.id, topic_id=setup_curriculum.id, difficulty="medium", status="in_progress")
        qq_a = QuizQuestion(id="qq_std_a", quiz_id=quiz_a.id, student_id=student_a.id, question_text="QA?", expected_answer="A", hint="H", difficulty="medium")
        sess_a = ConversationSession(id="sess_std_a", student_id=student_a.id, active_subject="Mathematics", active_topic=setup_curriculum.chapter_title, active_quiz_id=quiz_a.id, active_question_id=qq_a.id, remediation_count=0, remediation_topic_id=setup_curriculum.id)

        # Student B setup
        quiz_b = Quiz(id="quiz_std_b", session_id="sess_std_b", student_id=student_b.id, topic_id=setup_curriculum.id, difficulty="medium", status="in_progress")
        qq_b = QuizQuestion(id="qq_std_b", quiz_id=quiz_b.id, student_id=student_b.id, question_text="QB?", expected_answer="B", hint="H", difficulty="medium")
        sess_b = ConversationSession(id="sess_std_b", student_id=student_b.id, active_subject="Mathematics", active_topic=setup_curriculum.chapter_title, active_quiz_id=quiz_b.id, active_question_id=qq_b.id, remediation_count=0, remediation_topic_id=setup_curriculum.id)

        session.add_all([quiz_a, qq_a, sess_a, quiz_b, qq_b, sess_b])
        await session.commit()

    r_a, r_b = await asyncio.gather(
        concurrent_client.post(
            "/api/v1/tutor/turn",
            json={"session_id": "sess_std_a", "user_message": "Answer by A", "active_topic_id": setup_curriculum.id},
            headers={"Authorization": f"Bearer {token_a}"},
        ),
        concurrent_client.post(
            "/api/v1/tutor/turn",
            json={"session_id": "sess_std_b", "user_message": "Answer by B", "active_topic_id": setup_curriculum.id},
            headers={"Authorization": f"Bearer {token_b}"},
        ),
    )

    assert r_a.status_code == 200
    assert r_b.status_code == 200

    async with concurrency_session_maker() as session:
        ans_a = (await session.execute(
            select(StudentAnswer).where(StudentAnswer.student_id == student_a.id)
        )).scalars().all()
        ans_b = (await session.execute(
            select(StudentAnswer).where(StudentAnswer.student_id == student_b.id)
        )).scalars().all()
        assert len(ans_a) == 1
        assert len(ans_b) == 1


@pytest.mark.asyncio
async def test_concurrent_submissions_different_questions_isolated(
    concurrent_client, concurrency_session_maker, student_a, setup_curriculum
):
    """
    Test 5: Concurrent requests for different questions do not collide.
    Verify: submissions for different questions succeed simultaneously.
    """
    token, _ = create_access_token(student_a.id)
    headers = {"Authorization": f"Bearer {token}"}

    async with concurrency_session_maker() as session:
        quiz_1 = Quiz(id="quiz_q_1", session_id="sess_q_1", student_id=student_a.id, topic_id=setup_curriculum.id, difficulty="medium", status="in_progress")
        qq_1 = QuizQuestion(id="qq_diff_1", quiz_id=quiz_1.id, student_id=student_a.id, question_text="Q1?", expected_answer="A1", hint="H1", difficulty="medium")
        sess_1 = ConversationSession(id="sess_q_1", student_id=student_a.id, active_subject="Mathematics", active_topic=setup_curriculum.chapter_title, active_quiz_id=quiz_1.id, active_question_id=qq_1.id, remediation_count=0, remediation_topic_id=setup_curriculum.id)

        quiz_2 = Quiz(id="quiz_q_2", session_id="sess_q_2", student_id=student_a.id, topic_id=setup_curriculum.id, difficulty="medium", status="in_progress")
        qq_2 = QuizQuestion(id="qq_diff_2", quiz_id=quiz_2.id, student_id=student_a.id, question_text="Q2?", expected_answer="A2", hint="H2", difficulty="medium")
        sess_2 = ConversationSession(id="sess_q_2", student_id=student_a.id, active_subject="Mathematics", active_topic=setup_curriculum.chapter_title, active_quiz_id=quiz_2.id, active_question_id=qq_2.id, remediation_count=0, remediation_topic_id=setup_curriculum.id)

        session.add_all([quiz_1, qq_1, sess_1, quiz_2, qq_2, sess_2])
        await session.commit()

    r1, r2 = await asyncio.gather(
        concurrent_client.post(
            "/api/v1/tutor/turn",
            json={"session_id": "sess_q_1", "user_message": "Ans 1", "active_topic_id": setup_curriculum.id},
            headers=headers,
        ),
        concurrent_client.post(
            "/api/v1/tutor/turn",
            json={"session_id": "sess_q_2", "user_message": "Ans 2", "active_topic_id": setup_curriculum.id},
            headers=headers,
        ),
    )

    assert r1.status_code == 200
    assert r2.status_code == 200

    async with concurrency_session_maker() as session:
        ans1 = (await session.execute(
            select(StudentAnswer).where(StudentAnswer.question_id == "qq_diff_1")
        )).scalars().all()
        ans2 = (await session.execute(
            select(StudentAnswer).where(StudentAnswer.question_id == "qq_diff_2")
        )).scalars().all()
        assert len(ans1) == 1
        assert len(ans2) == 1


@pytest.mark.asyncio
async def test_concurrency_transaction_rollback_no_orphans(
    concurrent_client, concurrency_session_maker, student_a, setup_curriculum
):
    """
    Test 6: Transaction rollback integrity (no orphan rows).
    Verify: When a concurrent submission rolls back on collision, no orphan EvaluationResult
    or dangling records exist in the database.
    """
    token, _ = create_access_token(student_a.id)
    headers = {"Authorization": f"Bearer {token}"}

    async with concurrency_session_maker() as session:
        quiz = Quiz(id="quiz_orphan_check", session_id="sess_orphan_check", student_id=student_a.id, topic_id=setup_curriculum.id, difficulty="medium", status="in_progress")
        qq = QuizQuestion(id="qq_orphan_check", quiz_id=quiz.id, student_id=student_a.id, question_text="Q?", expected_answer="A", hint="H", difficulty="medium")
        conv_session = ConversationSession(id="sess_orphan_check", student_id=student_a.id, active_subject="Mathematics", active_topic=setup_curriculum.chapter_title, active_quiz_id=quiz.id, active_question_id=qq.id, remediation_count=0, remediation_topic_id=setup_curriculum.id)
        session.add_all([quiz, qq, conv_session])
        await session.commit()

    payload = {
        "session_id": "sess_orphan_check",
        "user_message": "Concurrent Answer",
        "active_topic_id": setup_curriculum.id,
    }

    r1, r2 = await asyncio.gather(
        concurrent_client.post("/api/v1/tutor/turn", json=payload, headers=headers),
        concurrent_client.post("/api/v1/tutor/turn", json=payload, headers=headers),
    )
    assert r1.status_code == 200
    assert r2.status_code == 200

    async with concurrency_session_maker() as session:
        # Check no orphan EvaluationResult rows (every eval must link to an existing answer)
        orphan_evals = (await session.execute(text(
            "SELECT COUNT(*) FROM evaluation_results WHERE answer_id NOT IN (SELECT id FROM student_answers);"
        ))).scalar()
        assert orphan_evals == 0, f"Found {orphan_evals} orphan evaluation records!"

        # Check total answers equals total evals for this student
        ans_count = (await session.execute(
            select(func.count(StudentAnswer.id)).where(StudentAnswer.student_id == student_a.id)
        )).scalar()
        eval_count = (await session.execute(
            select(func.count(EvaluationResult.id)).where(EvaluationResult.student_id == student_a.id)
        )).scalar()
        assert ans_count == eval_count, f"Answers ({ans_count}) != Evaluations ({eval_count})"


@pytest.mark.asyncio
async def test_concurrent_submissions_respect_max_remediation_limit(
    concurrent_client, concurrency_session_maker, student_a, setup_curriculum
):
    """
    Test 7: Maximum remediation limit enforced under concurrent submissions.
    Verify: Starting at remediation_count = 2, two concurrent incorrect answers increment
    to at most 3 (capped ceiling), never exceeding 3 to 4.
    """
    token, _ = create_access_token(student_a.id)
    headers = {"Authorization": f"Bearer {token}"}

    async with concurrency_session_maker() as session:
        quiz = Quiz(id="quiz_max_rem", session_id="sess_max_rem", student_id=student_a.id, topic_id=setup_curriculum.id, difficulty="easy", status="in_progress")
        qq = QuizQuestion(id="qq_max_rem", quiz_id=quiz.id, student_id=student_a.id, question_text="What is D?", expected_answer="b^2 - 4ac", hint="formula", difficulty="easy")
        conv_session = ConversationSession(
            id="sess_max_rem",
            student_id=student_a.id,
            active_subject="Mathematics",
            active_topic=setup_curriculum.chapter_title,
            active_quiz_id=quiz.id,
            active_question_id=qq.id,
            remediation_count=2,  # Already at retry 2! Next fail should reach ceiling of 3.
            remediation_topic_id=setup_curriculum.id,
        )
        session.add_all([quiz, qq, conv_session])
        await session.commit()

    payload = {
        "session_id": "sess_max_rem",
        "user_message": "Still wrong answer",
        "active_topic_id": setup_curriculum.id,
    }

    r1, r2 = await asyncio.gather(
        concurrent_client.post("/api/v1/tutor/turn", json=payload, headers=headers),
        concurrent_client.post("/api/v1/tutor/turn", json=payload, headers=headers),
    )
    assert r1.status_code == 200
    assert r2.status_code == 200

    async with concurrency_session_maker() as session:
        sess_db = (await session.execute(
            select(ConversationSession).where(ConversationSession.id == "sess_max_rem")
        )).scalar_one()
        # MUST be exactly 3, NOT 4!
        assert sess_db.remediation_count == 3, f"Expected remediation_count 3, got {sess_db.remediation_count}"

    # Verify at least one response received the remediation limit explanation note
    r1_text = r1.json().get("response_text", "")
    r2_text = r2.json().get("response_text", "")
    has_limit_notice = "పునశ్చరణ పరిమితి ముగిసింది" in r1_text or "పునశ్చరణ పరిమితి ముగిసింది" in r2_text or "Remediation Limit Reached" in r1_text or "Remediation Limit Reached" in r2_text
    assert has_limit_notice, "Remediation limit explanation notice was expected in response."


@pytest.mark.asyncio
async def test_unrelated_not_null_violation_propagates_even_with_winning_answer(
    concurrent_client, concurrency_session_maker, student_a, setup_curriculum
):
    """
    Test 8: Unrelated NOT NULL violation must propagate and never be swallowed,
    even when a winning StudentAnswer already exists for the question and student.
    """
    token, _ = create_access_token(student_a.id)
    headers = {"Authorization": f"Bearer {token}"}

    async with concurrency_session_maker() as session:
        quiz = Quiz(id="quiz_notnull_prop", session_id="sess_notnull_prop", student_id=student_a.id, topic_id=setup_curriculum.id, difficulty="medium", status="in_progress")
        qq = QuizQuestion(id="qq_notnull_prop", quiz_id=quiz.id, student_id=student_a.id, question_text="Q?", expected_answer="A", hint="H", difficulty="medium")
        conv_session = ConversationSession(id="sess_notnull_prop", student_id=student_a.id, active_subject="Mathematics", active_topic=setup_curriculum.chapter_title, active_quiz_id=quiz.id, active_question_id=qq.id, remediation_count=0, remediation_topic_id=setup_curriculum.id)
        # Pre-seed committed winning answer
        winning_ans = StudentAnswer(id="ans_winning_nn", quiz_id=quiz.id, question_id=qq.id, student_id=student_a.id, transcript="Winning ans")
        winning_eval = EvaluationResult(id="eval_winning_nn", answer_id=winning_ans.id, student_id=student_a.id, is_correct=1, score=1.0, feedback_text="Good")
        session.add_all([quiz, qq, conv_session, winning_ans, winning_eval])
        await session.commit()

    # Simulate an unrelated NOT NULL integrity error during commit
    fake_orig = sqlite3.IntegrityError("NOT NULL constraint failed: conversation_turns.user_input")
    unrelated_err = IntegrityError("INSERT INTO conversation_turns...", {}, fake_orig)

    with patch("backend.app.api.routes.tutor.safe_commit_audio_artifacts_batch", side_effect=unrelated_err):
        with pytest.raises(IntegrityError) as exc_info:
            await concurrent_client.post(
                "/api/v1/tutor/turn",
                json={"session_id": "sess_notnull_prop", "user_message": "Some answer", "active_topic_id": setup_curriculum.id},
                headers=headers,
            )
        assert "NOT NULL constraint failed" in str(exc_info.value)


@pytest.mark.asyncio
async def test_unrelated_foreign_key_violation_propagates_even_with_winning_answer(
    concurrent_client, concurrency_session_maker, student_a, setup_curriculum
):
    """
    Test 9: Unrelated FOREIGN KEY violation must propagate and never be swallowed,
    even when a winning StudentAnswer already exists.
    """
    token, _ = create_access_token(student_a.id)
    headers = {"Authorization": f"Bearer {token}"}

    async with concurrency_session_maker() as session:
        quiz = Quiz(id="quiz_fk_prop", session_id="sess_fk_prop", student_id=student_a.id, topic_id=setup_curriculum.id, difficulty="medium", status="in_progress")
        qq = QuizQuestion(id="qq_fk_prop", quiz_id=quiz.id, student_id=student_a.id, question_text="Q?", expected_answer="A", hint="H", difficulty="medium")
        conv_session = ConversationSession(id="sess_fk_prop", student_id=student_a.id, active_subject="Mathematics", active_topic=setup_curriculum.chapter_title, active_quiz_id=quiz.id, active_question_id=qq.id, remediation_count=0, remediation_topic_id=setup_curriculum.id)
        winning_ans = StudentAnswer(id="ans_winning_fk", quiz_id=quiz.id, question_id=qq.id, student_id=student_a.id, transcript="Winning ans")
        winning_eval = EvaluationResult(id="eval_winning_fk", answer_id=winning_ans.id, student_id=student_a.id, is_correct=1, score=1.0, feedback_text="Good")
        session.add_all([quiz, qq, conv_session, winning_ans, winning_eval])
        await session.commit()

    fake_orig = sqlite3.IntegrityError("FOREIGN KEY constraint failed")
    unrelated_err = IntegrityError("INSERT INTO student_answers...", {}, fake_orig)

    with patch("backend.app.api.routes.tutor.safe_commit_audio_artifacts_batch", side_effect=unrelated_err):
        with pytest.raises(IntegrityError) as exc_info:
            await concurrent_client.post(
                "/api/v1/tutor/turn",
                json={"session_id": "sess_fk_prop", "user_message": "Some answer", "active_topic_id": setup_curriculum.id},
                headers=headers,
            )
        assert "FOREIGN KEY constraint failed" in str(exc_info.value)


@pytest.mark.asyncio
async def test_unrelated_unique_constraint_violation_propagates_even_with_winning_answer(
    concurrent_client, concurrency_session_maker, student_a, setup_curriculum
):
    """
    Test 10: Unrelated UNIQUE constraint violation (e.g. uq_conv_session_student or evaluation_results.answer_id)
    must propagate and never be swallowed.
    """
    token, _ = create_access_token(student_a.id)
    headers = {"Authorization": f"Bearer {token}"}

    async with concurrency_session_maker() as session:
        quiz = Quiz(id="quiz_uq_prop", session_id="sess_uq_prop", student_id=student_a.id, topic_id=setup_curriculum.id, difficulty="medium", status="in_progress")
        qq = QuizQuestion(id="qq_uq_prop", quiz_id=quiz.id, student_id=student_a.id, question_text="Q?", expected_answer="A", hint="H", difficulty="medium")
        conv_session = ConversationSession(id="sess_uq_prop", student_id=student_a.id, active_subject="Mathematics", active_topic=setup_curriculum.chapter_title, active_quiz_id=quiz.id, active_question_id=qq.id, remediation_count=0, remediation_topic_id=setup_curriculum.id)
        winning_ans = StudentAnswer(id="ans_winning_uq", quiz_id=quiz.id, question_id=qq.id, student_id=student_a.id, transcript="Winning ans")
        winning_eval = EvaluationResult(id="eval_winning_uq", answer_id=winning_ans.id, student_id=student_a.id, is_correct=1, score=1.0, feedback_text="Good")
        session.add_all([quiz, qq, conv_session, winning_ans, winning_eval])
        await session.commit()

    fake_orig = sqlite3.IntegrityError("UNIQUE constraint failed: evaluation_results.answer_id")
    unrelated_err = IntegrityError("INSERT INTO evaluation_results...", {}, fake_orig)

    with patch("backend.app.api.routes.tutor.safe_commit_audio_artifacts_batch", side_effect=unrelated_err):
        with pytest.raises(IntegrityError) as exc_info:
            await concurrent_client.post(
                "/api/v1/tutor/turn",
                json={"session_id": "sess_uq_prop", "user_message": "Some answer", "active_topic_id": setup_curriculum.id},
                headers=headers,
            )
        assert "evaluation_results.answer_id" in str(exc_info.value)


def test_integrity_error_classifier_unit():
    """
    Test 11: Unit tests for is_duplicate_answer_unique_violation classifier
    covering expected target constraints, SQLite column combinations, PostgreSQL metadata,
    and verifying fail-closed behavior for all unrelated/unknown violations.
    """
    def make_err(msg, pgcode=None, sqlstate=None, constraint_name=None, table_name=None, diag=None):
        orig = MagicMock(spec=sqlite3.IntegrityError)
        orig.__str__.return_value = msg
        if pgcode:
            orig.pgcode = pgcode
        if sqlstate:
            orig.sqlstate = sqlstate
        if constraint_name:
            orig.constraint_name = constraint_name
        if table_name:
            orig.table_name = table_name
        if diag:
            orig.diag = diag
        return IntegrityError("stmt", "params", orig)

    # 1. Expected SQLite composite column pair
    e1 = make_err("UNIQUE constraint failed: student_answers.question_id, student_answers.student_id")
    assert is_duplicate_answer_unique_violation(e1) is True

    # 2. Expected SQLite reverse column pair
    e2 = make_err("UNIQUE constraint failed: student_answers.student_id, student_answers.question_id")
    assert is_duplicate_answer_unique_violation(e2) is True

    # 3. Error containing uq_answer_question_student as substring but not expected columns -> False
    e3_sub_1 = make_err("UNIQUE constraint failed: ... uq_answer_question_student")
    assert is_duplicate_answer_unique_violation(e3_sub_1) is False

    e3_sub_2 = make_err("UNIQUE constraint failed: index uq_answer_question_student")
    assert is_duplicate_answer_unique_violation(e3_sub_2) is False

    e3_sub_3 = make_err("NOT NULL constraint failed: student_answers.uq_answer_question_student")
    assert is_duplicate_answer_unique_violation(e3_sub_3) is False

    # 4. PostgreSQL: Exact SQLSTATE + exact constraint + exact table -> True
    diag_pg_exact = MagicMock()
    diag_pg_exact.constraint_name = "uq_answer_question_student"
    diag_pg_exact.table_name = "student_answers"
    e4 = make_err("duplicate key violates unique constraint", pgcode="23505", diag=diag_pg_exact)
    assert is_duplicate_answer_unique_violation(e4) is True

    # Direct attributes (asyncpg style)
    e4_direct = make_err(
        "duplicate key",
        sqlstate="23505",
        constraint_name="uq_answer_question_student",
        table_name="student_answers",
    )
    assert is_duplicate_answer_unique_violation(e4_direct) is True

    # 5. PostgreSQL: Exact constraint but wrong table -> False
    diag_wrong_table = MagicMock()
    diag_wrong_table.constraint_name = "uq_answer_question_student"
    diag_wrong_table.table_name = "quizzes"
    e5 = make_err("duplicate key violates unique constraint", pgcode="23505", diag=diag_wrong_table)
    assert is_duplicate_answer_unique_violation(e5) is False

    # 6. PostgreSQL: Exact table but wrong constraint -> False
    diag_wrong_constraint = MagicMock()
    diag_wrong_constraint.constraint_name = "uq_other_constraint"
    diag_wrong_constraint.table_name = "student_answers"
    e6 = make_err("duplicate key violates unique constraint", pgcode="23505", diag=diag_wrong_constraint)
    assert is_duplicate_answer_unique_violation(e6) is False

    # 7. PostgreSQL: Constraint name containing expected name as substring -> False
    diag_sub_prefix = MagicMock()
    diag_sub_prefix.constraint_name = "prefix_uq_answer_question_student"
    diag_sub_prefix.table_name = "student_answers"
    e7_pre = make_err("duplicate key violates unique constraint", pgcode="23505", diag=diag_sub_prefix)
    assert is_duplicate_answer_unique_violation(e7_pre) is False

    diag_sub_suffix = MagicMock()
    diag_sub_suffix.constraint_name = "uq_answer_question_student_suffix"
    diag_sub_suffix.table_name = "student_answers"
    e7_suf = make_err("duplicate key violates unique constraint", pgcode="23505", diag=diag_sub_suffix)
    assert is_duplicate_answer_unique_violation(e7_suf) is False

    # 8. PostgreSQL: Missing table metadata -> False
    diag_no_table = MagicMock()
    diag_no_table.constraint_name = "uq_answer_question_student"
    diag_no_table.table_name = None
    e8 = make_err("duplicate key violates unique constraint", pgcode="23505", diag=diag_no_table)
    assert is_duplicate_answer_unique_violation(e8) is False

    # 9. PostgreSQL: Missing constraint metadata -> False
    diag_no_constraint = MagicMock()
    diag_no_constraint.constraint_name = None
    diag_no_constraint.table_name = "student_answers"
    e9 = make_err("duplicate key violates unique constraint", pgcode="23505", diag=diag_no_constraint)
    assert is_duplicate_answer_unique_violation(e9) is False

    # 10. PostgreSQL: Wrong SQLSTATE -> False
    diag_wrong_code = MagicMock()
    diag_wrong_code.constraint_name = "uq_answer_question_student"
    diag_wrong_code.table_name = "student_answers"
    e10_notnull = make_err("not null violation", pgcode="23502", diag=diag_wrong_code)
    assert is_duplicate_answer_unique_violation(e10_notnull) is False

    e10_fk = make_err("foreign key violation", pgcode="23503", diag=diag_wrong_code)
    assert is_duplicate_answer_unique_violation(e10_fk) is False

    # 11. Unrelated SQLite unique constraint (id, student_id)
    e11 = make_err("UNIQUE constraint failed: student_answers.id, student_answers.student_id")
    assert is_duplicate_answer_unique_violation(e11) is False

    # 12. Unrelated SQLite unique constraint on evaluation_results
    e12 = make_err("UNIQUE constraint failed: evaluation_results.answer_id")
    assert is_duplicate_answer_unique_violation(e12) is False

    # 13. NOT NULL constraint on student_answers.question_id (MUST NOT match merely because of substring)
    e13 = make_err("NOT NULL constraint failed: student_answers.question_id")
    assert is_duplicate_answer_unique_violation(e13) is False

    # 14. FOREIGN KEY failure on student_answers
    e14 = make_err("FOREIGN KEY constraint failed: student_answers.audio_file_id")
    assert is_duplicate_answer_unique_violation(e14) is False

    # 15. CHECK constraint failure
    e15 = make_err("CHECK constraint failed: chk_turn_role")
    assert is_duplicate_answer_unique_violation(e15) is False

    # 16. PostgreSQL unrelated constraint name and table
    diag_pg_unrelated = MagicMock()
    diag_pg_unrelated.constraint_name = "uq_conv_session_student"
    diag_pg_unrelated.table_name = "conversation_sessions"
    e16 = make_err("duplicate key violates unique constraint", pgcode="23505", diag=diag_pg_unrelated)
    assert is_duplicate_answer_unique_violation(e16) is False

    # 17. Unknown dialect / generic error
    e17 = make_err("Database operational timeout")
    assert is_duplicate_answer_unique_violation(e17) is False
