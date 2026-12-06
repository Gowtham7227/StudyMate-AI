import datetime
from datetime import timezone
import pytest
from unittest.mock import AsyncMock, MagicMock
from sqlalchemy import select

from backend.app.main import app
from backend.app.api.security import create_access_token, hash_secret
from backend.app.db.models.student import Student
from backend.app.db.models.curriculum import CurriculumSource, Subject, Topic
from backend.app.db.models.conversation import ConversationSession
from backend.app.db.models.quiz import Quiz, QuizQuestion, StudentAnswer, EvaluationResult
from backend.app.agents.quiz import QuizQuestionSchema
from backend.app.agents.evaluation import EvaluationResultSchema
from backend.app.services.llm_service import LLMResponse, TokenUsage


@pytest.fixture
async def setup_curriculum(db_session):
    """Seed standard curriculum records for remediation testing."""
    src = CurriculumSource(
        id="csrc_rem_01",
        board_or_state="NCERT",
        academic_year="2024-25",
        textbook_title="Class 10 Mathematics",
        textbook_edition="2024",
        publication_source="NCERT",
        document_ref="REF-M10",
    )
    sub = Subject(
        id="csub_rem_math",
        name="Mathematics",
        education_level="school",
        group_stream=None,
    )
    top1 = Topic(
        id="ctop_rem_quad",
        source_id="csrc_rem_01",
        subject_id="csub_rem_math",
        grade_or_year=10,
        chapter_number=4,
        chapter_title="Quadratic Equations",
        verified_formulas_json="x = (-b \\pm \\sqrt{b^2 - 4ac}) / (2a)",
        learning_objectives_json='["Roots of quadratic equation", "Discriminant"]',
    )
    top2 = Topic(
        id="ctop_rem_linear",
        source_id="csrc_rem_01",
        subject_id="csub_rem_math",
        grade_or_year=10,
        chapter_number=3,
        chapter_title="Linear Equations",
        verified_formulas_json="a1x + b1y + c1 = 0",
        learning_objectives_json='["Linear systems"]',
    )
    db_session.add_all([src, sub, top1, top2])
    await db_session.commit()
    return top1, top2


@pytest.fixture
async def school_student(db_session):
    """Create a verified 10th-grade school student."""
    student = Student(
        id="std_remediation_01",
        nickname="Ravi",
        education_level="school",
        grade_or_year=10,
        group_stream=None,
        preferred_language="te-IN",
        recovery_code_hash=hash_secret("word1 word2 word3 word4 word5 word6 word7 word8 word9 word10 word11 word12"),
    )
    db_session.add(student)
    await db_session.commit()
    return student


@pytest.mark.asyncio
async def test_remediation_counter_persists_and_increments_across_http_requests(
    client, db_session, school_student, setup_curriculum
):
    """
    Verify remediation_count increments exactly once per failed evaluation across separate HTTP requests,
    and reaching the limit of 3 retries terminates automatic remediation and returns limit explanation.
    """
    top1, _ = setup_curriculum
    token, _ = create_access_token(school_student.id)

    # 1. Start session & Request initial quiz
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"question_text": "What is discriminant?", "expected_answer": "b^2 - 4ac", "hint": "4ac", "difficulty": "medium"}',
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=25),
        latency_ms=100.0,
        parsed_json=QuizQuestionSchema(
            question_text="What is discriminant?",
            expected_answer="b^2 - 4ac",
            hint="4ac",
            difficulty="medium",
        ),
    ))
    app.state.llm_service = mock_llm

    r1 = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Ask me a quiz on quadratic equations", "active_topic_id": top1.id},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r1.status_code == 200
    session_id = r1.json()["session_id"]

    # Verify session initial remediation_count is 0
    sess = (await db_session.execute(select(ConversationSession).where(ConversationSession.id == session_id))).scalar_one()
    assert sess.remediation_count == 0
    assert sess.remediation_topic_id == top1.id

    # 2. Attempt 1: Submit incorrect answer on a separate HTTP request
    # Mock evaluation failure and follow-up quiz question
    mock_llm.generate = AsyncMock(side_effect=[
        LLMResponse(
            content='{"is_correct": false, "score": 0.0, "misconception": "Wrong formula", "feedback": "Incorrect"}',
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=30),
            latency_ms=100.0,
            parsed_json=EvaluationResultSchema(is_correct=False, score=0.0, misconception="Wrong formula", feedback="Incorrect"),
        ),
        LLMResponse(content="Remedial explanation on discriminant", model="test", usage=TokenUsage(total_tokens=20), latency_ms=10.0),
        LLMResponse(
            content='{"question_text": "Try again: What is discriminant?", "expected_answer": "b^2 - 4ac", "hint": "4ac", "difficulty": "easy"}',
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=25),
            latency_ms=100.0,
            parsed_json=QuizQuestionSchema(question_text="Try again: What is discriminant?", expected_answer="b^2 - 4ac", hint="4ac", difficulty="easy"),
        ),
    ])

    r2 = await client.post(
        "/api/v1/tutor/turn",
        json={"session_id": session_id, "user_message": "D = a^2 + b^2 and explain and test"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r2.status_code == 200
    await db_session.refresh(sess)
    assert sess.remediation_count == 1  # Incremented exactly once!

    # 3. Attempt 2: Submit another incorrect answer on separate HTTP request
    mock_llm.generate = AsyncMock(side_effect=[
        LLMResponse(
            content='{"is_correct": false, "score": 0.0, "misconception": "Still wrong", "feedback": "Incorrect"}',
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=30),
            latency_ms=100.0,
            parsed_json=EvaluationResultSchema(is_correct=False, score=0.0, misconception="Still wrong", feedback="Incorrect"),
        ),
        LLMResponse(content="Second remedial explanation", model="test", usage=TokenUsage(total_tokens=20), latency_ms=10.0),
        LLMResponse(
            content='{"question_text": "Third try: What is discriminant?", "expected_answer": "b^2 - 4ac", "hint": "4ac", "difficulty": "easy"}',
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=25),
            latency_ms=100.0,
            parsed_json=QuizQuestionSchema(question_text="Third try: What is discriminant?", expected_answer="b^2 - 4ac", hint="4ac", difficulty="easy"),
        ),
    ])

    r3 = await client.post(
        "/api/v1/tutor/turn",
        json={"session_id": session_id, "user_message": "D = 2a + 2b and explain and test"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r3.status_code == 200
    await db_session.refresh(sess)
    assert sess.remediation_count == 2  # Incremented to 2!

    # 4. Attempt 3: Submit 3rd incorrect answer (reaches configured limit of 3)
    mock_llm.generate = AsyncMock(side_effect=[
        LLMResponse(
            content='{"is_correct": false, "score": 0.0, "misconception": "Still wrong", "feedback": "Incorrect"}',
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=30),
            latency_ms=100.0,
            parsed_json=EvaluationResultSchema(is_correct=False, score=0.0, misconception="Still wrong", feedback="Incorrect"),
        ),
        LLMResponse(content="Final comprehensive review explanation", model="test", usage=TokenUsage(total_tokens=20), latency_ms=10.0),
        LLMResponse(
            content='{"question_text": "Exhausted question", "expected_answer": "ans", "hint": "hint", "difficulty": "easy"}',
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(total_tokens=25),
            latency_ms=100.0,
            parsed_json=QuizQuestionSchema(question_text="Exhausted question", expected_answer="ans", hint="hint", difficulty="easy"),
        ),
    ])

    r4 = await client.post(
        "/api/v1/tutor/turn",
        json={"session_id": session_id, "user_message": "D = 0 and explain and test"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r4.status_code == 200
    await db_session.refresh(sess)
    assert sess.remediation_count == 3  # Reached limit!

    resp_data = r4.json()
    assert resp_data["quiz_question"] is None  # Automatic follow-up quiz stopped!
    assert "పునశ్చరణ పరిమితి ముగిసింది" in resp_data["response_text"] or "Remediation Limit Reached" in resp_data["response_text"]
    assert sess.active_question_id is None


@pytest.mark.asyncio
async def test_duplicate_submission_does_not_increment_remediation_count(
    client, db_session, school_student, setup_curriculum
):
    """Verify duplicate answer submission is idempotent and does not double-increment remediation count."""
    top1, _ = setup_curriculum
    token, _ = create_access_token(school_student.id)

    # Initial quiz
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"question_text": "What is discriminant?", "expected_answer": "b^2 - 4ac", "hint": "4ac", "difficulty": "medium"}',
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=25),
        latency_ms=100.0,
        parsed_json=QuizQuestionSchema(question_text="What is discriminant?", expected_answer="b^2 - 4ac", hint="4ac", difficulty="medium"),
    ))
    app.state.llm_service = mock_llm

    r1 = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Quiz me on quadratic equations", "active_topic_id": top1.id},
        headers={"Authorization": f"Bearer {token}"},
    )
    session_id = r1.json()["session_id"]
    sess = (await db_session.execute(select(ConversationSession).where(ConversationSession.id == session_id))).scalar_one()

    # Submit incorrect answer
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"is_correct": false, "score": 0.0, "misconception": "Wrong", "feedback": "Incorrect"}',
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=30),
        latency_ms=100.0,
        parsed_json=EvaluationResultSchema(is_correct=False, score=0.0, misconception="Wrong", feedback="Incorrect"),
    ))

    r2 = await client.post(
        "/api/v1/tutor/turn",
        json={"session_id": session_id, "user_message": "D = wrong"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r2.status_code == 200
    await db_session.refresh(sess)
    assert sess.remediation_count == 1

    # Repeat submission (duplicate)
    r3 = await client.post(
        "/api/v1/tutor/turn",
        json={"session_id": session_id, "user_message": "D = wrong"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r3.status_code == 200
    await db_session.refresh(sess)
    assert sess.remediation_count == 1  # Did NOT increment again!


@pytest.mark.asyncio
async def test_correct_answer_resets_remediation_count(
    client, db_session, school_student, setup_curriculum
):
    """Verify that submitting a correct answer successfully resets remediation_count to 0."""
    top1, _ = setup_curriculum
    token, _ = create_access_token(school_student.id)

    # Initial quiz
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"question_text": "What is discriminant?", "expected_answer": "b^2 - 4ac", "hint": "4ac", "difficulty": "medium"}',
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=25),
        latency_ms=100.0,
        parsed_json=QuizQuestionSchema(question_text="What is discriminant?", expected_answer="b^2 - 4ac", hint="4ac", difficulty="medium"),
    ))
    app.state.llm_service = mock_llm

    r1 = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Start quiz", "active_topic_id": top1.id},
        headers={"Authorization": f"Bearer {token}"},
    )
    session_id = r1.json()["session_id"]
    sess = (await db_session.execute(select(ConversationSession).where(ConversationSession.id == session_id))).scalar_one()

    # Set remediation_count to 2 to simulate prior struggles
    sess.remediation_count = 2
    await db_session.commit()

    # Submit correct answer
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"is_correct": true, "score": 1.0, "misconception": null, "feedback": "Perfect!"}',
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=30),
        latency_ms=100.0,
        parsed_json=EvaluationResultSchema(is_correct=True, score=1.0, misconception=None, feedback="Perfect!"),
    ))

    r2 = await client.post(
        "/api/v1/tutor/turn",
        json={"session_id": session_id, "user_message": "D = b^2 - 4ac"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r2.status_code == 200
    await db_session.refresh(sess)
    assert sess.remediation_count == 0  # Successfully reset to 0!


@pytest.mark.asyncio
async def test_topic_change_resets_remediation_count(
    client, db_session, school_student, setup_curriculum
):
    """Verify that changing topics resets remediation_count to 0."""
    top1, top2 = setup_curriculum
    token, _ = create_access_token(school_student.id)

    # Create session with topic1 and remediation_count = 2
    sess = ConversationSession(
        id="sess_topic_change_01",
        student_id=school_student.id,
        active_subject="Mathematics",
        active_topic=top1.chapter_title,
        remediation_count=2,
        remediation_topic_id=top1.id,
        is_paused=0,
        started_at=datetime.datetime.now(timezone.utc),
    )
    db_session.add(sess)
    await db_session.commit()

    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content="Lesson on linear equations", model="test", usage=TokenUsage(total_tokens=15), latency_ms=10.0
    ))
    app.state.llm_service = mock_llm

    # Change to topic2
    r = await client.post(
        "/api/v1/tutor/turn",
        json={"session_id": sess.id, "user_message": "Teach me linear equations", "active_topic_id": top2.id},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 200
    await db_session.refresh(sess)
    assert sess.remediation_count == 0
    assert sess.remediation_topic_id == top2.id


@pytest.mark.asyncio
async def test_explicit_cancellation_resets_remediation_count(
    client, db_session, school_student, setup_curriculum
):
    """Verify that explicitly cancelling a quiz resets remediation_count."""
    top1, _ = setup_curriculum
    token, _ = create_access_token(school_student.id)

    # Initial quiz
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"question_text": "What is discriminant?", "expected_answer": "b^2 - 4ac", "hint": "4ac", "difficulty": "medium"}',
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=25),
        latency_ms=100.0,
        parsed_json=QuizQuestionSchema(question_text="What is discriminant?", expected_answer="b^2 - 4ac", hint="4ac", difficulty="medium"),
    ))
    app.state.llm_service = mock_llm

    r1 = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Quiz me", "active_topic_id": top1.id},
        headers={"Authorization": f"Bearer {token}"},
    )
    session_id = r1.json()["session_id"]
    sess = (await db_session.execute(select(ConversationSession).where(ConversationSession.id == session_id))).scalar_one()
    sess.remediation_count = 2
    await db_session.commit()

    # Cancel quiz
    r2 = await client.post(
        "/api/v1/tutor/turn",
        json={"session_id": session_id, "user_message": "cancel quiz"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r2.status_code == 200
    await db_session.refresh(sess)
    assert sess.remediation_count == 0
    assert "రద్దు చేయబడింది" in r2.json()["response_text"] or "Quiz cancelled" in r2.json()["response_text"]


@pytest.mark.asyncio
async def test_fresh_attempt_request_resets_remediation_count(
    client, db_session, school_student, setup_curriculum
):
    """Verify that requesting a fresh attempt resets remediation_count."""
    top1, _ = setup_curriculum
    token, _ = create_access_token(school_student.id)

    sess = ConversationSession(
        id="sess_fresh_attempt_01",
        student_id=school_student.id,
        active_subject="Mathematics",
        active_topic=top1.chapter_title,
        remediation_count=3,
        remediation_topic_id=top1.id,
        is_paused=0,
        started_at=datetime.datetime.now(timezone.utc),
    )
    db_session.add(sess)
    await db_session.commit()

    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content="Fresh start: Let's review Quadratic Equations", model="test", usage=TokenUsage(total_tokens=15), latency_ms=10.0
    ))
    app.state.llm_service = mock_llm

    r = await client.post(
        "/api/v1/tutor/turn",
        json={"session_id": sess.id, "user_message": "I want a fresh attempt on quadratic equations", "active_topic_id": top1.id},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 200
    await db_session.refresh(sess)
    assert sess.remediation_count == 0


@pytest.mark.asyncio
async def test_concurrent_student_remediation_isolation(
    client, db_session, school_student, setup_curriculum
):
    """Verify Student A and Student B maintain completely isolated remediation counters."""
    top1, _ = setup_curriculum

    # Create Student B
    student_b = Student(
        id="std_remediation_02",
        nickname="Ananya",
        education_level="school",
        grade_or_year=10,
        group_stream=None,
        preferred_language="te-IN",
        recovery_code_hash=hash_secret("word1 word2 word3 word4 word5 word6 word7 word8 word9 word10 word11 word12"),
    )
    db_session.add(student_b)
    await db_session.commit()

    token_a, _ = create_access_token(school_student.id)
    token_b, _ = create_access_token(student_b.id)

    # Student A session has remediation_count = 2
    sess_a = ConversationSession(
        id="sess_iso_a",
        student_id=school_student.id,
        active_subject="Mathematics",
        active_topic=top1.chapter_title,
        remediation_count=2,
        remediation_topic_id=top1.id,
        is_paused=0,
        started_at=datetime.datetime.now(timezone.utc),
    )
    # Student B session has remediation_count = 0
    sess_b = ConversationSession(
        id="sess_iso_b",
        student_id=student_b.id,
        active_subject="Mathematics",
        active_topic=top1.chapter_title,
        remediation_count=0,
        remediation_topic_id=top1.id,
        is_paused=0,
        started_at=datetime.datetime.now(timezone.utc),
    )
    db_session.add_all([sess_a, sess_b])
    await db_session.commit()

    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content="Lesson explanation", model="test", usage=TokenUsage(total_tokens=15), latency_ms=10.0
    ))
    app.state.llm_service = mock_llm

    # Student B queries the tutor
    r_b = await client.post(
        "/api/v1/tutor/turn",
        json={"session_id": sess_b.id, "user_message": "Explain quadratic formula", "active_topic_id": top1.id},
        headers={"Authorization": f"Bearer {token_b}"},
    )
    assert r_b.status_code == 200

    await db_session.refresh(sess_a)
    await db_session.refresh(sess_b)

    assert sess_a.remediation_count == 2
    assert sess_b.remediation_count == 0
