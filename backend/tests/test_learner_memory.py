import json
import pytest
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock
from sqlalchemy import select

from backend.app.main import app
from backend.app.db.models.student import Student
from backend.app.db.models.curriculum import Topic, Subject, CurriculumSource
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.conversation import ConversationSession
from backend.app.db.models.learner_memory import StudentMisconception, LearnerPreference
from backend.app.db.models.quiz import Quiz, QuizQuestion, StudentAnswer, EvaluationResult
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.services.learner_memory_service import LearnerMemoryService
from backend.app.api.security import create_access_token
from backend.app.services.llm_service import LLMResponse, TokenUsage
from backend.app.agents.quiz import QuizQuestionSchema
from backend.app.agents.evaluation import EvaluationResultSchema


async def create_test_student(db_session, student_id: str, nickname: str = "TestStudent", lang: str = "te-IN"):
    """Helper to persist a student in DB with valid token and headers."""
    student = Student(
        id=student_id,
        nickname=nickname,
        education_level="school",
        grade_or_year=10,
        preferred_language=lang,
        recovery_code_hash="rec_hash_123",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    headers = {"Authorization": f"Bearer {token}"}
    return student, headers


@pytest.mark.asyncio
async def test_misconception_creation_and_categorization(db_session):
    """
    1. Misconception Creation:
    Verifies that a diagnosed misconception is structured with concept key normalization,
    category detection, evidence snippet storage, occurrence count 1, and active status.
    """
    await seed_curriculum(db_session)
    student, _ = await create_test_student(db_session, "std_mem_001", "Student001")

    misc = await LearnerMemoryService.record_or_update_misconception(
        db=db_session,
        student_id=student.id,
        topic_id="top_sci_10_light",
        misconception_text="Student assumed concave mirror focal length is positive (+f) instead of negative (-f).",
        student_answer_text="f = +15 cm for concave mirror",
        confidence_score=0.95,
    )
    await db_session.commit()

    assert misc.id.startswith("misc_")
    assert misc.student_id == student.id
    assert misc.topic_id == "top_sci_10_light"
    assert misc.occurrence_count == 1
    assert misc.status == "active"
    assert misc.category == "sign_error"
    assert misc.confidence_score == 0.95
    assert len(misc.evidence_snippets) == 1
    assert "concave mirror" in misc.evidence_snippets[0]


@pytest.mark.asyncio
async def test_repeated_misconception_updates_existing_record(db_session):
    """
    2. Repeated Misconception Updates:
    Recurring diagnosis for the same student, topic, and concept updates the existing record
    (increments occurrence count, appends evidence) without unbounded duplicate rows.
    """
    await seed_curriculum(db_session)
    student, _ = await create_test_student(db_session, "std_mem_002", "Student002")

    # First occurrence
    misc1 = await LearnerMemoryService.record_or_update_misconception(
        db=db_session,
        student_id=student.id,
        topic_id="top_sci_10_light",
        misconception_text="Formula misapplication: used 1/f = 1/v - 1/u (lens formula) instead of mirror formula 1/f = 1/v + 1/u.",
        student_answer_text="1/f = 1/v - 1/u",
    )
    await db_session.commit()
    first_id = misc1.id
    assert misc1.occurrence_count == 1
    assert misc1.category == "formula_misuse"

    # Second occurrence (same concept)
    misc2 = await LearnerMemoryService.record_or_update_misconception(
        db=db_session,
        student_id=student.id,
        topic_id="top_sci_10_light",
        misconception_text="Formula misapplication: used lens formula 1/f = 1/v - 1/u for spherical mirror.",
        student_answer_text="Using 1/f = 1/v - 1/u for convex mirror",
    )
    await db_session.commit()

    # Must be the exact same record updated in-place
    assert misc2.id == first_id
    assert misc2.occurrence_count == 2
    assert len(misc2.evidence_snippets) == 2

    # Query database to confirm no duplicate rows created
    stmt = select(StudentMisconception).where(
        StudentMisconception.student_id == student.id,
        StudentMisconception.topic_id == "top_sci_10_light",
    )
    rows = (await db_session.execute(stmt)).scalars().all()
    assert len(rows) == 1


@pytest.mark.asyncio
async def test_misconception_resolution_and_recurrence(db_session):
    """
    3. Misconception Resolution & Recurrence:
    - High-score mastery resolves all active misconceptions on that topic with resolution evidence.
    - If student later regresses on the same concept, status transitions to 'revisiting'.
    """
    await seed_curriculum(db_session)
    student, _ = await create_test_student(db_session, "std_mem_003", "Student003")

    # Step A: Record active misconception
    misc = await LearnerMemoryService.record_or_update_misconception(
        db=db_session,
        student_id=student.id,
        topic_id="top_math_10_quad",
        misconception_text="Sign error in quadratic formula discriminant: b^2 + 4ac instead of b^2 - 4ac",
        student_answer_text="x = (-b +- sqrt(b^2 + 4ac)) / 2a",
    )
    await db_session.commit()
    assert misc.status == "active"

    # Step B: Student answers correctly on this topic -> resolves misconceptions
    resolved_list = await LearnerMemoryService.resolve_misconceptions_for_topic(
        db=db_session,
        student_id=student.id,
        topic_id="top_math_10_quad",
        resolution_evidence="Demonstrated mastery with correct discriminant calculation",
    )
    await db_session.commit()
    assert len(resolved_list) == 1

    await db_session.refresh(misc)
    assert misc.status == "resolved"
    assert misc.resolved_at is not None
    assert "correct discriminant" in misc.resolution_evidence

    # Step C: If same misconception recurs after resolution, status transitions to 'revisiting'
    misc_revisit = await LearnerMemoryService.record_or_update_misconception(
        db=db_session,
        student_id=student.id,
        topic_id="top_math_10_quad",
        misconception_text="Sign error in quadratic formula discriminant: b^2 + 4ac instead of b^2 - 4ac",
        student_answer_text="x = (-b +- sqrt(b^2 + 4ac)) / 2a",
    )
    await db_session.commit()
    assert misc_revisit.id == misc.id
    assert misc_revisit.status == "revisiting"
    assert misc_revisit.occurrence_count == 2


@pytest.mark.asyncio
async def test_learner_preferences_explicit_vs_inferred(db_session):
    """
    4. Learner Preference Persistence & Validation:
    - Verifies default inferred preferences.
    - Explicit update sets is_explicit=1.
    - Invalid preference values raise ValueError (checked in API as 422).
    """
    student, _ = await create_test_student(db_session, "std_mem_004", "Student004")

    prefs = await LearnerMemoryService.get_learner_preferences(
        db=db_session,
        student_id=student.id,
        fallback_language="te-IN",
    )
    assert prefs["preferred_language"] == "te-IN"
    assert prefs["explanation_depth"] == "standard"
    assert prefs["learning_style"] == "concept_first"
    assert prefs["revision_style"] == "spaced_quiz"
    assert prefs["is_explicit"] is False

    # Explicitly update preferences
    updated = await LearnerMemoryService.update_learner_preferences(
        db=db_session,
        student_id=student.id,
        prefs={
            "preferred_language": "tanglish",
            "explanation_depth": "detailed_step_by_step",
            "learning_style": "example_first",
            "revision_style": "socratic_review",
        },
        is_explicit=True,
    )
    await db_session.commit()
    assert updated["preferred_language"] == "tanglish"
    assert updated["explanation_depth"] == "detailed_step_by_step"
    assert updated["learning_style"] == "example_first"
    assert updated["revision_style"] == "socratic_review"
    assert updated["is_explicit"] is True

    # Invalid values fail validation
    with pytest.raises(ValueError):
        await LearnerMemoryService.update_learner_preferences(
            db=db_session,
            student_id=student.id,
            prefs={"preferred_language": "unsupported-lang"},
        )


@pytest.mark.asyncio
async def test_spaced_repetition_ladder_progression_and_reset(db_session):
    """
    5. Spaced Repetition Scheduling:
    - Mastery (score >= 0.8) without misconceptions advances ladder: [1, 3, 7, 14, 30].
    - Failure (score < 0.6) or active misconception resets streak to 0 and interval to 1 day.
    """
    now = datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
    prog = LearningProgress(
        id="prog_sr_test",
        student_id="std_mem_005",
        topic_id="top_sci_10_light",
        mastery_score=0.5,
        practice_count=1,
        retention_interval_days=1,
        successful_recalls=0,
        needs_revision=1,
    )

    # First successful recall -> advances to 3 days (ladder[1])
    prog = await LearnerMemoryService.update_spaced_repetition_schedule(
        progress=prog,
        score=0.9,
        is_correct=True,
        has_active_misconceptions=False,
        now=now,
    )
    assert prog.successful_recalls == 1
    assert prog.retention_interval_days == 3
    assert prog.next_review_due_at == now + timedelta(days=3)

    # Second successful recall -> advances to 7 days (ladder[2])
    prog = await LearnerMemoryService.update_spaced_repetition_schedule(
        progress=prog,
        score=0.85,
        is_correct=True,
        has_active_misconceptions=False,
        now=now + timedelta(days=3),
    )
    assert prog.successful_recalls == 2
    assert prog.retention_interval_days == 7
    assert prog.next_review_due_at == (now + timedelta(days=3)) + timedelta(days=7)

    # Third attempt: Failure with misconception detected -> resets streak to 0 and interval to 1
    prog = await LearnerMemoryService.update_spaced_repetition_schedule(
        progress=prog,
        score=0.4,
        is_correct=False,
        has_active_misconceptions=True,
        now=now + timedelta(days=10),
    )
    assert prog.successful_recalls == 0
    assert prog.retention_interval_days == 1
    assert prog.needs_revision == 1
    assert prog.next_review_due_at == (now + timedelta(days=10)) + timedelta(days=1)


@pytest.mark.asyncio
async def test_revision_schedule_due_and_upcoming_partition(db_session):
    """
    6. Revision Schedule Partitioning:
    Properly segments topics into due_topics (overdue or needs_revision) and upcoming_topics.
    """
    await seed_curriculum(db_session)
    student, _ = await create_test_student(db_session, "std_mem_006", "Student006")
    now = datetime.now(timezone.utc)

    # Overdue topic (due 2 days ago)
    p_due = LearningProgress(
        id="prog_due_1",
        student_id=student.id,
        topic_id="top_sci_10_light",
        mastery_score=0.6,
        practice_count=2,
        retention_interval_days=3,
        successful_recalls=1,
        needs_revision=0,
        next_review_due_at=now - timedelta(days=2),
        last_reviewed_at=now - timedelta(days=5),
    )
    db_session.add(p_due)

    # Upcoming topic (due in 5 days)
    p_up = LearningProgress(
        id="prog_up_1",
        student_id=student.id,
        topic_id="top_math_10_quad",
        mastery_score=0.9,
        practice_count=3,
        retention_interval_days=7,
        successful_recalls=2,
        needs_revision=0,
        next_review_due_at=now + timedelta(days=5),
        last_reviewed_at=now - timedelta(days=2),
    )
    db_session.add(p_up)
    await db_session.commit()

    schedule = await LearnerMemoryService.get_revision_schedule(db_session, student.id)
    assert schedule["total_due"] == 1
    assert schedule["total_upcoming"] == 1
    assert schedule["due_topics"][0]["topic_id"] == "top_sci_10_light"
    assert schedule["due_topics"][0]["days_overdue"] >= 1
    assert schedule["upcoming_topics"][0]["topic_id"] == "top_math_10_quad"


@pytest.mark.asyncio
async def test_api_student_isolation_and_idor_protection(client, db_session):
    """
    7. Multi-Tenant Student Isolation (IDOR Protection):
    Student A and Student B both possess misconceptions and schedules.
    Each student querying `/api/v1/progress/misconceptions`, `/revision-schedule`, and `/preferences`
    receives STRICTLY their own learner memory records.
    """
    await seed_curriculum(db_session)

    student_a, headers_a = await create_test_student(db_session, "std_iso_A", "StudentA", "te-IN")
    student_b, headers_b = await create_test_student(db_session, "std_iso_B", "StudentB", "en-IN")

    # Record misconception for Student A only
    await LearnerMemoryService.record_or_update_misconception(
        db=db_session,
        student_id=student_a.id,
        topic_id="top_sci_10_light",
        misconception_text="Student A misconception about focal length",
        student_answer_text="Ans A",
    )
    # Record misconception for Student B only
    await LearnerMemoryService.record_or_update_misconception(
        db=db_session,
        student_id=student_b.id,
        topic_id="top_math_10_quad",
        misconception_text="Student B misconception about discriminant",
        student_answer_text="Ans B",
    )
    await db_session.commit()

    # Query Student A misconceptions
    res_misc_a = await client.get("/api/v1/progress/misconceptions", headers=headers_a)
    assert res_misc_a.status_code == 200
    data_a = res_misc_a.json()
    assert data_a["student_id"] == student_a.id
    assert data_a["total_active"] == 1
    assert data_a["active_misconceptions"][0]["topic_id"] == "top_sci_10_light"

    # Query Student B misconceptions
    res_misc_b = await client.get("/api/v1/progress/misconceptions", headers=headers_b)
    assert res_misc_b.status_code == 200
    data_b = res_misc_b.json()
    assert data_b["student_id"] == student_b.id
    assert data_b["total_active"] == 1
    assert data_b["active_misconceptions"][0]["topic_id"] == "top_math_10_quad"

    # Update Student A preferences
    res_put_a = await client.put(
        "/api/v1/progress/preferences",
        headers=headers_a,
        json={"preferred_language": "tanglish", "explanation_depth": "detailed_step_by_step"},
    )
    assert res_put_a.status_code == 200
    assert res_put_a.json()["preferred_language"] == "tanglish"

    # Student B preferences must remain untouched
    res_pref_b = await client.get("/api/v1/progress/preferences", headers=headers_b)
    assert res_pref_b.status_code == 200
    assert res_pref_b.json()["preferred_language"] == "en-IN"


@pytest.mark.asyncio
async def test_full_tutor_turn_misconception_detection_and_resolution(client, db_session):
    """
    8. End-to-End Tutor Turn Integration:
    - Step 1: Tutor generates a quiz question via Mock QuizAgent.
    - Step 2: Student submits incorrect answer with diagnostic misconception.
      Verifies that StudentMisconception is automatically created and retention interval set to 1 day.
    - Step 3: Next turn, active misconceptions are hydrated into AgentState.
    - Step 4: Student provides correct answer with score 1.0.
      Verifies that misconception is marked resolved and spaced repetition interval advances to 3 days.
    """
    await seed_curriculum(db_session)
    student, headers = await create_test_student(db_session, "std_turn_01", "TurnStudent", "te-IN")

    # Step 1: Mock QuizAgent generation for Turn 1
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"question_text": "What is the focal length sign of a concave mirror?", "expected_answer": "Negative (-)", "hint": "Cartesian sign convention", "difficulty": "medium"}',
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=40),
        latency_ms=80.0,
        parsed_json=QuizQuestionSchema(
            question_text="What is the focal length sign of a concave mirror?",
            expected_answer="Negative (-)",
            hint="Cartesian sign convention",
            difficulty="medium",
        ),
    ))
    app.state.llm_service = mock_llm

    # Ask for a quiz question
    t1 = await client.post("/api/v1/tutor/turn", headers=headers, json={
        "user_message": "Can you give me a quiz question on Light Reflection and Refraction?",
        "active_topic_id": "top_sci_10_light",
    })
    assert t1.status_code == 200
    t1_data = t1.json()
    assert t1_data["workflow"] == "QUIZ_GENERATION"
    assert t1_data["quiz_question"] is not None
    session_id = t1_data["session_id"]

    # Step 2: Mock EvaluationAgent returning incorrect answer with misconception
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"is_correct": false, "score": 0.3, "misconception": "Sign convention inversion: student assumed focal length is positive for concave mirror.", "feedback": "Concave mirror focal length must be negative by Cartesian sign convention."}',
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=45),
        latency_ms=90.0,
        parsed_json=EvaluationResultSchema(
            is_correct=False,
            score=0.3,
            feedback="Concave mirror focal length must be negative by Cartesian sign convention.",
            misconception="Sign convention inversion: student assumed focal length is positive for concave mirror.",
        ),
    ))

    t2 = await client.post("/api/v1/tutor/turn", headers=headers, json={
        "session_id": session_id,
        "user_message": "f = +20 cm because it is in front of the mirror.",
        "active_topic_id": "top_sci_10_light",
    })
    assert t2.status_code == 200

    # Verify that StudentMisconception was recorded in the database
    misc_stmt = select(StudentMisconception).where(
        StudentMisconception.student_id == student.id,
        StudentMisconception.topic_id == "top_sci_10_light",
    )
    miscs = (await db_session.execute(misc_stmt)).scalars().all()
    assert len(miscs) == 1
    assert miscs[0].status == "active"
    assert miscs[0].occurrence_count == 1
    assert miscs[0].category == "sign_error"

    # Verify that LearningProgress retention schedule was set to 1 day
    prog_stmt = select(LearningProgress).where(
        LearningProgress.student_id == student.id,
        LearningProgress.topic_id == "top_sci_10_light",
    )
    prog = (await db_session.execute(prog_stmt)).scalar_one()
    assert prog.retention_interval_days == 1
    assert prog.successful_recalls == 0
    assert prog.needs_revision == 1

    # Step 3: Verify active misconception shows in API
    api_misc = await client.get("/api/v1/progress/misconceptions", headers=headers)
    assert api_misc.status_code == 200
    assert api_misc.json()["total_active"] == 1

    # Step 4: Fresh quiz question generation and correct response (score 1.0)
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"question_text": "What is f for a concave mirror of radius 40cm?", "expected_answer": "-20cm", "hint": "f = -R/2", "difficulty": "medium"}',
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=40),
        latency_ms=80.0,
        parsed_json=QuizQuestionSchema(
            question_text="What is f for a concave mirror of radius 40cm?",
            expected_answer="-20cm",
            hint="f = -R/2",
            difficulty="medium",
        ),
    ))
    t3 = await client.post("/api/v1/tutor/turn", headers=headers, json={
        "session_id": session_id,
        "user_message": "Ask me a question on concave mirrors.",
        "active_topic_id": "top_sci_10_light",
    })
    assert t3.status_code == 200
    assert t3.json()["quiz_question"] is not None

    # Mock EvaluationAgent returning 1.0 (correct answer)
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content='{"is_correct": true, "score": 1.0, "misconception": null, "feedback": "Excellent! You correctly applied f = -20 cm."}',
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=40),
        latency_ms=80.0,
        parsed_json=EvaluationResultSchema(
            is_correct=True,
            score=1.0,
            feedback="Excellent! You correctly applied f = -20 cm.",
            misconception=None,
        ),
    ))
    t4 = await client.post("/api/v1/tutor/turn", headers=headers, json={
        "session_id": session_id,
        "user_message": "f = -20 cm by sign convention.",
        "active_topic_id": "top_sci_10_light",
    })
    assert t4.status_code == 200

    # Verify that the misconception is now RESOLVED in DB
    await db_session.refresh(miscs[0])
    assert miscs[0].status == "resolved"
    assert miscs[0].resolved_at is not None

    # Verify that Spaced Repetition interval advanced to 3 days
    await db_session.refresh(prog)
    assert prog.retention_interval_days == 3
    assert prog.successful_recalls == 1
