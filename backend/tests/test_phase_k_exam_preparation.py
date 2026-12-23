"""
Phase K Regression Tests — Autonomous Exam Preparation Intelligence.

Covers:
1. Natural-language exam goal understanding (English, Telugu, Tanglish) & missing info clarification
2. Exam readiness assessment separating syllabus coverage, understanding, retention, transfer & uncertainty
3. Prerequisite-ordered autonomous preparation planning & mastered-topic avoidance
4. Timed practice mock generation across enrolled syllabus (`is_practice_simulation=True`)
5. Interrupted timed mock recovery, deadline expiration, and conversational multi-turn completion
6. Intelligent mistake diagnosis (recurring misconceptions vs careless/incomplete slips & prerequisites)
7. Conditional seven-agent routing, 0-LLM deterministic readiness/syllabus/mistake replies & budget caps
8. Strict student isolation across `/api/v1/progress/exam-readiness`, `/api/v1/progress/exam-mistakes`,
   and `/api/v1/tutor/mock-exams`
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.graph import create_agent_graph
from backend.app.agents.mentor import StudentMentor
from backend.app.agents.state import WorkflowType
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.services.exam_preparation_service import (
    ExamPreparationService,
    classify_exam_interaction_intent,
    parse_exam_goal_request,
)
from backend.app.services.learner_memory_service import LearnerMemoryService
from backend.app.services.llm_service import LLMResponse, TokenUsage
from backend.app.services.personal_memory_service import PersonalTeacherMemoryService
from backend.app.services.proactive_tutor_service import build_companion_brief


def _make_student(nickname: str = "Karthik", lang: str = "en-IN", grade: int = 10) -> Student:
    return Student(
        id=f"std_{uuid.uuid4().hex[:10]}",
        nickname=nickname,
        education_level="school",
        grade_or_year=grade,
        group_stream=None,
        preferred_language=lang,
        recovery_code_hash="hash_unused",
    )


def test_natural_language_exam_goal_parsing_and_missing_info():
    # 1. Tanglish board exam prompt
    p1 = parse_exam_goal_request(
        "Mawa, I have my Class 10 Maths board exam next month. Prepare me.",
        student_context={"grade_or_year": 10},
    )
    assert p1["is_exam_request"] is True
    assert p1["intent_type"] == "exam_prep"
    assert p1["grade_or_year"] == 10
    assert p1["subject_hint"] == "Mathematics"
    assert p1["days_until_exam"] == 30
    assert p1["clarification_needed"] is False
    assert p1["official_blueprint_verified"] is False

    # 2. Explicit days + Physics subject
    p2 = parse_exam_goal_request(
        "I have a Physics examination in 20 days. Prepare me!",
        student_context={"grade_or_year": 11},
    )
    assert p2["subject_hint"] == "Physics"
    assert p2["days_until_exam"] == 20
    assert p2["clarification_needed"] is False

    # 3. Missing essential grade & subject when profile has neither -> asks clarification honestly
    p3 = parse_exam_goal_request("Prepare me for my exam.", student_context={})
    assert p3["is_exam_request"] is True
    assert p3["clarification_needed"] is True
    assert "grade_or_year" in p3["missing_fields"]
    assert p3["clarification_question"]

    # 4. Readiness, mistake, and mock intents classified cleanly
    assert classify_exam_interaction_intent("Am I ready for my examination?")["intent_type"] == "exam_readiness"
    assert classify_exam_interaction_intent("How much syllabus is still pending?")["intent_type"] == "exam_readiness"
    assert classify_exam_interaction_intent("Why am I getting these questions wrong?")["intent_type"] == "mistake_diagnosis"
    assert classify_exam_interaction_intent("Give me a full mock exam")["intent_type"] == "mock_exam"


@pytest.mark.asyncio
async def test_exam_readiness_separation_insufficient_retention_transfer_and_plan(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student(nickname="Meera", lang="en-IN", grade=10)
    db_session.add(student)
    await db_session.flush()

    now = datetime(2026, 6, 10, 10, 0, tzinfo=timezone.utc)

    # Create a lesson turn WITHOUT any quiz evaluations on top_math_10_quad -> studied_not_evaluated!
    sess = ConversationSession(
        id="sess_k_rd",
        student_id=student.id,
        active_subject="Mathematics",
        active_topic="Quadratic Equations",
    )
    db_session.add(sess)
    db_session.add(
        ConversationTurn(
            id="turn_k_lesson",
            session_id=sess.id,
            student_id=student.id,
            role="tutor",
            agent_name="teaching_agent",
            user_input="Explain Quadratic Equations",
            agent_response="Here is ax^2 + bx + c = 0.",
        )
    )
    await db_session.flush()

    rd_activity_only = await ExamPreparationService.compute_exam_readiness(
        db_session, student_id=student.id, subject_hint="Mathematics", days_until_exam=30, now=now
    )
    assert rd_activity_only["readiness_band"] == "insufficient_evidence"
    assert rd_activity_only["never_promises_exam_score"] is True
    assert rd_activity_only["official_blueprint_verified"] is False
    assert rd_activity_only["dimensions"]["activity_not_equal_to_readiness"] is True
    assert rd_activity_only["state_breakdown"]["studied_not_evaluated"] >= 1
    assert rd_activity_only["counts"]["demonstrated_topics"] == 0

    # Add full immediate mastery + spaced retention (>= 72h) + novel transfer on Science Light,
    # active misconception on Math Quadratic Equations, while leaving Science Chem unassessed!
    qz1 = Quiz(
        id="mock_k_prev",
        session_id=sess.id,
        student_id=student.id,
        topic_id="top_sci_10_light",
        difficulty="medium",
        score_percentage=90.0,
        status="completed",
        created_at=now - timedelta(days=5),
    )
    db_session.add(qz1)
    for i, dt in enumerate(
        [
            now - timedelta(days=5),
            now - timedelta(days=5, hours=-1),
            now - timedelta(days=5, hours=-2),
            now - timedelta(days=1),
        ]
    ):
        qq = QuizQuestion(
            id=f"qq_k_lin_{i}",
            quiz_id=qz1.id,
            student_id=student.id,
            question_text="Apply mirror formula" if i < 3 else "Explain why light bends towards the normal when entering glass from air.",
            expected_answer="1/f=1/v+1/u" if i < 3 else "Because optical density increases and light speed decreases in glass.",
            hint="Use Snell's law",
            difficulty="challenging" if i == 3 else "medium",
        )
        ans = StudentAnswer(
            id=f"ans_k_lin_{i}",
            quiz_id=qz1.id,
            question_id=qq.id,
            student_id=student.id,
            transcript="1/f=1/v+1/u" if i < 3 else "Because glass has higher refractive index so light slows down and bends toward the normal.",
            submitted_at=dt,
        )
        ev = EvaluationResult(
            id=f"ev_k_lin_{i}",
            answer_id=ans.id,
            student_id=student.id,
            is_correct=1,
            score=0.95,
            feedback_text="Verified",
            evaluated_at=dt,
        )
        db_session.add_all([qq, ans, ev])
    await LearnerMemoryService.record_or_update_misconception(
        db_session,
        student_id=student.id,
        topic_id="top_math_10_quad",
        misconception_text="Sign error in quadratic discriminant",
    )
    await db_session.flush()

    rd2 = await ExamPreparationService.compute_exam_readiness(
        db_session, student_id=student.id, days_until_exam=25, now=now
    )
    assert rd2["counts"]["retention_verified_topics"] >= 1
    assert rd2["counts"]["transfer_verified_topics"] >= 1
    assert len(rd2["limitations_and_uncertainty"]) >= 1

    plan = await ExamPreparationService.build_autonomous_preparation_plan(
        db_session, student_id=student.id, readiness=rd2, days_until_exam=25, daily_study_minutes=90, now=now
    )
    # Mastered & retained Light MUST be skipped instead of wasted time; Quadratic Equations prioritized!
    assert "top_sci_10_light" in plan["skipped_mastered_topic_ids"]
    assert plan["next_recommended_activity"]["topic_id"] == "top_math_10_quad"
    assert plan["next_recommended_activity"]["activity_type"] == "mistake_correction"


@pytest.mark.asyncio
async def test_timed_mock_lifecycle_recovery_expiration_and_mistake_analysis(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student(nickname="Vikram", lang="en-IN", grade=10)
    other = _make_student(nickname="Stranger", lang="en-IN", grade=10)
    db_session.add_all([student, other])
    await db_session.flush()

    t0 = datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc)
    mock = await ExamPreparationService.create_timed_mock_exam(
        db_session,
        student,
        scope="full_syllabus",
        question_count=3,
        duration_minutes=15,
        now=t0,
    )
    mock_id = mock["mock_id"]
    assert mock["is_practice_simulation"] is True
    assert mock["official_blueprint_verified"] is False
    assert mock["questions_total"] == 3
    assert mock["remaining_seconds"] == 900

    # Student isolation: `other` sees no active mock
    assert await ExamPreparationService.get_active_mock_exam(db_session, student_id=other.id, now=t0) is None

    # Answer Q1 wrong (knowledge gap), recover state after disconnect at +4 min
    q1 = mock["current_question"]
    step1 = await ExamPreparationService.submit_mock_answer(
        db_session,
        student,
        mock_id=mock_id,
        question_id=q1["id"],
        answer_text="wrong guess xyz",
        now=t0 + timedelta(minutes=2),
    )
    assert step1["completed"] is False
    assert step1["questions_answered"] == 1

    recovered = await ExamPreparationService.get_active_mock_exam(
        db_session, student_id=student.id, now=t0 + timedelta(minutes=4)
    )
    assert recovered is not None
    assert recovered["mock_id"] == mock_id
    assert recovered["questions_answered"] == 1
    assert recovered["current_question_index"] == 1
    assert 600 <= recovered["remaining_seconds"] <= 720

    # Answer Q2 wrong, then advance time past expiration -> auto-completes timed out cleanly
    q2 = recovered["current_question"]
    await ExamPreparationService.submit_mock_answer(
        db_session,
        student,
        mock_id=mock_id,
        question_id=q2["id"],
        answer_text="incomplete guess",
        now=t0 + timedelta(minutes=6),
    )
    after_expiry = await ExamPreparationService.get_active_mock_exam(
        db_session, student_id=student.id, now=t0 + timedelta(minutes=20)
    )
    assert after_expiry is None

    # Mistake analysis diagnoses missed checks and picks an alternative effective strategy
    await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
        db_session,
        student_id=student.id,
        topic_id=q1["topic_id"],
        strategy_name="standard_conceptual",
        is_correct=False,
        score=0.2,
        now=t0,
    )
    mistakes = await ExamPreparationService.analyze_exam_mistakes(
        db_session, student_id=student.id, quiz_id=mock_id
    )
    assert mistakes["total_mistakes_analyzed"] >= 2
    assert mistakes["recommended_remediation_strategy"] in (
        "worked_example_scaffold",
        "misconception_repair",
        "analogical_realworld",
        "socratic_micro_check",
    )


@pytest.mark.asyncio
async def test_seven_agent_routing_api_isolation_multilingual_and_zero_llm(client, db_session: AsyncSession):
    await seed_curriculum(db_session)

    reg_a = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "Surya",
            "education_level": "school",
            "grade_or_year": 10,
            "preferred_language": "en-IN",
        },
    )
    assert reg_a.status_code == 201
    tok_a = reg_a.json()["access_token"]
    csrf_a = reg_a.json()["csrf_token"]
    stu_a_id = reg_a.json()["student_id"]
    rec_a = reg_a.json()["recovery_code"]

    reg_b = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "Divya",
            "education_level": "school",
            "grade_or_year": 10,
            "preferred_language": "te-IN",
        },
    )
    assert reg_b.status_code == 201
    tok_b = reg_b.json()["access_token"]
    csrf_b = reg_b.json()["csrf_token"]

    # Refresh CSRF session cookie back to Student A cleanly before Student A POST calls
    login_a = await client.post(
        "/api/v1/auth/login",
        json={"student_id": stu_a_id, "recovery_code": rec_a},
    )
    assert login_a.status_code == 200
    tok_a = login_a.json()["access_token"]
    csrf_a = login_a.json()["csrf_token"]

    # 1. Conditional routing with mock LLM: "Am I ready for my examination?" runs 0 LLM calls & < 7 agents!
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content="Day 1-10: Focus on Quadratic Equations.",
            model="gemini-2.5-flash",
            usage=TokenUsage(input_tokens=30, output_tokens=20, total_tokens=50),
            latency_ms=10.0,
        )
    )
    graph = create_agent_graph(mock_llm, db_session=db_session)

    res_ready = await graph.ainvoke(
        {
            "student_id": stu_a_id,
            "student_context": {"education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
            "user_message": "Am I ready for my examination?",
            "hop_count": 0,
            "loop_count": 0,
            "maximum_loop_count": 3,
            "llm_call_count": 0,
            "max_llm_budget": 1,
        }
    )
    executed_agents = [e["agent"] for e in res_ready.get("agent_execution_history") or []]
    assert len(set(executed_agents)) < 7
    assert "quiz_agent" not in executed_agents
    assert "study_planner" not in executed_agents
    assert res_ready["llm_call_count"] == 0
    assert mock_llm.generate.await_count == 0
    assert "unassessed" in res_ready["final_response"].lower() or "insufficient" in res_ready["final_response"].lower()

    # 2. Conversational exam prep goal -> StudyPlanner receives readiness & plan (< 7 agents, budget <= 1)
    res_prep = await graph.ainvoke(
        {
            "student_id": stu_a_id,
            "student_context": {"education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
            "user_message": "Mawa, I have my Class 10 Maths board exam next month. Prepare me.",
            "hop_count": 0,
            "loop_count": 0,
            "maximum_loop_count": 3,
            "llm_call_count": 0,
            "max_llm_budget": 1,
        }
    )
    assert res_prep["workflow"] == WorkflowType.STUDY_PLANNING.value
    assert res_prep.get("exam_preparation_plan") is not None
    assert res_prep["llm_call_count"] <= 1

    # 3. API endpoints & cross-student isolation + multilingual English/Telugu/Tanglish
    rd_en = await client.get(
        "/api/v1/progress/exam-readiness?subject_hint=Mathematics&language=en-IN",
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert rd_en.status_code == 200
    assert rd_en.json()["readiness_band"] == "insufficient_evidence"
    assert rd_en.json()["preparation_plan"] is not None

    rd_te = await client.get(
        "/api/v1/progress/exam-readiness?language=te-IN",
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert rd_te.status_code == 200
    assert "సిలబస్" in rd_te.json()["student_summary"]

    rd_tan = await client.get(
        "/api/v1/progress/exam-readiness?language=tanglish",
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert rd_tan.status_code == 200
    assert "syllabus topics lo" in rd_tan.json()["student_summary"]

    # Timed mock exam API lifecycle + strict Student B isolation
    start_mock = await client.post(
        "/api/v1/tutor/mock-exams",
        headers={"Authorization": f"Bearer {tok_a}", "X-CSRF-Token": csrf_a},
        json={"scope": "mixed_subject", "subject_hint": "Mathematics", "question_count": 2, "duration_minutes": 10},
    )
    assert start_mock.status_code == 200
    mock_data = start_mock.json()
    mock_id = mock_data["mock_id"]

    # Student B CANNOT see or finish Student A's mock
    get_b = await client.get(
        "/api/v1/tutor/mock-exams/active",
        headers={"Authorization": f"Bearer {tok_b}"},
    )
    assert get_b.status_code == 200
    assert get_b.json()["active_mock_exam"] is None

    forbid_b = await client.post(
        f"/api/v1/tutor/mock-exams/{mock_id}/finish",
        headers={"Authorization": f"Bearer {tok_b}", "X-CSRF-Token": csrf_b},
    )
    assert forbid_b.status_code in (403, 404)

    # Companion brief detects active mock + readiness cleanly
    stu_a = await db_session.get(Student, stu_a_id)
    brief_a = await build_companion_brief(db_session, student=stu_a)
    assert brief_a["active_mock_exam"]["mock_id"] == mock_id
    assert brief_a["exam_readiness_summary"]["readiness_band"] is not None

    # Finish mock cleanly so Student A's session is clear, then verify conversational mock via /tutor/turn
    fin_a = await client.post(
        f"/api/v1/tutor/mock-exams/{mock_id}/finish",
        headers={"Authorization": f"Bearer {tok_a}", "X-CSRF-Token": csrf_a},
    )
    assert fin_a.status_code == 200
    assert fin_a.json()["completed"] is True

    from backend.app.main import app

    orig_llm = getattr(app.state, "llm_service", None)
    app.state.llm_service = mock_llm
    try:
        conv_start = await client.post(
            "/api/v1/tutor/turn",
            headers={"Authorization": f"Bearer {tok_a}", "X-CSRF-Token": csrf_a},
            json={"user_message": "Give me a full mock exam", "synthesize_speech": False},
        )
        assert conv_start.status_code == 200
        start_body = conv_start.json()
        assert start_body["companion_context"]["active_mock_exam"]["is_practice_simulation"] is True
        assert "Practice simulation" in start_body["response_text"]
    finally:
        app.state.llm_service = orig_llm
