"""
Phase E Regression Tests — Autonomous Learning Goals, Bounded Long-Term Memory,
Tutor Self-Evaluation & Strategy Switching, Multi-Agent Handoffs, and Consent Controls.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.graph import create_agent_graph
from backend.app.agents.orchestrator import MasterOrchestrator
from backend.app.agents.planner import StudyPlanner
from backend.app.agents.state import WorkflowType
from backend.app.agents.teacher import TeachingAgent
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.models.study_plan import StudyMilestone, StudyPlan
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.services.autonomous_goal_service import (
    AutonomousGoalService,
    TEACHING_STRATEGIES,
    choose_autonomous_next_action,
    detect_confusion_signal,
    parse_goal_request,
    retrieve_relevant_student_memory,
    select_next_teaching_strategy,
)
from backend.app.services.llm_service import LLMResponse, TokenUsage


def _make_student(nickname: str = "Ravi", lang: str = "en-IN", grade: int = 10) -> Student:
    return Student(
        id=f"std_{uuid.uuid4().hex[:10]}",
        nickname=nickname,
        education_level="school",
        grade_or_year=grade,
        group_stream=None,
        preferred_language=lang,
        recovery_code_hash="hash_unused",
    )


def test_parse_goal_request_and_confusion_detection_bilingual():
    parsed_en = parse_goal_request("My learning goal is to master Quadratic Equations in 5 days")
    assert parsed_en["is_goal_request"] is True
    assert parsed_en["target_days"] == 5
    assert "quadratic equations" in parsed_en["goal_title"].lower()

    parsed_te = parse_goal_request("నా లక్ష్యం వర్గ సమీకరణాలు పూర్తి చేయడం")
    assert parsed_te["is_goal_request"] is True
    assert parsed_te["is_telugu"] is True

    assert parse_goal_request("What is photosynthesis?")["is_goal_request"] is False
    assert detect_confusion_signal("I am still confused, can you explain differently?") is True
    assert detect_confusion_signal("నాకు ఇంకా అర్థం కాలేదు వేరే విధంగా చెప్పండి") is True
    assert detect_confusion_signal("Thanks, got it!") is False


def test_tutor_self_evaluation_switches_strategy_when_student_confused():
    first = select_next_teaching_strategy(previous_strategy=None, confusion_detected=False)
    assert first["recommended_strategy"] == "standard_conceptual"
    assert first["switched"] is False

    second = select_next_teaching_strategy(
        previous_strategy=first["recommended_strategy"],
        confusion_detected=True,
    )
    assert second["switched"] is True
    assert second["effectiveness"] == "needs_strategy_switch"
    assert second["recommended_strategy"] != first["recommended_strategy"]
    assert second["recommended_strategy"] in TEACHING_STRATEGIES

    third = select_next_teaching_strategy(
        previous_strategy=second["recommended_strategy"],
        confusion_detected=True,
        loop_count=1,
    )
    assert third["switched"] is True
    assert third["recommended_strategy"] != second["recommended_strategy"]


@pytest.mark.asyncio
async def test_goal_decomposition_idempotency_and_consent_protection(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student(nickname="Ananya")
    db_session.add(student)
    await db_session.flush()

    # 1. Proposed goal stays awaiting_confirmation when auto_confirm=False
    prop = await AutonomousGoalService.propose_or_create_goal(
        db_session,
        student,
        title="Master Class 10 Mathematics",
        target_days=10,
        topic_hint="Quadratic Equations",
        auto_confirm=False,
    )
    assert prop["created"] is True
    assert prop["requires_confirmation"] is True
    assert prop["plan"].status == "paused"
    assert len(prop["milestones"]) >= 1

    # 2. Idempotent reuse does not duplicate StudyPlan or milestones
    dup = await AutonomousGoalService.propose_or_create_goal(
        db_session,
        student,
        title="Master Class 10 Mathematics!",
        target_days=10,
        topic_hint="Quadratic Equations",
        auto_confirm=False,
    )
    assert dup["created"] is False
    assert dup["idempotent_reuse"] is True
    assert dup["plan"].id == prop["plan"].id

    # 3. Explicit confirmation activates the proposed plan
    confirmed = await AutonomousGoalService.confirm_goal(
        db_session,
        student_id=student.id,
        plan_id=prop["plan"].id,
    )
    assert confirmed is not None
    assert confirmed.status == "active"

    # 4. Proposing a second goal while one is active NEVER silently overwrites the active plan
    second_prop = await AutonomousGoalService.propose_or_create_goal(
        db_session,
        student,
        title="Master Light & Electricity",
        target_days=7,
        auto_confirm=True,  # Conflicting active plan forces consent hold
    )
    assert second_prop["created"] is True
    assert second_prop["plan"].status == "paused"
    assert second_prop["requires_confirmation"] is True
    await db_session.refresh(confirmed)
    assert confirmed.status == "active"


@pytest.mark.asyncio
async def test_milestone_completion_requires_verified_mastery_evidence(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student(nickname="Vikram")
    db_session.add(student)
    await db_session.flush()

    created = await AutonomousGoalService.propose_or_create_goal(
        db_session,
        student,
        title="Master Quadratic Equations",
        target_days=7,
        explicit_topic_id="top_math_10_quad",
        auto_confirm=True,
    )
    plan = created["plan"]
    ms_first = created["milestones"][0]
    assert ms_first.topic_id == "top_math_10_quad"
    assert ms_first.is_completed == 0

    now = datetime.now(timezone.utc)
    sess = ConversationSession(
        id="sess_1",
        student_id=student.id,
        active_subject="Mathematics",
        active_topic="Quadratic Equations",
    )
    db_session.add(sess)
    await db_session.flush()
    # Seed 1 single lucky correct answer -> must NOT complete milestone
    q1 = Quiz(
        id="qz_1",
        session_id="sess_1",
        student_id=student.id,
        topic_id="top_math_10_quad",
        difficulty="easy",
        score_percentage=100.0,
        status="completed",
        created_at=now,
    )
    qq1 = QuizQuestion(
        id="qq_1",
        quiz_id=q1.id,
        student_id=student.id,
        question_text="Solve x^2=4",
        expected_answer="2",
        hint="Take the square root",
        difficulty="easy",
    )
    ans1 = StudentAnswer(id="ans_1", quiz_id=q1.id, question_id=qq1.id, student_id=student.id, transcript="2")
    ev1 = EvaluationResult(id="ev_1", answer_id=ans1.id, student_id=student.id, is_correct=1, score=1.0, feedback_text="Good")
    db_session.add_all([q1, qq1, ans1, ev1])
    await db_session.flush()

    rec1 = await AutonomousGoalService.reconcile_milestone_progress(
        db_session, student_id=student.id, evaluated_topic_id="top_math_10_quad", now=now
    )
    assert rec1["updated_milestones"] == []
    await db_session.refresh(ms_first)
    assert ms_first.is_completed == 0

    # Add 2 more strong verified answers (total 3 evaluated questions, strong mastery & confidence >= 0.5)
    for idx in (2, 3):
        qq = QuizQuestion(
            id=f"qq_{idx}",
            quiz_id=q1.id,
            student_id=student.id,
            question_text=f"Solve problem {idx}",
            expected_answer="4",
            hint="Simplify carefully",
            difficulty="medium",
        )
        ans = StudentAnswer(id=f"ans_{idx}", quiz_id=q1.id, question_id=qq.id, student_id=student.id, transcript="4")
        ev = EvaluationResult(id=f"ev_{idx}", answer_id=ans.id, student_id=student.id, is_correct=1, score=0.95, feedback_text="Correct")
        db_session.add_all([qq, ans, ev])
    db_session.add(
        LearningProgress(
            id="lp_quad",
            student_id=student.id,
            topic_id="top_math_10_quad",
            mastery_score=0.92,
            practice_count=3,
        )
    )
    await db_session.flush()

    rec2 = await AutonomousGoalService.reconcile_milestone_progress(
        db_session, student_id=student.id, evaluated_topic_id="top_math_10_quad", now=now
    )
    assert ms_first.id in rec2["updated_milestones"]
    await db_session.refresh(ms_first)
    assert ms_first.is_completed == 1
    assert plan.status in ("active", "completed")


@pytest.mark.asyncio
async def test_goal_api_routes_enforce_student_isolation_and_confirm_flow(client, db_session: AsyncSession):
    await seed_curriculum(db_session)

    # Register Student A first and propose own goal before registering Student B
    reg_a = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "Meera",
            "education_level": "school",
            "grade_or_year": 10,
            "preferred_language": "en-IN",
        },
    )
    assert reg_a.status_code == 201
    tok_a = reg_a.json()["access_token"]
    csrf_a = reg_a.json()["csrf_token"]

    # Student A proposes goal (confirm=False -> paused proposal)
    create_res = await client.post(
        "/api/v1/tutor/goals",
        headers={"Authorization": f"Bearer {tok_a}", "X-CSRF-Token": csrf_a},
        json={"title": "Master Algebra Basics", "target_days": 5, "topic_id": "top_math_10_quad", "confirm": False},
    )
    assert create_res.status_code == 200
    c_body = create_res.json()
    assert c_body["requires_confirmation"] is True
    plan_id = c_body["active_goal"]["plan_id"]

    reg_b = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "Karthik",
            "education_level": "school",
            "grade_or_year": 10,
            "preferred_language": "en-IN",
        },
    )
    assert reg_b.status_code == 201
    tok_b = reg_b.json()["access_token"]
    csrf_b = reg_b.json()["csrf_token"]

    # Student B must NOT see or confirm Student A's plan
    get_b = await client.get(
        "/api/v1/tutor/goals",
        headers={"Authorization": f"Bearer {tok_b}"},
    )
    assert get_b.status_code == 200
    assert get_b.json()["active_goal"] is None

    confirm_b = await client.post(
        f"/api/v1/tutor/goals/{plan_id}/confirm",
        headers={"Authorization": f"Bearer {tok_b}", "X-CSRF-Token": csrf_b},
    )
    assert confirm_b.status_code == 404

    # Re-login / confirm Student A's own plan cleanly with fresh CSRF cookie for Student A
    login_a = await client.post(
        "/api/v1/auth/login",
        json={
            "student_id": reg_a.json()["student_id"],
            "recovery_code": reg_a.json()["recovery_code"],
        },
    )
    assert login_a.status_code == 200
    tok_a2 = login_a.json()["access_token"]
    csrf_a2 = login_a.json()["csrf_token"]

    confirm_a = await client.post(
        f"/api/v1/tutor/goals/{plan_id}/confirm",
        headers={"Authorization": f"Bearer {tok_a2}", "X-CSRF-Token": csrf_a2},
    )
    assert confirm_a.status_code == 200
    assert confirm_a.json()["active_goal"]["status"] == "active"
    assert confirm_a.json()["active_goal"]["awaiting_confirmation"] is False


@pytest.mark.asyncio
async def test_multi_agent_graph_handoff_contracts_and_strategy_switch_via_http(client, db_session: AsyncSession):
    from backend.app.main import app

    await seed_curriculum(db_session)
    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "Surya",
            "education_level": "school",
            "grade_or_year": 10,
            "preferred_language": "en-IN",
        },
    )
    assert reg.status_code == 201
    tok = reg.json()["access_token"]
    csrf = reg.json()["csrf_token"]

    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content="Clear conceptual explanation with $ax^2 + bx + c = 0$.",
            model="gemini-2.5-flash",
            usage=TokenUsage(input_tokens=40, output_tokens=30, total_tokens=70),
            latency_ms=15.0,
        )
    )
    orig_llm = getattr(app.state, "llm_service", None)
    app.state.llm_service = mock_llm
    try:
        # Turn 1: initial explanation
        t1 = await client.post(
            "/api/v1/tutor/turn",
            headers={"Authorization": f"Bearer {tok}", "X-CSRF-Token": csrf},
            json={"user_message": "Explain Quadratic Equations", "active_topic_id": "top_math_10_quad"},
        )
        assert t1.status_code == 200
        d1 = t1.json()
        assert d1["companion_context"]["teaching_strategy"] == "standard_conceptual"
        assert d1["companion_context"]["strategy_adapted"] is False

        # Turn 2: student expresses confusion -> agent switches strategy rather than repeating same approach
        t2 = await client.post(
            "/api/v1/tutor/turn",
            headers={"Authorization": f"Bearer {tok}", "X-CSRF-Token": csrf},
            json={
                "session_id": d1["session_id"],
                "user_message": "I am still confused, explain Quadratic Equations differently",
                "active_topic_id": "top_math_10_quad",
            },
        )
        assert t2.status_code == 200
        d2 = t2.json()
        assert d2["companion_context"]["strategy_adapted"] is True
        assert d2["companion_context"]["teaching_strategy"] != d1["companion_context"]["teaching_strategy"]
        assert d2["companion_context"]["teaching_strategy"] == "analogical_realworld"

        # Verify latency_breakdown_json was NOT overloaded on ConversationTurn
        turns = (
            await db_session.execute(
                select(ConversationTurn).where(ConversationTurn.session_id == d1["session_id"])
            )
        ).scalars().all()
        assert all(turn.latency_breakdown_json is None for turn in turns)
    finally:
        app.state.llm_service = orig_llm


@pytest.mark.asyncio
async def test_graph_handoff_contracts_and_relevant_memory_bounds(db_session: AsyncSession):
    await seed_curriculum(db_session)
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content="Milestone study plan ready.",
            model="gemini-2.5-flash",
            usage=TokenUsage(input_tokens=30, output_tokens=20, total_tokens=50),
            latency_ms=10.0,
        )
    )
    graph = create_agent_graph(llm_service=mock_llm, db_session=db_session)
    res = await graph.ainvoke(
        {
            "student_id": "std_graph_e",
            "user_message": "My goal is to master Quadratic Equations in 5 days",
            "student_context": {"education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
            "hop_count": 0,
            "loop_count": 0,
            "maximum_loop_count": 3,
            "llm_call_count": 0,
            "max_llm_budget": 1,
            "llm_usage_events": [],
        }
    )
    assert res["workflow"] == WorkflowType.STUDY_PLANNING.value
    assert len(res.get("agent_handoffs") or []) >= 1
    assert res["agent_handoffs"][0]["from_agent"] == "orchestrator"
    assert res["agent_handoffs"][0]["to_agent"] == "study_planner"
    assert mock_llm.generate.await_count <= 1

    # Bounded relevant memory check
    mem = retrieve_relevant_student_memory(
        knowledge_profile={
            "weak_topics": [{"topic_id": f"t{i}", "topic_title": f"Topic {i}"} for i in range(6)],
            "strong_topics": [{"topic_id": f"s{i}", "topic_title": f"Strong {i}"} for i in range(6)],
        },
        active_misconceptions=[{"title": f"Misc {i}", "occurrence_count": i + 1} for i in range(6)],
        previous_teaching_strategy="analogical_realworld",
    )
    assert len(mem["weak_topics"]) == 3
    assert len(mem["strong_topics"]) == 3
    assert len(mem["active_misconceptions"]) == 3
    assert mem["previous_teaching_strategy"] == "analogical_realworld"

    dec = choose_autonomous_next_action({"learning_goal_state": {"awaiting_confirmation": True}})
    assert dec["decision"] == "await_goal_confirmation"
    assert dec["requires_consent"] is True
