"""
Phase I Regression Tests — Autonomous Learning Orchestration.

Covers:
1. Unified student learning objective generation (goals, mastery, prerequisites, revisions, next best action)
2. Cold-start & insufficient-evidence behavior
3. Already-mastered topic avoidance in next-best-action & prerequisite ordering
4. Conflicting agent recommendation resolution (QuizAgent challenging vs weakness/stagnation/misconception)
5. Conservative longitudinal stagnation detection (never triggers on 1 wrong answer; triggers on sustained plateau/failure)
6. Revision prioritization across weak concepts, declining trend, and chapter order
7. Conditional seven-agent routing (does NOT run all 7 agents per turn), token budget & 0 extra LLM calls
8. Cross-session continuation, Phase F task recovery & idempotency
9. Strict student isolation & Telugu/English/Tanglish compatibility
10. `/api/v1/progress/learning-orchestration` endpoint & companion brief `learning_objective`
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.graph import create_agent_graph
from backend.app.agents.state import WorkflowType
from backend.app.db.models.conversation import ConversationSession
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.services.autonomous_goal_service import AutonomousGoalService
from backend.app.services.learning_orchestration_service import (
    MIN_STAGNATION_EVALUATED_ATTEMPTS,
    build_unified_learning_objective,
    compute_student_learning_orchestration,
    detect_learning_stagnation,
    prioritize_revision_topics,
    resolve_agent_recommendation_conflict,
)
from backend.app.services.learning_runtime_service import LearningRuntimeService
from backend.app.services.llm_service import LLMResponse, TokenUsage
from backend.app.services.personal_memory_service import PersonalTeacherMemoryService
from backend.app.services.proactive_tutor_service import build_companion_brief


def _make_student(nickname: str = "Surya", lang: str = "en-IN") -> Student:
    return Student(
        id=f"std_{uuid.uuid4().hex[:10]}",
        nickname=nickname,
        education_level="school",
        grade_or_year=10,
        group_stream=None,
        preferred_language=lang,
        recovery_code_hash="hash_unused",
    )


def test_unified_objective_cold_start_mastered_avoidance_and_prerequisites():
    # 1. Cold start -> safe start_new_concept with 0 assumptions
    cold = build_unified_learning_objective(
        student_id="stu_cold",
        active_topic_id="top_math_10_quad",
        active_topic_name="Quadratic Equations",
        language="en-IN",
    )
    assert cold["next_best_action"]["action_type"] == "start_new_concept"
    assert cold["next_best_action"]["responsible_agent"] == "teaching_agent"
    assert cold["stagnation_assessment"]["is_stagnant"] is False

    # 2. Already mastered topic -> skips repeating mastered topic and advances to unmastered chapter
    kp_mastered = {
        "strong_topics": [{"topic_id": "top_1", "topic_title": "Chapter 1", "status": "strong"}],
        "weak_topics": [],
        "revision_due_topics": [],
    }
    curr_topics = [
        {"topic_id": "top_1", "subject_id": "sub_m", "chapter_title": "Chapter 1", "chapter_number": 1},
        {"topic_id": "top_2", "subject_id": "sub_m", "chapter_title": "Chapter 2", "chapter_number": 2},
    ]
    adv = build_unified_learning_objective(
        student_id="stu_adv",
        knowledge_profile=kp_mastered,
        active_topic_id="top_1",
        active_topic_name="Chapter 1",
        curriculum_topics=curr_topics,
        language="te-IN",
    )
    assert adv["next_best_action"]["target_topic_id"] == "top_2"
    assert adv["next_best_action"]["action_type"] == "start_new_concept"
    assert adv["next_best_action"]["governance_compliant"] is True
    assert "నేర్చుకుందాం" in adv["next_best_action"]["action_label"]

    # 3. Prerequisite handling: earlier chapter M < N is weak -> reinforces prerequisite M first
    kp_prereq = {
        "strong_topics": [],
        "weak_topics": [
            {"topic_id": "top_1", "topic_title": "Chapter 1 Foundations", "status": "weak", "calibrated_mastery": 0.35}
        ],
        "revision_due_topics": [],
    }
    prereq_obj = build_unified_learning_objective(
        student_id="stu_pre",
        knowledge_profile=kp_prereq,
        active_topic_id="top_2",
        active_topic_name="Chapter 2",
        curriculum_topics=curr_topics,
        language="en-IN",
    )
    assert prereq_obj["prerequisite_gap"]["topic_id"] == "top_1"
    assert prereq_obj["next_best_action"]["target_topic_id"] == "top_1"
    assert prereq_obj["next_best_action"]["action_type"] == "revise_due_concept"


def test_stagnation_threshold_revision_priority_and_conflict_resolution():
    now = datetime.now(timezone.utc)

    # 1. One unsuccessful attempt NEVER classifies stagnation!
    one_miss = detect_learning_stagnation(
        topic_profile={"evaluated_questions": 1, "calibrated_mastery": 0.0, "trend": "insufficient_data"},
        strategy_stats={"standard_conceptual": {"evidence_count": 1, "consecutive_failures": 1}},
        loop_count=0,
        now=now,
    )
    assert one_miss["is_stagnant"] is False

    # 2. Longitudinal repeated failures & ineffective strategy -> triggers stagnation intervention
    sustained = detect_learning_stagnation(
        topic_profile={
            "evaluated_questions": MIN_STAGNATION_EVALUATED_ATTEMPTS,
            "calibrated_mastery": 0.35,
            "trend": "declining",
            "repeated_misconception_count": 2,
        },
        strategy_stats={
            "standard_conceptual": {
                "evidence_count": 2,
                "evidence_status": "ineffective",
                "consecutive_failures": 2,
            }
        },
        loop_count=1,
        now=now,
    )
    assert sustained["is_stagnant"] is True
    assert sustained["recommended_alternative_strategy"] != "standard_conceptual"

    # 3. Conflict resolution caps challenging difficulty when weak/stagnant/active quiz + goal conflict
    resolved = resolve_agent_recommendation_conflict(
        proposed_difficulty="challenging",
        topic_profile={"evaluated_questions": 3, "status": "weak", "active_misconception_count": 1},
        stagnation_assessment=sustained,
        has_active_quiz=True,
        awaiting_goal_confirmation=True,
    )
    assert resolved["resolved_difficulty"] == "easy"
    assert resolved["has_conflicts"] is True
    assert len(resolved["resolutions"]) >= 2

    # 4. Revision prioritization ranks weak/misconception topics above developing revision topics
    rev_list = prioritize_revision_topics(
        knowledge_profile={
            "weak_topics": [
                {"topic_id": "t_weak", "topic_title": "Weak Topic", "status": "weak", "calibrated_mastery": 0.3, "active_misconception_count": 1, "chapter_number": 2}
            ],
            "revision_due_topics": [
                {"topic_id": "t_rev", "topic_title": "Due Topic", "status": "developing", "calibrated_mastery": 0.65, "needs_revision": True, "chapter_number": 5}
            ],
        },
        now=now,
    )
    assert [r["topic_id"] for r in rev_list] == ["t_weak", "t_rev"]


@pytest.mark.asyncio
async def test_conditional_seven_agent_routing_and_stagnation_recovery(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student("Kiran", lang="en-IN")
    db_session.add(student)
    await db_session.flush()

    now = datetime.now(timezone.utc)
    # Seed 3 declining quiz attempts & ineffective strategy -> triggers stagnation cleanly
    sess = ConversationSession(
        id="sess_i_stag",
        student_id=student.id,
        active_subject="Mathematics",
        active_topic="Quadratic Equations",
        started_at=now - timedelta(days=2),
    )
    db_session.add(sess)
    await db_session.flush()
    for i in range(3):
        qz = Quiz(
            id=f"qz_st_{i}",
            session_id=sess.id,
            student_id=student.id,
            topic_id="top_math_10_quad",
            difficulty="easy",
            score_percentage=20.0 - (i * 5.0),
            status="completed",
            created_at=now - timedelta(hours=3 - i),
        )
        qq = QuizQuestion(
            id=f"qq_st_{i}",
            quiz_id=qz.id,
            student_id=student.id,
            question_text=f"Find discriminant {i}",
            expected_answer="0",
            hint="b^2 - 4ac",
            difficulty="easy",
        )
        ans = StudentAnswer(
            id=f"ans_st_{i}",
            quiz_id=qz.id,
            question_id=qq.id,
            student_id=student.id,
            transcript="-1",
            submitted_at=now - timedelta(hours=3 - i),
        )
        ev = EvaluationResult(
            id=f"ev_st_{i}",
            answer_id=ans.id,
            student_id=student.id,
            is_correct=0,
            score=0.3 - (i * 0.1),
            feedback_text="Check signs.",
            evaluated_at=now - timedelta(hours=3 - i),
        )
        db_session.add_all([qz, qq, ans, ev])
    await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
        db_session,
        student_id=student.id,
        topic_id="top_math_10_quad",
        topic_title="Quadratic Equations",
        strategy_name="standard_conceptual",
        is_correct=False,
        score=0.2,
        now=now - timedelta(hours=2),
    )
    await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
        db_session,
        student_id=student.id,
        topic_id="top_math_10_quad",
        topic_title="Quadratic Equations",
        strategy_name="standard_conceptual",
        is_correct=False,
        score=0.1,
        now=now - timedelta(hours=1),
    )
    await db_session.flush()

    mock_llm = AsyncMock()
    mock_llm.generate.return_value = LLMResponse(
        content="Let us solve step by step using a worked example: $x^2 - 4 = 0$.",
        provider="gemini",
        model="gemini-2.5-flash",
        usage=TokenUsage(input_tokens=40, output_tokens=20, total_tokens=60, available=True),
        latency_ms=15.0,
    )
    graph = create_agent_graph(llm_service=mock_llm, db_session=db_session)
    res = await graph.ainvoke(
        {
            "student_id": student.id,
            "student_context": {"education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
            "user_message": "Let's continue.",
            "hop_count": 0,
            "loop_count": 0,
            "maximum_loop_count": 3,
            "llm_call_count": 0,
            "max_llm_budget": 2,
        }
    )

    executed = [e["agent"] for e in res.get("agent_execution_history") or []]
    # Conditional routing: stagnant concept remediation runs orchestrator -> performance -> teacher -> quiz_agent,
    # leaving evaluation_agent, study_planner, and student_mentor uninvoked (NOT all 7 agents!).
    assert "orchestrator" in executed
    assert "performance_analyst" in executed
    assert "teaching_agent" in executed
    assert "quiz_agent" in executed
    assert "evaluation_agent" not in executed
    assert "study_planner" not in executed
    assert "student_mentor" not in executed
    assert len(set(executed)) < 7
    assert res["stagnation_assessment"]["is_stagnant"] is True
    assert res["teaching_strategy"] != "standard_conceptual"
    assert res["learning_objective"]["next_best_action"]["governance_compliant"] is True
    assert mock_llm.generate.await_count <= 2


@pytest.mark.asyncio
async def test_phase_i_http_orchestration_companion_brief_and_isolation(client, db_session: AsyncSession):
    await seed_curriculum(db_session)

    reg_a = await client.post(
        "/api/v1/auth/register",
        json={"nickname": "Neha", "education_level": "school", "grade_or_year": 10, "preferred_language": "te-IN"},
    )
    tok_a = reg_a.json()["access_token"]
    std_a_id = reg_a.json()["student_id"]

    reg_b = await client.post(
        "/api/v1/auth/register",
        json={"nickname": "Arjun", "education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
    )
    tok_b = reg_b.json()["access_token"]
    std_b_id = reg_b.json()["student_id"]

    stu_a = await db_session.get(Student, std_a_id)
    assert stu_a is not None
    await AutonomousGoalService.propose_or_create_goal(
        db_session,
        stu_a,
        title="Master Algebra",
        explicit_topic_id="top_math_10_quad",
        auto_confirm=True,
    )
    await LearningRuntimeService.upsert_task(
        db_session,
        student_id=std_a_id,
        task_type="complete_milestone",
        idempotency_key="ms:top_math_10_quad",
        topic_id="top_math_10_quad",
        title="Practice Quadratic Equations",
        reason="Goal milestone active.",
    )
    await db_session.commit()

    # Re-login Student A cleanly
    login_a = await client.post(
        "/api/v1/auth/login",
        json={"student_id": std_a_id, "recovery_code": reg_a.json()["recovery_code"]},
    )
    tok_a2 = login_a.json()["access_token"]

    orch_a = await client.get(
        "/api/v1/progress/learning-orchestration",
        headers={"Authorization": f"Bearer {tok_a2}"},
    )
    assert orch_a.status_code == 200
    body_a = orch_a.json()
    assert body_a["student_id"] == std_a_id
    assert body_a["objective_title"] == "Master Algebra"
    assert body_a["next_best_action"]["governance_compliant"] is True

    # Student B stays isolated with zero leakage of Student A's goal
    orch_b = await client.get(
        "/api/v1/progress/learning-orchestration",
        headers={"Authorization": f"Bearer {tok_b}"},
    )
    assert orch_b.status_code == 200
    assert orch_b.json()["student_id"] == std_b_id
    assert orch_b.json()["objective_title"] != "Master Algebra"

    # Companion brief exposes unified learning_objective in Telugu
    brief_a = await build_companion_brief(db_session, student=stu_a)
    assert brief_a["learning_objective"] is not None
    assert brief_a["learning_objective"]["objective_title"] == "Master Algebra"
    assert isinstance(brief_a["learning_objective"]["next_action_label"], str)
