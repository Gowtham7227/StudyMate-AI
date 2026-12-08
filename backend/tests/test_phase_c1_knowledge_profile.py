"""
Phase C1 Regression Tests — Student-Specific Deterministic Knowledge & Mastery Profile.

Covers all 14 required verification scenarios:
1. New student with no attempts.
2. One correct answer (never classified as mastered/strong).
3. Multiple correct answers (reaches strong/moderate+ confidence).
4. Incorrect answers (weak/needs revision).
5. Repeated misconceptions (penalty + blocks strong + flagged).
6. Recent improvement trend.
7. Recent decline trend.
8. Insufficient evidence (1-2 attempts explicitly surfaced).
9. Unknown topic handling (no fabricated scores).
10. Strict student_id isolation.
11. Strict topic_id isolation.
12. Missing evaluation data (unevaluated StudentAnswer without fabricated accuracy).
13. Deterministic repeatability.
14. Agent prompt integration (compact signals, zero raw history leak) & progress API compatibility.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.graph import create_agent_graph
from backend.app.agents.state import WorkflowType
from backend.app.api.security import create_access_token, hash_secret
from backend.app.db.models.learner_memory import StudentMisconception
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.services.knowledge_profile_service import (
    KnowledgeProfileService,
    STRONG_MASTERY_THRESHOLD,
    compute_topic_mastery_metrics,
)
from backend.app.services.llm_service import LLMResponse, TokenUsage


async def _create_student(db: AsyncSession, student_id: str, nickname: str = "Learner") -> Student:
    student = Student(
        id=student_id,
        nickname=nickname,
        education_level="school",
        grade_or_year=10,
        group_stream=None,
        preferred_language="en-IN",
        recovery_code_hash=hash_secret(f"sec_{student_id}"),
    )
    db.add(student)
    await db.flush()
    return student


async def _add_evaluated_attempts(
    db: AsyncSession,
    *,
    student_id: str,
    topic_id: str,
    attempts: List[Dict[str, Any]],
    base_time: datetime,
) -> None:
    """Create isolated Quiz/QuizQuestion/StudentAnswer/(optional)EvaluationResult chains."""
    quiz = Quiz(
        id=f"quiz_{uuid.uuid4().hex[:10]}",
        student_id=student_id,
        topic_id=topic_id,
        difficulty="medium",
        score_percentage=0.0,
        status="completed",
        created_at=base_time,
    )
    db.add(quiz)
    await db.flush()

    for idx, spec in enumerate(attempts):
        ts = base_time + timedelta(minutes=(idx + 1) * 5)
        qq = QuizQuestion(
            id=f"qq_{uuid.uuid4().hex[:10]}",
            quiz_id=quiz.id,
            student_id=student_id,
            question_text=f"Question {idx + 1} for {topic_id}",
            expected_answer="Expected formula",
            hint="Hint",
            difficulty="medium",
        )
        db.add(qq)
        await db.flush()

        ans = StudentAnswer(
            id=f"ans_{uuid.uuid4().hex[:10]}",
            quiz_id=quiz.id,
            question_id=qq.id,
            student_id=student_id,
            transcript=spec.get("transcript", f"secret student raw answer #{idx}"),
            submitted_at=ts,
        )
        db.add(ans)
        await db.flush()

        if spec.get("create_eval", True):
            ev = EvaluationResult(
                id=f"eval_{uuid.uuid4().hex[:10]}",
                answer_id=ans.id,
                student_id=student_id,
                is_correct=1 if spec.get("is_correct") else 0,
                score=float(spec.get("score", 0.0)),
                feedback_text=spec.get("feedback", "Evaluated"),
                evaluated_at=ts,
            )
            db.add(ev)
    await db.flush()


@pytest.mark.asyncio
async def test_c1_new_student_with_zero_attempts(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, "std_c1_fresh", "Fresh")
    await db_session.commit()

    profile = await KnowledgeProfileService.build_student_knowledge_profile(
        db_session,
        student_id="std_c1_fresh",
        active_topic_id="top_math_10_quad",
    )
    assert profile["totals"]["topics_started"] == 0
    assert profile["totals"]["total_attempted_questions"] == 0
    assert profile["strong_topics"] == []
    assert profile["weak_topics"] == []
    assert profile["insufficient_evidence_topics"] == []

    active = profile["active_topic"]
    assert active["status"] == "not_started"
    assert active["calibrated_mastery"] is None
    assert active["evidence_level"] == "none"
    assert active["confidence_score"] == 0.0
    assert active["accuracy"] is None


@pytest.mark.asyncio
async def test_c1_one_correct_answer_never_means_mastered(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, "std_c1_one", "SingleShot")
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    await _add_evaluated_attempts(
        db_session,
        student_id="std_c1_one",
        topic_id="top_math_10_quad",
        attempts=[{"is_correct": True, "score": 1.0}],
        base_time=t0,
    )
    await db_session.commit()

    profile = await KnowledgeProfileService.build_student_knowledge_profile(
        db_session, student_id="std_c1_one", active_topic_id="top_math_10_quad"
    )
    active = profile["active_topic"]
    assert active["evaluated_questions"] == 1
    assert active["correct_answers"] == 1
    assert active["accuracy"] == 1.0
    assert active["status"] == "insufficient_evidence"
    assert active["evidence_level"] == "insufficient"
    assert active["is_strong"] is False
    assert active["calibrated_mastery"] < STRONG_MASTERY_THRESHOLD
    assert profile["strong_topics"] == []
    assert len(profile["insufficient_evidence_topics"]) == 1


@pytest.mark.asyncio
async def test_c1_multiple_correct_answers_and_insufficient_vs_moderate_evidence(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, "std_c1_multi", "Steady")
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

    # Topic 1: 2 correct answers -> still insufficient_evidence
    await _add_evaluated_attempts(
        db_session,
        student_id="std_c1_multi",
        topic_id="top_sci_10_light",
        attempts=[
            {"is_correct": True, "score": 1.0},
            {"is_correct": True, "score": 0.95},
        ],
        base_time=t0,
    )
    # Topic 2: 4 correct answers -> moderate evidence, strong mastery
    await _add_evaluated_attempts(
        db_session,
        student_id="std_c1_multi",
        topic_id="top_math_10_quad",
        attempts=[
            {"is_correct": True, "score": 0.9},
            {"is_correct": True, "score": 0.95},
            {"is_correct": True, "score": 1.0},
            {"is_correct": True, "score": 1.0},
        ],
        base_time=t0,
    )
    await db_session.commit()

    profile = await KnowledgeProfileService.build_student_knowledge_profile(
        db_session, student_id="std_c1_multi"
    )
    assert [t["topic_id"] for t in profile["strong_topics"]] == ["top_math_10_quad"]
    assert [t["topic_id"] for t in profile["insufficient_evidence_topics"]] == ["top_sci_10_light"]
    assert profile["totals"]["topics_strong"] == 1
    assert profile["totals"]["topics_insufficient_evidence"] == 1


@pytest.mark.asyncio
async def test_c1_incorrect_answers_and_repeated_misconceptions(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, "std_c1_weak", "Struggler")
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

    # Purely incorrect answers
    await _add_evaluated_attempts(
        db_session,
        student_id="std_c1_weak",
        topic_id="top_sci_10_light",
        attempts=[
            {"is_correct": False, "score": 0.1},
            {"is_correct": False, "score": 0.2},
            {"is_correct": False, "score": 0.0},
        ],
        base_time=t0,
    )

    # Mixed scores but repeated active misconception -> blocks strong & marks revision
    await _add_evaluated_attempts(
        db_session,
        student_id="std_c1_weak",
        topic_id="top_math_10_quad",
        attempts=[
            {"is_correct": True, "score": 0.85},
            {"is_correct": False, "score": 0.4},
            {"is_correct": True, "score": 0.85},
            {"is_correct": True, "score": 0.9},
        ],
        base_time=t0,
    )
    db_session.add(
        StudentMisconception(
            id="misc_c1_rep",
            student_id="std_c1_weak",
            topic_id="top_math_10_quad",
            concept_key="discriminant_sign",
            title="Uses +4ac instead of -4ac",
            description="Repeated sign inversion inside discriminant",
            category="sign_error",
            occurrence_count=3,
            status="active",
            confidence_score=0.9,
            first_detected_at=t0,
            last_observed_at=t0 + timedelta(minutes=30),
        )
    )
    await db_session.commit()

    profile = await KnowledgeProfileService.build_student_knowledge_profile(
        db_session, student_id="std_c1_weak", active_topic_id="top_math_10_quad"
    )
    light_tp = await KnowledgeProfileService.get_topic_mastery_profile(
        db_session, student_id="std_c1_weak", topic_id="top_sci_10_light"
    )
    assert light_tp["status"] == "weak"
    assert light_tp["is_weak"] is True
    assert light_tp["needs_revision"] is True
    assert light_tp["accuracy"] == 0.0

    quad_tp = profile["active_topic"]
    assert quad_tp["is_strong"] is False  # Blocked by active repeated misconception!
    assert quad_tp["needs_revision"] is True
    assert quad_tp["repeated_misconception_count"] == 1
    assert len(profile["repeated_misconceptions"]) == 1
    assert profile["repeated_misconceptions"][0]["occurrence_count"] == 3


@pytest.mark.asyncio
async def test_c1_recent_improvement_and_decline_trends(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, "std_c1_trend", "Tracker")
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

    # Improving topic: early low -> recent strong
    await _add_evaluated_attempts(
        db_session,
        student_id="std_c1_trend",
        topic_id="top_math_10_quad",
        attempts=[
            {"is_correct": False, "score": 0.2},
            {"is_correct": False, "score": 0.25},
            {"is_correct": True, "score": 0.85},
            {"is_correct": True, "score": 0.95},
        ],
        base_time=t0,
    )
    # Declining topic: early high -> recent slips
    await _add_evaluated_attempts(
        db_session,
        student_id="std_c1_trend",
        topic_id="top_sci_10_light",
        attempts=[
            {"is_correct": True, "score": 0.95},
            {"is_correct": True, "score": 0.90},
            {"is_correct": False, "score": 0.30},
            {"is_correct": False, "score": 0.20},
        ],
        base_time=t0,
    )
    await db_session.commit()

    profile = await KnowledgeProfileService.build_student_knowledge_profile(
        db_session, student_id="std_c1_trend"
    )
    assert [t["topic_id"] for t in profile["improving_topics"]] == ["top_math_10_quad"]
    assert profile["improving_topics"][0]["trend"] == "improving"

    assert [t["topic_id"] for t in profile["declining_topics"]] == ["top_sci_10_light"]
    assert profile["declining_topics"][0]["trend"] == "declining"
    assert profile["declining_topics"][0]["needs_revision"] is True


@pytest.mark.asyncio
async def test_c1_unknown_topic_and_missing_evaluation_data(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, "std_c1_miss", "PartialData")
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

    # Unknown topic never fabricates mastery
    unk = await KnowledgeProfileService.get_topic_mastery_profile(
        db_session, student_id="std_c1_miss", topic_id="topic_does_not_exist"
    )
    assert unk["exists"] is False
    assert unk["status"] == "unknown_topic"
    assert "calibrated_mastery" not in unk

    # StudentAnswer present WITHOUT EvaluationResult
    await _add_evaluated_attempts(
        db_session,
        student_id="std_c1_miss",
        topic_id="top_math_10_quad",
        attempts=[{"create_eval": False}],
        base_time=t0,
    )
    await db_session.commit()

    missing_ev = await KnowledgeProfileService.get_topic_mastery_profile(
        db_session, student_id="std_c1_miss", topic_id="top_math_10_quad"
    )
    assert missing_ev["attempted_questions"] == 1
    assert missing_ev["evaluated_questions"] == 0
    assert missing_ev["unevaluated_attempts"] == 1
    assert missing_ev["calibrated_mastery"] is None
    assert missing_ev["accuracy"] is None
    assert missing_ev["status"] == "insufficient_evidence"


@pytest.mark.asyncio
async def test_c1_strict_student_and_topic_isolation_and_determinism(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, "std_c1_iso_a", "Alice")
    await _create_student(db_session, "std_c1_iso_b", "Bob")
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

    # Alice masters Quadratic Equations & struggles on Light
    await _add_evaluated_attempts(
        db_session,
        student_id="std_c1_iso_a",
        topic_id="top_math_10_quad",
        attempts=[{"is_correct": True, "score": 0.95} for _ in range(4)],
        base_time=t0,
    )
    await _add_evaluated_attempts(
        db_session,
        student_id="std_c1_iso_a",
        topic_id="top_sci_10_light",
        attempts=[{"is_correct": False, "score": 0.2} for _ in range(3)],
        base_time=t0,
    )
    # Bob fails Quadratic Equations
    await _add_evaluated_attempts(
        db_session,
        student_id="std_c1_iso_b",
        topic_id="top_math_10_quad",
        attempts=[{"is_correct": False, "score": 0.1} for _ in range(3)],
        base_time=t0,
    )
    await db_session.commit()

    fixed_now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
    p_a1 = await KnowledgeProfileService.build_student_knowledge_profile(
        db_session, student_id="std_c1_iso_a", active_topic_id="top_math_10_quad", now=fixed_now
    )
    p_a2 = await KnowledgeProfileService.build_student_knowledge_profile(
        db_session, student_id="std_c1_iso_a", active_topic_id="top_math_10_quad", now=fixed_now
    )
    # Exact deterministic repeatability
    assert p_a1 == p_a2

    # Topic isolation for Alice
    assert [t["topic_id"] for t in p_a1["strong_topics"]] == ["top_math_10_quad"]
    assert [t["topic_id"] for t in p_a1["weak_topics"]] == ["top_sci_10_light"]
    assert p_a1["active_topic"]["accuracy"] == 1.0

    # Student isolation: Bob never sees Alice's scores or Light failures
    p_b = await KnowledgeProfileService.build_student_knowledge_profile(
        db_session, student_id="std_c1_iso_b", active_topic_id="top_math_10_quad", now=fixed_now
    )
    assert p_b["strong_topics"] == []
    assert [t["topic_id"] for t in p_b["weak_topics"]] == ["top_math_10_quad"]
    assert p_b["active_topic"]["accuracy"] == 0.0
    assert p_b["totals"]["topics_started"] == 1

    # Pure helper determinism sanity
    d1 = compute_topic_mastery_metrics(
        topic_id="top_x",
        topic_title="Topic X",
        attempted_questions=3,
        evaluations=[{"is_correct": True, "score": 0.9, "evaluated_at": t0} for _ in range(3)],
        misconceptions=[],
        now=fixed_now,
    )
    d2 = compute_topic_mastery_metrics(
        topic_id="top_x",
        topic_title="Topic X",
        attempted_questions=3,
        evaluations=[{"is_correct": True, "score": 0.9, "evaluated_at": t0} for _ in range(3)],
        misconceptions=[],
        now=fixed_now,
    )
    assert d1 == d2


@pytest.mark.asyncio
async def test_c1_agent_workflow_integration_and_api_compatibility(client, db_session: AsyncSession):
    await seed_curriculum(db_session)
    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "ProfileAPIStudent",
            "education_level": "school",
            "grade_or_year": 10,
            "group_stream": None,
            "preferred_language": "en-IN",
        },
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]
    sid = reg.json()["student_id"]
    headers = {"Authorization": f"Bearer {token}"}

    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    await _add_evaluated_attempts(
        db_session,
        student_id=sid,
        topic_id="top_math_10_quad",
        attempts=[
            {"is_correct": True, "score": 0.9, "transcript": "UNIQUE_PRIVATE_ANSWER_XYZ"},
            {"is_correct": True, "score": 0.95, "transcript": "UNIQUE_PRIVATE_ANSWER_XYZ"},
            {"is_correct": True, "score": 1.0, "transcript": "UNIQUE_PRIVATE_ANSWER_XYZ"},
        ],
        base_time=t0,
    )
    await _add_evaluated_attempts(
        db_session,
        student_id=sid,
        topic_id="top_sci_10_light",
        attempts=[
            {"is_correct": False, "score": 0.1, "transcript": "UNIQUE_PRIVATE_LIGHT_ERR"},
            {"is_correct": False, "score": 0.2, "transcript": "UNIQUE_PRIVATE_LIGHT_ERR"},
            {"is_correct": False, "score": 0.1, "transcript": "UNIQUE_PRIVATE_LIGHT_ERR"},
        ],
        base_time=t0,
    )
    db_session.add_all(
        [
            LearningProgress(
                student_id=sid,
                topic_id="top_math_10_quad",
                mastery_score=0.92,
                practice_count=3,
                needs_revision=0,
                last_practiced_at=t0 + timedelta(minutes=20),
            ),
            LearningProgress(
                student_id=sid,
                topic_id="top_sci_10_light",
                mastery_score=0.15,
                practice_count=3,
                needs_revision=1,
                last_practiced_at=t0 + timedelta(minutes=20),
            ),
        ]
    )
    await db_session.commit()

    # 1. Existing /progress/summary and /topics/{id} remain backward compatible + enriched
    res_sum = await client.get("/api/v1/progress/summary", headers=headers)
    assert res_sum.status_code == 200
    d_sum = res_sum.json()
    assert d_sum["topics_attempted"] == 2
    assert "knowledge_profile" in d_sum
    assert [t["topic_id"] for t in d_sum["knowledge_profile"]["strong_topics"]] == ["top_math_10_quad"]
    assert [t["topic_id"] for t in d_sum["knowledge_profile"]["weak_topics"]] == ["top_sci_10_light"]

    res_det = await client.get("/api/v1/progress/topics/top_math_10_quad", headers=headers)
    assert res_det.status_code == 200
    assert res_det.json()["knowledge_signals"]["status"] == "strong"
    assert res_det.json()["knowledge_signals"]["evidence_level"] == "moderate"

    # 2. Dedicated /progress/knowledge-profile endpoint + unknown & out-of-syllabus safety
    res_kp = await client.get("/api/v1/progress/knowledge-profile?topic_id=top_math_10_quad", headers=headers)
    assert res_kp.status_code == 200
    assert res_kp.json()["active_topic"]["topic_id"] == "top_math_10_quad"

    res_unk = await client.get("/api/v1/progress/knowledge-profile?topic_id=unknown_topic_999", headers=headers)
    assert res_unk.status_code == 200
    assert res_unk.json()["active_topic"]["status"] == "unknown_topic"

    res_forbidden = await client.get("/api/v1/progress/knowledge-profile?topic_id=top_phy_inter1_motion", headers=headers)
    assert res_forbidden.status_code == 403

    # 3. Graph agent execution hydrates compact KnowledgeProfile without leaking raw transcripts into prompts
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content="You are doing great in Quadratic Equations and should revise Light!",
            model="gemini-3.5-flash-lite",
            usage=TokenUsage(prompt_tokens=80, candidate_tokens=30, total_tokens=110),
            latency_ms=20.0,
        )
    )
    graph = create_agent_graph(llm_service=mock_llm, db_session=db_session)
    g_res = await graph.ainvoke(
        {
            "student_id": sid,
            "student_context": {"nickname": "ProfileAPIStudent", "education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
            "user_message": "How am I doing in my progress report with study tips?",
            "conversation_history": [],
            "hop_count": 0,
            "loop_count": 0,
            "maximum_loop_count": 3,
            "llm_call_count": 0,
            "max_llm_budget": 1,
            "llm_usage_events": [],
            "is_terminal": False,
            "agent_execution_history": [],
        }
    )
    assert g_res["workflow"] == WorkflowType.PROGRESS_CHECK.value
    assert g_res["knowledge_profile"]["totals"]["topics_strong"] == 1
    assert g_res["performance_analysis"]["knowledge_status"] in ("not_started", "strong", "weak", "developing", "insufficient_evidence")
    assert [t["topic_id"] for t in g_res["performance_analysis"]["strong_topics"]] == ["top_math_10_quad"]
    sent_prompt = mock_llm.generate.call_args.kwargs["prompt"]
    assert "Quadratic Equations" in sent_prompt
    assert "Light" in sent_prompt
    assert "UNIQUE_PRIVATE_ANSWER_XYZ" not in sent_prompt
    assert "UNIQUE_PRIVATE_LIGHT_ERR" not in sent_prompt

    # 4. StudyPlanner also receives compact weak/revision signals cleanly
    p_res = await graph.ainvoke(
        {
            "student_id": sid,
            "student_context": {"nickname": "ProfileAPIStudent", "education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
            "user_message": "Create a daily study plan for me",
            "conversation_history": [],
            "hop_count": 0,
            "loop_count": 0,
            "maximum_loop_count": 3,
            "llm_call_count": 0,
            "max_llm_budget": 1,
            "llm_usage_events": [],
            "is_terminal": False,
            "agent_execution_history": [],
        }
    )
    assert p_res["workflow"] == WorkflowType.STUDY_PLANNING.value
    planner_prompt = mock_llm.generate.call_args.kwargs["prompt"]
    assert "Light" in planner_prompt
    assert "UNIQUE_PRIVATE_LIGHT_ERR" not in planner_prompt


@pytest.mark.asyncio
async def test_c1_within_turn_evaluation_prevents_stale_profile_signals(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, "std_c1_fresh_turn", "TurnFresh")
    await _create_student(db_session, "std_c1_drop_turn", "TurnDrop")

    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    # Give std_c1_drop_turn 3 prior correct attempts on Quadratic Equations ("strong" at turn start)
    await _add_evaluated_attempts(
        db_session,
        student_id="std_c1_drop_turn",
        topic_id="top_math_10_quad",
        attempts=[{"is_correct": True, "score": 0.95} for _ in range(3)],
        base_time=t0,
    )
    await db_session.commit()

    from backend.app.agents.evaluation import EvaluationResultSchema

    # Case 1: 0 prior attempts -> Evaluation + Performance + Teacher within SAME turn
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        side_effect=[
            LLMResponse(
                content="Sign error",
                model="gemini-3.5-flash",
                usage=TokenUsage(prompt_tokens=60, candidate_tokens=20, total_tokens=80),
                latency_ms=15.0,
                parsed_json=EvaluationResultSchema(
                    is_correct=False,
                    score=0.2,
                    misconception="Added 4ac instead of subtracting",
                    feedback="Sign error in discriminant.",
                ),
            ),
            LLMResponse(
                content="Remedial explanation on discriminant sign.",
                model="gemini-3.5-flash",
                usage=TokenUsage(prompt_tokens=90, candidate_tokens=40, total_tokens=130),
                latency_ms=25.0,
            ),
        ]
    )
    graph = create_agent_graph(llm_service=mock_llm, db_session=db_session)
    res_fresh = await graph.ainvoke(
        {
            "student_id": "std_c1_fresh_turn",
            "student_context": {"nickname": "TurnFresh", "education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
            "active_topic_id": "top_math_10_quad",
            "active_topic_name": "Quadratic Equations",
            "verified_formulas_json": json.dumps(["D = b^2 - 4ac"]),
            "quiz_question": {"question_text": "Discriminant?", "expected_answer": "D = b^2 - 4ac"},
            "user_message": "D = b^2 + 4ac and explain why",
            "conversation_history": [],
            "hop_count": 0,
            "loop_count": 0,
            "maximum_loop_count": 3,
            "llm_call_count": 0,
            "max_llm_budget": 2,
            "llm_usage_events": [],
            "is_terminal": False,
            "agent_execution_history": [],
        }
    )
    active_after = res_fresh["knowledge_profile"]["active_topic"]
    assert active_after["evaluated_questions"] == 1
    assert active_after["status"] == "insufficient_evidence"
    assert active_after["needs_revision"] is True
    assert res_fresh["performance_analysis"]["knowledge_status"] == "insufficient_evidence"
    assert res_fresh["knowledge_profile"]["totals"]["total_evaluated_questions"] == 1
    teacher_prompt = mock_llm.generate.call_args.kwargs["prompt"]
    assert "status=insufficient_evidence" in teacher_prompt
    assert "status=not_started" not in teacher_prompt

    # Case 2: Strong topic fails in-turn -> immediately clears is_strong and sets needs_revision
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content="Incorrect",
            model="gemini-3.5-flash",
            usage=TokenUsage(prompt_tokens=60, candidate_tokens=30, total_tokens=90),
            latency_ms=15.0,
            parsed_json=EvaluationResultSchema(
                is_correct=False,
                score=0.0,
                misconception="Inverted discriminant sign",
                feedback="Check the minus sign before 4ac carefully: Step 1 write ax^2+bx+c=0.\nStep 2 use D = b^2 - 4ac.",
                step_by_step_solution="Step 1: Recall ax^2+bx+c=0.\nStep 2: Substitute into D = b^2 - 4ac cleanly.",
            ),
        )
    )
    res_drop = await graph.ainvoke(
        {
            "student_id": "std_c1_drop_turn",
            "student_context": {"nickname": "TurnDrop", "education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
            "active_topic_id": "top_math_10_quad",
            "active_topic_name": "Quadratic Equations",
            "verified_formulas_json": json.dumps(["D = b^2 - 4ac"]),
            "quiz_question": {"question_text": "Discriminant?", "expected_answer": "D = b^2 - 4ac"},
            "user_message": "D = b^2 + 4ac",
            "conversation_history": [],
            "hop_count": 0,
            "loop_count": 0,
            "maximum_loop_count": 3,
            "llm_call_count": 0,
            "max_llm_budget": 2,
            "llm_usage_events": [],
            "is_terminal": False,
            "agent_execution_history": [],
        }
    )
    drop_active = res_drop["knowledge_profile"]["active_topic"]
    assert drop_active["evaluated_questions"] == 4
    assert drop_active["is_strong"] is False
    assert drop_active["needs_revision"] is True
    assert res_drop["knowledge_profile"]["strong_topics"] == []
