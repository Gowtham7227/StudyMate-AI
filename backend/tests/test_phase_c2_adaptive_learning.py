"""
Phase C2 Regression Tests — Adaptive Learning Engine & Personalized Quiz Calibration.

Covers all 18 required scenarios:
1. New student with no history
2. One correct answer (never equated with mastery)
3. Insufficient evidence (< MIN_EVIDENCE_ATTEMPTS)
4. Weak topic
5. Developing topic
6. Strong topic
7. Declining topic
8. Repeated misconception
9. Revision due
10. Explicit student topic selection
11. Unknown topic
12. Out-of-syllabus topic
13. Grade/stream compatibility (School, MPC, BiPC)
14. Telugu and English quiz compatibility (plus privacy/explainability checks)
15. Existing quiz regression (LLM override blocked, HTTP DB persistence, Phase B2 model routing)
16. Existing remediation regression (CONCEPT_REMEDIATION + in-turn evaluation progression)
17. Deterministic repeatability
18. Student isolation
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.evaluation import EvaluationResultSchema
from backend.app.agents.graph import create_agent_graph
from backend.app.agents.quiz import QuizAgent, QuizQuestionSchema
from backend.app.agents.state import WorkflowType
from backend.app.api.security import create_access_token, get_db, hash_secret
from backend.app.db.models.curriculum import Topic
from backend.app.db.models.learner_memory import StudentMisconception
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.main import app
from backend.app.services.adaptive_learning_engine import (
    AdaptiveLearningEngine,
    compute_adaptive_quiz_recommendation,
    has_explicit_topic_phrase,
    validate_and_enforce_quiz_metadata,
)
from backend.app.services.knowledge_profile_service import KnowledgeProfileService
from backend.app.services.llm_service import LLMResponse, TokenUsage


async def _create_student(
    session: AsyncSession,
    *,
    student_id: str,
    nickname: str = "Asha",
    education_level: str = "school",
    grade_or_year: int = 10,
    group_stream: str | None = None,
    preferred_language: str = "en-IN",
) -> Student:
    student = Student(
        id=student_id,
        nickname=nickname,
        recovery_code_hash=hash_secret("1234"),
        education_level=education_level,
        grade_or_year=grade_or_year,
        group_stream=group_stream,
        preferred_language=preferred_language,
    )
    session.add(student)
    await session.flush()
    return student


async def _record_quiz_attempts(
    session: AsyncSession,
    *,
    student_id: str,
    topic_id: str,
    scores: List[float],
    misconceptions: List[str | None] | None = None,
    base_time: datetime | None = None,
    interval_hours: int = 1,
) -> None:
    """Seed chronological Quiz -> QuizQuestion -> StudentAnswer -> EvaluationResult rows."""
    t0 = base_time or datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
    quiz = Quiz(
        id=f"qz_{student_id}_{topic_id}_{int(t0.timestamp())}",
        student_id=student_id,
        topic_id=topic_id,
        difficulty="medium",
        created_at=t0,
    )
    session.add(quiz)
    await session.flush()

    for idx, score in enumerate(scores):
        ts = t0 + timedelta(hours=idx * interval_hours)
        qid = f"qq_{quiz.id}_{idx}"
        aid = f"ans_{quiz.id}_{idx}"
        eid = f"eval_{quiz.id}_{idx}"
        misc = misconceptions[idx] if misconceptions and idx < len(misconceptions) else None

        session.add(
            QuizQuestion(
                id=qid,
                quiz_id=quiz.id,
                student_id=student_id,
                question_text=f"Sample question {idx + 1}",
                expected_answer="x = 2",
                hint="Think step by step.",
                difficulty="medium",
            )
        )
        session.add(
            StudentAnswer(
                id=aid,
                quiz_id=quiz.id,
                question_id=qid,
                student_id=student_id,
                transcript=f"raw_secret_attempt_{idx}",
                submitted_at=ts,
            )
        )
        session.add(
            EvaluationResult(
                id=eid,
                answer_id=aid,
                student_id=student_id,
                score=score,
                is_correct=1 if score >= 0.7 else 0,
                misconceptions_json=json.dumps([misc]) if misc else None,
                feedback_text="Feedback",
                evaluated_at=ts,
            )
        )
    await session.flush()


def _base_c2_state(
    *,
    student_id: str,
    user_message: str,
    education_level: str = "school",
    grade_or_year: int = 10,
    group_stream: str | None = None,
    preferred_language: str = "en-IN",
    **overrides: Any,
) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "student_id": student_id,
        "student_context": {
            "nickname": "Asha",
            "education_level": education_level,
            "grade_or_year": grade_or_year,
            "group_stream": group_stream,
            "preferred_language": preferred_language,
        },
        "user_message": user_message,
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
    state.update(overrides)
    return state


def _make_quiz_mock_llm(returned_difficulty: str = "challenging") -> MagicMock:
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content="{}",
            model="gemini-3.5-flash",
            usage=TokenUsage(prompt_tokens=60, candidate_tokens=30, total_tokens=90),
            latency_ms=15.0,
            parsed_json=QuizQuestionSchema(
                question_text="Solve $x^2 - 5x + 6 = 0$.",
                expected_answer="$x = 2, 3$",
                speech_text="Solve x squared minus 5 x plus 6 equals 0.",
                hint="Factor into $(x-2)(x-3)$.",
                difficulty=returned_difficulty,
            ),
        )
    )
    return mock_llm


# ============================================================================
# 1. New Student With No History
# ============================================================================


@pytest.mark.asyncio
async def test_1_new_student_no_history_gets_foundational_diagnostic(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_new", education_level="school", grade_or_year=10)
    await db_session.commit()

    assert not has_explicit_topic_phrase("Quiz me!")
    assert not has_explicit_topic_phrase("Give me a practice question")
    assert has_explicit_topic_phrase("Quiz me on Quadratic Equations")

    rec, selected_meta, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session,
        student_id="std_c2_new",
        allow_personalized_topic_selection=True,
    )
    assert rec.difficulty == "easy"
    assert rec.reason_code == "new_student_diagnostic"
    assert rec.evidence_confidence == 0.0
    assert rec.evidence_level == "none"
    assert rec.topic_status == "not_started"
    assert rec.selection_mode == "personalized_diagnostic"
    assert selected_meta is not None
    assert rec.topic_id is not None

    # Full graph generic quiz turn selects aligned grade 10 topic & enforces easy
    mock_llm = _make_quiz_mock_llm(returned_difficulty="challenging")
    graph = create_agent_graph(llm_service=mock_llm, db_session=db_session)
    res = await graph.ainvoke(_base_c2_state(student_id="std_c2_new", user_message="Quiz me!"))

    assert res["workflow"] == WorkflowType.QUIZ_GENERATION.value
    assert res["curriculum_resolution_status"] == "personalized"
    assert res["active_topic_id"] == rec.topic_id
    assert res["quiz_question"]["difficulty"] == "easy"
    assert res["recommended_difficulty"] == "easy"


# ============================================================================
# 2. One Correct Answer Never Equates With Mastery
# ============================================================================


@pytest.mark.asyncio
async def test_2_one_correct_answer_stays_easy_insufficient_evidence(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_one", grade_or_year=10)
    await _record_quiz_attempts(
        db_session, student_id="std_c2_one", topic_id="top_math_10_quad", scores=[1.0]
    )
    await db_session.commit()

    rec, _, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session,
        student_id="std_c2_one",
        explicit_topic_id="top_math_10_quad",
        explicit_current_mastery=0.95,  # High prior EMA must not override sample threshold
    )
    assert rec.topic_status == "insufficient_evidence"
    assert rec.difficulty == "easy"
    assert rec.reason_code == "insufficient_evidence"
    assert "insufficient evidence" in rec.student_explanation.lower()


# ============================================================================
# 3. Insufficient Evidence (< 3 attempts)
# ============================================================================


@pytest.mark.asyncio
async def test_3_insufficient_evidence_two_attempts_stays_easy(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_two", grade_or_year=10)
    await _record_quiz_attempts(
        db_session, student_id="std_c2_two", topic_id="top_math_10_quad", scores=[1.0, 1.0]
    )
    await db_session.commit()

    rec, _, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session,
        student_id="std_c2_two",
        explicit_topic_id="top_math_10_quad",
    )
    assert rec.topic_status == "insufficient_evidence"
    assert rec.difficulty == "easy"
    assert 0.0 < rec.evidence_confidence < 0.6


# ============================================================================
# 4. Weak Topic
# ============================================================================


@pytest.mark.asyncio
async def test_4_weak_topic_gets_easy_and_high_priority(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_weak", grade_or_year=10)
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_weak",
        topic_id="top_math_10_quad",
        scores=[0.2, 0.3, 0.4, 0.3],
    )
    await db_session.commit()

    rec, _, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session,
        student_id="std_c2_weak",
        explicit_topic_id="top_math_10_quad",
    )
    assert rec.topic_status == "weak"
    assert rec.difficulty == "easy"
    assert rec.reason_code == "weak_topic_foundation"
    assert rec.revision_priority == "high"


# ============================================================================
# 5. Developing Topic
# ============================================================================


@pytest.mark.asyncio
async def test_5_developing_topic_gets_medium_difficulty(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_dev", grade_or_year=10)
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_dev",
        topic_id="top_math_10_quad",
        scores=[0.6, 0.7, 0.75, 0.72],
    )
    await db_session.commit()

    rec, _, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session,
        student_id="std_c2_dev",
        explicit_topic_id="top_math_10_quad",
    )
    assert rec.topic_status == "developing"
    assert rec.difficulty == "medium"
    assert rec.reason_code == "developing_mastery_practice"
    assert "developing mastery" in rec.student_explanation.lower()


# ============================================================================
# 6. Strong Topic
# ============================================================================


@pytest.mark.asyncio
async def test_6_strong_topic_gets_challenging_difficulty(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_strong", grade_or_year=10)
    now = datetime.now(timezone.utc)
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_strong",
        topic_id="top_math_10_quad",
        scores=[0.85, 0.90, 0.92, 0.95],
        base_time=now - timedelta(hours=6),
    )
    await db_session.commit()

    rec, _, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session,
        student_id="std_c2_strong",
        explicit_topic_id="top_math_10_quad",
        now=now,
    )
    assert rec.topic_status == "strong"
    assert rec.difficulty == "challenging"
    assert rec.reason_code == "strong_consistent_challenge"
    assert rec.revision_priority == "none"


# ============================================================================
# 7. Declining Topic
# ============================================================================


@pytest.mark.asyncio
async def test_7_declining_topic_steps_down_and_recommends_revision(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_dec", grade_or_year=10)
    now = datetime.now(timezone.utc)
    # Earlier high scores followed by recent drop -> declining trend
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_dec",
        topic_id="top_math_10_quad",
        scores=[0.95, 0.92, 0.90, 0.45, 0.40, 0.35],
        base_time=now - timedelta(hours=10),
    )
    await db_session.commit()

    rec, _, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session,
        student_id="std_c2_dec",
        explicit_topic_id="top_math_10_quad",
        now=now,
    )
    assert rec.difficulty in ("easy", "medium")
    assert rec.difficulty != "challenging"
    assert rec.revision_priority == "high"
    assert "decline" in rec.student_explanation.lower() or "weak" in rec.reason_code


# ============================================================================
# 8. Repeated Misconception
# ============================================================================


@pytest.mark.asyncio
async def test_8_repeated_misconception_forces_easy_and_targeted_focus(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_misc", grade_or_year=10)
    now = datetime.now(timezone.utc)
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_misc",
        topic_id="top_math_10_quad",
        scores=[0.9, 0.85, 0.85, 0.8],
        misconceptions=[None, "Sign error in discriminant", "Sign error in discriminant", None],
        base_time=now - timedelta(hours=8),
    )
    db_session.add(
        StudentMisconception(
            id="misc_rep_c2_1",
            student_id="std_c2_misc",
            topic_id="top_math_10_quad",
            concept_key="discriminant_sign",
            title="Discriminant Sign",
            description="Sign error in discriminant",
            occurrence_count=3,
            status="active",
        )
    )
    await db_session.commit()

    rec, _, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session,
        student_id="std_c2_misc",
        explicit_topic_id="top_math_10_quad",
        now=now,
    )
    assert rec.difficulty == "easy"
    assert rec.reason_code == "repeated_misconception_remediation"
    assert rec.revision_priority == "high"
    assert rec.target_focus_concept is not None


# ============================================================================
# 9. Revision Due & Personalized Priority Selection
# ============================================================================


@pytest.mark.asyncio
async def test_9_revision_due_prioritized_and_stepped_down(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_rev", grade_or_year=10)
    stale_time = datetime.now(timezone.utc) - timedelta(days=20)
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_rev",
        topic_id="top_sci_10_light",
        scores=[0.85, 0.85, 0.85, 0.85],
        base_time=stale_time,
    )
    db_session.add(
        LearningProgress(
            id="lp_rev_light_1",
            student_id="std_c2_rev",
            topic_id="top_sci_10_light",
            mastery_score=0.85,
            practice_count=4,
            last_practiced_at=stale_time,
            needs_revision=1,
            next_review_due_at=stale_time + timedelta(days=3),
        )
    )
    # Give recent strong mastery on Quadratic Equations so Light (stale) is revision due
    recent_time = datetime.now(timezone.utc) - timedelta(hours=4)
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_rev",
        topic_id="top_math_10_quad",
        scores=[0.95, 0.95, 0.95, 0.95],
        base_time=recent_time,
    )
    await db_session.commit()

    prof = await KnowledgeProfileService.get_topic_mastery_profile(
        db_session, student_id="std_c2_rev", topic_id="top_sci_10_light"
    )
    assert prof["needs_revision"] is True

    rec = compute_adaptive_quiz_recommendation(
        topic_id="top_sci_10_light",
        topic_title="Light – Reflection and Refraction",
        topic_profile=prof,
    )
    assert rec.reason_code == "revision_due_review"
    assert rec.difficulty in ("easy", "medium")
    assert rec.difficulty != "challenging"
    assert rec.revision_priority in ("medium", "high")

    # Generic selection chooses Light (revision_due tier 2) over Quadratic Equations (strong tier 5)
    # Wait: if there are unstarted topics, tier 2 (revision due) STILL beats tier 3 (unstarted)!
    chosen_rec, chosen_meta, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session,
        student_id="std_c2_rev",
        allow_personalized_topic_selection=True,
    )
    assert chosen_rec.topic_id == "top_sci_10_light"
    assert chosen_meta is not None


# ============================================================================
# 10. Explicit Student Topic Selection Preserved
# ============================================================================


@pytest.mark.asyncio
async def test_10_explicit_student_topic_not_silently_switched(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_explicit", grade_or_year=10)
    # Make Quadratic Equations weak while student explicitly asks for Light Reflection
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_explicit",
        topic_id="top_math_10_quad",
        scores=[0.1, 0.2, 0.2],
    )
    await db_session.commit()

    mock_llm = _make_quiz_mock_llm()
    graph = create_agent_graph(llm_service=mock_llm, db_session=db_session)
    res = await graph.ainvoke(
        _base_c2_state(
            student_id="std_c2_explicit",
            user_message="Quiz me on Light",
        )
    )
    assert res["curriculum_resolution_status"] == "resolved"
    assert res["active_topic_id"] == "top_sci_10_light"
    assert res["adaptive_recommendation"]["selection_mode"] == "explicit_topic"


# ============================================================================
# 11. Unknown Topic Handling
# ============================================================================


@pytest.mark.asyncio
async def test_11_unknown_topic_text_and_unknown_topic_id_safe(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_unk", grade_or_year=10)
    await db_session.commit()

    mock_llm = _make_quiz_mock_llm()
    graph = create_agent_graph(llm_service=mock_llm, db_session=db_session)

    # Named unknown topic must NOT trigger personalized topic substitution
    res_name = await graph.ainvoke(
        _base_c2_state(student_id="std_c2_unk", user_message="Quiz me on Quantum Chromodynamics")
    )
    assert res_name["curriculum_resolution_status"] == "not_found"
    assert res_name.get("active_topic_id") is None

    # Unknown explicit active_topic_id must fail safely out of scope
    res_id = await graph.ainvoke(
        _base_c2_state(
            student_id="std_c2_unk",
            user_message="Quiz me",
            active_topic_id="top_does_not_exist_999",
        )
    )
    assert res_id["workflow"] == WorkflowType.OUT_OF_SCOPE.value
    assert res_id["is_terminal"] is True
    assert res_id.get("active_topic_id") is None


# ============================================================================
# 12. Out-of-Syllabus Topic Blocking
# ============================================================================


@pytest.mark.asyncio
async def test_12_out_of_syllabus_grade_and_topic_id_blocked(db_session: AsyncSession):
    await seed_curriculum(db_session)
    # Grade 8 student
    await _create_student(db_session, student_id="std_c2_g8", grade_or_year=8)
    await db_session.commit()

    mock_llm = _make_quiz_mock_llm()
    graph = create_agent_graph(llm_service=mock_llm, db_session=db_session)

    # Asking Grade 10 topic by name
    res_name = await graph.ainvoke(
        _base_c2_state(
            student_id="std_c2_g8",
            grade_or_year=8,
            user_message="Quiz me on Quadratic Equations",
        )
    )
    assert res_name["workflow"] == WorkflowType.OUT_OF_SCOPE.value
    assert res_name["curriculum_resolution_status"] == "out_of_scope"

    # Passing Grade 10 active_topic_id directly
    res_id = await graph.ainvoke(
        _base_c2_state(
            student_id="std_c2_g8",
            grade_or_year=8,
            user_message="Quiz me!",
            active_topic_id="top_math_10_quad",
        )
    )
    assert res_id["workflow"] == WorkflowType.OUT_OF_SCOPE.value
    assert res_id["curriculum_resolution_status"] == "out_of_scope"
    assert res_id.get("quiz_question") is None


# ============================================================================
# 13. Grade & Stream Compatibility (School, MPC, BiPC)
# ============================================================================


@pytest.mark.asyncio
async def test_13_grade_and_stream_compatibility_mpc_vs_bipc(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(
        db_session,
        student_id="std_c2_mpc",
        education_level="intermediate",
        grade_or_year=1,
        group_stream="MPC",
    )
    await _create_student(
        db_session,
        student_id="std_c2_bipc",
        education_level="intermediate",
        grade_or_year=1,
        group_stream="BiPC",
    )
    await db_session.commit()

    mpc_rec, mpc_meta, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session, student_id="std_c2_mpc", allow_personalized_topic_selection=True
    )
    bipc_rec, bipc_meta, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session, student_id="std_c2_bipc", allow_personalized_topic_selection=True
    )

    assert mpc_meta is not None and bipc_meta is not None
    # Verify chosen topics actually align with their streams (BiPC never gets Calculus/Maths; MPC never gets Zoology/Botany)
    assert mpc_meta["subject_name"] in ("Mathematics", "Physics", "Chemistry")
    assert bipc_meta["subject_name"] in ("Botany", "Zoology", "Physics", "Chemistry")

    # Explicitly confirm BiPC is blocked from MPC-only Mathematics topic
    mock_llm = _make_quiz_mock_llm()
    graph = create_agent_graph(llm_service=mock_llm, db_session=db_session)
    bipc_cross = await graph.ainvoke(
        _base_c2_state(
            student_id="std_c2_bipc",
            education_level="intermediate",
            grade_or_year=1,
            group_stream="BiPC",
            user_message="Quiz me!",
            active_topic_id=mpc_rec.topic_id if mpc_meta["subject_name"] == "Mathematics" else "top_math_i1_calc",
        )
    )
    # If calculus/maths topic exists in seed_curriculum, BiPC must be out_of_scope
    topic_exists = (await db_session.execute(select(Topic).where(Topic.id == "top_math_i1_calc"))).scalar_one_or_none()
    if topic_exists is not None:
        assert bipc_cross["workflow"] == WorkflowType.OUT_OF_SCOPE.value


# ============================================================================
# 14. Telugu & English Compatibility + Privacy/Explainability
# ============================================================================


@pytest.mark.asyncio
async def test_14_telugu_and_english_compatibility_and_privacy(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(
        db_session,
        student_id="std_c2_te",
        grade_or_year=10,
        preferred_language="te-IN",
    )
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_te",
        topic_id="top_math_10_quad",
        scores=[0.2, 0.3, 0.3],
    )
    await db_session.commit()

    mock_llm = _make_quiz_mock_llm(returned_difficulty="challenging")
    graph = create_agent_graph(llm_service=mock_llm, db_session=db_session)
    res_te = await graph.ainvoke(
        _base_c2_state(
            student_id="std_c2_te",
            preferred_language="te-IN",
            user_message="క్విజ్ అడగండి",
            active_topic_id="top_math_10_quad",
        )
    )
    assert res_te["workflow"] == WorkflowType.QUIZ_GENERATION.value
    assert res_te["quiz_question"]["difficulty"] == "easy"
    assert res_te["quiz_question"]["speech_text"]
    assert res_te["quiz_question"]["selection_reason"]
    # Must NEVER leak raw student answers into explanation or prompt
    assert "raw_secret_attempt_" not in (res_te["quiz_question"]["selection_reason"] or "")
    assert "raw_secret_attempt_" not in res_te["adaptive_recommendation"]["internal_explanation"]
    assert "raw_secret_attempt_" not in mock_llm.generate.call_args.kwargs["prompt"]


# ============================================================================
# 15. Existing Quiz Regression (LLM Override Blocked, Model Routing, HTTP Persistence)
# ============================================================================


@pytest.mark.asyncio
async def test_15_llm_cannot_override_difficulty_and_http_persists_difficulty(
    db_session: AsyncSession, monkeypatch
):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_http", grade_or_year=10)
    now = datetime.now(timezone.utc)
    # Give strong mastery so engine commands challenging even if LLM outputs easy
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_http",
        topic_id="top_math_10_quad",
        scores=[0.90, 0.92, 0.94, 0.96],
        base_time=now - timedelta(hours=5),
    )
    await db_session.commit()

    # Check Phase B2 routing + LLM override prevention directly on QuizAgent
    mock_llm = _make_quiz_mock_llm(returned_difficulty="easy")  # LLM tries to downgrade
    agent = QuizAgent(llm_service=mock_llm)
    kp = await KnowledgeProfileService.build_student_knowledge_profile(
        db_session, student_id="std_c2_http", active_topic_id="top_math_10_quad", now=now
    )
    state = _base_c2_state(
        student_id="std_c2_http",
        user_message="Quiz me on Quadratic Equations",
        active_topic_id="top_math_10_quad",
        active_topic_name="Quadratic Equations",
        knowledge_profile=kp,
    )
    out = await agent.execute(state)
    assert out["quiz_question"]["difficulty"] == "challenging"
    assert out["recommended_difficulty"] == "challenging"
    assert out["quiz_question"]["topic_id"] == "top_math_10_quad"

    # Also test validate_and_enforce_quiz_metadata directly
    validated = validate_and_enforce_quiz_metadata(
        {"question_text": "Solve $x^2=9$.", "difficulty": "easy"},
        {"difficulty": "challenging", "topic_id": "top_math_10_quad", "topic_title": "Quadratic Equations"},
    )
    assert validated["difficulty"] == "challenging"
    assert validated["topic_id"] == "top_math_10_quad"

    # HTTP /api/v1/tutor/turn persistence verification with temporary DB override
    async def override_get_db():
        yield db_session

    orig_overrides = dict(app.dependency_overrides)
    orig_llm = getattr(app.state, "llm_service", None)
    app.dependency_overrides[get_db] = override_get_db
    app.state.llm_service = _make_quiz_mock_llm(returned_difficulty="easy")
    token, _ = create_access_token("std_c2_http")

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/api/v1/tutor/turn",
                json={"user_message": "Quiz me!", "active_topic_id": "top_math_10_quad"},
                headers={"Authorization": f"Bearer {token}"},
            )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["quiz_question"] is not None
        assert data["quiz_question"]["difficulty"] == "challenging"

        quiz_row = (
            await db_session.execute(
                select(Quiz).where(Quiz.student_id == "std_c2_http").order_by(Quiz.created_at.desc())
            )
        ).scalars().first()
        assert quiz_row is not None
        assert quiz_row.difficulty == "challenging"
    finally:
        app.dependency_overrides = orig_overrides
        app.state.llm_service = orig_llm


# ============================================================================
# 16. Existing Remediation Regression (In-Turn Evaluation + Follow-up Quiz)
# ============================================================================


@pytest.mark.asyncio
async def test_16_remediation_workflow_in_turn_keeps_adaptive_easy_quiz(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_rem", grade_or_year=10)
    await db_session.commit()

    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        side_effect=[
            # EvaluationAgent
            LLMResponse(
                content="{}",
                model="gemini-3.5-flash",
                usage=TokenUsage(prompt_tokens=40, candidate_tokens=20, total_tokens=60),
                latency_ms=10.0,
                parsed_json=EvaluationResultSchema(
                    is_correct=False,
                    score=0.0,
                    misconception="Forgot -4ac term",
                    feedback="Remember D = b^2 - 4ac.",
                    suggested_next_step="remediate",
                    is_sufficient_explanation=True,
                ),
            ),
            # TeachingAgent (if remediation triggered) or QuizAgent
            LLMResponse(
                content='{"question_text": "Identify b^2 - 4ac.", "expected_answer": "Discriminant", "hint": "It comes inside the sqrt", "difficulty": "challenging"}',
                model="gemini-3.5-flash",
                usage=TokenUsage(prompt_tokens=50, candidate_tokens=25, total_tokens=75),
                latency_ms=12.0,
                parsed_json=QuizQuestionSchema(
                    question_text="Identify $b^2 - 4ac$.",
                    expected_answer="Discriminant",
                    hint="It comes inside the square root.",
                    difficulty="challenging",
                ),
            ),
            LLMResponse(
                content='{"question_text": "Identify $b^2 - 4ac$.", "expected_answer": "Discriminant", "hint": "Inside sqrt", "difficulty": "challenging"}',
                model="gemini-3.5-flash",
                usage=TokenUsage(prompt_tokens=50, candidate_tokens=25, total_tokens=75),
                latency_ms=12.0,
                parsed_json=QuizQuestionSchema(
                    question_text="Identify $b^2 - 4ac$.",
                    expected_answer="Discriminant",
                    hint="Inside sqrt",
                    difficulty="challenging",
                ),
            ),
        ]
    )

    graph = create_agent_graph(llm_service=mock_llm, db_session=db_session)
    res = await graph.ainvoke(
        _base_c2_state(
            student_id="std_c2_rem",
            user_message="explain and test again: D = b^2",
            active_topic_id="top_math_10_quad",
            active_topic_name="Quadratic Equations",
            quiz_question={
                "question_text": "What is the discriminant formula?",
                "expected_answer": "D = b^2 - 4ac",
            },
        )
    )
    assert res["workflow"] == WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value
    assert res["evaluation_result"]["is_correct"] is False
    # Despite LLM attempting "challenging", engine must enforce "easy"
    assert res["quiz_question"]["difficulty"] == "easy"
    assert res["performance_analysis"]["recommended_difficulty"] == "easy"


# ============================================================================
# 17. Deterministic Repeatability
# ============================================================================


@pytest.mark.asyncio
async def test_17_deterministic_repeatability(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_det", grade_or_year=10)
    fixed_now = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_det",
        topic_id="top_math_10_quad",
        scores=[0.6, 0.7, 0.75],
        base_time=fixed_now - timedelta(hours=5),
    )
    await db_session.commit()

    rec1, meta1, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session,
        student_id="std_c2_det",
        allow_personalized_topic_selection=True,
        now=fixed_now,
    )
    rec2, meta2, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session,
        student_id="std_c2_det",
        allow_personalized_topic_selection=True,
        now=fixed_now,
    )
    assert rec1.to_dict() == rec2.to_dict()
    assert meta1 == meta2


# ============================================================================
# 18. Student Isolation
# ============================================================================


@pytest.mark.asyncio
async def test_18_student_isolation(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_iso_a", grade_or_year=10)
    await _create_student(db_session, student_id="std_c2_iso_b", grade_or_year=10)
    now = datetime.now(timezone.utc)

    # Student A struggles heavily in Quadratic Equations with repeated misconception
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_iso_a",
        topic_id="top_math_10_quad",
        scores=[0.1, 0.2, 0.1, 0.2],
        misconceptions=["Sign error", "Sign error", None, None],
        base_time=now - timedelta(hours=6),
    )
    # Student B is consistently strong in Quadratic Equations
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_iso_b",
        topic_id="top_math_10_quad",
        scores=[0.90, 0.95, 0.92, 0.96],
        base_time=now - timedelta(hours=6),
    )
    await db_session.commit()

    rec_a, _, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session, student_id="std_c2_iso_a", explicit_topic_id="top_math_10_quad", now=now
    )
    rec_b, _, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        db_session, student_id="std_c2_iso_b", explicit_topic_id="top_math_10_quad", now=now
    )

    assert rec_a.difficulty == "easy"
    assert rec_b.difficulty == "challenging"
    assert rec_b.target_focus_concept is None


@pytest.mark.asyncio
async def test_19_quiz_budget_exhausted_fallback_enforces_topic_and_difficulty(db_session: AsyncSession):
    await seed_curriculum(db_session)
    await _create_student(db_session, student_id="std_c2_budget", grade_or_year=10)
    now = datetime.now(timezone.utc)
    await _record_quiz_attempts(
        db_session,
        student_id="std_c2_budget",
        topic_id="top_math_10_quad",
        scores=[0.90, 0.92, 0.95, 0.94],
        base_time=now - timedelta(hours=5),
    )
    await db_session.commit()

    kp = await KnowledgeProfileService.build_student_knowledge_profile(
        db_session, student_id="std_c2_budget", active_topic_id="top_math_10_quad", now=now
    )
    agent = QuizAgent(llm_service=_make_quiz_mock_llm())
    out = await agent.execute(
        _base_c2_state(
            student_id="std_c2_budget",
            user_message="Quiz me!",
            active_topic_id="top_math_10_quad",
            active_topic_name="Quadratic Equations",
            knowledge_profile=kp,
            llm_call_count=2,
            max_llm_budget=2,
        )
    )
    q = out["quiz_question"]
    assert q["difficulty"] == "challenging"
    assert q["recommended_difficulty"] == "challenging"
    assert q["topic_id"] == "top_math_10_quad"
    assert q["topic_title"] == "Quadratic Equations"
    assert q["selection_reason"]
    assert out["structured_content"]["recommended_difficulty"] == "challenging"
