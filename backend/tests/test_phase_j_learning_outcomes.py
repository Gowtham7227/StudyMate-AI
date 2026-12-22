"""
Phase J Regression Tests — Learning Outcome Assurance & Longitudinal Intelligence.

Covers:
1. Separate measurement of activity, immediate understanding, retention, transfer & goal achievement
2. Activity completion vs genuine demonstrated learning
3. Spaced retention intervals (insufficient same-session checks, short-term, delayed, long-term, lapse, expiry)
4. Knowledge transfer eligibility & anti-memorization guard
5. Longitudinal improvement, regression, repeated misconceptions & single-miss non-overreaction guard
6. Typed StudyMilestone verification (concept_understanding, retention, application, revision) & idempotency
7. Revision task deduplication across overlapping syncs & deferral behind higher-priority active goals
8. Teaching strategy outcome validation across comparable samples vs fallback strategy
9. Student-isolated `/api/v1/progress/learning-outcomes` in English, Telugu & Tanglish + 0-LLM mentor & budget enforcement
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.graph import create_agent_graph
from backend.app.agents.mentor import StudentMentor
from backend.app.agents.state import WorkflowType
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.learning_runtime import LearningTask
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.services.autonomous_goal_service import AutonomousGoalService
from backend.app.services.learner_memory_service import LearnerMemoryService
from backend.app.services.learning_outcome_service import (
    RETENTION_EXPIRY_DAYS,
    LearningOutcomeService,
    assess_transfer_answer_evidence,
    classify_question_transfer_eligibility,
    compute_longitudinal_trajectory,
    compute_spaced_retention_outcome,
    compute_topic_learning_outcome,
    evaluate_milestone_completion_evidence,
)
from backend.app.services.learning_runtime_service import LearningRuntimeService
from backend.app.services.llm_service import LLMResponse, TokenUsage
from backend.app.services.personal_memory_service import PersonalTeacherMemoryService
from backend.app.services.proactive_tutor_service import build_companion_brief


def _make_student(nickname: str = "Ananya", lang: str = "en-IN", grade: int = 10) -> Student:
    return Student(
        id=f"std_{uuid.uuid4().hex[:10]}",
        nickname=nickname,
        education_level="school",
        grade_or_year=grade,
        group_stream=None,
        preferred_language=lang,
        recovery_code_hash="hash_unused",
    )


def test_activity_vs_understanding_retention_and_transfer_separation():
    now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    # 1. Activity only: 3 lessons viewed, 2 quizzes/answers submitted without evaluations -> NEVER mastery
    activity_only = compute_topic_learning_outcome(
        topic_id="top_1",
        topic_title="Quadratic Equations",
        lessons_completed=3,
        quizzes_completed=1,
        attempted_questions=2,
        evaluations=[],
        now=now,
    )
    assert activity_only["activity"]["activity_only_not_mastery"] is True
    assert activity_only["activity"]["has_activity_without_evaluation"] is True
    assert activity_only["immediate_understanding"]["status"] == "missing_assessment"
    assert activity_only["immediate_understanding"]["calibrated_mastery"] is None
    assert activity_only["retention"]["status"] == "missing_assessment"
    assert activity_only["knowledge_transfer"]["status"] == "unverified"
    assert activity_only["goal_achievement"]["mastery_verified"] is False
    assert activity_only["longitudinal"]["status"] == "missing_assessment"

    # 2. One single correct answer -> insufficient evidence for mastery, retention, and transfer
    one_check = compute_topic_learning_outcome(
        topic_id="top_1",
        topic_title="Quadratic Equations",
        attempted_questions=1,
        evaluations=[{"is_correct": True, "score": 1.0, "evaluated_at": now}],
        now=now,
    )
    assert one_check["immediate_understanding"]["status"] == "insufficient_evidence"
    assert one_check["retention"]["status"] == "unverified"
    assert one_check["goal_achievement"]["mastery_verified"] is False


def test_spaced_retention_windows_insufficient_expiry_and_lapses():
    t0 = datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc)

    # Same-session 3 correct answers 2 minutes apart -> immediate mastery, but retention UNVERIFIED
    same_session_evals = [
        {"is_correct": True, "score": 0.95, "evaluated_at": t0},
        {"is_correct": True, "score": 0.90, "evaluated_at": t0 + timedelta(minutes=2)},
        {"is_correct": True, "score": 0.95, "evaluated_at": t0 + timedelta(minutes=4)},
    ]
    same_sess_ret = compute_spaced_retention_outcome(evaluations=same_session_evals, now=t0 + timedelta(minutes=10))
    assert same_sess_ret["status"] == "unverified"
    assert same_sess_ret["retention_verified"] is False
    assert same_sess_ret["retention_hits"] == 0

    # Short-term follow-up (+16 hours)
    short_evals = same_session_evals + [
        {"is_correct": True, "score": 0.9, "evaluated_at": t0 + timedelta(hours=16)}
    ]
    short_ret = compute_spaced_retention_outcome(evaluations=short_evals, now=t0 + timedelta(hours=16))
    assert short_ret["status"] == "short_term_verified"
    assert short_ret["retention_verified"] is True
    assert short_ret["short_term_passed"] == 1

    # Delayed (+80h) and long-term (+190h) spaced recall
    long_evals = short_evals + [
        {"is_correct": True, "score": 0.92, "evaluated_at": t0 + timedelta(hours=80)},
        {"is_correct": True, "score": 0.95, "evaluated_at": t0 + timedelta(hours=190)},
    ]
    long_ret = compute_spaced_retention_outcome(
        evaluations=long_evals,
        persisted_progress={"next_review_due_at": t0 + timedelta(days=20)},
        now=t0 + timedelta(days=9),
    )
    assert long_ret["status"] == "long_term_retained"
    assert long_ret["long_term_passed"] == 1
    assert long_ret["evidence_expired"] is False

    # Expired evidence (> RETENTION_EXPIRY_DAYS after last spaced pass)
    expired_ret = compute_spaced_retention_outcome(
        evaluations=long_evals,
        now=t0 + timedelta(days=RETENTION_EXPIRY_DAYS + 12),
    )
    assert expired_ret["evidence_expired"] is True
    assert expired_ret["status"] == "stale_reverification_needed"
    assert expired_ret["retention_verified"] is False


def test_knowledge_transfer_evidence_and_anti_memorization_guard():
    # 1. Simple recall prompt does NOT qualify as transfer
    elig_recall, _, _ = classify_question_transfer_eligibility(
        question_text="State Newton's second law.",
        difficulty="easy",
    )
    assert elig_recall is False

    # 2. Duplicate prompt closely matching prior question does NOT qualify
    elig_dup, cue_dup, _ = classify_question_transfer_eligibility(
        question_text="Explain why doubling mass halves acceleration for a constant force?",
        difficulty="challenging",
        prior_question_texts=["Explain why doubling mass halves acceleration for a constant force!"],
    )
    assert elig_dup is False
    assert cue_dup == "duplicate_prompt"

    # 3. Novel reasoning/application prompt with terse single-word answer or verbatim echo is REJECTED
    echo_chk = assess_transfer_answer_evidence(
        question_text="Explain why doubling mass halves acceleration when net force stays constant.",
        expected_answer="Because a = F/m, increasing m reduces a proportionally.",
        transcript="Doubling mass halves acceleration when net force stays constant",
        is_correct=True,
        score=0.85,
        difficulty="challenging",
    )
    assert echo_chk["is_transfer_probe"] is True
    assert echo_chk["transfer_verified"] is False

    terse_chk = assess_transfer_answer_evidence(
        question_text="Explain why a stone accelerates slower than a pebble under equal push.",
        expected_answer="Because greater mass resists acceleration per a = F/m.",
        transcript="heavier",
        is_correct=True,
        score=0.80,
        difficulty="medium",
    )
    assert terse_chk["transfer_verified"] is False

    # 4. Valid independent reasoning answer IS verified
    valid_chk = assess_transfer_answer_evidence(
        question_text="Explain why a stone accelerates slower than a pebble under equal push.",
        expected_answer="Because greater mass lowers acceleration a = F/m.",
        transcript="Because by F=ma, greater mass gives smaller acceleration a = F/m for the same force.",
        is_correct=True,
        score=0.92,
        difficulty="challenging",
    )
    assert valid_chk["transfer_verified"] is True


def test_longitudinal_improvement_regression_and_single_miss_guard():
    t0 = datetime(2026, 5, 1, 9, 0, tzinfo=timezone.utc)

    # 1. One wrong answer after strong baseline MUST NOT trigger regression
    one_miss = [
        {"is_correct": True, "score": 0.90, "evaluated_at": t0},
        {"is_correct": True, "score": 0.95, "evaluated_at": t0 + timedelta(hours=1)},
        {"is_correct": False, "score": 0.40, "evaluated_at": t0 + timedelta(days=2)},
    ]
    # Note: 1 miss triggers retention recheck watchlist at worst, NEVER regressed if baseline high & single miss unless multi-attempt lapse
    traj_one = compute_longitudinal_trajectory(
        evaluations=one_miss[:2] + [{"is_correct": False, "score": 0.3, "evaluated_at": t0 + timedelta(minutes=10)}],
        now=t0 + timedelta(hours=1),
    )
    assert traj_one["regression_detected"] is False
    assert traj_one["status"] != "regressing"

    # 2. Genuine multi-session regression
    regressing_evals = [
        {"is_correct": True, "score": 0.90, "evaluated_at": t0},
        {"is_correct": True, "score": 0.92, "evaluated_at": t0 + timedelta(hours=1)},
        {"is_correct": False, "score": 0.30, "evaluated_at": t0 + timedelta(days=4)},
        {"is_correct": False, "score": 0.25, "evaluated_at": t0 + timedelta(days=6)},
    ]
    ret_lapsed = compute_spaced_retention_outcome(evaluations=regressing_evals, now=t0 + timedelta(days=6))
    traj_reg = compute_longitudinal_trajectory(
        evaluations=regressing_evals,
        retention_summary=ret_lapsed,
        now=t0 + timedelta(days=6),
    )
    assert traj_reg["regression_detected"] is True
    assert traj_reg["status"] == "regressing"

    # 3. Sustained improvement across sessions
    improving_evals = [
        {"is_correct": False, "score": 0.35, "evaluated_at": t0},
        {"is_correct": False, "score": 0.45, "evaluated_at": t0 + timedelta(minutes=5)},
        {"is_correct": True, "score": 0.85, "evaluated_at": t0 + timedelta(days=2)},
        {"is_correct": True, "score": 0.92, "evaluated_at": t0 + timedelta(days=2, minutes=10)},
    ]
    traj_imp = compute_longitudinal_trajectory(
        evaluations=improving_evals,
        misconceptions=[{"status": "resolved", "occurrence_count": 2}],
        now=t0 + timedelta(days=3),
    )
    assert traj_imp["sustained_improvement"] is True
    assert traj_imp["status"] == "sustained_improvement"


@pytest.mark.asyncio
async def test_typed_milestone_completion_criteria_and_idempotency(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student(nickname="Meera")
    db_session.add(student)
    await db_session.flush()

    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
    created = await AutonomousGoalService.propose_or_create_goal(
        db_session,
        student,
        title="Quadratic Mastery Journey",
        target_days=14,
        explicit_topic_id="top_math_10_quad",
        auto_confirm=True,
        now=t0,
    )
    ms_quad = created["milestones"][0]
    tid = ms_quad.topic_id

    sess = ConversationSession(
        id="sess_ms_j",
        student_id=student.id,
        active_subject="Mathematics",
        active_topic="Quadratic Equations",
    )
    db_session.add(sess)
    # Viewing a lesson alone MUST NOT complete milestone
    db_session.add(
        ConversationTurn(
            id="turn_lesson_only",
            session_id=sess.id,
            student_id=student.id,
            role="tutor",
            agent_name="teaching_agent",
            user_input="Explain quadratic equations",
            agent_response="Here is ax^2 + bx + c = 0.",
        )
    )
    qz = Quiz(
        id="qz_j1",
        session_id=sess.id,
        student_id=student.id,
        topic_id=tid,
        difficulty="medium",
        score_percentage=100.0,
        status="completed",
        created_at=t0,
    )
    db_session.add(qz)
    # Add 3 same-session strong answers -> completes concept_understanding, NOT retention or application!
    for i in range(3):
        qq = QuizQuestion(
            id=f"qq_j_{i}",
            quiz_id=qz.id,
            student_id=student.id,
            question_text=f"Solve x^2 = {4 + i}",
            expected_answer=f"{2 + i}",
            hint="Take square root",
            difficulty="easy",
        )
        ans = StudentAnswer(
            id=f"ans_j_{i}",
            quiz_id=qz.id,
            question_id=qq.id,
            student_id=student.id,
            transcript=f"{2 + i}",
            submitted_at=t0 + timedelta(minutes=i + 1),
        )
        ev = EvaluationResult(
            id=f"ev_j_{i}",
            answer_id=ans.id,
            student_id=student.id,
            is_correct=1,
            score=0.95,
            feedback_text="Good",
            evaluated_at=t0 + timedelta(minutes=i + 1),
        )
        db_session.add_all([qq, ans, ev])
    await db_session.flush()

    # Retention milestone MUST stay incomplete after same-session answers
    rec_ret_fail = await AutonomousGoalService.reconcile_milestone_progress(
        db_session,
        student_id=student.id,
        evaluated_topic_id=tid,
        milestone_types={tid: "retention"},
        now=t0 + timedelta(minutes=10),
    )
    assert rec_ret_fail["updated_milestones"] == []

    # Application milestone MUST stay incomplete on rote questions
    rec_app_fail = await AutonomousGoalService.reconcile_milestone_progress(
        db_session,
        student_id=student.id,
        evaluated_topic_id=tid,
        milestone_types={tid: "application"},
        now=t0 + timedelta(minutes=10),
    )
    assert rec_app_fail["updated_milestones"] == []

    # Now add a spaced check +20h with unfamiliar application reasoning
    qq_tr = QuizQuestion(
        id="qq_j_tr",
        quiz_id=qz.id,
        student_id=student.id,
        question_text="Explain why discriminant b^2 - 4ac determines whether a real-world projectile hits ground twice.",
        expected_answer="When b^2 - 4ac > 0 there are two real roots representing two time intercepts.",
        hint="Connect discriminant sign to roots.",
        difficulty="challenging",
    )
    ans_tr = StudentAnswer(
        id="ans_j_tr",
        quiz_id=qz.id,
        question_id=qq_tr.id,
        student_id=student.id,
        transcript="Because when b^2 - 4ac is positive the equation has two real roots for time t.",
        submitted_at=t0 + timedelta(hours=20),
    )
    ev_tr = EvaluationResult(
        id="ev_j_tr",
        answer_id=ans_tr.id,
        student_id=student.id,
        is_correct=1,
        score=0.92,
        feedback_text="Clear application",
        evaluated_at=t0 + timedelta(hours=20),
    )
    db_session.add_all([qq_tr, ans_tr, ev_tr])
    await db_session.flush()

    # Pure evaluator confirms both retention and application are now satisfied
    t_outcome = await LearningOutcomeService.get_topic_learning_outcome(
        db_session, student_id=student.id, topic_id=tid, now=t0 + timedelta(hours=20)
    )
    assert evaluate_milestone_completion_evidence(milestone_type="retention", topic_outcome=t_outcome)["is_complete"] is True
    assert evaluate_milestone_completion_evidence(milestone_type="application", topic_outcome=t_outcome)["is_complete"] is True

    # Milestone reconciliation succeeds & stays idempotent on second call
    rec_ok = await AutonomousGoalService.reconcile_milestone_progress(
        db_session,
        student_id=student.id,
        evaluated_topic_id=tid,
        milestone_types={tid: "application"},
        now=t0 + timedelta(hours=20),
    )
    assert ms_quad.id in rec_ok["updated_milestones"]
    rec_dup = await AutonomousGoalService.reconcile_milestone_progress(
        db_session,
        student_id=student.id,
        evaluated_topic_id=tid,
        milestone_types={tid: "application"},
        now=t0 + timedelta(hours=20),
    )
    assert rec_dup["updated_milestones"] == []


@pytest.mark.asyncio
async def test_revision_task_deduplication_and_goal_priority_respect(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student(nickname="Rohan")
    db_session.add(student)
    await db_session.flush()

    now = datetime(2026, 6, 5, 10, 0, tzinfo=timezone.utc)
    # Topic 1 (Light) has non-urgent revision due; Topic 2 (Quadratic Equations) is active
    # priority milestone with a struggling misconception to remediate first.
    await AutonomousGoalService.propose_or_create_goal(
        db_session,
        student,
        title="Master Quadratic Focus",
        target_days=5,
        explicit_topic_id="top_math_10_quad",
        auto_confirm=True,
        now=now,
    )
    await LearnerMemoryService.record_or_update_misconception(
        db_session,
        student_id=student.id,
        topic_id="top_math_10_quad",
        misconception_text="Sign error when shifting constant term in quadratic equation",
    )
    db_session.add(
        LearningProgress(
            id="lp_rev_due",
            student_id=student.id,
            topic_id="top_sci_10_light",
            mastery_score=0.72,
            practice_count=3,
            needs_revision=1,
            next_review_due_at=now - timedelta(days=2),
        )
    )
    await db_session.flush()

    tasks1 = await LearningRuntimeService.sync_student_learning_tasks(
        db_session, student_id=student.id, now=now
    )
    tasks2 = await LearningRuntimeService.sync_student_learning_tasks(
        db_session, student_id=student.id, now=now + timedelta(minutes=15)
    )
    rev_tasks = [t for t in tasks2 if t.task_type == "revision_due" and t.topic_id == "top_sci_10_light"]
    assert len(rev_tasks) == 1  # Strictly deduplicated across overlapping syncs
    assert rev_tasks[0].priority <= 58  # Deferred behind active higher-priority goal milestone (66)
    ms_tasks = [t for t in tasks1 if t.task_type == "complete_milestone"]
    assert len(ms_tasks) == 1 and ms_tasks[0].priority > rev_tasks[0].priority


@pytest.mark.asyncio
async def test_strategy_effectiveness_validation_and_cold_start_fallback(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student(nickname="Lakshmi")
    other = _make_student(nickname="OtherStudent")
    db_session.add_all([student, other])
    await db_session.flush()

    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
    # 1. Single observation -> below comparable threshold -> attribution_verified=False, fallback maintained
    await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
        db_session,
        student_id=student.id,
        topic_id="top_math_10_quad",
        topic_title="Quadratic Equations",
        strategy_name="worked_example_scaffold",
        is_correct=True,
        score=0.90,
        now=t0,
    )
    val1 = await LearningOutcomeService.validate_teaching_strategy_outcomes(
        db_session, student_id=student.id, topic_id="top_math_10_quad", now=t0
    )
    assert val1["strategies_evaluated"] == 1
    assert val1["strategies"][0]["attribution_verified"] is False
    assert val1["validated_strategy"] is None
    assert val1["fallback_strategy"] == "standard_conceptual"

    # 2. Second comparable observation + retention verified -> attribution_verified=True
    await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
        db_session,
        student_id=student.id,
        topic_id="top_math_10_quad",
        topic_title="Quadratic Equations",
        strategy_name="worked_example_scaffold",
        is_correct=True,
        score=0.95,
        retention_verified=True,
        now=t0 + timedelta(days=2),
    )
    val2 = await LearningOutcomeService.validate_teaching_strategy_outcomes(
        db_session, student_id=student.id, topic_id="top_math_10_quad", now=t0 + timedelta(days=2)
    )
    assert val2["strategies"][0]["attribution_verified"] is True
    assert val2["strategies"][0]["outcomes"]["retention_verified_hits"] >= 1
    assert val2["strategies"][0]["observation_period"]["span_days"] == 2.0
    assert val2["validated_strategy"] == "worked_example_scaffold"

    # Student isolation: `other` sees 0 strategies
    val_other = await LearningOutcomeService.validate_teaching_strategy_outcomes(
        db_session, student_id=other.id, now=t0 + timedelta(days=2)
    )
    assert val_other["strategies_evaluated"] == 0


@pytest.mark.asyncio
async def test_progress_outcomes_api_isolation_multilingual_and_zero_llm_mentor(client, db_session: AsyncSession):
    await seed_curriculum(db_session)

    reg_a = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "Aarav",
            "education_level": "school",
            "grade_or_year": 10,
            "preferred_language": "en-IN",
        },
    )
    assert reg_a.status_code == 201
    tok_a = reg_a.json()["access_token"]
    stu_a_id = reg_a.json()["student_id"]

    reg_b = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "Bhavna",
            "education_level": "school",
            "grade_or_year": 10,
            "preferred_language": "te-IN",
        },
    )
    assert reg_b.status_code == 201
    tok_b = reg_b.json()["access_token"]

    # Seed verified outcomes strictly for Student A
    t0 = datetime.now(timezone.utc) - timedelta(days=4)
    qz = Quiz(
        id="qz_api_a",
        student_id=stu_a_id,
        topic_id="top_math_10_quad",
        difficulty="medium",
        score_percentage=90.0,
        status="completed",
        created_at=t0,
    )
    db_session.add(qz)
    for idx, dt in enumerate([t0, t0 + timedelta(minutes=2), t0 + timedelta(minutes=4), t0 + timedelta(hours=80)]):
        qq = QuizQuestion(
            id=f"qq_api_{idx}",
            quiz_id=qz.id,
            student_id=stu_a_id,
            question_text=f"Solve step {idx}" if idx < 3 else "Explain why positive discriminant implies two real roots.",
            expected_answer="2" if idx < 3 else "Because square root of positive number yields two distinct real values.",
            hint="Use quadratic formula",
            difficulty="challenging" if idx == 3 else "medium",
        )
        ans = StudentAnswer(
            id=f"ans_api_{idx}",
            quiz_id=qz.id,
            question_id=qq.id,
            student_id=stu_a_id,
            transcript="2" if idx < 3 else "Because positive b^2-4ac produces two real square root branches.",
            submitted_at=dt,
        )
        ev = EvaluationResult(
            id=f"ev_api_{idx}",
            answer_id=ans.id,
            student_id=stu_a_id,
            is_correct=1,
            score=0.95,
            feedback_text="Verified",
            evaluated_at=dt,
        )
        db_session.add_all([qq, ans, ev])
    await db_session.commit()

    # English, Telugu, and Tanglish reports for Student A
    r_en = await client.get(
        "/api/v1/progress/learning-outcomes?language=en-IN",
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert r_en.status_code == 200
    body_en = r_en.json()
    assert body_en["totals"]["demonstrated_count"] >= 1
    assert body_en["totals"]["retained_count"] >= 1
    assert body_en["totals"]["transfer_verified_count"] >= 1
    assert "Quadratic Equations" in body_en["currently_demonstrated"]

    r_te = await client.get(
        "/api/v1/progress/learning-outcomes?language=te-IN",
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert r_te.status_code == 200
    assert "మీరు స్పష్టంగా నేర్చుకున్న అంశాలు" in r_te.json()["student_summary"]

    r_tan = await client.get(
        "/api/v1/progress/learning-outcomes?language=tanglish",
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert r_tan.status_code == 200
    assert "Meeru clarity ga nerchukunna topics" in r_tan.json()["student_summary"]

    # Cross-student isolation: Student B sees 0 outcomes
    r_b = await client.get(
        "/api/v1/progress/learning-outcomes",
        headers={"Authorization": f"Bearer {tok_b}"},
    )
    assert r_b.status_code == 200
    assert r_b.json()["totals"]["demonstrated_count"] == 0
    assert r_b.json()["totals"]["retained_count"] == 0

    r_sum = await client.get(
        "/api/v1/progress/summary",
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert r_sum.status_code == 200
    assert r_sum.json()["learning_outcome_overview"]["demonstrated_count"] >= 1

    # Student B companion brief also exposes clean uninflated outcome summary
    stu_a = await db_session.get(Student, stu_a_id)
    brief_a = await build_companion_brief(db_session, student=stu_a)
    assert brief_a["outcome_summary"]["demonstrated_count"] >= 1
    assert brief_a["outcome_summary"]["retained_count"] >= 1

    # Out-of-syllabus topic returns 403
    r_forbidden = await client.get(
        "/api/v1/progress/learning-outcomes?topic_id=nonexistent_topic",
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert r_forbidden.status_code == 403

    # Deterministic 0-LLM mentor reply for outcome inquiry + budget preservation
    mock_llm = AsyncMock()
    mentor = StudentMentor(llm_service=mock_llm)
    m_state = await mentor.execute(
        {
            "student_id": stu_a_id,
            "workflow": WorkflowType.PROGRESS_CHECK.value,
            "user_message": "What have I retained so far?",
            "student_context": {"preferred_language": "en-IN"},
            "learning_outcome_profile": body_en,
            "llm_call_count": 0,
            "max_llm_budget": 1,
            "hop_count": 0,
        }
    )
    assert m_state["llm_call_count"] == 0
    mock_llm.generate.assert_not_awaited()
    assert "Quadratic Equations" in m_state["final_response"]

    # Repeated misconception blocks mastery & flags persistent_misconception cleanly
    misc_out = compute_topic_learning_outcome(
        topic_id="top_math_10_quad",
        topic_title="Quadratic Equations",
        attempted_questions=3,
        evaluations=[
            {"is_correct": False, "score": 0.45, "evaluated_at": t0},
            {"is_correct": False, "score": 0.50, "evaluated_at": t0 + timedelta(hours=1)},
            {"is_correct": False, "score": 0.52, "evaluated_at": t0 + timedelta(hours=2)},
        ],
        misconceptions=[
            {"concept_key": "sign_error", "title": "Lost negative sign", "category": "sign_error", "occurrence_count": 2, "status": "active"}
        ],
        now=t0 + timedelta(hours=3),
    )
    assert misc_out["immediate_understanding"]["status"] == "needs_reinforcement"
    assert misc_out["longitudinal"]["status"] == "persistent_misconception"

    # QuizAgent & EvaluationAgent transfer integration respects budget cleanly
    from backend.app.agents.evaluation import EvaluationAgent
    from backend.app.agents.quiz import QuizAgent

    quiz_llm = AsyncMock()
    quiz_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content='{"question_text": "Explain why b^2 - 4ac < 0 means a parabola never touches the x-axis.", "expected_answer": "Because negative discriminant yields no real solutions.", "speech_text": "Explain why a negative discriminant yields no x-intercepts.", "hint": "Connect roots to x-intercepts.", "difficulty": "challenging"}',
            model="gemini-2.5-flash",
            usage=TokenUsage(input_tokens=30, output_tokens=35, total_tokens=65),
            latency_ms=10.0,
        )
    )
    q_agent = QuizAgent(llm_service=quiz_llm)
    q_state = await q_agent.execute(
        {
            "active_topic_id": "top_math_10_quad",
            "active_topic_name": "Quadratic Equations",
            "student_context": {"education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
            "adaptive_recommendation": {"topic_id": "top_math_10_quad", "topic_title": "Quadratic Equations", "difficulty": "challenging", "topic_status": "strong"},
            "learning_outcome_profile": {"knowledge_transfer": {"transfer_verified": False}},
            "llm_call_count": 0,
            "max_llm_budget": 1,
            "hop_count": 0,
        }
    )
    assert q_state["quiz_question"]["assessment_focus"] == "transfer_application"
    assert q_state["llm_call_count"] == 1

    eval_agent = EvaluationAgent(llm_service=quiz_llm)
    e_state = await eval_agent.execute(
        {
            "quiz_question": {
                "question_text": "Explain why b^2 - 4ac < 0 means a parabola never touches the x-axis.",
                "expected_answer": "Because negative discriminant yields no real solutions.",
                "difficulty": "challenging",
                "assessment_focus": "transfer_application",
            },
            "student_answer": "Random guess",
            "llm_call_count": 1,
            "max_llm_budget": 1,  # Budget already exhausted -> deterministic fallback only
            "hop_count": 0,
        }
    )
    assert e_state["llm_call_count"] == 1  # Budget strictly enforced
    assert e_state["evaluation_result"]["is_correct"] is False
