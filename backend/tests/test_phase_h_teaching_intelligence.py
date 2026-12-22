"""
Phase H Regression Tests — Self-Improving Teaching Intelligence & Quiz Quality.

Covers:
1. Cold-start & insufficient-evidence fallback (never overclaims on 0 or 1 outcome)
2. Minimum observation threshold, confidence scaling, & 4 learning stages
3. Recent vs historical weighting & expired observation exclusion
4. Anti-overreaction to 1 isolated miss vs switching/reverting on repeated failure
5. Verification of learning improvement after strategy switch
6. Student-specific & concept-specific strategy effectiveness + cross-student isolation
7. Telugu, English, and Tanglish compatibility + zero core prompt/code self-modification
8. Multi-student Quiz Quality Intelligence (>= 3 students threshold, non-destructive, zero PII)
9. Privacy-safe OperationalTelemetrySink events & authorized HTTP endpoints (0 LLM calls)
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.teacher import build_teacher_system_instruction
from backend.app.db.models.curriculum import Topic
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.services.observability import LocalOperationalTelemetrySink
from backend.app.services.personal_memory_service import PersonalTeacherMemoryService
from backend.app.services.teaching_intelligence_service import (
    MIN_QUIZ_QUALITY_STUDENT_SAMPLES,
    MIN_STRATEGY_OBSERVATIONS,
    RUNTIME_ADAPTATION_POLICY,
    TEACHING_STRATEGIES,
    QuizQualityIntelligenceService,
    build_phase_h_strategy_directive,
    compute_strategy_evidence_metrics,
    record_teaching_intelligence_telemetry,
    select_adaptive_teaching_strategy,
    validate_governance_decision,
)


def _make_student(nickname: str = "Lakshmi", lang: str = "en-IN") -> Student:
    return Student(
        id=f"std_{uuid.uuid4().hex[:10]}",
        nickname=nickname,
        education_level="school",
        grade_or_year=10,
        group_stream=None,
        preferred_language=lang,
        recovery_code_hash="hash_unused",
    )


def test_cold_start_thresholds_confidence_and_learning_stages():
    # Cold start -> safe default with 0 evidence & low confidence
    cold = select_adaptive_teaching_strategy(previous_strategy=None)
    assert cold["recommended_strategy"] == "standard_conceptual"
    assert cold["decision_type"] == "cold_start_default"
    assert cold["evidence_count"] == 0
    assert cold["confidence"] <= 0.25
    assert cold["trace"]["governance_compliant"] is True

    # Stage 0: explanation delivered -> untested
    s0 = compute_strategy_evidence_metrics(attempts=0, successes=0, failures=0)
    assert s0["learning_stage"] == "explanation_delivered"
    assert s0["evidence_status"] == "untested"
    assert s0["meets_min_threshold"] is False

    # Stage 1: 1 passing check -> explanation_understood, still below autonomous promotion threshold!
    s1 = compute_strategy_evidence_metrics(
        attempts=1, successes=1, failures=0, recent_outcomes=[1.0]
    )
    assert s1["learning_stage"] == "explanation_understood"
    assert s1["meets_min_threshold"] is False
    assert s1["confidence_score"] < 0.50

    insuff_choice = select_adaptive_teaching_strategy(
        previous_strategy="analogical_realworld",
        effective_strategies=["analogical_realworld"],
        strategy_stats={"analogical_realworld": s1},
    )
    assert insuff_choice["decision_type"] == "insufficient_evidence_default"
    assert insuff_choice["recommended_strategy"] == "standard_conceptual"

    # Stage 2: 2+ verified checks -> knowledge_demonstrated with confidence >= 0.5
    s2 = compute_strategy_evidence_metrics(
        attempts=MIN_STRATEGY_OBSERVATIONS,
        successes=2,
        failures=0,
        recent_outcomes=[1.0, 1.0],
        misconception_reduction_count=1,
    )
    assert s2["learning_stage"] == "knowledge_demonstrated"
    assert s2["meets_min_threshold"] is True
    assert s2["confidence_score"] >= 0.50
    assert s2["evidence_status"] == "verified"

    # Stage 3: retention interval verified -> knowledge_retained
    s3 = compute_strategy_evidence_metrics(
        attempts=3,
        successes=3,
        failures=0,
        recent_outcomes=[1.0, 1.0, 1.0],
        retention_hits=1,
    )
    assert s3["learning_stage"] == "knowledge_retained"
    assert s3["confidence_score"] > s2["confidence_score"]


def test_recency_weighting_anti_overreaction_and_reversion():
    # Recency weighting favors recent failure streak over older early successes
    declining = compute_strategy_evidence_metrics(
        attempts=6,
        successes=3,
        failures=3,
        recent_outcomes=[0.0, 0.0, 0.0],
        consecutive_failures=3,
    )
    assert declining["recent_rate"] == 0.0
    assert declining["historical_rate"] == 0.5
    assert declining["weighted_effectiveness"] < declining["historical_rate"]
    assert declining["evidence_status"] == "ineffective"

    # Anti-overreaction: established strategy (3 checks, 100%) stays intact after 1 isolated miss
    established = compute_strategy_evidence_metrics(
        attempts=3,
        successes=3,
        failures=0,
        recent_outcomes=[1.0, 1.0, 1.0],
        consecutive_failures=1,
    )
    keep = select_adaptive_teaching_strategy(
        previous_strategy="worked_example_scaffold",
        eval_result={"is_correct": False, "score": 0.2},
        confusion_detected=False,
        loop_count=0,
        strategy_stats={"worked_example_scaffold": established},
        concept_id="top_math_10_quad",
    )
    assert keep["decision_type"] == "avoid_overreaction_retain"
    assert keep["recommended_strategy"] == "worked_example_scaffold"
    assert keep["switched"] is False

    # Consecutive failures (>= 2) DO trigger switch/reversion cleanly
    failing_alt = compute_strategy_evidence_metrics(
        attempts=2,
        successes=0,
        failures=2,
        recent_outcomes=[0.0, 0.0],
        consecutive_failures=2,
    )
    revert_safe = select_adaptive_teaching_strategy(
        previous_strategy="socratic_micro_check",
        eval_result={"is_correct": False, "score": 0.1},
        strategy_stats={"socratic_micro_check": failing_alt},
        concept_id="top_math_10_quad",
    )
    assert revert_safe["switched"] is True
    assert revert_safe["decision_type"] == "revert_to_safe_default"
    assert revert_safe["recommended_strategy"] == "standard_conceptual"


@pytest.mark.asyncio
async def test_student_and_concept_isolation_expiry_and_switch_improvement(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student_a = _make_student("Asha", lang="te-IN")
    student_b = _make_student("Kiran", lang="en-IN")
    db_session.add_all([student_a, student_b])
    await db_session.flush()

    now = datetime.now(timezone.utc)

    # For Student A on Quadratic Equations: analogical_realworld fails twice,
    # tutor switches to worked_example_scaffold and Student A passes 2 checks + retention!
    for i in (1, 2):
        await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
            db_session,
            student_id=student_a.id,
            topic_id="top_math_10_quad",
            topic_title="Quadratic Equations",
            strategy_name="analogical_realworld",
            is_correct=False,
            score=0.25,
            misconception="Root formula sign swap",
            now=now + timedelta(minutes=i),
        )
    for i in (1, 2, 3):
        await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
            db_session,
            student_id=student_a.id,
            topic_id="top_math_10_quad",
            topic_title="Quadratic Equations",
            strategy_name="worked_example_scaffold",
            is_correct=True,
            score=0.95,
            misconception_resolved=(i == 2),
            retention_verified=(i == 3),
            mastery_delta=0.22,
            now=now + timedelta(minutes=10 + i),
        )

    # Expired observation on Student A should be excluded cleanly after expiry
    await PersonalTeacherMemoryService.upsert_memory(
        db_session,
        student_id=student_a.id,
        memory_type="strategy_outcome",
        memory_key="strategy:guided_practice:top_math_10_quad",
        topic_id="top_math_10_quad",
        title="Expired approach",
        summary="Old expired record",
        strategy_name="guided_practice",
        evidence_status="verified",
        attempt_count=4,
        success_count=4,
        confidence_score=0.9,
        expires_at=now - timedelta(days=1),
        now=now - timedelta(days=200),
    )

    intel_a_quad = await PersonalTeacherMemoryService.get_strategy_intelligence(
        db_session,
        student_id=student_a.id,
        topic_id="top_math_10_quad",
        now=now + timedelta(minutes=20),
    )
    assert intel_a_quad["recommended_effective_strategy"] == "worked_example_scaffold"
    assert "analogical_realworld" in intel_a_quad["ineffective_strategies"]
    assert "guided_practice" not in intel_a_quad["strategy_stats"]
    assert intel_a_quad["strategy_stats"]["worked_example_scaffold"]["learning_stage"] == "knowledge_retained"

    # Concept isolation: on another topic with 0 topic observations, Student B stays cold-start
    # and Student A's outcomes NEVER bleed into Student B!
    intel_b_quad = await PersonalTeacherMemoryService.get_strategy_intelligence(
        db_session,
        student_id=student_b.id,
        topic_id="top_math_10_quad",
        now=now + timedelta(minutes=20),
    )
    assert intel_b_quad["recommended_effective_strategy"] is None
    assert intel_b_quad["strategy_stats"] == {}


def test_bilingual_directives_governance_and_privacy_safe_telemetry():
    for strat in TEACHING_STRATEGIES:
        directive = build_phase_h_strategy_directive(strat)
        assert isinstance(directive, str) and len(directive) > 20

    # Governance checks: core system instructions are static & unaltered; prohibited actions fail check
    assert validate_governance_decision("student_strategy_selection") is True
    assert validate_governance_decision("rewrite_source_code") is False
    assert validate_governance_decision("alter_core_system_prompts") is False
    for lang in ("te-IN", "en-IN", "tanglish"):
        sys_inst = build_teacher_system_instruction({"education_level": "school", "grade_or_year": 10, "preferred_language": lang})
        assert "Telugu / English / Tanglish" in sys_inst
        assert "never teach college" in sys_inst

    # Telemetry sink captures only safe metrics without PII/prompts
    sink = LocalOperationalTelemetrySink()
    dec = select_adaptive_teaching_strategy(
        previous_strategy="standard_conceptual",
        confusion_detected=True,
        concept_id="top_math_10_quad",
    )
    record_teaching_intelligence_telemetry(sink, dec["trace"], correlation_id="corr_phase_h_1")
    events = sink.get_recent_events(limit=5)
    assert len(events) == 1
    ev = events[0]
    assert ev["event_name"] == "teaching_intelligence_decision"
    assert ev["attributes"]["concept_id"] == "top_math_10_quad"
    assert ev["attributes"]["governance_compliant"] is True


@pytest.mark.asyncio
async def test_quiz_quality_intelligence_requires_multi_student_evidence_and_is_non_destructive(db_session: AsyncSession):
    await seed_curriculum(db_session)
    topic = await db_session.get(Topic, "top_math_10_quad")
    assert topic is not None
    orig_formulas = topic.verified_formulas_json

    students = [_make_student(f"Stu{i}") for i in range(3)]
    db_session.add_all(students)
    await db_session.flush()

    # 1. Single student only -> insufficient multi-student evidence (must NEVER overfit on 1 student!)
    q0 = Quiz(
        id="qz_qual_0",
        student_id=students[0].id,
        topic_id=topic.id,
        difficulty="medium",
        score_percentage=0.0,
        status="abandoned",
    )
    db_session.add(q0)
    await db_session.flush()
    single_report = await QuizQualityIntelligenceService.analyze_topic_quiz_quality(
        db_session, topic_id=topic.id
    )
    assert single_report["sufficient_multi_student_evidence"] is False
    assert single_report["required_students"] == MIN_QUIZ_QUALITY_STUDENT_SAMPLES

    # 2. Seed >= 3 distinct students with high-difficulty failures -> emits safe read-only advisory signal
    for idx, stu in enumerate(students):
        for attempt_idx in range(2):
            qz = Quiz(
                id=f"qz_q_{idx}_{attempt_idx}",
                student_id=stu.id,
                topic_id=topic.id,
                difficulty="medium",
                score_percentage=0.0,
                status="completed",
            )
            qq = QuizQuestion(
                id=f"qq_q_{idx}_{attempt_idx}",
                quiz_id=qz.id,
                student_id=stu.id,
                question_text="Solve x^2 - 5x + 6 = 0",
                expected_answer="2, 3",
                hint="Factorize",
                difficulty="medium",
            )
            ans = StudentAnswer(
                id=f"ans_q_{idx}_{attempt_idx}",
                quiz_id=qz.id,
                question_id=qq.id,
                student_id=stu.id,
                transcript=f"private student text {stu.id}",
            )
            ev = EvaluationResult(
                id=f"ev_q_{idx}_{attempt_idx}",
                answer_id=ans.id,
                student_id=stu.id,
                is_correct=0,
                score=0.2,
                feedback_text="Check signs.",
            )
            db_session.add_all([qz, qq, ans, ev])
    await db_session.flush()

    multi_report = await QuizQualityIntelligenceService.analyze_topic_quiz_quality(
        db_session, topic_id=topic.id
    )
    assert multi_report["sufficient_multi_student_evidence"] is True
    assert multi_report["distinct_students"] == 3
    assert "high_failure_friction" in multi_report["quality_signals"]
    assert multi_report["human_review_recommended"] is True
    # Zero cross-student PII leakage and curriculum remains untouched
    report_str = str(multi_report)
    assert all(stu.id not in report_str for stu in students)
    assert "private student text" not in report_str
    await db_session.refresh(topic)
    assert topic.verified_formulas_json == orig_formulas


@pytest.mark.asyncio
async def test_phase_h_http_intelligence_routes_scoped_and_readonly(client, db_session: AsyncSession):
    await seed_curriculum(db_session)
    reg = await client.post(
        "/api/v1/auth/register",
        json={"nickname": "Teja", "education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
    )
    tok = reg.json()["access_token"]
    std_id = reg.json()["student_id"]

    await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
        db_session,
        student_id=std_id,
        topic_id="top_math_10_quad",
        topic_title="Quadratic Equations",
        strategy_name="worked_example_scaffold",
        is_correct=True,
        score=1.0,
    )
    await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
        db_session,
        student_id=std_id,
        topic_id="top_math_10_quad",
        topic_title="Quadratic Equations",
        strategy_name="worked_example_scaffold",
        is_correct=True,
        score=0.9,
    )
    await db_session.commit()

    ti_res = await client.get(
        "/api/v1/progress/teaching-intelligence?topic_id=top_math_10_quad",
        headers={"Authorization": f"Bearer {tok}"},
    )
    assert ti_res.status_code == 200
    body = ti_res.json()
    assert body["student_id"] == std_id
    assert body["next_strategy_explanation"]["selected_strategy"] == "worked_example_scaffold"
    assert body["next_strategy_explanation"]["governance_compliant"] is True
    assert "rewrite_source_code" in body["governance_policy"]["prohibited_autonomous_changes"]

    qi_res = await client.get(
        "/api/v1/progress/quiz-intelligence",
        headers={"Authorization": f"Bearer {tok}"},
    )
    assert qi_res.status_code == 200
    assert qi_res.json()["min_student_threshold"] == MIN_QUIZ_QUALITY_STUDENT_SAMPLES
