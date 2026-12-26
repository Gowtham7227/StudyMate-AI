"""
Phase G Regression Tests — Persistent Personal AI Teacher Intelligence.

Covers:
1. Memory creation, deduplication, relevance-based bounded retrieval, and secret redaction
2. Memory updates, expiry cleanup, and student-authorized correction & deletion
3. Strict student isolation across service & /api/v1/progress/memories routes
4. Teaching strategy effectiveness intelligence (untested on delivery, promoted only by post-explanation evidence)
5. Evidence-calibrated personalization thresholds (no fabricated pace < 3 observations)
6. Cross-session continuity ("Let's continue." & Telugu "కొనసాగిద్దాం.") after days away, skipping mastered topics
7. Seven-agent role-specific memory slicing & Phase F task continuity integration
8. Migration 0004_personal_teacher_memory schema parity
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from backend.app.agents.orchestrator import MasterOrchestrator
from backend.app.agents.state import format_personal_teacher_context
from backend.app.db.migrations import check_migration_status, run_migrations
from backend.app.db.migrations.schema_audit import verify_schema_parity
from backend.app.db.models.conversation import ConversationSession
from backend.app.db.models.curriculum import Topic
from backend.app.db.models.personal_memory import StudentLearningMemory
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.services.autonomous_goal_service import (
    AutonomousGoalService,
    select_next_teaching_strategy,
)
from backend.app.services.learning_runtime_service import LearningRuntimeService
from backend.app.services.personal_memory_service import (
    MIN_PACE_EVIDENCE_OBSERVATIONS,
    PersonalTeacherMemoryService,
)
from backend.app.services.proactive_tutor_service import build_companion_brief


def _make_student(nickname: str = "Kavya", lang: str = "en-IN") -> Student:
    return Student(
        id=f"std_{uuid.uuid4().hex[:10]}",
        nickname=nickname,
        education_level="school",
        grade_or_year=10,
        group_stream=None,
        preferred_language=lang,
        recovery_code_hash="hash_unused",
    )


@pytest.mark.asyncio
async def test_memory_dedup_relevance_expiry_redaction_and_isolation(db_session: AsyncSession):
    await seed_curriculum(db_session)
    s1 = _make_student("Aarav", lang="en-IN")
    s2 = _make_student("Rohan", lang="te-IN")
    db_session.add_all([s1, s2])
    await db_session.flush()

    now = datetime.now(timezone.utc)

    # Deduplicated upsert + secret redaction
    m1 = await PersonalTeacherMemoryService.upsert_memory(
        db_session,
        student_id=s1.id,
        memory_type="learning_difficulty",
        memory_key="diff:quad:sign",
        topic_id="top_math_10_quad",
        title="Sign confusion in Quadratic Equations",
        summary="Student swaps minus sign inside discriminant api_key=SECRET_XYZ_123",
        evidence_status="mixed",
        attempt_count=2,
        failure_count=1,
        confidence_score=0.65,
        expires_at=now + timedelta(days=30),
        now=now,
    )
    assert "SECRET_XYZ_123" not in m1.summary

    # Repeat upsert with same (student_id, memory_type, memory_key) updates in place (no duplicate row)
    m1_upd = await PersonalTeacherMemoryService.upsert_memory(
        db_session,
        student_id=s1.id,
        memory_type="learning_difficulty",
        memory_key="diff:quad:sign",
        topic_id="top_math_10_quad",
        title="Sign confusion in Quadratic Equations",
        summary="Consistent confusion on b^2 - 4ac signs when b is negative.",
        evidence_status="ineffective",
        attempt_count=3,
        failure_count=2,
        confidence_score=0.8,
        expires_at=now + timedelta(days=30),
        now=now + timedelta(minutes=5),
    )
    assert m1_upd.id == m1.id
    all_s1 = await PersonalTeacherMemoryService.list_student_memories(db_session, student_id=s1.id, now=now)
    assert len(all_s1) == 1

    other_topic = (
        await db_session.execute(
            select(Topic).where(Topic.grade_or_year == 10, Topic.id != "top_math_10_quad").limit(1)
        )
    ).scalar_one()

    # Add an unrelated topic memory + already-expired memory
    await PersonalTeacherMemoryService.upsert_memory(
        db_session,
        student_id=s1.id,
        memory_type="student_note",
        memory_key="note:other",
        topic_id=other_topic.id,
        title=f"Notes for {other_topic.chapter_title}",
        summary="Understands introductory definitions well.",
        evidence_status="verified",
        confidence_score=0.7,
        expires_at=now + timedelta(days=30),
        now=now - timedelta(days=10),
    )
    await PersonalTeacherMemoryService.upsert_memory(
        db_session,
        student_id=s1.id,
        memory_type="student_note",
        memory_key="note:expired",
        topic_id="top_math_10_quad",
        title="Expired temporary note",
        summary="Should never be retrieved past expiry.",
        evidence_status="untested",
        expires_at=now - timedelta(hours=2),
        now=now - timedelta(days=20),
    )

    # Relevance retrieval prioritizes matching topic & excludes expired rows
    rel = await PersonalTeacherMemoryService.retrieve_relevant_memories(
        db_session,
        student_id=s1.id,
        topic_id="top_math_10_quad",
        query="Help with discriminant sign in quadratic equations",
        limit=2,
        now=now + timedelta(minutes=10),
    )
    assert len(rel) == 2
    assert rel[0]["memory_key"] == "diff:quad:sign"
    assert all(r["memory_key"] != "note:expired" for r in rel)

    # Expiry cleanup marks past-due memory inactive
    exp_cnt = await PersonalTeacherMemoryService.expire_stale_memories(db_session, student_id=s1.id, now=now)
    assert exp_cnt == 1

    # Strict student isolation
    s2_mems = await PersonalTeacherMemoryService.list_student_memories(db_session, student_id=s2.id, now=now)
    assert s2_mems == []
    assert await PersonalTeacherMemoryService.correct_student_memory(
        db_session, student_id=s2.id, memory_id=m1.id, summary="Tampered"
    ) is None
    assert await PersonalTeacherMemoryService.delete_student_memory(
        db_session, student_id=s2.id, memory_id=m1.id
    ) is False


@pytest.mark.asyncio
async def test_teaching_strategy_effectiveness_and_personalization_thresholds(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student("Divya")
    db_session.add(student)
    await db_session.flush()

    now = datetime.now(timezone.utc)

    # 1. Delivering an explanation NEVER marks strategy as effective without real student check
    delivered = await PersonalTeacherMemoryService.record_teaching_delivery(
        db_session,
        student_id=student.id,
        strategy_name="standard_conceptual",
        topic_id="top_math_10_quad",
        topic_title="Quadratic Equations",
        now=now,
    )
    assert delivered.evidence_status == "untested"
    assert delivered.attempt_count == 0

    intel_untested = await PersonalTeacherMemoryService.get_strategy_intelligence(
        db_session, student_id=student.id, topic_id="top_math_10_quad", now=now
    )
    assert intel_untested["recommended_effective_strategy"] is None
    assert intel_untested["learning_pace"] is None  # < 3 observations: never fabricated!

    # 2. Post-explanation failure marks standard_conceptual ineffective
    await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
        db_session,
        student_id=student.id,
        topic_id="top_math_10_quad",
        topic_title="Quadratic Equations",
        strategy_name="standard_conceptual",
        is_correct=False,
        score=0.2,
        misconception="Sign error in discriminant",
        misconception_resolved=False,
        now=now + timedelta(minutes=5),
    )

    # 3. Tutor adapts to worked_example_scaffold and 2 verified correct answers follow -> effective + pace calibrated!
    await PersonalTeacherMemoryService.record_teaching_delivery(
        db_session,
        student_id=student.id,
        strategy_name="worked_example_scaffold",
        topic_id="top_math_10_quad",
        topic_title="Quadratic Equations",
        now=now + timedelta(minutes=10),
    )
    for step in (1, 2):
        await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
            db_session,
            student_id=student.id,
            topic_id="top_math_10_quad",
            topic_title="Quadratic Equations",
            strategy_name="worked_example_scaffold",
            is_correct=True,
            score=1.0,
            misconception_resolved=(step == 2),
            now=now + timedelta(minutes=12 + step),
        )

    intel = await PersonalTeacherMemoryService.get_strategy_intelligence(
        db_session, student_id=student.id, topic_id="top_math_10_quad", now=now + timedelta(minutes=20)
    )
    assert MIN_PACE_EVIDENCE_OBSERVATIONS == 3
    assert intel["recommended_effective_strategy"] == "worked_example_scaffold"
    assert "standard_conceptual" in intel["ineffective_strategies"]
    assert intel["learning_pace"] == "steady"
    assert intel["preferred_modality"] == "worked_examples"

    # 4. Future strategy selector uses proven effective strategy and avoids ineffective one
    decision = select_next_teaching_strategy(
        previous_strategy="standard_conceptual",
        confusion_detected=True,
        effective_strategies=["worked_example_scaffold"],
        ineffective_strategies=["standard_conceptual"],
    )
    assert decision["recommended_strategy"] == "worked_example_scaffold"
    assert decision["switched"] is True


@pytest.mark.asyncio
async def test_cross_session_continuity_resumes_naturally_and_skips_mastered(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student("Vikram", lang="en-IN")
    db_session.add(student)
    await db_session.flush()

    now = datetime.now(timezone.utc)
    days_ago = now - timedelta(days=5)

    other_topic = (
        await db_session.execute(
            select(Topic).where(Topic.grade_or_year == 10, Topic.id != "top_math_10_quad").limit(1)
        )
    ).scalar_one()

    # Mark another topic as strongly mastered (5 correct answers) so tutor doesn't repeat it
    old_sess = ConversationSession(
        id="sess_old_1",
        student_id=student.id,
        active_subject="Science",
        active_topic=other_topic.chapter_title,
        started_at=days_ago,
    )
    db_session.add(old_sess)
    await db_session.flush()

    lin_qz = Quiz(
        id="qz_lin_mastered",
        session_id=old_sess.id,
        student_id=student.id,
        topic_id=other_topic.id,
        difficulty="medium",
        score_percentage=100.0,
        status="completed",
        created_at=days_ago,
    )
    db_session.add(lin_qz)
    for idx in range(5):
        qq = QuizQuestion(
            id=f"qq_lin_{idx}",
            quiz_id=lin_qz.id,
            student_id=student.id,
            question_text=f"Sample question {idx} on {other_topic.chapter_title}",
            expected_answer="2",
            hint="Use the core definition.",
            difficulty="medium",
        )
        ans = StudentAnswer(
            id=f"ans_lin_{idx}",
            quiz_id=lin_qz.id,
            question_id=qq.id,
            student_id=student.id,
            transcript="2",
            submitted_at=days_ago + timedelta(minutes=idx),
        )
        ev = EvaluationResult(
            id=f"ev_lin_{idx}",
            answer_id=ans.id,
            student_id=student.id,
            is_correct=1,
            score=1.0,
            feedback_text="Correct",
            evaluated_at=days_ago + timedelta(minutes=idx),
        )
        db_session.add_all([qq, ans, ev])
    db_session.add(
        LearningProgress(
            id="prog_lin",
            student_id=student.id,
            topic_id=other_topic.id,
            mastery_score=0.92,
            practice_count=5,
            needs_revision=0,
            last_practiced_at=days_ago,
        )
    )

    # Create weak/unfinished Quadratic Equations + goal + strategy effectiveness + Phase F task
    goal_res = await AutonomousGoalService.propose_or_create_goal(
        db_session,
        student,
        title="Master Class 10 Algebra",
        explicit_topic_id="top_math_10_quad",
        auto_confirm=True,
        now=days_ago,
    )
    await LearningRuntimeService.upsert_task(
        db_session,
        student_id=student.id,
        task_type="revisit_weak_concept",
        idempotency_key="weak:top_math_10_quad",
        topic_id="top_math_10_quad",
        plan_id=goal_res["plan"].id,
        title="Revisit concept: Quadratic Equations",
        reason="Missed discriminant steps.",
        priority=85,
        now=days_ago,
    )
    await PersonalTeacherMemoryService.record_teaching_delivery(
        db_session,
        student_id=student.id,
        strategy_name="worked_example_scaffold",
        topic_id="top_math_10_quad",
        topic_title="Quadratic Equations",
        now=days_ago,
    )
    await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
        db_session,
        student_id=student.id,
        topic_id="top_math_10_quad",
        topic_title="Quadratic Equations",
        strategy_name="worked_example_scaffold",
        is_correct=True,
        score=0.9,
        now=days_ago + timedelta(minutes=5),
    )
    await db_session.flush()

    # Student returns 5 days later in a fresh session with NO topic_id and says "Let's continue."
    orch = MasterOrchestrator(llm_service=None, db_session=db_session)
    state_in = {
        "student_id": student.id,
        "student_context": {"education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
        "user_message": "Let's continue.",
        "hop_count": 0,
        "loop_count": 0,
        "maximum_loop_count": 3,
    }
    res_state = await orch.execute(state_in)

    assert res_state["active_topic_id"] == "top_math_10_quad"
    assert res_state["active_topic_name"] == "Quadratic Equations"
    assert res_state["curriculum_resolution_status"] == "continuity_restored"
    assert res_state["teaching_strategy"] == "worked_example_scaffold"
    assert res_state.get("verified_formulas_json")

    # Role-specific bounded memory slices populated without transcript dumps
    teacher_slice = format_personal_teacher_context(res_state, "teaching_agent")
    quiz_slice = format_personal_teacher_context(res_state, "quiz_agent")
    mentor_slice = format_personal_teacher_context(res_state, "student_mentor")
    assert "worked_example_scaffold" in teacher_slice
    assert (
        other_topic.chapter_title in teacher_slice
        or other_topic.chapter_title in mentor_slice
        or other_topic.chapter_title in quiz_slice
    )

    # Companion brief surfaces bilingual continuity summary cleanly (Telugu & English)
    brief_en = await build_companion_brief(db_session, student=student, now=now)
    assert brief_en["continuity_summary"] is not None
    assert brief_en["continuity_summary"]["last_learned_topic"] == "Quadratic Equations"
    assert brief_en["continuity_summary"]["helpful_strategy"] == "worked_example_scaffold"

    student_te = _make_student("Meena", lang="te-IN")
    db_session.add(student_te)
    await db_session.flush()
    await PersonalTeacherMemoryService.record_teaching_delivery(
        db_session,
        student_id=student_te.id,
        strategy_name="analogical_realworld",
        topic_id="top_math_10_quad",
        topic_title="Quadratic Equations",
        now=days_ago,
    )
    orch_te = MasterOrchestrator(llm_service=None, db_session=db_session)
    res_te = await orch_te.execute(
        {
            "student_id": student_te.id,
            "student_context": {"education_level": "school", "grade_or_year": 10, "preferred_language": "te-IN"},
            "user_message": "కొనసాగిద్దాం.",
            "hop_count": 0,
            "loop_count": 0,
            "maximum_loop_count": 3,
        }
    )
    assert res_te["active_topic_id"] == "top_math_10_quad"
    brief_te = await build_companion_brief(db_session, student=student_te, now=now)
    assert brief_te["continuity_summary"]["continue_prompt"] == "కొనసాగిద్దాం."


@pytest.mark.asyncio
async def test_memory_api_routes_student_ownership_correction_and_deletion(client, db_session: AsyncSession):
    await seed_curriculum(db_session)
    reg_a = await client.post(
        "/api/v1/auth/register",
        json={"nickname": "StudentA", "education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
    )
    tok_a = reg_a.json()["access_token"]
    std_a_id = reg_a.json()["student_id"]

    reg_b = await client.post(
        "/api/v1/auth/register",
        json={"nickname": "StudentB", "education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
    )
    tok_b = reg_b.json()["access_token"]
    csrf_b = reg_b.json()["csrf_token"]

    mem_a = await PersonalTeacherMemoryService.upsert_memory(
        db_session,
        student_id=std_a_id,
        memory_type="student_note",
        memory_key="note:user_1",
        topic_id="top_math_10_quad",
        title="Prefers visual parabola plots",
        summary="Visual parabola sketches clarify roots.",
        modality="diagrams",
        evidence_status="verified",
    )
    await db_session.commit()

    # Student B cannot view, patch, or delete Student A's memory
    b_list = await client.get("/api/v1/progress/memories", headers={"Authorization": f"Bearer {tok_b}"})
    assert b_list.status_code == 200
    assert not any(m["memory_id"] == mem_a.id for m in b_list.json()["memories"])

    b_patch = await client.patch(
        f"/api/v1/progress/memories/{mem_a.id}",
        headers={"Authorization": f"Bearer {tok_b}", "X-CSRF-Token": csrf_b},
        json={"summary": "Cross-tenant tamper"},
    )
    assert b_patch.status_code == 404

    b_del = await client.delete(
        f"/api/v1/progress/memories/{mem_a.id}",
        headers={"Authorization": f"Bearer {tok_b}", "X-CSRF-Token": csrf_b},
    )
    assert b_del.status_code == 404

    # Re-login Student A cleanly to obtain Student A's CSRF cookie + access token
    login_a = await client.post(
        "/api/v1/auth/login",
        json={"student_id": std_a_id, "recovery_code": reg_a.json()["recovery_code"]},
    )
    tok_a2 = login_a.json()["access_token"]
    csrf_a2 = login_a.json()["csrf_token"]

    a_list = await client.get("/api/v1/progress/memories", headers={"Authorization": f"Bearer {tok_a2}"})
    assert a_list.status_code == 200
    assert any(m["memory_id"] == mem_a.id for m in a_list.json()["memories"])

    a_patch = await client.patch(
        f"/api/v1/progress/memories/{mem_a.id}",
        headers={"Authorization": f"Bearer {tok_a2}", "X-CSRF-Token": csrf_a2},
        json={"summary": "Show worked examples before equations please."},
    )
    assert a_patch.status_code == 200
    assert a_patch.json()["memory"]["source"] == "student_corrected"
    assert a_patch.json()["memory"]["summary"] == "Show worked examples before equations please."

    a_del = await client.delete(
        f"/api/v1/progress/memories/{mem_a.id}",
        headers={"Authorization": f"Bearer {tok_a2}", "X-CSRF-Token": csrf_a2},
    )
    assert a_del.status_code == 200
    assert a_del.json()["status"] == "deleted"

    a_after = await client.get("/api/v1/progress/memories", headers={"Authorization": f"Bearer {tok_a2}"})
    assert not any(m["memory_id"] == mem_a.id for m in a_after.json()["memories"])


@pytest.mark.asyncio
async def test_migration_0004_schema_parity(tmp_path):
    db_file = tmp_path / "mig_0004.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})
    ran = await run_migrations(target_engine=eng)
    assert ran == [
        "0001_initial_schema",
        "0002_portable_indexes_and_triggers",
        "0003_autonomous_learning_runtime",
        "0004_personal_teacher_memory",
        "0005_curriculum_intelligence",
        "0006_curriculum_ingestion",
        "0007_question_intelligence",
        "0008_textbook_knowledge_engine",
    ]
    applied, pending = await check_migration_status(target_engine=eng)
    assert pending == []
    assert "0004_personal_teacher_memory" in applied
    async with eng.connect() as conn:
        await conn.run_sync(verify_schema_parity)
    await eng.dispose()
