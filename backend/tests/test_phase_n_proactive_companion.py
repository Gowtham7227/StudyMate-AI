"""
Phase N Regression Tests — Proactive Autonomous Learning Companion.

Covers:
1. Evidence-based opportunity detection & ranking
2. False-positive suppression (mastered topics, inactivity alone, single-attempt noise)
3. Quiet hours (midnight wraparound & same-day) + explicit opt-out + active-turn wait guard
4. Snooze/dismiss cooldown & feedback-driven priority adaptation
5. Student-controlled preferences GET/PUT validation & partial updates
6. Cross-student isolation & unauthorized rejection
7. Companion brief surface & bilingual EN/TE + voice-preferred tone adaptation
8. LearningRuntimeWorker background quiet-period / opt-out enforcement
9. Orchestrator `proactive_context` hydration & 7-agent formatting (0 extra LLM calls)
10. Privacy-safe telemetry (hashed student ref, no raw prompts/answers/names)
11. Concurrent preference updates without race errors
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.agents.orchestrator import MasterOrchestrator
from backend.app.agents.state import WorkflowType, format_personal_teacher_context
from backend.app.api.security import create_access_token, get_db
from backend.app.db.base import Base
from backend.app.db.models.learning_runtime import LearningTask
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import Quiz, QuizQuestion
from backend.app.db.models.student import Student
from backend.app.db.models.study_plan import StudyMilestone, StudyPlan
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.main import app
from backend.app.services.learning_runtime_service import (
    LearningRuntimeService,
    LearningRuntimeWorker,
)
from backend.app.services.observability import LocalOperationalTelemetrySink
from backend.app.services.proactive_companion_engine import (
    build_compact_turn_proactive_context,
    decide_proactive_intervention,
    detect_proactive_opportunities,
    get_proactive_feedback_summary,
    get_student_proactive_preferences,
    is_in_quiet_period,
    record_proactive_decision_telemetry,
    record_proactive_interaction_feedback,
    update_student_proactive_preferences,
)
from backend.app.services.proactive_tutor_service import (
    build_companion_brief,
    build_turn_companion_context,
)


def _make_student(nickname: str = "Aarav", lang: str = "en-IN") -> Student:
    return Student(
        id=f"std_{uuid.uuid4().hex[:10]}",
        nickname=nickname,
        education_level="school",
        grade_or_year=10,
        group_stream=None,
        preferred_language=lang,
        recovery_code_hash="hash_unused",
    )


def _auth_headers(student_id: str, csrf_token: str = "csrf_n_test") -> tuple[dict[str, str], dict[str, str]]:
    tok, _jti = create_access_token(student_id)
    return (
        {
            "Authorization": f"Bearer {tok}",
            "X-CSRF-Token": csrf_token,
        },
        {"csrf_token": csrf_token},
    )


def test_detect_proactive_opportunities_suppresses_mastered_inactivity_and_single_noise():
    now = datetime(2026, 6, 15, 10, 0, tzinfo=timezone.utc)
    kp = {
        "strong_topics": [
            {
                "topic_id": "top_mastered",
                "topic_title": "Real Numbers",
                "status": "strong",
                "evaluated_questions": 6,
                "needs_revision": False,
            }
        ],
        # Weak topic with only 1 uncertain attempt should NOT trigger pushy intervention
        "weak_topics": [
            {
                "topic_id": "top_noise_one",
                "topic_title": "Polynomials",
                "status": "weak",
                "evaluated_questions": 1,
            },
            {
                "topic_id": "top_verified_weak",
                "topic_title": "Quadratic Equations",
                "status": "weak",
                "evaluated_questions": 3,
            },
        ],
        "repeated_misconceptions": [
            {"topic_id": "top_misc", "topic_title": "Trigonometry", "occurrence_count": 3},
            {"topic_id": "top_single_misc", "topic_title": "Triangles", "occurrence_count": 1},
        ],
        "revision_due_topics": [],
        "declining_topics": [],
    }
    opps = detect_proactive_opportunities(
        student_id="std_1",
        knowledge_profile=kp,
        goal_summary=None,
        pending_activity={"quiz_id": "qz_1", "topic_id": "top_verified_weak", "topic_title": "Quadratic Equations"},
        now=now,
    )
    opp_types_topics = {(o.opportunity_type, o.topic_id) for o in opps}

    assert ("resume_quiz", "top_verified_weak") in opp_types_topics
    assert ("repeated_misconception", "top_misc") in opp_types_topics
    assert ("weak_concept", "top_verified_weak") in opp_types_topics
    # Suppressed noise & already-mastered
    assert ("weak_concept", "top_noise_one") not in opp_types_topics
    assert ("repeated_misconception", "top_single_misc") not in opp_types_topics
    assert all(o.topic_id != "top_mastered" for o in opps)
    # Priority order: unfinished quiz > repeated misconception > weak concept
    assert opps[0].opportunity_type == "resume_quiz"
    assert opps[0].priority_score > opps[1].priority_score


def test_quiet_period_wraps_midnight_and_handles_same_day():
    prefs_night = {"quiet_hours_start": 22, "quiet_hours_end": 7, "timezone_offset_minutes": 0}
    assert is_in_quiet_period(datetime(2026, 6, 15, 23, 0, tzinfo=timezone.utc), prefs_night) is True
    assert is_in_quiet_period(datetime(2026, 6, 16, 4, 30, tzinfo=timezone.utc), prefs_night) is True
    assert is_in_quiet_period(datetime(2026, 6, 16, 7, 0, tzinfo=timezone.utc), prefs_night) is False
    assert is_in_quiet_period(datetime(2026, 6, 16, 15, 0, tzinfo=timezone.utc), prefs_night) is False

    prefs_day = {"quiet_hours_start": 13, "quiet_hours_end": 15, "timezone_offset_minutes": 330}
    # 08:30 UTC == 14:00 IST -> inside 13..15
    assert is_in_quiet_period(datetime(2026, 6, 15, 8, 30, tzinfo=timezone.utc), prefs_day) is True
    # 11:00 UTC == 16:30 IST -> outside 13..15
    assert is_in_quiet_period(datetime(2026, 6, 15, 11, 0, tzinfo=timezone.utc), prefs_day) is False


@pytest.mark.asyncio
async def test_decision_engine_honors_opt_out_quiet_hours_active_turn_and_cooldown(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student()
    db_session.add(student)
    await db_session.flush()

    now = datetime(2026, 6, 15, 18, 0, tzinfo=timezone.utc)
    opps = detect_proactive_opportunities(
        student_id=student.id,
        knowledge_profile={
            "weak_topics": [
                {"topic_id": "top_math_10_quad", "topic_title": "Quadratic Equations", "status": "weak", "evaluated_questions": 4}
            ]
        },
        now=now,
    )
    assert len(opps) == 1

    # 1. Opt-out -> no_action
    dec_opt_out = await decide_proactive_intervention(
        db_session,
        student_id=student.id,
        opportunities=opps,
        preferences={"proactive_opt_in": False, "proactive_frequency": "balanced"},
        now=now,
    )
    assert dec_opt_out["decision_mode"] == "no_action"
    assert dec_opt_out["should_surface"] is False
    assert dec_opt_out["suppression_reason"] == "opted_out"

    # 2. Active turn guard -> wait (do not interrupt mid-turn)
    dec_active = await decide_proactive_intervention(
        db_session,
        student_id=student.id,
        opportunities=opps,
        preferences={"proactive_opt_in": True},
        in_active_turn=True,
        now=now,
    )
    assert dec_active["decision_mode"] == "wait"
    assert dec_active["should_surface"] is False
    assert dec_active["suppression_reason"] == "active_learning_in_progress"

    # 3. Quiet hours -> wait
    dec_quiet = await decide_proactive_intervention(
        db_session,
        student_id=student.id,
        opportunities=opps,
        preferences={"proactive_opt_in": True, "quiet_hours_start": 17, "quiet_hours_end": 20, "timezone_offset_minutes": 0},
        now=now,
    )
    assert dec_quiet["decision_mode"] == "wait"
    assert dec_quiet["in_quiet_period"] is True
    assert dec_quiet["suppression_reason"] == "quiet_period"

    # 4. Dismissed cooldown -> wait/suppress
    await LearningRuntimeService.upsert_task(
        db_session,
        student_id=student.id,
        task_type="revisit_weak_concept",
        idempotency_key="revisit_weak:top_math_10_quad",
        topic_id="top_math_10_quad",
        title="Revise Quadratic",
        title_telugu="పునశ్చరణ",
        reason="Need practice",
        reason_telugu="అభ్యాసం అవసరం",
        priority=80,
        now=now - timedelta(hours=2),
    )
    tasks = await LearningRuntimeService.list_student_tasks(db_session, student_id=student.id, now=now)
    assert len(tasks) == 1
    await LearningRuntimeService.dismiss_task(
        db_session,
        student_id=student.id,
        task_id=tasks[0].id,
        now=now - timedelta(hours=1),
    )
    dec_cooldown = await decide_proactive_intervention(
        db_session,
        student_id=student.id,
        opportunities=opps,
        preferences={"proactive_opt_in": True, "proactive_frequency": "balanced"},
        now=now,
    )
    assert dec_cooldown["decision_mode"] == "wait"
    assert dec_cooldown["should_surface"] is False
    assert dec_cooldown["suppression_reason"] == "cooldown_respected"

    # 5. No verified opportunities -> no_action
    dec_empty = await decide_proactive_intervention(
        db_session,
        student_id=student.id,
        opportunities=[],
        preferences={"proactive_opt_in": True},
        now=now,
    )
    assert dec_empty["decision_mode"] == "no_action"
    assert dec_empty["suppression_reason"] == "no_verified_opportunity"


@pytest.mark.asyncio
async def test_proactive_feedback_adapts_priority_and_records_privacy_safe_telemetry(db_session: AsyncSession):
    student = _make_student("Meera", "en-IN")
    db_session.add(student)
    await db_session.flush()

    now = datetime(2026, 6, 15, 10, 0, tzinfo=timezone.utc)
    # Repeated dismissals of spaced_revision lower its future priority deterministically
    await record_proactive_interaction_feedback(
        db_session, student_id=student.id, action="dismissed", opportunity_type="retention_revision", now=now
    )
    await record_proactive_interaction_feedback(
        db_session, student_id=student.id, action="dismissed", opportunity_type="retention_revision", now=now
    )
    await record_proactive_interaction_feedback(
        db_session, student_id=student.id, action="accepted", opportunity_type="weak_concept", now=now
    )
    fb = await get_proactive_feedback_summary(db_session, student_id=student.id)
    assert fb["total_dismissed"] == 2
    assert fb["total_accepted"] == 1

    opps = detect_proactive_opportunities(
        student_id=student.id,
        knowledge_profile={
            "revision_due_topics": [
                {"topic_id": "t_rev", "topic_title": "Trigonometry", "needs_revision": True}
            ],
            "weak_topics": [
                {"topic_id": "t_weak", "topic_title": "Quadratic Equations", "status": "weak", "evaluated_questions": 3}
            ],
        },
        feedback_summary=fb,
        now=now,
    )
    rev_opp = next(o for o in opps if o.opportunity_type == "retention_revision")
    assert rev_opp.priority_score < 77.0  # Reduced by repeated dismissals

    sink = LocalOperationalTelemetrySink()
    dec = await decide_proactive_intervention(
        db_session,
        student_id=student.id,
        opportunities=opps,
        preferences={"proactive_opt_in": True},
        now=now,
    )
    record_proactive_decision_telemetry(sink, student_id=student.id, decision=dec, correlation_id="corr_n_1")
    events = sink.get_recent_events()
    assert len(events) >= 1
    serialized = str(events)
    assert student.nickname not in serialized
    assert student.id not in serialized


@pytest.mark.asyncio
async def test_preferences_api_validation_partial_merge_and_cross_student_isolation(tmp_path):
    db_file = tmp_path / "phase_n_prefs_api.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    SessionFactory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    async with SessionFactory() as s:
        await seed_curriculum(s)
        await s.commit()

    async def override_get_db():
        async with SessionFactory() as sess:
            yield sess

    prev_overrides = dict(app.dependency_overrides)
    app.dependency_overrides[get_db] = override_get_db

    try:
        async with (
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client_a,
            AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client_b,
        ):
            # Register Student A & Student B in independent client cookie jars
            reg_a = await client_a.post(
                "/api/v1/auth/register",
                json={
                    "nickname": "StudentA",
                    "education_level": "school",
                    "grade_or_year": 10,
                    "preferred_language": "en-IN",
                },
            )
            assert reg_a.status_code in (200, 201)
            tok_a = reg_a.json()["access_token"]
            csrf_a = reg_a.json()["csrf_token"]
            id_a = reg_a.json()["student_id"]
            headers_a = {"Authorization": f"Bearer {tok_a}", "X-CSRF-Token": csrf_a}

            reg_b = await client_b.post(
                "/api/v1/auth/register",
                json={
                    "nickname": "StudentB",
                    "education_level": "school",
                    "grade_or_year": 10,
                    "preferred_language": "te-IN",
                },
            )
            assert reg_b.status_code in (200, 201)
            tok_b = reg_b.json()["access_token"]
            csrf_b = reg_b.json()["csrf_token"]
            headers_b = {"Authorization": f"Bearer {tok_b}", "X-CSRF-Token": csrf_b}

            # Seed verified weak topic + task for StudentA only
            async with SessionFactory() as s:
                s.add(
                    LearningProgress(
                        student_id=id_a,
                        topic_id="top_math_10_quad",
                        mastery_score=0.3,
                        practice_count=4,
                        needs_revision=1,
                    )
                )
                await LearningRuntimeService.upsert_task(
                    s,
                    student_id=id_a,
                    task_type="revisit_weak_concept",
                    idempotency_key="revisit_weak:top_math_10_quad",
                    topic_id="top_math_10_quad",
                    title="Practice Quadratic",
                    title_telugu="పునశ్చరణ",
                    reason="Weak topic",
                    reason_telugu="బలహీన అంశం",
                    priority=85,
                )
                await s.commit()

            # 1. Default GET preferences
            r_get = await client_a.get("/api/v1/tutor/preferences", headers=headers_a)
            assert r_get.status_code == 200
            assert r_get.json()["proactive_opt_in"] is True
            assert r_get.json()["proactive_frequency"] == "balanced"

            # 2. Validation error on partial quiet hours (start without end)
            r_bad = await client_a.put(
                "/api/v1/tutor/preferences",
                headers=headers_a,
                json={"quiet_hours_start": 21},
            )
            assert r_bad.status_code == 422

            # 3. Update A preferences to voice-first + low frequency + opt-out
            r_put = await client_a.put(
                "/api/v1/tutor/preferences",
                headers=headers_a,
                json={
                    "proactive_opt_in": False,
                    "proactive_frequency": "low",
                    "preferred_interaction_mode": "voice",
                    "quiet_hours_start": 22,
                    "quiet_hours_end": 7,
                    "revision_cadence_days": 5,
                },
            )
            assert r_put.status_code == 200
            p_a = r_put.json()
            assert p_a["proactive_opt_in"] is False
            assert p_a["proactive_frequency"] == "low"
            assert p_a["preferred_interaction_mode"] == "voice"
            assert p_a["quiet_hours_start"] == 22
            assert p_a["quiet_hours_end"] == 7
            assert p_a["revision_cadence_days"] == 5

            # 4. Partial update preserves previous fields
            r_patch = await client_a.put(
                "/api/v1/tutor/preferences",
                headers=headers_a,
                json={"proactive_opt_in": True, "quiet_hours_start": None, "quiet_hours_end": None},
            )
            assert r_patch.status_code == 200
            assert r_patch.json()["preferred_interaction_mode"] == "voice"
            assert r_patch.json()["proactive_frequency"] == "low"
            assert r_patch.json()["quiet_hours_start"] is None

            # 5. Student B remains completely isolated with default preferences & zero tasks from A
            r_b = await client_b.get("/api/v1/tutor/preferences", headers=headers_b)
            assert r_b.status_code == 200
            assert r_b.json()["preferred_interaction_mode"] == "mixed"
            assert r_b.json()["proactive_frequency"] == "balanced"

            # 6. Student B companion brief never sees A's tasks or topics
            r_brief_b = await client_b.get("/api/v1/tutor/companion-brief", headers=headers_b)
            assert r_brief_b.status_code == 200
            assert r_brief_b.json()["proactive_tasks"] == []

            # 7. Student A companion brief surfaces at most 1 task due to 'low' frequency and voice tone
            r_brief_a = await client_a.get("/api/v1/tutor/companion-brief", headers=headers_a)
            assert r_brief_a.status_code == 200
            b_a = r_brief_a.json()
            assert b_a["proactive_decision"]["decision_mode"] == "suggest"
            assert len(b_a["proactive_tasks"]) <= 1
            assert "mic" in b_a["greeting"].lower()

            # 8. Cross-student task isolation: Student B cannot snooze A's task
            task_id_a = b_a["proactive_tasks"][0]["task_id"]
            r_cross = await client_b.post(
                f"/api/v1/tutor/tasks/{task_id_a}/snooze",
                headers=headers_b,
                json={"minutes": 1440},
            )
            assert r_cross.status_code == 404

            # 9. Student A snoozes task -> proactive_decision suppresses duplicate surfacing & logs deferred
            r_snooze = await client_a.post(
                f"/api/v1/tutor/tasks/{task_id_a}/snooze",
                headers=headers_a,
                json={"minutes": 1440},
            )
            assert r_snooze.status_code == 200
            r_brief_after_snooze = await client_a.get("/api/v1/tutor/companion-brief", headers=headers_a)
            assert r_brief_after_snooze.status_code == 200
            assert r_brief_after_snooze.json()["proactive_tasks"] == []
            assert r_brief_after_snooze.json()["proactive_decision"]["should_surface"] is False
    finally:
        app.dependency_overrides = prev_overrides
        await engine.dispose()


@pytest.mark.asyncio
async def test_runtime_worker_respects_persisted_quiet_hours_and_opt_out(tmp_path):
    db_file = tmp_path / "phase_n_worker_quiet.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    SessionFactory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    now = datetime(2026, 6, 15, 23, 0, tzinfo=timezone.utc)
    async with SessionFactory() as s:
        await seed_curriculum(s)
        stu = _make_student("Kiran", "en-IN")
        s.add(stu)
        await s.flush()
        await update_student_proactive_preferences(
            s,
            student_id=stu.id,
            updates={"quiet_hours_start": 22, "quiet_hours_end": 7, "timezone_offset_minutes": 0},
            now=now,
        )
        await LearningRuntimeService.upsert_task(
            s,
            student_id=stu.id,
            task_type="revision_due",
            idempotency_key="rev_due:top_math_10_quad",
            topic_id="top_math_10_quad",
            title="Revision",
            title_telugu="పునశ్చరణ",
            reason="Due",
            reason_telugu="సమయం",
            priority=80,
            scheduled_for=now - timedelta(minutes=5),
            now=now,
        )
        await s.commit()

    called = {"count": 0}

    async def fake_exec(_sess, _task):
        called["count"] += 1

    try:
        res = await LearningRuntimeWorker.process_due_tasks_cycle(
            SessionFactory,
            owner_id="worker_n_1",
            max_tasks=5,
            task_executor=fake_exec,
            now=now,
        )
        assert res["skipped_quiet_hours"] == 1
        assert called["count"] == 0
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_orchestrator_hydrates_proactive_context_with_zero_extra_llm_calls(db_session: AsyncSession):
    await seed_curriculum(db_session)
    stu = _make_student("Sita", "te-IN")
    db_session.add(stu)
    await db_session.flush()

    now = datetime(2026, 6, 15, 23, 0, tzinfo=timezone.utc)
    await update_student_proactive_preferences(
        db_session,
        student_id=stu.id,
        updates={
            "preferred_interaction_mode": "voice",
            "quiet_hours_start": 22,
            "quiet_hours_end": 7,
            "timezone_offset_minutes": 0,
        },
        now=now,
    )
    ctx = await build_compact_turn_proactive_context(
        db_session,
        student_id=stu.id,
        fallback_language="te-IN",
        now=now,
    )
    assert ctx["preferred_interaction_mode"] == "voice"
    assert ctx["in_quiet_period"] is True

    orch = MasterOrchestrator(llm_service=None, db_session=db_session)
    state = {
        "student_id": stu.id,
        "user_message": "Explain Quadratic Equations",
        "student_context": {"education_level": "school", "grade_or_year": 10, "preferred_language": "te-IN"},
        "hop_count": 0,
        "loop_count": 0,
        "maximum_loop_count": 3,
        "llm_call_count": 0,
        "max_llm_budget": 1,
    }
    out = await orch.execute(state)
    assert out["llm_call_count"] == 0  # Zero LLM calls by orchestrator/proactive layer
    assert isinstance(out.get("proactive_context"), dict)
    assert out["proactive_context"]["preferred_interaction_mode"] == "voice"

    formatted = format_personal_teacher_context(out, "teaching_agent")
    assert "spoken listening" in formatted or "Quiet boundary" in formatted

    # Turn companion context suppresses unsolicited followup during opt-out / quiet period on explanations
    turn_ctx = build_turn_companion_context(
        {
            "workflow": WorkflowType.DIRECT_TEACHING.value,
            "active_topic_id": "top_math_10_quad",
            "active_topic_name": "Quadratic Equations",
            "proactive_context": ctx,
        },
        language="en-IN",
    )
    assert turn_ctx["proactive_followup"] is None
    assert turn_ctx["suggested_actions"] == []


@pytest.mark.asyncio
async def test_concurrent_preference_updates_are_race_safe(tmp_path):
    db_file = tmp_path / "phase_n_concurrent_prefs.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    SessionFactory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    async with SessionFactory() as s:
        stu = _make_student("ConcurrentLearner", "en-IN")
        s.add(stu)
        await s.commit()
        stu_id = stu.id

    async def _worker(idx: int):
        async with SessionFactory() as sess:
            res = await update_student_proactive_preferences(
                sess,
                student_id=stu_id,
                updates={"proactive_frequency": "low" if idx % 2 == 0 else "high"},
            )
            await sess.commit()
            return res

    try:
        results = await asyncio.gather(*[_worker(i) for i in range(4)])
        assert len(results) == 4
        assert all(r["proactive_frequency"] in ("low", "high") for r in results)
    finally:
        await engine.dispose()
