"""
Phase F Regression Tests — Continuous Autonomous Learning Runtime.

Covers:
1. Event creation & duplicate idempotency
2. Idempotent task creation & lifecycle transitions (pending, scheduled, active, completed, dismissed, expired, failed)
3. Scheduled task execution & verified completion gating (no fabricated completions, 0 LLM calls)
4. Crash/restart recovery of stale active claims
5. Concurrent atomic task claiming across independent sessions
6. Transient error retry backoff & dead-letter failed status with error redaction
7. Expiration cleanup & student timezone quiet hours
8. Student isolation & authorization across /api/v1/tutor/tasks endpoints
9. Goal/milestone + misconception + revision + unfinished quiz event wiring
10. Agent routing & bounded relevant memory continuity
11. Lease-coordinated scheduler single-cycle execution (`proactive_learning_reminders`)
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.agents.orchestrator import MasterOrchestrator
from backend.app.db.migrations import check_migration_status, run_migrations
from backend.app.db.migrations.schema_audit import verify_schema_parity
from backend.app.db.models.conversation import ConversationSession
from backend.app.db.models.learning_runtime import LearningEvent, LearningTask
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.services.autonomous_goal_service import (
    AutonomousGoalService,
    retrieve_relevant_student_memory,
)
from backend.app.services.job_coordinator import LocalBackgroundJobCoordinator
from backend.app.services.learning_runtime_scheduler import (
    LearningRuntimeSchedulerConfig,
    run_learning_runtime_cycle_once,
)
from backend.app.services.learning_runtime_service import (
    LearningRuntimeService,
    LearningRuntimeWorker,
)
from backend.app.services.observability import LocalOperationalTelemetrySink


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


@pytest.mark.asyncio
async def test_event_idempotency_and_task_deduplication(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student()
    db_session.add(student)
    await db_session.flush()

    now = datetime.now(timezone.utc)
    r1 = await LearningRuntimeService.emit_and_process_event(
        db_session,
        student_id=student.id,
        event_type="misconception_detected",
        idempotency_key="misc_evt_1",
        topic_id="top_math_10_quad",
        payload={"occurrence_count": 2, "topic_title": "Quadratic Equations"},
        now=now,
    )
    assert r1["duplicate"] is False
    assert len(r1["tasks_touched"]) == 1

    # Duplicate event key -> ignored safely without creating a second task
    r2 = await LearningRuntimeService.emit_and_process_event(
        db_session,
        student_id=student.id,
        event_type="misconception_detected",
        idempotency_key="misc_evt_1",
        topic_id="top_math_10_quad",
        payload={"occurrence_count": 2},
        now=now,
    )
    assert r2["duplicate"] is True
    assert r2["tasks_touched"] == []

    # Different event key on SAME topic/need updates existing open task instead of duplicating
    r3 = await LearningRuntimeService.emit_and_process_event(
        db_session,
        student_id=student.id,
        event_type="misconception_detected",
        idempotency_key="misc_evt_2",
        topic_id="top_math_10_quad",
        payload={"occurrence_count": 3, "topic_title": "Quadratic Equations"},
        now=now + timedelta(minutes=5),
    )
    assert r3["duplicate"] is False
    all_tasks = (
        await db_session.execute(select(LearningTask).where(LearningTask.student_id == student.id))
    ).scalars().all()
    assert len(all_tasks) == 1
    assert all_tasks[0].task_type == "practice_misconception"
    assert all_tasks[0].recommended_agent == "teaching_agent"


@pytest.mark.asyncio
async def test_lifecycle_transitions_snooze_dismiss_expire_and_verified_completion(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student(lang="te-IN")
    db_session.add(student)
    await db_session.flush()

    now = datetime.now(timezone.utc)
    t_rev = await LearningRuntimeService.upsert_task(
        db_session,
        student_id=student.id,
        task_type="revision_due",
        idempotency_key="rev:top_math_10_quad",
        topic_id="top_math_10_quad",
        title="Revision due: Quadratic Equations",
        title_telugu="పునశ్చరణ సమయం: వర్గ సమీకరణాలు",
        reason="Spaced review due.",
        now=now,
    )
    assert t_rev.status == "scheduled"

    # Snooze moves scheduled_for forward and hides from immediate open due list
    snoozed = await LearningRuntimeService.snooze_task(
        db_session, student_id=student.id, task_id=t_rev.id, snooze_minutes=60, now=now
    )
    assert snoozed is not None and snoozed.status == "scheduled"
    due_now = await LearningRuntimeService.list_student_tasks(
        db_session, student_id=student.id, include_closed=False, now=now
    )
    assert due_now == []

    # Visible once snooze window elapses
    due_later = await LearningRuntimeService.list_student_tasks(
        db_session, student_id=student.id, include_closed=False, now=now + timedelta(minutes=65)
    )
    assert [t.id for t in due_later] == [t_rev.id]

    # Single lucky answer does NOT verify mastery -> revision task stays open on quiz_evaluated
    await LearningRuntimeService.emit_and_process_event(
        db_session,
        student_id=student.id,
        event_type="quiz_evaluated",
        idempotency_key="q_lucky",
        topic_id="top_math_10_quad",
        payload={"is_correct": True, "score": 1.0},
        now=now + timedelta(minutes=66),
    )
    await db_session.refresh(t_rev)
    assert t_rev.status == "scheduled"

    # Dismiss transitions cleanly to dismissed
    dismissed = await LearningRuntimeService.dismiss_task(
        db_session, student_id=student.id, task_id=t_rev.id, now=now + timedelta(minutes=70)
    )
    assert dismissed is not None and dismissed.status == "dismissed"

    # Expired task cleanup marks past expires_at tasks expired
    t_old = await LearningRuntimeService.upsert_task(
        db_session,
        student_id=student.id,
        task_type="revisit_weak_concept",
        idempotency_key="weak:old",
        topic_id="top_math_10_quad",
        title="Old review",
        reason="Old",
        expires_at=now - timedelta(hours=1),
        now=now - timedelta(days=5),
    )
    exp_count = await LearningRuntimeService.expire_stale_tasks(db_session, student_id=student.id, now=now)
    assert exp_count >= 1
    await db_session.refresh(t_old)
    assert t_old.status == "expired"


@pytest.mark.asyncio
async def test_concurrent_claiming_restart_recovery_retry_backoff_and_quiet_hours(tmp_path):
    db_file = tmp_path / "runtime_conc.db"
    eng = create_async_engine(
        f"sqlite+aiosqlite:///{db_file}",
        poolclass=NullPool,
        connect_args={"check_same_thread": False},
    )
    await run_migrations(target_engine=eng)
    session_maker = async_sessionmaker(eng, class_=AsyncSession, expire_on_commit=False)

    now = datetime.now(timezone.utc)
    async with session_maker() as s:
        await seed_curriculum(s)
        async with s.begin():
            student = _make_student(nickname="Diya")
            s.add(student)
            await s.flush()
            student_id = student.id
            # Create one due task requiring attention (unfinished quiz)
            sess = ConversationSession(
                id="sess_f_conc",
                student_id=student_id,
                active_subject="Mathematics",
                active_topic="Quadratic Equations",
            )
            qz = Quiz(
                id="qz_f_open",
                session_id=sess.id,
                student_id=student_id,
                topic_id="top_math_10_quad",
                difficulty="easy",
                score_percentage=0.0,
                status="in_progress",
            )
            s.add_all([sess, qz])
            await s.flush()
            t = await LearningRuntimeService.upsert_task(
                s,
                student_id=student_id,
                task_type="resume_quiz",
                idempotency_key="resume_quiz:top_math_10_quad",
                topic_id="top_math_10_quad",
                title="Continue unfinished quiz: Quadratic Equations",
                reason="Pending question.",
                priority=90,
                now=now - timedelta(minutes=1),
            )
            task_id = t.id

    # 1. Two concurrent workers race to claim the same task -> strictly 1 winner
    async def _claim(owner: str):
        async with session_maker() as ws:
            res = await LearningRuntimeService.claim_next_due_task(ws, owner_id=owner, now=now)
            await ws.commit()
            return res

    w1, w2 = await asyncio.gather(_claim("worker-A"), _claim("worker-B"))
    winners = [w for w in (w1, w2) if w is not None]
    assert len(winners) == 1
    assert winners[0].id == task_id

    # 2. Simulate server crash leaving `active` claim stale past timeout -> restart recovery reclaims it
    telemetry = LocalOperationalTelemetrySink()
    calls = 0

    async def _flaky_executor(_sess: AsyncSession, _task: LearningTask) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("Transient outage token=secret_abc_123")

    # Cycle 1 at +10m recovers stale claim and runs flaky_executor (attempt 1 -> scheduled retry)
    m1 = await LearningRuntimeWorker.process_due_tasks_cycle(
        session_maker,
        owner_id="worker-recovery",
        claim_timeout_seconds=120,
        task_executor=_flaky_executor,
        telemetry_sink=telemetry,
        now=now + timedelta(minutes=10),
    )
    assert m1["recovered"] == 1
    assert m1["claimed"] == 1
    assert m1["retried"] == 1
    assert m1["agent_calls"] == 0  # exception aborted executor count cleanly

    async with session_maker() as check_s:
        row = await check_s.get(LearningTask, task_id)
        assert row is not None
        assert row.status == "scheduled"
        assert row.attempt_count == 1
        assert row.last_error is not None and "secret_abc_123" not in row.last_error

    # Retry until dead-letter failure after max_attempts
    m2 = await LearningRuntimeWorker.process_due_tasks_cycle(
        session_maker,
        owner_id="worker-retry-2",
        task_executor=_flaky_executor,
        now=now + timedelta(minutes=30),
    )
    # _flaky_executor succeeds on 2nd call -> task stays scheduled with cooldown (not falsely completed!)
    assert m2["rescheduled"] == 1
    assert m2["completed"] == 0

    # 3. Quiet-hours respect: student with quiet hour covering 10:00 UTC skips execution without failing
    async with session_maker() as qs:
        async with qs.begin():
            qt = await LearningRuntimeService.upsert_task(
                qs,
                student_id=student_id,
                task_type="revision_due",
                idempotency_key="rev_quiet_test",
                topic_id="top_math_10_quad",
                title="Revision due",
                reason="Check quiet window",
                metadata={"timezone_offset_minutes": 0, "quiet_hour_start": 0, "quiet_hour_end": 23},
                scheduled_for=now - timedelta(hours=2),
                now=now - timedelta(hours=2),
            )
            qt_id = qt.id

    m3 = await LearningRuntimeWorker.process_due_tasks_cycle(
        session_maker,
        owner_id="worker-quiet",
        now=now + timedelta(minutes=31),
    )
    assert m3["skipped_quiet_hours"] >= 1
    async with session_maker() as qs_check:
        qt_after = await qs_check.get(LearningTask, qt_id)
        assert qt_after is not None and qt_after.status == "scheduled"

    # 4. Dead-letter failure check when task exhausts max_attempts
    async with session_maker() as fs:
        async with fs.begin():
            ft = await LearningRuntimeService.upsert_task(
                fs,
                student_id=student_id,
                task_type="revisit_weak_concept",
                idempotency_key="weak_dead_letter",
                topic_id="top_math_10_quad",
                title="Revisit Quadratic Equations",
                reason="Check retry cap",
                now=now - timedelta(hours=3),
            )
            ft.attempt_count = 2
            ft.max_attempts = 3
            ft_id = ft.id

    async def _always_fail(_sess: AsyncSession, _task: LearningTask) -> None:
        raise RuntimeError("Persistent upstream error")

    m_fail = await LearningRuntimeWorker.process_due_tasks_cycle(
        session_maker,
        owner_id="worker-dead-letter",
        task_executor=_always_fail,
        now=now + timedelta(minutes=35),
    )
    assert m_fail["failed"] >= 1
    async with session_maker() as fs_check:
        ft_after = await fs_check.get(LearningTask, ft_id)
        assert ft_after is not None and ft_after.status == "failed"

    # 5. Singleton scheduler wrapper respects BackgroundJobCoordinator lease
    coord = LocalBackgroundJobCoordinator()
    res_cycle = await run_learning_runtime_cycle_once(
        config=LearningRuntimeSchedulerConfig(enabled=True, interval_seconds=60.0, batch_size=5),
        job_coordinator=coord,
        session_maker=session_maker,
        telemetry_sink=telemetry,
    )
    assert res_cycle is not None

    await eng.dispose()


@pytest.mark.asyncio
async def test_goal_consent_worker_guard_and_verified_milestone_closes_task(db_session: AsyncSession):
    await seed_curriculum(db_session)
    student = _make_student(nickname="Neha")
    db_session.add(student)
    await db_session.flush()

    now = datetime.now(timezone.utc)
    # 1. Proposed goal awaiting confirmation creates consent-gated `continue_goal` task (`requires_consent=1`)
    goal_res = await AutonomousGoalService.propose_or_create_goal(
        db_session,
        student,
        title="Master Class 10 Algebra",
        target_days=5,
        explicit_topic_id="top_math_10_quad",
        auto_confirm=False,
        now=now,
    )
    plan = goal_res["plan"]
    ev_prop = await LearningRuntimeService.emit_and_process_event(
        db_session,
        student_id=student.id,
        event_type="goal_created",
        idempotency_key=f"goal_created:{plan.id}",
        plan_id=plan.id,
        topic_id="top_math_10_quad",
        payload={"goal_title": plan.title, "awaiting_confirmation": True},
        now=now,
    )
    assert len(ev_prop["tasks_touched"]) == 1

    # Background claim MUST NOT claim consent-gated task
    claimed = await LearningRuntimeService.claim_next_due_task(db_session, owner_id="bg-worker", now=now)
    assert claimed is None

    # 2. Confirm goal -> `continue_goal` closed and `complete_milestone` scheduled
    await AutonomousGoalService.confirm_goal(db_session, student_id=student.id, plan_id=plan.id)
    await LearningRuntimeService.emit_and_process_event(
        db_session,
        student_id=student.id,
        event_type="goal_confirmed",
        idempotency_key=f"goal_confirmed:{plan.id}",
        plan_id=plan.id,
        topic_id="top_math_10_quad",
        payload={"goal_title": plan.title, "awaiting_confirmation": False},
        now=now + timedelta(minutes=1),
    )
    open_tasks = await LearningRuntimeService.list_student_tasks(db_session, student_id=student.id)
    assert any(t.task_type == "complete_milestone" for t in open_tasks)
    assert not any(t.task_type == "continue_goal" for t in open_tasks)

    # 3. Verify agent routing + bounded memory integration
    route = MasterOrchestrator.decide_autonomous_task_agent_action("revision_due")
    assert route["agent"] == "quiz_agent"
    mem = retrieve_relevant_student_memory(
        pending_tasks=[{"task_id": f"tsk_{i}", "task_type": "revision_due"} for i in range(6)],
        last_meaningful_activity={"topic_id": "top_math_10_quad"},
    )
    assert len(mem["pending_tasks"]) == 3
    assert mem["last_meaningful_activity"]["topic_id"] == "top_math_10_quad"

    # 4. Seed 3 strong verified evaluations -> reconcile milestone -> milestone_completed closes task
    sess = ConversationSession(
        id="sess_ms_close",
        student_id=student.id,
        active_subject="Mathematics",
        active_topic="Quadratic Equations",
    )
    qz = Quiz(
        id="qz_ms_close",
        session_id=sess.id,
        student_id=student.id,
        topic_id="top_math_10_quad",
        difficulty="medium",
        score_percentage=95.0,
        status="completed",
    )
    db_session.add_all([sess, qz])
    for i in range(3):
        qq = QuizQuestion(
            id=f"qq_mc_{i}",
            quiz_id=qz.id,
            student_id=student.id,
            question_text=f"Q{i}",
            expected_answer="5",
            hint="Solve",
            difficulty="medium",
        )
        ans = StudentAnswer(id=f"ans_mc_{i}", quiz_id=qz.id, question_id=qq.id, student_id=student.id, transcript="5")
        ev = EvaluationResult(id=f"ev_mc_{i}", answer_id=ans.id, student_id=student.id, is_correct=1, score=0.95, feedback_text="Ok")
        db_session.add_all([qq, ans, ev])
    db_session.add(
        LearningProgress(
            id="lp_mc_1",
            student_id=student.id,
            topic_id="top_math_10_quad",
            mastery_score=0.94,
            practice_count=3,
        )
    )
    await db_session.flush()

    rec = await AutonomousGoalService.reconcile_milestone_progress(
        db_session, student_id=student.id, evaluated_topic_id="top_math_10_quad", now=now + timedelta(minutes=2)
    )
    assert len(rec["updated_milestones"]) == 1
    await LearningRuntimeService.emit_and_process_event(
        db_session,
        student_id=student.id,
        event_type="milestone_completed",
        idempotency_key="ms_done_evt",
        topic_id="top_math_10_quad",
        plan_id=plan.id,
        now=now + timedelta(minutes=2),
    )
    after_tasks = await LearningRuntimeService.list_student_tasks(db_session, student_id=student.id)
    assert not any(t.task_type == "complete_milestone" for t in after_tasks)


@pytest.mark.asyncio
async def test_tasks_api_routes_enforce_student_isolation_and_bilingual_controls(client, db_session: AsyncSession):
    await seed_curriculum(db_session)

    reg_a = await client.post(
        "/api/v1/auth/register",
        json={"nickname": "Priya", "education_level": "school", "grade_or_year": 10, "preferred_language": "te-IN"},
    )
    assert reg_a.status_code == 201
    tok_a = reg_a.json()["access_token"]
    csrf_a = reg_a.json()["csrf_token"]
    std_a_id = reg_a.json()["student_id"]

    await LearningRuntimeService.emit_and_process_event(
        db_session,
        student_id=std_a_id,
        event_type="revision_due",
        idempotency_key="api_rev_1",
        topic_id="top_math_10_quad",
        payload={"topic_title": "Quadratic Equations"},
    )
    await db_session.commit()

    # Student A sees Telugu localized task in /tasks & /companion-brief
    t_res_a = await client.get("/api/v1/tutor/tasks", headers={"Authorization": f"Bearer {tok_a}"})
    assert t_res_a.status_code == 200
    tasks_a = t_res_a.json()["tasks"]
    assert len(tasks_a) >= 1
    tid = tasks_a[0]["task_id"]
    assert "పునశ్చరణ" in tasks_a[0]["title_te"]

    brief_a = await client.get("/api/v1/tutor/companion-brief", headers={"Authorization": f"Bearer {tok_a}"})
    assert brief_a.status_code == 200
    assert len(brief_a.json()["proactive_tasks"]) >= 1

    # Start task returns prompt & topic context
    start_a = await client.post(
        f"/api/v1/tutor/tasks/{tid}/start",
        headers={"Authorization": f"Bearer {tok_a}", "X-CSRF-Token": csrf_a},
    )
    assert start_a.status_code == 200
    assert start_a.json()["task"]["status"] == "active"
    assert start_a.json()["suggested_prompt"]

    # Register Student B and confirm strict cross-student isolation (404 on start/snooze/dismiss)
    reg_b = await client.post(
        "/api/v1/auth/register",
        json={"nickname": "Arjun", "education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
    )
    tok_b = reg_b.json()["access_token"]
    csrf_b = reg_b.json()["csrf_token"]

    t_res_b = await client.get("/api/v1/tutor/tasks", headers={"Authorization": f"Bearer {tok_b}"})
    assert t_res_b.status_code == 200
    assert not any(t["task_id"] == tid for t in t_res_b.json()["tasks"])

    for action in ("start", "dismiss"):
        bad = await client.post(
            f"/api/v1/tutor/tasks/{tid}/{action}",
            headers={"Authorization": f"Bearer {tok_b}", "X-CSRF-Token": csrf_b},
        )
        assert bad.status_code == 404

    bad_sn = await client.post(
        f"/api/v1/tutor/tasks/{tid}/snooze",
        headers={"Authorization": f"Bearer {tok_b}", "X-CSRF-Token": csrf_b},
        json={"minutes": 60},
    )
    assert bad_sn.status_code == 404

    # Re-login Student A and snooze/dismiss cleanly
    login_a = await client.post(
        "/api/v1/auth/login",
        json={"student_id": std_a_id, "recovery_code": reg_a.json()["recovery_code"]},
    )
    tok_a2 = login_a.json()["access_token"]
    csrf_a2 = login_a.json()["csrf_token"]

    sn_a = await client.post(
        f"/api/v1/tutor/tasks/{tid}/snooze",
        headers={"Authorization": f"Bearer {tok_a2}", "X-CSRF-Token": csrf_a2},
        json={"minutes": 30},
    )
    assert sn_a.status_code == 200
    assert sn_a.json()["status"] == "snoozed"

    dis_a = await client.post(
        f"/api/v1/tutor/tasks/{tid}/dismiss",
        headers={"Authorization": f"Bearer {tok_a2}", "X-CSRF-Token": csrf_a2},
    )
    assert dis_a.status_code == 200
    assert dis_a.json()["status"] == "dismissed"


@pytest.mark.asyncio
async def test_migration_0003_schema_parity(tmp_path):
    db_file = tmp_path / "mig_0003.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_file}", connect_args={"check_same_thread": False})
    ran = await run_migrations(target_engine=eng)
    assert ran[:3] == [
        "0001_initial_schema",
        "0002_portable_indexes_and_triggers",
        "0003_autonomous_learning_runtime",
    ]
    applied, pending = await check_migration_status(target_engine=eng)
    assert pending == []
    assert "0003_autonomous_learning_runtime" in applied
    async with eng.connect() as conn:
        await conn.run_sync(verify_schema_parity)
    await eng.dispose()
