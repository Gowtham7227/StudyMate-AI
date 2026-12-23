"""
Phase F — Event-Driven Continuous Autonomous Learning Runtime Service.

Provides:
1. Database-backed idempotent event ingestion (`emit_and_process_event`)
2. Deterministic task scheduling, deduplication, and verified-evidence completion
3. Student-scoped task controls (list, start/resume, snooze, dismiss)
4. Concurrency-safe task claiming, crash/restart recovery, retries, expiration,
   and bounded background execution with privacy-safe telemetry
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy import and_, desc, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.curriculum import Topic
from backend.app.db.models.learning_runtime import (
    LearningEvent,
    LearningTask,
    VALID_LEARNING_EVENT_TYPES,
    VALID_LEARNING_TASK_TYPES,
)
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import Quiz
from backend.app.db.models.student import Student
from backend.app.db.models.study_plan import StudyMilestone, StudyPlan
from backend.app.db.session import get_session_dialect_name
from backend.app.services.autonomous_goal_service import AutonomousGoalService
from backend.app.services.knowledge_profile_service import KnowledgeProfileService
from backend.app.services.observability import redact_sensitive_text

DEFAULT_TASK_EXPIRY_DAYS = 14
DEFAULT_SNOOZE_MINUTES = 60
DEFAULT_CLAIM_TIMEOUT_SECONDS = 300
DEFAULT_WORKER_REVALIDATION_COOLDOWN_MINUTES = 240
DISMISSED_COOLDOWN_HOURS = 12


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _safe_json_dumps(payload: Optional[Dict[str, Any]]) -> Optional[str]:
    if not payload:
        return None
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)[:2000]


def _safe_json_loads(raw: Optional[str]) -> Dict[str, Any]:
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _build_bilingual_task_copy(
    *,
    task_type: str,
    topic_title: Optional[str] = None,
    goal_title: Optional[str] = None,
    misconception_count: int = 0,
) -> Dict[str, str]:
    t_label = topic_title or "this topic"
    g_label = goal_title or "your learning goal"
    if task_type == "revision_due":
        return {
            "title": f"Revision due: {t_label}",
            "title_telugu": f"పునశ్చరణ సమయం: {t_label}",
            "reason": f"Your spaced repetition review for {t_label} is due.",
            "reason_telugu": f"{t_label} కోసం పునశ్చరణ సమయం వచ్చింది.",
        }
    if task_type == "resume_quiz":
        return {
            "title": f"Continue unfinished quiz: {t_label}",
            "title_telugu": f"అసంపూర్ణ క్విజ్ కొనసాగించండి: {t_label}",
            "reason": f"You have an active quiz question waiting in {t_label}.",
            "reason_telugu": f"{t_label} లో మీ అసంపూర్ణ క్విజ్ ప్రశ్న సిద్ధంగా ఉంది.",
        }
    if task_type == "practice_misconception":
        return {
            "title": f"Clarify tricky concept: {t_label}",
            "title_telugu": f"క్లిష్ట భావనను స్పష్టంగా నేర్చుకోండి: {t_label}",
            "reason": (
                f"Repeated mistake pattern ({misconception_count}x) noticed in {t_label}; let's approach it a fresh way."
                if misconception_count >= 2
                else f"Let's strengthen a tricky concept in {t_label} step by step."
            ),
            "reason_telugu": f"{t_label} లో కీలక భావనను కొత్త విధానంలో సులభంగా అభ్యసిద్దాం.",
        }
    if task_type == "revisit_weak_concept":
        return {
            "title": f"Revisit concept: {t_label}",
            "title_telugu": f"భావనను మళ్లీ అభ్యాసం చేయండి: {t_label}",
            "reason": f"Targeted practice in {t_label} will reinforce core understanding.",
            "reason_telugu": f"{t_label} పై స్వల్ప అభ్యాసం మీ పట్టును బలపరుస్తుంది.",
        }
    if task_type == "complete_milestone":
        return {
            "title": f"Next milestone: {t_label}",
            "title_telugu": f"తదుపరి మైలురాయి: {t_label}",
            "reason": f"Continue '{g_label}' by practicing {t_label}.",
            "reason_telugu": f"'{g_label}' లక్ష్యంలో భాగంగా {t_label} ను పూర్తి చేయండి.",
        }
    return {
        "title": f"Continue learning goal: {g_label}",
        "title_telugu": f"అభ్యాస లక్ష్యాన్ని కొనసాగించండి: {g_label}",
        "reason": f"Review and confirm your learning plan for {g_label}.",
        "reason_telugu": f"'{g_label}' అభ్యాస ప్రణాళికను సమీక్షించి ప్రారంభించండి.",
    }


def _recommended_agent_for_task(task_type: str) -> str:
    return {
        "revision_due": "quiz_agent",
        "resume_quiz": "evaluation_agent",
        "practice_misconception": "teaching_agent",
        "revisit_weak_concept": "teaching_agent",
        "complete_milestone": "quiz_agent",
        "continue_goal": "study_planner",
    }.get(task_type, "orchestrator")


def serialize_task_for_student(task: LearningTask, *, language: Optional[str] = None) -> Dict[str, Any]:
    """Serialize a LearningTask cleanly for student UI without exposing internal claim/error state."""
    is_te = bool(language and language.lower().startswith("te"))
    meta = _safe_json_loads(task.metadata_json)
    return {
        "task_id": task.id,
        "task_type": task.task_type,
        "status": task.status,
        "topic_id": task.topic_id,
        "plan_id": task.plan_id,
        "title": (task.title_telugu or task.title) if is_te else task.title,
        "title_en": task.title,
        "title_te": task.title_telugu or task.title,
        "reason": (task.reason_telugu or task.reason) if is_te else task.reason,
        "reason_en": task.reason,
        "reason_te": task.reason_telugu or task.reason,
        "recommended_agent": task.recommended_agent,
        "priority": task.priority,
        "requires_consent": bool(task.requires_consent),
        "scheduled_for": _ensure_utc(task.scheduled_for).isoformat() if task.scheduled_for else None,
        "snoozed_until": _ensure_utc(task.snoozed_until).isoformat() if task.snoozed_until else None,
        "expires_at": _ensure_utc(task.expires_at).isoformat() if task.expires_at else None,
        "difficulty": meta.get("difficulty"),
    }


def _build_resume_prompt_for_task(task: LearningTask, *, topic_title: Optional[str], language: Optional[str]) -> str:
    is_te = bool(language and language.lower().startswith("te"))
    t_name = topic_title or "this topic"
    if task.task_type in ("revision_due", "complete_milestone"):
        return f"{t_name} పై నాకు ఒక క్విజ్ ప్రశ్న ఇవ్వండి." if is_te else f"Quiz me on {t_name}."
    if task.task_type in ("revisit_weak_concept", "practice_misconception"):
        return (
            f"{t_name} గురించి సులభమైన ఉదాహరణతో మళ్లీ వివరించండి."
            if is_te
            else f"Help me understand {t_name} step by step with an example."
        )
    if task.task_type == "resume_quiz":
        return (
            f"{t_name} లోని ప్రస్తుత ప్రశ్నకు ఒక చిన్న సూచన ఇవ్వండి."
            if is_te
            else "Can you give me a hint for my active quiz question?"
        )
    return "confirm goal" if (not is_te and task.requires_consent) else (
        f"Review my learning plan for {t_name}." if not is_te else "నా అభ్యాస ప్రణాళికను చూపించండి."
    )


def _is_within_quiet_hours(prefs: Dict[str, Any], ref_now: datetime) -> bool:
    """
    Respect optional student timezone & quiet-hours window if configured cleanly in
    metadata/preferences without failing if absent.
    """
    tz_offset_minutes = prefs.get("timezone_offset_minutes")
    quiet_start = prefs.get("quiet_hour_start")
    quiet_end = prefs.get("quiet_hour_end")
    if tz_offset_minutes is None or quiet_start is None or quiet_end is None:
        return False
    try:
        local_dt = ref_now + timedelta(minutes=int(tz_offset_minutes))
        hr = local_dt.hour
        qs = int(quiet_start) % 24
        qe = int(quiet_end) % 24
        if qs < qe:
            return qs <= hr < qe
        return hr >= qs or hr < qe
    except Exception:
        return False


class LearningRuntimeService:
    """
    Student-scoped persistent task and event lifecycle service.
    All event rules and completion checks are strictly deterministic (0 LLM calls).
    """

    @classmethod
    async def upsert_task(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        task_type: str,
        idempotency_key: str,
        title: str,
        reason: str,
        title_telugu: Optional[str] = None,
        reason_telugu: Optional[str] = None,
        topic_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        source_event_id: Optional[str] = None,
        priority: int = 50,
        requires_consent: bool = False,
        scheduled_for: Optional[datetime] = None,
        expires_at: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
        reopen_if_closed: bool = True,
        now: Optional[datetime] = None,
    ) -> Optional[LearningTask]:
        """Idempotently create or update a persistent student LearningTask."""
        if task_type not in VALID_LEARNING_TASK_TYPES:
            raise ValueError(f"Unsupported learning task type: {task_type!r}")
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        eff_sched = _ensure_utc(scheduled_for) or ref_now
        eff_exp = _ensure_utc(expires_at) or (ref_now + timedelta(days=DEFAULT_TASK_EXPIRY_DAYS))
        rec_agent = _recommended_agent_for_task(task_type)
        meta_str = _safe_json_dumps(metadata)

        existing = (
            await session.execute(
                select(LearningTask).where(
                    LearningTask.student_id == student_id,
                    LearningTask.idempotency_key == idempotency_key,
                )
            )
        ).scalar_one_or_none()

        if existing is not None:
            # Respect recent student dismissal during cooldown
            if existing.status == "dismissed":
                d_at = _ensure_utc(existing.dismissed_at)
                if d_at and (ref_now - d_at) < timedelta(hours=DISMISSED_COOLDOWN_HOURS):
                    return existing
            if existing.status in ("completed", "dismissed", "expired", "failed") and not reopen_if_closed:
                return existing

            if existing.status in ("completed", "dismissed", "expired", "failed"):
                existing.status = "pending" if requires_consent else "scheduled"
                existing.attempt_count = 0
                existing.last_error = None
                existing.completed_at = None
                existing.dismissed_at = None
                existing.claimed_by = None
                existing.claim_token = None
                existing.claimed_at = None
                existing.snoozed_until = None

            existing.topic_id = topic_id if topic_id is not None else existing.topic_id
            existing.plan_id = plan_id if plan_id is not None else existing.plan_id
            if source_event_id is not None:
                existing.source_event_id = source_event_id
            existing.title = title[:160]
            existing.title_telugu = title_telugu[:200] if title_telugu else existing.title_telugu
            existing.reason = reason[:300]
            existing.reason_telugu = reason_telugu[:350] if reason_telugu else existing.reason_telugu
            existing.recommended_agent = rec_agent
            existing.priority = max(int(existing.priority or 0), int(priority))
            existing.requires_consent = 1 if requires_consent else 0
            if meta_str:
                existing.metadata_json = meta_str
            # Preserve active snooze if still in the future
            sn_until = _ensure_utc(existing.snoozed_until)
            if sn_until is None or sn_until <= ref_now:
                existing.scheduled_for = eff_sched
            existing.expires_at = eff_exp
            existing.updated_at = ref_now
            await session.flush()
            return existing

        initial_status = "pending" if requires_consent else "scheduled"
        insert_fn = pg_insert if get_session_dialect_name(session) == "postgresql" else sqlite_insert
        stmt = (
            insert_fn(LearningTask)
            .values(
                id=f"tsk_{uuid.uuid4().hex[:12]}",
                student_id=student_id,
                topic_id=topic_id,
                plan_id=plan_id,
                source_event_id=source_event_id,
                task_type=task_type,
                status=initial_status,
                idempotency_key=idempotency_key[:120],
                title=title[:160],
                title_telugu=title_telugu[:200] if title_telugu else None,
                reason=reason[:300],
                reason_telugu=reason_telugu[:350] if reason_telugu else None,
                recommended_agent=rec_agent,
                priority=int(priority),
                requires_consent=1 if requires_consent else 0,
                metadata_json=meta_str,
                scheduled_for=eff_sched,
                snoozed_until=None,
                expires_at=eff_exp,
                attempt_count=0,
                max_attempts=3,
                created_at=ref_now,
                updated_at=ref_now,
            )
            .on_conflict_do_nothing(index_elements=["student_id", "idempotency_key"])
        )
        await session.execute(stmt)
        row = (
            await session.execute(
                select(LearningTask).where(
                    LearningTask.student_id == student_id,
                    LearningTask.idempotency_key == idempotency_key[:120],
                )
            )
        ).scalar_one_or_none()
        return row

    @classmethod
    async def _close_matching_open_tasks(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        task_types: tuple[str, ...],
        topic_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> int:
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        conds = [
            LearningTask.student_id == student_id,
            LearningTask.task_type.in_(list(task_types)),
            LearningTask.status.in_(["pending", "scheduled", "active"]),
        ]
        if topic_id is not None:
            conds.append(LearningTask.topic_id == topic_id)
        if plan_id is not None:
            conds.append(LearningTask.plan_id == plan_id)
        res = await session.execute(
            update(LearningTask)
            .where(*conds)
            .values(
                status="completed",
                completed_at=ref_now,
                claimed_by=None,
                claim_token=None,
                updated_at=ref_now,
            )
        )
        return int(res.rowcount or 0)

    @classmethod
    async def emit_and_process_event(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        event_type: str,
        idempotency_key: str,
        topic_id: Optional[str] = None,
        plan_id: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Idempotently record a learning event and deterministically schedule, update,
        or complete the corresponding follow-up task with 0 LLM calls.
        """
        if event_type not in VALID_LEARNING_EVENT_TYPES:
            raise ValueError(f"Unsupported learning event type: {event_type!r}")
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        clean_idem = idempotency_key[:120]

        insert_fn = pg_insert if get_session_dialect_name(session) == "postgresql" else sqlite_insert
        ev_id = f"evt_{uuid.uuid4().hex[:12]}"
        ins = (
            insert_fn(LearningEvent)
            .values(
                id=ev_id,
                student_id=student_id,
                event_type=event_type,
                topic_id=topic_id,
                plan_id=plan_id,
                idempotency_key=clean_idem,
                payload_json=_safe_json_dumps(payload),
                processed=0,
                processed_at=None,
                created_at=ref_now,
            )
            .on_conflict_do_nothing(index_elements=["student_id", "idempotency_key"])
        )
        ins_res = await session.execute(ins)
        ev_row = (
            await session.execute(
                select(LearningEvent).where(
                    LearningEvent.student_id == student_id,
                    LearningEvent.idempotency_key == clean_idem,
                )
            )
        ).scalar_one()

        if int(ins_res.rowcount or 0) == 0 and ev_row.processed == 1:
            return {"event": ev_row, "duplicate": True, "tasks_touched": []}

        meta = payload or {}
        topic_title = meta.get("topic_title")
        if not topic_title and topic_id:
            t_obj = await session.get(Topic, topic_id)
            if t_obj is not None:
                topic_title = t_obj.chapter_title
        goal_title = meta.get("goal_title")
        if not goal_title and plan_id:
            p_obj = await session.get(StudyPlan, plan_id)
            if p_obj is not None:
                goal_title = p_obj.title

        touched_ids: List[str] = []

        if event_type == "quiz_evaluated":
            if topic_id:
                closed = await cls._close_matching_open_tasks(
                    session,
                    student_id=student_id,
                    task_types=("resume_quiz",),
                    topic_id=topic_id,
                    now=ref_now,
                )
            else:
                closed = 0
            is_correct = bool(meta.get("is_correct", False))
            score = float(meta.get("score", 0.0) or 0.0)
            if not is_correct or score < 0.6:
                if topic_id:
                    copy = _build_bilingual_task_copy(
                        task_type="revisit_weak_concept",
                        topic_title=topic_title,
                    )
                    t = await cls.upsert_task(
                        session,
                        student_id=student_id,
                        task_type="revisit_weak_concept",
                        idempotency_key=f"revisit_weak_concept:{topic_id}",
                        topic_id=topic_id,
                        source_event_id=ev_row.id,
                        priority=75,
                        metadata={"difficulty": "easy", "last_score": score},
                        now=ref_now,
                        **copy,
                    )
                    if t:
                        touched_ids.append(t.id)
            elif is_correct and score >= 0.8 and topic_id:
                # Only close weak/revision tasks when KnowledgeProfileService verifies readiness
                kp_topic = await KnowledgeProfileService.get_topic_mastery_profile(
                    session, student_id=student_id, topic_id=topic_id, now=ref_now
                )
                if kp_topic.get("status") == "strong" and int(kp_topic.get("active_misconception_count") or 0) == 0:
                    await cls._close_matching_open_tasks(
                        session,
                        student_id=student_id,
                        task_types=("revisit_weak_concept", "practice_misconception", "revision_due"),
                        topic_id=topic_id,
                        now=ref_now,
                    )

        elif event_type == "misconception_detected" and topic_id:
            occ = int(meta.get("occurrence_count") or 1)
            copy = _build_bilingual_task_copy(
                task_type="practice_misconception",
                topic_title=topic_title,
                misconception_count=occ,
            )
            t = await cls.upsert_task(
                session,
                student_id=student_id,
                task_type="practice_misconception",
                idempotency_key=f"practice_misconception:{topic_id}",
                topic_id=topic_id,
                source_event_id=ev_row.id,
                priority=88 if occ >= 2 else 72,
                metadata={"difficulty": "easy", "occurrence_count": occ},
                now=ref_now,
                **copy,
            )
            if t:
                touched_ids.append(t.id)

        elif event_type == "revision_due" and topic_id:
            copy = _build_bilingual_task_copy(task_type="revision_due", topic_title=topic_title)
            t = await cls.upsert_task(
                session,
                student_id=student_id,
                task_type="revision_due",
                idempotency_key=f"revision_due:{topic_id}",
                topic_id=topic_id,
                source_event_id=ev_row.id,
                priority=82,
                metadata={"difficulty": meta.get("difficulty") or "easy"},
                now=ref_now,
                **copy,
            )
            if t:
                touched_ids.append(t.id)

        elif event_type == "mastery_changed" and topic_id:
            new_status = meta.get("status")
            if new_status == "weak":
                copy = _build_bilingual_task_copy(task_type="revisit_weak_concept", topic_title=topic_title)
                t = await cls.upsert_task(
                    session,
                    student_id=student_id,
                    task_type="revisit_weak_concept",
                    idempotency_key=f"revisit_weak_concept:{topic_id}",
                    topic_id=topic_id,
                    source_event_id=ev_row.id,
                    priority=78,
                    metadata={"difficulty": "easy"},
                    now=ref_now,
                    **copy,
                )
                if t:
                    touched_ids.append(t.id)
            elif new_status == "strong" and int(meta.get("active_misconception_count") or 0) == 0:
                await cls._close_matching_open_tasks(
                    session,
                    student_id=student_id,
                    task_types=("revisit_weak_concept", "complete_milestone"),
                    topic_id=topic_id,
                    now=ref_now,
                )

        elif event_type in ("goal_created", "goal_confirmed") and plan_id:
            requires_consent = bool(meta.get("awaiting_confirmation", event_type == "goal_created"))
            if requires_consent:
                copy = _build_bilingual_task_copy(
                    task_type="continue_goal",
                    goal_title=goal_title,
                    topic_title=topic_title,
                )
                t = await cls.upsert_task(
                    session,
                    student_id=student_id,
                    task_type="continue_goal",
                    idempotency_key=f"continue_goal:{plan_id}",
                    plan_id=plan_id,
                    topic_id=topic_id,
                    source_event_id=ev_row.id,
                    priority=70,
                    requires_consent=True,
                    metadata={"plan_status": "paused"},
                    now=ref_now,
                    **copy,
                )
                if t:
                    touched_ids.append(t.id)
            else:
                await cls._close_matching_open_tasks(
                    session,
                    student_id=student_id,
                    task_types=("continue_goal",),
                    plan_id=plan_id,
                    now=ref_now,
                )
                if topic_id:
                    copy = _build_bilingual_task_copy(
                        task_type="complete_milestone",
                        topic_title=topic_title,
                        goal_title=goal_title,
                    )
                    t = await cls.upsert_task(
                        session,
                        student_id=student_id,
                        task_type="complete_milestone",
                        idempotency_key=f"complete_milestone:{plan_id}:{topic_id}",
                        plan_id=plan_id,
                        topic_id=topic_id,
                        source_event_id=ev_row.id,
                        priority=68,
                        metadata={"goal_title": goal_title},
                        now=ref_now,
                        **copy,
                    )
                    if t:
                        touched_ids.append(t.id)

        elif event_type == "milestone_completed" and topic_id:
            # Verify milestone completion before closing task
            ms_done = False
            if plan_id:
                ms_row = (
                    await session.execute(
                        select(StudyMilestone).where(
                            StudyMilestone.plan_id == plan_id,
                            StudyMilestone.student_id == student_id,
                            StudyMilestone.topic_id == topic_id,
                        )
                    )
                ).scalar_one_or_none()
                ms_done = bool(ms_row and ms_row.is_completed == 1)
            if not ms_done:
                kp_tp = await KnowledgeProfileService.get_topic_mastery_profile(
                    session, student_id=student_id, topic_id=topic_id, now=ref_now
                )
                ms_done = kp_tp.get("status") == "strong" and int(kp_tp.get("evaluated_questions") or 0) >= 3
            if ms_done:
                await cls._close_matching_open_tasks(
                    session,
                    student_id=student_id,
                    task_types=("complete_milestone",),
                    topic_id=topic_id,
                    plan_id=plan_id,
                    now=ref_now,
                )

        elif event_type == "activity_abandoned" and topic_id:
            copy = _build_bilingual_task_copy(task_type="resume_quiz", topic_title=topic_title)
            t = await cls.upsert_task(
                session,
                student_id=student_id,
                task_type="resume_quiz",
                idempotency_key=f"resume_quiz:{topic_id}",
                topic_id=topic_id,
                source_event_id=ev_row.id,
                priority=92,
                metadata={"difficulty": meta.get("difficulty") or "easy"},
                now=ref_now,
                **copy,
            )
            if t:
                touched_ids.append(t.id)

        ev_row.processed = 1
        ev_row.processed_at = ref_now
        await session.flush()
        return {"event": ev_row, "duplicate": False, "tasks_touched": touched_ids}

    @classmethod
    async def sync_student_learning_tasks(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        knowledge_profile: Optional[Dict[str, Any]] = None,
        goal_summary: Optional[Dict[str, Any]] = None,
        now: Optional[datetime] = None,
    ) -> List[LearningTask]:
        """
        Deterministically reconcile open tasks against verified student state:
        unfinished quizzes, repeated misconceptions, weak/revision topics, and active goals.
        """
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        await cls.expire_stale_tasks(session, student_id=student_id, now=ref_now)

        kp = knowledge_profile
        if kp is None:
            kp = await KnowledgeProfileService.build_student_knowledge_profile(
                session=session, student_id=student_id, now=ref_now
            )
        goal = goal_summary
        if goal is None:
            goal = await AutonomousGoalService.build_goal_progress_summary(
                session=session, student_id=student_id, knowledge_profile=kp, now=ref_now
            )

        # 1. Open unfinished quiz -> resume_quiz (within 7 days)
        open_quiz = (
            await session.execute(
                select(Quiz, Topic)
                .join(Topic, Quiz.topic_id == Topic.id)
                .where(Quiz.student_id == student_id, Quiz.status == "in_progress")
                .order_by(desc(Quiz.created_at))
                .limit(1)
            )
        ).first()
        if open_quiz is not None:
            qz_obj, tp_obj = open_quiz
            copy = _build_bilingual_task_copy(task_type="resume_quiz", topic_title=tp_obj.chapter_title)
            await cls.upsert_task(
                session,
                student_id=student_id,
                task_type="resume_quiz",
                idempotency_key=f"resume_quiz:{tp_obj.id}",
                topic_id=tp_obj.id,
                priority=92,
                metadata={"difficulty": qz_obj.difficulty, "quiz_id": qz_obj.id},
                reopen_if_closed=False,
                now=ref_now,
                **copy,
            )

        # 2. Repeated misconceptions -> practice_misconception
        for rm in (kp.get("repeated_misconceptions") or [])[:2]:
            tid = rm.get("topic_id")
            if not tid:
                continue
            occ = int(rm.get("occurrence_count") or 2)
            copy = _build_bilingual_task_copy(
                task_type="practice_misconception",
                topic_title=rm.get("topic_title"),
                misconception_count=occ,
            )
            await cls.upsert_task(
                session,
                student_id=student_id,
                task_type="practice_misconception",
                idempotency_key=f"practice_misconception:{tid}",
                topic_id=tid,
                priority=88,
                metadata={"difficulty": "easy", "occurrence_count": occ},
                reopen_if_closed=False,
                now=ref_now,
                **copy,
            )

        # 3. Spaced retention verification -> revision_due (window-deduplicated, adaptive priority,
        # and respectful of higher-priority active goals / quizzes)
        high_priority_objective = bool(
            open_quiz is not None
            or (
                isinstance(goal, dict)
                and goal.get("status") == "active"
                and (goal.get("next_action") in ("remediate_milestone", "advance_milestone", "revise_milestone"))
                and bool((goal.get("focus_milestone") or {}).get("topic_id"))
            )
        )
        focus_ms_tid = (
            ((goal or {}).get("focus_milestone") or {}).get("topic_id")
            if isinstance(goal, dict)
            else None
        )

        for rv in (kp.get("revision_due_topics") or [])[:2]:
            tid = rv.get("topic_id")
            if not tid:
                continue
            ret_stage = "short_term_followup"
            ret_priority = 80
            ret_status = "unverified"
            try:
                from backend.app.services.learning_outcome_service import LearningOutcomeService

                t_out = await LearningOutcomeService.get_topic_learning_outcome(
                    session, student_id=student_id, topic_id=tid, now=ref_now
                )
                ret_info = t_out.get("retention") or {}
                ret_stage = str(ret_info.get("stage") or "short_term_followup")
                ret_status = str(ret_info.get("status") or "unverified")
                ret_priority = int(ret_info.get("recommended_priority") or 78)
            except Exception:
                pass

            # Do not force optional revision ahead of a higher-priority active goal or open quiz
            deferred_for_goal = bool(
                high_priority_objective
                and ret_status not in ("retention_lapsed", "recheck_needed")
                and tid != focus_ms_tid
            )
            eff_priority = min(ret_priority, 58) if deferred_for_goal else ret_priority

            existing_rev = (
                await session.execute(
                    select(LearningTask).where(
                        LearningTask.student_id == student_id,
                        LearningTask.idempotency_key == f"revision_due:{tid}",
                    )
                )
            ).scalar_one_or_none()
            # Prevent duplicate or redundant reopening inside the exact same assessment window
            should_reopen = False
            if existing_rev is not None:
                old_meta = _safe_json_loads(existing_rev.metadata_json)
                if (
                    existing_rev.status == "completed"
                    and old_meta.get("retention_window") != ret_stage
                    and ret_status in ("recheck_needed", "retention_lapsed", "stale_reverification_needed", "short_term_verified", "retained")
                ):
                    should_reopen = True

            copy = _build_bilingual_task_copy(
                task_type="revision_due", topic_title=rv.get("topic_title")
            )
            await cls.upsert_task(
                session,
                student_id=student_id,
                task_type="revision_due",
                idempotency_key=f"revision_due:{tid}",
                topic_id=tid,
                priority=eff_priority,
                metadata={
                    "difficulty": "easy",
                    "retention_window": ret_stage,
                    "retention_status": ret_status,
                    "deferred_for_higher_priority": deferred_for_goal,
                },
                reopen_if_closed=should_reopen,
                now=ref_now,
                **copy,
            )

        # 4. Weak topics -> revisit_weak_concept
        for wk in (kp.get("weak_topics") or [])[:2]:
            tid = wk.get("topic_id")
            if not tid:
                continue
            copy = _build_bilingual_task_copy(
                task_type="revisit_weak_concept", topic_title=wk.get("topic_title")
            )
            await cls.upsert_task(
                session,
                student_id=student_id,
                task_type="revisit_weak_concept",
                idempotency_key=f"revisit_weak_concept:{tid}",
                topic_id=tid,
                priority=76,
                metadata={"difficulty": "easy"},
                reopen_if_closed=False,
                now=ref_now,
                **copy,
            )

        # 5. Active/proposed goal milestone -> continue_goal / complete_milestone
        if isinstance(goal, dict) and goal.get("plan_id"):
            plan_id = goal["plan_id"]
            ms = goal.get("focus_milestone") or goal.get("next_milestone")
            ms_tid = ms.get("topic_id") if isinstance(ms, dict) else None
            ms_title = ms.get("topic_title") if isinstance(ms, dict) else None
            if goal.get("awaiting_confirmation"):
                copy = _build_bilingual_task_copy(
                    task_type="continue_goal", goal_title=goal.get("title"), topic_title=ms_title
                )
                await cls.upsert_task(
                    session,
                    student_id=student_id,
                    task_type="continue_goal",
                    idempotency_key=f"continue_goal:{plan_id}",
                    plan_id=plan_id,
                    topic_id=ms_tid,
                    priority=70,
                    requires_consent=True,
                    metadata={"plan_status": "paused"},
                    reopen_if_closed=False,
                    now=ref_now,
                    **copy,
                )
            elif ms_tid and goal.get("status") == "active":
                copy = _build_bilingual_task_copy(
                    task_type="complete_milestone", goal_title=goal.get("title"), topic_title=ms_title
                )
                await cls.upsert_task(
                    session,
                    student_id=student_id,
                    task_type="complete_milestone",
                    idempotency_key=f"complete_milestone:{plan_id}:{ms_tid}",
                    plan_id=plan_id,
                    topic_id=ms_tid,
                    priority=66,
                    metadata={"goal_title": goal.get("title")},
                    reopen_if_closed=False,
                    now=ref_now,
                    **copy,
                )

        return await cls.list_student_tasks(session, student_id=student_id, include_closed=False, now=ref_now)

    @classmethod
    async def list_student_tasks(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        include_closed: bool = False,
        limit: int = 10,
        now: Optional[datetime] = None,
    ) -> List[LearningTask]:
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        conds = [LearningTask.student_id == student_id]
        if not include_closed:
            conds.append(LearningTask.status.in_(["pending", "scheduled", "active"]))
            conds.append(
                or_(LearningTask.snoozed_until.is_(None), LearningTask.snoozed_until <= ref_now)
            )
        stmt = (
            select(LearningTask)
            .where(*conds)
            .order_by(desc(LearningTask.priority), LearningTask.scheduled_for.asc())
            .limit(max(1, min(50, limit)))
        )
        return list((await session.execute(stmt)).scalars().all())

    @classmethod
    async def snooze_task(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        task_id: str,
        snooze_minutes: int = DEFAULT_SNOOZE_MINUTES,
        now: Optional[datetime] = None,
    ) -> Optional[LearningTask]:
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        bounded_mins = max(5, min(10080, int(snooze_minutes or DEFAULT_SNOOZE_MINUTES)))
        task = (
            await session.execute(
                select(LearningTask).where(
                    LearningTask.id == task_id,
                    LearningTask.student_id == student_id,
                )
            )
        ).scalar_one_or_none()
        if task is None or task.status in ("completed", "dismissed", "expired"):
            return None
        target_time = ref_now + timedelta(minutes=bounded_mins)
        task.status = "scheduled"
        task.snoozed_until = target_time
        task.scheduled_for = target_time
        task.claimed_by = None
        task.claim_token = None
        task.claimed_at = None
        task.updated_at = ref_now
        await session.flush()
        return task

    @classmethod
    async def dismiss_task(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        task_id: str,
        now: Optional[datetime] = None,
    ) -> Optional[LearningTask]:
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        task = (
            await session.execute(
                select(LearningTask).where(
                    LearningTask.id == task_id,
                    LearningTask.student_id == student_id,
                )
            )
        ).scalar_one_or_none()
        if task is None:
            return None
        if task.status != "completed":
            task.status = "dismissed"
            task.dismissed_at = ref_now
            task.claimed_by = None
            task.claim_token = None
            task.claimed_at = None
            task.updated_at = ref_now
            await session.flush()
        return task

    @classmethod
    async def start_or_resume_task(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        task_id: str,
        language: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        task = (
            await session.execute(
                select(LearningTask).where(
                    LearningTask.id == task_id,
                    LearningTask.student_id == student_id,
                )
            )
        ).scalar_one_or_none()
        if task is None or task.status in ("completed", "dismissed", "expired"):
            return None

        task.status = "active"
        task.snoozed_until = None
        task.last_run_at = ref_now
        task.updated_at = ref_now
        await session.flush()

        topic_title: Optional[str] = None
        if task.topic_id:
            t_obj = await session.get(Topic, task.topic_id)
            if t_obj is not None:
                topic_title = t_obj.chapter_title
        return {
            "task": serialize_task_for_student(task, language=language),
            "suggested_prompt": _build_resume_prompt_for_task(task, topic_title=topic_title, language=language),
            "topic_id": task.topic_id,
            "plan_id": task.plan_id,
            "recommended_agent": task.recommended_agent,
        }

    @classmethod
    async def cancel_task(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        task_id: str,
        reason: str = "cancelled",
        now: Optional[datetime] = None,
    ) -> Optional[LearningTask]:
        """Cancel/close an open or claimed task safely for `student_id` without touching completed work."""
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        task = (
            await session.execute(
                select(LearningTask).where(
                    LearningTask.id == task_id,
                    LearningTask.student_id == student_id,
                )
            )
        ).scalar_one_or_none()
        if task is None:
            return None
        if task.status != "completed":
            task.status = "dismissed"
            task.dismissed_at = ref_now
            task.last_error = redact_sensitive_text(reason)[:290] if reason else None
            task.claimed_by = None
            task.claim_token = None
            task.claimed_at = None
            task.updated_at = ref_now
            await session.flush()
        return task

    @classmethod
    async def expire_stale_tasks(
        cls,
        session: AsyncSession,
        *,
        student_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> int:
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        conds = [
            LearningTask.status.in_(["pending", "scheduled", "active"]),
            LearningTask.expires_at.is_not(None),
            LearningTask.expires_at <= ref_now,
        ]
        if student_id is not None:
            conds.append(LearningTask.student_id == student_id)
        res = await session.execute(
            update(LearningTask)
            .where(*conds)
            .values(
                status="expired",
                claimed_by=None,
                claim_token=None,
                updated_at=ref_now,
            )
            .execution_options(synchronize_session="fetch")
        )
        return int(res.rowcount or 0)

    @classmethod
    async def recover_interrupted_tasks(
        cls,
        session: AsyncSession,
        *,
        claim_timeout_seconds: int = DEFAULT_CLAIM_TIMEOUT_SECONDS,
        now: Optional[datetime] = None,
    ) -> int:
        """Recover stale `active` tasks whose worker crashed or timed out across restarts."""
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        cutoff = ref_now - timedelta(seconds=max(10, int(claim_timeout_seconds)))
        res = await session.execute(
            update(LearningTask)
            .where(
                LearningTask.status == "active",
                or_(LearningTask.claimed_at.is_(None), LearningTask.claimed_at <= cutoff),
            )
            .values(
                status="scheduled",
                claimed_by=None,
                claim_token=None,
                claimed_at=None,
                scheduled_for=ref_now,
                updated_at=ref_now,
            )
            .execution_options(synchronize_session="fetch")
        )
        return int(res.rowcount or 0)

    @classmethod
    async def claim_next_due_task(
        cls,
        session: AsyncSession,
        *,
        owner_id: str,
        now: Optional[datetime] = None,
    ) -> Optional[LearningTask]:
        """
        Concurrency-safe atomic task claim via conditional UPDATE so two workers
        can never claim or execute the same student learning task simultaneously.
        Never claims tasks requiring explicit student consent (`requires_consent == 1`).
        """
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        cand_stmt = (
            select(LearningTask.id)
            .where(
                LearningTask.status.in_(["pending", "scheduled"]),
                LearningTask.requires_consent == 0,
                LearningTask.scheduled_for <= ref_now,
                or_(LearningTask.snoozed_until.is_(None), LearningTask.snoozed_until <= ref_now),
                or_(LearningTask.expires_at.is_(None), LearningTask.expires_at > ref_now),
            )
            .order_by(desc(LearningTask.priority), LearningTask.scheduled_for.asc(), LearningTask.created_at.asc())
            .limit(10)
        )
        candidate_ids = list((await session.execute(cand_stmt)).scalars().all())
        for tid in candidate_ids:
            token = uuid.uuid4().hex
            upd = (
                update(LearningTask)
                .where(
                    LearningTask.id == tid,
                    LearningTask.status.in_(["pending", "scheduled"]),
                    LearningTask.requires_consent == 0,
                )
                .values(
                    status="active",
                    claimed_by=owner_id[:100],
                    claim_token=token,
                    claimed_at=ref_now,
                    updated_at=ref_now,
                )
            )
            upd_res = await session.execute(upd)
            if int(upd_res.rowcount or 0) == 1:
                claimed = (
                    await session.execute(
                        select(LearningTask).where(
                            LearningTask.id == tid,
                            LearningTask.claim_token == token,
                        )
                    )
                ).scalar_one_or_none()
                if claimed is not None:
                    return claimed
        return None


class LearningRuntimeWorker:
    """
    Bounded background worker processing eligible due LearningTask entries safely
    without external dependencies, extra LLM calls, or fabricated completions.
    """

    @staticmethod
    async def _is_task_still_relevant(
        session: AsyncSession,
        task: LearningTask,
        *,
        ref_now: datetime,
    ) -> tuple[bool, str]:
        """Revalidate eligibility right before execution against live student-scoped state."""
        student = await session.get(Student, task.student_id)
        if student is None:
            return False, "student_missing"

        if task.task_type == "resume_quiz":
            q_stmt = select(Quiz.id).where(
                Quiz.student_id == task.student_id,
                Quiz.status == "in_progress",
            )
            if task.topic_id:
                q_stmt = q_stmt.where(Quiz.topic_id == task.topic_id)
            open_id = (await session.execute(q_stmt.limit(1))).scalar_one_or_none()
            if open_id is None:
                return False, "quiz_no_longer_open"
            return True, "quiz_still_in_progress"

        if task.task_type == "complete_milestone" and task.plan_id and task.topic_id:
            ms_row = (
                await session.execute(
                    select(StudyMilestone).where(
                        StudyMilestone.plan_id == task.plan_id,
                        StudyMilestone.student_id == task.student_id,
                        StudyMilestone.topic_id == task.topic_id,
                    )
                )
            ).scalar_one_or_none()
            if ms_row is None or ms_row.is_completed == 1:
                return False, "milestone_already_completed"
            return True, "milestone_incomplete"

        if task.topic_id and task.task_type in ("revision_due", "revisit_weak_concept", "practice_misconception"):
            kp_tp = await KnowledgeProfileService.get_topic_mastery_profile(
                session, student_id=task.student_id, topic_id=task.topic_id, now=ref_now
            )
            if (
                kp_tp.get("status") == "strong"
                and int(kp_tp.get("active_misconception_count") or 0) == 0
                and not bool(kp_tp.get("needs_revision"))
            ):
                return False, "topic_verified_strong"
            return True, "topic_needs_attention"

        return True, "eligible"

    @classmethod
    async def process_due_tasks_cycle(
        cls,
        session_maker: Callable[[], AsyncSession],
        *,
        owner_id: str,
        max_tasks: int = 10,
        claim_timeout_seconds: int = DEFAULT_CLAIM_TIMEOUT_SECONDS,
        task_executor: Optional[Callable[[AsyncSession, LearningTask], Any]] = None,
        telemetry_sink: Optional[Any] = None,
        stop_event: Optional[asyncio.Event] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Execute one bounded autonomous maintenance cycle:
        1. Expire overdue tasks
        2. Recover stale interrupted claims from prior crashes/restarts
        3. Atomically claim & process up to `max_tasks` due tasks sequentially
        4. On cancellation / shutdown, release active claim back to `scheduled`
        """
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        t0 = time.perf_counter()
        metrics: Dict[str, Any] = {
            "expired": 0,
            "recovered": 0,
            "claimed": 0,
            "completed": 0,
            "rescheduled": 0,
            "retried": 0,
            "failed": 0,
            "skipped_quiet_hours": 0,
            "cancelled_released": 0,
            "agent_calls": 0,
        }

        async with session_maker() as prep_session:
            metrics["expired"] = await LearningRuntimeService.expire_stale_tasks(
                prep_session, now=ref_now
            )
            metrics["recovered"] = await LearningRuntimeService.recover_interrupted_tasks(
                prep_session, claim_timeout_seconds=claim_timeout_seconds, now=ref_now
            )
            await prep_session.commit()

        for _ in range(max(1, min(50, int(max_tasks)))):
            if stop_event is not None and stop_event.is_set():
                break
            async with session_maker() as work_session:
                claimed = await LearningRuntimeService.claim_next_due_task(
                    work_session, owner_id=owner_id, now=ref_now
                )
                if claimed is None:
                    await work_session.rollback()
                    break

                metrics["claimed"] += 1
                task_t0 = time.perf_counter()
                try:
                    # Respect student quiet-hours & opt-out preferences (task metadata + persisted companion preferences)
                    meta = _safe_json_loads(claimed.metadata_json)
                    quiet_blocked = _is_within_quiet_hours(meta, ref_now)
                    if not quiet_blocked:
                        from backend.app.services.proactive_companion_engine import (
                            get_student_proactive_preferences,
                        )

                        s_prefs = await get_student_proactive_preferences(
                            work_session,
                            student_id=claimed.student_id,
                            now=ref_now,
                        )
                        if not s_prefs.get("proactive_opt_in", True) or s_prefs.get("in_quiet_period"):
                            quiet_blocked = True
                    if quiet_blocked:
                        claimed.status = "scheduled"
                        claimed.scheduled_for = ref_now + timedelta(minutes=60)
                        claimed.claimed_by = None
                        claimed.claim_token = None
                        claimed.claimed_at = None
                        claimed.updated_at = ref_now
                        metrics["skipped_quiet_hours"] += 1
                        await work_session.commit()
                        continue

                    still_eligible, reason = await cls._is_task_still_relevant(
                        work_session, claimed, ref_now=ref_now
                    )
                    if not still_eligible:
                        claimed.status = "completed"
                        claimed.completed_at = ref_now
                        claimed.last_run_at = ref_now
                        claimed.last_duration_ms = round((time.perf_counter() - task_t0) * 1000.0, 2)
                        claimed.claimed_by = None
                        claimed.claim_token = None
                        claimed.updated_at = ref_now
                        metrics["completed"] += 1
                        await work_session.commit()
                        continue

                    if task_executor is not None:
                        await task_executor(work_session, claimed)
                        metrics["agent_calls"] += 1

                    # Re-check claimed task after executor:
                    # Student-action tasks remain `scheduled` with cooldown until verified completion
                    claimed.last_run_at = ref_now
                    claimed.last_duration_ms = round((time.perf_counter() - task_t0) * 1000.0, 2)
                    claimed.attempt_count = int(claimed.attempt_count or 0) + 1
                    claimed.claimed_by = None
                    claimed.claim_token = None
                    claimed.claimed_at = None
                    if claimed.status == "active":
                        claimed.status = "scheduled"
                        claimed.scheduled_for = ref_now + timedelta(
                            minutes=DEFAULT_WORKER_REVALIDATION_COOLDOWN_MINUTES
                        )
                        metrics["rescheduled"] += 1
                    elif claimed.status == "completed":
                        metrics["completed"] += 1
                    claimed.updated_at = ref_now
                    await work_session.commit()

                except asyncio.CancelledError:
                    # Graceful shutdown / cancellation: release lease back to `scheduled` immediately
                    claimed.status = "scheduled"
                    claimed.scheduled_for = ref_now
                    claimed.claimed_by = None
                    claimed.claim_token = None
                    claimed.claimed_at = None
                    claimed.updated_at = ref_now
                    metrics["cancelled_released"] += 1
                    try:
                        await asyncio.shield(work_session.commit())
                    except Exception:
                        pass
                    raise
                except Exception as exc:
                    sanitized = redact_sensitive_text(str(exc))[:290]
                    claimed.attempt_count = int(claimed.attempt_count or 0) + 1
                    claimed.last_error = sanitized
                    claimed.last_run_at = ref_now
                    claimed.last_duration_ms = round((time.perf_counter() - task_t0) * 1000.0, 2)
                    claimed.claimed_by = None
                    claimed.claim_token = None
                    claimed.claimed_at = None
                    if claimed.attempt_count >= int(claimed.max_attempts or 3):
                        claimed.status = "failed"
                        metrics["failed"] += 1
                    else:
                        backoff_seconds = min(3600, (2 ** claimed.attempt_count) * 60)
                        claimed.status = "scheduled"
                        claimed.scheduled_for = ref_now + timedelta(seconds=backoff_seconds)
                        metrics["retried"] += 1
                    claimed.updated_at = ref_now
                    await work_session.commit()

        metrics["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if telemetry_sink is not None:
            try:
                telemetry_sink.record_event(
                    "learning_runtime_cycle",
                    component="learning_runtime",
                    outcome="ok",
                    attributes={
                        "expired": metrics["expired"],
                        "recovered": metrics["recovered"],
                        "claimed": metrics["claimed"],
                        "completed": metrics["completed"],
                        "rescheduled": metrics["rescheduled"],
                        "retried": metrics["retried"],
                        "failed": metrics["failed"],
                        "agent_calls": metrics["agent_calls"],
                        "latency_ms": metrics["latency_ms"],
                    },
                )
            except Exception:
                pass
        return metrics
