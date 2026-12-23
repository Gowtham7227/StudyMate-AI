"""
Phase N — Proactive Autonomous Learning Companion Engine.

Deterministically unifies:
1. Student-controlled proactive preferences (quiet hours, frequency, opt-in/out,
   preferred interaction modality, learning window, and revision cadence) persisted
   strictly per student via existing `LearnerPreference` + `StudentLearningMemory`.
2. Evidence-based Proactive Opportunity Detection grounded in Phase C–M signals
   (KnowledgeProfileService, LearningRuntimeService, PersonalTeacherMemoryService,
   LearningOrchestrationService, LearningOutcomeService, ExamPreparationService).
3. Intelligent Prioritization & Suppression Decisions (supports `suggest`, `wait`,
   and `no_action` — explicitly avoiding mastered topics, weak speculative noise,
   inactivity-only false positives, active-turn interruptions, and quiet/opted-out windows).
4. Privacy-safe proactive acceptance/deferral/outcome tracking and operational telemetry.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.learning_runtime import LearningTask
from backend.app.db.models.personal_memory import StudentLearningMemory
from backend.app.services.learner_memory_service import LearnerMemoryService
from backend.app.services.personal_memory_service import (
    PersonalTeacherMemoryService,
    _ensure_utc,
)

logger = logging.getLogger("uvicorn.error")

PROACTIVE_PREF_MEMORY_TYPE = "preferred_modality"
PROACTIVE_PREF_MEMORY_KEY = "proactive_companion_preferences"
PROACTIVE_FEEDBACK_MEMORY_TYPE = "student_note"
PROACTIVE_FEEDBACK_MEMORY_KEY = "proactive_feedback_summary"

VALID_PROACTIVE_FREQUENCIES = ("low", "balanced", "high")
VALID_INTERACTION_MODES = ("voice", "text", "mixed")
VALID_LEARNING_WINDOWS = ("morning", "afternoon", "evening", "night", "anytime")
VALID_DECISION_MODES = ("suggest", "wait", "no_action")

DISMISS_COOLDOWN_HOURS = 12
LOW_FREQUENCY_COOLDOWN_HOURS = 18
DEFAULT_OPPORTUNITY_EXPIRY_DAYS = 7

# Window definitions in local hour [start, end)
_LEARNING_WINDOW_HOURS: Dict[str, tuple[int, int]] = {
    "morning": (5, 12),
    "afternoon": (12, 17),
    "evening": (17, 21),
    "night": (21, 24),
    "anytime": (0, 24),
}

DEFAULT_PROACTIVE_SETTINGS: Dict[str, Any] = {
    "proactive_opt_in": True,
    "proactive_frequency": "balanced",
    "preferred_interaction_mode": "mixed",
    "preferred_learning_window": "anytime",
    "quiet_hours_start": None,
    "quiet_hours_end": None,
    "timezone_offset_minutes": 330,  # IST default (+05:30)
    "revision_cadence_days": None,
    "allow_voice_checkins": True,
}


@dataclass(frozen=True)
class ProactiveOpportunity:
    student_id: str
    opportunity_type: str
    topic_id: Optional[str]
    topic_title: Optional[str]
    plan_id: Optional[str]
    goal_title: Optional[str]
    source_task_id: Optional[str]
    evidence_refs: List[str]
    priority_score: float
    confidence: float
    recommended_action: str
    recommended_agent: str
    expires_at: str
    lifecycle_status: str
    why_recommended_en: str
    why_recommended_te: str
    difficulty: Optional[str] = None
    suggested_prompt_en: Optional[str] = None
    suggested_prompt_te: Optional[str] = None


def _hash_student_ref(student_id: str) -> str:
    return hashlib.sha256(str(student_id or "").encode("utf-8")).hexdigest()[:12]


def _parse_json_dict(raw: Optional[str]) -> Dict[str, Any]:
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _normalize_proactive_settings(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    base = dict(DEFAULT_PROACTIVE_SETTINGS)
    if not isinstance(raw, dict):
        return base

    if "proactive_opt_in" in raw:
        base["proactive_opt_in"] = bool(raw["proactive_opt_in"])
    freq = raw.get("proactive_frequency")
    if freq in VALID_PROACTIVE_FREQUENCIES:
        base["proactive_frequency"] = freq
    mode = raw.get("preferred_interaction_mode")
    if mode in VALID_INTERACTION_MODES:
        base["preferred_interaction_mode"] = mode
    win = raw.get("preferred_learning_window")
    if win in VALID_LEARNING_WINDOWS:
        base["preferred_learning_window"] = win

    qs = raw.get("quiet_hours_start")
    qe = raw.get("quiet_hours_end")
    if isinstance(qs, int) and isinstance(qe, int) and 0 <= qs <= 23 and 0 <= qe <= 23:
        base["quiet_hours_start"] = qs
        base["quiet_hours_end"] = qe

    tz_off = raw.get("timezone_offset_minutes")
    if isinstance(tz_off, int) and -720 <= tz_off <= 840:
        base["timezone_offset_minutes"] = tz_off

    rev_cadence = raw.get("revision_cadence_days")
    if isinstance(rev_cadence, int) and 1 <= rev_cadence <= 30:
        base["revision_cadence_days"] = rev_cadence

    if "allow_voice_checkins" in raw:
        base["allow_voice_checkins"] = bool(raw["allow_voice_checkins"])

    return base


def _get_local_hour(now: datetime, timezone_offset_minutes: int = 330) -> int:
    ref_utc = _ensure_utc(now) or datetime.now(timezone.utc)
    local_dt = ref_utc + timedelta(minutes=int(timezone_offset_minutes or 0))
    return local_dt.hour


def is_in_quiet_period(
    now: datetime,
    prefs: Optional[Dict[str, Any]],
) -> bool:
    """
    Determine deterministically whether `now` falls inside student-configured quiet hours.
    Handles both same-day (e.g. 13->15) and overnight midnight-wrapping (e.g. 22->7) ranges.
    """
    if not isinstance(prefs, dict):
        return False
    qs = prefs.get("quiet_hours_start")
    qe = prefs.get("quiet_hours_end")
    if qs is None or qe is None:
        return False
    try:
        start_h = int(qs)
        end_h = int(qe)
    except (TypeError, ValueError):
        return False
    if not (0 <= start_h <= 23 and 0 <= end_h <= 23) or start_h == end_h:
        return False

    tz_off = int(prefs.get("timezone_offset_minutes", 330) or 0)
    hour = _get_local_hour(now, tz_off)
    if start_h < end_h:
        return start_h <= hour < end_h
    return hour >= start_h or hour < end_h


def is_in_preferred_learning_window(
    now: datetime,
    prefs: Optional[Dict[str, Any]],
) -> bool:
    if not isinstance(prefs, dict):
        return True
    win = str(prefs.get("preferred_learning_window") or "anytime")
    if win == "anytime" or win not in _LEARNING_WINDOW_HOURS:
        return True
    start_h, end_h = _LEARNING_WINDOW_HOURS[win]
    tz_off = int(prefs.get("timezone_offset_minutes", 330) or 0)
    hour = _get_local_hour(now, tz_off)
    return start_h <= hour < end_h


async def get_student_proactive_preferences(
    session: AsyncSession,
    *,
    student_id: str,
    fallback_language: str = "te-IN",
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Retrieve student's combined learning + proactive companion preferences."""
    base_prefs = await LearnerMemoryService.get_learner_preferences(
        session,
        student_id=student_id,
        default_language=fallback_language,
    )
    row = (
        await session.execute(
            select(StudentLearningMemory).where(
                StudentLearningMemory.student_id == student_id,
                StudentLearningMemory.memory_type == PROACTIVE_PREF_MEMORY_TYPE,
                StudentLearningMemory.memory_key == PROACTIVE_PREF_MEMORY_KEY,
                StudentLearningMemory.is_active == 1,
            )
        )
    ).scalar_one_or_none()

    proactive_meta = _normalize_proactive_settings(
        _parse_json_dict(row.metadata_json if row else None)
    )
    combined = {**base_prefs, **proactive_meta}
    if row is not None and row.source == "student_corrected":
        combined["proactive_prefs_explicit"] = True
        combined["is_explicit"] = True
    else:
        combined["proactive_prefs_explicit"] = False
    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    combined["in_quiet_period"] = is_in_quiet_period(ref_now, combined)
    return combined


async def update_student_proactive_preferences(
    session: AsyncSession,
    *,
    student_id: str,
    updates: Dict[str, Any],
    fallback_language: str = "te-IN",
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Validate and atomically update student's learning & proactive companion preferences.
    Strictly scoped to `student_id`. Preserves unspecified fields cleanly.
    """
    if not isinstance(updates, dict):
        raise ValueError("Preferences payload must be an object.")

    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)

    # 1. Update core LearnerPreference fields if supplied
    core_keys = {"preferred_language", "explanation_depth", "learning_style", "revision_style"}
    core_patch = {k: updates[k] for k in core_keys if k in updates and updates[k] is not None}
    if core_patch:
        await LearnerMemoryService.update_learner_preferences(
            session,
            student_id=student_id,
            prefs=core_patch,
            is_explicit=True,
        )

    # 2. Fetch existing proactive metadata before merging partial updates
    current = await get_student_proactive_preferences(
        session,
        student_id=student_id,
        fallback_language=fallback_language,
        now=ref_now,
    )
    merged = {k: current[k] for k in DEFAULT_PROACTIVE_SETTINGS}

    if "proactive_opt_in" in updates and updates["proactive_opt_in"] is not None:
        merged["proactive_opt_in"] = bool(updates["proactive_opt_in"])

    if "proactive_frequency" in updates and updates["proactive_frequency"] is not None:
        freq = str(updates["proactive_frequency"])
        if freq not in VALID_PROACTIVE_FREQUENCIES:
            raise ValueError(
                f"Invalid proactive_frequency '{freq}'. Allowed: {VALID_PROACTIVE_FREQUENCIES}"
            )
        merged["proactive_frequency"] = freq

    if "preferred_interaction_mode" in updates and updates["preferred_interaction_mode"] is not None:
        mode = str(updates["preferred_interaction_mode"])
        if mode not in VALID_INTERACTION_MODES:
            raise ValueError(
                f"Invalid preferred_interaction_mode '{mode}'. Allowed: {VALID_INTERACTION_MODES}"
            )
        merged["preferred_interaction_mode"] = mode

    if "preferred_learning_window" in updates and updates["preferred_learning_window"] is not None:
        win = str(updates["preferred_learning_window"])
        if win not in VALID_LEARNING_WINDOWS:
            raise ValueError(
                f"Invalid preferred_learning_window '{win}'. Allowed: {VALID_LEARNING_WINDOWS}"
            )
        merged["preferred_learning_window"] = win

    has_qs = "quiet_hours_start" in updates
    has_qe = "quiet_hours_end" in updates
    if has_qs or has_qe:
        qs_val = updates.get("quiet_hours_start", merged.get("quiet_hours_start"))
        qe_val = updates.get("quiet_hours_end", merged.get("quiet_hours_end"))
        if (qs_val is None) != (qe_val is None):
            raise ValueError("Both quiet_hours_start and quiet_hours_end must be set or cleared together.")
        if qs_val is not None and qe_val is not None:
            if (
                not isinstance(qs_val, int)
                or isinstance(qs_val, bool)
                or not isinstance(qe_val, int)
                or isinstance(qe_val, bool)
                or not (0 <= qs_val <= 23 and 0 <= qe_val <= 23)
            ):
                raise ValueError("Quiet hours must be integer hours in [0, 23].")
        merged["quiet_hours_start"] = qs_val
        merged["quiet_hours_end"] = qe_val

    if "timezone_offset_minutes" in updates and updates["timezone_offset_minutes"] is not None:
        tz_off = updates["timezone_offset_minutes"]
        if not isinstance(tz_off, int) or isinstance(tz_off, bool) or not (-720 <= tz_off <= 840):
            raise ValueError("timezone_offset_minutes must be an integer between -720 and 840.")
        merged["timezone_offset_minutes"] = tz_off

    if "revision_cadence_days" in updates:
        rc = updates["revision_cadence_days"]
        if rc is not None:
            if not isinstance(rc, int) or isinstance(rc, bool) or not (1 <= rc <= 30):
                raise ValueError("revision_cadence_days must be null or an integer between 1 and 30.")
        merged["revision_cadence_days"] = rc

    if "allow_voice_checkins" in updates and updates["allow_voice_checkins"] is not None:
        merged["allow_voice_checkins"] = bool(updates["allow_voice_checkins"])

    mode_str = merged["preferred_interaction_mode"]
    opt_label = "enabled" if merged["proactive_opt_in"] else "paused"
    summary = (
        f"Proactive guidance {opt_label} ({merged['proactive_frequency']}), "
        f"mode={mode_str}, window={merged['preferred_learning_window']}"
    )
    if merged["quiet_hours_start"] is not None:
        summary += f", quiet={merged['quiet_hours_start']:02d}:00-{merged['quiet_hours_end']:02d}:00"

    await PersonalTeacherMemoryService.upsert_memory(
        session,
        student_id=student_id,
        memory_type=PROACTIVE_PREF_MEMORY_TYPE,
        memory_key=PROACTIVE_PREF_MEMORY_KEY,
        title="Proactive Companion Preferences",
        summary=summary,
        modality=mode_str,
        evidence_status="verified",
        confidence_score=1.0,
        source="student_corrected",
        is_active=1,
        metadata=merged,
        expires_at=ref_now + timedelta(days=3650),
        now=ref_now,
    )
    return await get_student_proactive_preferences(
        session,
        student_id=student_id,
        fallback_language=fallback_language,
        now=ref_now,
    )


async def get_proactive_feedback_summary(
    session: AsyncSession,
    *,
    student_id: str,
) -> Dict[str, Any]:
    row = (
        await session.execute(
            select(StudentLearningMemory).where(
                StudentLearningMemory.student_id == student_id,
                StudentLearningMemory.memory_type == PROACTIVE_FEEDBACK_MEMORY_TYPE,
                StudentLearningMemory.memory_key == PROACTIVE_FEEDBACK_MEMORY_KEY,
                StudentLearningMemory.is_active == 1,
            )
        )
    ).scalar_one_or_none()
    meta = _parse_json_dict(row.metadata_json if row else None)
    by_type = meta.get("by_type") if isinstance(meta.get("by_type"), dict) else {}
    return {
        "total_accepted": int(meta.get("total_accepted") or 0),
        "total_deferred": int(meta.get("total_deferred") or 0),
        "total_dismissed": int(meta.get("total_dismissed") or 0),
        "total_completed": int(meta.get("total_completed") or 0),
        "by_type": by_type,
        "last_feedback_at": meta.get("last_feedback_at"),
    }


async def record_proactive_interaction_feedback(
    session: AsyncSession,
    *,
    student_id: str,
    action: str,  # "accepted" | "deferred" | "dismissed" | "completed"
    opportunity_type: str,
    topic_id: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Track student response to proactive invitations cleanly so future prioritization
    can honor repeated dismissals without inventing mastery or altering consent flags.
    """
    if action not in ("accepted", "deferred", "dismissed", "completed"):
        raise ValueError(f"Unsupported proactive feedback action: {action}")
    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    opp_key = str(opportunity_type or "general")[:40]
    current = await get_proactive_feedback_summary(session, student_id=student_id)
    by_type = dict(current.get("by_type") or {})
    entry = dict(by_type.get(opp_key) or {"accepted": 0, "deferred": 0, "dismissed": 0, "completed": 0})
    entry[action] = int(entry.get(action) or 0) + 1
    by_type[opp_key] = entry

    total_acc = int(current.get("total_accepted") or 0) + (1 if action == "accepted" else 0)
    total_def = int(current.get("total_deferred") or 0) + (1 if action == "deferred" else 0)
    total_dis = int(current.get("total_dismissed") or 0) + (1 if action == "dismissed" else 0)
    total_cmp = int(current.get("total_completed") or 0) + (1 if action == "completed" else 0)

    meta = {
        "total_accepted": total_acc,
        "total_deferred": total_def,
        "total_dismissed": total_dis,
        "total_completed": total_cmp,
        "by_type": {k: by_type[k] for k in sorted(by_type.keys())[:10]},
        "last_feedback_at": ref_now.isoformat(),
        "last_action": action,
        "last_type": opp_key,
    }
    await PersonalTeacherMemoryService.upsert_memory(
        session,
        student_id=student_id,
        memory_type=PROACTIVE_FEEDBACK_MEMORY_TYPE,
        memory_key=PROACTIVE_FEEDBACK_MEMORY_KEY,
        topic_id=topic_id,
        title="Proactive Guidance Acceptance Summary",
        summary=f"accepted={total_acc}, deferred={total_def}, dismissed={total_dis}, completed={total_cmp}",
        evidence_status="verified" if (total_acc + total_cmp) >= total_dis else "mixed",
        attempt_count=total_acc + total_def + total_dis,
        success_count=total_acc + total_cmp,
        failure_count=total_dis,
        confidence_score=min(1.0, 0.3 + 0.1 * (total_acc + total_def + total_dis)),
        source="observed",
        is_active=1,
        metadata=meta,
        expires_at=ref_now + timedelta(days=365),
        now=ref_now,
    )
    return meta


def _map_task_type_to_opportunity(task_type: str) -> str:
    return {
        "resume_quiz": "resume_quiz",
        "practice_misconception": "repeated_misconception",
        "revisit_weak_concept": "weak_concept",
        "revision_due": "retention_revision",
        "complete_milestone": "pending_milestone",
        "continue_goal": "goal_continuation",
    }.get(task_type, "goal_continuation")


def _feedback_priority_adjustment(
    feedback_summary: Optional[Dict[str, Any]],
    opp_type: str,
) -> float:
    if not isinstance(feedback_summary, dict):
        return 0.0
    by_type = feedback_summary.get("by_type") or {}
    entry = by_type.get(opp_type)
    if not isinstance(entry, dict):
        return 0.0
    acc = int(entry.get("accepted") or 0) + int(entry.get("completed") or 0)
    dis = int(entry.get("dismissed") or 0)
    if dis >= 2 and dis > acc:
        return -min(12.0, float((dis - acc) * 4))
    if acc >= 2 and acc > dis:
        return min(4.0, float((acc - dis) * 1.5))
    return 0.0


def detect_proactive_opportunities(
    *,
    student_id: str,
    knowledge_profile: Optional[Dict[str, Any]] = None,
    goal_summary: Optional[Dict[str, Any]] = None,
    pending_activity: Optional[Dict[str, Any]] = None,
    active_mock_exam: Optional[Dict[str, Any]] = None,
    open_tasks: Optional[List[Dict[str, Any]]] = None,
    exam_readiness: Optional[Dict[str, Any]] = None,
    continuity_summary: Optional[Dict[str, Any]] = None,
    outcome_report: Optional[Dict[str, Any]] = None,
    feedback_summary: Optional[Dict[str, Any]] = None,
    now: Optional[datetime] = None,
) -> List[ProactiveOpportunity]:
    """
    Deterministically detect and deduplicate verified proactive learning opportunities.
    Strict invariants:
      - Never surfaces already-mastered (`strong` & non-revision-due) topics.
      - Never flags inactivity alone as struggling or struggling-urgency.
      - Never generates speculative recommendations from a single uncertain attempt.
    """
    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    default_exp = (ref_now + timedelta(days=DEFAULT_OPPORTUNITY_EXPIRY_DAYS)).isoformat()
    kp = knowledge_profile or {}
    gs = goal_summary or {}
    tasks = open_tasks or []

    # Index open runtime tasks cleanly for linkage
    task_by_type_topic: Dict[tuple[str, Optional[str]], Dict[str, Any]] = {}
    for t in tasks:
        if isinstance(t, dict) and t.get("task_id"):
            opp_t = _map_task_type_to_opportunity(str(t.get("task_type") or ""))
            task_by_type_topic[(opp_t, t.get("topic_id"))] = t

    strong_ids = {
        s.get("topic_id")
        for s in (kp.get("strong_topics") or [])
        if isinstance(s, dict) and s.get("topic_id")
    }
    revision_due_ids = {
        r.get("topic_id")
        for r in (kp.get("revision_due_topics") or [])
        if isinstance(r, dict) and r.get("topic_id")
    }

    candidates: Dict[tuple[str, Optional[str]], ProactiveOpportunity] = {}

    def _register(opp: ProactiveOpportunity) -> None:
        key = (opp.opportunity_type, opp.topic_id)
        existing = candidates.get(key)
        if existing is None or opp.priority_score > existing.priority_score:
            candidates[key] = opp

    # 1. Unfinished in-progress quiz (highest verified immediate continuity signal)
    if isinstance(pending_activity, dict) and pending_activity.get("quiz_id"):
        tid = pending_activity.get("topic_id")
        linked = task_by_type_topic.get(("resume_quiz", tid))
        adj = _feedback_priority_adjustment(feedback_summary, "resume_quiz")
        diff = str(pending_activity.get("difficulty") or "easy")
        _register(
            ProactiveOpportunity(
                student_id=student_id,
                opportunity_type="resume_quiz",
                topic_id=tid,
                topic_title=pending_activity.get("topic_title") or "Active Quiz",
                plan_id=gs.get("plan_id"),
                goal_title=gs.get("title"),
                source_task_id=linked.get("task_id") if linked else None,
                evidence_refs=[f"quiz:{pending_activity.get('quiz_id')}"],
                priority_score=round(min(100.0, 95.0 + adj), 2),
                confidence=0.98,
                recommended_action="resume_activity",
                recommended_agent="EvaluationAgent",
                expires_at=(linked.get("expires_at") if linked else None) or default_exp,
                lifecycle_status=linked.get("status") if linked else "detected",
                why_recommended_en="You have an unfinished quiz question waiting for your answer or a quick hint.",
                why_recommended_te="మీరు మధ్యలో ఆపిన క్విజ్ ప్రశ్న సమాధానం లేదా సూచన కోసం వేచి ఉంది.",
                difficulty=diff,
                suggested_prompt_en="Let's continue my unfinished quiz question.",
                suggested_prompt_te="నేను మధ్యలో ఆపిన క్విజ్ ప్రశ్నను కొనసాగిద్దాం.",
            )
        )

    # 2. Interrupted / incomplete mock examination
    if isinstance(active_mock_exam, dict) and active_mock_exam.get("mock_id"):
        total_q = int(active_mock_exam.get("total_questions") or 1)
        answered_q = int(active_mock_exam.get("answered_count") or 0)
        if answered_q < total_q:
            adj = _feedback_priority_adjustment(feedback_summary, "resume_mock_exam")
            tid = active_mock_exam.get("current_topic_id")
            _register(
                ProactiveOpportunity(
                    student_id=student_id,
                    opportunity_type="resume_mock_exam",
                    topic_id=tid,
                    topic_title=active_mock_exam.get("title") or "Mock Exam",
                    plan_id=gs.get("plan_id"),
                    goal_title=gs.get("title"),
                    source_task_id=None,
                    evidence_refs=[f"mock:{active_mock_exam.get('mock_id')}"],
                    priority_score=round(min(100.0, 92.0 + adj), 2),
                    confidence=0.95,
                    recommended_action="resume_activity",
                    recommended_agent="EvaluationAgent",
                    expires_at=default_exp,
                    lifecycle_status="detected",
                    why_recommended_en=f"You completed {answered_q} of {total_q} questions in your active mock exam.",
                    why_recommended_te=f"మీ మాక్ పరీక్షలో {total_q} ప్రశ్నలకు {answered_q} పూర్తి చేశారు.",
                    difficulty="medium",
                    suggested_prompt_en="Let's resume my mock exam.",
                    suggested_prompt_te="నా మాక్ పరీక్షను కొనసాగిద్దాం.",
                )
            )

    # 3. Repeated verified misconceptions (occurrence >= 2)
    for rm in (kp.get("repeated_misconceptions") or [])[:3]:
        if not isinstance(rm, dict) or not rm.get("topic_id"):
            continue
        occ = int(rm.get("occurrence_count") or 0)
        if occ < 2:
            continue
        tid = rm["topic_id"]
        ttitle = rm.get("topic_title") or "Concept"
        linked = task_by_type_topic.get(("repeated_misconception", tid))
        adj = _feedback_priority_adjustment(feedback_summary, "repeated_misconception")
        _register(
            ProactiveOpportunity(
                student_id=student_id,
                opportunity_type="repeated_misconception",
                topic_id=tid,
                topic_title=ttitle,
                plan_id=gs.get("plan_id"),
                goal_title=gs.get("title"),
                source_task_id=linked.get("task_id") if linked else None,
                evidence_refs=[f"topic:{tid}", f"misconception_occ:{occ}"],
                priority_score=round(min(94.0, 88.0 + min(4.0, occ) + adj), 2),
                confidence=min(0.95, 0.65 + 0.1 * min(3, occ)),
                recommended_action="conceptual_explanation",
                recommended_agent="TeachingAgent",
                expires_at=(linked.get("expires_at") if linked else None) or default_exp,
                lifecycle_status=linked.get("status") if linked else "detected",
                why_recommended_en=f"The same confusion appeared {occ} times in {ttitle}; a focused refresher can clear it.",
                why_recommended_te=f"{ttitle} లో అదే సందేహం {occ} సార్లు కనిపించింది; చిన్న వివరణతో సరిచేద్దాం.",
                difficulty="easy",
                suggested_prompt_en=f"Help me clear my repeated confusion in {ttitle} step by step.",
                suggested_prompt_te=f"{ttitle} లో నా సందేహాన్ని దశలవారీగా స్పష్టంగా వివరించండి.",
            )
        )

    # 4. Verified declining mastery (only when sufficient evaluated attempts exist)
    for dt in (kp.get("declining_topics") or [])[:2]:
        if not isinstance(dt, dict) or not dt.get("topic_id"):
            continue
        tid = dt["topic_id"]
        ev_cnt = int(dt.get("evaluated_questions") or 0)
        if ev_cnt < 2:
            continue
        ttitle = dt.get("topic_title") or "Topic"
        adj = _feedback_priority_adjustment(feedback_summary, "declining_mastery")
        _register(
            ProactiveOpportunity(
                student_id=student_id,
                opportunity_type="declining_mastery",
                topic_id=tid,
                topic_title=ttitle,
                plan_id=gs.get("plan_id"),
                goal_title=gs.get("title"),
                source_task_id=None,
                evidence_refs=[f"topic:{tid}", f"evaluated:{ev_cnt}", "trend:declining"],
                priority_score=round(min(90.0, 84.0 + adj), 2),
                confidence=min(0.9, 0.55 + 0.08 * min(4, ev_cnt)),
                recommended_action="targeted_practice",
                recommended_agent="TeachingAgent",
                expires_at=default_exp,
                lifecycle_status="detected",
                why_recommended_en=f"Recent answers in {ttitle} dipped slightly; a quick guided check will stabilize it.",
                why_recommended_te=f"{ttitle} లో ఇటీవలి సమాధానాలు కొద్దిగా తగ్గాయి; త్వరగా బలపరుచుకుందాం.",
                difficulty="easy",
                suggested_prompt_en=f"Review {ttitle} with a short step-by-step refresher.",
                suggested_prompt_te=f"{ttitle} పై ఒక చిన్న దశలవారీ పునశ్చరణ చేయండి.",
            )
        )

    # 5. Verified weak topics (require >= 2 evaluated attempts so 1 attempt never feels nagging)
    for wt in (kp.get("weak_topics") or [])[:3]:
        if not isinstance(wt, dict) or not wt.get("topic_id"):
            continue
        tid = wt["topic_id"]
        if tid in strong_ids and tid not in revision_due_ids:
            continue
        ev_cnt = int(wt.get("evaluated_questions") or 0)
        linked = task_by_type_topic.get(("weak_concept", tid))
        if ev_cnt < 2 and linked is None:
            continue
        ttitle = wt.get("topic_title") or "Topic"
        adj = _feedback_priority_adjustment(feedback_summary, "weak_concept")
        _register(
            ProactiveOpportunity(
                student_id=student_id,
                opportunity_type="weak_concept",
                topic_id=tid,
                topic_title=ttitle,
                plan_id=gs.get("plan_id"),
                goal_title=gs.get("title"),
                source_task_id=linked.get("task_id") if linked else None,
                evidence_refs=[f"topic:{tid}", f"evaluated:{ev_cnt}", "status:weak"],
                priority_score=round(min(89.0, 82.0 + min(4.0, ev_cnt) + adj), 2),
                confidence=min(0.92, 0.5 + 0.1 * min(4, ev_cnt)),
                recommended_action="targeted_practice",
                recommended_agent="TeachingAgent",
                expires_at=(linked.get("expires_at") if linked else None) or default_exp,
                lifecycle_status=linked.get("status") if linked else "detected",
                why_recommended_en=f"Evidence from {ev_cnt} evaluated attempts shows {ttitle} needs foundational reinforcement.",
                why_recommended_te=f"{ev_cnt} ప్రశ్నల ఫలితాల ప్రకారం {ttitle} లో ప్రాథమిక బలోపేతం ఉపయోగకరంగా ఉంటుంది.",
                difficulty="easy",
                suggested_prompt_en=f"Let's strengthen my fundamentals in {ttitle}.",
                suggested_prompt_te=f"{ttitle} లో నా ప్రాథమిక అవగాహనను బలపరచండి.",
            )
        )

    # 6. Spaced repetition / retention gaps (genuine due revision, never mastered-without-due)
    for rt in (kp.get("revision_due_topics") or [])[:3]:
        if not isinstance(rt, dict) or not rt.get("topic_id"):
            continue
        tid = rt["topic_id"]
        ttitle = rt.get("topic_title") or "Revision Topic"
        linked = task_by_type_topic.get(("retention_revision", tid))
        adj = _feedback_priority_adjustment(feedback_summary, "retention_revision")
        _register(
            ProactiveOpportunity(
                student_id=student_id,
                opportunity_type="retention_revision",
                topic_id=tid,
                topic_title=ttitle,
                plan_id=gs.get("plan_id"),
                goal_title=gs.get("title"),
                source_task_id=linked.get("task_id") if linked else None,
                evidence_refs=[f"topic:{tid}", "revision_due:true"],
                priority_score=round(min(86.0, 77.0 + adj), 2),
                confidence=0.82,
                recommended_action="spaced_revision",
                recommended_agent="QuizAgent",
                expires_at=(linked.get("expires_at") if linked else None) or default_exp,
                lifecycle_status=linked.get("status") if linked else "detected",
                why_recommended_en=f"{ttitle} is scheduled for spaced recall to keep it fresh in memory.",
                why_recommended_te=f"{ttitle} ను గుర్తుంచుకోవడానికి పునశ్చరణ సమయం అయింది.",
                difficulty="easy",
                suggested_prompt_en=f"Give me a quick revision check on {ttitle}.",
                suggested_prompt_te=f"{ttitle} పై ఒక చిన్న పునశ్చరణ క్విజ్ ఇవ్వండి.",
            )
        )

    # 7. Outcome retention gaps (Phase J) when present and not already mastered without revision
    if isinstance(outcome_report, dict):
        for r_gap in (outcome_report.get("topics") or [])[:5]:
            if not isinstance(r_gap, dict) or not r_gap.get("topic_id"):
                continue
            tid = r_gap["topic_id"]
            stage = r_gap.get("assurance_stage")
            if stage == "needs_retention_check" and tid not in strong_ids:
                ttitle = r_gap.get("topic_title") or "Concept"
                adj = _feedback_priority_adjustment(feedback_summary, "retention_revision")
                _register(
                    ProactiveOpportunity(
                        student_id=student_id,
                        opportunity_type="retention_revision",
                        topic_id=tid,
                        topic_title=ttitle,
                        plan_id=gs.get("plan_id"),
                        goal_title=gs.get("title"),
                        source_task_id=None,
                        evidence_refs=[f"topic:{tid}", f"outcome:{stage}"],
                        priority_score=round(min(83.0, 74.0 + adj), 2),
                        confidence=0.76,
                        recommended_action="spaced_revision",
                        recommended_agent="QuizAgent",
                        expires_at=default_exp,
                        lifecycle_status="detected",
                        why_recommended_en=f"Checking recall on {ttitle} helps confirm lasting retention.",
                        why_recommended_te=f"{ttitle} ఎంతవరకు గుర్తుందో ఒక చిన్న ప్రశ్నతో సరిచూసుకుందాం.",
                        difficulty="medium",
                        suggested_prompt_en=f"Check how well I retained {ttitle}.",
                        suggested_prompt_te=f"{ttitle} నాకు ఎంతవరకు గుర్తుందో పరీక్షించండి.",
                    )
                )

    # 8. Pending learning milestone or active goal continuation (skip mastered milestone topics)
    if gs.get("has_active_goal") and gs.get("status") == "active":
        ms = gs.get("focus_milestone") or gs.get("next_milestone") or {}
        ms_tid = ms.get("topic_id") if isinstance(ms, dict) else None
        ms_title = ms.get("topic_title") if isinstance(ms, dict) else None
        if not (ms_tid and ms_tid in strong_ids and ms_tid not in revision_due_ids):
            linked = task_by_type_topic.get(("pending_milestone", ms_tid)) or task_by_type_topic.get(("goal_continuation", ms_tid))
            adj = _feedback_priority_adjustment(feedback_summary, "pending_milestone")
            gtitle = gs.get("title") or "Learning Goal"
            target_label = ms_title or gtitle
            _register(
                ProactiveOpportunity(
                    student_id=student_id,
                    opportunity_type="pending_milestone" if ms_tid else "goal_continuation",
                    topic_id=ms_tid,
                    topic_title=target_label,
                    plan_id=gs.get("plan_id"),
                    goal_title=gtitle,
                    source_task_id=linked.get("task_id") if linked else None,
                    evidence_refs=[f"plan:{gs.get('plan_id')}", f"milestones:{gs.get('completed_milestones', 0)}/{gs.get('total_milestones', 0)}"],
                    priority_score=round(min(84.0, 72.0 + adj), 2),
                    confidence=0.85,
                    recommended_action="milestone_step",
                    recommended_agent="StudyPlanner",
                    expires_at=(linked.get("expires_at") if linked else None) or default_exp,
                    lifecycle_status=linked.get("status") if linked else "detected",
                    why_recommended_en=f"Next milestone in your active goal '{gtitle}': {target_label}.",
                    why_recommended_te=f"మీ '{gtitle}' లక్ష్యంలో తదుపరి మైలురాయి: {target_label}.",
                    difficulty="easy",
                    suggested_prompt_en=f"Let's work on the next step for {target_label}.",
                    suggested_prompt_te=f"{target_label} పై తదుపరి మైలురాయిని పూర్తి చేద్దాం.",
                )
            )

    # 9. Active exam preparation gap (only when an active exam plan/readiness exists with unassessed syllabus)
    if isinstance(exam_readiness, dict) and gs.get("has_active_goal"):
        gap_topics = [
            t for t in (exam_readiness.get("topics") or [])
            if isinstance(t, dict)
            and t.get("topic_id")
            and t.get("topic_id") not in strong_ids
            and t.get("status") in ("weak", "not_started", "insufficient_evidence")
        ]
        if gap_topics:
            g0 = gap_topics[0]
            tid = g0["topic_id"]
            ttitle = g0.get("topic_title") or "Syllabus Chapter"
            adj = _feedback_priority_adjustment(feedback_summary, "exam_gap")
            _register(
                ProactiveOpportunity(
                    student_id=student_id,
                    opportunity_type="exam_gap",
                    topic_id=tid,
                    topic_title=ttitle,
                    plan_id=gs.get("plan_id"),
                    goal_title=gs.get("title"),
                    source_task_id=None,
                    evidence_refs=[f"exam_gap:{tid}"],
                    priority_score=round(min(80.0, 68.0 + adj), 2),
                    confidence=0.72,
                    recommended_action="exam_prep_step",
                    recommended_agent="StudyPlanner",
                    expires_at=default_exp,
                    lifecycle_status="detected",
                    why_recommended_en=f"{ttitle} still needs coverage toward your exam preparation goal.",
                    why_recommended_te=f"మీ పరీక్షా సన్నాహంలో {ttitle} ఇంకా పూర్తి చేయాల్సి ఉంది.",
                    difficulty="easy",
                    suggested_prompt_en=f"Help me cover {ttitle} for my exam prep.",
                    suggested_prompt_te=f"నా పరీక్షా సన్నాహం కోసం {ttitle} ను చదివించండి.",
                )
            )

    # 10. Continuity anchor / student-requested follow-up (when student explicitly left a valid active focus)
    if isinstance(continuity_summary, dict) and continuity_summary.get("last_learned_topic"):
        last_topic = str(continuity_summary["last_learned_topic"])
        # Only attach as follow-up if not already covered cleanly
        already_same_title = any(
            (o.topic_title or "").lower() == last_topic.lower() for o in candidates.values()
        )
        if not already_same_title and continuity_summary.get("attention_concept"):
            adj = _feedback_priority_adjustment(feedback_summary, "student_requested_followup")
            _register(
                ProactiveOpportunity(
                    student_id=student_id,
                    opportunity_type="student_requested_followup",
                    topic_id=None,
                    topic_title=last_topic,
                    plan_id=gs.get("plan_id"),
                    goal_title=gs.get("title"),
                    source_task_id=None,
                    evidence_refs=["continuity:attention_concept"],
                    priority_score=round(min(75.0, 65.0 + adj), 2),
                    confidence=0.7,
                    recommended_action="goal_followup",
                    recommended_agent="TeachingAgent",
                    expires_at=default_exp,
                    lifecycle_status="detected",
                    why_recommended_en=f"Follow up on '{last_topic}' where extra focus was noted last time.",
                    why_recommended_te=f"గత సెషన్‌లో గమనించిన '{last_topic}' పై తదుపరి అభ్యాసం కొనసాగించవచ్చు.",
                    difficulty="easy",
                    suggested_prompt_en=f"Let's follow up on {last_topic}.",
                    suggested_prompt_te=f"{last_topic} పై తదుపరి అభ్యాసం కొనసాగిద్దాం.",
                )
            )

    # 11. Event-driven open runtime LearningTasks (preserves Phase F scheduled/pending obligations)
    for t in tasks[:4]:
        if not isinstance(t, dict) or not t.get("task_id"):
            continue
        t_type = str(t.get("task_type") or "")
        opp_t = _map_task_type_to_opportunity(t_type)
        tid = t.get("topic_id")
        if tid and tid in strong_ids and opp_t != "retention_revision":
            continue
        if (opp_t, tid) in candidates:
            continue
        base_prio = float(t.get("priority") or 75.0)
        adj = _feedback_priority_adjustment(feedback_summary, opp_t)
        t_title = t.get("title_en") or t.get("title") or "Learning Task"
        reason_en = t.get("reason_en") or t.get("reason") or f"Scheduled learning activity: {t_title}"
        reason_te = t.get("reason_te") or t.get("reason") or reason_en
        _register(
            ProactiveOpportunity(
                student_id=student_id,
                opportunity_type=opp_t,
                topic_id=tid,
                topic_title=t_title,
                plan_id=t.get("plan_id") or gs.get("plan_id"),
                goal_title=gs.get("title"),
                source_task_id=t["task_id"],
                evidence_refs=[f"task:{t['task_id']}", f"task_type:{t_type}"],
                priority_score=round(min(96.0, max(10.0, base_prio + adj)), 2),
                confidence=0.85,
                recommended_action=(
                    "spaced_revision"
                    if opp_t == "retention_revision"
                    else "resume_activity"
                    if opp_t == "resume_quiz"
                    else "targeted_practice"
                ),
                recommended_agent=str(t.get("recommended_agent") or "TeachingAgent"),
                expires_at=t.get("expires_at") or default_exp,
                lifecycle_status=str(t.get("status") or "pending"),
                why_recommended_en=reason_en,
                why_recommended_te=reason_te,
                difficulty=t.get("difficulty") or "easy",
                suggested_prompt_en=f"Let's work on {t_title}.",
                suggested_prompt_te=f"{t_title} పై అభ్యాసం చేద్దాం.",
            )
        )

    ranked = sorted(
        candidates.values(),
        key=lambda o: (-o.priority_score, -o.confidence, o.opportunity_type, o.topic_id or ""),
    )
    return ranked


async def decide_proactive_intervention(
    session: Optional[AsyncSession],
    *,
    student_id: str,
    opportunities: List[ProactiveOpportunity],
    preferences: Dict[str, Any],
    in_active_turn: bool = False,
    language: str = "en-IN",
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Choose whether to surface a proactive recommendation, wait, or take no action.
    Respects student opt-out, quiet periods, active learning turns, and dismiss/snooze cooldowns.
    """
    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    te = bool(language and language.lower().startswith("te"))
    opt_in = bool(preferences.get("proactive_opt_in", True))
    freq = str(preferences.get("proactive_frequency") or "balanced")
    mode = str(preferences.get("preferred_interaction_mode") or "mixed")
    quiet_now = is_in_quiet_period(ref_now, preferences)
    in_window = is_in_preferred_learning_window(ref_now, preferences)

    if not opt_in:
        return {
            "decision_mode": "no_action",
            "should_surface": False,
            "suppression_reason": "opted_out",
            "primary_opportunity": None,
            "secondary_opportunities": [],
            "opportunities_considered_count": len(opportunities),
            "max_tasks_to_surface": 0,
            "in_quiet_period": quiet_now,
            "in_preferred_window": in_window,
            "proactive_opt_in": False,
            "proactive_frequency": freq,
            "preferred_interaction_mode": mode,
            "status_note": (
                "ప్రోయాక్టివ్ సూచనలు నిలిపివేయబడ్డాయి — మీరు ఎప్పుడైనా అడగవచ్చు."
                if te
                else "Proactive suggestions are paused per your settings — ask anytime."
            ),
        }

    if in_active_turn:
        return {
            "decision_mode": "wait",
            "should_surface": False,
            "suppression_reason": "active_learning_in_progress",
            "primary_opportunity": None,
            "secondary_opportunities": [],
            "opportunities_considered_count": len(opportunities),
            "max_tasks_to_surface": 0,
            "in_quiet_period": quiet_now,
            "in_preferred_window": in_window,
            "proactive_opt_in": True,
            "proactive_frequency": freq,
            "preferred_interaction_mode": mode,
            "status_note": None,
        }

    if quiet_now:
        primary_dict = asdict(opportunities[0]) if opportunities else None
        if primary_dict is not None:
            primary_dict["lifecycle_status"] = "waiting_quiet_period"
        return {
            "decision_mode": "wait",
            "should_surface": False,
            "suppression_reason": "quiet_period",
            "primary_opportunity": None,
            "secondary_opportunities": [],
            "opportunities_considered_count": len(opportunities),
            "max_tasks_to_surface": 0,
            "in_quiet_period": True,
            "in_preferred_window": in_window,
            "proactive_opt_in": True,
            "proactive_frequency": freq,
            "preferred_interaction_mode": mode,
            "status_note": (
                "ప్రశాంత సమయం (Quiet hours) అమల్లో ఉంది — మీరు అడిగే వరకు నేను వేచి ఉంటాను."
                if te
                else "Quiet hours active — I'll wait until you're ready to continue."
            ),
        }

    # Check snoozed/dismissed task cooldowns in DB cleanly
    active_snooze_topics: set[Optional[str]] = set()
    recent_dismissed_topics: set[Optional[str]] = set()
    any_recent_dismiss = False
    if session is not None:
        cutoff = ref_now - timedelta(
            hours=LOW_FREQUENCY_COOLDOWN_HOURS if freq == "low" else DISMISS_COOLDOWN_HOURS
        )
        rows = (
            await session.execute(
                select(LearningTask)
                .where(LearningTask.student_id == student_id)
                .order_by(desc(LearningTask.updated_at))
                .limit(20)
            )
        ).scalars().all()
        for row in rows:
            snoozed_until = _ensure_utc(row.snoozed_until)
            dismissed_at = _ensure_utc(row.dismissed_at)
            if snoozed_until is not None and snoozed_until > ref_now and row.status in ("pending", "scheduled", "active"):
                active_snooze_topics.add(row.topic_id)
            if row.status == "dismissed" and dismissed_at is not None and dismissed_at >= cutoff:
                recent_dismissed_topics.add(row.topic_id)
                any_recent_dismiss = True

    if freq == "low" and any_recent_dismiss and not any(o.opportunity_type in ("resume_quiz", "resume_mock_exam") for o in opportunities):
        return {
            "decision_mode": "wait",
            "should_surface": False,
            "suppression_reason": "cooldown_respected",
            "primary_opportunity": None,
            "secondary_opportunities": [],
            "opportunities_considered_count": len(opportunities),
            "max_tasks_to_surface": 0,
            "in_quiet_period": False,
            "in_preferred_window": in_window,
            "proactive_opt_in": True,
            "proactive_frequency": freq,
            "preferred_interaction_mode": mode,
            "status_note": (
                "తక్కువ సూచనల మోడ్: ఇటీవలి విరామం తర్వాత తదుపరి సమయంలో గుర్తు చేస్తాను."
                if te
                else "Low-frequency mode: giving you space before suggesting again."
            ),
        }

    # Filter out currently snoozed/recently-dismissed topic suggestions (except immediate in-progress quiz/exam)
    eligible: List[ProactiveOpportunity] = []
    for o in opportunities:
        if o.opportunity_type not in ("resume_quiz", "resume_mock_exam"):
            if o.topic_id in active_snooze_topics or o.topic_id in recent_dismissed_topics:
                continue
            if o.source_task_id is None and freq == "low" and o.confidence < 0.78:
                continue
        eligible.append(o)

    if not eligible:
        return {
            "decision_mode": "no_action" if not opportunities else "wait",
            "should_surface": False,
            "suppression_reason": "cooldown_respected" if opportunities else "no_verified_opportunity",
            "primary_opportunity": None,
            "secondary_opportunities": [],
            "opportunities_considered_count": len(opportunities),
            "max_tasks_to_surface": 0,
            "in_quiet_period": False,
            "in_preferred_window": in_window,
            "proactive_opt_in": True,
            "proactive_frequency": freq,
            "preferred_interaction_mode": mode,
            "status_note": None,
        }

    def _serialize_opp(o: ProactiveOpportunity, status_override: str = "surfacing") -> Dict[str, Any]:
        return {
            "opportunity_type": o.opportunity_type,
            "topic_id": o.topic_id,
            "topic_title": o.topic_title,
            "plan_id": o.plan_id,
            "goal_title": o.goal_title,
            "source_task_id": o.source_task_id,
            "evidence_refs": o.evidence_refs[:4],
            "priority_score": o.priority_score,
            "confidence": o.confidence,
            "recommended_action": o.recommended_action,
            "recommended_agent": o.recommended_agent,
            "expires_at": o.expires_at,
            "lifecycle_status": status_override,
            "why_recommended": o.why_recommended_te if te else o.why_recommended_en,
            "why_recommended_en": o.why_recommended_en,
            "why_recommended_te": o.why_recommended_te,
            "difficulty": o.difficulty,
            "suggested_prompt": o.suggested_prompt_te if te else o.suggested_prompt_en,
        }

    primary = _serialize_opp(eligible[0], "surfacing")
    max_secondary = 0 if freq == "low" else 1
    secondary = [_serialize_opp(o, "queued") for o in eligible[1 : 1 + max_secondary]]
    max_tasks = 1 if freq == "low" else 2

    return {
        "decision_mode": "suggest",
        "should_surface": True,
        "suppression_reason": None,
        "primary_opportunity": primary,
        "secondary_opportunities": secondary,
        "opportunities_considered_count": len(opportunities),
        "max_tasks_to_surface": max_tasks,
        "in_quiet_period": False,
        "in_preferred_window": in_window,
        "proactive_opt_in": True,
        "proactive_frequency": freq,
        "preferred_interaction_mode": mode,
        "status_note": primary["why_recommended"],
    }


def record_proactive_decision_telemetry(
    telemetry_sink: Optional[Any],
    *,
    student_id: str,
    decision: Dict[str, Any],
    correlation_id: Optional[str] = None,
) -> None:
    """
    Emit privacy-safe structured telemetry for proactive companion decisions.
    Never logs prompts, transcripts, student names, or answers.
    """
    primary = decision.get("primary_opportunity") or {}
    payload = {
        "event": "proactive_companion_decision",
        "student_ref": _hash_student_ref(student_id),
        "decision_mode": decision.get("decision_mode"),
        "should_surface": bool(decision.get("should_surface")),
        "suppression_reason": decision.get("suppression_reason"),
        "opportunity_type": primary.get("opportunity_type") if isinstance(primary, dict) else None,
        "priority_score": primary.get("priority_score") if isinstance(primary, dict) else None,
        "in_quiet_period": bool(decision.get("in_quiet_period")),
        "proactive_frequency": decision.get("proactive_frequency"),
        "correlation_id": correlation_id,
    }
    if telemetry_sink is not None and hasattr(telemetry_sink, "record_event"):
        try:
            telemetry_sink.record_event(
                "proactive_companion_decision",
                component="proactive_companion",
                outcome="ok",
                attributes=payload,
            )
        except Exception:
            pass
    logger.info(
        "[PROACTIVE_DECISION] student_ref=%s mode=%s opp=%s suppress=%s quiet=%s",
        payload["student_ref"],
        payload["decision_mode"],
        payload["opportunity_type"],
        payload["suppression_reason"],
        payload["in_quiet_period"],
    )


async def build_compact_turn_proactive_context(
    session: AsyncSession,
    *,
    student_id: str,
    fallback_language: str = "te-IN",
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Build a fast, bounded per-turn proactive context dict (zero LLM calls) for
    MasterOrchestrator and downstream agents to respect quiet hours, opt-out,
    and preferred interaction modality during the turn.
    """
    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    prefs = await get_student_proactive_preferences(
        session,
        student_id=student_id,
        fallback_language=fallback_language,
        now=ref_now,
    )
    return {
        "proactive_opt_in": bool(prefs.get("proactive_opt_in", True)),
        "proactive_frequency": prefs.get("proactive_frequency", "balanced"),
        "preferred_interaction_mode": prefs.get("preferred_interaction_mode", "mixed"),
        "preferred_learning_window": prefs.get("preferred_learning_window", "anytime"),
        "in_quiet_period": bool(prefs.get("in_quiet_period", False)),
        "allow_voice_checkins": bool(prefs.get("allow_voice_checkins", True)),
    }
