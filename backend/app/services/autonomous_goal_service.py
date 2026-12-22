"""
Autonomous Goal Planning, Bounded Student Memory, and Tutor Self-Evaluation Service (Phase E).

Implements deterministic, auditable, student-scoped intelligence on top of the existing
StudyPlan / StudyMilestone / KnowledgeProfile / LearnerMemory architecture with zero
schema migrations and zero unnecessary LLM calls:
  1. Autonomous Learning Goals & Milestone Decomposition/Tracking (idempotent, consent-aware)
  2. Bounded Long-Term Relevant Student Memory Retrieval (no cross-student leakage, no raw PII)
  3. Tutor Self-Evaluation & Strategy Switching (never repeats failing explanations)
  4. Auditable Multi-Agent Autonomous Next-Action Decisions
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.curriculum import Subject, Topic
from backend.app.db.models.student import Student
from backend.app.db.models.study_plan import StudyMilestone, StudyPlan
from backend.app.services.curriculum_service import CurriculumService
from backend.app.services.knowledge_profile_service import KnowledgeProfileService

# Ordered distinct pedagogical strategies so TeachingAgent adapts when a student stays confused
TEACHING_STRATEGIES: Tuple[str, ...] = (
    "standard_conceptual",
    "analogical_realworld",
    "worked_example_scaffold",
    "socratic_micro_check",
)

# Bounded in-memory strategy cache per (student_id, session_id) avoiding any DB schema or latency column abuse
_LAST_STRATEGY_CACHE: Dict[str, str] = {}
_LAST_STRATEGY_MAX_ENTRIES = 500


def record_last_teaching_strategy(student_id: Optional[str], session_id: Optional[str], strategy: Optional[str]) -> None:
    if not student_id or not session_id or strategy not in TEACHING_STRATEGIES:
        return
    key = f"{student_id}:{session_id}"
    if key in _LAST_STRATEGY_CACHE:
        _LAST_STRATEGY_CACHE.pop(key, None)
    _LAST_STRATEGY_CACHE[key] = strategy
    while len(_LAST_STRATEGY_CACHE) > _LAST_STRATEGY_MAX_ENTRIES:
        oldest_key = next(iter(_LAST_STRATEGY_CACHE))
        _LAST_STRATEGY_CACHE.pop(oldest_key, None)


def get_last_teaching_strategy(
    student_id: Optional[str],
    session_id: Optional[str],
    *,
    prior_teach_turns: int = 0,
) -> Optional[str]:
    if student_id and session_id:
        cached = _LAST_STRATEGY_CACHE.get(f"{student_id}:{session_id}")
        if cached in TEACHING_STRATEGIES:
            return cached
    if prior_teach_turns >= 1:
        idx = min(prior_teach_turns - 1, len(TEACHING_STRATEGIES) - 1)
        return TEACHING_STRATEGIES[idx]
    return None

# Strictly calibrated completion gate: matches KnowledgeProfileService strong threshold
# so 1 lucky answer can NEVER mark a learning milestone complete.
MILESTONE_COMPLETION_MIN_CONFIDENCE = 0.5
MILESTONE_COMPLETION_MIN_QUESTIONS = 3

_GOAL_INTENT_RE = re.compile(
    r"\b("
    r"(?:my|set|create|make|start|update)\s+(?:a\s+|new\s+)?(?:learning\s+|study\s+)?goal"
    r"|i\s+want\s+to\s+(?:master|learn|complete|finish|prepare\s+for)"
    r"|help\s+me\s+(?:master|prepare\s+for|complete)\s+.+\s+in\s+\d+\s+(?:day|days|week|weeks)"
    r"|goal\s*:"
    r")\b",
    re.IGNORECASE,
)
_GOAL_TELUGU_MARKERS = (
    "నా లక్ష్యం",
    "అధ్యయన లక్ష్యం",
    "లక్ష్యం సెట్",
    "లక్ష్యంగా",
)
_GOAL_CONFIRM_RE = re.compile(
    r"\b(confirm(?:\s+my)?\s+(?:goal|plan)|start\s+(?:the\s+|my\s+)?(?:learning\s+)?(?:goal|plan)|yes,?\s+activate\s+(?:the\s+)?plan)\b",
    re.IGNORECASE,
)
_GOAL_CONFIRM_TELUGU_MARKERS = (
    "లక్ష్యం ప్రారంభించు",
    "ప్లాన్ ప్రారంభించు",
    "ప్లాన్ అంగీకరిస్తున్నాను",
)
_DAYS_RE = re.compile(r"\bin\s+(\d{1,2})\s+(day|days|week|weeks)\b", re.IGNORECASE)

_CONFUSION_SIGNALS_RE = re.compile(
    r"\b("
    r"still\s+confused|confused|did\s*not\s+understand|didn'?t\s+understand|"
    r"don'?t\s+understand|do\s+not\s+understand|don'?t\s+get\s+it|"
    r"makes\s+no\s+sense|still\s+stuck|explain\s+differently|"
    r"another\s+way|different\s+way|simpler\s+way|lost\s+me|not\s+clear"
    r")\b",
    re.IGNORECASE,
)
_CONFUSION_TELUGU_MARKERS = (
    "అర్థం కాలేదు",
    "అర్థం కావడం లేదు",
    "వేరే విధంగా",
    "మళ్ళీ వేరేలా",
    "గందరగోళంగా",
    "ఇంకా స్పష్టంగా",
)


def _normalize_title_key(title: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\u0C00-\u0C7F]+", " ", (title or "").lower()).strip()
    return re.sub(r"\s+", " ", cleaned)[:100]


def is_goal_confirmation_message(text: Optional[str]) -> bool:
    if not text:
        return False
    if _GOAL_CONFIRM_RE.search(text):
        return True
    return any(m in text for m in _GOAL_CONFIRM_TELUGU_MARKERS)


def detect_confusion_signal(text: Optional[str]) -> bool:
    if not text:
        return False
    if _CONFUSION_SIGNALS_RE.search(text):
        return True
    return any(m in text for m in _CONFUSION_TELUGU_MARKERS)


def parse_goal_request(user_message: Optional[str]) -> Dict[str, Any]:
    """Deterministically parse whether a student turn declares a structured learning goal."""
    text = (user_message or "").strip()
    if not text:
        return {"is_goal_request": False}

    is_te = any(m in text for m in _GOAL_TELUGU_MARKERS)
    is_en = bool(_GOAL_INTENT_RE.search(text))
    if not (is_te or is_en):
        return {"is_goal_request": False}

    target_days = 7
    m_days = _DAYS_RE.search(text)
    if m_days:
        qty = int(m_days.group(1))
        unit = m_days.group(2).lower()
        target_days = max(1, min(90, qty * (7 if unit.startswith("week") else 1)))

    # Extract concise clean title without time suffix noise
    title = re.sub(
        r"^(?:my\s+learning\s+goal\s+is\s+(?:to\s+)?|set\s+(?:a\s+)?(?:learning\s+|study\s+)?goal\s*(?:to|for|:)?\s*|i\s+want\s+to\s+)",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip(" .!?")
    title = re.sub(r"\s+in\s+\d{1,2}\s+(?:day|days|week|weeks)\b.*$", "", title, flags=re.IGNORECASE).strip(" .!?")
    if not title:
        title = "Personalized Learning Goal"
    if len(title) > 100:
        title = title[:97].rstrip() + "..."

    return {
        "is_goal_request": True,
        "goal_title": title,
        "target_days": target_days,
        "is_telugu": is_te,
    }


def select_next_teaching_strategy(
    *,
    previous_strategy: Optional[str] = None,
    confusion_detected: bool = False,
    loop_count: int = 0,
    eval_result: Optional[Dict[str, Any]] = None,
    repeated_misconception_count: int = 0,
    learning_preferences: Optional[Dict[str, Any]] = None,
    effective_strategies: Optional[List[str]] = None,
    ineffective_strategies: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Deterministic Tutor Self-Evaluation & Strategy Switching.

    Never picks the exact same strategy again when confusion, wrong answer, or
    repeated misconceptions indicate the prior explanation did not land, and prefers
    strategies with verified cross-session student effectiveness.
    """
    eval_incorrect = bool(
        isinstance(eval_result, dict)
        and (not eval_result.get("is_correct", True) or float(eval_result.get("score", 1.0) or 0.0) < 0.6)
    )
    struggle_signal = bool(
        confusion_detected
        or eval_incorrect
        or loop_count >= 1
        or repeated_misconception_count >= 2
    )

    prefs = learning_preferences or {}
    pref_style = str(prefs.get("explanation_style") or prefs.get("preferred_style") or "").lower()
    proven_good = [s for s in (effective_strategies or []) if s in TEACHING_STRATEGIES]
    proven_bad = {s for s in (ineffective_strategies or []) if s in TEACHING_STRATEGIES}

    prev = previous_strategy if previous_strategy in TEACHING_STRATEGIES else None
    if prev is None and loop_count >= 1:
        # Prior turn used default explanation before hitting remediation loop
        prev = "standard_conceptual"

    if struggle_signal:
        candidates = [
            s for s in proven_good
            if s != prev and s not in proven_bad
        ]
        if candidates:
            next_strategy = candidates[0]
            reason = (
                f"Switching from '{prev or 'standard_conceptual'}' to verified effective strategy '{next_strategy}' "
                "based on prior student evidence"
            )
        elif prev is not None:
            idx = TEACHING_STRATEGIES.index(prev)
            ordered_cycle = [
                TEACHING_STRATEGIES[(idx + offset) % len(TEACHING_STRATEGIES)]
                for offset in range(1, len(TEACHING_STRATEGIES))
            ]
            fresh_cycle = [s for s in ordered_cycle if s not in proven_bad]
            next_strategy = (fresh_cycle or ordered_cycle)[0]
            # Avoid wrapping straight back to standard when student still confused on 2nd attempt
            if next_strategy == "standard_conceptual":
                next_strategy = "socratic_micro_check"
            reason = (
                f"Switching strategy from '{prev}' to '{next_strategy}' because prior explanation did not resolve confusion"
                if confusion_detected
                else f"Switching strategy from '{prev}' to '{next_strategy}' after incorrect response or repeated mistake"
            )
        else:
            default_cand = "analogical_realworld" if "visual" in pref_style or "example" not in pref_style else "worked_example_scaffold"
            if default_cand in proven_bad:
                alt = next((s for s in TEACHING_STRATEGIES if s not in proven_bad and s != "standard_conceptual"), "socratic_micro_check")
                next_strategy = alt
            else:
                next_strategy = default_cand
            reason = f"Adopting adaptive strategy '{next_strategy}' to address confusion or repeated misconception"
        return {
            "effectiveness": "needs_strategy_switch",
            "confusion_detected": bool(confusion_detected or eval_incorrect),
            "previous_strategy": prev or "standard_conceptual",
            "recommended_strategy": next_strategy,
            "switched": True,
            "include_understanding_check": True,
            "reason": reason,
        }

    # No current confusion: honor proven effective strategy if available and not ineffective
    if proven_good:
        chosen = proven_good[0]
        return {
            "effectiveness": "effective",
            "confusion_detected": False,
            "previous_strategy": prev,
            "recommended_strategy": chosen,
            "switched": bool(prev and prev != chosen and prev in proven_bad),
            "include_understanding_check": True,
            "reason": f"Selecting verified effective teaching strategy '{chosen}' from student evidence",
        }

    if "step" in pref_style or "worked" in pref_style:
        initial = "worked_example_scaffold"
    elif "visual" in pref_style or "analog" in pref_style:
        initial = "analogical_realworld"
    elif "socratic" in pref_style:
        initial = "socratic_micro_check"
    else:
        initial = "standard_conceptual"

    if initial in proven_bad:
        initial = next((s for s in TEACHING_STRATEGIES if s not in proven_bad), "worked_example_scaffold")

    return {
        "effectiveness": "untested" if not eval_result else "effective",
        "confusion_detected": False,
        "previous_strategy": prev,
        "recommended_strategy": initial,
        "switched": False,
        "include_understanding_check": True,
        "reason": "Using preferred baseline instructional strategy with end-of-explanation check",
    }


def build_strategy_directive(strategy: str, *, include_understanding_check: bool = True) -> str:
    """Build concise pedagogical instructions corresponding to the selected teaching strategy."""
    directives = {
        "standard_conceptual": (
            "Strategy: STANDARD CONCEPTUAL — Give a crisp definition, state the verified rule/formula, "
            "and illustrate with one clear example."
        ),
        "analogical_realworld": (
            "Strategy: ANALOGICAL & INTUITIVE — Do NOT repeat textbook wording. Start with an everyday "
            "real-world analogy the student can visualize, then map it step-by-step to the concept."
        ),
        "worked_example_scaffold": (
            "Strategy: WORKED-EXAMPLE SCAFFOLD — Walk through one concrete numbered problem line-by-line, "
            "highlighting why each step follows from the previous step, before generalizing."
        ),
        "socratic_micro_check": (
            "Strategy: SOCRATIC MICRO-SCAFFOLD — Keep explanation to 2-3 short lines focused on the exact "
            "sticking point, then ask ONE gentle guiding sub-question to check understanding."
        ),
    }
    base = directives.get(strategy, directives["standard_conceptual"])
    if include_understanding_check and strategy != "socratic_micro_check":
        base += " End with a 1-sentence understanding check before moving to the next concept."
    return base


class AutonomousGoalService:
    """
    Deterministic service managing persistent StudyPlan / StudyMilestone lifecycles,
    milestone verification from KnowledgeProfileService, and bounded memory retrieval.
    """

    @staticmethod
    async def _find_aligned_topics_for_goal(
        session: AsyncSession,
        student: Student,
        *,
        explicit_topic_id: Optional[str] = None,
        topic_hint: Optional[str] = None,
        max_topics: int = 5,
    ) -> Tuple[Optional[Subject], List[Topic]]:
        """Resolve aligned curriculum topics strictly for the student's enrolled tier/grade/stream."""
        subjects = await CurriculumService.get_subjects(
            session=session,
            education_level=student.education_level,
            group_stream=student.group_stream,
        )
        subject_by_id = {s.id: s for s in subjects}

        prioritized_subject: Optional[Subject] = None
        prioritized_topic: Optional[Topic] = None

        if explicit_topic_id:
            aligned = await CurriculumService.validate_topic_alignment(
                session, student.id, explicit_topic_id
            )
            if aligned:
                prioritized_topic = await CurriculumService.get_topic_by_id(session, explicit_topic_id)
                if prioritized_topic and prioritized_topic.subject_id in subject_by_id:
                    prioritized_subject = subject_by_id[prioritized_topic.subject_id]
                elif prioritized_topic and prioritized_topic.subject:
                    prioritized_subject = prioritized_topic.subject

        hint_low = (topic_hint or "").lower()
        all_candidates: List[Tuple[Subject, Topic]] = []
        for subj in subjects:
            topics = await CurriculumService.get_topics(
                session=session,
                subject_id=subj.id,
                grade_or_year=student.grade_or_year,
            )
            topics.sort(key=lambda t: (t.chapter_number, t.chapter_title))
            for t in topics:
                all_candidates.append((subj, t))
                if not prioritized_topic and hint_low:
                    title_low = (t.chapter_title or "").lower()
                    if title_low in hint_low or any(
                        tok in title_low for tok in re.findall(r"[a-z]{4,}", hint_low)
                    ):
                        prioritized_topic = t
                        prioritized_subject = subj

        if not all_candidates and not prioritized_topic:
            return None, []

        if prioritized_subject is None:
            prioritized_subject = all_candidates[0][0]

        chosen: List[Topic] = []
        seen_ids = set()
        if prioritized_topic:
            chosen.append(prioritized_topic)
            seen_ids.add(prioritized_topic.id)

        for subj, t in all_candidates:
            if len(chosen) >= max_topics:
                break
            if subj.id == prioritized_subject.id and t.id not in seen_ids:
                chosen.append(t)
                seen_ids.add(t.id)

        for _subj, t in all_candidates:
            if len(chosen) >= max_topics:
                break
            if t.id not in seen_ids:
                chosen.append(t)
                seen_ids.add(t.id)

        return prioritized_subject, chosen

    @classmethod
    async def propose_or_create_goal(
        cls,
        session: AsyncSession,
        student: Student,
        *,
        title: str,
        target_days: int = 7,
        explicit_topic_id: Optional[str] = None,
        topic_hint: Optional[str] = None,
        auto_confirm: bool = False,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Idempotently create or reuse a curriculum-aligned StudyPlan + StudyMilestones.

        Consent safety:
        - If an existing matching active/paused plan exists, returns it without duplicating rows.
        - If another active plan already exists OR `auto_confirm` is False, stores the new
          plan as `status='paused'` (`awaiting_confirmation=True`) so active learning plans
          are never overwritten without student consent.
        """
        ref_now = now or datetime.now(timezone.utc)
        clean_title = (title or "Personalized Learning Goal").strip()[:100]
        bounded_days = max(1, min(90, int(target_days or 7)))

        subject, topics = await cls._find_aligned_topics_for_goal(
            session,
            student,
            explicit_topic_id=explicit_topic_id,
            topic_hint=topic_hint or clean_title,
        )
        if not subject or not topics:
            return {
                "created": False,
                "idempotent_reuse": False,
                "plan": None,
                "milestones": [],
                "requires_confirmation": False,
                "consent_status": "unavailable_curriculum",
                "reason": "No aligned curriculum topics found for the student's current grade and stream.",
            }

        # Idempotent lookup on normalized title within this student's plans
        existing_plans_res = await session.execute(
            select(StudyPlan)
            .where(
                StudyPlan.student_id == student.id,
                StudyPlan.status.in_(["active", "paused"]),
            )
            .order_by(desc(StudyPlan.created_at))
        )
        existing_plans = list(existing_plans_res.scalars().all())
        target_key = _normalize_title_key(clean_title)
        has_conflicting_active = any(p.status == "active" for p in existing_plans)

        for ep in existing_plans:
            if ep.subject_id == subject.id and _normalize_title_key(ep.title) == target_key:
                ms_res = await session.execute(
                    select(StudyMilestone)
                    .where(
                        StudyMilestone.plan_id == ep.id,
                        StudyMilestone.student_id == student.id,
                    )
                    .order_by(StudyMilestone.sequence_order.asc())
                )
                ms_rows = list(ms_res.scalars().all())
                return {
                    "created": False,
                    "idempotent_reuse": True,
                    "plan": ep,
                    "milestones": ms_rows,
                    "requires_confirmation": ep.status == "paused",
                    "consent_status": "confirmed" if ep.status == "active" else "awaiting_confirmation",
                    "reason": "Reused existing matching learning goal idempotently.",
                }

        plan_status = "active" if (auto_confirm and not has_conflicting_active) else "paused"
        plan = StudyPlan(
            id=f"plan_{uuid.uuid4().hex[:12]}",
            student_id=student.id,
            subject_id=subject.id,
            title=clean_title,
            start_date=ref_now.date(),
            target_exam_date=(ref_now + timedelta(days=bounded_days)).date(),
            status=plan_status,
            created_at=ref_now,
        )
        session.add(plan)
        await session.flush()

        milestones: List[StudyMilestone] = []
        total_m = len(topics)
        for idx, t in enumerate(topics, start=1):
            day_offset = max(1, round((bounded_days * idx) / total_m))
            ms = StudyMilestone(
                id=f"ms_{uuid.uuid4().hex[:12]}",
                plan_id=plan.id,
                student_id=student.id,
                topic_id=t.id,
                sequence_order=idx,
                target_completion_date=(ref_now + timedelta(days=day_offset)).date(),
                is_completed=0,
                completed_at=None,
            )
            session.add(ms)
            milestones.append(ms)
        await session.flush()

        return {
            "created": True,
            "idempotent_reuse": False,
            "plan": plan,
            "milestones": milestones,
            "requires_confirmation": plan_status == "paused",
            "consent_status": "confirmed" if plan_status == "active" else "awaiting_confirmation",
            "reason": (
                "Created active learning goal."
                if plan_status == "active"
                else "Prepared learning goal proposal awaiting student confirmation."
            ),
        }

    @staticmethod
    async def confirm_goal(
        session: AsyncSession,
        *,
        student_id: str,
        plan_id: Optional[str] = None,
    ) -> Optional[StudyPlan]:
        """
        Explicit student consent handler: activates a proposed (`paused`) StudyPlan
        and cleanly pauses any prior active plan for the same student (idempotent).
        """
        if plan_id:
            stmt = select(StudyPlan).where(
                StudyPlan.id == plan_id,
                StudyPlan.student_id == student_id,
            )
        else:
            stmt = (
                select(StudyPlan)
                .where(
                    StudyPlan.student_id == student_id,
                    StudyPlan.status == "paused",
                )
                .order_by(desc(StudyPlan.created_at))
                .limit(1)
            )
        plan = (await session.execute(stmt)).scalar_one_or_none()
        if not plan:
            return None

        if plan.status == "completed":
            return plan

        if plan.status != "active":
            other_active_res = await session.execute(
                select(StudyPlan).where(
                    StudyPlan.student_id == student_id,
                    StudyPlan.status == "active",
                    StudyPlan.id != plan.id,
                )
            )
            for other in other_active_res.scalars().all():
                other.status = "paused"
            plan.status = "active"
            await session.flush()

        return plan

    @staticmethod
    async def pause_goal(
        session: AsyncSession,
        *,
        student_id: str,
        plan_id: str,
    ) -> Optional[StudyPlan]:
        stmt = select(StudyPlan).where(
            StudyPlan.id == plan_id,
            StudyPlan.student_id == student_id,
        )
        plan = (await session.execute(stmt)).scalar_one_or_none()
        if not plan:
            return None
        if plan.status == "active":
            plan.status = "paused"
            await session.flush()
        return plan

    @staticmethod
    def _index_knowledge_profile(kp: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """Index all topic entries exposed by KnowledgeProfileService into a topic_id map."""
        indexed: Dict[str, Dict[str, Any]] = {}
        if not isinstance(kp, dict):
            return indexed
        for bucket in (
            "topics",
            "strong_topics",
            "weak_topics",
            "revision_due_topics",
            "insufficient_evidence_topics",
            "improving_topics",
            "declining_topics",
        ):
            for entry in (kp.get(bucket) or []):
                if isinstance(entry, dict) and entry.get("topic_id"):
                    indexed[str(entry["topic_id"])] = entry
        active_tp = kp.get("active_topic")
        if isinstance(active_tp, dict) and active_tp.get("topic_id"):
            indexed[str(active_tp["topic_id"])] = active_tp
        return indexed

    @classmethod
    async def _resolve_milestone_kp_entry(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        topic_id: str,
        kp_by_topic: Dict[str, Dict[str, Any]],
        now: datetime,
    ) -> Dict[str, Any]:
        entry = kp_by_topic.get(topic_id)
        if entry is None or "evaluated_questions" not in entry:
            entry = await KnowledgeProfileService.get_topic_mastery_profile(
                session,
                student_id=student_id,
                topic_id=topic_id,
                now=now,
            )
            kp_by_topic[topic_id] = entry
        return entry

    @staticmethod
    def _is_verified_mastery_complete(kp_entry: Dict[str, Any]) -> bool:
        status = kp_entry.get("status") or kp_entry.get("mastery_status")
        conf = float(kp_entry.get("confidence_score") or kp_entry.get("evidence_confidence") or 0.0)
        q_count = int(kp_entry.get("evaluated_questions") or kp_entry.get("evaluated_attempts") or 0)
        active_misc = int(kp_entry.get("active_misconception_count") or 0)
        return (
            status == "strong"
            and conf >= MILESTONE_COMPLETION_MIN_CONFIDENCE
            and q_count >= MILESTONE_COMPLETION_MIN_QUESTIONS
            and active_misc == 0
        )

    @classmethod
    async def build_goal_progress_summary(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        knowledge_profile: Optional[Dict[str, Any]] = None,
        now: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Build an honest, strictly student-scoped summary of the primary active goal
        (or latest proposed plan awaiting confirmation) reconciled against verified
        KnowledgeProfileService metrics.
        """
        ref_now = now or datetime.now(timezone.utc)
        plans_res = await session.execute(
            select(StudyPlan)
            .where(StudyPlan.student_id == student_id)
            .order_by(desc(StudyPlan.created_at))
        )
        plans = list(plans_res.scalars().all())
        if not plans:
            return None

        primary_plan = next((p for p in plans if p.status == "active"), None)
        if primary_plan is None:
            primary_plan = next((p for p in plans if p.status == "paused"), plans[0])

        ms_res = await session.execute(
            select(StudyMilestone, Topic)
            .join(Topic, StudyMilestone.topic_id == Topic.id)
            .where(
                StudyMilestone.plan_id == primary_plan.id,
                StudyMilestone.student_id == student_id,
            )
            .order_by(StudyMilestone.sequence_order.asc())
        )
        rows = list(ms_res.all())
        if not rows:
            return None

        kp = knowledge_profile
        if kp is None:
            kp = await KnowledgeProfileService.build_student_knowledge_profile(
                session=session,
                student_id=student_id,
                now=ref_now,
            )
        kp_by_topic = cls._index_knowledge_profile(kp)

        milestones_out: List[Dict[str, Any]] = []
        completed_count = 0
        next_milestone: Optional[Dict[str, Any]] = None
        struggling_milestone: Optional[Dict[str, Any]] = None
        revision_milestone: Optional[Dict[str, Any]] = None

        for ms, topic in rows:
            kp_entry = kp_by_topic.get(ms.topic_id) or {}
            mastery_status = kp_entry.get("status") or kp_entry.get("mastery_status") or "not_started"
            ev_conf = float(kp_entry.get("confidence_score") or kp_entry.get("evidence_confidence") or 0.0)
            active_misc = int(kp_entry.get("active_misconception_count") or 0)
            rep_misc = int(kp_entry.get("repeated_misconception_count") or 0)
            needs_rev = bool(kp_entry.get("needs_revision"))

            verified_complete = bool(ms.is_completed == 1) or cls._is_verified_mastery_complete(
                await cls._resolve_milestone_kp_entry(
                    session,
                    student_id=student_id,
                    topic_id=ms.topic_id,
                    kp_by_topic=kp_by_topic,
                    now=ref_now,
                )
            )
            if verified_complete:
                completed_count += 1

            kp_ref = kp_by_topic.get(ms.topic_id) or kp_entry
            mastery_status = kp_ref.get("status") or kp_ref.get("mastery_status") or mastery_status
            ev_conf = float(kp_ref.get("confidence_score") or kp_ref.get("evidence_confidence") or ev_conf)
            active_misc = int(kp_ref.get("active_misconception_count") or active_misc)
            rep_misc = int(kp_ref.get("repeated_misconception_count") or rep_misc)
            needs_rev = bool(kp_ref.get("needs_revision"))

            item = {
                "milestone_id": ms.id,
                "sequence_order": ms.sequence_order,
                "topic_id": ms.topic_id,
                "topic_title": topic.chapter_title,
                "target_completion_date": ms.target_completion_date.isoformat() if ms.target_completion_date else None,
                "is_completed": verified_complete,
                "mastery_status": mastery_status,
                "calibrated_mastery": kp_ref.get("calibrated_mastery"),
                "evidence_confidence": ev_conf,
                "needs_revision": needs_rev,
                "active_misconception_count": active_misc,
            }
            milestones_out.append(item)

            if not verified_complete:
                if next_milestone is None:
                    next_milestone = item
                if (mastery_status == "weak" or rep_misc >= 1 or active_misc >= 1) and struggling_milestone is None:
                    struggling_milestone = item
                if needs_rev and revision_milestone is None:
                    revision_milestone = item

        total_count = len(milestones_out)
        awaiting_confirmation = primary_plan.status == "paused"
        if awaiting_confirmation:
            next_action = "confirm_proposed_goal"
            focus_milestone = next_milestone or milestones_out[0]
        elif completed_count >= total_count:
            next_action = "goal_completed"
            focus_milestone = None
        elif struggling_milestone is not None:
            next_action = "remediate_milestone"
            focus_milestone = struggling_milestone
        elif revision_milestone is not None:
            next_action = "revise_milestone"
            focus_milestone = revision_milestone
        else:
            next_action = "advance_milestone"
            focus_milestone = next_milestone

        return {
            "plan_id": primary_plan.id,
            "subject_id": primary_plan.subject_id,
            "title": primary_plan.title,
            "status": primary_plan.status,
            "awaiting_confirmation": awaiting_confirmation,
            "start_date": primary_plan.start_date.isoformat() if primary_plan.start_date else None,
            "target_exam_date": primary_plan.target_exam_date.isoformat() if primary_plan.target_exam_date else None,
            "completed_milestones": completed_count,
            "total_milestones": total_count,
            "completion_ratio": round(completed_count / total_count, 3) if total_count else 0.0,
            "next_action": next_action,
            "focus_milestone": focus_milestone,
            "next_milestone": next_milestone,
            "milestones": milestones_out,
        }

    @classmethod
    async def reconcile_milestone_progress(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        evaluated_topic_id: Optional[str] = None,
        knowledge_profile: Optional[Dict[str, Any]] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Deterministically and idempotently reconcile StudyMilestone completion from
        verified KnowledgeProfile evidence. Zero fabrication, zero LLM calls.
        """
        ref_now = now or datetime.now(timezone.utc)
        plans_res = await session.execute(
            select(StudyPlan).where(
                StudyPlan.student_id == student_id,
                StudyPlan.status == "active",
            )
        )
        active_plans = list(plans_res.scalars().all())
        if not active_plans:
            return {"updated_milestones": [], "completed_plan_ids": []}

        kp = knowledge_profile
        if kp is None:
            kp = await KnowledgeProfileService.build_student_knowledge_profile(
                session=session,
                student_id=student_id,
                active_topic_id=evaluated_topic_id,
                now=ref_now,
            )
        kp_by_topic = cls._index_knowledge_profile(kp)

        updated_milestones: List[str] = []
        completed_plan_ids: List[str] = []
        for plan in active_plans:
            ms_res = await session.execute(
                select(StudyMilestone).where(
                    StudyMilestone.plan_id == plan.id,
                    StudyMilestone.student_id == student_id,
                )
            )
            milestones = list(ms_res.scalars().all())
            if not milestones:
                continue

            for ms in milestones:
                if ms.is_completed != 0:
                    continue
                if evaluated_topic_id and ms.topic_id != evaluated_topic_id and ms.topic_id not in kp_by_topic:
                    continue
                kp_entry = await cls._resolve_milestone_kp_entry(
                    session,
                    student_id=student_id,
                    topic_id=ms.topic_id,
                    kp_by_topic=kp_by_topic,
                    now=ref_now,
                )
                if cls._is_verified_mastery_complete(kp_entry):
                    ms.is_completed = 1
                    ms.completed_at = ref_now
                    updated_milestones.append(ms.id)

            if all(ms.is_completed == 1 for ms in milestones):
                plan.status = "completed"
                completed_plan_ids.append(plan.id)

        if updated_milestones or completed_plan_ids:
            await session.flush()

        return {
            "updated_milestones": updated_milestones,
            "completed_plan_ids": completed_plan_ids,
        }


def retrieve_relevant_student_memory(
    *,
    knowledge_profile: Optional[Dict[str, Any]] = None,
    goal_summary: Optional[Dict[str, Any]] = None,
    active_misconceptions: Optional[List[Dict[str, Any]]] = None,
    learning_preferences: Optional[Dict[str, Any]] = None,
    previous_teaching_strategy: Optional[str] = None,
    pending_tasks: Optional[List[Dict[str, Any]]] = None,
    last_meaningful_activity: Optional[Dict[str, Any]] = None,
    personal_memories: Optional[List[Dict[str, Any]]] = None,
    strategy_intelligence: Optional[Dict[str, Any]] = None,
    continuity_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Assemble a strictly bounded, privacy-safe relevant memory slice for agent execution.
    Never exposes raw student answers, secrets, or unbounded chat transcripts.
    """
    kp = knowledge_profile or {}
    weak = [
        {
            "topic_id": w.get("topic_id"),
            "topic_title": w.get("topic_title"),
            "mastery_status": w.get("mastery_status") or w.get("status"),
        }
        for w in (kp.get("weak_topics") or [])[:3]
        if w.get("topic_id")
    ]
    strong = [
        {
            "topic_id": s.get("topic_id"),
            "topic_title": s.get("topic_title"),
        }
        for s in (kp.get("strong_topics") or [])[:3]
        if s.get("topic_id")
    ]
    improving = [
        {
            "topic_id": im.get("topic_id"),
            "topic_title": im.get("topic_title"),
        }
        for im in (kp.get("improving_topics") or [])[:2]
        if im.get("topic_id")
    ]
    misc_source = active_misconceptions or (kp.get("repeated_misconceptions") or [])
    safe_miscs = [
        {
            "title": str(m.get("title") or m.get("concept_key") or "concept_gap")[:120],
            "category": m.get("category") or "conceptual_confusion",
            "occurrence_count": int(m.get("occurrence_count") or 1),
        }
        for m in misc_source[:3]
    ]
    safe_tasks = [
        {
            "task_id": t.get("task_id"),
            "task_type": t.get("task_type"),
            "topic_id": t.get("topic_id"),
            "recommended_agent": t.get("recommended_agent"),
            "priority": t.get("priority"),
        }
        for t in (pending_tasks or [])[:3]
        if isinstance(t, dict) and t.get("task_id")
    ]
    safe_personal = [
        {
            "memory_id": m.get("memory_id"),
            "memory_type": m.get("memory_type"),
            "topic_id": m.get("topic_id"),
            "title": str(m.get("title") or "")[:100],
            "summary": str(m.get("summary") or "")[:180],
            "evidence_status": m.get("evidence_status"),
            "strategy_name": m.get("strategy_name"),
        }
        for m in (personal_memories or [])[:4]
        if isinstance(m, dict) and m.get("summary")
    ]
    s_intel = strategy_intelligence or {}
    eff_strategies = [
        x.get("strategy")
        for x in (s_intel.get("effective_strategies") or [])
        if isinstance(x, dict) and x.get("strategy")
    ]
    ineff_strategies = [
        s for s in (s_intel.get("ineffective_strategies") or []) if isinstance(s, str)
    ]
    anchor = s_intel.get("continuity_anchor") if isinstance(s_intel.get("continuity_anchor"), dict) else None
    prefs = learning_preferences or {}
    focus_ms = (goal_summary or {}).get("focus_milestone") or (goal_summary or {}).get("next_milestone")

    # Role-specific bounded memory slices so each of the 7 agents receives only what it needs
    agent_slices: Dict[str, List[str]] = {
        "teaching_agent": [],
        "quiz_agent": [],
        "evaluation_agent": [],
        "study_planner": [],
        "student_mentor": [],
    }
    if anchor and anchor.get("summary"):
        agent_slices["teaching_agent"].append(f"Continuity: {str(anchor['summary'])[:150]}")
    if eff_strategies:
        agent_slices["teaching_agent"].append(f"Effective strategies observed: {', '.join(eff_strategies[:2])}")
    if ineff_strategies:
        agent_slices["teaching_agent"].append(f"Avoid repeating ineffective approach: {', '.join(ineff_strategies[:2])}")
    if s_intel.get("learning_pace"):
        agent_slices["teaching_agent"].append(f"Observed learning pace: {s_intel['learning_pace']}")
        agent_slices["study_planner"].append(f"Observed learning pace: {s_intel['learning_pace']}")
    if s_intel.get("preferred_modality"):
        agent_slices["teaching_agent"].append(f"Proven helpful modality: {s_intel['preferred_modality']}")
    for m in safe_personal:
        if m.get("memory_type") in ("learning_difficulty", "student_note"):
            agent_slices["teaching_agent"].append(m["summary"])
            agent_slices["evaluation_agent"].append(f"Prior recurring difficulty note: {m['summary']}")
            agent_slices["quiz_agent"].append(f"Target practice area: {m['summary']}")
    if strong:
        strong_names = ", ".join(str(s.get("topic_title") or "") for s in strong[:2] if s.get("topic_title"))
        if strong_names:
            agent_slices["quiz_agent"].append(f"Already strong in: {strong_names} (focus questions on unresolved concepts)")
            agent_slices["teaching_agent"].append(f"Skip re-teaching mastered basics in: {strong_names}")
            agent_slices["student_mentor"].append(f"Mastered strength: {strong_names}")
    if improving:
        imp_names = ", ".join(str(im.get("topic_title") or "") for im in improving if im.get("topic_title"))
        if imp_names:
            agent_slices["student_mentor"].append(f"Measurable recent improvement in: {imp_names}")
    if safe_tasks:
        agent_slices["study_planner"].append(f"Pending runtime focus task: {safe_tasks[0].get('task_type')}")

    return {
        "active_goal_title": (goal_summary or {}).get("title"),
        "active_goal_status": (goal_summary or {}).get("status"),
        "awaiting_goal_confirmation": bool((goal_summary or {}).get("awaiting_confirmation")),
        "completed_milestones": int((goal_summary or {}).get("completed_milestones") or 0),
        "total_milestones": int((goal_summary or {}).get("total_milestones") or 0),
        "next_milestone_topic_id": focus_ms.get("topic_id") if isinstance(focus_ms, dict) else None,
        "next_milestone_topic_title": focus_ms.get("topic_title") if isinstance(focus_ms, dict) else None,
        "weak_topics": weak,
        "strong_topics": strong,
        "improving_topics": improving,
        "active_misconceptions": safe_miscs,
        "pending_tasks": safe_tasks,
        "last_meaningful_activity": last_meaningful_activity,
        "personal_memories": safe_personal,
        "effective_strategies": eff_strategies,
        "ineffective_strategies": ineff_strategies,
        "recommended_effective_strategy": s_intel.get("recommended_effective_strategy"),
        "learning_pace": s_intel.get("learning_pace"),
        "preferred_modality": s_intel.get("preferred_modality"),
        "continuity_anchor": anchor,
        "continuity_context": continuity_context,
        "agent_slices": agent_slices,
        "preferred_language": prefs.get("preferred_language"),
        "preferred_style": prefs.get("explanation_style") or prefs.get("preferred_style"),
        "previous_teaching_strategy": previous_teaching_strategy or s_intel.get("last_delivered_strategy"),
    }


def choose_autonomous_next_action(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministic, auditable autonomous decision selector used across PerformanceAnalyst
    and MasterOrchestrator to drive next actions cleanly without unnecessary LLM calls.
    """
    goal_state = state.get("learning_goal_state") or {}
    eval_res = state.get("evaluation_result") or {}
    perf = state.get("performance_analysis") or {}
    self_eval = state.get("tutor_self_evaluation") or {}
    loop_count = int(state.get("loop_count", 0) or 0)
    max_loops = int(state.get("maximum_loop_count", 3) or 3)

    if goal_state.get("awaiting_confirmation"):
        return {
            "decision": "await_goal_confirmation",
            "reason": "Proposed learning plan requires explicit student confirmation before activation.",
            "evidence": "plan_status=paused",
            "requires_consent": True,
        }

    if isinstance(eval_res, dict) and eval_res and not eval_res.get("is_correct", True):
        if loop_count >= max_loops:
            return {
                "decision": "cap_remediation_pause",
                "reason": "Maximum remediation retry budget reached; pause automatic quizzing.",
                "evidence": f"loop_count={loop_count}",
                "requires_consent": False,
            }
        if perf.get("deeper_teaching_needed"):
            return {
                "decision": "switch_strategy_and_remediate",
                "reason": "Student needs deeper adaptive explanation with an alternative pedagogical strategy.",
                "evidence": f"strategy={self_eval.get('recommended_strategy', 'analogical_realworld')}",
                "requires_consent": False,
            }
        return {
            "decision": "evaluation_sufficient_skip_duplicate_teaching",
            "reason": "EvaluationAgent already delivered thorough explanation; avoid redundant TeachingAgent call.",
            "evidence": f"score={eval_res.get('score')}",
            "requires_consent": False,
        }

    next_act = goal_state.get("next_action")
    if next_act == "remediate_milestone":
        return {
            "decision": "target_weak_milestone",
            "reason": "Active goal milestone shows weak mastery or unresolved misconceptions.",
            "evidence": f"milestone_topic={(goal_state.get('focus_milestone') or {}).get('topic_id')}",
            "requires_consent": False,
        }
    if next_act == "revise_milestone":
        return {
            "decision": "schedule_milestone_revision",
            "reason": "Spaced repetition review is due for an active learning milestone.",
            "evidence": f"milestone_topic={(goal_state.get('focus_milestone') or {}).get('topic_id')}",
            "requires_consent": False,
        }
    if next_act == "goal_completed":
        return {
            "decision": "celebrate_goal_completion",
            "reason": "All curriculum milestones in active learning goal verified complete.",
            "evidence": f"{goal_state.get('completed_milestones')}/{goal_state.get('total_milestones')}",
            "requires_consent": False,
        }
    return {
        "decision": "continue_adaptive_progression",
        "reason": "Proceed along verified curriculum progression and adaptive difficulty.",
        "evidence": f"workflow={state.get('workflow', 'DIRECT_TEACHING')}",
        "requires_consent": False,
    }
