"""
Phase G — Persistent Personal AI Teacher Memory & Strategy Effectiveness Service.

Implements:
1. Deduplicated, student-isolated, expiry-aware long-term learning memory
2. Evidence-based teaching strategy effectiveness tracking (never assumes
   understanding merely because an explanation was delivered)
3. Evidence-calibrated personalization (pacing, modality, recurring difficulties)
4. Bounded relevance-based retrieval across days, weeks, and months
5. Cross-session continuity snapshot & resumption without repeating mastered lessons
6. Authorized memory inspection, correction, and deletion controls
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import and_, delete, desc, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.conversation import ConversationSession
from backend.app.db.models.curriculum import Topic
from backend.app.db.models.learning_runtime import LearningTask
from backend.app.db.models.personal_memory import (
    StudentLearningMemory,
    VALID_MEMORY_EVIDENCE_STATUSES,
    VALID_MEMORY_SOURCES,
    VALID_MEMORY_TYPES,
)
from backend.app.db.models.quiz import Quiz
from backend.app.db.session import get_session_dialect_name
from backend.app.services.observability import redact_sensitive_text
from backend.app.services.teaching_intelligence_service import (
    compute_strategy_evidence_metrics,
)

DEFAULT_CONTINUITY_TTL_DAYS = 90
DEFAULT_DIFFICULTY_TTL_DAYS = 60
DEFAULT_STRATEGY_TTL_DAYS = 180
MIN_PACE_EVIDENCE_OBSERVATIONS = 3
MIN_VERIFIED_STRATEGY_OBSERVATIONS = 2

_STRATEGY_TO_MODALITY: Dict[str, str] = {
    "standard_conceptual": "conceptual_overview",
    "analogical_realworld": "analogies_and_examples",
    "worked_example_scaffold": "worked_examples",
    "socratic_micro_check": "socratic_dialogue",
    "guided_practice": "guided_practice",
    "misconception_repair": "misconception_targeted",
    "revision_reinforcement": "spaced_reinforcement",
}

_MODALITY_LABELS_EN: Dict[str, str] = {
    "conceptual_overview": "concise conceptual explanations",
    "analogies_and_examples": "everyday analogies & examples",
    "worked_examples": "step-by-step worked examples",
    "socratic_dialogue": "guided step-by-step Socratic questions",
    "guided_practice": "scaffolded guided practice",
    "misconception_targeted": "targeted misconception correction",
    "spaced_reinforcement": "spaced revision reinforcement",
    "diagrams": "visual step-by-step diagrams",
}

_MODALITY_LABELS_TE: Dict[str, str] = {
    "conceptual_overview": "సులభమైన భావన వివరణలు",
    "analogies_and_examples": "నిజజీవిత ఉదాహరణలు & పోలికలు",
    "worked_examples": "దశలవారీ సాధించిన ఉదాహరణలు",
    "socratic_dialogue": "సూచనలతో కూడిన ప్రశ్నోత్తర విధానం",
    "guided_practice": "మార్గదర్శక అభ్యాసం",
    "misconception_targeted": "అపోహ సవరణ విధానం",
    "spaced_reinforcement": "పునశ్చరణ బలోపేతం",
    "diagrams": "దృశ్యమాన రేఖాచిత్రాలు",
}

_STRATEGY_LABELS_EN: Dict[str, str] = {
    "standard_conceptual": "structured conceptual explanation",
    "analogical_realworld": "real-world analogies & intuitive examples",
    "worked_example_scaffold": "step-by-step worked examples",
    "socratic_micro_check": "guided Socratic step checks",
    "guided_practice": "guided scaffolded practice",
    "misconception_repair": "targeted misconception repair",
    "revision_reinforcement": "spaced revision reinforcement",
}

_STRATEGY_LABELS_TE: Dict[str, str] = {
    "standard_conceptual": "క్రమబద్ధమైన భావన వివరణ",
    "analogical_realworld": "నిజజీవిత ఉదాహరణలతో వివరణ",
    "worked_example_scaffold": "దశలవారీ ఉదాహరణ సాధన",
    "socratic_micro_check": "సూచనలతో కూడిన దశలవారీ ప్రశ్నలు",
    "guided_practice": "సహాయక దశలవారీ అభ్యాసం",
    "misconception_repair": "తప్పుల సవరణ అభ్యాసం",
    "revision_reinforcement": "పునశ్చరణ బలోపేతం",
}


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _sanitize_text(raw: Any, max_len: int) -> str:
    cleaned = redact_sensitive_text(str(raw or "").strip(), max_len=max_len)
    return " ".join(cleaned.split())[:max_len]


def _safe_json_dumps(data: Optional[Dict[str, Any]]) -> Optional[str]:
    if not data:
        return None
    return json.dumps(data, separators=(",", ":"), sort_keys=True)[:1500]


def _safe_json_loads(raw: Optional[str]) -> Dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def serialize_learning_memory(
    row: StudentLearningMemory,
    *,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    exp = _ensure_utc(row.expires_at)
    obs = _ensure_utc(row.last_observed_at)
    return {
        "memory_id": row.id,
        "topic_id": row.topic_id,
        "memory_type": row.memory_type,
        "memory_key": row.memory_key,
        "title": row.title,
        "summary": row.summary,
        "strategy_name": row.strategy_name,
        "modality": row.modality,
        "evidence_status": row.evidence_status,
        "attempt_count": int(row.attempt_count or 0),
        "success_count": int(row.success_count or 0),
        "failure_count": int(row.failure_count or 0),
        "confidence_score": round(float(row.confidence_score or 0.0), 3),
        "source": row.source,
        "is_active": bool(row.is_active),
        "is_expired": bool(exp is not None and exp <= ref_now),
        "last_observed_at": obs.isoformat() if obs else None,
        "expires_at": exp.isoformat() if exp else None,
        "metadata": _safe_json_loads(row.metadata_json),
    }


class PersonalTeacherMemoryService:
    """
    Student-scoped long-term personal teacher intelligence & bounded memory store.
    All writes use dialect-aware idempotent upserts keyed by
    `(student_id, memory_type, memory_key)`.
    """

    @classmethod
    async def upsert_memory(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        memory_type: str,
        memory_key: str,
        title: str,
        summary: str,
        topic_id: Optional[str] = None,
        strategy_name: Optional[str] = None,
        modality: Optional[str] = None,
        evidence_status: str = "untested",
        attempt_count: int = 0,
        success_count: int = 0,
        failure_count: int = 0,
        confidence_score: float = 0.2,
        source: str = "observed",
        is_active: int = 1,
        metadata: Optional[Dict[str, Any]] = None,
        expires_at: Optional[datetime] = None,
        now: Optional[datetime] = None,
    ) -> StudentLearningMemory:
        if memory_type not in VALID_MEMORY_TYPES:
            raise ValueError(f"Unsupported memory_type: {memory_type}")
        if evidence_status not in VALID_MEMORY_EVIDENCE_STATUSES:
            raise ValueError(f"Unsupported evidence_status: {evidence_status}")
        if source not in VALID_MEMORY_SOURCES:
            raise ValueError(f"Unsupported source: {source}")

        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        clean_key = _sanitize_text(memory_key, 120) or "default"
        clean_title = _sanitize_text(title, 160) or memory_type
        clean_summary = _sanitize_text(summary, 400) or clean_title
        clean_strategy = _sanitize_text(strategy_name, 50) if strategy_name else None
        clean_modality = _sanitize_text(modality, 40) if modality else None
        bounded_conf = max(0.0, min(1.0, float(confidence_score)))
        exp_utc = _ensure_utc(expires_at)
        meta_str = _safe_json_dumps(metadata)

        insert_fn = pg_insert if get_session_dialect_name(session) == "postgresql" else sqlite_insert
        stmt = insert_fn(StudentLearningMemory).values(
            id=f"mem_{uuid.uuid4().hex[:12]}",
            student_id=student_id,
            topic_id=topic_id,
            memory_type=memory_type,
            memory_key=clean_key,
            title=clean_title,
            summary=clean_summary,
            strategy_name=clean_strategy,
            modality=clean_modality,
            evidence_status=evidence_status,
            attempt_count=max(0, int(attempt_count)),
            success_count=max(0, int(success_count)),
            failure_count=max(0, int(failure_count)),
            confidence_score=bounded_conf,
            source=source,
            is_active=1 if is_active else 0,
            metadata_json=meta_str,
            last_observed_at=ref_now,
            expires_at=exp_utc,
            created_at=ref_now,
            updated_at=ref_now,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=["student_id", "memory_type", "memory_key"],
            set_={
                "topic_id": topic_id,
                "title": clean_title,
                "summary": clean_summary,
                "strategy_name": clean_strategy,
                "modality": clean_modality,
                "evidence_status": evidence_status,
                "attempt_count": max(0, int(attempt_count)),
                "success_count": max(0, int(success_count)),
                "failure_count": max(0, int(failure_count)),
                "confidence_score": bounded_conf,
                "source": source,
                "is_active": 1 if is_active else 0,
                "metadata_json": meta_str,
                "last_observed_at": ref_now,
                "expires_at": exp_utc,
                "updated_at": ref_now,
            },
        )
        await session.execute(stmt)
        await session.flush()

        fetched = (
            await session.execute(
                select(StudentLearningMemory)
                .where(
                    StudentLearningMemory.student_id == student_id,
                    StudentLearningMemory.memory_type == memory_type,
                    StudentLearningMemory.memory_key == clean_key,
                )
                .execution_options(populate_existing=True)
            )
        ).scalar_one()
        return fetched

    @classmethod
    async def record_teaching_delivery(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        strategy_name: str,
        topic_id: Optional[str] = None,
        topic_title: Optional[str] = None,
        goal_title: Optional[str] = None,
        modality: Optional[str] = None,
        understanding_check_pending: bool = True,
        now: Optional[datetime] = None,
    ) -> StudentLearningMemory:
        """
        Record that an explanation strategy was delivered to the student.

        Strictly sets `evidence_status='untested'` if no prior verified
        post-explanation evidence exists — never assumes comprehension solely
        from delivering a lesson.
        """
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        strat = strategy_name or "standard_conceptual"
        eff_modality = modality or _STRATEGY_TO_MODALITY.get(strat, "conceptual_overview")
        topic_scope = topic_id or "global"
        strat_key = f"strategy:{strat}:{topic_scope}"

        existing = (
            await session.execute(
                select(StudentLearningMemory).where(
                    StudentLearningMemory.student_id == student_id,
                    StudentLearningMemory.memory_type == "strategy_outcome",
                    StudentLearningMemory.memory_key == strat_key,
                )
            )
        ).scalar_one_or_none()

        t_label = _sanitize_text(topic_title or "current topic", 80)
        s_label = _STRATEGY_LABELS_EN.get(strat, strat.replace("_", " "))
        attempts = int(existing.attempt_count or 0) if existing is not None else 0
        successes = int(existing.success_count or 0) if existing is not None else 0
        failures = int(existing.failure_count or 0) if existing is not None else 0
        ev_status = existing.evidence_status if existing is not None and attempts > 0 else "untested"
        conf = float(existing.confidence_score) if existing is not None and attempts > 0 else 0.2
        meta = _safe_json_loads(existing.metadata_json) if existing is not None else {}
        meta["last_delivered_at"] = ref_now.isoformat()
        meta["understanding_check_pending"] = bool(understanding_check_pending)
        if attempts == 0:
            meta["learning_stage"] = "explanation_delivered"

        strat_row = await cls.upsert_memory(
            session,
            student_id=student_id,
            memory_type="strategy_outcome",
            memory_key=strat_key,
            topic_id=topic_id,
            title=f"Teaching approach for {t_label}: {s_label}",
            summary=(
                f"Used {s_label} on {t_label} ({successes}/{attempts} post-checks succeeded)."
                if attempts > 0
                else f"Delivered {s_label} on {t_label}; awaiting understanding check."
            ),
            strategy_name=strat,
            modality=eff_modality,
            evidence_status=ev_status,
            attempt_count=attempts,
            success_count=successes,
            failure_count=failures,
            confidence_score=conf,
            source="observed",
            is_active=1,
            metadata=meta,
            expires_at=ref_now + timedelta(days=DEFAULT_STRATEGY_TTL_DAYS),
            now=ref_now,
        )

        # Persist cross-session continuity anchor without raw transcript dumps
        anchor_summary = f"Last studied {t_label} using {s_label}"
        if goal_title:
            anchor_summary += f" (Goal: {_sanitize_text(goal_title, 70)})"
        if understanding_check_pending:
            anchor_summary += "; understanding check pending."
        await cls.upsert_memory(
            session,
            student_id=student_id,
            memory_type="continuity_anchor",
            memory_key="continuity:latest",
            topic_id=topic_id,
            title=f"Last session: {t_label}",
            summary=anchor_summary,
            strategy_name=strat,
            modality=eff_modality,
            evidence_status="verified" if attempts > 0 and successes > failures else "untested",
            attempt_count=attempts,
            success_count=successes,
            failure_count=failures,
            confidence_score=max(0.3, conf),
            source="observed",
            is_active=1,
            metadata={
                "topic_id": topic_id,
                "topic_title": t_label,
                "last_strategy": strat,
                "understanding_check_pending": bool(understanding_check_pending),
            },
            expires_at=ref_now + timedelta(days=DEFAULT_CONTINUITY_TTL_DAYS),
            now=ref_now,
        )
        return strat_row

    @classmethod
    async def record_teaching_effectiveness_observation(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        topic_id: Optional[str],
        topic_title: Optional[str] = None,
        strategy_name: Optional[str] = None,
        is_correct: bool = False,
        score: float = 0.0,
        misconception: Optional[str] = None,
        misconception_resolved: bool = False,
        understanding_check_passed: Optional[bool] = None,
        retention_verified: bool = False,
        mastery_delta: Optional[float] = None,
        now: Optional[datetime] = None,
    ) -> Optional[StudentLearningMemory]:
        """
        Update strategy effectiveness ONLY from real post-explanation student evidence
        (quiz evaluations, understanding checks, remediation outcomes, misconception reduction,
        and retention checks), distinguishing delivered vs understood vs demonstrated vs retained.
        """
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        topic_scope = topic_id or "global"
        resolved_strategy = strategy_name

        # If caller did not specify a strategy, match the most recently delivered strategy on this topic/student
        if not resolved_strategy:
            recent_stmt = (
                select(StudentLearningMemory)
                .where(
                    StudentLearningMemory.student_id == student_id,
                    StudentLearningMemory.memory_type == "strategy_outcome",
                    StudentLearningMemory.is_active == 1,
                )
                .order_by(desc(StudentLearningMemory.last_observed_at))
                .limit(5)
            )
            candidates = list((await session.execute(recent_stmt)).scalars().all())
            for c in candidates:
                if topic_id and c.topic_id == topic_id and c.strategy_name:
                    resolved_strategy = c.strategy_name
                    break
            if not resolved_strategy and candidates:
                resolved_strategy = candidates[0].strategy_name

        if not resolved_strategy:
            resolved_strategy = "standard_conceptual"

        strat_key = f"strategy:{resolved_strategy}:{topic_scope}"
        existing = (
            await session.execute(
                select(StudentLearningMemory).where(
                    StudentLearningMemory.student_id == student_id,
                    StudentLearningMemory.memory_type == "strategy_outcome",
                    StudentLearningMemory.memory_key == strat_key,
                )
            )
        ).scalar_one_or_none()

        prev_attempts = int(existing.attempt_count or 0) if existing is not None else 0
        prev_success = int(existing.success_count or 0) if existing is not None else 0
        prev_fail = int(existing.failure_count or 0) if existing is not None else 0
        prev_meta = _safe_json_loads(existing.metadata_json) if existing is not None else {}

        verified_positive = bool(
            (is_correct and float(score) >= 0.7)
            or misconception_resolved
            or (understanding_check_passed is True)
        )
        attempts = prev_attempts + 1
        successes = prev_success + (1 if verified_positive else 0)
        failures = prev_fail + (0 if verified_positive else 1)

        recent_outcomes = [
            float(x) for x in (prev_meta.get("recent_outcomes") or [])[-5:] if isinstance(x, (int, float))
        ]
        recent_outcomes.append(1.0 if verified_positive else 0.0)
        consec_fail = 0 if verified_positive else int(prev_meta.get("consecutive_failures") or 0) + 1
        ret_hits = int(prev_meta.get("retention_hits") or 0) + (1 if (retention_verified and verified_positive) else 0)
        misc_red = int(prev_meta.get("misconception_reduction_count") or 0) + (1 if misconception_resolved else 0)

        metrics = compute_strategy_evidence_metrics(
            attempts=attempts,
            successes=successes,
            failures=failures,
            recent_outcomes=recent_outcomes,
            consecutive_failures=consec_fail,
            retention_hits=ret_hits,
            misconception_reduction_count=misc_red,
            mastery_delta=mastery_delta,
        )
        ev_status = metrics["evidence_status"]
        conf = metrics["confidence_score"]

        t_label = _sanitize_text(topic_title or "current topic", 80)
        s_label = _STRATEGY_LABELS_EN.get(resolved_strategy, resolved_strategy.replace("_", " "))
        eff_modality = _STRATEGY_TO_MODALITY.get(resolved_strategy, "conceptual_overview")
        prev_meta["last_verified_score"] = round(float(score), 3)
        prev_meta["misconception_resolved"] = bool(misconception_resolved)
        prev_meta["understanding_check_passed"] = verified_positive
        prev_meta["recent_outcomes"] = recent_outcomes
        prev_meta["consecutive_failures"] = consec_fail
        prev_meta["retention_hits"] = ret_hits
        prev_meta["misconception_reduction_count"] = misc_red
        prev_meta["learning_stage"] = metrics["learning_stage"]
        prev_meta["weighted_effectiveness"] = metrics["weighted_effectiveness"]
        if mastery_delta is not None:
            prev_meta["mastery_delta"] = round(float(mastery_delta), 3)

        updated_strat = await cls.upsert_memory(
            session,
            student_id=student_id,
            memory_type="strategy_outcome",
            memory_key=strat_key,
            topic_id=topic_id,
            title=f"Teaching approach for {t_label}: {s_label}",
            summary=(
                f"Evidence shows {s_label} worked well on {t_label} ({successes}/{attempts} checks passed; stage={metrics['learning_stage']})."
                if ev_status in ("effective", "verified")
                else f"{s_label} yielded {successes}/{attempts} verified passes on {t_label}; adapt approach."
            ),
            strategy_name=resolved_strategy,
            modality=eff_modality,
            evidence_status=ev_status,
            attempt_count=attempts,
            success_count=successes,
            failure_count=failures,
            confidence_score=conf,
            source="observed",
            is_active=1,
            metadata=prev_meta,
            expires_at=ref_now + timedelta(days=DEFAULT_STRATEGY_TTL_DAYS),
            now=ref_now,
        )

        # Record or resolve learning_difficulty memory deterministically
        if not verified_positive and (misconception or float(score) < 0.6):
            misc_label = _sanitize_text(misconception or f"Practice difficulty in {t_label}", 140)
            diff_key = f"difficulty:{topic_scope}"
            prev_diff = (
                await session.execute(
                    select(StudentLearningMemory).where(
                        StudentLearningMemory.student_id == student_id,
                        StudentLearningMemory.memory_type == "learning_difficulty",
                        StudentLearningMemory.memory_key == diff_key,
                    )
                )
            ).scalar_one_or_none()
            d_attempts = (int(prev_diff.attempt_count or 0) if prev_diff else 0) + 1
            d_fails = (int(prev_diff.failure_count or 0) if prev_diff else 0) + 1
            await cls.upsert_memory(
                session,
                student_id=student_id,
                memory_type="learning_difficulty",
                memory_key=diff_key,
                topic_id=topic_id,
                title=f"Difficulty in {t_label}",
                summary=f"Recurring struggle in {t_label}: {misc_label}",
                strategy_name=resolved_strategy,
                modality=eff_modality,
                evidence_status="ineffective" if d_fails >= 2 else "mixed",
                attempt_count=d_attempts,
                success_count=int(prev_diff.success_count or 0) if prev_diff else 0,
                failure_count=d_fails,
                confidence_score=min(0.95, round(0.45 + 0.15 * d_fails, 3)),
                source="observed",
                is_active=1,
                metadata={"focus": misc_label[:120]},
                expires_at=ref_now + timedelta(days=DEFAULT_DIFFICULTY_TTL_DAYS),
                now=ref_now,
            )
        elif misconception_resolved or (verified_positive and topic_id):
            diff_key = f"difficulty:{topic_scope}"
            prev_diff = (
                await session.execute(
                    select(StudentLearningMemory).where(
                        StudentLearningMemory.student_id == student_id,
                        StudentLearningMemory.memory_type == "learning_difficulty",
                        StudentLearningMemory.memory_key == diff_key,
                        StudentLearningMemory.is_active == 1,
                    )
                )
            ).scalar_one_or_none()
            if prev_diff is not None:
                d_attempts = int(prev_diff.attempt_count or 0) + 1
                d_succ = int(prev_diff.success_count or 0) + 1
                resolved_now = misconception_resolved or d_succ >= 2
                await cls.upsert_memory(
                    session,
                    student_id=student_id,
                    memory_type="learning_difficulty",
                    memory_key=diff_key,
                    topic_id=topic_id,
                    title=prev_diff.title,
                    summary=f"Overcame earlier difficulty in {t_label} ({d_succ}/{d_attempts} correct).",
                    strategy_name=resolved_strategy,
                    modality=eff_modality,
                    evidence_status="verified" if resolved_now else "mixed",
                    attempt_count=d_attempts,
                    success_count=d_succ,
                    failure_count=int(prev_diff.failure_count or 0),
                    confidence_score=min(0.95, round(0.5 + 0.12 * d_succ, 3)),
                    source="observed",
                    is_active=0 if resolved_now else 1,
                    metadata={"resolved": resolved_now},
                    expires_at=ref_now + timedelta(days=14 if resolved_now else DEFAULT_DIFFICULTY_TTL_DAYS),
                    now=ref_now,
                )

        # Update continuity anchor completion signal
        anchor = (
            await session.execute(
                select(StudentLearningMemory).where(
                    StudentLearningMemory.student_id == student_id,
                    StudentLearningMemory.memory_type == "continuity_anchor",
                    StudentLearningMemory.memory_key == "continuity:latest",
                )
            )
        ).scalar_one_or_none()
        if anchor is not None:
            anchor_meta = _safe_json_loads(anchor.metadata_json)
            if topic_id is None or anchor.topic_id == topic_id:
                anchor_meta["understanding_check_pending"] = not verified_positive
                anchor_meta["last_verified_outcome"] = "passed" if verified_positive else "needs_review"
                anchor.metadata_json = _safe_json_dumps(anchor_meta)
                anchor.evidence_status = "verified" if verified_positive else "mixed"
                anchor.last_observed_at = ref_now
                anchor.updated_at = ref_now

        # Recompute evidence-calibrated pace and best modality once >= 3 verified checks exist
        all_strat_rows = list(
            (
                await session.execute(
                    select(StudentLearningMemory).where(
                        StudentLearningMemory.student_id == student_id,
                        StudentLearningMemory.memory_type == "strategy_outcome",
                        StudentLearningMemory.is_active == 1,
                    )
                )
            )
            .scalars()
            .all()
        )
        total_obs = sum(int(r.attempt_count or 0) for r in all_strat_rows)
        total_succ = sum(int(r.success_count or 0) for r in all_strat_rows)
        if total_obs >= MIN_PACE_EVIDENCE_OBSERVATIONS:
            overall_rate = total_succ / float(total_obs)
            if overall_rate >= 0.8:
                pace = "fast_grasping"
                pace_summary = f"Consistently grasps concepts quickly ({total_succ}/{total_obs} verified checks)."
            elif overall_rate >= 0.5:
                pace = "steady"
                pace_summary = f"Steady understanding progression ({total_succ}/{total_obs} verified checks)."
            else:
                pace = "needs_scaffolded_repetition"
                pace_summary = f"Benefits from slower scaffolded steps and extra practice ({total_succ}/{total_obs} checks)."
            await cls.upsert_memory(
                session,
                student_id=student_id,
                memory_type="learning_pace",
                memory_key="pace:overall",
                topic_id=None,
                title=f"Learning pace: {pace}",
                summary=pace_summary,
                evidence_status="verified",
                attempt_count=total_obs,
                success_count=total_succ,
                failure_count=total_obs - total_succ,
                confidence_score=min(0.95, round(0.45 + 0.08 * total_obs, 3)),
                source="inferred",
                is_active=1,
                metadata={"pace": pace, "success_rate": round(overall_rate, 3)},
                expires_at=ref_now + timedelta(days=DEFAULT_STRATEGY_TTL_DAYS),
                now=ref_now,
            )

            best_mod_row = max(
                (r for r in all_strat_rows if int(r.attempt_count or 0) >= 2 and int(r.success_count or 0) >= 1),
                key=lambda r: (
                    float(r.success_count or 0) / float(max(1, int(r.attempt_count or 1))),
                    float(r.confidence_score or 0.0),
                ),
                default=None,
            )
            if best_mod_row is not None and best_mod_row.modality:
                mod_key = best_mod_row.modality
                mod_label = _MODALITY_LABELS_EN.get(mod_key, mod_key)
                await cls.upsert_memory(
                    session,
                    student_id=student_id,
                    memory_type="preferred_modality",
                    memory_key="modality:inferred",
                    topic_id=None,
                    title=f"Effective modality: {mod_label}",
                    summary=f"Student demonstrates stronger understanding with {mod_label}.",
                    strategy_name=best_mod_row.strategy_name,
                    modality=mod_key,
                    evidence_status="effective",
                    attempt_count=int(best_mod_row.attempt_count or 0),
                    success_count=int(best_mod_row.success_count or 0),
                    failure_count=int(best_mod_row.failure_count or 0),
                    confidence_score=float(best_mod_row.confidence_score or 0.5),
                    source="inferred",
                    is_active=1,
                    metadata={"modality": mod_key},
                    expires_at=ref_now + timedelta(days=DEFAULT_STRATEGY_TTL_DAYS),
                    now=ref_now,
                )

        await session.flush()
        return updated_strat

    @classmethod
    async def get_strategy_intelligence(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        topic_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Deterministically summarize proven effective and ineffective teaching
        strategies for this student across sessions (read-only).
        """
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        rows = list(
            (
                await session.execute(
                    select(StudentLearningMemory)
                    .where(
                        StudentLearningMemory.student_id == student_id,
                        StudentLearningMemory.is_active == 1,
                        StudentLearningMemory.memory_type.in_(
                            ["strategy_outcome", "preferred_modality", "learning_pace", "continuity_anchor"]
                        ),
                        or_(
                            StudentLearningMemory.expires_at.is_(None),
                            StudentLearningMemory.expires_at > ref_now,
                        ),
                    )
                    .order_by(desc(StudentLearningMemory.last_observed_at))
                    .limit(30)
                )
            )
            .scalars()
            .all()
        )

        strat_rows = [r for r in rows if r.memory_type == "strategy_outcome" and r.strategy_name]
        topic_strats = [r for r in strat_rows if topic_id and r.topic_id == topic_id]
        ranked_pool = topic_strats or strat_rows

        last_delivered_strategy = ranked_pool[0].strategy_name if ranked_pool else None
        effective_list: List[Dict[str, Any]] = []
        ineffective_names: List[str] = []
        strategy_stats: Dict[str, Dict[str, Any]] = {}

        for r in ranked_pool:
            att = int(r.attempt_count or 0)
            succ = int(r.success_count or 0)
            fail = int(r.failure_count or 0)
            rmeta = _safe_json_loads(r.metadata_json)
            metrics = compute_strategy_evidence_metrics(
                attempts=att,
                successes=succ,
                failures=fail,
                recent_outcomes=rmeta.get("recent_outcomes"),
                consecutive_failures=int(rmeta.get("consecutive_failures") or 0),
                retention_hits=int(rmeta.get("retention_hits") or 0),
                misconception_reduction_count=int(rmeta.get("misconception_reduction_count") or 0),
                mastery_delta=rmeta.get("mastery_delta"),
            )
            strategy_stats[r.strategy_name] = metrics
            rate = metrics["weighted_effectiveness"]
            if r.evidence_status in ("effective", "verified") and att >= 1:
                effective_list.append(
                    {
                        "strategy": r.strategy_name,
                        "modality": r.modality,
                        "attempts": att,
                        "successes": succ,
                        "success_rate": rate,
                        "confidence": metrics["confidence_score"],
                        "learning_stage": metrics["learning_stage"],
                        "verified": att >= MIN_VERIFIED_STRATEGY_OBSERVATIONS,
                    }
                )
            elif r.evidence_status in ("ineffective", "mixed") and (fail >= 1 or int(rmeta.get("consecutive_failures") or 0) >= 2):
                if (
                    att >= MIN_VERIFIED_STRATEGY_OBSERVATIONS
                    or succ == 0
                    or int(rmeta.get("consecutive_failures") or 0) >= 2
                ):
                    if r.strategy_name and r.strategy_name not in ineffective_names:
                        ineffective_names.append(r.strategy_name)

        effective_list.sort(
            key=lambda x: (1 if x["verified"] else 0, x["success_rate"], x["attempts"]),
            reverse=True,
        )

        # Fallback to student-wide proven strategy if topic pool had no verified effective one
        if not effective_list and topic_strats:
            for r in strat_rows:
                att = int(r.attempt_count or 0)
                succ = int(r.success_count or 0)
                if (
                    r.evidence_status in ("effective", "verified")
                    and att >= MIN_VERIFIED_STRATEGY_OBSERVATIONS
                    and r.strategy_name not in ineffective_names
                ):
                    rmeta = _safe_json_loads(r.metadata_json)
                    metrics = compute_strategy_evidence_metrics(
                        attempts=att,
                        successes=succ,
                        failures=int(r.failure_count or 0),
                        recent_outcomes=rmeta.get("recent_outcomes"),
                        consecutive_failures=int(rmeta.get("consecutive_failures") or 0),
                    )
                    if r.strategy_name not in strategy_stats:
                        strategy_stats[r.strategy_name] = metrics
                    effective_list.append(
                        {
                            "strategy": r.strategy_name,
                            "modality": r.modality,
                            "attempts": att,
                            "successes": succ,
                            "success_rate": metrics["weighted_effectiveness"],
                            "confidence": metrics["confidence_score"],
                            "learning_stage": metrics["learning_stage"],
                            "verified": True,
                        }
                    )

        pace_row = next((r for r in rows if r.memory_type == "learning_pace"), None)
        mod_row = next((r for r in rows if r.memory_type == "preferred_modality"), None)
        anchor_row = next((r for r in rows if r.memory_type == "continuity_anchor"), None)

        pace_val = (_safe_json_loads(pace_row.metadata_json).get("pace") if pace_row else None)
        preferred_mod = mod_row.modality if mod_row else None
        recommended_strategy = (
            effective_list[0]["strategy"]
            if effective_list and effective_list[0]["strategy"] not in ineffective_names
            else None
        )

        return {
            "last_delivered_strategy": last_delivered_strategy,
            "recommended_effective_strategy": recommended_strategy,
            "effective_strategies": effective_list[:3],
            "ineffective_strategies": ineffective_names[:3],
            "strategy_stats": strategy_stats,
            "learning_pace": pace_val,
            "preferred_modality": preferred_mod,
            "continuity_anchor": serialize_learning_memory(anchor_row, now=ref_now) if anchor_row else None,
        }

    @classmethod
    async def retrieve_relevant_memories(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        topic_id: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 5,
        now: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """
        Relevance-based, strictly student-isolated, non-expired bounded retrieval.
        Never returns raw transcripts, API secrets, or unbounded rows.
        """
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        bounded_limit = max(1, min(6, int(limit or 5)))

        rows = list(
            (
                await session.execute(
                    select(StudentLearningMemory)
                    .where(
                        StudentLearningMemory.student_id == student_id,
                        StudentLearningMemory.is_active == 1,
                        or_(
                            StudentLearningMemory.expires_at.is_(None),
                            StudentLearningMemory.expires_at > ref_now,
                        ),
                    )
                    .order_by(desc(StudentLearningMemory.last_observed_at))
                    .limit(40)
                )
            )
            .scalars()
            .all()
        )
        if not rows:
            return []

        q_tokens = set(re.findall(r"[a-z]{4,}", (query or "").lower()))

        scored: List[tuple[float, StudentLearningMemory]] = []
        for r in rows:
            score = 0.0
            if topic_id and r.topic_id == topic_id:
                score += 40.0
            if r.memory_type in ("continuity_anchor", "learning_difficulty", "student_note"):
                score += 25.0
            elif r.memory_type == "strategy_outcome" and r.evidence_status == "effective":
                score += 22.0
            elif r.memory_type in ("preferred_modality", "learning_pace"):
                score += 18.0
            score += float(r.confidence_score or 0.0) * 10.0

            obs_at = _ensure_utc(r.last_observed_at) or ref_now
            age_days = max(0.0, (ref_now - obs_at).total_seconds() / 86400.0)
            if age_days <= 1.0:
                score += 12.0
            elif age_days <= 7.0:
                score += 8.0
            elif age_days <= 30.0:
                score += 4.0
            else:
                score += 1.0

            if q_tokens:
                text_low = f"{r.title} {r.summary}".lower()
                overlap = sum(1 for tok in q_tokens if tok in text_low)
                score += min(12.0, overlap * 4.0)

            scored.append((score, r))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [serialize_learning_memory(r, now=ref_now) for _score, r in scored[:bounded_limit]]

    @classmethod
    async def resolve_cross_session_continuity(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        knowledge_profile: Optional[Dict[str, Any]] = None,
        goal_summary: Optional[Dict[str, Any]] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Restore student's cross-session continuity when returning after hours, days,
        or months (e.g. 'Let's continue.') — strictly student-scoped, zero LLM calls.
        Avoids repeating already-mastered lessons when selecting next continuation step.
        """
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        kp = knowledge_profile or {}
        gs = goal_summary or {}
        strong_ids = {t.get("topic_id") for t in (kp.get("strong_topics") or []) if t.get("topic_id")}

        # 1. Check highest-priority open persistent learning task
        task_rows = list(
            (
                await session.execute(
                    select(LearningTask)
                    .where(
                        LearningTask.student_id == student_id,
                        LearningTask.status.in_(["pending", "scheduled", "active"]),
                        or_(LearningTask.expires_at.is_(None), LearningTask.expires_at > ref_now),
                    )
                    .order_by(desc(LearningTask.priority), LearningTask.scheduled_for.asc())
                    .limit(4)
                )
            )
            .scalars()
            .all()
        )
        # Prefer unfinished quiz, misconception practice, weak concept, revision, or incomplete milestone
        chosen_task = task_rows[0] if task_rows else None

        # 2. Check open in-progress quiz
        open_quiz = (
            await session.execute(
                select(Quiz)
                .where(
                    Quiz.student_id == student_id,
                    Quiz.status == "in_progress",
                )
                .order_by(desc(Quiz.created_at))
                .limit(1)
            )
        ).scalar_one_or_none()

        # 3. Check latest continuity anchor & strategy intelligence
        strat_intel = await cls.get_strategy_intelligence(session, student_id=student_id, now=ref_now)
        anchor = strat_intel.get("continuity_anchor")
        anchor_topic_id = anchor.get("topic_id") if isinstance(anchor, dict) else None

        # 4. Select best non-completed topic to continue cleanly
        focus_ms = gs.get("focus_milestone") or gs.get("next_milestone")
        ms_topic_id = focus_ms.get("topic_id") if isinstance(focus_ms, dict) else None
        weak_topics = kp.get("weak_topics") or []
        rev_topics = kp.get("revision_due_topics") or []

        target_topic_id: Optional[str] = None
        continuity_reason = "continue_active_topic"
        preferred_workflow = "DIRECT_TEACHING"

        if open_quiz and open_quiz.topic_id:
            target_topic_id = open_quiz.topic_id
            continuity_reason = "resume_unfinished_quiz"
            preferred_workflow = "QUIZ_GENERATION"
        elif chosen_task and chosen_task.topic_id:
            target_topic_id = chosen_task.topic_id
            continuity_reason = f"resume_task:{chosen_task.task_type}"
            if chosen_task.task_type in ("revision_due", "complete_milestone"):
                preferred_workflow = "QUIZ_GENERATION"
            elif chosen_task.task_type in ("practice_misconception", "revisit_weak_concept"):
                preferred_workflow = "CONCEPT_REMEDIATION"
            elif chosen_task.task_type == "continue_goal":
                preferred_workflow = "STUDY_PLANNING"
        elif weak_topics:
            target_topic_id = weak_topics[0].get("topic_id")
            continuity_reason = "address_weak_concept"
            preferred_workflow = "CONCEPT_REMEDIATION"
        elif rev_topics:
            target_topic_id = rev_topics[0].get("topic_id")
            continuity_reason = "spaced_revision_due"
            preferred_workflow = "QUIZ_GENERATION"
        elif ms_topic_id and ms_topic_id not in strong_ids:
            target_topic_id = ms_topic_id
            continuity_reason = "advance_goal_milestone"
            preferred_workflow = "DIRECT_TEACHING"
        elif anchor_topic_id and anchor_topic_id not in strong_ids:
            target_topic_id = anchor_topic_id
            continuity_reason = "resume_last_anchor"
            preferred_workflow = "DIRECT_TEACHING"
        else:
            # Recent session topic if not already mastered; skip mastered lessons cleanly
            recent_sess = (
                await session.execute(
                    select(ConversationSession)
                    .where(ConversationSession.student_id == student_id)
                    .order_by(desc(ConversationSession.started_at))
                    .limit(1)
                )
            ).scalar_one_or_none()
            if recent_sess and recent_sess.remediation_topic_id and recent_sess.remediation_topic_id not in strong_ids:
                target_topic_id = recent_sess.remediation_topic_id
                continuity_reason = "resume_recent_session"

        topic_title: Optional[str] = None
        if target_topic_id:
            t_obj = await session.get(Topic, target_topic_id)
            if t_obj is not None:
                topic_title = t_obj.chapter_title

        return {
            "has_continuity": bool(target_topic_id or anchor or gs.get("title") or chosen_task),
            "target_topic_id": target_topic_id,
            "target_topic_title": topic_title,
            "continuity_reason": continuity_reason,
            "preferred_workflow": preferred_workflow,
            "recommended_effective_strategy": strat_intel.get("recommended_effective_strategy"),
            "learning_pace": strat_intel.get("learning_pace"),
            "preferred_modality": strat_intel.get("preferred_modality"),
            "skipped_mastered_topic": bool(anchor_topic_id and anchor_topic_id in strong_ids and target_topic_id != anchor_topic_id),
        }

    @classmethod
    async def build_companion_continuity_summary(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        knowledge_profile: Optional[Dict[str, Any]] = None,
        goal_summary: Optional[Dict[str, Any]] = None,
        pending_activity: Optional[Dict[str, Any]] = None,
        adaptive_rec: Optional[Dict[str, Any]] = None,
        language: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Build a compact, truthful bilingual continuity summary for the companion hero.
        Only states verified improvements, helpful strategies, and unfinished work.
        """
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        te = bool(language and language.lower().startswith("te"))
        kp = knowledge_profile or {}
        gs = goal_summary or {}

        strat_intel = await cls.get_strategy_intelligence(session, student_id=student_id, now=ref_now)
        relevant = await cls.retrieve_relevant_memories(session, student_id=student_id, limit=4, now=ref_now)
        anchor = strat_intel.get("continuity_anchor")
        difficulties = [m for m in relevant if m.get("memory_type") == "learning_difficulty"]

        improving = kp.get("improving_topics") or []
        weak = kp.get("weak_topics") or []
        miscs = kp.get("repeated_misconceptions") or []

        last_topic = (
            (anchor.get("metadata") or {}).get("topic_title")
            if isinstance(anchor, dict)
            else None
        )
        attention_concept = (
            (miscs[0].get("title") if miscs else None)
            or (difficulties[0].get("title") if difficulties else None)
            or (weak[0].get("topic_title") if weak else None)
        )
        helpful_strategy = strat_intel.get("recommended_effective_strategy")
        helpful_label = (
            (_STRATEGY_LABELS_TE.get(helpful_strategy, helpful_strategy) if te else _STRATEGY_LABELS_EN.get(helpful_strategy, helpful_strategy))
            if helpful_strategy
            else None
        )
        improvement_text: Optional[str] = None
        if improving:
            imp_title = improving[0].get("topic_title") or "your recent topic"
            improvement_text = (
                f"{imp_title} లో మీ అవగాహన మెరుగుపడింది."
                if te
                else f"You showed measurable improvement in {imp_title}."
            )

        unfinished_text: Optional[str] = None
        if pending_activity:
            unfinished_text = (
                "మీ అసంపూర్ణ క్విజ్ ప్రశ్న సిద్ధంగా ఉంది."
                if te
                else "An unfinished quiz question is ready to resume."
            )
        elif gs.get("title") and int(gs.get("total_milestones") or 0) > int(gs.get("completed_milestones") or 0):
            unfinished_text = (
                f"{gs['title']} ({gs.get('completed_milestones', 0)}/{gs.get('total_milestones', 0)})"
            )

        has_any = any([last_topic, unfinished_text, attention_concept, helpful_label, improvement_text])
        if not has_any:
            return None

        return {
            "last_learned_topic": last_topic,
            "unfinished_activity": unfinished_text,
            "attention_concept": attention_concept,
            "helpful_strategy": helpful_strategy,
            "helpful_strategy_label": helpful_label,
            "improvement_highlight": improvement_text,
            "recommended_reason": (adaptive_rec or {}).get("reason"),
            "learning_pace": strat_intel.get("learning_pace"),
            "continue_prompt": "కొనసాగిద్దాం." if te else "Let's continue.",
        }

    @classmethod
    async def expire_stale_memories(
        cls,
        session: AsyncSession,
        *,
        student_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> int:
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        conds = [
            StudentLearningMemory.is_active == 1,
            StudentLearningMemory.expires_at.is_not(None),
            StudentLearningMemory.expires_at <= ref_now,
        ]
        if student_id is not None:
            conds.append(StudentLearningMemory.student_id == student_id)
        res = await session.execute(
            update(StudentLearningMemory)
            .where(*conds)
            .values(is_active=0, updated_at=ref_now)
            .execution_options(synchronize_session="fetch")
        )
        return int(res.rowcount or 0)

    @classmethod
    async def list_student_memories(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        memory_type: Optional[str] = None,
        include_expired: bool = False,
        now: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        conds = [
            StudentLearningMemory.student_id == student_id,
            StudentLearningMemory.is_active == 1,
        ]
        if memory_type:
            conds.append(StudentLearningMemory.memory_type == memory_type)
        if not include_expired:
            conds.append(
                or_(
                    StudentLearningMemory.expires_at.is_(None),
                    StudentLearningMemory.expires_at > ref_now,
                )
            )
        rows = list(
            (
                await session.execute(
                    select(StudentLearningMemory)
                    .where(*conds)
                    .order_by(desc(StudentLearningMemory.last_observed_at))
                    .limit(50)
                )
            )
            .scalars()
            .all()
        )
        return [serialize_learning_memory(r, now=ref_now) for r in rows]

    @classmethod
    async def correct_student_memory(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        memory_id: str,
        title: Optional[str] = None,
        summary: Optional[str] = None,
        modality: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """Allow an authenticated student to safely correct one of their own memories."""
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        row = (
            await session.execute(
                select(StudentLearningMemory).where(
                    StudentLearningMemory.id == memory_id,
                    StudentLearningMemory.student_id == student_id,
                    StudentLearningMemory.is_active == 1,
                )
            )
        ).scalar_one_or_none()
        if row is None:
            return None

        if title is not None and title.strip():
            row.title = _sanitize_text(title, 160)
        if summary is not None and summary.strip():
            row.summary = _sanitize_text(summary, 400)
        if modality is not None and modality.strip():
            row.modality = _sanitize_text(modality, 40)
        row.source = "student_corrected"
        row.confidence_score = 1.0
        row.updated_at = ref_now
        await session.flush()
        return serialize_learning_memory(row, now=ref_now)

    @classmethod
    async def delete_student_memory(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        memory_id: str,
    ) -> bool:
        """Delete a memory strictly scoped to `student_id`."""
        res = await session.execute(
            delete(StudentLearningMemory).where(
                StudentLearningMemory.id == memory_id,
                StudentLearningMemory.student_id == student_id,
            )
        )
        await session.flush()
        return int(res.rowcount or 0) > 0
