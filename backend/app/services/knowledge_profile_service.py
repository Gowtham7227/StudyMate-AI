"""
Deterministic, Student-Specific Knowledge & Mastery Profile Service (Phase C1).

Reuses existing StudyMate AI persistence models without adding migrations:
- `LearningProgress`
- `Quiz`, `QuizQuestion`, `StudentAnswer`, `EvaluationResult`
- `StudentMisconception`
- `Topic`, `Subject`

Design & Thresholds:
1. Strict Isolation: Every query filters explicitly by `student_id` and (when
   topic-scoped) `topic_id`. Cross-student or unevaluated answers never leak into
   mastery metrics.
2. Evidence & Confidence (`MIN_EVIDENCE_ATTEMPTS = 3`, `HIGH_CONFIDENCE_ATTEMPTS = 5`):
   - `0` attempts -> `evidence_level="none"`, `confidence_score=0.0`,
     `calibrated_mastery=None` (no fabricated baseline score).
   - `1-2` evaluated attempts -> `evidence_level="insufficient"`,
     `status="insufficient_evidence"`. A single correct answer NEVER classifies a
     topic as `"strong"` or mastered (score capped at `0.62` for 1 attempt and
     `0.74` for 2 attempts, strictly below `STRONG_MASTERY_THRESHOLD = 0.80`).
   - `3-4` evaluated attempts -> `evidence_level="moderate"`.
   - `>= 5` evaluated attempts -> `evidence_level="high"`.
3. Deterministic Score Calculation:
   - Weighted blend of recent window (`RECENT_WINDOW = 3`, weight `0.55`) and
     cumulative performance (`0.5 * accuracy + 0.5 * mean_score`, weight `0.45`).
   - Active/revisiting misconceptions subtract `0.08` plus `0.04` per repeat
     occurrence (`occurrence_count > 1`), capped at `MAX_MISCONCEPTION_PENALTY = 0.25`.
   - Any active repeated misconception (`occurrence_count >= 2`) blocks `"strong"`
     classification and triggers `needs_revision=True`.
4. Trend Detection (`TREND_THRESHOLD = 0.12`):
   - Requires `>= 2` chronologically ordered evaluated attempts (`>= 3` uses
     prior-vs-last-2 window mean; `== 2` compares latest vs first).
   - Delta `>= +0.12` -> `"improving"`; `<= -0.12` -> `"declining"`; else `"stable"`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.curriculum import Subject, Topic
from backend.app.db.models.learner_memory import StudentMisconception
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer


# Documented deterministic thresholds
MIN_EVIDENCE_ATTEMPTS: int = 3
HIGH_CONFIDENCE_ATTEMPTS: int = 5
RECENT_WINDOW_SIZE: int = 3
STRONG_MASTERY_THRESHOLD: float = 0.80
WEAK_MASTERY_THRESHOLD: float = 0.60
DECLINE_REVISION_RECENT_THRESHOLD: float = 0.65
TREND_DELTA_THRESHOLD: float = 0.12
MISCONCEPTION_BASE_PENALTY: float = 0.08
MISCONCEPTION_REPEAT_PENALTY: float = 0.04
MAX_MISCONCEPTION_PENALTY: float = 0.25
INSUFFICIENT_SCORE_CAPS: Dict[int, float] = {
    1: 0.62,
    2: 0.74,
}


def _to_iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _max_timestamp(*candidates: Optional[datetime]) -> Optional[datetime]:
    valid: List[datetime] = []
    for dt in candidates:
        if dt is None:
            continue
        valid.append(dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc))
    return max(valid) if valid else None


def compute_evidence_confidence(evaluated_attempts: int) -> Tuple[str, float]:
    """Map evaluated attempt count deterministically to `(evidence_level, confidence_score)`."""
    n = max(0, int(evaluated_attempts))
    if n == 0:
        return "none", 0.0
    if n < MIN_EVIDENCE_ATTEMPTS:
        # Insufficient sample size: 1 -> 0.15, 2 -> 0.30
        return "insufficient", round((n / float(MIN_EVIDENCE_ATTEMPTS)) * 0.45, 2)
    if n < HIGH_CONFIDENCE_ATTEMPTS:
        # Moderate sample size: 3 -> 0.60, 4 -> 0.70
        return "moderate", round(0.55 + (n - MIN_EVIDENCE_ATTEMPTS) * 0.15, 2)
    # High sample size: >= 5 -> 0.80 .. 1.00
    return "high", round(min(1.0, 0.80 + (n - HIGH_CONFIDENCE_ATTEMPTS) * 0.04), 2)


def compute_score_trend(scores: Sequence[float]) -> Tuple[str, Optional[float]]:
    """
    Compute deterministic learning trend from chronologically ordered scores (`0.0..1.0`).
    Returns `(trend, trend_delta)` where `trend` is one of:
    `'insufficient_data' | 'improving' | 'declining' | 'stable'`.
    """
    n = len(scores)
    if n < 2:
        return "insufficient_data", None

    if n == 2:
        delta = float(scores[1]) - float(scores[0])
    else:
        split_idx = max(1, n - 2)
        prior_window = [float(s) for s in scores[:split_idx]]
        recent_window = [float(s) for s in scores[split_idx:]]
        delta = (sum(recent_window) / len(recent_window)) - (sum(prior_window) / len(prior_window))

    rounded_delta = round(delta, 3)
    if rounded_delta >= TREND_DELTA_THRESHOLD:
        return "improving", rounded_delta
    if rounded_delta <= -TREND_DELTA_THRESHOLD:
        return "declining", rounded_delta
    return "stable", rounded_delta


def compute_topic_mastery_metrics(
    *,
    topic_id: str,
    topic_title: Optional[str],
    topic_title_telugu: Optional[str] = None,
    subject_id: Optional[str] = None,
    subject_name: Optional[str] = None,
    attempted_questions: int,
    evaluations: Sequence[Dict[str, Any]],
    misconceptions: Sequence[Dict[str, Any]],
    persisted_progress: Optional[Dict[str, Any]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Pure, deterministic topic mastery calculator given pre-isolated `(student_id, topic_id)` facts.

    Each entry in `evaluations` must be ordered chronologically (oldest -> newest) with:
    `is_correct: bool`, `score: float`, `evaluated_at: Optional[datetime]`.
    """
    ref_now = now or datetime.now(timezone.utc)
    attempted = max(0, int(attempted_questions or 0))
    eval_list = list(evaluations or [])
    evaluated = len(eval_list)
    unevaluated = max(0, attempted - evaluated)

    scores = [max(0.0, min(1.0, float(ev.get("score", 0.0)))) for ev in eval_list]
    correct_count = sum(1 for ev in eval_list if bool(ev.get("is_correct")))
    incorrect_count = evaluated - correct_count

    active_miscs = [
        m for m in (misconceptions or [])
        if str(m.get("status", "active")) in ("active", "revisiting")
    ]
    repeated_miscs = [
        {
            "concept_key": m.get("concept_key"),
            "title": m.get("title"),
            "category": m.get("category"),
            "occurrence_count": int(m.get("occurrence_count") or 1),
            "status": m.get("status", "active"),
            "last_observed_at": _to_iso(m.get("last_observed_at"))
            if isinstance(m.get("last_observed_at"), datetime)
            else m.get("last_observed_at"),
        }
        for m in active_miscs
        if int(m.get("occurrence_count") or 1) >= 2
    ]
    all_misc_summaries = [
        {
            "concept_key": m.get("concept_key"),
            "title": m.get("title"),
            "category": m.get("category"),
            "occurrence_count": int(m.get("occurrence_count") or 1),
            "status": m.get("status", "active"),
        }
        for m in active_miscs
    ]

    persisted = persisted_progress if isinstance(persisted_progress, dict) else {}
    persisted_practice = int(persisted.get("practice_count") or 0)
    persisted_mastery = (
        round(max(0.0, min(1.0, float(persisted["mastery_score"]))), 2)
        if persisted.get("mastery_score") is not None and persisted_practice > 0
        else None
    )
    persisted_needs_rev = bool(persisted.get("needs_revision")) if persisted else False
    persisted_last_dt = persisted.get("last_practiced_at")
    due_at = persisted.get("next_review_due_at")
    if isinstance(due_at, datetime) and due_at.tzinfo is None:
        due_at = due_at.replace(tzinfo=timezone.utc)
    spaced_due = bool(isinstance(due_at, datetime) and due_at <= ref_now)

    last_eval_dt = eval_list[-1].get("evaluated_at") if eval_list else None
    last_misc_dt = _max_timestamp(
        *[
            m.get("last_observed_at")
            for m in active_miscs
            if isinstance(m.get("last_observed_at"), datetime)
        ]
    )
    last_practiced = _max_timestamp(
        persisted_last_dt if isinstance(persisted_last_dt, datetime) else None,
        last_eval_dt if isinstance(last_eval_dt, datetime) else None,
        last_misc_dt,
    )

    # Penalty from active & repeated misconceptions
    raw_penalty = 0.0
    for m in active_miscs:
        occ = max(1, int(m.get("occurrence_count") or 1))
        raw_penalty += MISCONCEPTION_BASE_PENALTY + max(0, occ - 1) * MISCONCEPTION_REPEAT_PENALTY
    misc_penalty = round(min(MAX_MISCONCEPTION_PENALTY, raw_penalty), 3)

    evidence_level, confidence_score = compute_evidence_confidence(evaluated)
    trend, trend_delta = compute_score_trend(scores)

    # Zero-attempt / missing-evaluation handling without fabricating mastery
    if evaluated == 0:
        if attempted > 0 or persisted_practice > 0 or active_miscs:
            # Answers, legacy practice count, or misconceptions recorded without numeric evaluation rows yet
            return {
                "topic_id": topic_id,
                "topic_title": topic_title,
                "topic_title_telugu": topic_title_telugu,
                "subject_id": subject_id,
                "subject_name": subject_name,
                "attempted_questions": attempted,
                "evaluated_questions": 0,
                "unevaluated_attempts": unevaluated,
                "correct_answers": 0,
                "incorrect_answers": 0,
                "accuracy": None,
                "average_score": None,
                "recent_average_score": None,
                "calibrated_mastery": None,
                "mastery_percentage": None,
                "persisted_mastery": persisted_mastery,
                "evidence_level": "insufficient",
                "confidence_score": 0.1,
                "trend": "insufficient_data",
                "trend_delta": None,
                "status": "insufficient_evidence",
                "is_strong": False,
                "is_weak": bool(repeated_miscs),
                "needs_revision": bool(persisted_needs_rev or active_miscs or spaced_due),
                "has_insufficient_evidence": True,
                "active_misconception_count": len(active_miscs),
                "repeated_misconception_count": len(repeated_miscs),
                "repeated_misconceptions": repeated_miscs,
                "active_misconceptions": all_misc_summaries,
                "last_practiced_at": _to_iso(last_practiced),
            }

        return {
            "topic_id": topic_id,
            "topic_title": topic_title,
            "topic_title_telugu": topic_title_telugu,
            "subject_id": subject_id,
            "subject_name": subject_name,
            "attempted_questions": 0,
            "evaluated_questions": 0,
            "unevaluated_attempts": 0,
            "correct_answers": 0,
            "incorrect_answers": 0,
            "accuracy": None,
            "average_score": None,
            "recent_average_score": None,
            "calibrated_mastery": None,
            "mastery_percentage": None,
            "persisted_mastery": persisted_mastery,
            "evidence_level": "none",
            "confidence_score": 0.0,
            "trend": "insufficient_data",
            "trend_delta": None,
            "status": "not_started",
            "is_strong": False,
            "is_weak": False,
            "needs_revision": bool(persisted_needs_rev),
            "has_insufficient_evidence": False,
            "active_misconception_count": 0,
            "repeated_misconception_count": 0,
            "repeated_misconceptions": [],
            "active_misconceptions": [],
            "last_practiced_at": _to_iso(last_practiced),
        }

    accuracy = correct_count / float(evaluated)
    mean_score = sum(scores) / float(evaluated)
    recent_slice = scores[-RECENT_WINDOW_SIZE:]
    recent_avg = sum(recent_slice) / float(len(recent_slice))

    cumulative_signal = 0.5 * accuracy + 0.5 * mean_score
    blended = 0.55 * recent_avg + 0.45 * cumulative_signal
    adjusted = max(0.0, min(1.0, blended - misc_penalty))

    # Enforce insufficient-sample mastery ceiling for 1-2 attempts (one correct != mastered)
    if evaluated in INSUFFICIENT_SCORE_CAPS:
        adjusted = min(adjusted, INSUFFICIENT_SCORE_CAPS[evaluated])

    calibrated_mastery = round(adjusted, 2)
    has_repeated_misc = len(repeated_miscs) > 0
    has_active_misc = len(active_miscs) > 0

    needs_revision = bool(
        persisted_needs_rev
        or has_active_misc
        or spaced_due
        or calibrated_mastery < WEAK_MASTERY_THRESHOLD
        or recent_avg < WEAK_MASTERY_THRESHOLD
        or (trend == "declining" and recent_avg < DECLINE_REVISION_RECENT_THRESHOLD)
    )

    is_insufficient = evaluated < MIN_EVIDENCE_ATTEMPTS
    if is_insufficient:
        status = "insufficient_evidence"
        is_strong = False
        is_weak = calibrated_mastery < WEAK_MASTERY_THRESHOLD and evaluated >= 2
    elif (
        calibrated_mastery >= STRONG_MASTERY_THRESHOLD
        and not has_active_misc
        and trend != "declining"
        and not spaced_due
    ):
        status = "strong"
        is_strong = True
        is_weak = False
    elif calibrated_mastery < WEAK_MASTERY_THRESHOLD or (
        has_repeated_misc and calibrated_mastery < 0.75
    ):
        status = "weak"
        is_strong = False
        is_weak = True
    else:
        status = "developing"
        is_strong = False
        is_weak = False

    return {
        "topic_id": topic_id,
        "topic_title": topic_title,
        "topic_title_telugu": topic_title_telugu,
        "subject_id": subject_id,
        "subject_name": subject_name,
        "attempted_questions": max(attempted, evaluated),
        "evaluated_questions": evaluated,
        "unevaluated_attempts": unevaluated,
        "correct_answers": correct_count,
        "incorrect_answers": incorrect_count,
        "accuracy": round(accuracy, 3),
        "average_score": round(mean_score, 3),
        "recent_average_score": round(recent_avg, 3),
        "calibrated_mastery": calibrated_mastery,
        "mastery_percentage": round(calibrated_mastery * 100.0, 1),
        "persisted_mastery": persisted_mastery,
        "evidence_level": evidence_level,
        "confidence_score": confidence_score,
        "trend": trend,
        "trend_delta": trend_delta,
        "status": status,
        "is_strong": is_strong,
        "is_weak": is_weak,
        "needs_revision": needs_revision,
        "has_insufficient_evidence": is_insufficient,
        "active_misconception_count": len(active_miscs),
        "repeated_misconception_count": len(repeated_miscs),
        "repeated_misconceptions": repeated_miscs,
        "active_misconceptions": all_misc_summaries,
        "last_practiced_at": _to_iso(last_practiced),
    }


class KnowledgeProfileService:
    """
    Database-backed deterministic aggregator computing student-specific
    topic mastery profiles strictly isolated by `(student_id, topic_id)`.
    """

    @classmethod
    async def _fetch_answers_and_evaluations(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        topic_id: Optional[str] = None,
    ) -> Tuple[Dict[str, int], Dict[str, List[Dict[str, Any]]]]:
        """Query student-scoped answers and evaluations grouped cleanly by topic_id."""
        stmt = (
            select(Quiz.topic_id, StudentAnswer, EvaluationResult)
            .join(QuizQuestion, StudentAnswer.question_id == QuizQuestion.id)
            .join(Quiz, QuizQuestion.quiz_id == Quiz.id)
            .outerjoin(
                EvaluationResult,
                (EvaluationResult.answer_id == StudentAnswer.id)
                & (EvaluationResult.student_id == student_id),
            )
            .where(
                StudentAnswer.student_id == student_id,
                QuizQuestion.student_id == student_id,
                Quiz.student_id == student_id,
            )
        )
        if topic_id is not None:
            stmt = stmt.where(Quiz.topic_id == topic_id)
        stmt = stmt.order_by(StudentAnswer.submitted_at.asc(), StudentAnswer.id.asc())

        rows = (await session.execute(stmt)).all()
        attempts_by_topic: Dict[str, int] = {}
        evals_by_topic: Dict[str, List[Dict[str, Any]]] = {}
        for tid, ans, ev in rows:
            attempts_by_topic[tid] = attempts_by_topic.get(tid, 0) + 1
            if ev is not None:
                evals_by_topic.setdefault(tid, []).append(
                    {
                        "is_correct": bool(ev.is_correct),
                        "score": float(ev.score),
                        "evaluated_at": ev.evaluated_at or ans.submitted_at,
                    }
                )

        for tid, ev_list in evals_by_topic.items():
            ev_list.sort(
                key=lambda e: (
                    e["evaluated_at"].replace(tzinfo=timezone.utc)
                    if isinstance(e["evaluated_at"], datetime) and e["evaluated_at"].tzinfo is None
                    else (e["evaluated_at"] or datetime.min.replace(tzinfo=timezone.utc))
                )
            )
        return attempts_by_topic, evals_by_topic

    @classmethod
    async def get_topic_mastery_profile(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        topic_id: str,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Compute deterministic mastery profile for a single `(student_id, topic_id)` pair."""
        if not student_id or not topic_id:
            return {"exists": False, "status": "unknown_topic", "topic_id": topic_id}

        t_stmt = (
            select(Topic, Subject)
            .outerjoin(Subject, Topic.subject_id == Subject.id)
            .where(Topic.id == topic_id)
        )
        t_row = (await session.execute(t_stmt)).first()
        if t_row is None:
            return {"exists": False, "status": "unknown_topic", "topic_id": topic_id}

        topic_obj, subj_obj = t_row
        attempts_by_topic, evals_by_topic = await cls._fetch_answers_and_evaluations(
            session, student_id=student_id, topic_id=topic_id
        )
        attempted_count = attempts_by_topic.get(topic_id, 0)
        eval_dicts = evals_by_topic.get(topic_id, [])

        misc_stmt = (
            select(StudentMisconception)
            .where(
                StudentMisconception.student_id == student_id,
                StudentMisconception.topic_id == topic_id,
            )
            .order_by(StudentMisconception.last_observed_at.desc())
        )
        misc_rows = (await session.execute(misc_stmt)).scalars().all()
        misc_dicts = [
            {
                "concept_key": m.concept_key,
                "title": m.title,
                "category": m.category,
                "occurrence_count": m.occurrence_count,
                "status": m.status,
                "last_observed_at": m.last_observed_at,
            }
            for m in misc_rows
        ]

        prog_stmt = select(LearningProgress).where(
            LearningProgress.student_id == student_id,
            LearningProgress.topic_id == topic_id,
        )
        prog_row = (await session.execute(prog_stmt)).scalar_one_or_none()
        persisted_dict = (
            {
                "mastery_score": prog_row.mastery_score,
                "practice_count": prog_row.practice_count,
                "needs_revision": prog_row.needs_revision,
                "last_practiced_at": prog_row.last_practiced_at,
                "next_review_due_at": prog_row.next_review_due_at,
            }
            if prog_row is not None
            else None
        )

        metrics = compute_topic_mastery_metrics(
            topic_id=topic_obj.id,
            topic_title=topic_obj.chapter_title,
            topic_title_telugu=topic_obj.chapter_title_telugu,
            subject_id=subj_obj.id if subj_obj else topic_obj.subject_id,
            subject_name=subj_obj.name if subj_obj else None,
            attempted_questions=attempted_count,
            evaluations=eval_dicts,
            misconceptions=misc_dicts,
            persisted_progress=persisted_dict,
            now=now,
        )
        metrics["exists"] = True
        return metrics

    @classmethod
    async def build_student_knowledge_profile(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        active_topic_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Aggregate a bounded, compact knowledge profile across all practiced/attempted
        topics for `student_id` without injecting raw histories or peer data.
        """
        if not student_id:
            return {
                "student_id": None,
                "active_topic": None,
                "strong_topics": [],
                "weak_topics": [],
                "revision_due_topics": [],
                "insufficient_evidence_topics": [],
                "improving_topics": [],
                "declining_topics": [],
                "repeated_misconceptions": [],
                "totals": {
                    "topics_started": 0,
                    "topics_strong": 0,
                    "topics_weak": 0,
                    "topics_revision_needed": 0,
                    "topics_insufficient_evidence": 0,
                    "total_attempted_questions": 0,
                    "total_evaluated_questions": 0,
                },
            }

        ref_now = now or datetime.now(timezone.utc)

        # Collect all topic_ids touched by this student across progress, quizzes, and misconceptions
        lp_rows = (
            await session.execute(
                select(LearningProgress).where(LearningProgress.student_id == student_id)
            )
        ).scalars().all()
        lp_by_topic: Dict[str, LearningProgress] = {r.topic_id: r for r in lp_rows}

        attempts_by_topic, evals_by_topic = await cls._fetch_answers_and_evaluations(
            session, student_id=student_id
        )

        misc_rows = (
            await session.execute(
                select(StudentMisconception)
                .where(StudentMisconception.student_id == student_id)
                .order_by(StudentMisconception.last_observed_at.desc())
            )
        ).scalars().all()
        misc_by_topic: Dict[str, List[Dict[str, Any]]] = {}
        for m in misc_rows:
            misc_by_topic.setdefault(m.topic_id, []).append(
                {
                    "concept_key": m.concept_key,
                    "title": m.title,
                    "category": m.category,
                    "occurrence_count": m.occurrence_count,
                    "status": m.status,
                    "last_observed_at": m.last_observed_at,
                }
            )

        topic_ids: set[str] = (
            set(lp_by_topic.keys())
            | set(attempts_by_topic.keys())
            | set(misc_by_topic.keys())
        )
        if active_topic_id:
            topic_ids.add(active_topic_id)

        topics_meta: Dict[str, Tuple[Topic, Optional[Subject]]] = {}
        if topic_ids:
            meta_rows = (
                await session.execute(
                    select(Topic, Subject)
                    .outerjoin(Subject, Topic.subject_id == Subject.id)
                    .where(Topic.id.in_(sorted(topic_ids)))
                )
            ).all()
            for top_obj, subj_obj in meta_rows:
                topics_meta[top_obj.id] = (top_obj, subj_obj)

        topic_profiles: Dict[str, Dict[str, Any]] = {}
        for tid in sorted(topic_ids):
            if tid not in topics_meta:
                continue
            top_obj, subj_obj = topics_meta[tid]
            ev_list = evals_by_topic.get(tid, [])
            ev_list.sort(
                key=lambda e: (
                    e["evaluated_at"].replace(tzinfo=timezone.utc)
                    if isinstance(e["evaluated_at"], datetime) and e["evaluated_at"].tzinfo is None
                    else (e["evaluated_at"] or datetime.min.replace(tzinfo=timezone.utc))
                )
            )
            lp = lp_by_topic.get(tid)
            persisted_dict = (
                {
                    "mastery_score": lp.mastery_score,
                    "practice_count": lp.practice_count,
                    "needs_revision": lp.needs_revision,
                    "last_practiced_at": lp.last_practiced_at,
                    "next_review_due_at": lp.next_review_due_at,
                }
                if lp is not None
                else None
            )
            topic_profiles[tid] = compute_topic_mastery_metrics(
                topic_id=top_obj.id,
                topic_title=top_obj.chapter_title,
                topic_title_telugu=top_obj.chapter_title_telugu,
                subject_id=subj_obj.id if subj_obj else top_obj.subject_id,
                subject_name=subj_obj.name if subj_obj else None,
                attempted_questions=attempts_by_topic.get(tid, 0),
                evaluations=ev_list,
                misconceptions=misc_by_topic.get(tid, []),
                persisted_progress=persisted_dict,
                now=ref_now,
            )

        def _compact_entry(tp: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "topic_id": tp["topic_id"],
                "topic_title": tp["topic_title"],
                "calibrated_mastery": tp["calibrated_mastery"],
                "accuracy": tp["accuracy"],
                "evaluated_questions": tp["evaluated_questions"],
                "evidence_level": tp["evidence_level"],
                "status": tp["status"],
                "trend": tp["trend"],
                "needs_revision": tp["needs_revision"],
                "repeated_misconception_count": tp["repeated_misconception_count"],
            }

        started_profiles = [
            tp for tp in topic_profiles.values() if tp["status"] != "not_started"
        ]
        strong_topics = sorted(
            [tp for tp in started_profiles if tp["is_strong"]],
            key=lambda x: (-(x["calibrated_mastery"] or 0.0), x["topic_id"]),
        )
        weak_topics = sorted(
            [tp for tp in started_profiles if tp["is_weak"]],
            key=lambda x: ((x["calibrated_mastery"] if x["calibrated_mastery"] is not None else 1.0), x["topic_id"]),
        )
        revision_due = sorted(
            [tp for tp in started_profiles if tp["needs_revision"]],
            key=lambda x: ((x["calibrated_mastery"] if x["calibrated_mastery"] is not None else 1.0), x["topic_id"]),
        )
        insufficient = sorted(
            [tp for tp in started_profiles if tp["has_insufficient_evidence"]],
            key=lambda x: x["topic_id"],
        )
        improving = sorted(
            [tp for tp in started_profiles if tp["trend"] == "improving"],
            key=lambda x: (-(x["trend_delta"] or 0.0), x["topic_id"]),
        )
        declining = sorted(
            [tp for tp in started_profiles if tp["trend"] == "declining"],
            key=lambda x: ((x["trend_delta"] or 0.0), x["topic_id"]),
        )

        repeated_misc_entries: List[Dict[str, Any]] = []
        for tp in started_profiles:
            for rm in tp.get("repeated_misconceptions") or []:
                repeated_misc_entries.append(
                    {
                        "topic_id": tp["topic_id"],
                        "topic_title": tp["topic_title"],
                        **rm,
                    }
                )
        repeated_misc_entries.sort(
            key=lambda x: (-int(x.get("occurrence_count") or 0), str(x.get("topic_id")), str(x.get("concept_key")))
        )

        active_topic_profile: Optional[Dict[str, Any]] = None
        if active_topic_id:
            if active_topic_id in topic_profiles:
                active_topic_profile = topic_profiles[active_topic_id]
            else:
                active_topic_profile = {
                    "topic_id": active_topic_id,
                    "exists": False,
                    "status": "unknown_topic",
                    "calibrated_mastery": None,
                    "evidence_level": "none",
                    "confidence_score": 0.0,
                    "needs_revision": False,
                }

        return {
            "student_id": student_id,
            "active_topic": active_topic_profile,
            "strong_topics": [_compact_entry(x) for x in strong_topics[:5]],
            "weak_topics": [_compact_entry(x) for x in weak_topics[:5]],
            "revision_due_topics": [_compact_entry(x) for x in revision_due[:5]],
            "insufficient_evidence_topics": [_compact_entry(x) for x in insufficient[:5]],
            "improving_topics": [_compact_entry(x) for x in improving[:5]],
            "declining_topics": [_compact_entry(x) for x in declining[:5]],
            "repeated_misconceptions": repeated_misc_entries[:5],
            "totals": {
                "topics_started": len(started_profiles),
                "topics_strong": len(strong_topics),
                "topics_weak": len(weak_topics),
                "topics_revision_needed": len(revision_due),
                "topics_insufficient_evidence": len(insufficient),
                "total_attempted_questions": sum(tp["attempted_questions"] for tp in started_profiles),
                "total_evaluated_questions": sum(tp["evaluated_questions"] for tp in started_profiles),
            },
        }
