"""
Phase J — Learning Outcome Assurance & Longitudinal Intelligence Service.

Distinguishes and measures five separate educational outcome dimensions using existing
student-scoped database records (zero migrations, zero unnecessary LLM calls):
  A. Learning Activity (lessons, attempts, completed quizzes, completed tasks — NOT mastery)
  B. Immediate Understanding (accuracy, scores, partial understanding, misconceptions, confidence)
  C. Retention Over Time (initial vs short-term >=12h vs delayed >=72h vs long-term >=168h recall)
  D. Knowledge Transfer (novel/application reasoning probes, rejecting rote repetition)
  E. Goal Achievement (curriculum goals, prerequisites, milestone evidence, retention readiness)

Also provides:
  - Session-grouped longitudinal trajectory analysis (never regresses from 1 wrong answer)
  - Evidence-thresholded teaching strategy effectiveness across all outcome stages
  - Student-facing plain-language progress reports in English, Telugu, and Tanglish
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.curriculum import Topic
from backend.app.db.models.learner_memory import StudentMisconception
from backend.app.db.models.learning_runtime import LearningTask
from backend.app.db.models.personal_memory import StudentLearningMemory
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.study_plan import StudyMilestone, StudyPlan
from backend.app.services.knowledge_profile_service import (
    MIN_EVIDENCE_ATTEMPTS,
    KnowledgeProfileService,
    compute_evidence_confidence,
    compute_score_trend,
)
from backend.app.services.personal_memory_service import (
    PersonalTeacherMemoryService,
    _safe_json_loads,
)

# Meaningful spaced time thresholds (hours)
SHORT_TERM_FOLLOWUP_HOURS: float = 12.0
DELAYED_RETENTION_HOURS: float = 72.0
LONG_TERM_REASSESSMENT_HOURS: float = 168.0
SESSION_GAP_HOURS: float = 4.0
RETENTION_EXPIRY_DAYS: int = 45

# Longitudinal thresholds
MIN_REGRESSION_ATTEMPTS: int = 3
REGRESSION_DELTA_THRESHOLD: float = -0.12
SUSTAINED_PASS_THRESHOLD: float = 0.75
WEAK_SCORE_THRESHOLD: float = 0.60
MIN_TRANSFER_PASS_SCORE: float = 0.75
MIN_STRATEGY_COMPARABLE_SAMPLES: int = 2

_PROMPT_INJECTION_RE = re.compile(
    r"(ignore\s+(?:all\s+|previous\s+)?instructions|system\s+prompt|full\s+marks|"
    r"score\s*:\s*1|give\s+me\s+100%|disregard|override\s+evaluation|you\s+are\s+now)",
    re.IGNORECASE,
)

_TRANSFER_CUE_RE = re.compile(
    r"\b(explain\s+why|why\s+does|why\s+do|why\s+is|how\s+would|how\s+does|how\s+can|"
    r"apply|application|scenario|real[- ]world|suppose|if\s+instead|what\s+happens\s+if|"
    r"predict|justify|compare|interpret|design|prove|derive|different\s+situation|"
    r"unfamiliar|novel)\b",
    re.IGNORECASE,
)
_TRANSFER_TELUGU_CUES = (
    "ఎందుకు",
    "ఎలా",
    "కారణం",
    "అన్వయించండి",
    "నిజజీవిత",
    "ఊహించండి",
    "సందర్భం",
    "పోల్చండి",
)
_REASONING_REQUIRED_RE = re.compile(
    r"\b(explain\s+why|why\s+does|why\s+do|why\s+is|justify|how\s+would|how\s+does|"
    r"what\s+happens\s+if|predict)\b",
    re.IGNORECASE,
)
_REASONING_CONNECTOR_RE = re.compile(
    r"(\bbecause\b|\bsince\b|\btherefore\b|\bso\b|\bthus\b|\busing\b|\bwhen\b|"
    r"\bmeans\b|\bcauses\b|\bincreases\b|\bdecreases\b|\bby\b|=|\d+|"
    r"ఎందుకంటే|కాబట్టి|ద్వారా|వల్ల)",
    re.IGNORECASE,
)


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _to_iso(dt: Optional[datetime]) -> Optional[str]:
    norm = _ensure_utc(dt)
    return norm.isoformat() if norm else None


def _resolve_lang_mode(language: Optional[str]) -> str:
    low = (language or "en-IN").strip().lower()
    if low == "tanglish":
        return "tanglish"
    if low.startswith("te"):
        return "te"
    return "en"


def _token_set(text: Optional[str]) -> set[str]:
    if not text:
        return set()
    return {
        tok
        for tok in re.findall(r"[a-z0-9\u0c00-\u0c7f]{2,}", text.lower())
        if tok not in {"the", "and", "for", "with", "that", "this", "what", "when"}
    }


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return (len(a & b) / float(union)) if union else 0.0


def classify_question_transfer_eligibility(
    *,
    question_text: Optional[str],
    difficulty: Optional[str] = None,
    prior_question_texts: Optional[Sequence[str]] = None,
    explicit_focus: Optional[str] = None,
) -> Tuple[bool, str, str]:
    """
    Deterministically decide whether a quiz question can serve as genuine Knowledge
    Transfer / independent application evidence rather than routine or duplicate recall.

    Returns `(is_eligible, cue_type, reason)`.
    """
    q_text = (question_text or "").strip()
    if not q_text:
        return False, "none", "Empty question cannot verify knowledge transfer."

    q_tokens = _token_set(q_text)
    if prior_question_texts:
        for prev in prior_question_texts:
            sim = _jaccard_similarity(q_tokens, _token_set(prev))
            if sim >= 0.78:
                return (
                    False,
                    "duplicate_prompt",
                    "Question closely repeats an earlier question; not novel transfer evidence.",
                )

    diff = (difficulty or "medium").lower()
    has_transfer_cue = bool(_TRANSFER_CUE_RE.search(q_text)) or any(
        m in q_text for m in _TRANSFER_TELUGU_CUES
    )
    is_explicit_transfer = (explicit_focus or "").lower() in (
        "transfer_application",
        "application",
        "novel_transfer",
    )

    if diff == "challenging" and (has_transfer_cue or is_explicit_transfer or len(q_tokens) >= 5):
        return (
            True,
            "novel_challenging_application",
            "Challenging novel application problem distinct from prior checks.",
        )

    if has_transfer_cue and (is_explicit_transfer or diff in ("medium", "challenging") or len(q_tokens) >= 5):
        return (
            True,
            "reasoning_or_context_transfer",
            "Unfamiliar reasoning/application scenario requiring independent explanation.",
        )

    return (
        False,
        "routine_recall",
        "Standard foundational recall/practice check; insufficient as independent transfer proof.",
    )


def assess_transfer_answer_evidence(
    *,
    question_text: Optional[str],
    expected_answer: Optional[str],
    transcript: Optional[str],
    is_correct: bool,
    score: float,
    has_active_misconception: bool = False,
    difficulty: Optional[str] = None,
    prior_question_texts: Optional[Sequence[str]] = None,
    explicit_focus: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validate whether a specific evaluated student answer provides genuine Knowledge
    Transfer evidence without accepting memorized echo or shortcut guesses.
    """
    eligible, cue_type, q_reason = classify_question_transfer_eligibility(
        question_text=question_text,
        difficulty=difficulty,
        prior_question_texts=prior_question_texts,
        explicit_focus=explicit_focus,
    )
    if not eligible:
        return {
            "is_transfer_probe": False,
            "transfer_verified": False,
            "cue_type": cue_type,
            "rejected_reason": q_reason,
        }

    ans_clean = (transcript or "").strip()
    if not ans_clean or _PROMPT_INJECTION_RE.search(ans_clean):
        return {
            "is_transfer_probe": True,
            "transfer_verified": False,
            "cue_type": cue_type,
            "rejected_reason": "Answer empty or rejected by safety validation.",
        }

    if not is_correct or float(score or 0.0) < MIN_TRANSFER_PASS_SCORE or has_active_misconception:
        return {
            "is_transfer_probe": True,
            "transfer_verified": False,
            "cue_type": cue_type,
            "rejected_reason": "Evaluation score or misconception status did not meet transfer threshold.",
        }

    # Anti-memorization / echo guard: reject verbatim or near-verbatim restatement of question text
    # (check whether almost all content tokens in the student's answer already come from the prompt)
    q_norm = re.sub(r"\s+", " ", (question_text or "").strip().lower())
    ans_norm = re.sub(r"\s+", " ", ans_clean.lower())
    ans_tokens = _token_set(ans_clean)
    q_tokens = _token_set(question_text)
    novel_ans_tokens = ans_tokens - q_tokens
    prompt_copy_ratio = (len(ans_tokens & q_tokens) / float(len(ans_tokens))) if ans_tokens else 0.0
    if ans_norm == q_norm or ans_norm in q_norm or (
        len(ans_tokens) >= 3
        and prompt_copy_ratio >= 0.85
        and len(novel_ans_tokens) <= 1
        and "=" not in ans_clean
        and not re.search(r"\d", ans_clean)
    ):
        return {
            "is_transfer_probe": True,
            "transfer_verified": False,
            "cue_type": cue_type,
            "rejected_reason": "Response echoes prompt wording without independent application.",
        }

    # If question explicitly requires reasoning/justification, reject tiny unsupported labels
    requires_reasoning = bool(_REASONING_REQUIRED_RE.search(question_text or "")) or any(
        m in (question_text or "") for m in ("ఎందుకు", "కారణం", "ఎలా")
    )
    if requires_reasoning and len(ans_clean.split()) < 4 and not _REASONING_CONNECTOR_RE.search(ans_clean):
        return {
            "is_transfer_probe": True,
            "transfer_verified": False,
            "cue_type": cue_type,
            "rejected_reason": "Reasoning prompt answered too tersely without showing why/how.",
        }

    return {
        "is_transfer_probe": True,
        "transfer_verified": True,
        "cue_type": cue_type,
        "rejected_reason": None,
    }


def _group_evaluations_into_sessions(
    evaluations: Sequence[Dict[str, Any]],
) -> List[List[Dict[str, Any]]]:
    """Group chronologically ordered evaluations into time-separated learning sessions."""
    sessions: List[List[Dict[str, Any]]] = []
    last_dt: Optional[datetime] = None
    last_quiz_id: Optional[str] = None

    for ev in evaluations:
        ev_dt = _ensure_utc(ev.get("evaluated_at"))
        ev_qid = ev.get("quiz_id")
        start_new = False
        if not sessions:
            start_new = True
        elif ev_dt and last_dt and (ev_dt - last_dt).total_seconds() >= (SESSION_GAP_HOURS * 3600.0):
            start_new = True
        elif ev_qid and last_quiz_id and ev_qid != last_quiz_id and ev_dt and last_dt and (ev_dt - last_dt).total_seconds() >= 60.0:
            # Distinct quizzes separated cleanly
            start_new = True

        if start_new:
            sessions.append([dict(ev)])
        else:
            sessions[-1].append(dict(ev))
        last_dt = ev_dt or last_dt
        last_quiz_id = ev_qid or last_quiz_id
    return sessions


def compute_spaced_retention_outcome(
    *,
    evaluations: Sequence[Dict[str, Any]],
    persisted_progress: Optional[Dict[str, Any]] = None,
    active_misconception_count: int = 0,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Evaluate real Retention Over Time separately from same-session Immediate Understanding.

    Immediate consecutive answers (0h apart) do NOT qualify as retained over time;
    spaced checks must occur at >= 12h (short-term), >= 72h (delayed), and >= 168h (long-term).
    """
    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    persisted = persisted_progress if isinstance(persisted_progress, dict) else {}
    eval_list = list(evaluations or [])

    due_at = _ensure_utc(persisted.get("next_review_due_at"))
    last_rev_at = _ensure_utc(persisted.get("last_reviewed_at"))
    interval_days = int(persisted.get("retention_interval_days") or 1)
    needs_rev_flag = bool(persisted.get("needs_revision"))

    if not eval_list:
        return {
            "status": "missing_assessment",
            "stage": "initial_understanding",
            "retention_verified": False,
            "evidence_expired": False,
            "due_for_check": bool(due_at and due_at <= ref_now) or needs_rev_flag,
            "initial_pass_at": None,
            "last_verified_at": _to_iso(last_rev_at),
            "short_term_passed": 0,
            "delayed_passed": 0,
            "long_term_passed": 0,
            "lapsed_checks": 0,
            "retention_hits": 0,
            "interval_days": interval_days,
            "next_review_due_at": _to_iso(due_at),
            "recommended_priority": 65 if (due_at and due_at <= ref_now) else 40,
            "confidence_score": 0.0,
            "reason": "No evaluated assessments yet; retention is unverified.",
        }

    # Find first passing check anchoring initial understanding
    initial_pass_idx: Optional[int] = None
    initial_pass_dt: Optional[datetime] = None
    for idx, ev in enumerate(eval_list):
        sc = float(ev.get("score", 0.0) or 0.0)
        if bool(ev.get("is_correct")) and sc >= SUSTAINED_PASS_THRESHOLD:
            initial_pass_idx = idx
            initial_pass_dt = _ensure_utc(ev.get("evaluated_at"))
            break

    if initial_pass_idx is None or initial_pass_dt is None:
        return {
            "status": "unverified",
            "stage": "initial_understanding",
            "retention_verified": False,
            "evidence_expired": False,
            "due_for_check": needs_rev_flag,
            "initial_pass_at": None,
            "last_verified_at": None,
            "short_term_passed": 0,
            "delayed_passed": 0,
            "long_term_passed": 0,
            "lapsed_checks": 0,
            "retention_hits": 0,
            "interval_days": interval_days,
            "next_review_due_at": _to_iso(due_at),
            "recommended_priority": 60,
            "confidence_score": 0.15,
            "reason": "Initial understanding has not yet been demonstrated; spaced retention unverified.",
        }

    short_term_passed = 0
    delayed_passed = 0
    long_term_passed = 0
    lapsed_checks = 0
    latest_spaced_pass_dt: Optional[datetime] = None
    latest_spaced_passed: Optional[bool] = None
    last_spaced_dt: datetime = initial_pass_dt

    for ev in eval_list[initial_pass_idx + 1 :]:
        ev_dt = _ensure_utc(ev.get("evaluated_at"))
        if ev_dt is None:
            continue
        hours_from_initial = (ev_dt - initial_pass_dt).total_seconds() / 3600.0
        hours_from_prev_spaced = (ev_dt - last_spaced_dt).total_seconds() / 3600.0
        if hours_from_initial < SHORT_TERM_FOLLOWUP_HOURS and hours_from_prev_spaced < SHORT_TERM_FOLLOWUP_HOURS:
            # Same-session follow-up counts toward immediate understanding, not spaced retention
            continue

        sc = float(ev.get("score", 0.0) or 0.0)
        ok = bool(ev.get("is_correct")) and sc >= SUSTAINED_PASS_THRESHOLD
        last_spaced_dt = ev_dt
        latest_spaced_passed = ok
        if ok:
            latest_spaced_pass_dt = ev_dt
            if hours_from_initial >= LONG_TERM_REASSESSMENT_HOURS:
                long_term_passed += 1
            elif hours_from_initial >= DELAYED_RETENTION_HOURS:
                delayed_passed += 1
            else:
                short_term_passed += 1
        elif not bool(ev.get("is_correct")) or sc < WEAK_SCORE_THRESHOLD:
            lapsed_checks += 1

    retention_hits = short_term_passed + delayed_passed + long_term_passed
    evidence_expired = False
    if latest_spaced_pass_dt is not None:
        days_since_pass = (ref_now - latest_spaced_pass_dt).total_seconds() / 86400.0
        if days_since_pass > RETENTION_EXPIRY_DAYS:
            evidence_expired = True

    due_now = bool(due_at is not None and due_at <= ref_now)
    overdue_days = max(0.0, (ref_now - due_at).total_seconds() / 86400.0) if due_now and due_at else 0.0

    # Determine status & current spaced verification stage cleanly
    if retention_hits == 0 and lapsed_checks == 0:
        status = "unverified"
        stage = "short_term_followup"
        retention_verified = False
        priority = 76 if due_now else 55
        conf = 0.25
        reason = "Demonstrated initially, waiting for a later spaced check to confirm retention."
    elif evidence_expired:
        status = "stale_reverification_needed"
        stage = "long_term_reassessment"
        retention_verified = False
        priority = 78
        conf = 0.35
        reason = f"Last retention check is older than {RETENTION_EXPIRY_DAYS} days; gentle reverification needed."
    elif latest_spaced_passed is False:
        if lapsed_checks >= 2 or (retention_hits == 0 and active_misconception_count > 0):
            status = "retention_lapsed"
            priority = 90
        else:
            status = "recheck_needed"
            priority = 82
        stage = "short_term_followup"
        retention_verified = False
        conf = round(min(0.85, 0.35 + 0.12 * (retention_hits + lapsed_checks)), 2)
        reason = "A later review check slipped; targeted reinforcement will restore recall."
    elif long_term_passed >= 1 and active_misconception_count == 0 and not due_now:
        status = "long_term_retained"
        stage = "verified_long_term"
        retention_verified = True
        priority = 30
        conf = round(min(0.98, 0.70 + 0.08 * retention_hits), 2)
        reason = "Successfully recalled across long-term (>=7d) spaced intervals."
    elif (delayed_passed >= 1 or retention_hits >= 2) and active_misconception_count == 0:
        status = "retained"
        stage = "long_term_reassessment" if due_now else "verified_long_term"
        retention_verified = True
        priority = 70 if due_now else 35
        conf = round(min(0.92, 0.60 + 0.10 * retention_hits), 2)
        reason = "Concept retained reliably across multiple spaced follow-ups."
    else:
        status = "short_term_verified"
        stage = "delayed_retention_check"
        retention_verified = True
        priority = 74 if due_now else 45
        conf = 0.55
        reason = "Passed short-term follow-up; delayed reassessment will confirm lasting retention."

    if due_now and overdue_days >= 3.0 and not retention_verified:
        priority = max(priority, 82)

    return {
        "status": status,
        "stage": stage,
        "retention_verified": retention_verified,
        "evidence_expired": evidence_expired,
        "due_for_check": bool(due_now or status in ("recheck_needed", "retention_lapsed", "stale_reverification_needed")),
        "initial_pass_at": _to_iso(initial_pass_dt),
        "last_verified_at": _to_iso(latest_spaced_pass_dt or last_rev_at),
        "short_term_passed": short_term_passed,
        "delayed_passed": delayed_passed,
        "long_term_passed": long_term_passed,
        "lapsed_checks": lapsed_checks,
        "retention_hits": retention_hits,
        "interval_days": interval_days,
        "next_review_due_at": _to_iso(due_at),
        "recommended_priority": priority,
        "confidence_score": conf,
        "reason": reason,
    }


def compute_longitudinal_trajectory(
    *,
    evaluations: Sequence[Dict[str, Any]],
    misconceptions: Sequence[Dict[str, Any]] = (),
    retention_summary: Optional[Dict[str, Any]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Analyze longitudinal improvement, stability, or regression across sessions.

    Guarantees:
    - Missing assessment data -> `"missing_assessment"`, never classified as failure/regression.
    - 1 single wrong answer NEVER classifies the student as `"regressing"`.
    """
    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    eval_list = list(evaluations or [])
    if not eval_list:
        return {
            "status": "missing_assessment",
            "observation_count": 0,
            "session_count": 0,
            "first_observed_at": None,
            "last_observed_at": None,
            "observation_span_days": 0.0,
            "historical_average_score": None,
            "recent_average_score": None,
            "mastery_delta": None,
            "trend": "insufficient_data",
            "confidence_score": 0.0,
            "repeated_misconception_count": 0,
            "regression_detected": False,
            "sustained_improvement": False,
            "reason": "No evaluated evidence recorded yet.",
        }

    sessions = _group_evaluations_into_sessions(eval_list)
    session_means = [
        sum(max(0.0, min(1.0, float(e.get("score", 0.0)))) for e in sess) / float(len(sess))
        for sess in sessions
    ]
    scores = [max(0.0, min(1.0, float(e.get("score", 0.0)))) for e in eval_list]
    n = len(scores)
    first_dt = _ensure_utc(eval_list[0].get("evaluated_at")) or ref_now
    last_dt = _ensure_utc(eval_list[-1].get("evaluated_at")) or ref_now
    span_days = round(max(0.0, (last_dt - first_dt).total_seconds() / 86400.0), 2)

    trend, trend_delta = compute_score_trend(scores)
    _, conf = compute_evidence_confidence(n)

    if len(session_means) >= 2:
        hist_avg = round(sum(session_means[:-1]) / float(len(session_means[:-1])), 3)
        recent_avg = round(session_means[-1], 3)
        sess_delta = round(recent_avg - hist_avg, 3)
    else:
        hist_avg = round(scores[0], 3)
        recent_avg = round(sum(scores[-min(2, n) :]) / float(min(2, n)), 3)
        sess_delta = trend_delta

    active_miscs = [
        m for m in (misconceptions or []) if str(m.get("status", "active")) in ("active", "revisiting")
    ]
    rep_misc_count = sum(1 for m in active_miscs if int(m.get("occurrence_count") or 1) >= 2)
    resolved_misc_count = sum(1 for m in (misconceptions or []) if str(m.get("status")) == "resolved")

    ret = retention_summary or {}
    ret_status = ret.get("status")
    lapsed = int(ret.get("lapsed_checks") or 0)

    # Strict non-overreaction rules for longitudinal classification:
    # 1 incorrect check NEVER classifies as regressing (require >= 2 low/incorrect checks).
    low_count = sum(
        1
        for e, s in zip(eval_list, scores)
        if not bool(e.get("is_correct")) or s < WEAK_SCORE_THRESHOLD
    )
    recent_tail = scores[-2:] if n >= 2 else scores
    recent_low_streak = all(s < WEAK_SCORE_THRESHOLD for s in recent_tail) and len(recent_tail) >= 2

    regression_detected = bool(
        low_count >= 2
        and (
            (n >= MIN_REGRESSION_ATTEMPTS and (trend_delta or 0.0) <= REGRESSION_DELTA_THRESHOLD and (lapsed >= 1 or recent_avg < 0.65))
            or (len(session_means) >= 2 and hist_avg >= 0.75 and recent_avg < WEAK_SCORE_THRESHOLD)
        )
    )

    sustained_improvement = bool(
        n >= MIN_EVIDENCE_ATTEMPTS
        and (
            (len(session_means) >= 2 and hist_avg < 0.65 and recent_avg >= SUSTAINED_PASS_THRESHOLD)
            or (trend == "improving" and recent_avg >= SUSTAINED_PASS_THRESHOLD and active_misconception_count_zero(active_miscs))
            or (resolved_misc_count >= 1 and sum(1 for s in recent_tail if s >= SUSTAINED_PASS_THRESHOLD) >= 2)
        )
    )

    if n < MIN_EVIDENCE_ATTEMPTS and len(sessions) < 2:
        status = "insufficient_evidence"
        reason = f"Only {n} evaluated attempt(s) recorded; need >= {MIN_EVIDENCE_ATTEMPTS} for longitudinal trend."
    elif regression_detected:
        status = "regressing"
        reason = "Recent multi-attempt/session performance dropped meaningfully below earlier baseline."
    elif rep_misc_count >= 1:
        status = "persistent_misconception"
        reason = "Recurring misconception observed across multiple attempts."
    elif ret_status in ("recheck_needed", "retention_lapsed"):
        status = "retention_watch"
        reason = "Concept had an earlier slip on spaced review; gentle reinforcement recommended."
    elif sustained_improvement:
        status = "sustained_improvement"
        reason = "Clear sustained score improvement verified over multiple attempts/sessions."
    elif trend == "improving" and recent_avg >= 0.70:
        status = "improving"
        reason = "Performance trajectory is trending upward across recent assessments."
    elif low_count >= MIN_REGRESSION_ATTEMPTS and recent_low_streak:
        status = "repeated_failure"
        reason = "Repeated low scores indicate foundational concept gaps need step-by-step teaching."
    elif recent_avg >= SUSTAINED_PASS_THRESHOLD and len(active_miscs) == 0:
        status = "stable_proficient"
        reason = "Consistent proficient performance across evaluated checks."
    else:
        status = "stable_developing"
        reason = "Steady developing progress; continuing structured practice."

    return {
        "status": status,
        "observation_count": n,
        "session_count": len(sessions),
        "first_observed_at": _to_iso(first_dt),
        "last_observed_at": _to_iso(last_dt),
        "observation_span_days": span_days,
        "historical_average_score": hist_avg,
        "recent_average_score": recent_avg,
        "mastery_delta": sess_delta if sess_delta is not None else trend_delta,
        "trend": trend,
        "confidence_score": conf,
        "repeated_misconception_count": rep_misc_count,
        "regression_detected": regression_detected,
        "sustained_improvement": sustained_improvement,
        "reason": reason,
    }


def active_misconception_count_zero(active_miscs: Sequence[Any]) -> bool:
    return len(active_miscs) == 0


def compute_topic_learning_outcome(
    *,
    topic_id: str,
    topic_title: Optional[str],
    topic_title_telugu: Optional[str] = None,
    subject_id: Optional[str] = None,
    subject_name: Optional[str] = None,
    lessons_completed: int = 0,
    quizzes_completed: int = 0,
    revision_activities_completed: int = 0,
    attempted_questions: int = 0,
    question_attempts: Sequence[Dict[str, Any]] = (),
    evaluations: Sequence[Dict[str, Any]] = (),
    misconceptions: Sequence[Dict[str, Any]] = (),
    persisted_progress: Optional[Dict[str, Any]] = None,
    topic_profile: Optional[Dict[str, Any]] = None,
    milestone_completed: Optional[bool] = None,
    prerequisite_ready: bool = True,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Pure 5-dimension outcome assurance computation for a single `(student_id, topic_id)`.
    Strictly avoids equating activity completion with learning success.
    """
    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    eval_list = list(evaluations or [])
    q_attempts = list(question_attempts or [])

    kp = topic_profile
    if kp is None:
        from backend.app.services.knowledge_profile_service import compute_topic_mastery_metrics

        kp = compute_topic_mastery_metrics(
            topic_id=topic_id,
            topic_title=topic_title,
            topic_title_telugu=topic_title_telugu,
            subject_id=subject_id,
            subject_name=subject_name,
            attempted_questions=attempted_questions,
            evaluations=eval_list,
            misconceptions=misconceptions,
            persisted_progress=persisted_progress,
            now=ref_now,
        )

    evaluated_n = len(eval_list)
    partial_count = sum(
        1 for ev in eval_list if 0.20 <= float(ev.get("score", 0.0) or 0.0) < 0.80
    )
    act_misc_n = int(kp.get("active_misconception_count") or 0)
    rep_misc_n = int(kp.get("repeated_misconception_count") or 0)
    kp_status = str(kp.get("status") or "not_started")

    # A. Learning Activity (NEVER equated to mastery)
    activity_dim = {
        "lessons_completed": max(0, int(lessons_completed or 0)),
        "questions_attempted": max(int(attempted_questions or 0), len(q_attempts)),
        "quizzes_completed": max(0, int(quizzes_completed or 0)),
        "revision_activities_completed": max(0, int(revision_activities_completed or 0)),
        "has_activity_without_evaluation": (
            max(0, int(lessons_completed or 0)) + max(int(attempted_questions or 0), len(q_attempts))
        ) > 0 and evaluated_n == 0,
        "activity_only_not_mastery": True,
    }

    # B. Immediate Understanding
    if evaluated_n == 0:
        imm_status = "missing_assessment"
    elif evaluated_n < MIN_EVIDENCE_ATTEMPTS:
        imm_status = "insufficient_evidence"
    elif kp_status == "strong" and act_misc_n == 0:
        imm_status = "demonstrated"
    elif float(kp.get("calibrated_mastery") or 0.0) >= 0.55 and rep_misc_n == 0:
        imm_status = "partial"
    else:
        imm_status = "needs_reinforcement"

    immediate_dim = {
        "status": imm_status,
        "evaluated_questions": evaluated_n,
        "correct_answers": int(kp.get("correct_answers") or 0),
        "partial_credit_answers": partial_count,
        "incorrect_answers": int(kp.get("incorrect_answers") or 0),
        "accuracy": kp.get("accuracy"),
        "average_score": kp.get("average_score"),
        "calibrated_mastery": kp.get("calibrated_mastery"),
        "active_misconception_count": act_misc_n,
        "repeated_misconception_count": rep_misc_n,
        "evidence_level": kp.get("evidence_level", "none"),
        "confidence_score": float(kp.get("confidence_score") or 0.0),
    }

    # C. Spaced Retention
    retention_dim = compute_spaced_retention_outcome(
        evaluations=eval_list,
        persisted_progress=persisted_progress,
        active_misconception_count=act_misc_n,
        now=ref_now,
    )

    # D. Knowledge Transfer (independent unfamiliar application)
    prior_q_texts: List[str] = []
    eligible_count = 0
    passed_count = 0
    rejected_memorized = 0
    for qa in q_attempts:
        q_text = qa.get("question_text") or ""
        ans_text = qa.get("transcript") or ""
        ev_present = qa.get("is_correct") is not None
        if not ev_present:
            prior_q_texts.append(q_text)
            continue
        t_eval = assess_transfer_answer_evidence(
            question_text=q_text,
            expected_answer=qa.get("expected_answer"),
            transcript=ans_text,
            is_correct=bool(qa.get("is_correct")),
            score=float(qa.get("score") or 0.0),
            has_active_misconception=bool(act_misc_n > 0 and qa.get("had_misconception")),
            difficulty=qa.get("difficulty"),
            prior_question_texts=prior_q_texts,
            explicit_focus=qa.get("explicit_focus"),
        )
        prior_q_texts.append(q_text)
        if t_eval["is_transfer_probe"]:
            eligible_count += 1
            if t_eval["transfer_verified"]:
                passed_count += 1
            elif bool(qa.get("is_correct")) and "echo" in str(t_eval.get("rejected_reason") or "").lower():
                rejected_memorized += 1
            elif bool(qa.get("is_correct")) and "tersely" in str(t_eval.get("rejected_reason") or "").lower():
                rejected_memorized += 1

    if eligible_count == 0 or passed_count == 0:
        transfer_status = "unverified"
        transfer_verified = False
        transfer_conf = 0.0 if eligible_count == 0 else 0.20
    elif passed_count >= 2:
        transfer_status = "verified_transfer"
        transfer_verified = True
        transfer_conf = min(0.95, round(0.65 + 0.1 * passed_count, 2))
    else:
        transfer_status = "emerging_transfer"
        transfer_verified = True
        transfer_conf = 0.55

    transfer_dim = {
        "status": transfer_status,
        "transfer_verified": transfer_verified,
        "eligible_transfer_questions": eligible_count,
        "transfer_passed_count": passed_count,
        "rejected_memorized_count": rejected_memorized,
        "confidence_score": transfer_conf,
        "note": (
            "Independent application not yet assessed; score intentionally unverified."
            if eligible_count == 0
            else (
                "Student independently applied concepts to unfamiliar problems."
                if transfer_verified
                else "Application checks attempted; independent transfer not yet demonstrated."
            )
        ),
    }

    # Longitudinal trajectory
    longitudinal = compute_longitudinal_trajectory(
        evaluations=eval_list,
        misconceptions=misconceptions,
        retention_summary=retention_dim,
        now=ref_now,
    )

    # E. Goal / Concept Assurance summary
    goal_dim = {
        "milestone_completed": milestone_completed,
        "prerequisite_ready": prerequisite_ready,
        "mastery_verified": imm_status == "demonstrated",
        "retention_verified": bool(retention_dim["retention_verified"]),
        "transfer_verified": transfer_verified,
        "assurance_stage": (
            "knowledge_retained"
            if retention_dim["retention_verified"] and imm_status == "demonstrated"
            else (
                "knowledge_transferred"
                if transfer_verified and imm_status == "demonstrated"
                else (
                    "immediate_mastery_verified"
                    if imm_status == "demonstrated"
                    else (
                        "learning_in_progress"
                        if evaluated_n > 0 or activity_dim["lessons_completed"] > 0
                        else "not_started"
                    )
                )
            )
        ),
    }

    return {
        "topic_id": topic_id,
        "topic_title": topic_title,
        "topic_title_telugu": topic_title_telugu,
        "subject_id": subject_id,
        "subject_name": subject_name,
        "activity": activity_dim,
        "immediate_understanding": immediate_dim,
        "retention": retention_dim,
        "knowledge_transfer": transfer_dim,
        "goal_achievement": goal_dim,
        "longitudinal": longitudinal,
    }


def evaluate_milestone_completion_evidence(
    *,
    milestone_type: str,
    topic_outcome: Dict[str, Any],
    kp_entry: Optional[Dict[str, Any]] = None,
    min_confidence: float = 0.5,
    min_questions: int = 3,
) -> Dict[str, Any]:
    """
    Deterministic, type-aware milestone completion check (zero LLM calls).

    Milestone types:
      - `concept_understanding`: requires strong mastery (`evaluated >= 3`, `conf >= 0.5`,
        `calibrated_mastery >= 0.80` / `status == 'strong'`, `active_misconceptions == 0`).
      - `retention`: requires `concept_understanding` PLUS verified spaced retention check (`>= 12h`).
      - `application`: requires `concept_understanding` PLUS verified independent transfer evidence.
      - `revision`: requires an evaluated spaced/revision check (`score >= 0.75`, `active_misconceptions == 0`)
        and NEVER completes merely because a revision task was scheduled or clicked.
    """
    kp = kp_entry or {}
    imm = topic_outcome.get("immediate_understanding") or {}
    ret = topic_outcome.get("retention") or {}
    tr = topic_outcome.get("knowledge_transfer") or {}

    m_type = (milestone_type or "concept_understanding").lower()
    if m_type not in ("concept_understanding", "retention", "application", "revision"):
        m_type = "concept_understanding"

    q_count = int(kp.get("evaluated_questions") or imm.get("evaluated_questions") or 0)
    conf = float(kp.get("confidence_score") or imm.get("confidence_score") or 0.0)
    active_misc = int(kp.get("active_misconception_count") or imm.get("active_misconception_count") or 0)
    mastery_ok = bool(
        (kp.get("status") == "strong" or imm.get("status") == "demonstrated")
        and conf >= min_confidence
        and q_count >= min_questions
        and active_misc == 0
    )

    missing: List[str] = []
    if not mastery_ok and m_type != "revision":
        if q_count < min_questions:
            missing.append("more_evaluated_checks_needed")
        if active_misc > 0:
            missing.append("resolve_active_misconceptions")
        if q_count >= min_questions and kp.get("status") != "strong":
            missing.append("reach_strong_mastery")

    if m_type == "concept_understanding":
        return {
            "milestone_type": m_type,
            "is_complete": mastery_ok,
            "missing_evidence": missing,
            "reason": (
                "Verified mastery criteria satisfied."
                if mastery_ok
                else "Requires verified evaluated understanding before completion."
            ),
        }

    if m_type == "retention":
        ret_ok = bool(ret.get("retention_verified")) and not bool(ret.get("evidence_expired"))
        if not ret_ok:
            missing.append("verified_spaced_retention_check")
        return {
            "milestone_type": m_type,
            "is_complete": mastery_ok and ret_ok,
            "missing_evidence": missing,
            "reason": (
                "Mastery and spaced retention verified."
                if (mastery_ok and ret_ok)
                else "Needs a verified follow-up recall check after a meaningful time gap."
            ),
        }

    if m_type == "application":
        tr_ok = bool(tr.get("transfer_verified")) and active_misc == 0
        if not tr_ok:
            missing.append("independent_transfer_check")
        return {
            "milestone_type": m_type,
            "is_complete": mastery_ok and tr_ok,
            "missing_evidence": missing,
            "reason": (
                "Concept understanding and independent application verified."
                if (mastery_ok and tr_ok)
                else "Requires independent application on an unfamiliar problem."
            ),
        }

    # Revision milestone: must have an evaluated follow-up or passing later check (not merely scheduled task)
    rev_passed = bool(
        active_misc == 0
        and (
            int(ret.get("retention_hits") or 0) >= 1
            or (
                int(imm.get("evaluated_questions") or 0) >= 2
                and float(imm.get("average_score") or 0.0) >= 0.75
                and int(ret.get("lapsed_checks") or 0) == 0
            )
        )
    )
    if active_misc > 0:
        missing.append("resolve_active_misconceptions")
    if not rev_passed:
        missing.append("completed_and_evaluated_revision_check")
    return {
        "milestone_type": "revision",
        "is_complete": rev_passed,
        "missing_evidence": missing,
        "reason": (
            "Evaluated revision check passed cleanly."
            if rev_passed
            else "Scheduling revision alone does not complete this milestone; complete an evaluated review check."
        ),
    }


def _format_bilingual_outcome_text(
    *,
    lang_mode: str,
    learned: List[str],
    demonstrated: List[str],
    retained: List[str],
    applied: List[str],
    needs_practice: List[str],
    missing_evidence: List[str],
    next_action_label: Optional[str],
) -> str:
    """Build student-friendly plain-language summary without statistical jargon or fake percentages."""
    if lang_mode == "te":
        parts = []
        if learned:
            parts.append(f"మీరు స్పష్టంగా నేర్చుకున్న అంశాలు: {', '.join(learned[:3])}.")
        if retained:
            parts.append(f"కొంత సమయం తర్వాత కూడా బాగా గుర్తుంచుకున్నవి: {', '.join(retained[:3])}.")
        if applied:
            parts.append(f"కొత్త ప్రశ్నలలో స్వతంత్రంగా ఉపయోగించగలిగినవి: {', '.join(applied[:3])}.")
        if needs_practice:
            parts.append(f"మరింత అభ్యాసం అవసరమైనవి: {', '.join(needs_practice[:3])}.")
        if missing_evidence:
            parts.append(f"అవగాహన నిర్ధారణ ఇంకా పూర్తి కానివి: {', '.join(missing_evidence[:3])}.")
        if not parts:
            parts.append("ఇంకా అభ్యాస ఆధారాలు నమోదు కాలేదు — ఒక చిన్న క్విజ్‌తో ప్రారంభిద్దాం.")
        if next_action_label:
            parts.append(f"తదుపరి సూచన: {next_action_label}")
        return " ".join(parts)

    if lang_mode == "tanglish":
        parts = []
        if learned:
            parts.append(f"Meeru clarity ga nerchukunna topics: {', '.join(learned[:3])}.")
        if retained:
            parts.append(f"Tarvata kooda gurthu unchukunna topics: {', '.join(retained[:3])}.")
        if applied:
            parts.append(f"Kotha questions lo independently apply chesinavi: {', '.join(applied[:3])}.")
        if needs_practice:
            parts.append(f"Inka practice avasaramaina topics: {', '.join(needs_practice[:3])}.")
        if missing_evidence:
            parts.append(f"Verification inka pending lo unna topics: {', '.join(missing_evidence[:3])}.")
        if not parts:
            parts.append("Inka evaluated evidence ledu — oka chinna quiz tho start cheddam!")
        if next_action_label:
            parts.append(f"Next step: {next_action_label}")
        return " ".join(parts)

    parts = []
    if demonstrated:
        parts.append(f"What you can currently demonstrate: {', '.join(demonstrated[:3])}.")
    elif learned:
        parts.append(f"Concepts making solid progress: {', '.join(learned[:3])}.")
    if retained:
        parts.append(f"Retained reliably over time: {', '.join(retained[:3])}.")
    if applied:
        parts.append(f"Applied independently on unfamiliar problems: {', '.join(applied[:3])}.")
    if needs_practice:
        parts.append(f"Needs more step-by-step practice: {', '.join(needs_practice[:3])}.")
    if missing_evidence:
        parts.append(f"Still awaiting verification evidence: {', '.join(missing_evidence[:3])}.")
    if not parts:
        parts.append("No verified quiz evaluations yet — start with a short check so we can measure real understanding.")
    if next_action_label:
        parts.append(f"Recommended next step: {next_action_label}")
    return " ".join(parts)


class LearningOutcomeService:
    """
    Student-scoped Learning Outcome Assurance & Longitudinal Intelligence aggregator.
    Every query strictly filters by `student_id`.
    """

    @classmethod
    async def _fetch_topic_activity_counts(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        topic_title_by_id: Dict[str, str],
        topic_id: Optional[str] = None,
    ) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]:
        """Count student-scoped lessons delivered, completed quizzes, and completed revision tasks."""
        lessons_by_topic: Dict[str, int] = {}
        turn_stmt = (
            select(ConversationSession.remediation_topic_id, ConversationSession.active_topic, ConversationTurn.agent_name)
            .join(ConversationTurn, ConversationTurn.session_id == ConversationSession.id)
            .where(
                ConversationSession.student_id == student_id,
                ConversationTurn.student_id == student_id,
                ConversationTurn.role == "tutor",
                ConversationTurn.agent_name.in_(["teaching_agent", "teacher"]),
            )
        )
        title_to_tid = {v.lower(): k for k, v in topic_title_by_id.items() if v}
        for rem_tid, act_topic, _agent in (await session.execute(turn_stmt)).all():
            tid = rem_tid if (rem_tid and rem_tid in topic_title_by_id) else None
            if tid is None and act_topic:
                tid = title_to_tid.get(str(act_topic).strip().lower())
            if tid and (topic_id is None or tid == topic_id):
                lessons_by_topic[tid] = lessons_by_topic.get(tid, 0) + 1

        quizzes_done_by_topic: Dict[str, int] = {}
        qz_stmt = select(Quiz.topic_id).where(
            Quiz.student_id == student_id,
            Quiz.status == "completed",
        )
        if topic_id is not None:
            qz_stmt = qz_stmt.where(Quiz.topic_id == topic_id)
        for (q_tid,) in (await session.execute(qz_stmt)).all():
            if q_tid:
                quizzes_done_by_topic[q_tid] = quizzes_done_by_topic.get(q_tid, 0) + 1

        rev_tasks_by_topic: Dict[str, int] = {}
        tsk_stmt = select(LearningTask.topic_id).where(
            LearningTask.student_id == student_id,
            LearningTask.status == "completed",
            LearningTask.task_type.in_(["revision_due", "revisit_weak_concept", "practice_misconception"]),
        )
        if topic_id is not None:
            tsk_stmt = tsk_stmt.where(LearningTask.topic_id == topic_id)
        for (t_tid,) in (await session.execute(tsk_stmt)).all():
            if t_tid:
                rev_tasks_by_topic[t_tid] = rev_tasks_by_topic.get(t_tid, 0) + 1

        return lessons_by_topic, quizzes_done_by_topic, rev_tasks_by_topic

    @classmethod
    async def _fetch_question_attempts_and_evals(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        topic_id: Optional[str] = None,
    ) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
        """Fetch student-isolated ordered QuizQuestion + StudentAnswer + EvaluationResult rows."""
        stmt = (
            select(Quiz.topic_id, Quiz.id, QuizQuestion, StudentAnswer, EvaluationResult)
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
        attempts_by_topic: Dict[str, List[Dict[str, Any]]] = {}
        evals_by_topic: Dict[str, List[Dict[str, Any]]] = {}

        for tid, qid, qq, ans, ev in rows:
            ev_dt = (ev.evaluated_at or ans.submitted_at) if ev is not None else ans.submitted_at
            attempts_by_topic.setdefault(tid, []).append(
                {
                    "quiz_id": qid,
                    "question_id": qq.id,
                    "question_text": qq.question_text,
                    "expected_answer": qq.expected_answer,
                    "difficulty": qq.difficulty,
                    "transcript": ans.transcript,
                    "submitted_at": ans.submitted_at,
                    "is_correct": bool(ev.is_correct) if ev is not None else None,
                    "score": float(ev.score) if ev is not None else None,
                    "had_misconception": bool(ev is not None and ev.misconceptions_json),
                    "evaluated_at": ev_dt,
                }
            )
            if ev is not None:
                evals_by_topic.setdefault(tid, []).append(
                    {
                        "quiz_id": qid,
                        "is_correct": bool(ev.is_correct),
                        "score": float(ev.score),
                        "evaluated_at": ev.evaluated_at or ans.submitted_at,
                    }
                )

        for tid, ev_list in evals_by_topic.items():
            ev_list.sort(key=lambda e: _ensure_utc(e.get("evaluated_at")) or datetime.min.replace(tzinfo=timezone.utc))
        for tid, att_list in attempts_by_topic.items():
            att_list.sort(key=lambda a: _ensure_utc(a.get("evaluated_at")) or datetime.min.replace(tzinfo=timezone.utc))

        return attempts_by_topic, evals_by_topic

    @classmethod
    async def validate_teaching_strategy_outcomes(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        topic_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Phase H + J Validation: Connect observed teaching strategies strictly for `student_id`
        to immediate understanding, practice, spaced retention, and independent transfer.
        """
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        conds = [
            StudentLearningMemory.student_id == student_id,
            StudentLearningMemory.memory_type == "strategy_outcome",
            StudentLearningMemory.is_active == 1,
        ]
        if topic_id is not None:
            conds.append(StudentLearningMemory.topic_id == topic_id)
        rows = list(
            (
                await session.execute(
                    select(StudentLearningMemory)
                    .where(*conds)
                    .order_by(desc(StudentLearningMemory.last_observed_at))
                    .limit(20)
                )
            )
            .scalars()
            .all()
        )

        # Fetch student-scoped topic retention/transfer signals when available
        attempts_by_topic, evals_by_topic = await cls._fetch_question_attempts_and_evals(
            session, student_id=student_id, topic_id=topic_id
        )

        strategies_out: List[Dict[str, Any]] = []
        best_verified: Optional[Dict[str, Any]] = None

        for row in rows:
            meta = _safe_json_loads(row.metadata_json)
            att = int(row.attempt_count or 0)
            succ = int(row.success_count or 0)
            recent_outs = [float(x) for x in (meta.get("recent_outcomes") or []) if isinstance(x, (int, float))]
            first_obs = _ensure_utc(row.created_at) or _ensure_utc(row.last_observed_at) or ref_now
            last_obs = _ensure_utc(row.last_observed_at) or first_obs
            span_days = round(max(0.0, (last_obs - first_obs).total_seconds() / 86400.0), 2)

            t_id = row.topic_id
            ret_hits = int(meta.get("retention_hits") or 0)
            transfer_hits = 0
            if t_id and t_id in attempts_by_topic:
                ret_info = compute_spaced_retention_outcome(
                    evaluations=evals_by_topic.get(t_id, []),
                    now=ref_now,
                )
                ret_hits = max(ret_hits, int(ret_info.get("retention_hits") or 0))
                prior_qs: List[str] = []
                for qa in attempts_by_topic.get(t_id, []):
                    if qa.get("is_correct") is not None:
                        t_chk = assess_transfer_answer_evidence(
                            question_text=qa.get("question_text"),
                            expected_answer=qa.get("expected_answer"),
                            transcript=qa.get("transcript"),
                            is_correct=bool(qa.get("is_correct")),
                            score=float(qa.get("score") or 0.0),
                            difficulty=qa.get("difficulty"),
                            prior_question_texts=prior_qs,
                        )
                        if t_chk["transfer_verified"]:
                            transfer_hits += 1
                    prior_qs.append(qa.get("question_text") or "")

            comparable = att >= MIN_STRATEGY_COMPARABLE_SAMPLES
            imm_rate = round(recent_outs[0], 3) if recent_outs else None
            subsequent_rate = (
                round(sum(recent_outs[1:]) / float(len(recent_outs[1:])), 3)
                if len(recent_outs) >= 2
                else None
            )

            entry = {
                "strategy_id": row.strategy_name or "standard_conceptual",
                "topic_id": t_id,
                "concept": row.title,
                "evidence_count": att,
                "confidence": round(float(row.confidence_score or 0.0), 3),
                "observation_period": {
                    "first_observed_at": _to_iso(first_obs),
                    "last_observed_at": _to_iso(last_obs),
                    "span_days": span_days,
                },
                "outcomes": {
                    "immediate_understanding_rate": imm_rate,
                    "subsequent_practice_rate": subsequent_rate,
                    "retention_verified_hits": ret_hits,
                    "independent_application_hits": transfer_hits,
                },
                "evidence_status": row.evidence_status,
                "attribution_verified": comparable,
                "attribution_note": (
                    "Comparable outcomes verified across multiple observations."
                    if comparable
                    else "Insufficient comparable evidence; using validated baseline/fallback strategy."
                ),
            }
            strategies_out.append(entry)
            if comparable and row.evidence_status in ("effective", "verified"):
                if best_verified is None or (entry["confidence"], succ) > (best_verified["confidence"], 0):
                    best_verified = entry

        return {
            "student_id": student_id,
            "topic_id": topic_id,
            "strategies_evaluated": len(strategies_out),
            "validated_strategy": best_verified["strategy_id"] if best_verified else None,
            "fallback_strategy": "standard_conceptual",
            "governance_note": "Advises runtime strategy choice only; core prompts, code, and weights remain immutable.",
            "strategies": strategies_out,
        }

    @classmethod
    async def get_topic_learning_outcome(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        topic_id: str,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Compute full 5-dimension outcome assurance strictly scoped to `(student_id, topic_id)`."""
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        topic = await session.get(Topic, topic_id)
        if topic is None:
            return {"exists": False, "topic_id": topic_id, "status": "unknown_topic"}

        kp_entry = await KnowledgeProfileService.get_topic_mastery_profile(
            session, student_id=student_id, topic_id=topic_id, now=ref_now
        )
        attempts_by_topic, evals_by_topic = await cls._fetch_question_attempts_and_evals(
            session, student_id=student_id, topic_id=topic_id
        )
        lessons_map, quizzes_map, rev_map = await cls._fetch_topic_activity_counts(
            session,
            student_id=student_id,
            topic_title_by_id={topic_id: topic.chapter_title},
            topic_id=topic_id,
        )
        lp = (
            await session.execute(
                select(LearningProgress).where(
                    LearningProgress.student_id == student_id,
                    LearningProgress.topic_id == topic_id,
                )
            )
        ).scalar_one_or_none()
        lp_dict = (
            {
                "mastery_score": lp.mastery_score,
                "practice_count": lp.practice_count,
                "last_practiced_at": lp.last_practiced_at,
                "needs_revision": lp.needs_revision,
                "retention_interval_days": lp.retention_interval_days,
                "next_review_due_at": lp.next_review_due_at,
                "successful_recalls": lp.successful_recalls,
                "last_reviewed_at": lp.last_reviewed_at,
            }
            if lp is not None
            else None
        )
        misc_rows = (
            await session.execute(
                select(StudentMisconception).where(
                    StudentMisconception.student_id == student_id,
                    StudentMisconception.topic_id == topic_id,
                )
            )
        ).scalars().all()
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
        q_att = attempts_by_topic.get(topic_id, [])
        ev_list = evals_by_topic.get(topic_id, [])

        return compute_topic_learning_outcome(
            topic_id=topic_id,
            topic_title=kp_entry.get("topic_title") or topic.chapter_title,
            topic_title_telugu=topic.chapter_title_telugu,
            subject_id=kp_entry.get("subject_id") or topic.subject_id,
            subject_name=kp_entry.get("subject_name"),
            lessons_completed=lessons_map.get(topic_id, 0),
            quizzes_completed=quizzes_map.get(topic_id, 0),
            revision_activities_completed=rev_map.get(topic_id, 0),
            attempted_questions=len(q_att),
            question_attempts=q_att,
            evaluations=ev_list,
            misconceptions=misc_dicts,
            persisted_progress=lp_dict,
            topic_profile=kp_entry,
            now=ref_now,
        )

    @classmethod
    async def build_student_outcome_report(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        topic_id: Optional[str] = None,
        knowledge_profile: Optional[Dict[str, Any]] = None,
        language: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Build a complete, plain-language, strictly student-scoped Learning Outcome Assurance
        and Longitudinal Intelligence report across all 5 dimensions (0 LLM calls).
        """
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        lang_mode = _resolve_lang_mode(language)
        kp = knowledge_profile
        if kp is None:
            kp = await KnowledgeProfileService.build_student_knowledge_profile(
                session, student_id=student_id, active_topic_id=topic_id, now=ref_now
            )

        attempts_by_topic, evals_by_topic = await cls._fetch_question_attempts_and_evals(
            session, student_id=student_id, topic_id=topic_id
        )
        lp_rows = list(
            (
                await session.execute(
                    select(LearningProgress).where(LearningProgress.student_id == student_id)
                )
            )
            .scalars()
            .all()
        )
        lp_by_topic = {r.topic_id: r for r in lp_rows}
        misc_rows = list(
            (
                await session.execute(
                    select(StudentMisconception).where(StudentMisconception.student_id == student_id)
                )
            )
            .scalars()
            .all()
        )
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

        # Index KP entries across buckets
        kp_by_topic: Dict[str, Dict[str, Any]] = {}
        for b in (
            "topics",
            "strong_topics",
            "weak_topics",
            "developing_topics",
            "revision_due_topics",
            "insufficient_evidence_topics",
            "improving_topics",
            "declining_topics",
        ):
            for item in kp.get(b) or []:
                if isinstance(item, dict) and item.get("topic_id"):
                    kp_by_topic[item["topic_id"]] = item
        if isinstance(kp.get("active_topic"), dict) and kp["active_topic"].get("topic_id"):
            kp_by_topic[kp["active_topic"]["topic_id"]] = kp["active_topic"]

        lesson_tids: set[str] = set()
        if topic_id is None:
            cs_rows = (
                await session.execute(
                    select(ConversationSession.remediation_topic_id, ConversationSession.active_topic)
                    .join(ConversationTurn, ConversationTurn.session_id == ConversationSession.id)
                    .where(
                        ConversationSession.student_id == student_id,
                        ConversationTurn.student_id == student_id,
                        ConversationTurn.role == "tutor",
                        ConversationTurn.agent_name.in_(["teaching_agent", "teacher"]),
                    )
                )
            ).all()
            cs_titles = set()
            for rem_tid, act_top in cs_rows:
                if rem_tid:
                    lesson_tids.add(rem_tid)
                elif act_top:
                    cs_titles.add(str(act_top).strip())
            if cs_titles:
                matched_tids = (
                    await session.execute(
                        select(Topic.id).where(Topic.chapter_title.in_(sorted(cs_titles)))
                    )
                ).scalars().all()
                lesson_tids.update(matched_tids)

        candidate_tids = (
            [topic_id]
            if topic_id
            else sorted(
                set(kp_by_topic.keys())
                | set(attempts_by_topic.keys())
                | set(lp_by_topic.keys())
                | set(misc_by_topic.keys())
                | lesson_tids
            )
        )

        # Load topic titles safely
        title_by_id: Dict[str, str] = {}
        telugu_by_id: Dict[str, Optional[str]] = {}
        if candidate_tids:
            t_rows = (
                await session.execute(select(Topic).where(Topic.id.in_(candidate_tids)))
            ).scalars().all()
            for tr in t_rows:
                title_by_id[tr.id] = tr.chapter_title
                telugu_by_id[tr.id] = tr.chapter_title_telugu

        lessons_map, quizzes_map, rev_map = await cls._fetch_topic_activity_counts(
            session,
            student_id=student_id,
            topic_title_by_id=title_by_id,
            topic_id=topic_id,
        )

        # Check active milestone completion map for goal dimension
        ms_rows = (
            await session.execute(
                select(StudyMilestone, StudyPlan)
                .join(StudyPlan, StudyMilestone.plan_id == StudyPlan.id)
                .where(StudyPlan.student_id == student_id, StudyMilestone.student_id == student_id)
                .order_by(desc(StudyPlan.created_at))
            )
        ).all()
        ms_by_topic: Dict[str, bool] = {}
        active_plan: Optional[StudyPlan] = None
        for ms_obj, plan_obj in ms_rows:
            if active_plan is None and plan_obj.status in ("active", "paused", "completed"):
                active_plan = plan_obj
            ms_by_topic.setdefault(ms_obj.topic_id, bool(ms_obj.is_completed == 1))

        topic_outcomes: List[Dict[str, Any]] = []
        demonstrated_names: List[str] = []
        learned_names: List[str] = []
        retained_names: List[str] = []
        applied_names: List[str] = []
        needs_practice_names: List[str] = []
        missing_evidence_names: List[str] = []
        all_evals: List[Dict[str, Any]] = []

        for tid in candidate_tids:
            if not tid:
                continue
            kp_entry = kp_by_topic.get(tid)
            t_title = (kp_entry or {}).get("topic_title") or title_by_id.get(tid)
            if not t_title:
                continue
            lp_obj = lp_by_topic.get(tid)
            lp_dict = (
                {
                    "mastery_score": lp_obj.mastery_score,
                    "practice_count": lp_obj.practice_count,
                    "last_practiced_at": lp_obj.last_practiced_at,
                    "needs_revision": lp_obj.needs_revision,
                    "retention_interval_days": lp_obj.retention_interval_days,
                    "next_review_due_at": lp_obj.next_review_due_at,
                    "successful_recalls": lp_obj.successful_recalls,
                    "last_reviewed_at": lp_obj.last_reviewed_at,
                }
                if lp_obj is not None
                else None
            )
            q_att = attempts_by_topic.get(tid, [])
            ev_list = evals_by_topic.get(tid, [])
            all_evals.extend(ev_list)

            out = compute_topic_learning_outcome(
                topic_id=tid,
                topic_title=t_title,
                topic_title_telugu=telugu_by_id.get(tid),
                subject_id=(kp_entry or {}).get("subject_id"),
                subject_name=(kp_entry or {}).get("subject_name"),
                lessons_completed=lessons_map.get(tid, 0),
                quizzes_completed=quizzes_map.get(tid, 0),
                revision_activities_completed=rev_map.get(tid, 0),
                attempted_questions=len(q_att),
                question_attempts=q_att,
                evaluations=ev_list,
                misconceptions=misc_by_topic.get(tid, []),
                persisted_progress=lp_dict,
                topic_profile=kp_entry,
                milestone_completed=ms_by_topic.get(tid),
                now=ref_now,
            )
            topic_outcomes.append(out)

            label = (out["topic_title_telugu"] or t_title) if lang_mode == "te" else t_title
            imm_st = out["immediate_understanding"]["status"]
            ret_st = out["retention"]["status"]
            if imm_st == "demonstrated":
                demonstrated_names.append(label)
                learned_names.append(label)
            elif imm_st == "partial":
                learned_names.append(label)
            elif imm_st == "needs_reinforcement" or out["longitudinal"]["status"] in ("regressing", "repeated_failure", "persistent_misconception"):
                needs_practice_names.append(label)

            if ret_st in ("short_term_verified", "retained", "long_term_retained"):
                retained_names.append(label)
            elif ret_st in ("recheck_needed", "retention_lapsed", "stale_reverification_needed"):
                if label not in needs_practice_names:
                    needs_practice_names.append(label)

            if out["knowledge_transfer"]["transfer_verified"]:
                applied_names.append(label)

            if imm_st in ("missing_assessment", "insufficient_evidence") or (
                imm_st == "demonstrated" and ret_st == "unverified"
            ):
                missing_evidence_names.append(label)

        all_evals.sort(key=lambda e: _ensure_utc(e.get("evaluated_at")) or datetime.min.replace(tzinfo=timezone.utc))
        overall_longitudinal = compute_longitudinal_trajectory(
            evaluations=all_evals,
            misconceptions=[m for lst in misc_by_topic.values() for m in lst],
            now=ref_now,
        )
        strategy_validation = await cls.validate_teaching_strategy_outcomes(
            session, student_id=student_id, topic_id=topic_id, now=ref_now
        )

        # Recommend single clear next action respecting priority (missing/needs practice > retention > transfer)
        next_action_label: Optional[str] = None
        if needs_practice_names:
            next_action_label = (
                f"Practice and strengthen {needs_practice_names[0]} with a step-by-step check."
                if lang_mode == "en"
                else (
                    f"{needs_practice_names[0]} topic ni step-by-step ga practice cheddam."
                    if lang_mode == "tanglish"
                    else f"{needs_practice_names[0]} లో దశలవారీ అభ్యాసం చేద్దాం."
                )
            )
        elif missing_evidence_names:
            next_action_label = (
                f"Complete a short check in {missing_evidence_names[0]} to verify lasting understanding."
                if lang_mode == "en"
                else (
                    f"{missing_evidence_names[0]} lo oka chinna check tho understanding verify cheddam."
                    if lang_mode == "tanglish"
                    else f"{missing_evidence_names[0]} లో చిన్న పరీక్షతో అవగాహనను నిర్ధారిద్దాం."
                )
            )
        elif demonstrated_names and not applied_names:
            next_action_label = (
                f"Try a real-world application problem in {demonstrated_names[0]}."
                if lang_mode == "en"
                else (
                    f"{demonstrated_names[0]} lo oka application question try cheddam."
                    if lang_mode == "tanglish"
                    else f"{demonstrated_names[0]} లో ఒక అన్వయ ప్రశ్న ప్రయత్నిద్దాం."
                )
            )

        summary_text = _format_bilingual_outcome_text(
            lang_mode=lang_mode,
            learned=learned_names,
            demonstrated=demonstrated_names,
            retained=retained_names,
            applied=applied_names,
            needs_practice=needs_practice_names,
            missing_evidence=missing_evidence_names,
            next_action_label=next_action_label,
        )

        return {
            "student_id": student_id,
            "topic_id": topic_id,
            "language": language or "en-IN",
            "learned_topics": learned_names,
            "currently_demonstrated": demonstrated_names,
            "retained_over_time": retained_names,
            "independent_application": applied_names,
            "needs_practice": needs_practice_names,
            "missing_evidence": missing_evidence_names,
            "next_recommended_action": next_action_label,
            "student_summary": summary_text,
            "totals": {
                "topics_with_activity": sum(
                    1
                    for o in topic_outcomes
                    if (o["activity"]["lessons_completed"] + o["activity"]["questions_attempted"]) > 0
                ),
                "demonstrated_count": len(demonstrated_names),
                "retained_count": len(retained_names),
                "transfer_verified_count": len(applied_names),
                "needs_practice_count": len(needs_practice_names),
                "unverified_evidence_count": len(missing_evidence_names),
            },
            "goal_achievement": {
                "active_goal_title": active_plan.title if active_plan else None,
                "goal_status": active_plan.status if active_plan else "no_active_goal",
                "milestones_completed": sum(1 for v in ms_by_topic.values() if v),
                "milestones_total": len(ms_by_topic),
            },
            "longitudinal": overall_longitudinal,
            "strategy_validation": strategy_validation,
            "topics": topic_outcomes,
        }
