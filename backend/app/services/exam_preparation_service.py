"""
Phase K — Autonomous Exam Preparation, Readiness Intelligence & Timed Practice Mock Service.

Builds purely on top of StudyMate AI's existing architecture (0 schema migrations,
strict `student_id` isolation, 0 unnecessary LLM calls):
  1. Natural-language exam goal extraction (English, Telugu, Tanglish)
  2. Evidence-driven, uncertainty-transparent Exam Readiness Assessment
  3. Prerequisite- and deadline-aware Autonomous Exam Preparation Planner
  4. Intelligent Mistake Analysis separating recurring misconceptions, prerequisite
     gaps, and isolated careless/ambiguous slips
  5. Recoverable Timed Practice Mock Examination lifecycle over `Quiz`, `QuizQuestion`,
     `StudentAnswer`, `EvaluationResult`, and `LearningTask`
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.curriculum import Topic
from backend.app.db.models.learner_memory import StudentMisconception
from backend.app.db.models.learning_runtime import LearningTask
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.models.study_plan import StudyPlan
from backend.app.services.curriculum_service import CurriculumService
from backend.app.services.knowledge_profile_service import KnowledgeProfileService
from backend.app.services.learner_memory_service import LearnerMemoryService
from backend.app.services.learning_outcome_service import LearningOutcomeService
from backend.app.services.learning_runtime_service import (
    LearningRuntimeService,
    _safe_json_loads,
)

# Valid mock examination scopes
VALID_MOCK_SCOPES: Tuple[str, ...] = (
    "topic_assessment",
    "chapter_assessment",
    "mixed_subject",
    "full_syllabus",
)

# Safe default pacing & timing bounds (minutes)
MIN_MOCK_DURATION_MINUTES: int = 5
MAX_MOCK_DURATION_MINUTES: int = 180
DEFAULT_MINUTES_PER_QUESTION: int = 3

# Bilingual & Tanglish exam intent matchers
_EXAM_PREP_RE = re.compile(
    r"\b("
    r"(?:prepare|prep|ready|getting\s+ready|study)\s+(?:me\s+)?for\s+(?:my\s+|the\s+)?.*?(?:exam|exams|examination|board|boards|test|tests|finals?|midterms?)"
    r"|(?:i\s+have|got)\s+(?:a|an|my)?\s*.*?(?:exam|exams|examination|board\s+exam)"
    r"|board\s+exams?"
    r"|help\s+me\s+revise\s+.+?\b(?:for\s+(?:my\s+|the\s+)?(?:exam|exams|examination|board|test)|syllabus)\b"
    r"|improve\s+my\s+.+?\s+marks"
    r")\b",
    re.IGNORECASE,
)
_EXAM_TELUGU_MARKERS = (
    "పరీక్షకు సిద్ధం",
    "పరీక్ష సిద్ధం",
    "బోర్డు పరీక్ష",
    "బోర్డు ఎగ్జామ్",
    "పరీక్ష ఉంది",
    "మార్కులు పెంచ",
)
_EXAM_READINESS_RE = re.compile(
    r"\b("
    r"am\s+i\s+ready\s+for\s+(?:my\s+|the\s+)?(?:exam|exams|examination|board)"
    r"|exam\s+readiness|readiness\s+for\s+(?:the\s+)?exam"
    r"|how\s+much\s+syllabus\s+(?:is\s+)?(?:still\s+|left|pending|completed|remaining)"
    r"|pending\s+syllabus|syllabus\s+coverage|am\s+i\s+prepared"
    r")\b",
    re.IGNORECASE,
)
_EXAM_READINESS_TE = (
    "పరీక్షకు సిద్ధంగా ఉన్నానా",
    "సిలబస్ ఎంత ఉంది",
    "ఇంకా ఎంత సిలబస్",
    "పరీక్ష సిద్ధత",
)
_MISTAKE_DIAGNOSIS_RE = re.compile(
    r"\b("
    r"why\s+am\s+i\s+getting\s+(?:(?:these|those|this|the|all|my)\s+)?(?:questions?|answers?|problems?|things?)?\s*wrong"
    r"|why\s+do\s+i\s+keep\s+(?:making|getting)\s+(?:mistakes|wrong)"
    r"|analyze\s+my\s+mistakes|mistake\s+analysis|where\s+am\s+i\s+going\s+wrong"
    r")\b",
    re.IGNORECASE,
)
_MISTAKE_DIAGNOSIS_TE = (
    "ఎందుకు తప్పు",
    "తప్పులు ఎందుకు",
    "పొరపాట్లు ఎందుకు",
)
_MOCK_EXAM_RE = re.compile(
    r"\b("
    r"(?:give|conduct|start|create|take|run)\s+(?:me\s+)?(?:a\s+)?(?:full\s+(?:syllabus\s+)?|mixed[- ]subject\s+|chapter\s+|timed\s+)?mock\s*(?:exam|examination|test)?"
    r"|full\s+(?:syllabus\s+)?mock"
    r"|timed\s+(?:mock|exam|examination|assessment)"
    r"|chapter\s+assessment"
    r"|mixed[- ]subject\s+(?:assessment|exam|test)"
    r")\b",
    re.IGNORECASE,
)
_MOCK_EXAM_TE = (
    "మాక్ ఎగ్జామ్",
    "మాక్ టెస్ట్",
    "సమగ్ర పరీక్ష",
    "అధ్యాయ పరీక్ష",
)
_MOCK_FINISH_RE = re.compile(
    r"^\s*(?:finish|submit|end|complete)\s+(?:mock|exam|test|mock\s+exam)\s*[!.]*$",
    re.IGNORECASE,
)

_GRADE_RE = re.compile(r"\b(?:class|grade|std|standard)\s*(\d{1,2})\b", re.IGNORECASE)
_DAYS_RE = re.compile(r"\bin\s+(\d{1,3})\s+(day|days|week|weeks|month|months)\b", re.IGNORECASE)
_NEXT_MONTH_RE = re.compile(r"\bnext\s+month\b", re.IGNORECASE)
_NEXT_WEEK_RE = re.compile(r"\bnext\s+week\b", re.IGNORECASE)
_DAILY_HOURS_RE = re.compile(r"\b(\d{1,2}(?:\.\d+)?)\s*(?:hr|hrs|hour|hours)\s*(?:per\s+day|a\s+day|daily)?\b", re.IGNORECASE)
_DAILY_MINS_RE = re.compile(r"\b(\d{2,3})\s*(?:min|mins|minute|minutes)\s*(?:per\s+day|a\s+day|daily)?\b", re.IGNORECASE)
_TARGET_PCT_RE = re.compile(r"\b(\d{2,3})\s*(?:%|percent|marks)\b", re.IGNORECASE)

_SUBJECT_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Mathematics", ("math", "maths", "mathematics", "గణితం")),
    ("Science", ("science", "విజ్ఞాన శాస్త్రం")),
    ("Physics", ("physics", "భౌతిక శాస్త్రం")),
    ("Chemistry", ("chemistry", "రసాయన శాస్త్రం")),
    ("Botany", ("botany", "వృక్షశాస్త్రం")),
    ("Zoology", ("zoology", "జంతుశాస్త్రం")),
    ("Biology", ("biology", "జీవశాస్త్రం")),
    ("Social Studies", ("social", "social studies", "సాంఘిక శాస్త్రం")),
    ("English", ("english", "ఇంగ్లీష్")),
)
_BOARD_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("NCERT / CBSE", ("cbse", "ncert")),
    ("SCERT Telangana", ("scert", "telangana board", "ts ssc", "ssc")),
    ("TSBIE / BIEAP", ("tsbie", "bieap", "ipe", "inter board")),
)


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _resolve_lang_mode(language: Optional[str], query_text: Optional[str] = None) -> str:
    txt = (query_text or "").lower()
    if any("\u0c00" <= ch <= "\u0c7f" for ch in (query_text or "")):
        return "te"
    if any(tok in txt for tok in ("mawa", "cheppu", "cheddam", "naku", "naaku", "ela", "unna")):
        return "tanglish"
    low = (language or "en-IN").strip().lower()
    if low == "tanglish":
        return "tanglish"
    if low.startswith("te"):
        return "te"
    return "en"


def classify_exam_interaction_intent(user_message: Optional[str]) -> Dict[str, Any]:
    """Deterministically detect exam-prep, readiness, mistake diagnosis, or mock requests."""
    msg = (user_message or "").strip()
    if not msg:
        return {"intent_type": None}
    low = msg.lower()

    if _MOCK_FINISH_RE.match(msg):
        return {"intent_type": "finish_mock"}
    if _MISTAKE_DIAGNOSIS_RE.search(low) or any(m in msg for m in _MISTAKE_DIAGNOSIS_TE):
        return {"intent_type": "mistake_diagnosis"}
    if _EXAM_READINESS_RE.search(low) or any(m in msg for m in _EXAM_READINESS_TE):
        return {"intent_type": "exam_readiness"}
    if _MOCK_EXAM_RE.search(low) or any(m in msg for m in _MOCK_EXAM_TE):
        return {"intent_type": "mock_exam"}
    if _EXAM_PREP_RE.search(low) or any(m in msg for m in _EXAM_TELUGU_MARKERS):
        return {"intent_type": "exam_prep"}
    return {"intent_type": None}


def parse_exam_goal_request(
    user_message: Optional[str],
    *,
    student_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Extract structured exam preparation metadata from English, Telugu, or Tanglish input
    without inventing unavailable official exam dates or marking schemes.
    """
    text = (user_message or "").strip()
    low = text.lower()
    ctx = student_context or {}
    intent_info = classify_exam_interaction_intent(text)
    intent_type = intent_info.get("intent_type")

    if intent_type not in ("exam_prep", "mock_exam", "exam_readiness"):
        return {"is_exam_request": False, "intent_type": intent_type}

    # Grade extraction (or conservative fallback to authenticated student's grade)
    grade_match = _GRADE_RE.search(text)
    parsed_grade = int(grade_match.group(1)) if grade_match else ctx.get("grade_or_year")
    grade_source = "explicit" if grade_match else ("student_profile" if parsed_grade is not None else "missing")

    # Board / curriculum extraction
    board = None
    for canonical_board, keys in _BOARD_ALIASES:
        if any(re.search(rf"\b{re.escape(k)}\b", low) for k in keys):
            board = canonical_board
            break

    # Subject extraction
    subject_hint: Optional[str] = None
    for canonical_subj, aliases in _SUBJECT_ALIASES:
        for al in aliases:
            if any("\u0c00" <= c <= "\u0c7f" for c in al):
                if al in text:
                    subject_hint = canonical_subj
                    break
            elif re.search(rf"\b{re.escape(al)}\b", low):
                subject_hint = canonical_subj
                break
        if subject_hint:
            break

    is_full_syllabus = bool(
        re.search(r"\b(board\s+exams?|all\s+subjects|full\s+(?:syllabus\s+)?mock|complete\s+syllabus)\b", low)
    )
    if is_full_syllabus and subject_hint is None:
        subject_hint = "all"

    # Mock scope detection
    mock_scope = "full_syllabus"
    if "mixed" in low:
        mock_scope = "mixed_subject"
    elif "chapter" in low:
        mock_scope = "chapter_assessment"
    elif subject_hint and subject_hint != "all" and intent_type == "mock_exam":
        mock_scope = "mixed_subject"

    # Examination timeline extraction (never invent an official date)
    days_until_exam: Optional[int] = None
    date_source = "unspecified"
    m_days = _DAYS_RE.search(text)
    if m_days:
        qty = int(m_days.group(1))
        unit = m_days.group(2).lower()
        mult = 30 if unit.startswith("month") else (7 if unit.startswith("week") else 1)
        days_until_exam = max(1, min(180, qty * mult))
        date_source = "explicit_timeframe"
    elif _NEXT_MONTH_RE.search(low):
        days_until_exam = 30
        date_source = "approximate_next_month"
    elif _NEXT_WEEK_RE.search(low):
        days_until_exam = 7
        date_source = "approximate_next_week"

    # Available daily study time
    daily_minutes: Optional[int] = None
    m_hrs = _DAILY_HOURS_RE.search(text)
    m_mins = _DAILY_MINS_RE.search(text)
    if m_hrs:
        daily_minutes = max(15, min(600, round(float(m_hrs.group(1)) * 60)))
    elif m_mins:
        daily_minutes = max(15, min(600, int(m_mins.group(1))))

    # Target performance if stated
    target_pct: Optional[int] = None
    m_pct = _TARGET_PCT_RE.search(text)
    if m_pct:
        val = int(m_pct.group(1))
        if 30 <= val <= 100:
            target_pct = val

    # Clarification ONLY when essential details cannot be inferred at all (e.g. "Prepare me for my exam" with no grade & no subject)
    missing_fields: List[str] = []
    if parsed_grade is None:
        missing_fields.append("grade_or_year")
    if intent_type == "exam_prep" and subject_hint is None and not is_full_syllabus:
        # Subject can still default conservatively to enrolled syllabus when generic "board exams",
        # only ask when message gives neither board/full-syllabus cue nor subject.
        missing_fields.append("subject_or_scope")

    clarification_needed = bool(missing_fields)
    clarification_question: Optional[str] = None
    if clarification_needed:
        if "grade_or_year" in missing_fields and "subject_or_scope" in missing_fields:
            clarification_question = (
                "Which class/grade and subject(s) are you preparing for, and roughly when is your exam?"
            )
        elif "grade_or_year" in missing_fields:
            clarification_question = "Which class or year is this examination for?"
        else:
            clarification_question = (
                "Which subject(s) are in your exam (or would you like a full syllabus board-exam plan), "
                "and roughly how many days remain?"
            )

    goal_title = (
        f"Class {parsed_grade} {subject_hint + ' ' if subject_hint and subject_hint != 'all' else ''}Exam Preparation"
        if parsed_grade
        else (f"{subject_hint} Exam Preparation" if subject_hint and subject_hint != "all" else "Exam Preparation Plan")
    )

    return {
        "is_exam_request": True,
        "intent_type": intent_type,
        "grade_or_year": parsed_grade,
        "grade_source": grade_source,
        "board_or_curriculum": board,
        "subject_hint": subject_hint,
        "mock_scope": mock_scope,
        "days_until_exam": days_until_exam,
        "date_source": date_source,
        "daily_study_minutes": daily_minutes,
        "target_score_pct": target_pct,
        "goal_title": goal_title.strip(),
        "clarification_needed": clarification_needed,
        "missing_fields": missing_fields,
        "clarification_question": clarification_question,
        "official_blueprint_verified": False,
        "simulation_disclaimer": (
            "Preparation and mock assessments align with your enrolled syllabus; "
            "no official examination blueprint or marking scheme is assumed unless explicitly configured."
        ),
    }


def _classify_topic_readiness_state(topic_outcome: Optional[Dict[str, Any]]) -> str:
    """
    Map a topic's verified 5-dimension outcome into honest, non-inflated readiness categories.
    """
    if not topic_outcome:
        return "not_studied"

    act = topic_outcome.get("activity") or {}
    imm = topic_outcome.get("immediate_understanding") or {}
    ret = topic_outcome.get("retention") or {}
    tr = topic_outcome.get("knowledge_transfer") or {}
    longi = topic_outcome.get("longitudinal") or {}

    lessons = int(act.get("lessons_completed") or 0)
    attempted = int(act.get("questions_attempted") or 0)
    evaluated = int(imm.get("evaluated_questions") or 0)
    act_misc = int(imm.get("active_misconception_count") or 0)
    imm_status = str(imm.get("status") or "missing_assessment")
    ret_status = str(ret.get("status") or "missing_assessment")
    ret_verified = bool(ret.get("retention_verified"))
    tr_verified = bool(tr.get("transfer_verified"))
    long_status = str(longi.get("status") or "missing_assessment")

    if act_misc > 0:
        return "needs_reinforcement"

    if evaluated == 0:
        if lessons > 0 or attempted > 0:
            return "studied_not_evaluated"
        return "not_studied"

    if imm_status == "needs_reinforcement" or ret_status in ("retention_lapsed", "recheck_needed") or long_status in (
        "regressing",
        "repeated_failure",
        "persistent_misconception",
    ):
        return "needs_reinforcement"

    if imm_status == "insufficient_evidence":
        return "insufficient_evidence"

    if imm_status == "demonstrated":
        if ret_verified and tr_verified:
            return "application_demonstrated"
        if ret_verified:
            return "retention_verified"
        return "demonstrated_understanding"

    return "needs_reinforcement"


class ExamPreparationService:
    """
    Student-scoped Exam Readiness Intelligence, Preparation Planner, Mistake Analyzer,
    and Recoverable Timed Mock Examination Engine (zero DB schema changes).
    """

    @classmethod
    async def compute_exam_readiness(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        subject_hint: Optional[str] = None,
        days_until_exam: Optional[int] = None,
        knowledge_profile: Optional[Dict[str, Any]] = None,
        outcome_report: Optional[Dict[str, Any]] = None,
        language: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Compute evidence-driven exam readiness strictly scoped to `student_id`'s enrolled syllabus.
        Does NOT equate syllabus completion with readiness and never guarantees exam marks.
        """
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        curriculum_payload = await CurriculumService.get_curriculum_for_student(session, student_id)
        curriculum_tree = curriculum_payload.get("curriculum") or []

        kp = knowledge_profile
        if kp is None:
            kp = await KnowledgeProfileService.build_student_knowledge_profile(
                session, student_id=student_id, now=ref_now
            )
        out_report = outcome_report
        if out_report is None:
            out_report = await LearningOutcomeService.build_student_outcome_report(
                session,
                student_id=student_id,
                knowledge_profile=kp,
                language=language,
                now=ref_now,
            )

        outcomes_by_tid: Dict[str, Dict[str, Any]] = {
            o["topic_id"]: o
            for o in (out_report.get("topics") or [])
            if isinstance(o, dict) and o.get("topic_id")
        }

        hint_low = (subject_hint or "").strip().lower()
        filter_subj = hint_low and hint_low != "all"

        aligned_topics: List[Dict[str, Any]] = []
        subject_names: List[str] = []
        source_boards: List[str] = []
        for subj in curriculum_tree:
            s_name = str(subj.get("subject_name") or "")
            s_low = s_name.lower()
            if filter_subj and hint_low not in s_low and s_low not in hint_low:
                # Special helpful mapping for BiPC "Biology" -> Botany & Zoology
                if not (hint_low == "biology" and s_low in ("botany", "zoology")):
                    continue
            if s_name and s_name not in subject_names:
                subject_names.append(s_name)
            if subj.get("source_board") and subj["source_board"] not in source_boards:
                source_boards.append(subj["source_board"])

            for t in subj.get("topics") or []:
                aligned_topics.append(
                    {
                        "topic_id": t["topic_id"],
                        "subject_id": subj.get("subject_id"),
                        "subject_name": s_name,
                        "chapter_number": int(t.get("chapter_number") or 0),
                        "chapter_title": t.get("chapter_title") or "",
                        "chapter_title_telugu": t.get("chapter_title_telugu"),
                    }
                )

        aligned_topics.sort(key=lambda x: (x["subject_name"], x["chapter_number"], x["chapter_title"]))
        total_topics = len(aligned_topics)

        # Fetch mock exam history scoped strictly to student_id and aligned syllabus topics
        topic_ids_set = {t["topic_id"] for t in aligned_topics}
        quiz_rows = list(
            (
                await session.execute(
                    select(Quiz)
                    .where(
                        Quiz.student_id == student_id,
                        Quiz.status == "completed",
                    )
                    .order_by(Quiz.created_at.asc())
                )
            )
            .scalars()
            .all()
        )
        completed_mocks: List[Dict[str, Any]] = []
        completed_assessments: List[Dict[str, Any]] = []
        for qz in quiz_rows:
            if qz.topic_id in topic_ids_set or not topic_ids_set:
                entry = {
                    "quiz_id": qz.id,
                    "score_percentage": round(float(qz.score_percentage or 0.0), 1),
                    "difficulty": qz.difficulty,
                    "created_at": qz.created_at.isoformat() if qz.created_at else None,
                }
                completed_assessments.append(entry)
                if str(qz.id).startswith("mock_"):
                    completed_mocks.append(entry)

        # Evaluate each syllabus topic honestly across distinct dimensions
        state_counts: Dict[str, int] = {
            "not_studied": 0,
            "studied_not_evaluated": 0,
            "insufficient_evidence": 0,
            "needs_reinforcement": 0,
            "demonstrated_understanding": 0,
            "retention_verified": 0,
            "application_demonstrated": 0,
        }
        topic_breakdown: List[Dict[str, Any]] = []
        unassessed_topics: List[Dict[str, Any]] = []
        weak_or_gap_topics: List[Dict[str, Any]] = []
        revision_needed_topics: List[Dict[str, Any]] = []
        total_evaluated_checks = 0
        total_misc = 0
        distinct_questions_answered = 0
        conf_sum = 0.0

        for t in aligned_topics:
            tid = t["topic_id"]
            t_out = outcomes_by_tid.get(tid)
            r_state = _classify_topic_readiness_state(t_out)
            state_counts[r_state] = state_counts.get(r_state, 0) + 1

            imm = (t_out or {}).get("immediate_understanding") or {}
            ret = (t_out or {}).get("retention") or {}
            tr = (t_out or {}).get("knowledge_transfer") or {}
            act = (t_out or {}).get("activity") or {}

            ev_q = int(imm.get("evaluated_questions") or 0)
            act_misc = int(imm.get("active_misconception_count") or 0)
            total_evaluated_checks += ev_q
            total_misc += act_misc
            distinct_questions_answered += int(act.get("questions_attempted") or 0)
            conf_sum += float(imm.get("confidence_score") or 0.0)

            entry = {
                "topic_id": tid,
                "subject_name": t["subject_name"],
                "chapter_number": t["chapter_number"],
                "chapter_title": t["chapter_title"],
                "chapter_title_telugu": t.get("chapter_title_telugu"),
                "readiness_state": r_state,
                "evaluated_questions": ev_q,
                "accuracy": imm.get("accuracy"),
                "calibrated_mastery": imm.get("calibrated_mastery"),
                "confidence_score": float(imm.get("confidence_score") or 0.0),
                "retention_status": ret.get("status", "missing_assessment"),
                "retention_verified": bool(ret.get("retention_verified")),
                "transfer_status": tr.get("status", "unverified"),
                "transfer_verified": bool(tr.get("transfer_verified")),
                "active_misconception_count": act_misc,
            }
            topic_breakdown.append(entry)

            if r_state in ("not_studied", "studied_not_evaluated", "insufficient_evidence"):
                unassessed_topics.append(entry)
            if r_state == "needs_reinforcement":
                weak_or_gap_topics.append(entry)
            if bool(ret.get("due_for_check")) or r_state == "needs_reinforcement":
                revision_needed_topics.append(entry)

        studied_or_attempted = total_topics - state_counts["not_studied"]
        evaluated_topics = (
            total_topics - state_counts["not_studied"] - state_counts["studied_not_evaluated"]
        )
        demonstrated_topics = (
            state_counts["demonstrated_understanding"]
            + state_counts["retention_verified"]
            + state_counts["application_demonstrated"]
        )
        retained_topics = state_counts["retention_verified"] + state_counts["application_demonstrated"]
        transfer_topics = state_counts["application_demonstrated"]

        denom = float(max(1, total_topics))
        syllabus_coverage_ratio = round(studied_or_attempted / denom, 3) if total_topics else 0.0
        assessment_coverage_ratio = round(evaluated_topics / denom, 3) if total_topics else 0.0
        verified_mastery_ratio = round(demonstrated_topics / denom, 3) if total_topics else 0.0
        retention_coverage_ratio = round(retained_topics / denom, 3) if total_topics else 0.0
        transfer_coverage_ratio = round(transfer_topics / denom, 3) if total_topics else 0.0
        evidence_confidence = round(conf_sum / denom, 3) if total_topics else 0.0

        # Distinguish genuine readiness from raw activity/syllabus completion
        if total_topics == 0 or total_evaluated_checks < 3 or assessment_coverage_ratio < 0.25:
            readiness_band = "insufficient_evidence"
        elif verified_mastery_ratio >= 0.80 and retention_coverage_ratio >= 0.50 and transfer_coverage_ratio >= 0.25 and total_misc == 0:
            readiness_band = "strongly_prepared"
        elif verified_mastery_ratio >= 0.60 and len(weak_or_gap_topics) == 0:
            readiness_band = "exam_ready_developing"
        elif verified_mastery_ratio >= 0.30 or evaluated_topics >= 2:
            readiness_band = "building_readiness"
        else:
            readiness_band = "early_preparation"

        # Longitudinal readiness trend (avoiding duplicate-question inflation)
        mock_scores = [m["score_percentage"] for m in completed_mocks]
        readiness_trend = "insufficient_data"
        if len(mock_scores) >= 2:
            delta_mock = mock_scores[-1] - mock_scores[0]
            if delta_mock >= 8.0:
                readiness_trend = "improving"
            elif delta_mock <= -8.0:
                readiness_trend = "declining"
            else:
                readiness_trend = "stable"
        else:
            readiness_trend = str((out_report.get("longitudinal") or {}).get("trend") or "insufficient_data")

        limitations: List[str] = []
        if unassessed_topics:
            limitations.append(
                f"{len(unassessed_topics)} of {total_topics} syllabus topic(s) lack sufficient evaluated evidence."
            )
        if demonstrated_topics > retained_topics:
            limitations.append(
                f"{demonstrated_topics - retained_topics} topic(s) have immediate understanding but unverified spaced retention."
            )
        if total_topics > 0 and transfer_topics == 0:
            limitations.append("Independent application/transfer to unfamiliar questions has not yet been demonstrated.")
        limitations.append("No official examination board marking scheme or blueprint is configured; estimates reflect syllabus practice evidence only.")

        lang_mode = _resolve_lang_mode(language)
        if lang_mode == "te":
            summary_txt = (
                f"మొత్తం {total_topics} సిలబస్ అంశాలలో {evaluated_topics} అంశాలపై మూల్యాంకనం జరిగింది; "
                f"{demonstrated_topics} అంశాలలో అవగాహన, {retained_topics} అంశాలలో దీర్ఘకాల గుర్తుంచుకోవడం నిర్ధారించబడింది. "
                f"ఇంకా {len(unassessed_topics)} అంశాలకు అభ్యాస ఆధారాలు అవసరం మరియు {len(weak_or_gap_topics)} అంశాలకు బలోపేతం అవసరం."
            )
        elif lang_mode == "tanglish":
            summary_txt = (
                f"Motham {total_topics} syllabus topics lo {evaluated_topics} evaluated ayyayi; "
                f"{demonstrated_topics} demonstrated, {retained_topics} retention verified. "
                f"Inka {len(unassessed_topics)} topics unassessed unnai, {len(weak_or_gap_topics)} topics practice kavali."
            )
        else:
            summary_txt = (
                f"Assessed {evaluated_topics} of {total_topics} syllabus topics: "
                f"{demonstrated_topics} demonstrated understanding, {retained_topics} retention verified, "
                f"{transfer_topics} application verified. {len(unassessed_topics)} topic(s) still lack full evaluation "
                f"and {len(weak_or_gap_topics)} need targeted reinforcement."
            )

        return {
            "student_id": student_id,
            "education_level": curriculum_payload.get("education_level"),
            "grade_or_year": curriculum_payload.get("grade_or_year"),
            "group_stream": curriculum_payload.get("group_stream"),
            "subjects": subject_names,
            "source_boards": source_boards,
            "days_until_exam": days_until_exam,
            "readiness_band": readiness_band,
            "readiness_trend": readiness_trend,
            "never_promises_exam_score": True,
            "official_blueprint_verified": False,
            "dimensions": {
                "syllabus_coverage_ratio": syllabus_coverage_ratio,
                "assessment_coverage_ratio": assessment_coverage_ratio,
                "verified_mastery_ratio": verified_mastery_ratio,
                "retention_coverage_ratio": retention_coverage_ratio,
                "transfer_coverage_ratio": transfer_coverage_ratio,
                "evidence_confidence": evidence_confidence,
                "recurring_misconceptions_count": total_misc,
                "activity_not_equal_to_readiness": True,
            },
            "counts": {
                "total_syllabus_topics": total_topics,
                "studied_or_attempted_topics": studied_or_attempted,
                "evaluated_topics": evaluated_topics,
                "evaluated_checks_total": total_evaluated_checks,
                "distinct_questions_answered": distinct_questions_answered,
                "demonstrated_topics": demonstrated_topics,
                "retention_verified_topics": retained_topics,
                "transfer_verified_topics": transfer_topics,
                "weak_or_gap_topics": len(weak_or_gap_topics),
                "unassessed_topics": len(unassessed_topics),
                "completed_mock_exams": len(completed_mocks),
            },
            "state_breakdown": state_counts,
            "weak_topics": weak_or_gap_topics,
            "unassessed_topics": unassessed_topics,
            "revision_needed_topics": revision_needed_topics,
            "topics": topic_breakdown,
            "mock_history": completed_mocks,
            "limitations_and_uncertainty": limitations,
            "student_summary": summary_txt,
        }

    @classmethod
    async def build_autonomous_preparation_plan(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        readiness: Optional[Dict[str, Any]] = None,
        subject_hint: Optional[str] = None,
        days_until_exam: Optional[int] = None,
        daily_study_minutes: Optional[int] = None,
        language: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Build a conflict-free, prerequisite-ordered, deadline-aware preparation strategy.
        Never schedules already mastered + retained topics unnecessarily unless due for review.
        """
        rd = readiness
        if rd is None:
            rd = await cls.compute_exam_readiness(
                session,
                student_id=student_id,
                subject_hint=subject_hint,
                days_until_exam=days_until_exam,
                language=language,
                now=now,
            )

        topics = list(rd.get("topics") or [])
        # Order weak/gap topics by chapter prerequisite order FIRST
        prioritized_steps: List[Dict[str, Any]] = []
        skipped_mastered: List[str] = []

        # 1. Weak / Needs reinforcement (prerequisite chapter order ascending)
        weak_sorted = sorted(
            [t for t in topics if t["readiness_state"] == "needs_reinforcement"],
            key=lambda x: (x["chapter_number"], x["topic_id"]),
        )
        for t in weak_sorted:
            activity_type = "mistake_correction" if t["active_misconception_count"] > 0 else "weak_topic_remediation"
            prioritized_steps.append(
                {
                    "order": len(prioritized_steps) + 1,
                    "topic_id": t["topic_id"],
                    "topic_title": t["chapter_title"],
                    "subject_name": t["subject_name"],
                    "chapter_number": t["chapter_number"],
                    "activity_type": activity_type,
                    "recommended_agent": "teaching_agent",
                    "priority": 95 if t["active_misconception_count"] > 0 else 88,
                    "reason": "Fix recurring mistakes / strengthen weak chapter prerequisite before advancing.",
                }
            )

        # 2. Retention checks due on previously learned chapters
        due_rev = sorted(
            [
                t
                for t in topics
                if t["readiness_state"] in ("demonstrated_understanding", "retention_verified")
                and t["retention_status"] in ("unverified", "recheck_needed", "stale_reverification_needed")
            ],
            key=lambda x: (x["chapter_number"], x["topic_id"]),
        )
        for t in due_rev:
            prioritized_steps.append(
                {
                    "order": len(prioritized_steps) + 1,
                    "topic_id": t["topic_id"],
                    "topic_title": t["chapter_title"],
                    "subject_name": t["subject_name"],
                    "chapter_number": t["chapter_number"],
                    "activity_type": "retention_verification",
                    "recommended_agent": "quiz_agent",
                    "priority": 78,
                    "reason": "Verify lasting recall via spaced check rather than assuming immediate fluency lasts.",
                }
            )

        # 3. Unassessed / insufficient evidence syllabus topics (prerequisite order)
        unassessed_sorted = sorted(
            [t for t in topics if t["readiness_state"] in ("not_studied", "studied_not_evaluated", "insufficient_evidence")],
            key=lambda x: (x["chapter_number"], x["topic_id"]),
        )
        for t in unassessed_sorted:
            act_type = "targeted_practice" if t["readiness_state"] in ("studied_not_evaluated", "insufficient_evidence") else "concept_explanation"
            agent = "quiz_agent" if act_type == "targeted_practice" else "teaching_agent"
            prioritized_steps.append(
                {
                    "order": len(prioritized_steps) + 1,
                    "topic_id": t["topic_id"],
                    "topic_title": t["chapter_title"],
                    "subject_name": t["subject_name"],
                    "chapter_number": t["chapter_number"],
                    "activity_type": act_type,
                    "recommended_agent": agent,
                    "priority": 72 if t["readiness_state"] == "insufficient_evidence" else 68,
                    "reason": "Cover pending syllabus chapter with grounded concept check.",
                }
            )

        # 4. Already demonstrated + retained + applied topics without lapse -> do NOT waste study time
        for t in topics:
            if t["readiness_state"] in ("retention_verified", "application_demonstrated") and t["retention_status"] in ("retained", "long_term_retained"):
                skipped_mastered.append(t["topic_id"])

        # 5. Timed mock examination checkpoint once core gaps/coverage exist OR deadline approaching
        if topics:
            prioritized_steps.append(
                {
                    "order": len(prioritized_steps) + 1,
                    "topic_id": None,
                    "topic_title": "Practice Mock Examination",
                    "subject_name": ", ".join(rd.get("subjects") or []) or "Syllabus",
                    "chapter_number": None,
                    "activity_type": "timed_mock_examination",
                    "recommended_agent": "quiz_agent",
                    "priority": 82 if (not weak_sorted and days_until_exam and days_until_exam <= 14) else 62,
                    "reason": "Validate integrated readiness under timed practice simulation conditions.",
                }
            )

        # Time pacing summary (Pomodoro-safe, realistic)
        eff_days = days_until_exam or 30
        eff_daily_mins = daily_study_minutes or 60
        topics_to_cover = len(weak_sorted) + len(unassessed_sorted)
        pomodoro_blocks_per_day = max(1, min(4, eff_daily_mins // 30))

        return {
            "student_id": student_id,
            "days_until_exam": days_until_exam,
            "daily_study_minutes": eff_daily_mins,
            "pomodoro_blocks_per_day": pomodoro_blocks_per_day,
            "urgency": "high" if (eff_days <= 10 and topics_to_cover >= 3) else ("moderate" if eff_days <= 30 else "steady"),
            "next_recommended_activity": prioritized_steps[0] if prioritized_steps else None,
            "prioritized_steps": prioritized_steps,
            "skipped_mastered_topic_ids": skipped_mastered,
            "official_blueprint_verified": False,
        }

    @classmethod
    async def analyze_exam_mistakes(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        quiz_id: Optional[str] = None,
        topic_id: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Diagnose why a student missed questions: separating recurring conceptual misconceptions,
        unmet prerequisites, and isolated careless/ambiguous slips without over-claiming causes.
        """
        stmt = (
            select(Quiz, QuizQuestion, StudentAnswer, EvaluationResult, Topic)
            .join(QuizQuestion, StudentAnswer.question_id == QuizQuestion.id)
            .join(Quiz, QuizQuestion.quiz_id == Quiz.id)
            .join(EvaluationResult, EvaluationResult.answer_id == StudentAnswer.id)
            .join(Topic, Quiz.topic_id == Topic.id)
            .where(
                Quiz.student_id == student_id,
                QuizQuestion.student_id == student_id,
                StudentAnswer.student_id == student_id,
                EvaluationResult.student_id == student_id,
                (EvaluationResult.is_correct == 0) | (EvaluationResult.score < 0.75),
            )
            .order_by(desc(EvaluationResult.evaluated_at))
            .limit(20)
        )
        if quiz_id:
            stmt = stmt.where(Quiz.id == quiz_id)
        if topic_id:
            stmt = stmt.where(Quiz.topic_id == topic_id)

        rows = (await session.execute(stmt)).all()
        active_miscs = await LearnerMemoryService.get_active_misconceptions(session, student_id=student_id)
        misc_by_topic: Dict[str, List[Dict[str, Any]]] = {}
        for m in active_miscs:
            misc_by_topic.setdefault(m["topic_id"], []).append(m)

        # Resolve effective alternative strategy from Phase H/G memory
        from backend.app.services.personal_memory_service import PersonalTeacherMemoryService

        strat_intel = await PersonalTeacherMemoryService.get_strategy_intelligence(
            session, student_id=student_id, topic_id=topic_id
        )

        # Curriculum lookup for unmet earlier-chapter prerequisites
        curr_payload = await CurriculumService.get_curriculum_for_student(session, student_id)
        kp = await KnowledgeProfileService.build_student_knowledge_profile(session, student_id=student_id)
        weak_tids = {w["topic_id"] for w in (kp.get("weak_topics") or []) if w.get("topic_id")}

        mistakes_out: List[Dict[str, Any]] = []
        category_counts: Dict[str, int] = {}
        affected_topic_ids: List[str] = []

        for qz, qq, _ans, ev, top in rows:
            tid = top.id
            if tid not in affected_topic_ids:
                affected_topic_ids.append(tid)
            ev_misc_raw = None
            if ev.misconceptions_json:
                try:
                    ev_misc_raw = json.loads(ev.misconceptions_json)
                except Exception:
                    ev_misc_raw = ev.misconceptions_json
            topic_miscs = misc_by_topic.get(tid, [])
            is_recurring = any(int(m.get("occurrence_count") or 1) >= 2 for m in topic_miscs)

            # Separate true conceptual patterns from isolated partial/careless slips
            score_val = float(ev.score or 0.0)
            if topic_miscs:
                cause_type = "recurring_misconception" if is_recurring else "diagnosed_concept_gap"
                cat = topic_miscs[0].get("category") or "conceptual_confusion"
            elif ev_misc_raw and score_val < 0.50:
                cause_type = "conceptual_or_calculation_gap"
                cat = LearnerMemoryService.categorize_misconception(str(ev_misc_raw))
            elif score_val >= 0.40:
                cause_type = "possible_careless_or_incomplete_slip"
                cat = "uncertain_slip"
            else:
                cause_type = "unclassified_knowledge_gap"
                cat = "general"

            category_counts[cat] = category_counts.get(cat, 0) + 1
            mistakes_out.append(
                {
                    "quiz_id": qz.id,
                    "question_id": qq.id,
                    "topic_id": tid,
                    "topic_title": top.chapter_title,
                    "score": round(score_val, 2),
                    "cause_classification": cause_type,
                    "category": cat,
                    "misconception_detail": str(ev_misc_raw)[:140] if ev_misc_raw else None,
                    "is_recurring": is_recurring,
                }
            )

        # Detect weak prerequisite chapters in same subject as affected topics
        prerequisite_gaps: List[Dict[str, Any]] = []
        for subj in curr_payload.get("curriculum") or []:
            s_topics = sorted(subj.get("topics") or [], key=lambda x: int(x.get("chapter_number") or 0))
            for idx, ct in enumerate(s_topics):
                if ct["topic_id"] in affected_topic_ids:
                    for earlier in s_topics[:idx]:
                        if earlier["topic_id"] in weak_tids or earlier["topic_id"] in misc_by_topic:
                            if not any(pg["topic_id"] == earlier["topic_id"] for pg in prerequisite_gaps):
                                prerequisite_gaps.append(
                                    {
                                        "topic_id": earlier["topic_id"],
                                        "topic_title": earlier["chapter_title"],
                                        "chapter_number": earlier.get("chapter_number"),
                                    }
                                )

        ineffective = set(strat_intel.get("ineffective_strategies") or [])
        rec_strategy = strat_intel.get("recommended_effective_strategy") or next(
            (s for s in ("worked_example_scaffold", "misconception_repair", "analogical_realworld", "socratic_micro_check") if s not in ineffective),
            "worked_example_scaffold",
        )

        lang_mode = _resolve_lang_mode(language)
        if not mistakes_out:
            summary_txt = (
                "No recent incorrect answers found to diagnose."
                if lang_mode == "en"
                else (
                    "Recent ga wrong answers emi levu — baaga chesthunnav!"
                    if lang_mode == "tanglish"
                    else "ఇటీవల తప్పు సమాధానాలు ఏవీ నమోదు కాలేదు — చాలా బాగుంది!"
                )
            )
        else:
            top_topic = mistakes_out[0]["topic_title"]
            top_cat = mistakes_out[0]["category"].replace("_", " ")
            if lang_mode == "te":
                summary_txt = (
                    f"ఇటీవలి {len(mistakes_out)} తప్పు/పాక్షిక సమాధానాలలో ప్రధానంగా **{top_topic}** ({top_cat}) లో దృష్టి అవసరం. "
                    f"దీన్ని స్పష్టంగా నేర్చుకోవడానికి '{rec_strategy.replace('_', ' ')}' విధానంలో మళ్లీ అభ్యాసం చేద్దాం."
                )
            elif lang_mode == "tanglish":
                summary_txt = (
                    f"Recent ga {len(mistakes_out)} mistakes lo main ga **{top_topic}** ({top_cat}) lo clarity kavali. "
                    f"Manam '{rec_strategy.replace('_', ' ')}' style lo step-by-step practice cheddam."
                )
            else:
                summary_txt = (
                    f"Across {len(mistakes_out)} missed check(s), the main focus area is **{top_topic}** ({top_cat}). "
                    f"Recommended remediation uses **{rec_strategy.replace('_', ' ')}** before re-testing."
                )

        return {
            "student_id": student_id,
            "total_mistakes_analyzed": len(mistakes_out),
            "category_breakdown": category_counts,
            "prerequisite_gaps": prerequisite_gaps,
            "recommended_remediation_strategy": rec_strategy,
            "recommended_focus_topic_id": (
                prerequisite_gaps[0]["topic_id"]
                if prerequisite_gaps
                else (mistakes_out[0]["topic_id"] if mistakes_out else None)
            ),
            "mistakes": mistakes_out,
            "student_summary": summary_txt,
        }

    # -------------------------------------------------------------------------
    # Timed & Recoverable Mock Examination Lifecycle (Reuses Quiz + LearningTask)
    # -------------------------------------------------------------------------

    @classmethod
    def _build_grounded_question_for_topic(
        cls,
        topic: Topic,
        *,
        idx: int,
        difficulty: str,
        language: Optional[str],
    ) -> Dict[str, Any]:
        """Deterministically synthesize a syllabus-grounded mock question from verified topic metadata."""
        formulas = []
        objectives = []
        try:
            formulas = json.loads(topic.verified_formulas_json) if topic.verified_formulas_json else []
        except Exception:
            formulas = []
        try:
            objectives = json.loads(topic.learning_objectives_json) if topic.learning_objectives_json else []
        except Exception:
            objectives = []

        first_formula = formulas[0] if isinstance(formulas, list) and formulas else None
        first_obj = objectives[0] if isinstance(objectives, list) and objectives else None
        te = bool(language and str(language).lower().startswith("te"))

        if isinstance(first_formula, dict):
            f_expr = first_formula.get("formula") or first_formula.get("expression") or str(first_formula)
            q_text = (
                f"In **{topic.chapter_title}**, state and apply the standard relationship: `{f_expr}`."
                if not te
                else f"**{topic.chapter_title}** లో `{f_expr}` సూత్రాన్ని వివరించి ఉపయోగించండి."
            )
            exp_ans = str(f_expr)
        elif isinstance(first_formula, str) and first_formula.strip():
            q_text = (
                f"In **{topic.chapter_title}**, explain how `{first_formula.strip()}` applies to solving a problem."
                if idx % 2 == 1
                else f"In **{topic.chapter_title}**, what formula represents: {first_obj or topic.chapter_title}?"
            )
            exp_ans = first_formula.strip()
        elif isinstance(first_obj, str) and first_obj.strip():
            q_text = f"In **{topic.chapter_title}**, explain why: {first_obj.strip()}"
            exp_ans = first_obj.strip()
        else:
            q_text = f"Explain the core concept and an example from **{topic.chapter_title}**."
            exp_ans = f"Core concept of {topic.chapter_title}"

        return {
            "question_text": q_text,
            "expected_answer": exp_ans,
            "hint": f"Review Chapter {topic.chapter_number}: {topic.chapter_title}.",
            "difficulty": difficulty,
        }

    @classmethod
    async def create_timed_mock_exam(
        cls,
        session: AsyncSession,
        student: Student,
        *,
        scope: str = "full_syllabus",
        subject_hint: Optional[str] = None,
        topic_id: Optional[str] = None,
        question_count: int = 4,
        duration_minutes: Optional[int] = None,
        language: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Create a student-isolated, syllabus-grounded timed practice mock simulation
        stored cleanly in `Quiz`, `QuizQuestion`, and `LearningTask` (0 schema changes).
        """
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        eff_scope = scope if scope in VALID_MOCK_SCOPES else "full_syllabus"
        bounded_count = max(2, min(10, int(question_count or 4)))
        eff_duration = max(
            MIN_MOCK_DURATION_MINUTES,
            min(
                MAX_MOCK_DURATION_MINUTES,
                int(duration_minutes or (bounded_count * DEFAULT_MINUTES_PER_QUESTION)),
            ),
        )

        # Resume existing in-progress timed mock if still valid (idempotent recovery)
        active_existing = await cls.get_active_mock_exam(session, student_id=student.id, now=ref_now)
        if active_existing is not None:
            return {**active_existing, "resumed": True}

        readiness = await cls.compute_exam_readiness(
            session,
            student_id=student.id,
            subject_hint=subject_hint,
            language=language or student.preferred_language,
            now=ref_now,
        )
        candidate_entries = list(readiness.get("topics") or [])
        if topic_id:
            aligned = await CurriculumService.validate_topic_alignment(session, student.id, topic_id)
            if not aligned:
                raise ValueError("Selected topic does not belong to student's syllabus.")
            candidate_entries = [t for t in candidate_entries if t["topic_id"] == topic_id] or candidate_entries

        if not candidate_entries:
            raise ValueError("No syllabus topics found for student's enrolled grade and stream.")

        # Prioritize weak / unassessed / revision-needed topics cleanly while balancing coverage
        prioritized_pool = sorted(
            candidate_entries,
            key=lambda t: (
                0
                if t["readiness_state"] == "needs_reinforcement"
                else (1 if t["readiness_state"] in ("not_studied", "studied_not_evaluated", "insufficient_evidence") else 2),
                t["chapter_number"],
                t["topic_id"],
            ),
        )

        selected_topics: List[Topic] = []
        for idx in range(bounded_count):
            t_meta = prioritized_pool[idx % len(prioritized_pool)]
            t_obj = await CurriculumService.get_topic_by_id(session, t_meta["topic_id"])
            if t_obj is not None:
                selected_topics.append(t_obj)

        if not selected_topics:
            raise ValueError("Unable to load aligned syllabus topics for mock exam.")

        primary_topic = selected_topics[0]
        # Adaptive initial mock difficulty: avoid 'challenging' if weak/insufficient overall
        overall_band = readiness.get("readiness_band", "insufficient_evidence")
        overall_diff = (
            "medium"
            if overall_band in ("building_readiness", "exam_ready_developing", "strongly_prepared")
            else "easy"
        )

        quiz_id = f"mock_{uuid.uuid4().hex[:10]}"
        quiz_row = Quiz(
            id=quiz_id,
            session_id=None,
            student_id=student.id,
            topic_id=primary_topic.id,
            difficulty=overall_diff,
            score_percentage=0.0,
            status="in_progress",
            created_at=ref_now,
        )
        session.add(quiz_row)
        await session.flush()

        q_order: List[str] = []
        q_topic_map: Dict[str, str] = {}
        first_q_payload: Optional[Dict[str, Any]] = None

        for idx, t_obj in enumerate(selected_topics):
            t_meta = next((m for m in prioritized_pool if m["topic_id"] == t_obj.id), {})
            r_st = t_meta.get("readiness_state", "not_studied")
            q_diff = (
                "easy"
                if r_st in ("needs_reinforcement", "not_studied", "insufficient_evidence")
                else ("challenging" if r_st in ("retention_verified", "application_demonstrated") else "medium")
            )
            q_spec = cls._build_grounded_question_for_topic(
                t_obj, idx=idx, difficulty=q_diff, language=language or student.preferred_language
            )
            qq_id = f"mqq_{uuid.uuid4().hex[:10]}"
            qq_row = QuizQuestion(
                id=qq_id,
                quiz_id=quiz_id,
                student_id=student.id,
                question_text=q_spec["question_text"],
                expected_answer=q_spec["expected_answer"],
                hint=q_spec["hint"],
                difficulty=q_diff,
            )
            session.add(qq_row)
            q_order.append(qq_id)
            q_topic_map[qq_id] = t_obj.id
            if first_q_payload is None:
                first_q_payload = {
                    "id": qq_id,
                    "quiz_id": quiz_id,
                    "topic_id": t_obj.id,
                    "topic_title": t_obj.chapter_title,
                    "question_text": q_spec["question_text"],
                    "hint": q_spec["hint"],
                    "difficulty": q_diff,
                    "question_number": 1,
                    "questions_total": len(selected_topics),
                }

        expires_at = ref_now + timedelta(minutes=eff_duration)
        await LearningRuntimeService.upsert_task(
            session,
            student_id=student.id,
            task_type="resume_quiz",
            idempotency_key=f"mock_exam:{quiz_id}",
            topic_id=primary_topic.id,
            title=f"Timed Practice Mock ({eff_scope.replace('_', ' ').title()})",
            title_telugu="టైమ్డ్ ప్రాక్టీస్ మాక్ పరీక్ష",
            reason=f"Practice simulation ({len(q_order)} syllabus questions, {eff_duration}m limit).",
            priority=94,
            expires_at=expires_at,
            metadata={
                "is_mock_exam": True,
                "is_practice_simulation": True,
                "official_blueprint_verified": False,
                "scope": eff_scope,
                "subject_hint": subject_hint or "all",
                "quiz_id": quiz_id,
                "question_order": q_order,
                "question_topic_map": q_topic_map,
                "duration_minutes": eff_duration,
                "started_at": ref_now.isoformat(),
                "expires_at": expires_at.isoformat(),
            },
            now=ref_now,
        )
        await session.flush()

        return {
            "mock_id": quiz_id,
            "status": "in_progress",
            "resumed": False,
            "scope": eff_scope,
            "is_practice_simulation": True,
            "official_blueprint_verified": False,
            "duration_minutes": eff_duration,
            "remaining_seconds": eff_duration * 60,
            "started_at": ref_now.isoformat(),
            "expires_at": expires_at.isoformat(),
            "questions_total": len(q_order),
            "questions_answered": 0,
            "current_question_index": 0,
            "current_question": first_q_payload,
        }

    @classmethod
    async def get_active_mock_exam(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        now: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """Recover the student's active timed mock exam state, auto-finalizing if expired."""
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        rows = (
            await session.execute(
                select(LearningTask)
                .where(
                    LearningTask.student_id == student_id,
                    LearningTask.task_type == "resume_quiz",
                    LearningTask.status.in_(["scheduled", "active", "pending"]),
                )
                .order_by(desc(LearningTask.created_at))
                .limit(5)
            )
        ).scalars().all()

        mock_task: Optional[LearningTask] = None
        meta: Dict[str, Any] = {}
        for row in rows:
            m = _safe_json_loads(row.metadata_json)
            if m.get("is_mock_exam") and m.get("quiz_id"):
                mock_task = row
                meta = m
                break
        if mock_task is None:
            return None

        quiz_id = str(meta["quiz_id"])
        quiz_row = (
            await session.execute(
                select(Quiz).where(Quiz.id == quiz_id, Quiz.student_id == student_id)
            )
        ).scalar_one_or_none()
        if quiz_row is None or quiz_row.status != "in_progress":
            mock_task.status = "completed"
            mock_task.completed_at = ref_now
            await session.flush()
            return None

        exp_raw = meta.get("expires_at")
        exp_dt = _ensure_utc(datetime.fromisoformat(exp_raw)) if isinstance(exp_raw, str) and exp_raw else None
        remaining_sec = max(0, int((exp_dt - ref_now).total_seconds())) if exp_dt else int(meta.get("duration_minutes", 15)) * 60

        if exp_dt is not None and remaining_sec <= 0:
            # Time elapsed -> auto-complete mock cleanly using whatever answers were submitted
            await cls.finish_mock_exam(session, student_id=student_id, mock_id=quiz_id, timed_out=True, now=ref_now)
            return None

        q_order: List[str] = list(meta.get("question_order") or [])
        q_topic_map: Dict[str, str] = dict(meta.get("question_topic_map") or {})
        ans_rows = (
            await session.execute(
                select(StudentAnswer.question_id).where(
                    StudentAnswer.quiz_id == quiz_id,
                    StudentAnswer.student_id == student_id,
                )
            )
        ).scalars().all()
        answered_ids = set(ans_rows)

        next_qid: Optional[str] = None
        next_idx = len(q_order)
        for idx, qid in enumerate(q_order):
            if qid not in answered_ids:
                next_qid = qid
                next_idx = idx
                break

        if next_qid is None:
            await cls.finish_mock_exam(session, student_id=student_id, mock_id=quiz_id, now=ref_now)
            return None

        qq_row = (
            await session.execute(
                select(QuizQuestion).where(
                    QuizQuestion.id == next_qid,
                    QuizQuestion.quiz_id == quiz_id,
                    QuizQuestion.student_id == student_id,
                )
            )
        ).scalar_one_or_none()
        if qq_row is None:
            return None

        t_id = q_topic_map.get(next_qid) or quiz_row.topic_id
        t_obj = await session.get(Topic, t_id) if t_id else None

        return {
            "mock_id": quiz_id,
            "status": "in_progress",
            "scope": meta.get("scope", "full_syllabus"),
            "is_practice_simulation": True,
            "official_blueprint_verified": False,
            "duration_minutes": int(meta.get("duration_minutes") or 15),
            "remaining_seconds": remaining_sec,
            "started_at": meta.get("started_at"),
            "expires_at": meta.get("expires_at"),
            "questions_total": len(q_order),
            "questions_answered": len(answered_ids),
            "current_question_index": next_idx,
            "current_question": {
                "id": qq_row.id,
                "quiz_id": quiz_id,
                "topic_id": t_id,
                "topic_title": t_obj.chapter_title if t_obj else "Syllabus Topic",
                "question_text": qq_row.question_text,
                "hint": qq_row.hint,
                "difficulty": qq_row.difficulty,
                "question_number": next_idx + 1,
                "questions_total": len(q_order),
            },
        }

    @classmethod
    async def submit_mock_answer(
        cls,
        session: AsyncSession,
        student: Student,
        *,
        mock_id: str,
        answer_text: str,
        question_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Evaluate & persist an answer inside an active timed mock exam, advancing to next question."""
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        active = await cls.get_active_mock_exam(session, student_id=student.id, now=ref_now)
        if active is None or active["mock_id"] != mock_id:
            # Check if just expired
            q_row = (
                await session.execute(
                    select(Quiz).where(Quiz.id == mock_id, Quiz.student_id == student.id)
                )
            ).scalar_one_or_none()
            if q_row is not None and q_row.status == "completed":
                report = await cls.analyze_exam_mistakes(session, student_id=student.id, quiz_id=mock_id, language=student.preferred_language)
                return {"mock_id": mock_id, "status": "completed", "completed": True, "mistake_analysis": report}
            raise ValueError("Active timed mock examination not found or expired.")

        cur_q = active["current_question"]
        target_qid = question_id or cur_q["id"]
        if target_qid != cur_q["id"]:
            qq_row = (
                await session.execute(
                    select(QuizQuestion).where(
                        QuizQuestion.id == target_qid,
                        QuizQuestion.quiz_id == mock_id,
                        QuizQuestion.student_id == student.id,
                    )
                )
            ).scalar_one_or_none()
            if qq_row is None:
                raise ValueError("Mock question not found for this student.")
        else:
            qq_row = (
                await session.execute(
                    select(QuizQuestion).where(
                        QuizQuestion.id == target_qid,
                        QuizQuestion.quiz_id == mock_id,
                        QuizQuestion.student_id == student.id,
                    )
                )
            ).scalar_one()

        task_row = (
            await session.execute(
                select(LearningTask).where(
                    LearningTask.student_id == student.id,
                    LearningTask.idempotency_key == f"mock_exam:{mock_id}",
                )
            )
        ).scalar_one_or_none()
        meta = _safe_json_loads(task_row.metadata_json) if task_row else {}
        q_topic_map = dict(meta.get("question_topic_map") or {})
        q_topic_id = q_topic_map.get(qq_row.id) or active["current_question"].get("topic_id")

        # Deterministic safe evaluation (respecting Phase B1 math/prompt-injection boundaries, 0 extra LLM calls)
        from backend.app.agents.evaluation import PROMPT_INJECTION_REGEX, _is_math_equivalent

        ans_clean = (answer_text or "").strip()
        exp_ans = (qq_row.expected_answer or "").strip()
        if not ans_clean or PROMPT_INJECTION_REGEX.search(ans_clean):
            is_correct = False
            score = 0.0
            misconception = "Answer invalid or blocked" if ans_clean else "Blank answer"
        elif _is_math_equivalent(exp_ans, ans_clean):
            is_correct = True
            score = 1.0
            misconception = None
        else:
            # Conservative token coverage check against verified expected answer (partial/full)
            exp_toks = {t for t in re.findall(r"[a-z0-9\u0c00-\u0c7f=+-]+", exp_ans.lower()) if len(t) >= 2}
            ans_toks = {t for t in re.findall(r"[a-z0-9\u0c00-\u0c7f=+-]+", ans_clean.lower()) if len(t) >= 2}
            overlap = (len(exp_toks & ans_toks) / float(len(exp_toks))) if exp_toks else 0.0
            if overlap >= 0.75 and len(ans_toks) >= 2:
                is_correct = True
                score = 0.85
                misconception = None
            elif overlap >= 0.40 and len(ans_toks) >= 2:
                is_correct = False
                score = 0.50
                misconception = f"Partial solution for {qq_row.question_text[:60]}"
            else:
                is_correct = False
                score = 0.0
                misconception = f"Gap on {qq_row.question_text[:60]}"

        existing_ans = (
            await session.execute(
                select(StudentAnswer).where(
                    StudentAnswer.question_id == qq_row.id,
                    StudentAnswer.student_id == student.id,
                )
            )
        ).scalar_one_or_none()

        if existing_ans is None:
            ans_row = StudentAnswer(
                id=f"mans_{uuid.uuid4().hex[:10]}",
                quiz_id=mock_id,
                question_id=qq_row.id,
                student_id=student.id,
                transcript=ans_clean,
                submitted_at=ref_now,
            )
            session.add(ans_row)
            await session.flush()

            ev_row = EvaluationResult(
                id=f"mev_{uuid.uuid4().hex[:10]}",
                answer_id=ans_row.id,
                student_id=student.id,
                is_correct=1 if is_correct else 0,
                score=score,
                feedback_text=(
                    "Correct!" if is_correct else f"Needs review. Expected concept: {exp_ans}"
                ),
                misconceptions_json=json.dumps(misconception) if misconception else None,
                evaluated_at=ref_now,
            )
            session.add(ev_row)

            if q_topic_id:
                if misconception and score < 0.6:
                    await LearnerMemoryService.record_or_update_misconception(
                        session,
                        student_id=student.id,
                        topic_id=q_topic_id,
                        misconception_text=misconception,
                        student_answer_text=ans_clean,
                    )
                lp_row = (
                    await session.execute(
                        select(LearningProgress).where(
                            LearningProgress.student_id == student.id,
                            LearningProgress.topic_id == q_topic_id,
                        )
                    )
                ).scalar_one_or_none()
                prev_m = float(lp_row.mastery_score) if lp_row else 0.5
                new_m = round((prev_m * 0.7) + (score * 0.3), 2)
                await LearnerMemoryService.upsert_learning_progress(
                    session,
                    student_id=student.id,
                    topic_id=q_topic_id,
                    new_mastery=new_m,
                    score=score,
                    is_correct=is_correct,
                    has_active_misconceptions=bool(misconception),
                    now=ref_now,
                )
            await session.flush()

        # Check next question or finish automatically when last question answered
        next_state = await cls.get_active_mock_exam(session, student_id=student.id, now=ref_now)
        if next_state is None:
            fin = await cls.finish_mock_exam(
                session,
                student_id=student.id,
                mock_id=mock_id,
                language=student.preferred_language,
                now=ref_now,
            )
            return {
                **fin,
                "last_answer_evaluation": {
                    "is_correct": is_correct,
                    "score": score,
                    "misconception": misconception,
                },
            }

        return {
            **next_state,
            "completed": False,
            "last_answer_evaluation": {
                "is_correct": is_correct,
                "score": score,
                "misconception": misconception,
            },
        }

    @classmethod
    async def finish_mock_exam(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        mock_id: str,
        timed_out: bool = False,
        language: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Finalize a timed mock exam, compute real evaluated score, and run mistake diagnosis."""
        ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
        quiz_row = (
            await session.execute(
                select(Quiz).where(Quiz.id == mock_id, Quiz.student_id == student_id)
            )
        ).scalar_one_or_none()
        if quiz_row is None:
            raise ValueError("Mock examination not found for this student.")

        q_total = len(
            (
                await session.execute(
                    select(QuizQuestion.id).where(
                        QuizQuestion.quiz_id == mock_id,
                        QuizQuestion.student_id == student_id,
                    )
                )
            ).scalars().all()
        )
        ev_rows = (
            await session.execute(
                select(EvaluationResult.is_correct, EvaluationResult.score)
                .join(StudentAnswer, EvaluationResult.answer_id == StudentAnswer.id)
                .where(
                    StudentAnswer.quiz_id == mock_id,
                    StudentAnswer.student_id == student_id,
                    EvaluationResult.student_id == student_id,
                )
            )
        ).all()

        answered_count = len(ev_rows)
        correct_count = sum(1 for ic, _sc in ev_rows if int(ic or 0) == 1)
        denom = max(1, q_total)
        pct = round((sum(float(sc or 0.0) for _ic, sc in ev_rows) / float(denom)) * 100.0, 1)

        if quiz_row.status == "in_progress":
            quiz_row.score_percentage = pct
            quiz_row.status = "completed" if answered_count > 0 else "abandoned"

        task_row = (
            await session.execute(
                select(LearningTask).where(
                    LearningTask.student_id == student_id,
                    LearningTask.idempotency_key == f"mock_exam:{mock_id}",
                )
            )
        ).scalar_one_or_none()
        if task_row is not None and task_row.status in ("pending", "scheduled", "active"):
            task_row.status = "expired" if (timed_out and answered_count == 0) else "completed"
            task_row.completed_at = ref_now

        await session.flush()

        mistakes = await cls.analyze_exam_mistakes(
            session, student_id=student_id, quiz_id=mock_id, language=language
        )
        readiness = await cls.compute_exam_readiness(
            session, student_id=student_id, language=language, now=ref_now
        )

        # Emit Phase F event for autonomous follow-up scheduling if gaps exist
        if mistakes.get("recommended_focus_topic_id"):
            try:
                await LearningRuntimeService.emit_and_process_event(
                    session,
                    student_id=student_id,
                    event_type="quiz_evaluated",
                    idempotency_key=f"mock_done:{mock_id}",
                    topic_id=mistakes["recommended_focus_topic_id"],
                    payload={"is_correct": pct >= 75.0, "score": round(pct / 100.0, 2)},
                    now=ref_now,
                )
            except Exception:
                pass

        return {
            "mock_id": mock_id,
            "status": quiz_row.status,
            "completed": True,
            "timed_out": timed_out,
            "is_practice_simulation": True,
            "official_blueprint_verified": False,
            "questions_total": q_total,
            "questions_answered": answered_count,
            "correct_count": correct_count,
            "score_percentage": pct if answered_count > 0 else None,
            "mistake_analysis": mistakes,
            "exam_readiness": {
                "readiness_band": readiness["readiness_band"],
                "readiness_trend": readiness["readiness_trend"],
                "student_summary": readiness["student_summary"],
            },
        }
