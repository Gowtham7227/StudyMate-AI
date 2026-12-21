"""
Deterministic Adaptive Learning Engine (Phase C2).

Uses the Phase C1 KnowledgeProfileService and verified curriculum metadata to
select or validate the target topic and recommend quiz difficulty with explicit,
privacy-safe explanations.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.curriculum import Topic, TopicStreamMapping
from backend.app.db.models.student import Student
from backend.app.services.curriculum_resolver import (
    CONVERSATIONAL_FILLERS_EN,
    CONVERSATIONAL_FILLERS_TANGLISH,
    CONVERSATIONAL_FILLERS_TE,
    normalize_query_text,
)
from backend.app.services.curriculum_service import CurriculumService
from backend.app.services.knowledge_profile_service import (
    MIN_EVIDENCE_ATTEMPTS,
    STRONG_MASTERY_THRESHOLD,
    WEAK_MASTERY_THRESHOLD,
    KnowledgeProfileService,
)
from backend.app.services.speech_cleaner import clean_text_for_speech

VALID_DIFFICULTIES: Tuple[str, ...] = ("easy", "medium", "challenging")

# When mastery is declining or a topic is due for revision, cap difficulty
# conservatively so the student never jumps straight into "challenging" without
# fresh confirmation.
DECLINING_STEP_DOWN_THRESHOLD: float = 0.70
REVISION_STEP_DOWN_THRESHOLD: float = 0.75

_GENERIC_QUIZ_NOISE_EN = re.compile(
    r"\b(a|an|the|some|another|next|new|fresh|one|more|me|my|please|start|ask|give|question|questions|quiz|practice|test)\b",
    re.IGNORECASE,
)
_GENERIC_QUIZ_NOISE_TE = re.compile(
    r"(క్విజ్|నన్ను\s+పరీక్షించండి|ప్రశ్న\s+అడగండి|టెస్ట్\s+చేయండి|మరో\s+ప్రశ్న|కొత్త\s+ప్రశ్న|ఒక|ప్రశ్న)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AdaptiveRecommendation:
    """Structured deterministic recommendation for topic and quiz difficulty."""

    topic_id: Optional[str]
    topic_title: Optional[str]
    difficulty: str
    reason_code: str
    internal_explanation: str
    student_explanation: str
    evidence_confidence: float
    evidence_level: str
    revision_priority: str
    selection_mode: str
    target_focus_concept: Optional[str] = None
    topic_status: str = "not_started"
    version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def has_explicit_topic_phrase(query: str) -> bool:
    """
    Return True when the student's message appears to name a specific topic
    (even an unknown one), vs a generic quiz prompt like 'Quiz me!' or
    'Give me a practice question'.
    """
    norm = normalize_query_text(query)
    if not norm:
        return False
    for pattern in CONVERSATIONAL_FILLERS_TANGLISH + CONVERSATIONAL_FILLERS_TE + CONVERSATIONAL_FILLERS_EN:
        norm = re.sub(pattern, " ", norm, flags=re.IGNORECASE)
    norm = re.sub(_GENERIC_QUIZ_NOISE_TE, " ", norm)
    norm = re.sub(_GENERIC_QUIZ_NOISE_EN, " ", norm)
    residual = re.sub(r"\s+", " ", norm).strip()
    return bool(residual)


def _format_student_explanation(
    *,
    category: str,
    language: str,
    topic_title: Optional[str] = None,
) -> str:
    """Return a concise, privacy-safe explanation of why this question fits."""
    is_telugu = (language or "").lower().startswith("te")
    en_map = {
        "new_student_diagnostic": "Foundational practice: starting with a diagnostic question.",
        "insufficient_evidence": "Foundational practice: insufficient evidence.",
        "weak_topic_foundation": "Foundational practice: strengthening core concepts in this topic.",
        "repeated_misconception_remediation": "Foundational practice: reinforcing concepts to clear repeated mistakes.",
        "concept_remediation_foundation": "Foundational practice: reinforcing core understanding step by step.",
        "declining_performance_revision": "Revision recommended: recent decline.",
        "revision_due_review": "Revision recommended: refreshing previously learned concepts.",
        "developing_mastery_practice": "Moderate practice: developing mastery.",
        "strong_consistent_challenge": "Challenge practice: consistent strong performance.",
        "stateless_fallback": "Practice question tailored to your current session.",
    }
    te_map = {
        "new_student_diagnostic": "ప్రాథమిక అభ్యాసం: మీ అవగాహనను తెలుసుకోవడానికి ప్రారంభ ప్రశ్న.",
        "insufficient_evidence": "ప్రాథమిక అభ్యాసం: తగినంత అభ్యాస ఆధారాలు ఇంకా లేవు.",
        "weak_topic_foundation": "ప్రాథమిక అభ్యాసం: ఈ అంశంలో మూల భావనలను బలపరుచుకుందాం.",
        "repeated_misconception_remediation": "ప్రాథమిక అభ్యాసం: తరచుగా జరిగే తప్పులను సరిదిద్దే అభ్యాసం.",
        "concept_remediation_foundation": "ప్రాథమిక అభ్యాసం: భావనను సులభంగా పునశ్చరణ చేద్దాం.",
        "declining_performance_revision": "పునశ్చరణ అవసరం: ఇటీవలి స్కోర్‌లో తగ్గుదల కనిపించింది.",
        "revision_due_review": "పునశ్చరణ అవసరం: ముందుగా నేర్చుకున్న అంశాలను గుర్తు చేసుకుందాం.",
        "developing_mastery_practice": "మధ్యస్థ అభ్యాసం: మీ నైపుణ్యం క్రమంగా పెరుగుతోంది.",
        "strong_consistent_challenge": "సవాలైన అభ్యాసం: స్థిరమైన మంచి ప్రదర్శన.",
        "stateless_fallback": "మీ ప్రస్తుత సెషన్ ఆధారంగా అభ్యాస ప్రశ్న.",
    }
    base = en_map.get(category, en_map["insufficient_evidence"])
    if is_telugu:
        te = te_map.get(category, te_map["insufficient_evidence"])
        return f"{te} ({base})"
    if topic_title and category in ("new_student_diagnostic", "weak_topic_foundation"):
        return base
    return base


async def validate_topic_alignment_or_context(
    session: AsyncSession,
    *,
    topic_id: str,
    student_id: Optional[str] = None,
    student_context: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Topic], str]:
    """
    Validate that `topic_id` exists in curriculum and aligns with the enrolled
    student (preferred) or `student_context` fallback (when tests do not seed
    a Student row).

    Returns `(topic_or_none, status)` where `status` is one of:
    - `'aligned'`
    - `'unknown_topic'`
    - `'out_of_scope'`
    """
    topic = await CurriculumService.get_topic_by_id(session, topic_id)
    if topic is None:
        return None, "unknown_topic"

    if student_id:
        s_stmt = select(Student).where(Student.id == student_id)
        student = (await session.execute(s_stmt)).scalar_one_or_none()
        if student is not None:
            aligned = await CurriculumService.validate_topic_alignment(session, student_id, topic_id)
            return topic, "aligned" if aligned else "out_of_scope"

    if student_context:
        ctx_edu = student_context.get("education_level")
        ctx_grade = student_context.get("grade_or_year")
        ctx_stream = student_context.get("group_stream")
        if ctx_edu and topic.source and topic.source.education_level != ctx_edu:
            return topic, "out_of_scope"
        if ctx_grade is not None and int(topic.grade_or_year) != int(ctx_grade):
            return topic, "out_of_scope"
        if ctx_edu == "intermediate" and ctx_stream:
            stream_stmt = select(TopicStreamMapping.stream_name).where(
                TopicStreamMapping.topic_id == topic.id
            )
            streams = list((await session.execute(stream_stmt)).scalars().all())
            if streams and ctx_stream not in streams:
                return topic, "out_of_scope"

    return topic, "aligned"


async def has_any_curriculum_topics(session: AsyncSession) -> bool:
    """Return True if at least one Curriculum Topic is present in the database."""
    count = (await session.execute(select(func.count(Topic.id)))).scalar() or 0
    return int(count) > 0


def _extract_topic_profile_from_knowledge_profile(
    knowledge_profile: Optional[Dict[str, Any]],
    topic_id: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Locate the deterministic topic profile dictionary for `topic_id`, if hydrated."""
    if not isinstance(knowledge_profile, dict) or not topic_id:
        return None

    active_tp = knowledge_profile.get("active_topic")
    if isinstance(active_tp, dict) and active_tp.get("topic_id") == topic_id:
        return active_tp

    for bucket in (
        "weak_topics",
        "strong_topics",
        "revision_due_topics",
        "insufficient_evidence_topics",
        "declining_topics",
        "improving_topics",
        "developing_topics",
        "topic_profiles",
    ):
        entries = knowledge_profile.get(bucket)
        if isinstance(entries, list):
            for item in entries:
                if isinstance(item, dict) and item.get("topic_id") == topic_id:
                    return item
    return None


def compute_adaptive_quiz_recommendation(
    *,
    topic_id: Optional[str],
    topic_title: Optional[str],
    topic_profile: Optional[Dict[str, Any]] = None,
    knowledge_profile: Optional[Dict[str, Any]] = None,
    workflow: Optional[str] = None,
    loop_count: int = 0,
    weak_concepts: Optional[List[str]] = None,
    active_misconceptions: Optional[List[Dict[str, Any]]] = None,
    performance_analysis: Optional[Dict[str, Any]] = None,
    explicit_current_mastery: Optional[float] = None,
    selection_mode: str = "active_topic",
    language: str = "en-IN",
) -> AdaptiveRecommendation:
    """
    Deterministically compute recommended difficulty, revision priority, and
    privacy-safe explanations from KnowledgeProfile metrics and workflow state.

    Never equates 1-2 attempts with mastery and never skips foundational
    remediation when active/repeated misconceptions exist.
    """
    resolved_profile = topic_profile or _extract_topic_profile_from_knowledge_profile(
        knowledge_profile, topic_id
    )

    # Identify active misconception focus safely (title/description only; no raw answers)
    target_focus_concept: Optional[str] = None
    if isinstance(active_misconceptions, list) and active_misconceptions:
        first_m = active_misconceptions[0]
        if isinstance(first_m, dict):
            target_focus_concept = str(
                first_m.get("description") or first_m.get("title") or first_m.get("concept") or ""
            ).strip() or None
    elif isinstance(weak_concepts, list) and weak_concepts:
        target_focus_concept = str(weak_concepts[0]).strip() or None

    if target_focus_concept is None and isinstance(resolved_profile, dict):
        for list_key in ("repeated_misconceptions", "active_misconceptions"):
            prof_miscs = resolved_profile.get(list_key) or []
            if prof_miscs and isinstance(prof_miscs[0], dict):
                target_focus_concept = (
                    str(
                        prof_miscs[0].get("title")
                        or prof_miscs[0].get("description")
                        or prof_miscs[0].get("misconception")
                        or prof_miscs[0].get("concept_key")
                        or ""
                    ).strip()
                    or None
                )
                if target_focus_concept:
                    break

    if target_focus_concept is None and isinstance(knowledge_profile, dict):
        rep_miscs = knowledge_profile.get("repeated_misconceptions") or []
        for rm in rep_miscs:
            if isinstance(rm, dict) and (topic_id is None or rm.get("topic_id") == topic_id):
                target_focus_concept = (
                    str(
                        rm.get("title")
                        or rm.get("description")
                        or rm.get("misconception")
                        or rm.get("concept_key")
                        or ""
                    ).strip()
                    or None
                )
                if target_focus_concept:
                    break

    in_remediation = workflow == "CONCEPT_REMEDIATION" or loop_count >= 1
    has_state_weakness = bool(weak_concepts) or bool(active_misconceptions)

    if resolved_profile is not None:
        status = str(resolved_profile.get("status", "not_started"))
        evaluated = int(resolved_profile.get("evaluated_questions", 0) or 0)
        calibrated_mastery = resolved_profile.get("calibrated_mastery")
        mastery_val = float(calibrated_mastery) if calibrated_mastery is not None else 0.0
        confidence = float(resolved_profile.get("confidence_score", 0.0) or 0.0)
        evidence_level = str(resolved_profile.get("evidence_level", "none"))
        trend = str(resolved_profile.get("trend", "insufficient_data"))
        needs_revision = bool(resolved_profile.get("needs_revision", False))
        active_misc_count = int(resolved_profile.get("active_misconception_count", 0) or 0)
        repeated_misc_count = int(resolved_profile.get("repeated_misconception_count", 0) or 0)

        # Priority 1: Repeated or active misconception / explicit remediation loop
        if repeated_misc_count > 0 or active_misc_count > 0 or in_remediation or (
            workflow == "EVALUATION_REMEDIATION_AND_QUIZ" and has_state_weakness
        ):
            reason_code = (
                "repeated_misconception_remediation"
                if (repeated_misc_count > 0 or active_misc_count > 0)
                else "concept_remediation_foundation"
            )
            return AdaptiveRecommendation(
                topic_id=topic_id,
                topic_title=topic_title,
                difficulty="easy",
                reason_code=reason_code,
                internal_explanation=(
                    f"Targeted foundational question (easy): active/repeated misconceptions={active_misc_count}/{repeated_misc_count}, "
                    f"workflow={workflow or 'QUIZ_GENERATION'}, loop_count={loop_count}."
                ),
                student_explanation=_format_student_explanation(
                    category=reason_code, language=language, topic_title=topic_title
                ),
                evidence_confidence=round(confidence, 2),
                evidence_level=evidence_level,
                revision_priority="high",
                selection_mode=selection_mode,
                target_focus_concept=target_focus_concept,
                topic_status=status,
            )

        # Priority 2: Not started or insufficient evidence (< MIN_EVIDENCE_ATTEMPTS)
        if status in ("not_started", "insufficient_evidence", "unknown_topic") or evaluated < MIN_EVIDENCE_ATTEMPTS:
            reason_code = "new_student_diagnostic" if evaluated == 0 else "insufficient_evidence"
            # If the few existing attempts were mostly wrong, mark medium revision priority
            accuracy = resolved_profile.get("accuracy")
            rev_prio = "medium" if (accuracy is not None and float(accuracy) < 0.5) else "low"
            return AdaptiveRecommendation(
                topic_id=topic_id,
                topic_title=topic_title,
                difficulty="easy",
                reason_code=reason_code,
                internal_explanation=(
                    f"Foundational diagnostic question (easy): evaluated_questions={evaluated} < {MIN_EVIDENCE_ATTEMPTS}, "
                    f"status={status}, confidence={confidence:.2f}."
                ),
                student_explanation=_format_student_explanation(
                    category=reason_code, language=language, topic_title=topic_title
                ),
                evidence_confidence=round(confidence, 2),
                evidence_level=evidence_level,
                revision_priority=rev_prio,
                selection_mode=selection_mode,
                target_focus_concept=target_focus_concept,
                topic_status=status,
            )

        # Priority 3: Weak topic
        if status == "weak" or mastery_val < WEAK_MASTERY_THRESHOLD:
            return AdaptiveRecommendation(
                topic_id=topic_id,
                topic_title=topic_title,
                difficulty="easy",
                reason_code="weak_topic_foundation",
                internal_explanation=(
                    f"Weak topic support (easy): mastery={mastery_val:.2f} < {WEAK_MASTERY_THRESHOLD:.2f}, "
                    f"evaluated_questions={evaluated}."
                ),
                student_explanation=_format_student_explanation(
                    category="weak_topic_foundation", language=language, topic_title=topic_title
                ),
                evidence_confidence=round(confidence, 2),
                evidence_level=evidence_level,
                revision_priority="high",
                selection_mode=selection_mode,
                target_focus_concept=target_focus_concept,
                topic_status=status,
            )

        # Priority 4: Declining recent performance -> step down conservatively
        if trend == "declining":
            step_diff = (
                "medium"
                if mastery_val >= DECLINING_STEP_DOWN_THRESHOLD and not has_state_weakness
                else "easy"
            )
            return AdaptiveRecommendation(
                topic_id=topic_id,
                topic_title=topic_title,
                difficulty=step_diff,
                reason_code="declining_performance_revision",
                internal_explanation=(
                    f"Revision step-down ({step_diff}): declining score trend detected with mastery={mastery_val:.2f}."
                ),
                student_explanation=_format_student_explanation(
                    category="declining_performance_revision", language=language, topic_title=topic_title
                ),
                evidence_confidence=round(confidence, 2),
                evidence_level=evidence_level,
                revision_priority="high",
                selection_mode=selection_mode,
                target_focus_concept=target_focus_concept,
                topic_status=status,
            )

        # Priority 5: Revision due (e.g. stale practice interval) -> step down below challenging
        if needs_revision:
            rev_diff = "medium" if mastery_val >= REVISION_STEP_DOWN_THRESHOLD and not has_state_weakness else "easy"
            rev_prio = "high" if mastery_val < REVISION_STEP_DOWN_THRESHOLD else "medium"
            return AdaptiveRecommendation(
                topic_id=topic_id,
                topic_title=topic_title,
                difficulty=rev_diff,
                reason_code="revision_due_review",
                internal_explanation=(
                    f"Spaced revision ({rev_diff}): topic flagged needs_revision with mastery={mastery_val:.2f}."
                ),
                student_explanation=_format_student_explanation(
                    category="revision_due_review", language=language, topic_title=topic_title
                ),
                evidence_confidence=round(confidence, 2),
                evidence_level=evidence_level,
                revision_priority=rev_prio,
                selection_mode=selection_mode,
                target_focus_concept=target_focus_concept,
                topic_status=status,
            )

        # Priority 6: Developing mastery -> moderate difficulty
        if status == "developing" or mastery_val < STRONG_MASTERY_THRESHOLD:
            diff = "easy" if has_state_weakness and mastery_val < 0.70 else "medium"
            return AdaptiveRecommendation(
                topic_id=topic_id,
                topic_title=topic_title,
                difficulty=diff,
                reason_code="developing_mastery_practice",
                internal_explanation=(
                    f"Developing mastery practice ({diff}): mastery={mastery_val:.2f}, evaluated_questions={evaluated}."
                ),
                student_explanation=_format_student_explanation(
                    category="developing_mastery_practice", language=language, topic_title=topic_title
                ),
                evidence_confidence=round(confidence, 2),
                evidence_level=evidence_level,
                revision_priority="low",
                selection_mode=selection_mode,
                target_focus_concept=target_focus_concept,
                topic_status=status,
            )

        # Priority 7: Strong topic with sufficient evidence -> challenging
        return AdaptiveRecommendation(
            topic_id=topic_id,
            topic_title=topic_title,
            difficulty="challenging",
            reason_code="strong_consistent_challenge",
            internal_explanation=(
                f"Challenge progression (challenging): strong mastery={mastery_val:.2f}, "
                f"evaluated_questions={evaluated}, evidence={evidence_level}, trend={trend}."
            ),
            student_explanation=_format_student_explanation(
                category="strong_consistent_challenge", language=language, topic_title=topic_title
            ),
            evidence_confidence=round(confidence, 2),
            evidence_level=evidence_level,
            revision_priority="none",
            selection_mode=selection_mode,
            target_focus_concept=target_focus_concept,
            topic_status=status,
        )

    # Stateless fallback (no KnowledgeProfile hydrated in unit test or stateless run)
    perf = performance_analysis or {}
    rec_from_perf = perf.get("recommended_difficulty")
    has_explicit_mastery = explicit_current_mastery is not None or "new_mastery" in perf
    mastery = float(perf.get("new_mastery", explicit_current_mastery if explicit_current_mastery is not None else 0.5))

    if in_remediation or has_state_weakness:
        diff = "easy"
        reason_code = "concept_remediation_foundation"
        rev_prio = "high"
    elif isinstance(rec_from_perf, str) and rec_from_perf in VALID_DIFFICULTIES:
        diff = rec_from_perf
        reason_code = (
            "strong_consistent_challenge"
            if diff == "challenging"
            else "developing_mastery_practice"
            if diff == "medium"
            else "weak_topic_foundation"
        )
        rev_prio = "none" if diff == "challenging" else "low" if diff == "medium" else "medium"
    elif not has_explicit_mastery or mastery < WEAK_MASTERY_THRESHOLD:
        diff = "easy"
        reason_code = "insufficient_evidence" if not has_explicit_mastery else "weak_topic_foundation"
        rev_prio = "low" if not has_explicit_mastery else "high"
    elif mastery >= STRONG_MASTERY_THRESHOLD:
        diff = "challenging"
        reason_code = "strong_consistent_challenge"
        rev_prio = "none"
    else:
        diff = "medium"
        reason_code = "developing_mastery_practice"
        rev_prio = "low"

    return AdaptiveRecommendation(
        topic_id=topic_id,
        topic_title=topic_title,
        difficulty=diff,
        reason_code=reason_code,
        internal_explanation=f"Stateless adaptive calibration ({diff}): workflow={workflow or 'QUIZ_GENERATION'}, mastery={mastery:.2f}.",
        student_explanation=_format_student_explanation(
            category=reason_code, language=language, topic_title=topic_title
        ),
        evidence_confidence=0.0 if not has_explicit_mastery else 0.4,
        evidence_level="none" if not has_explicit_mastery else "low",
        revision_priority=rev_prio,
        selection_mode=selection_mode if has_explicit_mastery else "stateless_fallback",
        target_focus_concept=target_focus_concept,
        topic_status="not_started" if not has_explicit_mastery else "insufficient_evidence",
    )


def _topic_selection_rank_key(
    profile: Optional[Dict[str, Any]],
    syllabus_index: int,
) -> Tuple[int, int, float, str, int]:
    """
    Deterministic priority rank key for personalized topic selection (lower tuple
    is higher priority):
      0: repeated / active misconceptions
      1: weak or declining topics
      2: topics due for revision
      3: unstarted / insufficient evidence (safe diagnostic strategy)
      4: developing topics
      5: strong topics
    """
    if profile is None:
        return (3, 0, 0.0, "", syllabus_index)

    status = str(profile.get("status", "not_started"))
    evaluated = int(profile.get("evaluated_questions", 0) or 0)
    mastery = float(profile.get("calibrated_mastery", 0.0) or 0.0)
    trend = str(profile.get("trend", "insufficient_data"))
    needs_revision = bool(profile.get("needs_revision", False))
    rep_misc = int(profile.get("repeated_misconception_count", 0) or 0)
    act_misc = int(profile.get("active_misconception_count", 0) or 0)
    last_practiced = str(profile.get("last_practiced_at") or "")

    if rep_misc > 0 or act_misc > 0:
        tier = 0
        sub_prio = -(rep_misc * 10 + act_misc)
    elif status == "weak" or trend == "declining":
        tier = 1
        sub_prio = 0 if trend == "declining" and status == "weak" else (1 if status == "weak" else 2)
    elif needs_revision:
        tier = 2
        sub_prio = 0
    elif status in ("not_started", "insufficient_evidence") or evaluated < MIN_EVIDENCE_ATTEMPTS:
        tier = 3
        sub_prio = 0 if evaluated == 0 else 1
    elif status == "developing":
        tier = 4
        sub_prio = 0
    else:
        tier = 5
        sub_prio = 0

    return (tier, sub_prio, mastery, last_practiced, syllabus_index)


class AdaptiveLearningEngine:
    """
    Deterministic personalization service integrating KnowledgeProfileService
    and CurriculumService for aligned topic selection and adaptive difficulty.
    """

    @staticmethod
    async def recommend_for_quiz(
        session: Optional[AsyncSession],
        *,
        student_id: Optional[str],
        student_context: Optional[Dict[str, Any]] = None,
        explicit_topic_id: Optional[str] = None,
        active_topic_id: Optional[str] = None,
        active_topic_name: Optional[str] = None,
        knowledge_profile: Optional[Dict[str, Any]] = None,
        workflow: Optional[str] = None,
        loop_count: int = 0,
        weak_concepts: Optional[List[str]] = None,
        active_misconceptions: Optional[List[Dict[str, Any]]] = None,
        performance_analysis: Optional[Dict[str, Any]] = None,
        explicit_current_mastery: Optional[float] = None,
        allow_personalized_topic_selection: bool = False,
        language: str = "en-IN",
        now: Optional[datetime] = None,
    ) -> Tuple[AdaptiveRecommendation, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """
        Compute deterministic recommendation and optional selected syllabus topic
        metadata plus hydrated knowledge profile.

        Returns `(recommendation, selected_topic_metadata_or_none, hydrated_kp_or_none)`.
        """
        target_topic_id = explicit_topic_id or active_topic_id
        target_topic_title = active_topic_name
        selection_mode = (
            "explicit_topic"
            if explicit_topic_id
            else ("active_topic" if active_topic_id else "stateless_fallback")
        )
        selected_topic_meta: Optional[Dict[str, Any]] = None
        hydrated_kp = knowledge_profile

        if session is not None and student_id:
            if hydrated_kp is None:
                hydrated_kp = await KnowledgeProfileService.build_student_knowledge_profile(
                    session,
                    student_id=student_id,
                    active_topic_id=target_topic_id,
                    now=now,
                )

            if target_topic_id:
                topic_profile = _extract_topic_profile_from_knowledge_profile(
                    hydrated_kp, target_topic_id
                )
                if topic_profile is None:
                    topic_profile = await KnowledgeProfileService.get_topic_mastery_profile(
                        session,
                        student_id=student_id,
                        topic_id=target_topic_id,
                        now=now,
                    )
                    if isinstance(hydrated_kp, dict):
                        hydrated_kp = dict(hydrated_kp)
                        hydrated_kp["active_topic"] = topic_profile
                if not target_topic_title:
                    t_title = topic_profile.get("topic_title") if isinstance(topic_profile, dict) else None
                    if t_title and topic_profile.get("status") != "unknown_topic":
                        target_topic_title = t_title
                rec = compute_adaptive_quiz_recommendation(
                    topic_id=target_topic_id,
                    topic_title=target_topic_title,
                    topic_profile=topic_profile,
                    knowledge_profile=hydrated_kp,
                    workflow=workflow,
                    loop_count=loop_count,
                    weak_concepts=weak_concepts,
                    active_misconceptions=active_misconceptions,
                    performance_analysis=performance_analysis,
                    explicit_current_mastery=explicit_current_mastery,
                    selection_mode=selection_mode,
                    language=language,
                )
                return rec, None, hydrated_kp

            if allow_personalized_topic_selection:
                curriculum_payload = await CurriculumService.get_curriculum_for_student(
                    session, student_id
                )
                aligned_entries: List[Tuple[str, Dict[str, Any]]] = []
                for subj in curriculum_payload.get("curriculum", []):
                    subj_name = subj.get("subject_name", "")
                    for t_item in subj.get("topics", []):
                        aligned_entries.append((subj_name, t_item))

                if aligned_entries:
                    candidates: List[Tuple[Tuple[int, int, float, str, int], Dict[str, Any], Dict[str, Any], str]] = []
                    for idx, (subj_name, t_item) in enumerate(aligned_entries):
                        tid = t_item["topic_id"]
                        t_prof = _extract_topic_profile_from_knowledge_profile(hydrated_kp, tid)
                        if t_prof is None:
                            t_prof = await KnowledgeProfileService.get_topic_mastery_profile(
                                session,
                                student_id=student_id,
                                topic_id=tid,
                                now=now,
                            )
                        rank = _topic_selection_rank_key(t_prof, idx)
                        candidates.append((rank, t_item, t_prof, subj_name))

                    candidates.sort(key=lambda item: item[0])
                    chosen_rank, chosen_topic, chosen_profile, chosen_subj = candidates[0]
                    tier = chosen_rank[0]
                    if tier == 0:
                        selection_mode = "personalized_misconception"
                    elif tier == 1:
                        selection_mode = "personalized_weak_or_declining"
                    elif tier == 2:
                        selection_mode = "personalized_revision"
                    elif tier == 3:
                        selection_mode = "personalized_diagnostic"
                    else:
                        selection_mode = "personalized_progression"

                    target_topic_id = chosen_topic["topic_id"]
                    target_topic_title = chosen_topic.get("chapter_title")
                    topic_obj = await CurriculumService.get_topic_by_id(session, target_topic_id)
                    selected_topic_meta = {
                        "topic_id": target_topic_id,
                        "topic_title": target_topic_title,
                        "subject_name": chosen_subj,
                        "verified_formulas_json": (
                            topic_obj.verified_formulas_json
                            if topic_obj is not None
                            else chosen_topic.get("verified_formulas_json")
                        ),
                        "learning_objectives_json": (
                            topic_obj.learning_objectives_json
                            if topic_obj is not None
                            else chosen_topic.get("learning_objectives_json")
                        ),
                        "curriculum_context": {
                            "source_board": (
                                topic_obj.source.board_or_state
                                if topic_obj is not None and topic_obj.source
                                else None
                            ),
                            "textbook_edition": (
                                topic_obj.source.textbook_edition
                                if topic_obj is not None and topic_obj.source
                                else None
                            ),
                        },
                    }
                    if isinstance(hydrated_kp, dict):
                        hydrated_kp = dict(hydrated_kp)
                        hydrated_kp["active_topic"] = chosen_profile

                    rec = compute_adaptive_quiz_recommendation(
                        topic_id=target_topic_id,
                        topic_title=target_topic_title,
                        topic_profile=chosen_profile,
                        knowledge_profile=hydrated_kp,
                        workflow=workflow,
                        loop_count=loop_count,
                        weak_concepts=weak_concepts,
                        active_misconceptions=active_misconceptions,
                        performance_analysis=performance_analysis,
                        explicit_current_mastery=explicit_current_mastery,
                        selection_mode=selection_mode,
                        language=language,
                    )
                    return rec, selected_topic_meta, hydrated_kp

        rec = compute_adaptive_quiz_recommendation(
            topic_id=target_topic_id,
            topic_title=target_topic_title,
            topic_profile=_extract_topic_profile_from_knowledge_profile(hydrated_kp, target_topic_id),
            knowledge_profile=hydrated_kp,
            workflow=workflow,
            loop_count=loop_count,
            weak_concepts=weak_concepts,
            active_misconceptions=active_misconceptions,
            performance_analysis=performance_analysis,
            explicit_current_mastery=explicit_current_mastery,
            selection_mode=selection_mode,
            language=language,
        )
        return rec, selected_topic_meta, hydrated_kp


def validate_and_enforce_quiz_metadata(
    q_data: Dict[str, Any],
    recommendation: Dict[str, Any],
    *,
    fallback_topic_title: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validate generated quiz question payload and strictly enforce the
    deterministic recommended difficulty and grounded topic metadata so the
    LLM cannot override deterministic adaptive calibration.
    """
    result = dict(q_data or {})
    enforced_diff = recommendation.get("difficulty", "easy")
    if enforced_diff not in VALID_DIFFICULTIES:
        enforced_diff = "easy"

    # Never allow LLM response to override deterministic adaptive difficulty.
    result["difficulty"] = enforced_diff
    result["recommended_difficulty"] = enforced_diff

    question_text = str(result.get("question_text") or "").strip()
    if not question_text:
        topic_label = recommendation.get("topic_title") or fallback_topic_title or "the selected topic"
        question_text = f"State and apply a key concept from {topic_label}."
    result["question_text"] = question_text

    expected_answer = str(result.get("expected_answer") or "").strip() or "Verified syllabus solution."
    result["expected_answer"] = expected_answer

    hint = str(result.get("hint") or "").strip() or "Review the core principles of this topic."
    result["hint"] = hint

    speech_text = str(result.get("speech_text") or "").strip()
    if not speech_text:
        speech_text = clean_text_for_speech(question_text)
    result["speech_text"] = speech_text

    topic_id = recommendation.get("topic_id")
    topic_title = recommendation.get("topic_title") or fallback_topic_title
    if topic_id:
        result["topic_id"] = topic_id
    if topic_title:
        result["topic_title"] = topic_title

    result["selection_reason"] = recommendation.get("student_explanation")
    result["reason_code"] = recommendation.get("reason_code")
    result["evidence_confidence"] = recommendation.get("evidence_confidence")
    result["revision_priority"] = recommendation.get("revision_priority")
    return result
