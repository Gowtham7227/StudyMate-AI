import re
import unicodedata
from typing import Optional, List, Dict, Any, Tuple
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.db.models.curriculum import Topic, TopicAlias, Subject, TopicStreamMapping
from backend.app.db.models.student import Student


# ============================================================================
# 1. Pydantic Resolution Schema
# ============================================================================

class TopicResolutionResult(BaseModel):
    status: str = Field(
        description="Resolution status: 'resolved', 'ambiguous', 'not_found', 'out_of_scope'"
    )
    topic_id: Optional[str] = Field(default=None, description="Matched topic ID if resolved")
    topic_title: Optional[str] = Field(default=None, description="Matched chapter title in English")
    chapter_title_telugu: Optional[str] = Field(default=None, description="Matched chapter title in Telugu")
    subject_id: Optional[str] = Field(default=None, description="Subject ID")
    subject_name: Optional[str] = Field(default=None, description="Subject name")
    education_level: Optional[str] = Field(default=None, description="School or Intermediate")
    grade_or_year: Optional[int] = Field(default=None, description="Class/grade or year")
    group_stream: Optional[str] = Field(default=None, description="MPC, BiPC or None")
    matched_alias: Optional[str] = Field(default=None, description="The alias string that triggered the match")
    matched_language: Optional[str] = Field(default=None, description="Language of the matched alias")
    match_type: Optional[str] = Field(default=None, description="Type: exact_alias, exact_title, phrase_containment, token_overlap")
    confidence: float = Field(default=0.0, description="Confidence score from 0.0 to 1.0")
    candidate_topics: List[Dict[str, Any]] = Field(default_factory=list, description="Candidate topics when ambiguous or out-of-scope")
    clarification_required: bool = Field(default=False, description="True if disambiguation question is required")
    reason: str = Field(description="Explanation of resolution outcome")


# ============================================================================
# 2. Multilingual Query Normalization & Tokenization
# ============================================================================

CONVERSATIONAL_FILLERS_TANGLISH = [
    r"\b(explain\s+(cheyyi|chey|cheyandi|cheppandi)|gurinchi\s+(cheppu|cheppandi|explain\s+cheyyi))\b",
    r"\b(cheyyi|chey|cheyandi|cheppandi|cheppu|cheppava|kavali|kavale)\b",
    r"\b(ante\s+(enti|emi)|enti|emi|nerpinchandi|nerpandi|telusukovalani\s+undi|nerchukovali)\b",
    r"\b(chapter|lesson|topic|formulas|sootralu)\b",
]

CONVERSATIONAL_FILLERS_TE = [
    r"(?:^|\s+)(నాకు|మాకు|నేను|దయచేసి|దయచేసిగా)(?:\s+|$)",
    r"(గురించి\s+(చెప్పండి|వివరించండి|చెప్పు|తెలుసుకోవాలనుకుంటున్నాను|మాట్లాడండి))",
    r"(నేర్పించండి|నేర్చుకోవాలి|వివరణ\s+ఇవ్వండి|అంటే\s+ఏమిటి|అర్థం\s+కాలేదు|చెప్పండి|చెప్పు|వివరించండి)",
    r"(పాఠ్యాంశం|పాఠం|అధ్యాయం|సూత్రాలు|ఫార్ములాలు)",
]

CONVERSATIONAL_FILLERS_EN = [
    r"\b(can\s+you\s+)?(please\s+)?(explain|teach\s+me|tell\s+me|what\s+is|what\s+are|how\s+to\s+solve|give\s+notes\s+on|give\s+(?:me\s+)?(?:some\s+|a\s+|practice\s+)?questions?|ask\s+(?:me\s+)?(?:some\s+|a\s+|practice\s+)?questions?|i\s+want\s+to\s+learn|i\s+want\s+to\s+study|help\s+me\s+(?:with|revise|review)|revise|test\s+me\s+on|quiz\s+me|quiz|define|discuss)(\s+(about|regarding|on))?\b",
    r"\b(about|regarding)\b",
    r"\b(in\s+detail|clearly|step\s+by\s+step|for\s+exams?|syllabus|chapter|lesson|topic)\b",
]

SUBJECT_ALIASES: Dict[str, List[str]] = {
    "Mathematics": ["mathematics", "maths", "math", "గణితం", "లెక్కలు", "ganitham", "lekkalu"],
    "Science": ["science", "సైన్స్", "విజ్ఞాన శాస్త్రం"],
    "Physics": ["physics", "భౌతిక శాస్త్రం", "భౌతికశాస్త్రం", "bhauthika shastram"],
    "Chemistry": ["chemistry", "రసాయన శాస్త్రం", "రసాయనశాస్త్రం", "rasayana shastram"],
    "Botany": ["botany", "వృక్ష శాస్త్రం", "వృక్షశాస్త్రం", "vruksha shastram"],
    "Zoology": ["zoology", "జంతు శాస్త్రం", "జంతుశాస్త్రం", "jantu shastram"],
}


def normalize_query_text(text: str) -> str:
    """Normalize query text: lowercase, strip punctuation variations, collapse spaces."""
    cleaned = unicodedata.normalize("NFKC", text or "")
    cleaned = re.sub(r"[\s\-_:,;!?\"'()\[\]{}\.\*\\\/#@$%^&=+<>]+", " ", cleaned.strip().lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_core_topic_phrase(query: str) -> str:
    """Strip conversational wrappers in Tanglish, Telugu, and English to expose core topic phrase."""
    norm = normalize_query_text(query)

    # Strip conversational wrappers: Tanglish and Telugu first, then English
    for pattern in CONVERSATIONAL_FILLERS_TANGLISH + CONVERSATIONAL_FILLERS_TE + CONVERSATIONAL_FILLERS_EN:
        norm = re.sub(pattern, " ", norm, flags=re.IGNORECASE)

    # Collapse resulting spaces
    core = re.sub(r"\s+", " ", norm).strip()
    return core if core else normalize_query_text(query)


# ============================================================================
# 3. Deterministic Curriculum Topic Resolver Service
# ============================================================================

class CurriculumTopicResolver:
    """
    Deterministic Curriculum Topic Resolver:
    - Scopes matching strictly to the student's enrolled grade/stream.
    - Matches across English (en-IN), Telugu (te-IN), and Tanglish aliases.
    - Evaluates exact aliases, exact titles, phrase containment, and token overlap.
    - Detects generic subject queries requiring chapter clarification.
    - Detects out-of-grade / cross-tier inquiries and reports them safely.
    - Zero LLM calls: completely deterministic, explainable, and testable.
    """

    @staticmethod
    async def resolve_topic(
        session: AsyncSession,
        query: str,
        student_id: Optional[str] = None,
        student_context: Optional[Dict[str, Any]] = None,
    ) -> TopicResolutionResult:
        """
        Resolve a student natural-language query to a verified curriculum topic.
        """
        if not query or not query.strip():
            return TopicResolutionResult(
                status="not_found",
                confidence=0.0,
                reason="Query is empty.",
            )

        # 1. Resolve student education profile
        edu_level: Optional[str] = None
        grade_or_year: Optional[int] = None
        group_stream: Optional[str] = None

        if student_context:
            edu_level = student_context.get("education_level")
            grade_or_year = student_context.get("grade_or_year")
            group_stream = student_context.get("group_stream")
        elif student_id:
            s_stmt = select(Student).where(Student.id == student_id)
            student = (await session.execute(s_stmt)).scalar_one_or_none()
            if student:
                edu_level = student.education_level
                grade_or_year = student.grade_or_year
                group_stream = student.group_stream

        if not edu_level or grade_or_year is None:
            return TopicResolutionResult(
                status="not_found",
                confidence=0.0,
                reason="Student education profile (education_level, grade_or_year) missing or invalid.",
            )

        norm_full = normalize_query_text(query)
        norm_core = extract_core_topic_phrase(query)

        # 2. Check for generic subject-only query (e.g. "teach me physics", "ఫిజిక్స్ నేర్పించండి")
        subject_match = await CurriculumTopicResolver._check_generic_subject_query(
            session=session,
            norm_full=norm_full,
            norm_core=norm_core,
            edu_level=edu_level,
            grade_or_year=grade_or_year,
            group_stream=group_stream,
        )
        if subject_match:
            return subject_match

        # 3. Retrieve Candidate Topics Strictly Scoped to Student's Tier & Stream
        scoped_topics = await CurriculumTopicResolver._fetch_scoped_topics(
            session=session,
            edu_level=edu_level,
            grade_or_year=grade_or_year,
            group_stream=group_stream,
        )

        # 4. Evaluate Scoped Candidate Matches
        matches = []
        for topic in scoped_topics:
            match_data = CurriculumTopicResolver._score_topic_match(
                topic=topic,
                norm_full=norm_full,
                norm_core=norm_core,
            )
            if match_data:
                matches.append(match_data)

        # 5. Evaluate Matches
        if matches:
            # Sort by confidence descending
            matches.sort(key=lambda m: m["confidence"], reverse=True)
            top_match = matches[0]

            # Ambiguity check: if multiple distinct topics have high, closely tied confidence
            distinct_top_topics = []
            seen_topic_ids = set()
            for m in matches:
                tid = m["topic"].id
                if tid not in seen_topic_ids:
                    seen_topic_ids.add(tid)
                    distinct_top_topics.append(m)

            if len(distinct_top_topics) > 1:
                first = distinct_top_topics[0]
                second = distinct_top_topics[1]
                # If both are strong matches and score difference is tiny (< 0.08)
                if first["confidence"] >= 0.75 and second["confidence"] >= 0.75 and (first["confidence"] - second["confidence"] < 0.08):
                    candidates = [
                        {
                            "topic_id": m["topic"].id,
                            "topic_title": m["topic"].chapter_title,
                            "chapter_title_telugu": getattr(m["topic"], "chapter_title_telugu", None),
                            "subject_name": m["topic"].subject.name if m["topic"].subject else None,
                            "confidence": round(m["confidence"], 2),
                        }
                        for m in distinct_top_topics[:4]
                    ]
                    return TopicResolutionResult(
                        status="ambiguous",
                        confidence=round(first["confidence"], 2),
                        candidate_topics=candidates,
                        clarification_required=True,
                        reason="Multiple syllabus topics match the query with comparable confidence. Clarification required.",
                    )

            # If top match meets high confidence threshold
            if top_match["confidence"] >= 0.70:
                t = top_match["topic"]
                subj = t.subject
                return TopicResolutionResult(
                    status="resolved",
                    topic_id=t.id,
                    topic_title=t.chapter_title,
                    chapter_title_telugu=getattr(t, "chapter_title_telugu", None),
                    subject_id=subj.id if subj else None,
                    subject_name=subj.name if subj else None,
                    education_level=subj.education_level if subj else edu_level,
                    grade_or_year=t.grade_or_year,
                    group_stream=group_stream or (subj.group_stream if subj else None),
                    matched_alias=top_match.get("matched_alias"),
                    matched_language=top_match.get("matched_language"),
                    match_type=top_match.get("match_type"),
                    confidence=round(top_match["confidence"], 2),
                    candidate_topics=[],
                    clarification_required=False,
                    reason=f"Topic resolved with high confidence ({round(top_match['confidence'], 2)}) via {top_match['match_type']}.",
                )

        # 6. Out-of-Scope / Cross-Tier Inquiry Check (Global Scan)
        out_of_scope_result = await CurriculumTopicResolver._check_out_of_scope_query(
            session=session,
            norm_full=norm_full,
            norm_core=norm_core,
            student_edu_level=edu_level,
            student_grade_or_year=grade_or_year,
            student_group_stream=group_stream,
        )
        if out_of_scope_result:
            return out_of_scope_result

        # 7. Not Found
        return TopicResolutionResult(
            status="not_found",
            confidence=0.0,
            candidate_topics=[],
            clarification_required=False,
            reason="No matching curriculum topic found in syllabus.",
        )

    # ========================================================================
    # Internal Helpers
    # ========================================================================

    @staticmethod
    async def _fetch_scoped_topics(
        session: AsyncSession,
        edu_level: str,
        grade_or_year: int,
        group_stream: Optional[str],
    ) -> List[Topic]:
        """Fetch candidate topics scoped strictly by student's education level, grade, and stream."""
        stmt = (
            select(Topic)
            .options(
                selectinload(Topic.subject),
                selectinload(Topic.source),
                selectinload(Topic.translation_source),
                selectinload(Topic.aliases),
                selectinload(Topic.stream_mappings),
            )
            .join(Subject, Topic.subject_id == Subject.id)
            .where(
                Subject.education_level == edu_level,
                Topic.grade_or_year == grade_or_year,
            )
        )

        res = await session.execute(stmt)
        candidates = list(res.scalars().all())

        if edu_level == "school":
            return candidates

        # For Intermediate: filter by stream including cross-stream mappings
        filtered = []
        for t in candidates:
            subj = t.subject
            if subj.group_stream == group_stream:
                filtered.append(t)
            elif t.stream_mappings:
                for sm in t.stream_mappings:
                    if sm.target_stream == group_stream:
                        filtered.append(t)
                        break
        return filtered

    @staticmethod
    def _score_topic_match(
        topic: Topic,
        norm_full: str,
        norm_core: str,
    ) -> Optional[Dict[str, Any]]:
        """Score how well a candidate topic matches the normalized user query."""
        best_score = 0.0
        best_match_type = ""
        best_alias = ""
        best_lang = ""

        # 1. Exact alias match
        for a in topic.aliases:
            a_norm = a.normalized_text
            if norm_core == a_norm or norm_full == a_norm:
                return {
                    "topic": topic,
                    "confidence": 1.0,
                    "match_type": "exact_alias",
                    "matched_alias": a.alias_text,
                    "matched_language": a.language,
                }

        # 2. Exact Title Match (English or Telugu)
        t_en_norm = normalize_query_text(topic.chapter_title)
        t_te_norm = normalize_query_text(topic.chapter_title_telugu or "")

        if norm_core == t_en_norm or norm_full == t_en_norm:
            return {
                "topic": topic,
                "confidence": 0.98,
                "match_type": "exact_title",
                "matched_alias": topic.chapter_title,
                "matched_language": "en-IN",
            }
        if t_te_norm and (norm_core == t_te_norm or norm_full == t_te_norm):
            return {
                "topic": topic,
                "confidence": 0.98,
                "match_type": "exact_title",
                "matched_alias": topic.chapter_title_telugu,
                "matched_language": "te-IN",
            }

        # 3. Phrase Containment in Full Query or Core Query
        for a in topic.aliases:
            a_norm = a.normalized_text
            # If alias is at least 3 characters and appears as bounded phrase in query
            if len(a_norm) >= 3 and (a_norm in norm_full or a_norm in norm_core):
                score = 0.92
                if score > best_score:
                    best_score = score
                    best_match_type = "phrase_containment"
                    best_alias = a.alias_text
                    best_lang = a.language

            # If core query is at least 4 characters and contained in alias
            elif len(norm_core) >= 4 and norm_core in a_norm:
                score = 0.88
                if score > best_score:
                    best_score = score
                    best_match_type = "phrase_containment"
                    best_alias = a.alias_text
                    best_lang = a.language

        # Check title phrase containment
        if len(t_en_norm) >= 4 and (t_en_norm in norm_full or t_en_norm in norm_core):
            if 0.92 > best_score:
                best_score = 0.92
                best_match_type = "phrase_containment"
                best_alias = topic.chapter_title
                best_lang = "en-IN"

        # 4. Token Overlap (Jaccard / Set overlap)
        core_tokens = set(norm_core.split())
        for a in topic.aliases:
            a_tokens = set(a.normalized_text.split())
            if not a_tokens or not core_tokens:
                continue

            intersection = core_tokens.intersection(a_tokens)
            if intersection:
                # If all alias tokens are present in user query
                if a_tokens.issubset(core_tokens):
                    score = 0.85
                else:
                    overlap_ratio = len(intersection) / len(a_tokens)
                    score = 0.70 * overlap_ratio

                if score > best_score:
                    best_score = score
                    best_match_type = "token_overlap"
                    best_alias = a.alias_text
                    best_lang = a.language

        if best_score >= 0.65:
            return {
                "topic": topic,
                "confidence": best_score,
                "match_type": best_match_type,
                "matched_alias": best_alias,
                "matched_language": best_lang,
            }
        return None

    @staticmethod
    async def _check_generic_subject_query(
        session: AsyncSession,
        norm_full: str,
        norm_core: str,
        edu_level: str,
        grade_or_year: int,
        group_stream: Optional[str],
    ) -> Optional[TopicResolutionResult]:
        """Detect when query specifies only a subject without specifying a chapter."""
        for subj_name, aliases in SUBJECT_ALIASES.items():
            for alias in aliases:
                norm_alias = normalize_query_text(alias)
                # If the core query is exactly the subject alias (e.g. "physics", "maths", "గణితం")
                if norm_core == norm_alias or norm_full == f"teach me {norm_alias}" or norm_full == f"explain {norm_alias}":
                    # Fetch available chapters for this subject and student tier
                    scoped_topics = await CurriculumTopicResolver._fetch_scoped_topics(
                        session=session,
                        edu_level=edu_level,
                        grade_or_year=grade_or_year,
                        group_stream=group_stream,
                    )
                    subj_topics = [
                        t for t in scoped_topics
                        if (t.subject and t.subject.name.lower() == subj_name.lower())
                    ]
                    if subj_topics:
                        candidates = [
                            {
                                "topic_id": t.id,
                                "chapter_number": t.chapter_number,
                                "topic_title": t.chapter_title,
                                "chapter_title_telugu": getattr(t, "chapter_title_telugu", None),
                            }
                            for t in subj_topics
                        ]
                        return TopicResolutionResult(
                            status="ambiguous",
                            subject_name=subj_name,
                            confidence=0.90,
                            candidate_topics=candidates,
                            clarification_required=True,
                            reason=f"Query specifies subject '{subj_name}' without identifying a chapter. Please specify a chapter to study.",
                        )
        return None

    @staticmethod
    async def _check_out_of_scope_query(
        session: AsyncSession,
        norm_full: str,
        norm_core: str,
        student_edu_level: str,
        student_grade_or_year: int,
        student_group_stream: Optional[str],
    ) -> Optional[TopicResolutionResult]:
        """Scan across all curriculum topics to detect out-of-grade or cross-tier inquiries."""
        all_stmt = (
            select(Topic)
            .options(
                selectinload(Topic.subject),
                selectinload(Topic.aliases),
                selectinload(Topic.stream_mappings),
            )
        )
        res = await session.execute(all_stmt)
        all_topics = list(res.scalars().all())

        best_oos_match = None
        best_oos_score = 0.0

        for t in all_topics:
            subj = t.subject
            # Check if topic is already within student's tier and stream
            is_same_tier = (subj.education_level == student_edu_level and t.grade_or_year == student_grade_or_year)
            is_mapped_stream = False
            if t.stream_mappings:
                for sm in t.stream_mappings:
                    if sm.target_stream == student_group_stream:
                        is_mapped_stream = True
                        break

            if is_same_tier and (student_edu_level == "school" or subj.group_stream == student_group_stream or is_mapped_stream):
                continue

            match_data = CurriculumTopicResolver._score_topic_match(
                topic=t,
                norm_full=norm_full,
                norm_core=norm_core,
            )
            if match_data and match_data["confidence"] > best_oos_score:
                best_oos_score = match_data["confidence"]
                best_oos_match = match_data

        if best_oos_match and best_oos_score >= 0.85:
            matched_top = best_oos_match["topic"]
            m_subj = matched_top.subject
            m_tier = m_subj.education_level.capitalize()
            m_grade = matched_top.grade_or_year
            m_stream = f" {m_subj.group_stream}" if m_subj.group_stream else ""

            s_tier = student_edu_level.capitalize()
            s_stream = f" {student_group_stream}" if student_group_stream else ""

            candidate_info = [{
                "topic_id": matched_top.id,
                "topic_title": matched_top.chapter_title,
                "chapter_title_telugu": getattr(matched_top, "chapter_title_telugu", None),
                "education_level": m_subj.education_level,
                "grade_or_year": m_grade,
                "group_stream": m_subj.group_stream,
                "subject_name": m_subj.name,
            }]

            return TopicResolutionResult(
                status="out_of_scope",
                topic_id=matched_top.id,
                topic_title=matched_top.chapter_title,
                chapter_title_telugu=getattr(matched_top, "chapter_title_telugu", None),
                subject_id=m_subj.id,
                subject_name=m_subj.name,
                education_level=m_subj.education_level,
                grade_or_year=m_grade,
                group_stream=m_subj.group_stream,
                confidence=round(best_oos_score, 2),
                candidate_topics=candidate_info,
                clarification_required=False,
                reason=(
                    f"Topic '{matched_top.chapter_title}' belongs to {m_tier} Grade/Year {m_grade}{m_stream} "
                    f"syllabus, which is outside the student's enrolled grade ({s_tier} Grade/Year {student_grade_or_year}{s_stream})."
                ),
            )

        return None
