import json
import re
import uuid
from datetime import datetime, timezone, timedelta
from typing import Optional, List, Dict, Any
from sqlalchemy import case, select, and_, or_, func
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.learner_memory import StudentMisconception, LearnerPreference
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.curriculum import Topic
from backend.app.db.session import get_session_dialect_name, supports_row_locking


class LearnerMemoryService:
    """
    Learner Memory & Misconception Service:
    - Structured, persistent catalog of student-specific conceptual misconceptions.
    - Explicit vs inferred student learning preferences.
    - Deterministic, explainable spaced repetition scheduling (1d -> 3d -> 7d -> 14d -> 30d).
    - Multi-tenant student isolation guaranteed across all operations.
    """

    INTERVAL_LADDER = [1, 3, 7, 14, 30]

    @staticmethod
    def normalize_concept_key(raw_text: str) -> str:
        """Normalize raw misconception string into a stable identifier key."""
        if not raw_text:
            return "general_misconception"
        # Take first sentence or up to 60 characters
        first_clause = re.split(r"[\.\,\;\:\n]", raw_text.strip())[0].strip()
        cleaned = re.sub(r"[^\w\s-]", "", first_clause).lower()
        key = re.sub(r"[\s-]+", "_", cleaned).strip("_")
        return key[:60] if key else "general_misconception"

    @staticmethod
    def categorize_misconception(text: str) -> str:
        """Classify misconception into an educational category based on diagnostic signals."""
        t_low = text.lower()
        if any(w in t_low for w in ["sign", "negative", "positive", "minus", "plus"]):
            return "sign_error"
        if any(w in t_low for w in ["calc", "arithmetic", "multipl", "divid", "subtract", "addition", "fraction", "square root"]):
            return "calculation"
        if any(w in t_low for w in ["unit", "si unit", "meter", "second", "kg", "joule", "newton", "watt", "volt"]):
            return "unit_error"
        if any(w in t_low for w in ["notation", "symbol", "subscript", "superscript", "delta", "exponent"]):
            return "notation"
        if any(w in t_low for w in ["formula", "equation", "substitut", "reciprocal", "inverted", "variable"]):
            return "formula_misuse"
        return "conceptual_confusion"

    @classmethod
    async def record_or_update_misconception(
        cls,
        db: AsyncSession,
        student_id: str,
        topic_id: str,
        misconception_text: str,
        student_answer_text: Optional[str] = None,
        confidence: float = 0.8,
        confidence_score: Optional[float] = None,
    ) -> StudentMisconception:
        """
        Atomically record a newly diagnosed misconception or update an existing occurrence.
        Uses dialect-aware `INSERT ... ON CONFLICT (student_id, topic_id, concept_key) DO UPDATE`
        so concurrent workers never create duplicate rows or lose `occurrence_count` increments.
        """
        now = datetime.now(timezone.utc)
        if confidence_score is not None:
            confidence = confidence_score
        concept_key = cls.normalize_concept_key(misconception_text)
        category = cls.categorize_misconception(misconception_text)
        cleaned_desc = misconception_text.strip()

        answer_snippet = student_answer_text.strip()[:200] if student_answer_text else None
        evidence_json = json.dumps([answer_snippet]) if answer_snippet else None
        title = cleaned_desc
        if len(title) > 200:
            title = title[:197] + "..."
        initial_conf = max(0.1, min(1.0, confidence))

        insert_fn = pg_insert if get_session_dialect_name(db) == "postgresql" else sqlite_insert
        upsert_stmt = insert_fn(StudentMisconception).values(
            id=f"misc_{uuid.uuid4().hex[:12]}",
            student_id=student_id,
            topic_id=topic_id,
            concept_key=concept_key,
            title=title,
            description=cleaned_desc,
            category=category,
            occurrence_count=1,
            evidence_snippets_json=evidence_json,
            status="active",
            confidence_score=initial_conf,
            first_detected_at=now,
            last_observed_at=now,
            resolved_at=None,
        )
        upsert_stmt = upsert_stmt.on_conflict_do_update(
            index_elements=["student_id", "topic_id", "concept_key"],
            set_={
                "occurrence_count": StudentMisconception.occurrence_count + 1,
                "last_observed_at": now,
                "description": cleaned_desc,
                "confidence_score": case(
                    (StudentMisconception.confidence_score + 0.05 > 1.0, 1.0),
                    else_=StudentMisconception.confidence_score + 0.05,
                ),
                "status": case(
                    (StudentMisconception.status == "resolved", "revisiting"),
                    else_=StudentMisconception.status,
                ),
                "resolved_at": case(
                    (StudentMisconception.status == "resolved", None),
                    else_=StudentMisconception.resolved_at,
                ),
            },
        )
        await db.execute(upsert_stmt)

        fetch_stmt = (
            select(StudentMisconception)
            .where(
                StudentMisconception.student_id == student_id,
                StudentMisconception.topic_id == topic_id,
                StudentMisconception.concept_key == concept_key,
            )
            .execution_options(populate_existing=True)
        )
        if supports_row_locking(db):
            fetch_stmt = fetch_stmt.with_for_update()

        existing = (await db.execute(fetch_stmt)).scalar_one()

        if answer_snippet:
            snippets: List[str] = []
            if existing.evidence_snippets_json:
                try:
                    snippets = json.loads(existing.evidence_snippets_json)
                except Exception:
                    snippets = []
            if answer_snippet not in snippets:
                snippets.append(answer_snippet)
                if len(snippets) > 5:
                    snippets = snippets[-5:]
                existing.evidence_snippets_json = json.dumps(snippets)

        await db.flush()
        return existing

    @classmethod
    async def resolve_misconceptions_for_topic(
        cls,
        db: AsyncSession,
        student_id: str,
        topic_id: str,
        resolution_evidence: str,
    ) -> List[StudentMisconception]:
        """
        Transition active misconceptions for a topic to 'resolved' when student demonstrates mastery.
        """
        now = datetime.now(timezone.utc)
        stmt = (
            select(StudentMisconception)
            .where(
                StudentMisconception.student_id == student_id,
                StudentMisconception.topic_id == topic_id,
                StudentMisconception.status.in_(["active", "revisiting"]),
            )
            .execution_options(populate_existing=True)
        )
        if supports_row_locking(db):
            stmt = stmt.with_for_update()
        res = await db.execute(stmt)
        records = list(res.scalars().all())

        for rec in records:
            rec.status = "resolved"
            rec.resolved_at = now
            rec.resolution_evidence = resolution_evidence.strip()[:500]

        await db.flush()
        return records

    @classmethod
    async def get_active_misconceptions(
        cls,
        db: AsyncSession,
        student_id: str,
        topic_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve active and revisiting misconceptions for a student."""
        stmt = (
            select(StudentMisconception, Topic)
            .join(Topic, StudentMisconception.topic_id == Topic.id)
            .where(
                StudentMisconception.student_id == student_id,
                StudentMisconception.status.in_(["active", "revisiting"]),
            )
        )
        if topic_id:
            stmt = stmt.where(StudentMisconception.topic_id == topic_id)

        stmt = stmt.order_by(StudentMisconception.last_observed_at.desc())
        res = await db.execute(stmt)

        results = []
        for misc, top in res.all():
            results.append({
                "id": misc.id,
                "topic_id": misc.topic_id,
                "chapter_title": top.chapter_title,
                "chapter_title_telugu": top.chapter_title_telugu,
                "concept_key": misc.concept_key,
                "title": misc.title,
                "description": misc.description,
                "category": misc.category,
                "occurrence_count": misc.occurrence_count,
                "status": misc.status,
                "confidence_score": misc.confidence_score,
                "first_detected_at": misc.first_detected_at.isoformat(),
                "last_observed_at": misc.last_observed_at.isoformat(),
            })
        return results

    @classmethod
    async def get_all_misconceptions(
        cls,
        db: AsyncSession,
        student_id: str,
        topic_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fetch both active and resolved misconceptions for student progress reporting."""
        stmt = (
            select(StudentMisconception, Topic)
            .join(Topic, StudentMisconception.topic_id == Topic.id)
            .where(StudentMisconception.student_id == student_id)
        )
        if topic_id:
            stmt = stmt.where(StudentMisconception.topic_id == topic_id)

        stmt = stmt.order_by(StudentMisconception.last_observed_at.desc())
        res = await db.execute(stmt)

        active = []
        resolved = []

        for misc, top in res.all():
            item = {
                "id": misc.id,
                "topic_id": misc.topic_id,
                "chapter_title": top.chapter_title,
                "chapter_title_telugu": top.chapter_title_telugu,
                "concept_key": misc.concept_key,
                "title": misc.title,
                "description": misc.description,
                "category": misc.category,
                "occurrence_count": misc.occurrence_count,
                "status": misc.status,
                "confidence_score": misc.confidence_score,
                "first_detected_at": misc.first_detected_at.isoformat(),
                "last_observed_at": misc.last_observed_at.isoformat(),
                "resolved_at": misc.resolved_at.isoformat() if misc.resolved_at else None,
                "resolution_evidence": misc.resolution_evidence,
            }
            if misc.status in ("active", "revisiting"):
                active.append(item)
            else:
                resolved.append(item)

        return {
            "student_id": student_id,
            "total_active": len(active),
            "total_resolved": len(resolved),
            "active_misconceptions": active,
            "resolved_misconceptions": resolved,
        }

    @classmethod
    async def get_learner_preferences(
        cls,
        db: AsyncSession,
        student_id: str,
        default_language: str = "te-IN",
        fallback_language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Retrieve learner preferences, creating default record if none exists."""
        if fallback_language:
            default_language = fallback_language
        stmt = select(LearnerPreference).where(LearnerPreference.student_id == student_id)
        res = await db.execute(stmt)
        pref = res.scalar_one_or_none()

        if not pref:
            return {
                "student_id": student_id,
                "preferred_language": default_language if default_language in ("te-IN", "en-IN", "tanglish") else "te-IN",
                "explanation_depth": "standard",
                "learning_style": "concept_first",
                "revision_style": "spaced_quiz",
                "is_explicit": False,
                "updated_at": None,
            }

        return {
            "student_id": pref.student_id,
            "preferred_language": pref.preferred_language,
            "explanation_depth": pref.explanation_depth,
            "learning_style": pref.learning_style,
            "revision_style": pref.revision_style,
            "is_explicit": bool(pref.is_explicit),
            "updated_at": pref.updated_at.isoformat(),
        }

    @classmethod
    async def update_learner_preferences(
        cls,
        db: AsyncSession,
        student_id: str,
        prefs: Dict[str, Any],
        is_explicit: bool = True,
    ) -> Dict[str, Any]:
        """
        Atomically upsert learner preferences using dialect-aware `ON CONFLICT (student_id) DO UPDATE`.
        Only explicitly provided fields are modified on conflict, preventing disjoint partial update
        overwrites and first-write race IntegrityErrors across concurrent workers.
        """
        now = datetime.now(timezone.utc)

        allowed_langs = {"te-IN", "en-IN", "tanglish"}
        allowed_depths = {"concise", "standard", "detailed_step_by_step"}
        allowed_styles = {"concept_first", "example_first", "formula_rigorous"}
        allowed_rev_styles = {"spaced_quiz", "socratic_review", "flashcard_prompt"}

        lang = prefs.get("preferred_language")
        depth = prefs.get("explanation_depth")
        style = prefs.get("learning_style")
        rev_style = prefs.get("revision_style")

        if lang and lang not in allowed_langs:
            raise ValueError(f"Invalid preferred_language: {lang}. Allowed: {allowed_langs}")
        if depth and depth not in allowed_depths:
            raise ValueError(f"Invalid explanation_depth: {depth}. Allowed: {allowed_depths}")
        if style and style not in allowed_styles:
            raise ValueError(f"Invalid learning_style: {style}. Allowed: {allowed_styles}")
        if rev_style and rev_style not in allowed_rev_styles:
            raise ValueError(f"Invalid revision_style: {rev_style}. Allowed: {allowed_rev_styles}")

        insert_fn = pg_insert if get_session_dialect_name(db) == "postgresql" else sqlite_insert
        update_set: Dict[str, Any] = {
            "is_explicit": 1 if is_explicit else LearnerPreference.is_explicit,
            "updated_at": now,
        }
        if lang:
            update_set["preferred_language"] = lang
        if depth:
            update_set["explanation_depth"] = depth
        if style:
            update_set["learning_style"] = style
        if rev_style:
            update_set["revision_style"] = rev_style

        upsert_stmt = insert_fn(LearnerPreference).values(
            id=f"pref_{uuid.uuid4().hex[:12]}",
            student_id=student_id,
            preferred_language=lang or "te-IN",
            explanation_depth=depth or "standard",
            learning_style=style or "concept_first",
            revision_style=rev_style or "spaced_quiz",
            is_explicit=1 if is_explicit else 0,
            created_at=now,
            updated_at=now,
        ).on_conflict_do_update(
            index_elements=["student_id"],
            set_=update_set,
        )
        await db.execute(upsert_stmt)

        fetch_stmt = (
            select(LearnerPreference)
            .where(LearnerPreference.student_id == student_id)
            .execution_options(populate_existing=True)
        )
        pref = (await db.execute(fetch_stmt)).scalar_one()

        await db.flush()
        return {
            "student_id": pref.student_id,
            "preferred_language": pref.preferred_language,
            "explanation_depth": pref.explanation_depth,
            "learning_style": pref.learning_style,
            "revision_style": pref.revision_style,
            "is_explicit": bool(pref.is_explicit),
            "updated_at": pref.updated_at.isoformat(),
        }

    @classmethod
    async def upsert_learning_progress(
        cls,
        db: AsyncSession,
        student_id: str,
        topic_id: str,
        new_mastery: float,
        score: float,
        is_correct: bool,
        has_active_misconceptions: bool,
        now: Optional[datetime] = None,
    ) -> LearningProgress:
        """
        Atomically upsert `LearningProgress` for `(student_id, topic_id)` using
        dialect-aware `ON CONFLICT (student_id, topic_id) DO UPDATE`, then update
        the spaced-repetition schedule under row-lock protection where supported.
        """
        if now is None:
            now = datetime.now(timezone.utc)

        clamped_mastery = max(0.0, min(1.0, float(new_mastery)))
        needs_rev = 1 if clamped_mastery < 0.6 else 0

        insert_fn = pg_insert if get_session_dialect_name(db) == "postgresql" else sqlite_insert
        upsert_stmt = insert_fn(LearningProgress).values(
            id=f"prog_{uuid.uuid4().hex[:12]}",
            student_id=student_id,
            topic_id=topic_id,
            mastery_score=clamped_mastery,
            practice_count=1,
            last_practiced_at=now,
            needs_revision=needs_rev,
            retention_interval_days=1,
            successful_recalls=0,
        ).on_conflict_do_update(
            index_elements=["student_id", "topic_id"],
            set_={
                "mastery_score": clamped_mastery,
                "practice_count": LearningProgress.practice_count + 1,
                "last_practiced_at": now,
                "needs_revision": needs_rev,
            },
        )
        await db.execute(upsert_stmt)

        fetch_stmt = (
            select(LearningProgress)
            .where(
                LearningProgress.student_id == student_id,
                LearningProgress.topic_id == topic_id,
            )
            .execution_options(populate_existing=True)
        )
        if supports_row_locking(db):
            fetch_stmt = fetch_stmt.with_for_update()

        progress = (await db.execute(fetch_stmt)).scalar_one()
        await cls.update_spaced_repetition_schedule(
            progress=progress,
            score=score,
            is_correct=is_correct,
            has_active_misconceptions=has_active_misconceptions,
            now=now,
        )
        await db.flush()
        return progress

    @classmethod
    async def update_spaced_repetition_schedule(
        cls,
        progress: LearningProgress,
        score: float,
        is_correct: bool,
        has_active_misconceptions: bool,
        now: Optional[datetime] = None,
    ) -> LearningProgress:
        """
        Deterministic, explainable spaced repetition scheduling:
        Interval ladder: [1, 3, 7, 14, 30] days.
        - Successful recall (score >= 0.8 & no misconceptions): increments streak and advances interval.
        - Failure / misconception detected (score < 0.6 or active misconceptions): resets streak to 0 and interval to 1 day.
        """
        if now is None:
            now = datetime.now(timezone.utc)

        if is_correct and score >= 0.8 and not has_active_misconceptions:
            streak = getattr(progress, "successful_recalls", 0) + 1
            idx = min(streak, len(cls.INTERVAL_LADDER) - 1)
            interval_days = cls.INTERVAL_LADDER[idx]

            progress.successful_recalls = streak
            progress.retention_interval_days = interval_days
            progress.next_review_due_at = now + timedelta(days=interval_days)
            progress.last_reviewed_at = now
            if progress.mastery_score >= 0.8:
                progress.needs_revision = 0
        elif score < 0.6 or has_active_misconceptions:
            progress.successful_recalls = 0
            progress.retention_interval_days = 1
            progress.next_review_due_at = now + timedelta(days=1)
            progress.last_reviewed_at = now
            progress.needs_revision = 1
        else:
            # Moderate recall (0.6 <= score < 0.8): preserve current interval without advancing
            current_interval = getattr(progress, "retention_interval_days", 1) or 1
            progress.next_review_due_at = now + timedelta(days=current_interval)
            progress.last_reviewed_at = now

        return progress

    @classmethod
    async def get_revision_schedule(
        cls,
        db: AsyncSession,
        student_id: str,
    ) -> Dict[str, Any]:
        """
        Query topics due for revision based on next_review_due_at or needs_revision flag.
        Separates into 'due_topics' (ready for spaced review) and 'upcoming_topics'.
        """
        now = datetime.now(timezone.utc)
        stmt = (
            select(LearningProgress, Topic)
            .join(Topic, LearningProgress.topic_id == Topic.id)
            .where(
                LearningProgress.student_id == student_id,
                LearningProgress.practice_count > 0,
            )
        )
        res = await db.execute(stmt)

        due_list = []
        upcoming_list = []

        for prog, top in res.all():
            due_at = prog.next_review_due_at
            if due_at and due_at.tzinfo is None:
                due_at = due_at.replace(tzinfo=timezone.utc)

            is_due = (due_at is not None and due_at <= now) or (prog.needs_revision == 1)
            days_overdue = 0
            if due_at and due_at <= now:
                days_overdue = max(0, (now - due_at).days)

            item = {
                "topic_id": prog.topic_id,
                "chapter_title": top.chapter_title,
                "chapter_title_telugu": top.chapter_title_telugu,
                "chapter_number": top.chapter_number,
                "mastery_score": round(prog.mastery_score, 2),
                "mastery_percentage": round(prog.mastery_score * 100, 1),
                "practice_count": prog.practice_count,
                "retention_interval_days": prog.retention_interval_days,
                "successful_recalls": prog.successful_recalls,
                "needs_revision": bool(prog.needs_revision),
                "next_review_due_at": due_at.isoformat() if due_at else None,
                "last_reviewed_at": prog.last_reviewed_at.isoformat() if prog.last_reviewed_at else None,
                "days_overdue": days_overdue,
            }

            if is_due:
                due_list.append(item)
            else:
                upcoming_list.append(item)

        # Sort due topics by days_overdue desc, then mastery_score asc
        due_list.sort(key=lambda x: (-x["days_overdue"], x["mastery_score"]))
        # Sort upcoming by next_review_due_at asc
        upcoming_list.sort(key=lambda x: x["next_review_due_at"] or "")

        return {
            "student_id": student_id,
            "total_due": len(due_list),
            "total_upcoming": len(upcoming_list),
            "due_topics": due_list,
            "upcoming_topics": upcoming_list,
        }
