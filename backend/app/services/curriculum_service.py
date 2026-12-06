from typing import Optional, List, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from backend.app.db.models.curriculum import CurriculumSource, Subject, Topic, TopicStreamMapping
from backend.app.db.models.student import Student

class CurriculumService:
    """
    Decoupled service for querying and validating educational curriculum
    sources, subjects, and topics strictly from verified database records.
    Prevents LLM hallucination and enforces student tier alignment.
    """

    @staticmethod
    async def get_curriculum_sources(session: AsyncSession) -> List[CurriculumSource]:
        """Fetch all verified curriculum sources."""
        result = await session.execute(select(CurriculumSource))
        return list(result.scalars().all())

    @staticmethod
    async def get_subjects(
        session: AsyncSession,
        education_level: str,
        group_stream: Optional[str] = None
    ) -> List[Subject]:
        """Fetch subjects filtered by education level and optional group stream."""
        stmt = select(Subject).where(Subject.education_level == education_level)
        if group_stream is not None:
            stmt = stmt.where(Subject.group_stream == group_stream)
        else:
            stmt = stmt.where(Subject.group_stream.is_(None))

        result = await session.execute(stmt)
        return list(result.scalars().all())

    @staticmethod
    async def get_topics(
        session: AsyncSession,
        subject_id: str,
        grade_or_year: Optional[int] = None
    ) -> List[Topic]:
        """Fetch topics for a subject (including verified cross-stream mappings), optionally filtered by grade/year."""
        stmt = (
            select(Topic)
            .options(selectinload(Topic.source), selectinload(Topic.translation_source))
            .outerjoin(TopicStreamMapping, Topic.id == TopicStreamMapping.topic_id)
            .where(
                (Topic.subject_id == subject_id) |
                (TopicStreamMapping.target_subject_id == subject_id)
            )
            .distinct()
        )
        if grade_or_year is not None:
            stmt = stmt.where(Topic.grade_or_year == grade_or_year)

        result = await session.execute(stmt)
        return list(result.scalars().all())

    @staticmethod
    async def get_topic_by_id(session: AsyncSession, topic_id: str) -> Optional[Topic]:
        """Fetch a specific topic with its sources, parent subject, and cross-stream mappings."""
        stmt = (
            select(Topic)
            .options(
                selectinload(Topic.source),
                selectinload(Topic.translation_source),
                selectinload(Topic.subject),
                selectinload(Topic.stream_mappings),
            )
            .where(Topic.id == topic_id)
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    @staticmethod
    async def get_curriculum_for_student(
        session: AsyncSession,
        student_id: str
    ) -> Dict[str, Any]:
        """
        Fetch the complete verified curriculum matching a student's enrolled tier,
        including dual provenance (board, translation board, textbook edition, document reference).
        """
        student_res = await session.execute(
            select(Student).where(Student.id == student_id)
        )
        student = student_res.scalar_one_or_none()
        if not student:
            raise ValueError(f"Student with id {student_id} not found.")

        subjects = await CurriculumService.get_subjects(
            session=session,
            education_level=student.education_level,
            group_stream=student.group_stream,
        )

        curriculum_tree = []
        for subj in subjects:
            topics = await CurriculumService.get_topics(
                session=session,
                subject_id=subj.id,
                grade_or_year=student.grade_or_year,
            )
            if not topics:
                continue

            # First topic source provides source metadata
            source_info = topics[0].source if topics and topics[0].source else None

            curriculum_tree.append({
                "subject_id": subj.id,
                "subject_name": subj.name,
                "source_board": source_info.board_or_state if source_info else None,
                "textbook_edition": source_info.textbook_edition if source_info else None,
                "document_reference": source_info.document_ref if source_info else None,
                "topics": [
                    {
                        "topic_id": t.id,
                        "chapter_number": t.chapter_number,
                        "chapter_title": t.chapter_title,
                        "chapter_title_telugu": getattr(t, "chapter_title_telugu", None),
                        "section_name": t.section_name,
                        "learning_objectives_json": t.learning_objectives_json,
                        "verified_formulas_json": t.verified_formulas_json,
                        "concept_summary_json": getattr(t, "concept_summary_json", None),
                        "source_board": t.source.board_or_state if t.source else None,
                        "translation_board": t.translation_source.board_or_state if t.translation_source else None,
                    }
                    for t in topics
                ]
            })

        return {
            "student_id": student.id,
            "education_level": student.education_level,
            "grade_or_year": student.grade_or_year,
            "group_stream": student.group_stream,
            "curriculum": curriculum_tree,
        }

    @staticmethod
    async def validate_topic_alignment(
        session: AsyncSession,
        student_id: str,
        topic_id: str
    ) -> bool:
        """
        Validate whether a topic aligns strictly with the student's enrolled grade and stream.
        Enforces tier isolation while supporting verified cross-stream mappings (e.g. shared Intermediate Physics/Chemistry).
        """
        topic = await CurriculumService.get_topic_by_id(session, topic_id)
        if not topic or not topic.subject:
            return False

        student_res = await session.execute(
            select(Student).where(Student.id == student_id)
        )
        student = student_res.scalar_one_or_none()
        if not student:
            return False

        subject = topic.subject
        # 1. Tier and Grade/Year must match strictly
        if subject.education_level != student.education_level or topic.grade_or_year != student.grade_or_year:
            return False

        # 2. For School, stream must be None on both student and subject
        if student.education_level == "school":
            return subject.group_stream is None

        # 3. For Intermediate: direct stream match
        if subject.group_stream == student.group_stream:
            return True

        # 4. For Intermediate: check verified cross-stream mapping (e.g. MPC shared with BiPC)
        if student.education_level == "intermediate" and student.group_stream is not None:
            stmt = select(TopicStreamMapping).where(
                TopicStreamMapping.topic_id == topic.id,
                TopicStreamMapping.target_stream == student.group_stream,
            )
            res = await session.execute(stmt)
            return res.scalar_one_or_none() is not None

        return False
