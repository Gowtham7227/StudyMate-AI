import json
import uuid
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any
from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, UTCDateTime

class CurriculumSource(Base):
    __tablename__ = "curriculum_sources"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    board_or_state: Mapped[str] = mapped_column(String(50), nullable=False)
    academic_year: Mapped[str] = mapped_column(String(20), nullable=False)
    textbook_title: Mapped[str] = mapped_column(String(150), nullable=False)
    textbook_edition: Mapped[str] = mapped_column(String(50), nullable=False)
    publication_source: Mapped[str] = mapped_column(String(150), nullable=False)
    document_ref: Mapped[str] = mapped_column(String(100), nullable=False)

    topics = relationship("Topic", foreign_keys="[Topic.source_id]", back_populates="source")


class Subject(Base):
    __tablename__ = "subjects"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    name: Mapped[str] = mapped_column(String(50), nullable=False)
    education_level: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint("education_level IN ('school', 'intermediate')", name="chk_subj_edu_level"),
        nullable=False,
    )
    group_stream: Mapped[str | None] = mapped_column(
        String(10),
        CheckConstraint("group_stream IN ('MPC', 'BiPC') OR group_stream IS NULL", name="chk_subj_group"),
        nullable=True,
    )

    topics = relationship("Topic", back_populates="subject", cascade="all, delete-orphan")
    study_plans = relationship("StudyPlan", back_populates="subject", cascade="all, delete-orphan")


class Topic(Base):
    __tablename__ = "topics"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    source_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("curriculum_sources.id", ondelete="RESTRICT"), nullable=False
    )
    translation_source_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("curriculum_sources.id", ondelete="SET NULL"), nullable=True
    )
    subject_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("subjects.id", ondelete="CASCADE"), nullable=False
    )
    grade_or_year: Mapped[int] = mapped_column(Integer, nullable=False)
    chapter_number: Mapped[int] = mapped_column(Integer, nullable=False)
    chapter_title: Mapped[str] = mapped_column(String(150), nullable=False)
    chapter_title_telugu: Mapped[str | None] = mapped_column(String(150), nullable=True)
    section_name: Mapped[str | None] = mapped_column(String(150), nullable=True)
    verified_formulas_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    learning_objectives_json: Mapped[str] = mapped_column(Text, nullable=False)
    concept_summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    __table_args__ = (
        Index("idx_topics_subject_grade", "subject_id", "grade_or_year"),
    )

    source = relationship("CurriculumSource", foreign_keys=[source_id], back_populates="topics")
    translation_source = relationship("CurriculumSource", foreign_keys=[translation_source_id])
    subject = relationship("Subject", back_populates="topics")
    aliases = relationship("TopicAlias", back_populates="topic", cascade="all, delete-orphan")
    stream_mappings = relationship("TopicStreamMapping", back_populates="topic", cascade="all, delete-orphan")
    quizzes = relationship("Quiz", back_populates="topic", cascade="all, delete-orphan")
    milestones = relationship("StudyMilestone", back_populates="topic", cascade="all, delete-orphan")
    progress_records = relationship("LearningProgress", back_populates="topic", cascade="all, delete-orphan")
    misconceptions = relationship("StudentMisconception", back_populates="topic", cascade="all, delete-orphan")

    def validate_concept_summary(self) -> Optional[List[Dict[str, Any]]]:
        """
        Validate that concept_summary_json contains a valid JSON array of concept objects.
        Returns parsed list of concept dictionaries if present, or None if null.
        Raises ValueError if invalid JSON or invalid schema structure.
        """
        if not self.concept_summary_json:
            return None
        try:
            data = json.loads(self.concept_summary_json)
        except Exception as err:
            raise ValueError(f"concept_summary_json contains invalid JSON: {err}")
        if not isinstance(data, list):
            raise ValueError("concept_summary_json must be a JSON array of concept objects")
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"Concept item at index {idx} must be a JSON object/dict")
        return data


class TopicAlias(Base):
    __tablename__ = "topic_aliases"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    topic_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("topics.id", ondelete="CASCADE"), nullable=False
    )
    language: Mapped[str] = mapped_column(
        String(10),
        CheckConstraint("language IN ('en-IN', 'te-IN', 'tanglish')", name="chk_alias_language"),
        nullable=False,
    )
    alias_text: Mapped[str] = mapped_column(String(150), nullable=False)
    alias_type: Mapped[str] = mapped_column(
        String(30),
        CheckConstraint("alias_type IN ('title', 'synonym', 'concept', 'transliteration')", name="chk_alias_type"),
        nullable=False,
    )
    normalized_text: Mapped[str] = mapped_column(String(150), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("topic_id", "language", "normalized_text", name="uq_topic_alias_lang_norm"),
        Index("idx_aliases_norm_lang", "normalized_text", "language"),
        Index("idx_aliases_topic", "topic_id"),
    )

    topic = relationship("Topic", back_populates="aliases")


class TopicStreamMapping(Base):
    __tablename__ = "topic_stream_mappings"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    topic_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("topics.id", ondelete="CASCADE"), nullable=False
    )
    target_stream: Mapped[str] = mapped_column(
        String(10),
        CheckConstraint("target_stream IN ('MPC', 'BiPC')", name="chk_mapping_stream"),
        nullable=False,
    )
    target_subject_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("subjects.id", ondelete="CASCADE"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("topic_id", "target_stream", name="uq_topic_stream_target"),
        Index("idx_stream_mapping_topic", "topic_id"),
        Index("idx_stream_mapping_target", "target_stream", "target_subject_id"),
    )

    topic = relationship("Topic", back_populates="stream_mappings")
    target_subject = relationship("Subject")
