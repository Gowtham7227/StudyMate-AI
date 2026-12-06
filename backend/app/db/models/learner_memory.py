import uuid
import json
from datetime import datetime, timezone
from sqlalchemy import (
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, UTCDateTime


class StudentMisconception(Base):
    __tablename__ = "student_misconceptions"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    student_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("students.id", ondelete="CASCADE"), nullable=False
    )
    topic_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("topics.id", ondelete="CASCADE"), nullable=False
    )
    concept_key: Mapped[str] = mapped_column(String(100), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(
        String(50),
        CheckConstraint(
            "category IN ('calculation', 'formula_misuse', 'conceptual_confusion', 'notation', 'sign_error', 'unit_error', 'general')",
            name="chk_misconception_category",
        ),
        default="conceptual_confusion",
        nullable=False,
    )
    occurrence_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    evidence_snippets_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint(
            "status IN ('active', 'resolved', 'revisiting')",
            name="chk_misconception_status",
        ),
        default="active",
        nullable=False,
    )
    confidence_score: Mapped[float] = mapped_column(
        Float,
        CheckConstraint("confidence_score BETWEEN 0.0 AND 1.0", name="chk_misconception_confidence"),
        default=0.8,
        nullable=False,
    )
    first_detected_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )
    last_observed_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )
    resolved_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    resolution_evidence: Mapped[str | None] = mapped_column(Text, nullable=True)

    @property
    def evidence_snippets(self) -> list:
        if not self.evidence_snippets_json:
            return []
        try:
            return json.loads(self.evidence_snippets_json)
        except Exception:
            return []

    __table_args__ = (
        UniqueConstraint("student_id", "topic_id", "concept_key", name="uq_student_topic_misconception"),
        Index("idx_misconception_student", "student_id"),
        Index("idx_misconception_topic", "topic_id"),
        Index("idx_misconception_status", "student_id", "status"),
    )

    student = relationship("Student", back_populates="misconceptions")
    topic = relationship("Topic", back_populates="misconceptions")


class LearnerPreference(Base):
    __tablename__ = "learner_preferences"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    student_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("students.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    preferred_language: Mapped[str] = mapped_column(
        String(10),
        CheckConstraint(
            "preferred_language IN ('te-IN', 'en-IN', 'tanglish')",
            name="chk_pref_language",
        ),
        default="te-IN",
        nullable=False,
    )
    explanation_depth: Mapped[str] = mapped_column(
        String(30),
        CheckConstraint(
            "explanation_depth IN ('concise', 'standard', 'detailed_step_by_step')",
            name="chk_pref_depth",
        ),
        default="standard",
        nullable=False,
    )
    learning_style: Mapped[str] = mapped_column(
        String(30),
        CheckConstraint(
            "learning_style IN ('concept_first', 'example_first', 'formula_rigorous')",
            name="chk_pref_style",
        ),
        default="concept_first",
        nullable=False,
    )
    revision_style: Mapped[str] = mapped_column(
        String(30),
        CheckConstraint(
            "revision_style IN ('spaced_quiz', 'socratic_review', 'flashcard_prompt')",
            name="chk_pref_revision_style",
        ),
        default="spaced_quiz",
        nullable=False,
    )
    is_explicit: Mapped[int] = mapped_column(
        Integer,
        CheckConstraint("is_explicit IN (0, 1)", name="chk_pref_is_explicit"),
        default=0,
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_preferences_student", "student_id"),
    )

    student = relationship("Student", back_populates="preferences")
