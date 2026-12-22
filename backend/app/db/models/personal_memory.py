import uuid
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
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base, UTCDateTime

VALID_MEMORY_TYPES = (
    "strategy_outcome",
    "learning_difficulty",
    "continuity_anchor",
    "preferred_modality",
    "learning_pace",
    "student_note",
)

VALID_MEMORY_EVIDENCE_STATUSES = (
    "untested",
    "effective",
    "mixed",
    "ineffective",
    "verified",
)

VALID_MEMORY_SOURCES = (
    "observed",
    "inferred",
    "student_corrected",
)


class StudentLearningMemory(Base):
    """
    Phase G — Student-scoped, bounded, deduplicated long-term AI teacher memory.

    Stores non-PII structured observations of teaching strategy effectiveness,
    recurring learning difficulties, cross-session continuity anchors, inferred
    pacing/modality signals, and student-corrected preferences/notes with expiry
    and auditable evidence counts. Never stores raw chat transcripts or secrets.
    """

    __tablename__ = "student_learning_memories"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: f"mem_{uuid.uuid4().hex[:12]}"
    )
    student_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("students.id", ondelete="CASCADE"), nullable=False
    )
    topic_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("topics.id", ondelete="SET NULL"), nullable=True
    )
    memory_type: Mapped[str] = mapped_column(
        String(40),
        CheckConstraint(
            "memory_type IN ('strategy_outcome', 'learning_difficulty', 'continuity_anchor', "
            "'preferred_modality', 'learning_pace', 'student_note')",
            name="chk_slm_memory_type",
        ),
        nullable=False,
    )
    memory_key: Mapped[str] = mapped_column(String(120), nullable=False)
    title: Mapped[str] = mapped_column(String(160), nullable=False)
    summary: Mapped[str] = mapped_column(String(400), nullable=False)
    strategy_name: Mapped[str | None] = mapped_column(String(50), nullable=True)
    modality: Mapped[str | None] = mapped_column(String(40), nullable=True)
    evidence_status: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint(
            "evidence_status IN ('untested', 'effective', 'mixed', 'ineffective', 'verified')",
            name="chk_slm_evidence_status",
        ),
        default="untested",
        nullable=False,
    )
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    success_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failure_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    confidence_score: Mapped[float] = mapped_column(
        Float,
        CheckConstraint("confidence_score BETWEEN 0.0 AND 1.0", name="chk_slm_confidence"),
        default=0.2,
        nullable=False,
    )
    source: Mapped[str] = mapped_column(
        String(30),
        CheckConstraint(
            "source IN ('observed', 'inferred', 'student_corrected')",
            name="chk_slm_source",
        ),
        default="observed",
        nullable=False,
    )
    is_active: Mapped[int] = mapped_column(
        Integer,
        CheckConstraint("is_active IN (0, 1)", name="chk_slm_active"),
        default=1,
        nullable=False,
    )
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_observed_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )
    expires_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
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
        UniqueConstraint("student_id", "memory_type", "memory_key", name="uq_slm_student_type_key"),
        Index("idx_slm_student_active", "student_id", "is_active", "last_observed_at"),
        Index("idx_slm_student_topic", "student_id", "topic_id"),
        Index("idx_slm_expires", "expires_at"),
    )
