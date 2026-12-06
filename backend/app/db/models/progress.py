import uuid
from datetime import datetime, timezone
from sqlalchemy import CheckConstraint, Float, ForeignKey, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, UTCDateTime

class LearningProgress(Base):
    __tablename__ = "learning_progress"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    student_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("students.id", ondelete="CASCADE"), nullable=False
    )
    topic_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("topics.id", ondelete="CASCADE"), nullable=False
    )
    mastery_score: Mapped[float] = mapped_column(
        Float, CheckConstraint("mastery_score BETWEEN 0.0 AND 1.0", name="chk_mastery_range"), default=0.0, nullable=False
    )
    practice_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_practiced_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    needs_revision: Mapped[int] = mapped_column(
        Integer, CheckConstraint("needs_revision IN (0, 1)", name="chk_needs_revision"), default=0, nullable=False
    )
    retention_interval_days: Mapped[int] = mapped_column(
        Integer, default=1, nullable=False
    )
    next_review_due_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    successful_recalls: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_reviewed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)

    __table_args__ = (
        UniqueConstraint("student_id", "topic_id", name="uq_student_topic_progress"),
        Index("idx_progress_student", "student_id"),
        Index("idx_progress_review_due", "student_id", "next_review_due_at"),
    )

    student = relationship("Student", back_populates="learning_progress")
    topic = relationship("Topic", back_populates="progress_records")
