import uuid
from datetime import date, datetime, timezone
from sqlalchemy import CheckConstraint, Date, ForeignKey, ForeignKeyConstraint, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, UTCDateTime

class StudyPlan(Base):
    __tablename__ = "study_plans"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    student_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("students.id", ondelete="CASCADE"), nullable=False
    )
    subject_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("subjects.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(String(150), nullable=False)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    target_exam_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    status: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint("status IN ('active', 'completed', 'paused')", name="chk_plan_status"),
        default="active",
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("id", "student_id", name="uq_study_plan_student"),
        Index("idx_study_plans_student", "student_id"),
    )

    student = relationship("Student", back_populates="study_plans")
    subject = relationship("Subject", back_populates="study_plans")
    milestones = relationship("StudyMilestone", back_populates="plan", cascade="all, delete-orphan")


class StudyMilestone(Base):
    __tablename__ = "study_milestones"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    plan_id: Mapped[str] = mapped_column(String(36), nullable=False)
    student_id: Mapped[str] = mapped_column(String(36), nullable=False)
    topic_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("topics.id", ondelete="CASCADE"), nullable=False
    )
    sequence_order: Mapped[int] = mapped_column(Integer, nullable=False)
    target_completion_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    is_completed: Mapped[int] = mapped_column(
        Integer, CheckConstraint("is_completed IN (0, 1)", name="chk_milestone_completed"), default=0, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["plan_id", "student_id"],
            ["study_plans.id", "study_plans.student_id"],
            ondelete="CASCADE",
            name="fk_milestone_plan_student",
        ),
        Index("idx_milestones_plan", "plan_id", "sequence_order"),
        Index("idx_milestones_student", "student_id"),
    )

    plan = relationship("StudyPlan", back_populates="milestones")
    topic = relationship("Topic", back_populates="milestones")
