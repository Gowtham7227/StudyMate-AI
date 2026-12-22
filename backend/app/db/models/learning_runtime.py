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

VALID_LEARNING_EVENT_TYPES = (
    "quiz_evaluated",
    "misconception_detected",
    "mastery_changed",
    "revision_due",
    "goal_created",
    "goal_confirmed",
    "milestone_completed",
    "activity_abandoned",
)

VALID_LEARNING_TASK_TYPES = (
    "revision_due",
    "resume_quiz",
    "complete_milestone",
    "revisit_weak_concept",
    "practice_misconception",
    "continue_goal",
)

VALID_LEARNING_TASK_STATUSES = (
    "pending",
    "scheduled",
    "active",
    "completed",
    "dismissed",
    "expired",
    "failed",
)


class LearningEvent(Base):
    """
    Student-scoped durable learning event log driving idempotent task scheduling.
    Stores only structured identifiers and non-PII numeric/status metadata.
    """

    __tablename__ = "learning_events"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: f"evt_{uuid.uuid4().hex[:12]}"
    )
    student_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("students.id", ondelete="CASCADE"), nullable=False
    )
    event_type: Mapped[str] = mapped_column(
        String(50),
        CheckConstraint(
            "event_type IN ('quiz_evaluated', 'misconception_detected', 'mastery_changed', "
            "'revision_due', 'goal_created', 'goal_confirmed', 'milestone_completed', 'activity_abandoned')",
            name="chk_learning_event_type",
        ),
        nullable=False,
    )
    topic_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("topics.id", ondelete="SET NULL"), nullable=True
    )
    plan_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("study_plans.id", ondelete="SET NULL"), nullable=True
    )
    idempotency_key: Mapped[str] = mapped_column(String(120), nullable=False)
    payload_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    processed: Mapped[int] = mapped_column(
        Integer,
        CheckConstraint("processed IN (0, 1)", name="chk_learning_event_processed"),
        default=0,
        nullable=False,
    )
    processed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("student_id", "idempotency_key", name="uq_learning_event_student_idem"),
        Index("idx_learning_events_student_proc", "student_id", "processed", "created_at"),
        Index("idx_learning_events_type_time", "event_type", "created_at"),
    )


class LearningTask(Base):
    """
    Persistent, student-scoped autonomous learning task lifecycle table.
    Supports scheduling, snoozing, dismissing, worker leasing/retries,
    expiration cleanup, and verified evidence completion.
    """

    __tablename__ = "learning_tasks"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: f"tsk_{uuid.uuid4().hex[:12]}"
    )
    student_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("students.id", ondelete="CASCADE"), nullable=False
    )
    topic_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("topics.id", ondelete="SET NULL"), nullable=True
    )
    plan_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("study_plans.id", ondelete="SET NULL"), nullable=True
    )
    source_event_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("learning_events.id", ondelete="SET NULL"), nullable=True
    )
    task_type: Mapped[str] = mapped_column(
        String(50),
        CheckConstraint(
            "task_type IN ('revision_due', 'resume_quiz', 'complete_milestone', "
            "'revisit_weak_concept', 'practice_misconception', 'continue_goal')",
            name="chk_learning_task_type",
        ),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint(
            "status IN ('pending', 'scheduled', 'active', 'completed', 'dismissed', 'expired', 'failed')",
            name="chk_learning_task_status",
        ),
        default="pending",
        nullable=False,
    )
    idempotency_key: Mapped[str] = mapped_column(String(120), nullable=False)
    title: Mapped[str] = mapped_column(String(160), nullable=False)
    title_telugu: Mapped[str | None] = mapped_column(String(200), nullable=True)
    reason: Mapped[str] = mapped_column(String(300), nullable=False)
    reason_telugu: Mapped[str | None] = mapped_column(String(350), nullable=True)
    recommended_agent: Mapped[str] = mapped_column(String(50), default="orchestrator", nullable=False)
    priority: Mapped[int] = mapped_column(Integer, default=50, nullable=False)
    requires_consent: Mapped[int] = mapped_column(
        Integer,
        CheckConstraint("requires_consent IN (0, 1)", name="chk_learning_task_consent"),
        default=0,
        nullable=False,
    )
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    scheduled_for: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )
    snoozed_until: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    claimed_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    claim_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    claimed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    last_error: Mapped[str | None] = mapped_column(String(300), nullable=True)
    last_run_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    last_duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    dismissed_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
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
        UniqueConstraint("student_id", "idempotency_key", name="uq_learning_task_student_idem"),
        Index("idx_learning_tasks_student_status", "student_id", "status", "scheduled_for"),
        Index("idx_learning_tasks_due", "status", "scheduled_for"),
        Index("idx_learning_tasks_expires", "expires_at"),
    )
