import uuid
from datetime import datetime, timezone
from sqlalchemy import CheckConstraint, ForeignKey, ForeignKeyConstraint, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, UTCDateTime

class ConversationSession(Base):
    __tablename__ = "conversation_sessions"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    student_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("students.id", ondelete="CASCADE"), nullable=False
    )
    active_subject: Mapped[str] = mapped_column(String(50), nullable=False)
    active_topic: Mapped[str] = mapped_column(String(100), nullable=False)
    active_quiz_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    active_question_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    remediation_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    remediation_topic_id: Mapped[str | None] = mapped_column(String(50), nullable=True)
    is_paused: Mapped[int] = mapped_column(
        Integer, CheckConstraint("is_paused IN (0, 1)", name="chk_session_paused"), default=0, nullable=False
    )
    started_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )
    ended_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)

    __table_args__ = (
        UniqueConstraint("id", "student_id", name="uq_conv_session_student"),
        Index("idx_sessions_student", "student_id"),
    )

    student = relationship("Student", back_populates="conversation_sessions")
    turns = relationship("ConversationTurn", back_populates="session", cascade="all, delete-orphan")


class ConversationTurn(Base):
    __tablename__ = "conversation_turns"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    session_id: Mapped[str] = mapped_column(String(36), nullable=False)
    student_id: Mapped[str] = mapped_column(String(36), nullable=False)
    role: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint("role IN ('student', 'tutor', 'system')", name="chk_turn_role"),
        nullable=False,
    )
    agent_name: Mapped[str] = mapped_column(String(50), nullable=False)
    user_input: Mapped[str] = mapped_column(Text, nullable=False)
    agent_response: Mapped[str] = mapped_column(Text, nullable=False)
    spoken_response: Mapped[str | None] = mapped_column(Text, nullable=True)
    intent: Mapped[str | None] = mapped_column(String(50), nullable=True)
    latency_breakdown_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    token_usage_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "student_id"],
            ["conversation_sessions.id", "conversation_sessions.student_id"],
            ondelete="CASCADE",
            name="fk_turn_session_student",
        ),
        Index("idx_turns_session_time", "session_id", "created_at"),
        Index("idx_turns_student", "student_id"),
    )

    session = relationship("ConversationSession", back_populates="turns")
