import uuid
from datetime import datetime, timezone
from sqlalchemy import CheckConstraint, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, UTCDateTime

class Student(Base):
    __tablename__ = "students"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    nickname: Mapped[str] = mapped_column(String(50), nullable=False)
    education_level: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint("education_level IN ('school', 'intermediate')", name="chk_education_level"),
        nullable=False,
    )
    grade_or_year: Mapped[int] = mapped_column(Integer, nullable=False)
    group_stream: Mapped[str | None] = mapped_column(String(10), nullable=True)
    preferred_language: Mapped[str] = mapped_column(
        String(10),
        CheckConstraint("preferred_language IN ('te-IN', 'en-IN', 'tanglish')", name="chk_preferred_language"),
        default="te-IN",
        nullable=False,
    )
    recovery_code_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    parent_acknowledged: Mapped[int] = mapped_column(
        Integer,
        CheckConstraint("parent_acknowledged IN (0, 1)", name="chk_parent_ack"),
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
        CheckConstraint(
            "(education_level = 'school' AND grade_or_year BETWEEN 1 AND 10 AND group_stream IS NULL) OR "
            "(education_level = 'intermediate' AND grade_or_year IN (1, 2) AND group_stream IS NOT NULL AND group_stream IN ('MPC', 'BiPC'))",
            name="chk_student_education_tier",
        ),
    )

    # Relationships
    refresh_tokens = relationship("RefreshToken", back_populates="student", cascade="all, delete-orphan")
    study_plans = relationship("StudyPlan", back_populates="student", cascade="all, delete-orphan")
    quizzes = relationship("Quiz", back_populates="student", cascade="all, delete-orphan")
    conversation_sessions = relationship("ConversationSession", back_populates="student", cascade="all, delete-orphan")
    audio_artifacts = relationship("AudioArtifact", back_populates="student", cascade="all, delete-orphan")
    learning_progress = relationship("LearningProgress", back_populates="student", cascade="all, delete-orphan")
    misconceptions = relationship("StudentMisconception", back_populates="student", cascade="all, delete-orphan")
    preferences = relationship("LearnerPreference", back_populates="student", uselist=False, cascade="all, delete-orphan")
