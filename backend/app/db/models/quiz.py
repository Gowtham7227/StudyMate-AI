import uuid
from datetime import datetime, timezone
from sqlalchemy import CheckConstraint, Float, ForeignKey, ForeignKeyConstraint, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, UTCDateTime

class Quiz(Base):
    __tablename__ = "quizzes"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    session_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("conversation_sessions.id", ondelete="SET NULL"), nullable=True
    )
    student_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("students.id", ondelete="CASCADE"), nullable=False
    )
    topic_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("topics.id", ondelete="CASCADE"), nullable=False
    )
    difficulty: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint("difficulty IN ('easy', 'medium', 'challenging')", name="chk_quiz_difficulty"),
        nullable=False,
    )
    score_percentage: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    status: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint("status IN ('in_progress', 'completed', 'abandoned')", name="chk_quiz_status"),
        default="in_progress",
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("id", "student_id", name="uq_quiz_student"),
        Index("idx_quizzes_student", "student_id"),
        Index("idx_quizzes_session", "session_id"),
    )

    student = relationship("Student", back_populates="quizzes")
    topic = relationship("Topic", back_populates="quizzes")
    questions = relationship("QuizQuestion", back_populates="quiz", cascade="all, delete-orphan")
    answers = relationship("StudentAnswer", back_populates="quiz", cascade="all, delete-orphan", overlaps="answers")


class QuizQuestion(Base):
    __tablename__ = "quiz_questions"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    quiz_id: Mapped[str] = mapped_column(String(36), nullable=False)
    student_id: Mapped[str] = mapped_column(String(36), nullable=False)
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    expected_answer: Mapped[str] = mapped_column(Text, nullable=False)
    hint: Mapped[str] = mapped_column(Text, nullable=False)
    difficulty: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint("difficulty IN ('easy', 'medium', 'challenging')", name="chk_question_difficulty"),
        nullable=False,
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["quiz_id", "student_id"],
            ["quizzes.id", "quizzes.student_id"],
            ondelete="CASCADE",
            name="fk_question_quiz_student",
        ),
        UniqueConstraint("id", "quiz_id", "student_id", name="uq_question_quiz_student"),
        Index("idx_questions_quiz", "quiz_id"),
        Index("idx_questions_student", "student_id"),
    )

    quiz = relationship("Quiz", back_populates="questions")
    answers = relationship("StudentAnswer", back_populates="question", cascade="all, delete-orphan", overlaps="answers")


class StudentAnswer(Base):
    __tablename__ = "student_answers"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    quiz_id: Mapped[str] = mapped_column(String(36), nullable=False)
    question_id: Mapped[str] = mapped_column(String(36), nullable=False)
    student_id: Mapped[str] = mapped_column(String(36), nullable=False)
    transcript: Mapped[str] = mapped_column(Text, nullable=False)
    audio_file_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    submitted_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["quiz_id", "student_id"],
            ["quizzes.id", "quizzes.student_id"],
            ondelete="CASCADE",
            name="fk_answer_quiz_student",
        ),
        ForeignKeyConstraint(
            ["question_id", "quiz_id", "student_id"],
            ["quiz_questions.id", "quiz_questions.quiz_id", "quiz_questions.student_id"],
            ondelete="CASCADE",
            name="fk_answer_question_quiz_student",
        ),
        ForeignKeyConstraint(
            ["audio_file_id", "student_id"],
            ["audio_artifacts.id", "audio_artifacts.student_id"],
            ondelete="RESTRICT",
            name="fk_answer_audio_student",
        ),
        UniqueConstraint("id", "student_id", name="uq_answer_student"),
        UniqueConstraint("question_id", "student_id", name="uq_answer_question_student"),
        Index("idx_answers_student", "student_id"),
        Index("idx_answers_quiz", "quiz_id"),
        Index("idx_answers_audio", "audio_file_id"),
    )

    quiz = relationship("Quiz", back_populates="answers", overlaps="answers")
    question = relationship("QuizQuestion", back_populates="answers", overlaps="answers,quiz")
    evaluation = relationship("EvaluationResult", back_populates="answer", uselist=False, cascade="all, delete-orphan")


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    answer_id: Mapped[str] = mapped_column(String(36), unique=True, nullable=False)
    student_id: Mapped[str] = mapped_column(String(36), nullable=False)
    is_correct: Mapped[int] = mapped_column(
        Integer, CheckConstraint("is_correct IN (0, 1)", name="chk_eval_is_correct"), nullable=False
    )
    score: Mapped[float] = mapped_column(Float, nullable=False)
    feedback_text: Mapped[str] = mapped_column(Text, nullable=False)
    misconceptions_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    evaluated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["answer_id", "student_id"],
            ["student_answers.id", "student_answers.student_id"],
            ondelete="CASCADE",
            name="fk_eval_answer_student",
        ),
        Index("idx_evaluations_student", "student_id"),
    )

    answer = relationship("StudentAnswer", back_populates="evaluation")
