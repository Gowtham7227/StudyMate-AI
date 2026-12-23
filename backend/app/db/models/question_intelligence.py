"""
Phase R Models — Curriculum-Grounded Assessment Blueprints & Question Provenance.

Privacy & Safety Design:
- Stores curriculum metadata, cognitive/format classifications, and categorical
  quality outcomes WITHOUT persisting raw student prompts, PII, or copyrighted papers.
- Student-scoped provenance enforces cascades/isolation cleanly via `student_id`.
"""

import uuid
from datetime import datetime, timezone
from typing import Tuple

from sqlalchemy import CheckConstraint, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base, UTCDateTime

VALID_COGNITIVE_LEVELS: Tuple[str, ...] = (
    "remember",
    "understand",
    "apply",
    "analyze",
    "evaluate",
    "create",
)

VALID_QUESTION_FORMATS: Tuple[str, ...] = (
    "mcq",
    "multiple_select",
    "fill_in_blank",
    "true_false",
    "short_answer",
    "long_answer",
    "numerical",
    "mathematical_derivation",
    "diagram_interpretation",
    "graph_table_interpretation",
    "assertion_reasoning",
    "application_scenario",
)

VALID_ORIGIN_TYPES: Tuple[str, ...] = (
    "generated_llm",
    "deterministic_fallback",
    "imported_official",
    "adaptive_follow_up",
)

VALID_VALIDATION_STATUSES: Tuple[str, ...] = (
    "validated",
    "rejected",
    "regenerated",
    "fallback",
)


class AssessmentBlueprint(Base):
    __tablename__ = "assessment_blueprints"

    id: Mapped[str] = mapped_column(
        String(64), primary_key=True, default=lambda: f"abp_{uuid.uuid4().hex[:12]}"
    )
    board_code: Mapped[str] = mapped_column(String(40), nullable=False)
    academic_year: Mapped[str] = mapped_column(String(20), nullable=False)
    grade_num: Mapped[int] = mapped_column(Integer, nullable=False)
    stream_code: Mapped[str | None] = mapped_column(String(30), nullable=True)
    subject_name: Mapped[str] = mapped_column(String(80), nullable=False)
    unit_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    chapter_title: Mapped[str] = mapped_column(String(180), nullable=False)
    topic_title: Mapped[str] = mapped_column(String(180), nullable=False)
    topic_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("topics.id", ondelete="SET NULL"), nullable=True
    )
    document_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("curriculum_documents.id", ondelete="SET NULL"), nullable=True
    )
    curriculum_entry_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("curriculum_entries.id", ondelete="SET NULL"), nullable=True
    )
    source_page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    question_format: Mapped[str] = mapped_column(
        String(40),
        CheckConstraint(
            "question_format IN ('mcq', 'multiple_select', 'fill_in_blank', 'true_false', "
            "'short_answer', 'long_answer', 'numerical', 'mathematical_derivation', "
            "'diagram_interpretation', 'graph_table_interpretation', 'assertion_reasoning', "
            "'application_scenario')",
            name="chk_abp_question_format",
        ),
        default="short_answer",
        nullable=False,
    )
    cognitive_level: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint(
            "cognitive_level IN ('remember', 'understand', 'apply', 'analyze', 'evaluate', 'create')",
            name="chk_abp_cognitive_level",
        ),
        default="understand",
        nullable=False,
    )
    difficulty: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint("difficulty IN ('easy', 'medium', 'challenging')", name="chk_abp_difficulty"),
        default="easy",
        nullable=False,
    )
    learning_outcome: Mapped[str | None] = mapped_column(Text, nullable=True)
    expected_answer_characteristics_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    official_classification_verified: Mapped[int] = mapped_column(
        Integer,
        CheckConstraint("official_classification_verified IN (0, 1)", name="chk_abp_official_class"),
        default=0,
        nullable=False,
    )
    version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        Index("idx_abp_board_grade_subj", "board_code", "grade_num", "subject_name"),
        Index("idx_abp_topic", "topic_id"),
    )


class QuestionProvenanceRecord(Base):
    __tablename__ = "question_provenance_records"

    id: Mapped[str] = mapped_column(
        String(64), primary_key=True, default=lambda: f"qprov_{uuid.uuid4().hex[:12]}"
    )
    question_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("quiz_questions.id", ondelete="SET NULL"), nullable=True
    )
    quiz_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("quizzes.id", ondelete="SET NULL"), nullable=True
    )
    student_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("students.id", ondelete="CASCADE"), nullable=False
    )
    blueprint_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("assessment_blueprints.id", ondelete="SET NULL"), nullable=True
    )
    document_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("curriculum_documents.id", ondelete="SET NULL"), nullable=True
    )
    topic_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("topics.id", ondelete="SET NULL"), nullable=True
    )
    origin_type: Mapped[str] = mapped_column(
        String(30),
        CheckConstraint(
            "origin_type IN ('generated_llm', 'deterministic_fallback', 'imported_official', 'adaptive_follow_up')",
            name="chk_qprov_origin_type",
        ),
        default="generated_llm",
        nullable=False,
    )
    question_format: Mapped[str] = mapped_column(
        String(40),
        CheckConstraint(
            "question_format IN ('mcq', 'multiple_select', 'fill_in_blank', 'true_false', "
            "'short_answer', 'long_answer', 'numerical', 'mathematical_derivation', "
            "'diagram_interpretation', 'graph_table_interpretation', 'assertion_reasoning', "
            "'application_scenario')",
            name="chk_qprov_question_format",
        ),
        default="short_answer",
        nullable=False,
    )
    cognitive_level: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint(
            "cognitive_level IN ('remember', 'understand', 'apply', 'analyze', 'evaluate', 'create')",
            name="chk_qprov_cognitive_level",
        ),
        default="understand",
        nullable=False,
    )
    difficulty: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint("difficulty IN ('easy', 'medium', 'challenging')", name="chk_qprov_difficulty"),
        default="easy",
        nullable=False,
    )
    question_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    validation_status: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint(
            "validation_status IN ('validated', 'rejected', 'regenerated', 'fallback')",
            name="chk_qprov_validation_status",
        ),
        default="validated",
        nullable=False,
    )
    quality_score: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    quality_checks_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    provenance_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    reuse_eligible: Mapped[int] = mapped_column(
        Integer, CheckConstraint("reuse_eligible IN (0, 1)", name="chk_qprov_reuse"), default=1, nullable=False
    )
    times_served: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        Index("idx_qprov_student_topic", "student_id", "topic_id"),
        Index("idx_qprov_hash", "student_id", "question_hash"),
        Index("idx_qprov_question", "question_id"),
    )
