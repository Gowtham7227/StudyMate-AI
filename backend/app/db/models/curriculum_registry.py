"""
Phase P — Multi-Board Versioned Curriculum Intelligence ORM Models.

Provides:
1. `CurriculumDocument`: Official-source-first curriculum document registry tracking board,
   jurisdiction, pathway, academic year, class/year, stream, subject, medium, official portal
   URL, publication metadata, verification status, version, and current/superseded lifecycle.
2. `CurriculumEntry`: Normalized curriculum hierarchy
   (Board -> Academic Year -> Class/Year -> Stream -> Subject -> Unit -> Chapter -> Topic -> Learning Outcomes)
   linking cleanly to verified `topics` rows without duplicating or fabricating syllabi.
3. `StudentCurriculumProfile`: Student-scoped selected board, academic year, class/year,
   pathway, stream, subjects, and medium with non-destructive change-confirmation audit trail.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base, UTCDateTime

VALID_VERIFICATION_STATUSES = (
    "verified_official",
    "pending_verification",
    "third_party_discovery_unverified",
)

VALID_LIFECYCLE_STATUSES = (
    "current",
    "superseded",
    "awaiting_verification",
)


class CurriculumDocument(Base):
    __tablename__ = "curriculum_documents"

    id: Mapped[str] = mapped_column(
        String(64), primary_key=True, default=lambda: f"cdoc_{uuid.uuid4().hex[:12]}"
    )
    board_code: Mapped[str] = mapped_column(String(40), nullable=False)
    board_name: Mapped[str] = mapped_column(String(120), nullable=False)
    jurisdiction: Mapped[str] = mapped_column(String(80), nullable=False)
    pathway: Mapped[str] = mapped_column(String(50), nullable=False)
    academic_year: Mapped[str] = mapped_column(String(20), nullable=False)
    class_or_year_label: Mapped[str] = mapped_column(String(50), nullable=False)
    grade_num: Mapped[int] = mapped_column(Integer, nullable=False)
    stream_code: Mapped[str | None] = mapped_column(String(30), nullable=True)
    subject_name: Mapped[str] = mapped_column(String(80), nullable=False)
    medium: Mapped[str] = mapped_column(String(20), default="en-IN", nullable=False)
    document_title: Mapped[str] = mapped_column(String(220), nullable=False)
    official_url: Mapped[str] = mapped_column(String(300), nullable=False)
    publication_date: Mapped[str | None] = mapped_column(String(40), nullable=True)
    verification_status: Mapped[str] = mapped_column(
        String(40),
        CheckConstraint(
            "verification_status IN ('verified_official', 'pending_verification', 'third_party_discovery_unverified')",
            name="chk_cdoc_verification_status",
        ),
        default="pending_verification",
        nullable=False,
    )
    lifecycle_status: Mapped[str] = mapped_column(
        String(30),
        CheckConstraint(
            "lifecycle_status IN ('current', 'superseded', 'awaiting_verification')",
            name="chk_cdoc_lifecycle_status",
        ),
        default="awaiting_verification",
        nullable=False,
    )
    version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    legacy_source_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("curriculum_sources.id", ondelete="SET NULL"), nullable=True
    )
    ingested_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        Index("idx_cdoc_board_year_status", "board_code", "academic_year", "lifecycle_status"),
        Index("idx_cdoc_board_grade_stream", "board_code", "grade_num", "stream_code"),
    )


class CurriculumEntry(Base):
    __tablename__ = "curriculum_entries"

    id: Mapped[str] = mapped_column(
        String(64), primary_key=True, default=lambda: f"cent_{uuid.uuid4().hex[:12]}"
    )
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("curriculum_documents.id", ondelete="CASCADE"), nullable=False
    )
    board_code: Mapped[str] = mapped_column(String(40), nullable=False)
    academic_year: Mapped[str] = mapped_column(String(20), nullable=False)
    grade_num: Mapped[int] = mapped_column(Integer, nullable=False)
    pathway: Mapped[str] = mapped_column(String(50), nullable=False)
    stream_code: Mapped[str | None] = mapped_column(String(30), nullable=True)
    subject_name: Mapped[str] = mapped_column(String(80), nullable=False)
    subject_aliases_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    medium: Mapped[str] = mapped_column(String(20), default="en-IN", nullable=False)
    unit_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    chapter_number: Mapped[int] = mapped_column(Integer, nullable=False)
    chapter_title: Mapped[str] = mapped_column(String(180), nullable=False)
    chapter_title_telugu: Mapped[str | None] = mapped_column(String(180), nullable=True)
    topic_title: Mapped[str] = mapped_column(String(180), nullable=False)
    topic_aliases_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    learning_outcomes_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    verified_formulas_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    verification_status: Mapped[str] = mapped_column(
        String(40),
        CheckConstraint(
            "verification_status IN ('verified_official', 'pending_verification', 'third_party_discovery_unverified')",
            name="chk_cent_verification_status",
        ),
        default="pending_verification",
        nullable=False,
    )
    legacy_topic_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("topics.id", ondelete="SET NULL"), nullable=True
    )
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    __table_args__ = (
        Index("idx_cent_board_grade_subj", "board_code", "grade_num", "subject_name"),
        Index("idx_cent_doc", "document_id"),
        Index("idx_cent_legacy_topic", "legacy_topic_id"),
    )


class StudentCurriculumProfile(Base):
    __tablename__ = "student_curriculum_profiles"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: f"scp_{uuid.uuid4().hex[:12]}"
    )
    student_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("students.id", ondelete="CASCADE"), nullable=False
    )
    board_code: Mapped[str] = mapped_column(String(40), nullable=False)
    academic_year: Mapped[str] = mapped_column(String(20), nullable=False)
    class_or_year: Mapped[int] = mapped_column(Integer, nullable=False)
    class_label: Mapped[str] = mapped_column(String(50), nullable=False)
    pathway: Mapped[str] = mapped_column(String(50), nullable=False)
    stream_code: Mapped[str | None] = mapped_column(String(30), nullable=True)
    selected_subjects_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    medium: Mapped[str] = mapped_column(String(20), default="en-IN", nullable=False)
    previous_profile_json: Mapped[str | None] = mapped_column(Text, nullable=True)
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
        UniqueConstraint("student_id", name="uq_scp_student_id"),
        Index("idx_scp_board_class", "board_code", "class_or_year"),
    )
