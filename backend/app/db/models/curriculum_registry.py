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

VALID_INGESTION_STATUSES = (
    "discovered",
    "downloaded",
    "extracted",
    "parsed",
    "awaiting_verification",
    "verified_official",
    "rejected",
    "superseded",
)

VALID_DOCUMENT_FORMATS = (
    "pdf",
    "text",
    "html",
    "scanned_pdf",
    "unknown",
)

VALID_PASSAGE_CONTENT_TYPES = (
    "concept",
    "definition",
    "formula",
    "worked_example",
    "diagram_table",
    "exercise",
    "learning_outcome",
    "section_text",
)

VALID_PASSAGE_VERIFICATION_STATUSES = (
    "awaiting_verification",
    "verified_official",
    "rejected",
    "superseded",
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


class CurriculumIngestionRecord(Base):
    """
    Phase Q — Auditable Official Document Discovery, Checksum, Parsing & Verification Ledger.
    Separated cleanly from student profile tables so internal diagnostics and validation reports
    are never exposed directly to students.
    """

    __tablename__ = "curriculum_ingestion_records"

    id: Mapped[str] = mapped_column(
        String(64), primary_key=True, default=lambda: f"ing_{uuid.uuid4().hex[:12]}"
    )
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("curriculum_documents.id", ondelete="CASCADE"), nullable=False
    )
    board_code: Mapped[str] = mapped_column(String(40), nullable=False)
    academic_year: Mapped[str] = mapped_column(String(20), nullable=False)
    grade_num: Mapped[int] = mapped_column(Integer, nullable=False)
    stream_code: Mapped[str | None] = mapped_column(String(30), nullable=True)
    subject_name: Mapped[str] = mapped_column(String(80), nullable=False)
    medium: Mapped[str] = mapped_column(String(20), default="en-IN", nullable=False)
    official_url: Mapped[str] = mapped_column(String(300), nullable=False)
    document_title: Mapped[str] = mapped_column(String(220), nullable=False)
    document_format: Mapped[str] = mapped_column(
        String(20),
        CheckConstraint(
            "document_format IN ('pdf', 'text', 'html', 'scanned_pdf', 'unknown')",
            name="chk_cir_doc_format",
        ),
        default="pdf",
        nullable=False,
    )
    checksum_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    ingestion_status: Mapped[str] = mapped_column(
        String(30),
        CheckConstraint(
            "ingestion_status IN ('discovered', 'downloaded', 'extracted', 'parsed', "
            "'awaiting_verification', 'verified_official', 'rejected', 'superseded')",
            name="chk_cir_ingestion_status",
        ),
        default="discovered",
        nullable=False,
    )
    superseded_document_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_official_domain: Mapped[int] = mapped_column(
        Integer,
        CheckConstraint("is_official_domain IN (0, 1)", name="chk_cir_official_domain"),
        default=0,
        nullable=False,
    )
    page_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    extracted_entry_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    extraction_confidence_pct: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    ocr_used: Mapped[int] = mapped_column(
        Integer,
        CheckConstraint("ocr_used IN (0, 1)", name="chk_cir_ocr_used"),
        default=0,
        nullable=False,
    )
    ocr_uncertain: Mapped[int] = mapped_column(
        Integer,
        CheckConstraint("ocr_uncertain IN (0, 1)", name="chk_cir_ocr_uncertain"),
        default=0,
        nullable=False,
    )
    validation_report_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_summary: Mapped[str | None] = mapped_column(String(400), nullable=True)
    retrieved_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    verified_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    verified_by: Mapped[str | None] = mapped_column(String(80), nullable=True)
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
        Index("idx_cir_doc", "document_id"),
        Index("idx_cir_board_status", "board_code", "academic_year", "ingestion_status"),
        Index("idx_cir_checksum", "checksum_sha256"),
    )


class CurriculumVersionDiff(Base):
    """
    Phase Q — Immutable Structural Diff Snapshot Between Two Curriculum Versions.
    """

    __tablename__ = "curriculum_version_diffs"

    id: Mapped[str] = mapped_column(
        String(64), primary_key=True, default=lambda: f"cdiff_{uuid.uuid4().hex[:12]}"
    )
    board_code: Mapped[str] = mapped_column(String(40), nullable=False)
    from_academic_year: Mapped[str] = mapped_column(String(20), nullable=False)
    to_academic_year: Mapped[str] = mapped_column(String(20), nullable=False)
    grade_num: Mapped[int] = mapped_column(Integer, nullable=False)
    stream_code: Mapped[str | None] = mapped_column(String(30), nullable=True)
    subject_name: Mapped[str] = mapped_column(String(80), nullable=False)
    from_document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("curriculum_documents.id", ondelete="CASCADE"), nullable=False
    )
    to_document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("curriculum_documents.id", ondelete="CASCADE"), nullable=False
    )
    diff_summary_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        Index("idx_cdiff_board_years", "board_code", "from_academic_year", "to_academic_year"),
    )


class TextbookPassage(Base):
    """
    Phase AA — Structured Official Textbook Passage & Retrieval Unit.

    Stores extracted textbook concepts, definitions, formulas, worked examples,
    diagram/table descriptions, exercises, and learning outcomes with strict
    state/board/class/subject provenance, SHA-256 checksum, exact page_number,
    extraction confidence, and governance verification_status.
    Unverified, rejected, or superseded passages are never served to students.
    """

    __tablename__ = "textbook_passages"

    id: Mapped[str] = mapped_column(
        String(64), primary_key=True, default=lambda: f"tbp_{uuid.uuid4().hex[:12]}"
    )
    document_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("curriculum_documents.id", ondelete="CASCADE"), nullable=False
    )
    entry_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("curriculum_entries.id", ondelete="SET NULL"), nullable=True
    )
    state_code: Mapped[str] = mapped_column(String(40), nullable=False)
    board_code: Mapped[str] = mapped_column(String(40), nullable=False)
    academic_year: Mapped[str] = mapped_column(String(20), nullable=False)
    grade_num: Mapped[int] = mapped_column(Integer, nullable=False)
    stream_code: Mapped[str | None] = mapped_column(String(30), nullable=True)
    subject_name: Mapped[str] = mapped_column(String(80), nullable=False)
    medium: Mapped[str] = mapped_column(String(20), default="en-IN", nullable=False)
    chapter_number: Mapped[int] = mapped_column(Integer, nullable=False)
    chapter_title: Mapped[str] = mapped_column(String(220), nullable=False)
    chapter_title_telugu: Mapped[str | None] = mapped_column(String(220), nullable=True)
    section_heading: Mapped[str | None] = mapped_column(String(220), nullable=True)
    content_type: Mapped[str] = mapped_column(
        String(40),
        CheckConstraint(
            "content_type IN ('concept', 'definition', 'formula', 'worked_example', "
            "'diagram_table', 'exercise', 'learning_outcome', 'section_text')",
            name="chk_tbp_content_type",
        ),
        default="section_text",
        nullable=False,
    )
    passage_text: Mapped[str] = mapped_column(Text, nullable=False)
    keywords_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    extraction_confidence_pct: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    verification_status: Mapped[str] = mapped_column(
        String(40),
        CheckConstraint(
            "verification_status IN ('awaiting_verification', 'verified_official', 'rejected', 'superseded')",
            name="chk_tbp_verification_status",
        ),
        default="awaiting_verification",
        nullable=False,
    )
    source_checksum_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    __table_args__ = (
        Index("idx_tbp_scope", "state_code", "board_code", "grade_num", "verification_status"),
        Index("idx_tbp_doc", "document_id"),
        Index("idx_tbp_subject_chap", "board_code", "subject_name", "chapter_number"),
    )
