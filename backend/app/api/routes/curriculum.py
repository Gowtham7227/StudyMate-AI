import base64
import hmac
import json
import os
from typing import Any, Dict, List, Literal, Optional
from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.curriculum_registry import (
    CurriculumEntry,
    CurriculumIngestionRecord,
    CurriculumVersionDiff,
)
from backend.app.db.models.student import Student
from backend.app.services.curriculum_ingestion_service import (
    CurriculumIngestionOrchestrator,
    CurriculumVersionDiffService,
    OfficialSourceDiscovery,
)
from backend.app.services.curriculum_intelligence_service import (
    CURRENT_ACADEMIC_YEAR,
    get_board_catalog,
    get_student_curriculum_profile,
    list_curriculum_documents,
    upsert_student_curriculum_profile,
)
from backend.app.services.curriculum_service import CurriculumService
from backend.app.api.security import get_db, get_current_student

router = APIRouter(prefix="/curriculum", tags=["Curriculum"])


def _safe_json_loads(raw: Optional[str], fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return fallback


def require_curriculum_admin(
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
    current_student: Student = Depends(get_current_student),
) -> Student:
    """
    Fail-closed authorization gate for admin curriculum ingestion & verification endpoints.
    Ordinary students without an explicit matching CURRICULUM_ADMIN_KEY receive 403.
    """
    expected = (os.getenv("CURRICULUM_ADMIN_KEY") or "").strip()
    provided = (x_admin_key or "").strip()
    if not expected or not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin authorization required for curriculum ingestion operations.",
        )
    return current_student


class StudentCurriculumProfileUpdateRequest(BaseModel):
    board_code: str = Field(..., min_length=2, max_length=40)
    state_code: Optional[str] = Field(default=None, max_length=40)
    academic_year: Optional[str] = Field(default=None, max_length=20)
    class_or_year: int = Field(..., ge=0, le=12)
    stream_code: Optional[str] = Field(default=None, max_length=30)
    subjects: Optional[List[str]] = None
    medium: Optional[str] = Field(default=None, max_length=20)
    confirm_change: bool = False


@router.get("/boards")
async def get_supported_boards() -> Dict[str, Any]:
    """Return versioned supported Indian curriculum boards, pathways, streams, and official portal URLs."""
    return get_board_catalog()


@router.get("/documents")
async def get_curriculum_documents(
    board_code: Optional[str] = None,
    academic_year: Optional[str] = None,
    include_superseded: bool = False,
    _current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """List official-source-first curriculum documents cleanly labeled as current/superseded and verified/pending."""
    docs = await list_curriculum_documents(
        db,
        board_code=board_code,
        academic_year=academic_year,
        include_superseded=include_superseded,
    )
    await db.commit()
    return {"total": len(docs), "documents": docs}


@router.get("/profile")
async def get_my_curriculum_profile(
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Return the authenticated student's active multi-board curriculum selection (strictly student-scoped)."""
    try:
        return await get_student_curriculum_profile(db, student_id=current_student.id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.put("/profile")
async def update_my_curriculum_profile(
    req: StudentCurriculumProfileUpdateRequest,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Save or update the authenticated student's board, academic year, class/year, pathway,
    stream, subjects, and medium without mutating historical learning progress.
    """
    try:
        res = await upsert_student_curriculum_profile(
            db,
            student_id=current_student.id,
            board_code=req.board_code,
            state_code=req.state_code,
            academic_year=req.academic_year,
            class_or_year=req.class_or_year,
            stream_code=req.stream_code,
            subjects=req.subjects,
            medium=req.medium,
            confirm_change=bool(req.confirm_change),
        )
        if res.get("updated"):
            await db.commit()
        return res
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))


@router.get("/manifest")
async def get_official_textbook_manifest(
    state_code: Optional[str] = None,
    board_code: Optional[str] = None,
    class_or_year: Optional[int] = None,
    downloadable_only: bool = False,
    _current_student: Student = Depends(get_current_student),
) -> Dict[str, Any]:
    """Return observed official AP/TS textbook discovery metadata without inventing links."""
    from backend.app.services.textbook_knowledge_service import OfficialTextbookCatalog

    try:
        items = OfficialTextbookCatalog.list_manifest(
            state_code=state_code,
            board_code=board_code,
            class_or_year=class_or_year,
            downloadable_only=downloadable_only,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    return {"total": len(items), "items": items}


@router.get("/passages/search")
async def search_verified_textbook_passages(
    q: str,
    subject: Optional[str] = None,
    chapter_number: Optional[int] = None,
    top_k: int = 3,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Search strictly verified official textbook passages scoped exclusively to the
    authenticated student's configured state, board, class/year, and stream.
    Unverified, rejected, superseded, and cross-state passages are never returned.
    """
    from backend.app.services.textbook_knowledge_service import (
        TextbookRetrievalService,
        board_to_state_code,
    )

    profile = await get_student_curriculum_profile(db, student_id=current_student.id)
    b_code = profile["board_code"]
    passages = await TextbookRetrievalService.retrieve_passages(
        db,
        query=q,
        board_code=b_code,
        state_code=profile.get("state_code") or board_to_state_code(b_code),
        grade_num=profile["class_or_year"],
        stream_code=profile.get("stream_code"),
        subject_name=subject,
        chapter_number=chapter_number,
        medium=profile.get("medium"),
        top_k=max(1, min(top_k, 8)),
        verified_only=True,
    )
    return {
        "student_id": current_student.id,
        "state_code": profile.get("state_code") or board_to_state_code(b_code),
        "board_code": b_code,
        "class_or_year": profile["class_or_year"],
        "total": len(passages),
        "passages": passages,
    }

@router.get("/my-curriculum")
async def get_my_curriculum(
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
):
    """
    Fetch verified curriculum topics, textbook editions, and provenance
    tailored strictly to the authenticated student's grade and stream.
    """
    try:
        data = await CurriculumService.get_curriculum_for_student(db, current_student.id)
        return data
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/subjects")
async def get_my_subjects(
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
):
    """
    Fetch list of enrolled subjects with topic counts for the authenticated student.
    Enforces student grade and stream isolation.
    """
    try:
        curriculum_data = await CurriculumService.get_curriculum_for_student(db, current_student.id)
        subjects = [
            {
                "subject_id": subj["subject_id"],
                "subject_name": subj["subject_name"],
                "topic_count": len(subj.get("topics", [])),
                "source_board": subj.get("source_board"),
                "textbook_edition": subj.get("textbook_edition"),
                "document_reference": subj.get("document_reference"),
            }
            for subj in curriculum_data.get("curriculum", [])
        ]
        return {
            "student_id": current_student.id,
            "grade_or_year": current_student.grade_or_year,
            "education_level": current_student.education_level,
            "group_stream": current_student.group_stream,
            "total_subjects": len(subjects),
            "subjects": subjects,
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/subjects/{subject_id}/topics")
async def get_subject_topics(
    subject_id: str,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
):
    """
    Fetch topics for a specific subject within the student's enrolled grade/stream.
    Rejects out-of-syllabus subject access attempts.
    """
    try:
        curriculum_data = await CurriculumService.get_curriculum_for_student(db, current_student.id)
        matched_subj = next(
            (s for s in curriculum_data.get("curriculum", []) if s["subject_id"] == subject_id),
            None,
        )
        if not matched_subj:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: Subject does not belong to the student's enrolled grade/stream syllabus.",
            )
        return {
            "student_id": current_student.id,
            "subject_id": matched_subj["subject_id"],
            "subject_name": matched_subj["subject_name"],
            "total_topics": len(matched_subj.get("topics", [])),
            "topics": matched_subj.get("topics", []),
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/topics/{topic_id}")
async def get_topic_details(
    topic_id: str,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
):
    """
    Fetch details for a specific topic with strict student tier alignment verification.
    Rejects out-of-syllabus access attempts.
    """
    is_aligned = await CurriculumService.validate_topic_alignment(
        db, current_student.id, topic_id
    )
    if not is_aligned:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: Topic does not belong to the student's enrolled grade/stream syllabus.",
        )

    topic = await CurriculumService.get_topic_by_id(db, topic_id)
    if not topic:
        raise HTTPException(status_code=404, detail="Topic not found.")

    return {
        "id": topic.id,
        "subject_name": topic.subject.name if topic.subject else None,
        "grade_or_year": topic.grade_or_year,
        "chapter_number": topic.chapter_number,
        "chapter_title": topic.chapter_title,
        "chapter_title_telugu": getattr(topic, "chapter_title_telugu", None),
        "section_name": topic.section_name,
        "learning_objectives": topic.learning_objectives_json,
        "verified_formulas": topic.verified_formulas_json,
        "concept_summary": getattr(topic, "concept_summary_json", None),
        "source_board": topic.source.board_or_state if topic.source else None,
        "textbook_edition": topic.source.textbook_edition if topic.source else None,
        "document_ref": topic.source.document_ref if topic.source else None,
    }


# ---------------------------------------------------------------------------
# Phase Q — Student-Safe Coverage, Verified Chapters & Version Diff APIs
# ---------------------------------------------------------------------------


@router.get("/coverage")
async def get_curriculum_coverage(
    board_code: Optional[str] = None,
    academic_year: Optional[str] = None,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
):
    """Student-safe summary of verified vs pending curriculum coverage by board."""
    summary = await CurriculumIngestionOrchestrator.get_coverage_summary(
        db, board_code=board_code, academic_year=academic_year
    )
    return {"student_id": current_student.id, **summary}


@router.get("/verified-chapters")
async def get_verified_chapters(
    board_code: Optional[str] = None,
    class_or_year: Optional[int] = None,
    subject_name: Optional[str] = None,
    stream_code: Optional[str] = None,
    include_pending: bool = False,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
):
    """
    Return student-safe curriculum chapters with explicit verification_status and source_page.
    By default returns verified_official chapters only; when include_pending=True, pending
    chapters are explicitly marked so neither UI nor tutor mistakes them for verified syllabi.
    """
    allowed_statuses = (
        ["verified_official", "pending_verification"]
        if include_pending
        else ["verified_official"]
    )
    stmt = select(CurriculumEntry).where(
        CurriculumEntry.verification_status.in_(allowed_statuses)
    )
    if board_code:
        stmt = stmt.where(CurriculumEntry.board_code == board_code)
    if class_or_year is not None:
        stmt = stmt.where(CurriculumEntry.grade_num == class_or_year)
    if subject_name:
        stmt = stmt.where(CurriculumEntry.subject_name == subject_name)
    if stream_code:
        stmt = stmt.where(CurriculumEntry.stream_code == stream_code)

    rows = (
        await db.execute(
            stmt.order_by(
                CurriculumEntry.board_code,
                CurriculumEntry.grade_num,
                CurriculumEntry.subject_name,
                CurriculumEntry.chapter_number,
            ).limit(200)
        )
    ).scalars().all()

    chapters = []
    for row in rows:
        meta = _safe_json_loads(row.metadata_json, {})
        outcomes = _safe_json_loads(row.learning_outcomes_json, [])
        chapters.append(
            {
                "id": row.id,
                "board_code": row.board_code,
                "academic_year": row.academic_year,
                "grade_num": row.grade_num,
                "pathway": row.pathway,
                "stream_code": row.stream_code,
                "subject_name": row.subject_name,
                "medium": row.medium,
                "unit_name": row.unit_name,
                "chapter_number": row.chapter_number,
                "chapter_title": row.chapter_title,
                "chapter_title_telugu": row.chapter_title_telugu,
                "topic_title": row.topic_title,
                "verification_status": row.verification_status,
                "source_page": meta.get("source_page") if isinstance(meta, dict) else None,
                "learning_outcomes": outcomes if isinstance(outcomes, list) else [],
            }
        )

    return {
        "student_id": current_student.id,
        "include_pending": include_pending,
        "total_chapters": len(chapters),
        "chapters": chapters,
    }


@router.get("/diff")
async def get_curriculum_version_diffs(
    board_code: Optional[str] = None,
    grade_num: Optional[int] = None,
    subject_name: Optional[str] = None,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
):
    """Return student-safe structural syllabus diff summaries across academic years."""
    stmt = select(CurriculumVersionDiff)
    if board_code:
        stmt = stmt.where(CurriculumVersionDiff.board_code == board_code)
    if grade_num is not None:
        stmt = stmt.where(CurriculumVersionDiff.grade_num == grade_num)
    if subject_name:
        stmt = stmt.where(CurriculumVersionDiff.subject_name == subject_name)

    rows = (
        await db.execute(stmt.order_by(desc(CurriculumVersionDiff.created_at)).limit(50))
    ).scalars().all()

    diffs = []
    for row in rows:
        diffs.append(
            {
                "id": row.id,
                "board_code": row.board_code,
                "from_academic_year": row.from_academic_year,
                "to_academic_year": row.to_academic_year,
                "grade_num": row.grade_num,
                "stream_code": row.stream_code,
                "subject_name": row.subject_name,
                "summary": _safe_json_loads(row.diff_summary_json, {}),
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
        )

    return {"student_id": current_student.id, "total_diffs": len(diffs), "diffs": diffs}


# ---------------------------------------------------------------------------
# Phase Q — Admin-Only Official Ingestion, Discovery, Verification & Diff
# ---------------------------------------------------------------------------


class AdminIngestRequest(BaseModel):
    board_code: str = Field(..., min_length=2, max_length=40)
    academic_year: str = Field(default=CURRENT_ACADEMIC_YEAR, max_length=20)
    class_or_year: int = Field(..., ge=0, le=12)
    subject_name: str = Field(..., min_length=1, max_length=80)
    document_title: str = Field(..., min_length=2, max_length=220)
    source_url: str = Field(..., min_length=8, max_length=300)
    stream_code: Optional[str] = Field(default=None, max_length=30)
    medium: str = Field(default="en-IN", max_length=20)
    publication_date: Optional[str] = Field(default=None, max_length=40)
    raw_text: Optional[str] = None
    raw_base64: Optional[str] = None
    content_type: Optional[str] = Field(default=None, max_length=80)


class AdminVerifyRequest(BaseModel):
    action: Literal["verify", "reject"]
    reviewer: str = Field(default="admin_reviewer", min_length=2, max_length=80)
    force_override_warnings: bool = False
    reason: Optional[str] = Field(default=None, max_length=300)


class AdminDiffRequest(BaseModel):
    from_document_id: str = Field(..., min_length=4, max_length=64)
    to_document_id: str = Field(..., min_length=4, max_length=64)


@router.get("/admin/discovery")
async def admin_discover_official_sources(
    board_code: Optional[str] = None,
    academic_year: str = CURRENT_ACADEMIC_YEAR,
    _admin: Student = Depends(require_curriculum_admin),
):
    """Discover registered official board portal catalog entries (admin only)."""
    items = OfficialSourceDiscovery.discover_portal_catalog(
        board_code=board_code, academic_year=academic_year
    )
    return {
        "total": len(items),
        "sources": [
            {
                "board_code": item.board_code,
                "board_name": item.board_name,
                "jurisdiction": item.jurisdiction,
                "academic_year": item.academic_year,
                "class_or_year": item.class_or_year,
                "class_or_year_label": item.class_or_year_label,
                "pathway": item.pathway,
                "stream_code": item.stream_code,
                "subject_name": item.subject_name,
                "medium": item.medium,
                "document_title": item.document_title,
                "official_url": item.official_url,
                "publication_date": item.publication_date,
                "is_official_domain": item.is_official_domain,
            }
            for item in items
        ],
    }


@router.get("/admin/ingestion-status")
async def admin_ingestion_status(
    board_code: Optional[str] = None,
    academic_year: Optional[str] = None,
    ingestion_status: Optional[str] = None,
    _admin: Student = Depends(require_curriculum_admin),
    db: AsyncSession = Depends(get_db),
):
    """List auditable document ingestion records and validation reports (admin only)."""
    stmt = select(CurriculumIngestionRecord)
    if board_code:
        stmt = stmt.where(CurriculumIngestionRecord.board_code == board_code)
    if academic_year:
        stmt = stmt.where(CurriculumIngestionRecord.academic_year == academic_year)
    if ingestion_status:
        stmt = stmt.where(CurriculumIngestionRecord.ingestion_status == ingestion_status)

    rows = (
        await db.execute(stmt.order_by(desc(CurriculumIngestionRecord.created_at)).limit(100))
    ).scalars().all()

    return {
        "total": len(rows),
        "records": [
            {
                "id": r.id,
                "document_id": r.document_id,
                "board_code": r.board_code,
                "academic_year": r.academic_year,
                "grade_num": r.grade_num,
                "stream_code": r.stream_code,
                "subject_name": r.subject_name,
                "medium": r.medium,
                "official_url": r.official_url,
                "document_title": r.document_title,
                "document_format": r.document_format,
                "checksum_sha256": r.checksum_sha256,
                "ingestion_status": r.ingestion_status,
                "superseded_document_id": r.superseded_document_id,
                "is_official_domain": bool(r.is_official_domain),
                "page_count": r.page_count,
                "extracted_entry_count": r.extracted_entry_count,
                "extraction_confidence_pct": r.extraction_confidence_pct,
                "ocr_used": bool(r.ocr_used),
                "ocr_uncertain": bool(r.ocr_uncertain),
                "error_summary": r.error_summary,
                "validation_report": _safe_json_loads(r.validation_report_json, {}),
                "retrieved_at": r.retrieved_at.isoformat() if r.retrieved_at else None,
                "verified_at": r.verified_at.isoformat() if r.verified_at else None,
                "verified_by": r.verified_by,
            }
            for r in rows
        ],
    }


@router.post("/admin/ingest")
async def admin_ingest_curriculum_document(
    payload: AdminIngestRequest,
    _admin: Student = Depends(require_curriculum_admin),
    db: AsyncSession = Depends(get_db),
):
    """Ingest, validate, and stage an official curriculum document for verification (admin only)."""
    raw_bytes: Optional[bytes] = None
    if payload.raw_base64 is not None:
        try:
            raw_bytes = base64.b64decode(payload.raw_base64.encode("ascii"), validate=True)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid base64 document payload.",
            ) from exc
    elif payload.raw_text is not None:
        raw_bytes = payload.raw_text.encode("utf-8")

    try:
        result = await CurriculumIngestionOrchestrator.ingest_document(
            db,
            board_code=payload.board_code,
            academic_year=payload.academic_year,
            class_or_year=payload.class_or_year,
            subject_name=payload.subject_name,
            document_title=payload.document_title,
            source_url=payload.source_url,
            stream_code=payload.stream_code,
            medium=payload.medium,
            publication_date=payload.publication_date,
            raw_bytes=raw_bytes,
            content_type=payload.content_type,
        )
        await db.commit()
        return result
    except ValueError as exc:
        await db.rollback()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/admin/documents/{document_id}/verify")
async def admin_verify_curriculum_document(
    document_id: str,
    payload: AdminVerifyRequest,
    _admin: Student = Depends(require_curriculum_admin),
    db: AsyncSession = Depends(get_db),
):
    """Explicitly promote an awaiting_verification document to verified_official or reject it (admin only)."""
    try:
        result = await CurriculumIngestionOrchestrator.verify_and_promote_document(
            db,
            document_id=document_id,
            action=payload.action,
            reviewer=payload.reviewer,
            force_override_warnings=payload.force_override_warnings,
            reason=payload.reason,
        )
        await db.commit()
        return result
    except ValueError as exc:
        await db.rollback()
        msg = str(exc)
        code = status.HTTP_404_NOT_FOUND if "not found" in msg.lower() else status.HTTP_400_BAD_REQUEST
        raise HTTPException(status_code=code, detail=msg) from exc


@router.post("/admin/diff")
async def admin_compute_curriculum_diff(
    payload: AdminDiffRequest,
    _admin: Student = Depends(require_curriculum_admin),
    db: AsyncSession = Depends(get_db),
):
    """Compute and store an immutable structural diff between two curriculum document versions (admin only)."""
    try:
        result = await CurriculumVersionDiffService.compute_and_store_diff(
            db,
            from_document_id=payload.from_document_id,
            to_document_id=payload.to_document_id,
        )
        await db.commit()
        return result
    except ValueError as exc:
        await db.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Phase R — Student-Safe Assessment Blueprints & Provenance Audit Summary
# ---------------------------------------------------------------------------


@router.get("/blueprints")
async def get_student_assessment_blueprints(
    topic_query: Optional[str] = None,
    question_format: str = "short_answer",
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
):
    """
    Return a curriculum-grounded assessment blueprint and strictly student-scoped
    provenance summary without leaking raw prompts or unconfirmed exam weightage.
    """
    from backend.app.db.models.question_intelligence import QuestionProvenanceRecord
    from backend.app.services.curriculum_intelligence_service import (
        resolve_board_aware_curriculum_context,
    )
    from backend.app.services.question_intelligence_service import AssessmentBlueprintBuilder

    bc = await resolve_board_aware_curriculum_context(
        db,
        query=topic_query or "Mathematics",
        student_id=current_student.id,
        student_context={
            "grade_or_year": current_student.grade_or_year,
            "education_level": current_student.education_level,
            "group_stream": current_student.group_stream,
            "preferred_language": current_student.preferred_language,
        },
    )
    bp = AssessmentBlueprintBuilder.build_blueprint(
        board_curriculum_context=bc,
        student_context={
            "grade_or_year": current_student.grade_or_year,
            "education_level": current_student.education_level,
            "group_stream": current_student.group_stream,
        },
        question_format=question_format,
    )
    prov_rows = (
        await db.execute(
            select(QuestionProvenanceRecord)
            .where(QuestionProvenanceRecord.student_id == current_student.id)
            .order_by(desc(QuestionProvenanceRecord.created_at))
            .limit(20)
        )
    ).scalars().all()
    recent_prov = [
        {
            "id": p.id,
            "topic_id": p.topic_id,
            "origin_type": p.origin_type,
            "question_format": p.question_format,
            "cognitive_level": p.cognitive_level,
            "difficulty": p.difficulty,
            "validation_status": p.validation_status,
            "quality_score": p.quality_score,
            "provenance_version": p.provenance_version,
            "reuse_eligible": bool(p.reuse_eligible),
        }
        for p in prov_rows
    ]
    return {
        "student_id": current_student.id,
        "blueprint": bp,
        "recent_provenance": recent_prov,
    }
