from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.student import Student
from backend.app.services.curriculum_intelligence_service import (
    get_board_catalog,
    get_student_curriculum_profile,
    list_curriculum_documents,
    upsert_student_curriculum_profile,
)
from backend.app.services.curriculum_service import CurriculumService
from backend.app.api.security import get_db, get_current_student

router = APIRouter(prefix="/curriculum", tags=["Curriculum"])


class StudentCurriculumProfileUpdateRequest(BaseModel):
    board_code: str = Field(..., min_length=2, max_length=40)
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
