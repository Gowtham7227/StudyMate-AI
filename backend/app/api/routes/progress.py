import json
from datetime import datetime
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.db.models.curriculum import Topic, Subject, TopicStreamMapping
from backend.app.db.models.student import Student
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import Quiz, QuizQuestion, StudentAnswer, EvaluationResult
from backend.app.services.curriculum_service import CurriculumService
from backend.app.services.knowledge_profile_service import KnowledgeProfileService
from backend.app.services.learner_memory_service import LearnerMemoryService
from backend.app.api.security import get_db, get_current_student

router = APIRouter(prefix="/progress", tags=["Progress"])


@router.get("/summary")
async def get_progress_summary(
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Fetch comprehensive learning progress summary for the authenticated student.
    Aggregates overall mastery, practice counts, revision flags, subject-level breakdowns,
    and identifies weak topics and recent activity.
    """
    # 1. Fetch student's verified curriculum tree (enrolled grade/stream)
    try:
        curriculum_data = await CurriculumService.get_curriculum_for_student(
            session=session, student_id=current_student.id
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    curriculum_tree = curriculum_data.get("curriculum", [])

    # Map all syllabus topic IDs and subject info
    syllabus_topic_ids = set()
    topic_to_subject: Dict[str, Dict[str, str]] = {}
    subject_topics: Dict[str, List[Dict[str, Any]]] = {}

    for subj in curriculum_tree:
        s_id = subj["subject_id"]
        s_name = subj["subject_name"]
        subject_topics[s_id] = subj.get("topics", [])
        for t in subj.get("topics", []):
            t_id = t["topic_id"]
            syllabus_topic_ids.add(t_id)
            topic_to_subject[t_id] = {
                "subject_id": s_id,
                "subject_name": s_name,
                "chapter_title": t.get("chapter_title", ""),
                "chapter_title_telugu": t.get("chapter_title_telugu"),
                "chapter_number": t.get("chapter_number", 0),
            }

    total_curriculum_topics = len(syllabus_topic_ids)

    # 2. Query all LearningProgress records for this student
    stmt = (
        select(LearningProgress)
        .options(selectinload(LearningProgress.topic))
        .where(LearningProgress.student_id == current_student.id)
    )
    res = await session.execute(stmt)
    progress_records: List[LearningProgress] = list(res.scalars().all())

    # Filter to topics belonging to current syllabus (enforces isolation/relevance)
    progress_map: Dict[str, LearningProgress] = {
        p.topic_id: p for p in progress_records if p.topic_id in syllabus_topic_ids
    }

    # 3. Calculate aggregate metrics
    topics_attempted = sum(1 for p in progress_map.values() if p.practice_count > 0)
    topics_mastered = sum(1 for p in progress_map.values() if p.mastery_score >= 0.8)
    topics_needing_revision = sum(1 for p in progress_map.values() if (p.needs_revision == 1 or p.mastery_score < 0.6) and p.practice_count > 0)
    total_practice_count = sum(p.practice_count for p in progress_map.values())

    # Overall mastery is average of attempted topics (or 0.0 if none attempted)
    if topics_attempted > 0:
        overall_mastery = sum(p.mastery_score for p in progress_map.values() if p.practice_count > 0) / topics_attempted
    else:
        overall_mastery = 0.0

    # 4. Compile Subject-wise breakdown
    subject_breakdown = []
    for subj in curriculum_tree:
        s_id = subj["subject_id"]
        s_name = subj["subject_name"]
        t_list = subj.get("topics", [])
        total_s_topics = len(t_list)

        s_attempted = 0
        s_mastered = 0
        s_revision = 0
        s_mastery_sum = 0.0

        for t in t_list:
            t_id = t["topic_id"]
            if t_id in progress_map:
                p = progress_map[t_id]
                if p.practice_count > 0:
                    s_attempted += 1
                    s_mastery_sum += p.mastery_score
                    if p.mastery_score >= 0.8:
                        s_mastered += 1
                    if p.needs_revision == 1 or p.mastery_score < 0.6:
                        s_revision += 1

        avg_mastery = (s_mastery_sum / s_attempted) if s_attempted > 0 else 0.0

        subject_breakdown.append({
            "subject_id": s_id,
            "subject_name": s_name,
            "total_topics": total_s_topics,
            "topics_attempted": s_attempted,
            "topics_mastered": s_mastered,
            "topics_needing_revision": s_revision,
            "average_mastery": round(avg_mastery, 2),
            "average_mastery_percentage": round(avg_mastery * 100, 1),
        })

    # 5. Weak Topics (topics needing revision or lowest mastery with practices > 0)
    weak_topics_list = []
    for p in progress_map.values():
        if (p.needs_revision == 1 or p.mastery_score < 0.6) and p.practice_count > 0:
            subj_meta = topic_to_subject.get(p.topic_id, {})
            weak_topics_list.append({
                "topic_id": p.topic_id,
                "chapter_title": subj_meta.get("chapter_title", ""),
                "chapter_title_telugu": subj_meta.get("chapter_title_telugu"),
                "subject_name": subj_meta.get("subject_name", ""),
                "mastery_score": round(p.mastery_score, 2),
                "mastery_percentage": round(p.mastery_score * 100, 1),
                "practice_count": p.practice_count,
                "needs_revision": True,
            })
    # Sort weak topics ascending by mastery score (weakest first)
    weak_topics_list.sort(key=lambda x: x["mastery_score"])

    # 6. Recent Activity (topics ordered by last_practiced_at descending)
    recent_activity = []
    practiced_records = [p for p in progress_map.values() if p.last_practiced_at is not None]
    practiced_records.sort(key=lambda x: x.last_practiced_at or datetime.min, reverse=True)

    for p in practiced_records[:5]:
        subj_meta = topic_to_subject.get(p.topic_id, {})
        recent_activity.append({
            "topic_id": p.topic_id,
            "chapter_title": subj_meta.get("chapter_title", ""),
            "chapter_title_telugu": subj_meta.get("chapter_title_telugu"),
            "subject_name": subj_meta.get("subject_name", ""),
            "mastery_score": round(p.mastery_score, 2),
            "mastery_percentage": round(p.mastery_score * 100, 1),
            "practice_count": p.practice_count,
            "last_practiced_at": p.last_practiced_at.isoformat() if p.last_practiced_at else None,
        })

    knowledge_profile = await KnowledgeProfileService.build_student_knowledge_profile(
        session=session,
        student_id=current_student.id,
    )

    return {
        "student_id": current_student.id,
        "student_nickname": current_student.nickname,
        "education_level": current_student.education_level,
        "grade_or_year": current_student.grade_or_year,
        "group_stream": current_student.group_stream,
        "overall_mastery": round(overall_mastery, 2),
        "overall_mastery_percentage": round(overall_mastery * 100, 1),
        "total_curriculum_topics": total_curriculum_topics,
        "topics_attempted": topics_attempted,
        "topics_mastered": topics_mastered,
        "topics_needing_revision": topics_needing_revision,
        "total_practice_count": total_practice_count,
        "subject_breakdown": subject_breakdown,
        "weak_topics": weak_topics_list[:5],
        "recent_activity": recent_activity,
        "knowledge_profile": knowledge_profile,
    }


@router.get("/knowledge-profile")
async def get_knowledge_profile(
    topic_id: Optional[str] = None,
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Fetch deterministic, student-specific Knowledge & Mastery Profile across practiced topics,
    or scoped to an explicit aligned `topic_id`.
    """
    if topic_id:
        is_aligned = await CurriculumService.validate_topic_alignment(
            session=session, student_id=current_student.id, topic_id=topic_id
        )
        if not is_aligned:
            topic_exists = await CurriculumService.get_topic_by_id(session, topic_id)
            if topic_exists is None:
                return {
                    "student_id": current_student.id,
                    "active_topic": {
                        "topic_id": topic_id,
                        "exists": False,
                        "status": "unknown_topic",
                    },
                }
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: Topic does not belong to the student's enrolled grade/stream syllabus.",
            )

    return await KnowledgeProfileService.build_student_knowledge_profile(
        session=session,
        student_id=current_student.id,
        active_topic_id=topic_id,
    )


@router.get("/topics")
async def get_topic_progress_list(
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Fetch topic-level learning progress for all curriculum topics aligned to the student.
    Returns status: 'mastered', 'in_progress', or 'not_started' for every chapter.
    """
    try:
        curriculum_data = await CurriculumService.get_curriculum_for_student(
            session=session, student_id=current_student.id
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    curriculum_tree = curriculum_data.get("curriculum", [])

    # Fetch all progress records for student
    prog_stmt = select(LearningProgress).where(LearningProgress.student_id == current_student.id)
    prog_res = await session.execute(prog_stmt)
    progress_map = {p.topic_id: p for p in prog_res.scalars().all()}

    topic_items = []
    for subj in curriculum_tree:
        s_id = subj["subject_id"]
        s_name = subj["subject_name"]
        for t in subj.get("topics", []):
            t_id = t["topic_id"]
            prog = progress_map.get(t_id)

            mastery = round(prog.mastery_score, 2) if prog else 0.0
            practice_cnt = prog.practice_count if prog else 0
            needs_rev = bool(prog.needs_revision) if prog else False
            last_dt = prog.last_practiced_at.isoformat() if prog and prog.last_practiced_at else None

            if mastery >= 0.8:
                status_str = "mastered"
            elif practice_cnt > 0:
                status_str = "in_progress"
            else:
                status_str = "not_started"

            topic_items.append({
                "topic_id": t_id,
                "subject_id": s_id,
                "subject_name": s_name,
                "chapter_number": t.get("chapter_number", 0),
                "chapter_title": t.get("chapter_title", ""),
                "chapter_title_telugu": t.get("chapter_title_telugu"),
                "section_name": t.get("section_name"),
                "mastery_score": mastery,
                "mastery_percentage": round(mastery * 100, 1),
                "practice_count": practice_cnt,
                "needs_revision": needs_rev,
                "last_practiced_at": last_dt,
                "status": status_str,
            })

    return {
        "student_id": current_student.id,
        "total_topics": len(topic_items),
        "topics": topic_items,
    }


@router.get("/topics/{topic_id}")
async def get_topic_progress_detail(
    topic_id: str,
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Fetch detailed learning progress for a specific topic, including syllabus alignment check,
    mastery analytics, and recent quiz evaluation results.
    """
    # 1. Enforce strict syllabus alignment
    is_aligned = await CurriculumService.validate_topic_alignment(
        session=session, student_id=current_student.id, topic_id=topic_id
    )
    if not is_aligned:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: Topic does not belong to the student's enrolled grade/stream syllabus.",
        )

    # 2. Fetch topic metadata
    topic = await CurriculumService.get_topic_by_id(session, topic_id)
    if not topic:
        raise HTTPException(status_code=404, detail="Topic not found.")

    # 3. Fetch progress record for this student and topic
    prog_stmt = select(LearningProgress).where(
        LearningProgress.student_id == current_student.id,
        LearningProgress.topic_id == topic_id,
    )
    prog_res = await session.execute(prog_stmt)
    progress = prog_res.scalar_one_or_none()

    mastery = round(progress.mastery_score, 2) if progress else 0.0
    practice_cnt = progress.practice_count if progress else 0
    needs_rev = bool(progress.needs_revision) if progress else False
    last_dt = progress.last_practiced_at.isoformat() if progress and progress.last_practiced_at else None

    if mastery >= 0.8:
        status_str = "mastered"
    elif practice_cnt > 0:
        status_str = "in_progress"
    else:
        status_str = "not_started"

    # 4. Fetch recent evaluations for this student on this topic
    eval_stmt = (
        select(EvaluationResult)
        .join(StudentAnswer, EvaluationResult.answer_id == StudentAnswer.id)
        .join(QuizQuestion, StudentAnswer.question_id == QuizQuestion.id)
        .join(Quiz, QuizQuestion.quiz_id == Quiz.id)
        .where(
            EvaluationResult.student_id == current_student.id,
            Quiz.topic_id == topic_id,
        )
        .order_by(EvaluationResult.evaluated_at.desc())
        .limit(5)
    )
    eval_res = await session.execute(eval_stmt)
    eval_records = list(eval_res.scalars().all())

    recent_evaluations = []
    for ev in eval_records:
        misconceptions = []
        if ev.misconceptions_json:
            try:
                misconceptions = json.loads(ev.misconceptions_json)
            except Exception:
                misconceptions = [ev.misconceptions_json]

        recent_evaluations.append({
            "evaluation_id": ev.id,
            "score": round(ev.score, 2),
            "score_percentage": round(ev.score * 100, 1),
            "is_correct": bool(ev.is_correct),
            "feedback_text": ev.feedback_text,
            "misconceptions": misconceptions,
            "evaluated_at": ev.evaluated_at.isoformat() if ev.evaluated_at else None,
        })

    knowledge_signals = await KnowledgeProfileService.get_topic_mastery_profile(
        session=session,
        student_id=current_student.id,
        topic_id=topic_id,
    )

    return {
        "topic_id": topic.id,
        "subject_id": topic.subject_id,
        "subject_name": topic.subject.name if topic.subject else None,
        "grade_or_year": topic.grade_or_year,
        "chapter_number": topic.chapter_number,
        "chapter_title": topic.chapter_title,
        "chapter_title_telugu": getattr(topic, "chapter_title_telugu", None),
        "section_name": topic.section_name,
        "mastery_score": mastery,
        "mastery_percentage": round(mastery * 100, 1),
        "practice_count": practice_cnt,
        "needs_revision": needs_rev,
        "last_practiced_at": last_dt,
        "status": status_str,
        "recent_evaluations": recent_evaluations,
        "knowledge_signals": knowledge_signals,
    }


class UpdatePreferencesRequest(BaseModel):
    preferred_language: Optional[str] = None
    explanation_depth: Optional[str] = None
    learning_style: Optional[str] = None
    revision_style: Optional[str] = None


@router.get("/misconceptions")
async def get_misconceptions(
    topic_id: Optional[str] = None,
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Fetch diagnosed active and resolved misconceptions for the authenticated student.
    Can be filtered by topic_id.
    """
    return await LearnerMemoryService.get_all_misconceptions(
        db=session,
        student_id=current_student.id,
        topic_id=topic_id,
    )


@router.get("/revision-schedule")
async def get_revision_schedule(
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Fetch spaced repetition review schedule for the authenticated student.
    Returns topics currently due for review and upcoming scheduled reviews.
    """
    return await LearnerMemoryService.get_revision_schedule(
        db=session,
        student_id=current_student.id,
    )


@router.get("/preferences")
async def get_learner_preferences(
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Fetch persistent learner preferences for the authenticated student.
    """
    return await LearnerMemoryService.get_learner_preferences(
        db=session,
        student_id=current_student.id,
        fallback_language=current_student.preferred_language,
    )


@router.put("/preferences")
async def update_learner_preferences(
    body: UpdatePreferencesRequest,
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Update persistent learner preferences for the authenticated student.
    """
    try:
        updated = await LearnerMemoryService.update_learner_preferences(
            db=session,
            student_id=current_student.id,
            prefs=body.model_dump(exclude_unset=True),
            is_explicit=True,
        )
        await session.commit()
        return updated
    except ValueError as e:
        await session.rollback()
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
