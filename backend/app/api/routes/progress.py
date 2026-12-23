import json
from datetime import datetime
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import select, func, case
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.db.models.curriculum import Topic, Subject, TopicStreamMapping
from backend.app.db.models.learner_memory import StudentMisconception
from backend.app.db.models.student import Student
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import Quiz, QuizQuestion, StudentAnswer, EvaluationResult
from backend.app.services.adaptive_learning_engine import AdaptiveLearningEngine
from backend.app.services.curriculum_service import CurriculumService
from backend.app.services.knowledge_profile_service import (
    MIN_EVIDENCE_ATTEMPTS,
    KnowledgeProfileService,
    compute_evidence_confidence,
    compute_topic_mastery_metrics,
)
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

    ans_count_stmt = select(func.count(StudentAnswer.id)).where(
        StudentAnswer.student_id == current_student.id
    )
    questions_answered = int((await session.execute(ans_count_stmt)).scalar() or 0)

    eval_stats_stmt = select(
        func.count(EvaluationResult.id),
        func.sum(case((EvaluationResult.is_correct == 1, 1), else_=0)),
    ).where(EvaluationResult.student_id == current_student.id)
    eval_row = (await session.execute(eval_stats_stmt)).one()
    evaluated_questions = int(eval_row[0] or 0)
    correct_questions = int(eval_row[1] or 0)

    overall_evidence_level, overall_confidence_score = compute_evidence_confidence(evaluated_questions)
    has_sufficient_evidence = evaluated_questions >= MIN_EVIDENCE_ATTEMPTS
    if has_sufficient_evidence and evaluated_questions > 0:
        overall_accuracy: Optional[float] = round(correct_questions / float(evaluated_questions), 3)
        overall_accuracy_pct: Optional[float] = round(overall_accuracy * 100.0, 1)
    else:
        overall_accuracy = None
        overall_accuracy_pct = None

    reliable_overall_mastery: Optional[float] = (
        round(overall_mastery, 2) if (has_sufficient_evidence and topics_attempted > 0) else None
    )
    reliable_overall_mastery_pct: Optional[float] = (
        round(overall_mastery * 100, 1) if (has_sufficient_evidence and topics_attempted > 0) else None
    )

    adaptive_rec, _, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        session=session,
        student_id=current_student.id,
        knowledge_profile=knowledge_profile,
        allow_personalized_topic_selection=True,
        language=current_student.preferred_language,
    )
    student_safe_recommendation: Optional[Dict[str, Any]] = None
    if adaptive_rec.topic_id:
        student_safe_recommendation = {
            "topic_id": adaptive_rec.topic_id,
            "topic_title": adaptive_rec.topic_title,
            "difficulty": adaptive_rec.difficulty,
            "reason_code": adaptive_rec.reason_code,
            "reason": adaptive_rec.student_explanation,
            "evidence_confidence": adaptive_rec.evidence_confidence,
            "evidence_level": adaptive_rec.evidence_level,
            "revision_priority": adaptive_rec.revision_priority,
            "selection_mode": adaptive_rec.selection_mode,
            "topic_status": adaptive_rec.topic_status,
            "target_focus_concept": adaptive_rec.target_focus_concept,
        }

    outcome_overview: Optional[Dict[str, Any]] = None
    try:
        from backend.app.services.learning_outcome_service import LearningOutcomeService

        out_report = await LearningOutcomeService.build_student_outcome_report(
            session=session,
            student_id=current_student.id,
            knowledge_profile=knowledge_profile,
            language=current_student.preferred_language,
        )
        out_totals = out_report.get("totals") or {}
        outcome_overview = {
            "demonstrated_count": int(out_totals.get("demonstrated_count") or 0),
            "retained_count": int(out_totals.get("retained_count") or 0),
            "transfer_verified_count": int(out_totals.get("transfer_verified_count") or 0),
            "needs_practice_count": int(out_totals.get("needs_practice_count") or 0),
            "unverified_evidence_count": int(out_totals.get("unverified_evidence_count") or 0),
            "summary_text": out_report.get("student_summary"),
        }
    except Exception:
        outcome_overview = None

    return {
        "student_id": current_student.id,
        "student_nickname": current_student.nickname,
        "education_level": current_student.education_level,
        "grade_or_year": current_student.grade_or_year,
        "group_stream": current_student.group_stream,
        "preferred_language": current_student.preferred_language,
        "overall_mastery": round(overall_mastery, 2),
        "overall_mastery_percentage": round(overall_mastery * 100, 1),
        "reliable_overall_mastery": reliable_overall_mastery,
        "reliable_overall_mastery_percentage": reliable_overall_mastery_pct,
        "questions_answered": questions_answered,
        "evaluated_questions": evaluated_questions,
        "overall_accuracy": overall_accuracy,
        "overall_accuracy_percentage": overall_accuracy_pct,
        "overall_confidence_score": overall_confidence_score,
        "overall_evidence_level": overall_evidence_level,
        "has_sufficient_evidence": has_sufficient_evidence,
        "total_curriculum_topics": total_curriculum_topics,
        "topics_attempted": topics_attempted,
        "topics_mastered": topics_mastered,
        "topics_needing_revision": topics_needing_revision,
        "total_practice_count": total_practice_count,
        "subject_breakdown": subject_breakdown,
        "weak_topics": weak_topics_list[:5],
        "recent_activity": recent_activity,
        "knowledge_profile": knowledge_profile,
        "adaptive_recommendation": student_safe_recommendation,
        "learning_outcome_overview": outcome_overview,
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

    # Fetch all progress records and student-scoped evaluations/misconceptions cleanly
    prog_stmt = select(LearningProgress).where(LearningProgress.student_id == current_student.id)
    prog_res = await session.execute(prog_stmt)
    progress_map = {p.topic_id: p for p in prog_res.scalars().all()}
    attempts_by_topic, evals_by_topic = await KnowledgeProfileService._fetch_answers_and_evaluations(
        session=session, student_id=current_student.id
    )
    misc_rows = (
        await session.execute(
            select(StudentMisconception)
            .where(StudentMisconception.student_id == current_student.id)
            .order_by(StudentMisconception.last_observed_at.desc())
        )
    ).scalars().all()
    misc_by_topic: Dict[str, List[Dict[str, Any]]] = {}
    for m in misc_rows:
        misc_by_topic.setdefault(m.topic_id, []).append(
            {
                "concept_key": m.concept_key,
                "title": m.title,
                "category": m.category,
                "occurrence_count": m.occurrence_count,
                "status": m.status,
                "last_observed_at": m.last_observed_at,
            }
        )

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

            persisted_dict = (
                {
                    "mastery_score": prog.mastery_score,
                    "practice_count": prog.practice_count,
                    "needs_revision": bool(prog.needs_revision),
                    "last_practiced_at": prog.last_practiced_at,
                    "next_review_due_at": prog.next_review_due_at,
                }
                if prog
                else None
            )
            metrics = compute_topic_mastery_metrics(
                topic_id=t_id,
                topic_title=t.get("chapter_title", ""),
                topic_title_telugu=t.get("chapter_title_telugu"),
                subject_id=s_id,
                subject_name=s_name,
                attempted_questions=attempts_by_topic.get(t_id, 0),
                evaluations=evals_by_topic.get(t_id, []),
                misconceptions=misc_by_topic.get(t_id, []),
                persisted_progress=persisted_dict,
            )
            acc = metrics.get("accuracy")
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
                "needs_revision": bool(needs_rev or metrics.get("needs_revision")),
                "last_practiced_at": last_dt or metrics.get("last_practiced_at"),
                "status": status_str,
                "knowledge_status": metrics["status"],
                "calibrated_mastery": metrics["calibrated_mastery"],
                "calibrated_mastery_percentage": metrics["mastery_percentage"],
                "confidence_score": metrics["confidence_score"],
                "evidence_level": metrics["evidence_level"],
                "trend": metrics["trend"],
                "trend_delta": metrics["trend_delta"],
                "evaluated_questions": metrics["evaluated_questions"],
                "attempted_questions": metrics["attempted_questions"],
                "accuracy": acc,
                "accuracy_percentage": round(float(acc) * 100.0, 1) if acc is not None else None,
                "repeated_misconception_count": metrics["repeated_misconception_count"],
                "active_misconception_count": metrics["active_misconception_count"],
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


class MemoryUpdateRequest(BaseModel):
    title: Optional[str] = None
    summary: Optional[str] = None
    modality: Optional[str] = None


@router.get("/memories")
async def get_personal_teacher_memories(
    memory_type: Optional[str] = None,
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Fetch active, non-expired personal teacher memories and strategy intelligence
    strictly scoped to the authenticated student.
    """
    from backend.app.services.personal_memory_service import PersonalTeacherMemoryService

    await PersonalTeacherMemoryService.expire_stale_memories(
        session, student_id=current_student.id
    )
    await session.commit()
    memories = await PersonalTeacherMemoryService.list_student_memories(
        session,
        student_id=current_student.id,
        memory_type=memory_type,
    )
    strategy_intel = await PersonalTeacherMemoryService.get_strategy_intelligence(
        session,
        student_id=current_student.id,
    )
    return {
        "memories": memories,
        "strategy_intelligence": strategy_intel,
    }


@router.patch("/memories/{memory_id}")
async def update_personal_teacher_memory(
    memory_id: str,
    body: MemoryUpdateRequest,
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Allow an authenticated student to safely correct one of their stored learning memories."""
    from backend.app.services.personal_memory_service import PersonalTeacherMemoryService

    updated = await PersonalTeacherMemoryService.correct_student_memory(
        session,
        student_id=current_student.id,
        memory_id=memory_id,
        title=body.title,
        summary=body.summary,
        modality=body.modality,
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Learning memory not found.",
        )
    await session.commit()
    return {"status": "updated", "memory": updated}


@router.delete("/memories/{memory_id}")
async def delete_personal_teacher_memory(
    memory_id: str,
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Allow an authenticated student to safely delete one of their stored learning memories."""
    from backend.app.services.personal_memory_service import PersonalTeacherMemoryService

    deleted = await PersonalTeacherMemoryService.delete_student_memory(
        session,
        student_id=current_student.id,
        memory_id=memory_id,
    )
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Learning memory not found.",
        )
    await session.commit()
    return {"status": "deleted", "memory_id": memory_id}


@router.get("/teaching-intelligence")
async def get_teaching_intelligence(
    topic_id: Optional[str] = None,
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Return strictly student-scoped teaching effectiveness breakdown, selected strategy
    explainability, and explicit runtime governance boundaries (0 LLM calls).
    """
    from backend.app.services.personal_memory_service import PersonalTeacherMemoryService
    from backend.app.services.teaching_intelligence_service import (
        RUNTIME_ADAPTATION_POLICY,
        QuizQualityIntelligenceService,
        select_adaptive_teaching_strategy,
    )

    if topic_id:
        aligned = await CurriculumService.validate_topic_alignment(
            session=session, student_id=current_student.id, topic_id=topic_id
        )
        if not aligned:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: Topic does not belong to student's syllabus.",
            )

    intel = await PersonalTeacherMemoryService.get_strategy_intelligence(
        session, student_id=current_student.id, topic_id=topic_id
    )
    decision = select_adaptive_teaching_strategy(
        previous_strategy=intel.get("last_delivered_strategy"),
        effective_strategies=[
            e["strategy"] for e in (intel.get("effective_strategies") or []) if e.get("strategy")
        ],
        ineffective_strategies=intel.get("ineffective_strategies"),
        strategy_stats=intel.get("strategy_stats"),
        concept_id=topic_id,
    )
    quiz_quality = (
        await QuizQualityIntelligenceService.analyze_topic_quiz_quality(
            session, topic_id=topic_id
        )
        if topic_id
        else None
    )
    return {
        "student_id": current_student.id,
        "topic_id": topic_id,
        "strategy_intelligence": intel,
        "next_strategy_explanation": decision.get("trace"),
        "quiz_quality_signal": quiz_quality,
        "governance_policy": {
            "allowed_runtime_adaptations": list(RUNTIME_ADAPTATION_POLICY["allowed_runtime_adaptations"]),
            "prohibited_autonomous_changes": list(RUNTIME_ADAPTATION_POLICY["prohibited_autonomous_changes"]),
        },
    }


@router.get("/quiz-intelligence")
async def get_quiz_quality_intelligence(
    limit: int = 8,
    _current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Read-only anonymized multi-student quiz quality diagnostics (minimum 3-student
    threshold per topic; never reveals cross-student answers or identities).
    """
    from backend.app.services.teaching_intelligence_service import (
        QuizQualityIntelligenceService,
    )

    return await QuizQualityIntelligenceService.analyze_system_quiz_intelligence(
        session, limit=limit
    )


@router.get("/learning-orchestration")
async def get_learning_orchestration_status(
    active_topic_id: Optional[str] = None,
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Return the student's Unified Learning Objective, next-best-learning-action,
    longitudinal stagnation check, prioritized revision queue, and explainable
    orchestration decision trace (strictly student-scoped, 0 LLM calls).
    """
    from backend.app.services.learning_orchestration_service import (
        compute_student_learning_orchestration,
    )

    if active_topic_id:
        aligned = await CurriculumService.validate_topic_alignment(
            session=session, student_id=current_student.id, topic_id=active_topic_id
        )
        if not aligned:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: Topic does not belong to student's syllabus.",
            )

    return await compute_student_learning_orchestration(
        session,
        student_id=current_student.id,
        active_topic_id=active_topic_id,
        language=current_student.preferred_language,
    )


@router.get("/learning-outcomes")
async def get_learning_outcomes_report(
    topic_id: Optional[str] = None,
    language: Optional[str] = None,
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Phase J — Student-scoped Learning Outcome Assurance & Longitudinal Intelligence report.
    Distinguishes activity, immediate understanding, spaced retention, independent transfer,
    and goal achievement in plain student language across English, Telugu, and Tanglish.
    """
    from backend.app.services.learning_outcome_service import LearningOutcomeService

    if topic_id:
        aligned = await CurriculumService.validate_topic_alignment(
            session=session, student_id=current_student.id, topic_id=topic_id
        )
        if not aligned:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: Topic does not belong to student's syllabus.",
            )

    eff_lang = language if language in ("en-IN", "te-IN", "tanglish") else current_student.preferred_language
    return await LearningOutcomeService.build_student_outcome_report(
        session,
        student_id=current_student.id,
        topic_id=topic_id,
        language=eff_lang,
    )


@router.get("/exam-readiness")
async def get_exam_readiness_report(
    subject_hint: Optional[str] = None,
    days_until_exam: Optional[int] = None,
    language: Optional[str] = None,
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Phase K — Evidence-driven Exam Readiness & Autonomous Preparation Plan strictly scoped
    to `current_student`. Distinguishes coverage from mastery, retention, and transfer.
    """
    from backend.app.services.exam_preparation_service import ExamPreparationService

    eff_lang = language if language in ("en-IN", "te-IN", "tanglish") else current_student.preferred_language
    readiness = await ExamPreparationService.compute_exam_readiness(
        session,
        student_id=current_student.id,
        subject_hint=subject_hint,
        days_until_exam=days_until_exam,
        language=eff_lang,
    )
    prep_plan = await ExamPreparationService.build_autonomous_preparation_plan(
        session,
        student_id=current_student.id,
        readiness=readiness,
        subject_hint=subject_hint,
        days_until_exam=days_until_exam,
        language=eff_lang,
    )
    return {
        **readiness,
        "preparation_plan": prep_plan,
    }


@router.get("/exam-mistakes")
async def get_exam_mistake_analysis(
    quiz_id: Optional[str] = None,
    topic_id: Optional[str] = None,
    language: Optional[str] = None,
    current_student: Student = Depends(get_current_student),
    session: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Phase K — Student-scoped mistake diagnosis separating misconceptions and careless slips."""
    from backend.app.services.exam_preparation_service import ExamPreparationService

    if topic_id:
        aligned = await CurriculumService.validate_topic_alignment(
            session=session, student_id=current_student.id, topic_id=topic_id
        )
        if not aligned:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied: Topic does not belong to student's syllabus.",
            )
    eff_lang = language if language in ("en-IN", "te-IN", "tanglish") else current_student.preferred_language
    return await ExamPreparationService.analyze_exam_mistakes(
        session,
        student_id=current_student.id,
        quiz_id=quiz_id,
        topic_id=topic_id,
        language=eff_lang,
    )
