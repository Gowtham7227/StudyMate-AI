import base64
import binascii
import os
import uuid
import asyncio
import datetime
from typing import Optional, Dict, Any, List, Tuple
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.student import Student
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.curriculum import Topic
from backend.app.db.models.audio import AudioArtifact
from backend.app.db.models.quiz import Quiz, QuizQuestion, StudentAnswer, EvaluationResult
from backend.app.agents.graph import create_agent_graph
from backend.app.agents.state import AgentState, WorkflowType
import json
from backend.app.services.autonomous_goal_service import (
    AutonomousGoalService,
    get_last_teaching_strategy,
    record_last_teaching_strategy,
)
from backend.app.services.multimodal_service import (
    should_persist_visual_evaluation_metrics,
    should_persist_visual_misconception,
)
from backend.app.services.curriculum_service import CurriculumService
from backend.app.services.learner_memory_service import LearnerMemoryService
from backend.app.services.proactive_tutor_service import (
    build_companion_brief,
    build_turn_companion_context,
)
from backend.app.api.rate_limiter import (
    RateLimiter,
    StudentRateLimiter,
    acquire_ai_concurrency_slot,
    llm_provider_quota,
    tts_provider_quota,
)
from backend.app.api.security import get_db, get_current_student
from backend.app.db.session import supports_row_locking
from backend.app.api.routes.audio import STORAGE_DIR
from backend.app.config import get_max_tts_concurrency, sanitize_error_for_log
from backend.app.services.observability import get_current_trace_context
from backend.app.services.token_observability import (
    record_usage_telemetry,
    summarize_llm_usage,
)
from backend.app.services.audio_cleanup_service import (
    is_safe_audio_path,
    create_exclusive_audio_file,
    safe_commit_audio_artifacts_batch,
    cleanup_created_audio_files,
)
from backend.app.services.audio_storage import (
    AudioStorageProvider,
    LocalAudioStorageProvider,
    get_audio_storage_provider,
)

_DEFAULT_TUTOR_STORAGE_DIR = STORAGE_DIR

router = APIRouter(prefix="/tutor", tags=["Tutor"])

tutor_ip_limiter = RateLimiter(
    "tutor_turn_ip",
    limit=120,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_TUTOR_TURN_IP_PER_MIN",
)
tutor_student_limiter = StudentRateLimiter(
    "tutor_turn",
    limit=30,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_TUTOR_TURN_PER_MIN",
)

MAX_IMAGE_SIZE_BYTES = 4 * 1024 * 1024  # 4 MB decoded limit
ALLOWED_IMAGE_MIME_TYPES = {
    "image/jpeg": "image/jpeg",
    "image/jpg": "image/jpeg",
    "image/png": "image/png",
    "image/webp": "image/webp",
}


def validate_and_decode_image_attachment(
    image_base64: Optional[str],
    image_mime_type: Optional[str],
) -> Optional[Dict[str, Any]]:
    """
    Strictly validate an uploaded textbook/camera image payload (allowlisted MIME type,
    valid base64, <= 4MB decoded size, matching magic bytes). Never stores secrets or
    raw binaries in database or telemetry.
    """
    if not image_base64:
        return None
    raw_b64 = image_base64.strip()
    inferred_mime = (image_mime_type or "").strip().lower()
    if raw_b64.startswith("data:") and ";base64," in raw_b64:
        header, raw_b64 = raw_b64.split(";base64,", 1)
        data_mime = header[5:].strip().lower()
        if not inferred_mime:
            inferred_mime = data_mime

    canonical_mime = ALLOWED_IMAGE_MIME_TYPES.get(inferred_mime)
    if not canonical_mime:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Unsupported image format. Please upload a PNG, JPEG, or WebP photo.",
        )

    # Pre-check encoded character budget to reject massive strings before decoding
    if len(raw_b64) > (MAX_IMAGE_SIZE_BYTES * 4 // 3) + 64:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Attached image exceeds the 4MB limit.",
        )

    try:
        decoded = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid base64 image payload.",
        )

    if not decoded or len(decoded) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Attached image exceeds the 4MB limit or is empty.",
        )

    # Magic-byte verification
    is_jpeg = decoded.startswith(b"\xff\xd8\xff")
    is_png = decoded.startswith(b"\x89PNG\r\n\x1a\n")
    is_webp = len(decoded) >= 12 and decoded[:4] == b"RIFF" and decoded[8:12] == b"WEBP"
    if (
        (canonical_mime == "image/jpeg" and not is_jpeg)
        or (canonical_mime == "image/png" and not is_png)
        or (canonical_mime == "image/webp" and not is_webp)
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded image content does not match the declared format.",
        )

    return {
        "bytes": decoded,
        "mime_type": canonical_mime,
        "byte_size": len(decoded),
    }


class TutorTurnRequest(BaseModel):
    session_id: Optional[str] = None
    user_message: str = Field(min_length=1)
    active_topic_id: Optional[str] = None
    audio_file_id: Optional[str] = None
    synthesize_speech: bool = False
    image_base64: Optional[str] = None
    image_mime_type: Optional[str] = None

class AudioSectionResponse(BaseModel):
    section_index: int
    total_sections: int
    title: str
    audio_url: Optional[str] = None
    audio_id: Optional[str] = None
    speech_text: Optional[str] = None
    status: str = "completed"

class TutorTurnResponse(BaseModel):
    session_id: str
    turn_id: str
    workflow: str
    active_agent: str
    response_text: str
    structured_content: Optional[Dict[str, Any]] = None
    speech_text: Optional[str] = None
    quiz_question: Optional[Dict[str, Any]] = None
    evaluation_result: Optional[Dict[str, Any]] = None
    performance_analysis: Optional[Dict[str, Any]] = None
    audio_url: Optional[str] = None
    audio_sections: Optional[List[AudioSectionResponse]] = None
    active_topic_id: Optional[str] = None
    active_topic_name: Optional[str] = None
    companion_context: Optional[Dict[str, Any]] = None


class TutorGoalCreateRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=120)
    target_days: int = Field(default=7, ge=1, le=90)
    topic_id: Optional[str] = None
    confirm: bool = False


@router.get("/goals")
async def get_student_learning_goals(
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Return the authenticated student's verified learning goal and curriculum milestones."""
    summary = await AutonomousGoalService.build_goal_progress_summary(
        session=db,
        student_id=current_student.id,
    )
    return {"active_goal": summary}


@router.post("/goals")
async def create_or_propose_learning_goal(
    req: TutorGoalCreateRequest,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Create or idempotently reuse a curriculum-aligned StudyPlan + StudyMilestones.
    Preserves explicit student consent: proposed plans stay awaiting confirmation until confirmed.
    """
    if req.topic_id:
        aligned = await CurriculumService.validate_topic_alignment(
            db, current_student.id, req.topic_id
        )
        if not aligned:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Requested topic is outside your enrolled grade or stream.",
            )
    goal_res = await AutonomousGoalService.propose_or_create_goal(
        db,
        current_student,
        title=req.title,
        target_days=req.target_days,
        explicit_topic_id=req.topic_id,
        auto_confirm=bool(req.confirm),
    )
    if goal_res.get("plan") is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=goal_res.get("reason") or "Unable to map learning goal to curriculum.",
        )
    summary = await AutonomousGoalService.build_goal_progress_summary(
        session=db,
        student_id=current_student.id,
    )
    try:
        from backend.app.services.learning_runtime_service import LearningRuntimeService

        p = goal_res["plan"]
        ms = (summary or {}).get("focus_milestone") or (summary or {}).get("next_milestone")
        ev_type = "goal_confirmed" if p.status == "active" else "goal_created"
        await LearningRuntimeService.emit_and_process_event(
            db,
            student_id=current_student.id,
            event_type=ev_type,
            idempotency_key=f"{ev_type}:{p.id}",
            plan_id=p.id,
            topic_id=ms.get("topic_id") if isinstance(ms, dict) else None,
            payload={
                "goal_title": p.title,
                "awaiting_confirmation": p.status == "paused",
            },
        )
    except Exception:
        pass
    await db.commit()
    return {
        "created": bool(goal_res.get("created")),
        "idempotent_reuse": bool(goal_res.get("idempotent_reuse")),
        "requires_confirmation": bool(goal_res.get("requires_confirmation")),
        "consent_status": goal_res.get("consent_status"),
        "active_goal": summary,
    }


@router.post("/goals/{plan_id}/confirm")
async def confirm_learning_goal(
    plan_id: str,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Activate a proposed learning goal strictly for the authenticated student."""
    plan = await AutonomousGoalService.confirm_goal(
        db,
        student_id=current_student.id,
        plan_id=plan_id,
    )
    if plan is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Learning goal not found.",
        )
    summary = await AutonomousGoalService.build_goal_progress_summary(
        session=db,
        student_id=current_student.id,
    )
    try:
        from backend.app.services.learning_runtime_service import LearningRuntimeService

        ms = (summary or {}).get("focus_milestone") or (summary or {}).get("next_milestone")
        await LearningRuntimeService.emit_and_process_event(
            db,
            student_id=current_student.id,
            event_type="goal_confirmed",
            idempotency_key=f"goal_confirmed:{plan.id}",
            plan_id=plan.id,
            topic_id=ms.get("topic_id") if isinstance(ms, dict) else None,
            payload={"goal_title": plan.title, "awaiting_confirmation": False},
        )
    except Exception:
        pass
    await db.commit()
    return {"status": "confirmed", "active_goal": summary}


class TutorTaskSnoozeRequest(BaseModel):
    minutes: int = Field(default=60, ge=5, le=10080)


@router.get("/tasks")
async def list_learning_tasks(
    include_closed: bool = False,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """List persistent, strictly student-isolated autonomous learning tasks."""
    from backend.app.services.learning_runtime_service import (
        LearningRuntimeService,
        serialize_task_for_student,
    )

    if not include_closed:
        await LearningRuntimeService.sync_student_learning_tasks(
            db, student_id=current_student.id
        )
        await db.commit()
    rows = await LearningRuntimeService.list_student_tasks(
        db,
        student_id=current_student.id,
        include_closed=include_closed,
    )
    return {
        "tasks": [
            serialize_task_for_student(r, language=current_student.preferred_language)
            for r in rows
        ]
    }


@router.post("/tasks/{task_id}/start")
async def start_learning_task(
    task_id: str,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Mark an eligible student learning task active and return companion resume context."""
    from backend.app.services.learning_runtime_service import LearningRuntimeService
    from backend.app.services.proactive_companion_engine import (
        _map_task_type_to_opportunity,
        record_proactive_interaction_feedback,
    )

    res = await LearningRuntimeService.start_or_resume_task(
        db,
        student_id=current_student.id,
        task_id=task_id,
        language=current_student.preferred_language,
    )
    if res is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Learning task not found or cannot be started.",
        )
    task_meta = res.get("task") or {}
    await record_proactive_interaction_feedback(
        db,
        student_id=current_student.id,
        action="accepted",
        opportunity_type=_map_task_type_to_opportunity(str(task_meta.get("task_type") or "")),
        topic_id=res.get("topic_id"),
    )
    await db.commit()
    return res


@router.post("/tasks/{task_id}/snooze")
async def snooze_learning_task(
    task_id: str,
    req: TutorTaskSnoozeRequest,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Snooze a proactive learning task for the authenticated student."""
    from backend.app.services.learning_runtime_service import (
        LearningRuntimeService,
        serialize_task_for_student,
    )
    from backend.app.services.proactive_companion_engine import (
        _map_task_type_to_opportunity,
        record_proactive_interaction_feedback,
    )

    task = await LearningRuntimeService.snooze_task(
        db,
        student_id=current_student.id,
        task_id=task_id,
        snooze_minutes=req.minutes,
    )
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Learning task not found.",
        )
    await record_proactive_interaction_feedback(
        db,
        student_id=current_student.id,
        action="deferred",
        opportunity_type=_map_task_type_to_opportunity(task.task_type),
        topic_id=task.topic_id,
    )
    await db.commit()
    return {
        "status": "snoozed",
        "task": serialize_task_for_student(task, language=current_student.preferred_language),
    }


@router.post("/tasks/{task_id}/dismiss")
async def dismiss_learning_task(
    task_id: str,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Dismiss a proactive learning task for the authenticated student."""
    from backend.app.services.learning_runtime_service import (
        LearningRuntimeService,
        serialize_task_for_student,
    )
    from backend.app.services.proactive_companion_engine import (
        _map_task_type_to_opportunity,
        record_proactive_interaction_feedback,
    )

    task = await LearningRuntimeService.dismiss_task(
        db,
        student_id=current_student.id,
        task_id=task_id,
    )
    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Learning task not found.",
        )
    await record_proactive_interaction_feedback(
        db,
        student_id=current_student.id,
        action="dismissed",
        opportunity_type=_map_task_type_to_opportunity(task.task_type),
        topic_id=task.topic_id,
    )
    await db.commit()
    return {
        "status": "dismissed",
        "task": serialize_task_for_student(task, language=current_student.preferred_language),
    }


class ProactivePreferencesUpdateRequest(BaseModel):
    preferred_language: Optional[str] = None
    explanation_depth: Optional[str] = None
    learning_style: Optional[str] = None
    revision_style: Optional[str] = None
    proactive_opt_in: Optional[bool] = None
    proactive_frequency: Optional[str] = None
    preferred_interaction_mode: Optional[str] = None
    preferred_learning_window: Optional[str] = None
    quiet_hours_start: Optional[int] = Field(default=None, ge=0, le=23)
    quiet_hours_end: Optional[int] = Field(default=None, ge=0, le=23)
    timezone_offset_minutes: Optional[int] = Field(default=None, ge=-720, le=840)
    revision_cadence_days: Optional[int] = Field(default=None, ge=1, le=30)
    allow_voice_checkins: Optional[bool] = None


@router.get("/preferences")
async def get_tutor_preferences(
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Return authenticated student's learning and proactive companion preferences."""
    from backend.app.services.proactive_companion_engine import get_student_proactive_preferences

    return await get_student_proactive_preferences(
        db,
        student_id=current_student.id,
        fallback_language=current_student.preferred_language or "te-IN",
    )


@router.put("/preferences")
async def update_tutor_preferences(
    req: ProactivePreferencesUpdateRequest,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Update authenticated student's learning and proactive companion preferences."""
    from backend.app.services.proactive_companion_engine import update_student_proactive_preferences

    updates = req.model_dump(exclude_unset=True)
    try:
        updated = await update_student_proactive_preferences(
            db,
            student_id=current_student.id,
            updates=updates,
            fallback_language=current_student.preferred_language or "te-IN",
        )
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(ve))
    await db.commit()
    return updated


@router.get("/companion-brief")
async def get_tutor_companion_brief(
    request: Request,
    active_topic_id: Optional[str] = None,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    Return proactive, student-isolated tutor greeting, unfinished activity, adaptive
    recommendation, persistent learning tasks, and contextual conversation starters.
    """
    safe_topic_id: Optional[str] = None
    if active_topic_id:
        if await CurriculumService.validate_topic_alignment(db, current_student.id, active_topic_id):
            safe_topic_id = active_topic_id
    brief = await build_companion_brief(
        session=db,
        student=current_student,
        active_topic_id=safe_topic_id,
        telemetry_sink=getattr(getattr(request, "app", None), "telemetry_sink", None),
    )
    await db.commit()
    return brief


class MockExamStartRequest(BaseModel):
    scope: str = Field(default="full_syllabus")
    subject_hint: Optional[str] = None
    topic_id: Optional[str] = None
    question_count: int = Field(default=4, ge=2, le=10)
    duration_minutes: Optional[int] = Field(default=None, ge=5, le=180)


class MockExamAnswerRequest(BaseModel):
    question_id: Optional[str] = None
    answer_text: str = Field(min_length=1)


@router.post("/mock-exams")
async def start_or_resume_mock_exam(
    req: MockExamStartRequest,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Start or recover a timed, student-isolated practice mock exam aligned to syllabus."""
    from backend.app.services.exam_preparation_service import ExamPreparationService

    try:
        mock_state = await ExamPreparationService.create_timed_mock_exam(
            db,
            current_student,
            scope=req.scope,
            subject_hint=req.subject_hint,
            topic_id=req.topic_id,
            question_count=req.question_count,
            duration_minutes=req.duration_minutes,
            language=current_student.preferred_language,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    await db.commit()
    return mock_state


@router.get("/mock-exams/active")
async def get_active_timed_mock_exam(
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Recover an active interrupted timed mock exam for the authenticated student."""
    from backend.app.services.exam_preparation_service import ExamPreparationService

    active = await ExamPreparationService.get_active_mock_exam(
        db, student_id=current_student.id
    )
    await db.commit()
    return {"active_mock_exam": active}


@router.post("/mock-exams/{mock_id}/answer")
async def submit_timed_mock_exam_answer(
    mock_id: str,
    req: MockExamAnswerRequest,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Evaluate a mock exam answer, update per-topic mastery, and advance cleanly."""
    from backend.app.services.exam_preparation_service import ExamPreparationService

    try:
        res = await ExamPreparationService.submit_mock_answer(
            db,
            current_student,
            mock_id=mock_id,
            question_id=req.question_id,
            answer_text=req.answer_text,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    await db.commit()
    return res


@router.post("/mock-exams/{mock_id}/finish")
async def finish_timed_mock_exam(
    mock_id: str,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Complete a timed mock examination early and return mistake & readiness diagnosis."""
    from backend.app.services.exam_preparation_service import ExamPreparationService

    try:
        res = await ExamPreparationService.finish_mock_exam(
            db,
            student_id=current_student.id,
            mock_id=mock_id,
            language=current_student.preferred_language,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    await db.commit()
    return res

def is_duplicate_answer_unique_violation(err: IntegrityError) -> bool:
    """
    Explicitly classifies whether an IntegrityError was caused by the composite unique constraint
    on (question_id, student_id) in student_answers ('uq_answer_question_student').
    Fails closed (returns False) for all other integrity errors (NOT NULL, FK, check constraints,
    unrelated unique constraints, or unknown dialects/errors).
    """
    orig = getattr(err, "orig", None)
    if orig is None:
        return False

    # 1. PostgreSQL structured constraint metadata (asyncpg / psycopg2)
    # SQLSTATE 23505: unique_violation
    pgcode = getattr(orig, "pgcode", None) or getattr(orig, "sqlstate", None)
    if pgcode == "23505":
        diag = getattr(orig, "diag", None)
        constraint_name = (
            getattr(diag, "constraint_name", None)
            if diag and getattr(diag, "constraint_name", None) is not None
            else getattr(orig, "constraint_name", None)
        )
        table_name = (
            getattr(diag, "table_name", None)
            if diag and getattr(diag, "table_name", None) is not None
            else getattr(orig, "table_name", None)
        )

        return (
            constraint_name == "uq_answer_question_student"
            and table_name == "student_answers"
        )

    # 2. SQLite inspection
    orig_msg = str(orig)

    # Match exact expected table and column combination for SQLite:
    # "UNIQUE constraint failed: student_answers.question_id, student_answers.student_id"
    if "UNIQUE constraint failed:" in orig_msg:
        _, _, cols_part = orig_msg.partition("UNIQUE constraint failed:")
        cols = [c.strip() for c in cols_part.split(",")]
        expected_cols_1 = ["student_answers.question_id", "student_answers.student_id"]
        expected_cols_2 = ["student_answers.student_id", "student_answers.question_id"]
        if cols == expected_cols_1 or cols == expected_cols_2:
            return True

    # Unknown dialect or unrecognized integrity error -> fail closed
    return False

@router.post("/turn", response_model=TutorTurnResponse)
async def execute_tutor_turn(
    req: TutorTurnRequest,
    request: Request,
    _ip_limiter: None = Depends(tutor_ip_limiter),
    current_student: Student = Depends(get_current_student),
    _student_limiter: None = Depends(tutor_student_limiter),
    db: AsyncSession = Depends(get_db),
):
    """
    Execute a conversational tutor turn through the LangGraph 7-agent pipeline.
    Enforces per-IP, per-student, and shared provider request quotas before
    executing AI inference, and persists session/mastery updates atomically.
    """
    # Shared database-backed provider request quotas checked prior to mutating session state
    decoded_image = validate_and_decode_image_attachment(req.image_base64, req.image_mime_type)
    await llm_provider_quota.check(db)
    if req.synthesize_speech and getattr(request.app.state, "tts_service", None):
        await tts_provider_quota.check(db)

    now = datetime.datetime.now(datetime.timezone.utc)

    # 1. Topic information & tier alignment
    topic: Optional[Topic] = None
    if req.active_topic_id:
        is_aligned = await CurriculumService.validate_topic_alignment(
            db, current_student.id, req.active_topic_id
        )
        if is_aligned:
            topic = await CurriculumService.get_topic_by_id(db, req.active_topic_id)

    # 2. Resolve or create ConversationSession strictly scoped to current_student
    session: Optional[ConversationSession] = None
    if req.session_id:
        sess_stmt = select(ConversationSession).where(
            ConversationSession.id == req.session_id,
            ConversationSession.student_id == current_student.id,
        )
        if supports_row_locking(db):
            sess_stmt = sess_stmt.with_for_update()
        res = await db.execute(sess_stmt)
        session = res.scalar_one_or_none()
        if not session:
            # Foreign or non-existent session ID: safely reject with 404
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation session not found.",
            )

    if not session:
        subj = topic.subject.name if (topic and topic.subject) else "General"
        top_name = topic.chapter_title if topic else (req.active_topic_id or "General")
        session = ConversationSession(
            id=f"sess_{uuid.uuid4().hex[:12]}",
            student_id=current_student.id,
            active_subject=subj,
            active_topic=top_name,
            is_paused=0,
            started_at=now,
        )
        db.add(session)
        await db.flush()
    elif topic:
        session.active_topic = topic.chapter_title
        if topic.subject:
            session.active_subject = topic.subject.name

    # 3. Retrieve recent turn history for conversational context
    turns_stmt = (
        select(ConversationTurn)
        .where(
            ConversationTurn.session_id == session.id,
            ConversationTurn.student_id == current_student.id,
        )
        .order_by(ConversationTurn.created_at.desc())
        .limit(5)
    )
    turn_rows = (await db.execute(turns_stmt)).scalars().all()
    history = []
    prior_teach_turns = 0
    for t in reversed(turn_rows):
        history.append({"role": "user", "content": t.user_input})
        history.append({"role": "assistant", "content": t.agent_response})
        if t.agent_name == "teaching_agent":
            prior_teach_turns += 1
    previous_strategy = get_last_teaching_strategy(
        current_student.id,
        session.id,
        prior_teach_turns=prior_teach_turns,
    )

    # 4. Check for pending active quiz question for this session and student
    pending_row = None
    if session.active_question_id:
        pending_stmt = (
            select(QuizQuestion, Quiz)
            .join(Quiz, QuizQuestion.quiz_id == Quiz.id)
            .where(
                QuizQuestion.id == session.active_question_id,
                QuizQuestion.student_id == current_student.id,
                Quiz.session_id == session.id,
                Quiz.student_id == current_student.id,
                Quiz.status == "in_progress",
            )
        )
        res_pq = await db.execute(pending_stmt)
        pending_row = res_pq.first()

    if not pending_row:
        pending_stmt = (
            select(QuizQuestion, Quiz)
            .join(Quiz, QuizQuestion.quiz_id == Quiz.id)
            .where(
                Quiz.session_id == session.id,
                Quiz.student_id == current_student.id,
                Quiz.status == "in_progress",
                QuizQuestion.student_id == current_student.id,
            )
            .order_by(Quiz.created_at.desc())
            .limit(1)
        )
        res_pq = await db.execute(pending_stmt)
        pending_row = res_pq.first()

    # Staleness check: mark abandoned if older than 24 hours (86400s)
    if pending_row:
        pq_q, pq_quiz = pending_row
        q_created = pq_quiz.created_at
        if q_created.tzinfo is None:
            q_created = q_created.replace(tzinfo=datetime.timezone.utc)
        age_sec = (now - q_created).total_seconds()
        if age_sec > 86400.0:
            pq_quiz.status = "abandoned"
            session.active_quiz_id = None
            session.active_question_id = None
            pending_row = None

    # Cross-Topic Switch Isolation:
    # If the student explicitly requested a different verified topic, do not hydrate
    # the pending quiz from the previous topic into this turn's evaluation context.
    # Safely transition the old quiz to 'abandoned' and reset session active quiz state.
    if pending_row and topic:
        pq_q, pq_quiz = pending_row
        if pq_quiz.topic_id != topic.id and not str(pq_quiz.id).startswith("mock_"):
            pq_quiz.status = "abandoned"
            session.active_quiz_id = None
            session.active_question_id = None
            session.remediation_count = 0
            session.remediation_topic_id = topic.id
            pending_row = None

    pending_quiz_dict = None
    active_question_id_str: Optional[str] = None
    active_quiz_id_str: Optional[str] = None
    if pending_row:
        active_qq, active_q = pending_row
        active_question_id_str = str(active_qq.id)
        active_quiz_id_str = str(active_q.id)
        pending_quiz_dict = {
            "id": active_qq.id,
            "quiz_id": active_q.id,
            "question_text": active_qq.question_text,
            "expected_answer": active_qq.expected_answer,
            "hint": active_qq.hint,
            "difficulty": active_qq.difficulty,
            "topic_id": active_q.topic_id,
        }
        # If topic was not explicitly passed in request, retrieve from active quiz
        if not topic and active_q.topic_id:
            topic = await CurriculumService.get_topic_by_id(db, active_q.topic_id)

    # 5. Retrieve persisted topic mastery for student (baseline 0.5)
    current_mastery = 0.5
    if topic:
        prog_stmt = select(LearningProgress).where(
            LearningProgress.student_id == current_student.id,
            LearningProgress.topic_id == topic.id,
        )
        prog_res = await db.execute(prog_stmt)
        prog_row = prog_res.scalar_one_or_none()
        if prog_row:
            current_mastery = float(prog_row.mastery_score)

    # Remediation reset conditions & topic tracking
    msg_clean = (req.user_message or "").strip().lower()
    if any(w in msg_clean for w in ["fresh attempt", "start fresh", "try again", "restart", "మళ్లీ ప్రయత్నించండి", "కొత్త ప్రయత్నం"]):
        session.remediation_count = 0
    elif any(w in msg_clean for w in ["cancel quiz", "stop quiz", "exit quiz", "quit quiz", "క్విజ్ ఆపండి", "క్విజ్ వద్దు"]):
        session.remediation_count = 0

    if topic:
        if session.remediation_topic_id and session.remediation_topic_id != topic.id:
            session.remediation_count = 0
            session.remediation_topic_id = topic.id
        elif not session.remediation_topic_id:
            session.remediation_topic_id = topic.id

    # 5b. Retrieve learner memory: preferences, active misconceptions, and spaced review status
    learner_prefs = await LearnerMemoryService.get_learner_preferences(
        db=db,
        student_id=current_student.id,
        default_language=current_student.preferred_language,
    )
    active_misconceptions = []
    is_rev_due = False
    if topic:
        active_misconceptions = await LearnerMemoryService.get_active_misconceptions(
            db=db,
            student_id=current_student.id,
            topic_id=topic.id,
        )
        if prog_row:
            r_due = prog_row.next_review_due_at
            if r_due:
                if r_due.tzinfo is None:
                    r_due = r_due.replace(tzinfo=datetime.timezone.utc)
                now_utc = now if now.tzinfo else now.replace(tzinfo=datetime.timezone.utc)
                is_rev_due = (r_due <= now_utc)
            if prog_row.needs_revision == 1:
                is_rev_due = True

    # 6. Construct AgentState with concurrency-safe trace context propagation
    trace_ctx = get_current_trace_context()
    req_corr_id = getattr(getattr(request, "state", None), "correlation_id", None) or (
        trace_ctx.correlation_id if trace_ctx is not None else None
    )
    req_trace_id = getattr(getattr(request, "state", None), "trace_id", None) or (
        trace_ctx.trace_id if trace_ctx is not None else None
    )
    from backend.app.services.proactive_companion_engine import (
        build_compact_turn_proactive_context,
    )

    proactive_turn_ctx = await build_compact_turn_proactive_context(
        db,
        student_id=current_student.id,
        fallback_language=learner_prefs.get("preferred_language") or current_student.preferred_language,
    )
    initial_state: AgentState = {
        "student_id": current_student.id,
        "conversation_id": session.id,
        "session_id": session.id,
        "correlation_id": req_corr_id,
        "trace_id": req_trace_id,
        "student_context": {
            "nickname": current_student.nickname,
            "education_level": current_student.education_level,
            "grade_or_year": current_student.grade_or_year,
            "group_stream": current_student.group_stream,
            "preferred_language": learner_prefs.get("preferred_language") or current_student.preferred_language,
        },
        "learning_preferences": learner_prefs,
        "student_preferences": learner_prefs,
        "proactive_context": proactive_turn_ctx,
        "active_misconceptions": active_misconceptions,
        "is_revision_due": is_rev_due,
        "curriculum_context": {
            "source_board": topic.source.board_or_state if topic and topic.source else None,
            "textbook_edition": topic.source.textbook_edition if topic and topic.source else None,
        },
        "active_topic_id": topic.id if topic else None,
        "active_topic_name": topic.chapter_title if topic else None,
        "verified_formulas_json": topic.verified_formulas_json if topic else None,
        "learning_objectives_json": topic.learning_objectives_json if topic else None,
        "user_message": req.user_message,
        "conversation_history": history,
        "image_attachment": decoded_image,
        "previous_teaching_strategy": previous_strategy,
        "hop_count": 0,
        "loop_count": session.remediation_count,
        "maximum_loop_count": 3,
        "llm_call_count": 0,
        "max_llm_budget": 1,
        "llm_usage_events": [],
        "token_usage_summary": None,
        "is_terminal": False,
        "quiz_question": pending_quiz_dict,
        "performance_analysis": {
            "new_mastery": current_mastery,
        },
    }

    student_id_str = str(current_student.id)
    session_id_str = str(session.id)

    # 5. Execute LangGraph StateGraph under process-local LLM concurrency guard
    llm_service = getattr(request.app.state, "llm_service", None)
    graph = create_agent_graph(llm_service=llm_service, db_session=db)
    try:
        async with acquire_ai_concurrency_slot("llm", max_concurrency=16, env_var="MAX_CONCURRENT_LLM_PER_WORKER"):
            result_state = await graph.ainvoke(initial_state)
    finally:
        # Clear temporary in-memory binary image buffer after graph execution (never persisted)
        initial_state["image_attachment"] = None
        if isinstance(decoded_image, dict):
            decoded_image.pop("bytes", None)
            decoded_image.clear()
            decoded_image = None
        if isinstance(locals().get("result_state"), dict):
            result_state["image_attachment"] = None

    usage_summary = summarize_llm_usage(result_state, correlation_id=req_corr_id)
    token_usage_json_str = json.dumps(usage_summary, separators=(",", ":"))
    telemetry_sink = getattr(getattr(request.app, "state", None), "telemetry_sink", None)
    record_usage_telemetry(
        telemetry_sink,
        usage_summary,
        component="tutor",
        correlation_id=req_corr_id,
        trace_id=req_trace_id,
    )
    self_eval_trace = (result_state.get("tutor_self_evaluation") or {}).get("trace")
    if isinstance(self_eval_trace, dict):
        from backend.app.services.teaching_intelligence_service import (
            record_teaching_intelligence_telemetry,
        )

        record_teaching_intelligence_telemetry(
            telemetry_sink,
            self_eval_trace,
            correlation_id=req_corr_id,
            trace_id=req_trace_id,
        )

    # If topic was dynamically resolved by MasterOrchestrator, link it
    resolved_tid = result_state.get("active_topic_id")
    if not topic and resolved_tid:
        topic = await CurriculumService.get_topic_by_id(db, resolved_tid)
        if topic:
            session.active_topic = topic.chapter_title
            session.active_subject = topic.subject.name if topic.subject else session.active_subject

    # Check for agent execution failure: preserve verified upstream work if degraded_recovered,
    # otherwise fail cleanly with HTTP 502 rather than returning fake success.
    agent_error = result_state.get("error")
    completion_status = result_state.get("completion_status")
    if agent_error and completion_status != "degraded_recovered":
        import logging
        logging.getLogger("uvicorn.error").error(
            "Tutor turn failed during agent execution [corr=%s]: %s",
            req_corr_id,
            sanitize_error_for_log(RuntimeError(str(agent_error))),
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Tutor teaching agent encountered a temporary service issue. Please try again.",
        )

    if telemetry_sink is not None:
        telemetry_sink.record_event(
            "tutor_turn",
            component="tutor",
            outcome="degraded_recovered" if completion_status == "degraded_recovered" else "ok",
            correlation_id=req_corr_id,
            trace_id=req_trace_id,
            attributes={
                "workflow": result_state.get("workflow", "DIRECT_TEACHING"),
                "hop_count": int(result_state.get("hop_count", 0) or 0),
                "synthesize_speech": bool(req.synthesize_speech),
                "completion_status": completion_status or "completed",
            },
        )

    final_reply = result_state.get("final_response", "")
    workflow = result_state.get("workflow", "DIRECT_TEACHING")
    active_agent = result_state.get("current_agent", "orchestrator")

    # Speech text extraction: separate from visual content containing LaTeX
    speech_text = result_state.get("speech_text")
    if not speech_text:
        from backend.app.services.speech_cleaner import clean_text_for_speech
        speech_text = clean_text_for_speech(final_reply)

    # Structured content extraction for rich UI rendering
    structured_content = result_state.get("structured_content")
    if not structured_content and final_reply:
        from backend.app.schemas.educational_content import parse_markdown_to_blocks
        blocks = parse_markdown_to_blocks(final_reply)
        structured_content = {
            "title": topic.chapter_title if (topic and topic.chapter_title) else "Academic Explanation",
            "blocks": [b.model_dump() for b in blocks],
        }

    # 6. Bounded Parallel TTS Audio Synthesis (max concurrency 3, order preserved)
    audio_url = None
    audio_sections: Optional[List[AudioSectionResponse]] = None
    created_artifacts: List[AudioArtifact] = []
    created_files: List[Tuple[str, str]] = []
    commit_attempted = False
    storage_provider: Optional[AudioStorageProvider] = None
    if STORAGE_DIR != _DEFAULT_TUTOR_STORAGE_DIR:
        storage_provider = get_audio_storage_provider(storage_dir=STORAGE_DIR)
    else:
        injected_storage = getattr(getattr(request.app, "state", None), "audio_storage", None)
        storage_provider = injected_storage or get_audio_storage_provider(storage_dir=STORAGE_DIR)

    try:
        if req.synthesize_speech and hasattr(request.app.state, "tts_service") and request.app.state.tts_service:
            tts_svc = request.app.state.tts_service
            from backend.app.services.speech_cleaner import split_markdown_into_speech_sections

            speech_sections = split_markdown_into_speech_sections(final_reply, max_chunk_chars=500)
            if not speech_sections and speech_text:
                speech_sections = [{"title": "Tutor Explanation", "speech_text": speech_text}]

            if speech_sections:
                total_sec = len(speech_sections)
                max_concurrency = get_max_tts_concurrency()
                tts_semaphore = asyncio.Semaphore(max_concurrency)

                async def _synthesize_single_section(idx: int, sec: dict):
                    sec_title = sec["title"]
                    sec_text = sec["speech_text"]
                    async with tts_semaphore:
                        try:
                            audio_bytes = await tts_svc.synthesize(
                                text=sec_text,
                                language=current_student.preferred_language,
                            )
                            if audio_bytes:
                                raw_aud_id = f"aud_{uuid.uuid4().hex[:12]}"
                                aud_id, object_key, obj_meta = await storage_provider.put_exclusive(
                                    artifact_id=raw_aud_id,
                                    data=audio_bytes,
                                    extension=".wav",
                                    content_type="audio/wav",
                                    media_kind="audio",
                                    student_scope=current_student.id,
                                    structured=storage_provider.uses_opaque_db_keys,
                                )
                                db_ref = storage_provider.db_reference_for_key(object_key)
                                # Immediately record ref for cancellation tracking
                                created_files.append((aud_id, db_ref))
                                audio_row = AudioArtifact(
                                    id=aud_id,
                                    student_id=current_student.id,
                                    file_path=db_ref,
                                    byte_size=obj_meta.byte_size,
                                    mime_type="audio/wav",
                                    expires_at=now + datetime.timedelta(days=7),
                                )
                                sec_url = f"/api/v1/audio/{aud_id}"
                                sec_response = AudioSectionResponse(
                                    section_index=idx,
                                    total_sections=total_sec,
                                    title=sec_title,
                                    audio_url=sec_url,
                                    audio_id=aud_id,
                                    speech_text=sec_text,
                                    status="completed",
                                )
                                return (idx, sec_response, audio_row)
                        except Exception as ex:
                            import logging
                            logging.getLogger("uvicorn.error").warning(
                                "TTS synthesis failed for section %d (%s): %s", idx, sec_title, ex
                            )

                        failed_response = AudioSectionResponse(
                            section_index=idx,
                            total_sections=total_sec,
                            title=sec_title,
                            audio_url=None,
                            audio_id=None,
                            speech_text=sec_text,
                            status="failed",
                        )
                        return (idx, failed_response, None)

                # Launch bounded concurrent tasks
                tasks = [
                    asyncio.create_task(_synthesize_single_section(idx, sec))
                    for idx, sec in enumerate(speech_sections)
                ]

                try:
                    section_results = await asyncio.gather(*tasks)
                except BaseException:
                    # Request cancellation or unexpected error:
                    # 1. Cancel any task that hasn't completed yet
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                    # 2. Await all tasks to finish/abort to ensure no detached task writes a file after cleanup
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise

                # Strict input order preservation
                section_results.sort(key=lambda r: r[0])

                audio_sections = []
                for idx, sec_response, audio_row in section_results:
                    audio_sections.append(sec_response)
                    if audio_row is not None:
                        created_artifacts.append(audio_row)
                        db.add(audio_row)
                        if audio_url is None:
                            audio_url = sec_response.audio_url

        # 7. Persist ConversationTurn (keeping latency_breakdown_json strictly for latency metrics)
        turn_id = f"turn_{uuid.uuid4().hex[:12]}"
        record_last_teaching_strategy(
            current_student.id,
            session.id,
            result_state.get("teaching_strategy"),
        )
        # Persist teaching delivery as 'untested' only when TeachingAgent actually taught (never assume understanding)
        executed_agents = {
            h.get("agent")
            for h in (result_state.get("agent_execution_history") or [])
            if isinstance(h, dict)
        }
        if "teaching_agent" in executed_agents and result_state.get("teaching_strategy"):
            try:
                from backend.app.services.personal_memory_service import PersonalTeacherMemoryService

                await PersonalTeacherMemoryService.record_teaching_delivery(
                    db,
                    student_id=current_student.id,
                    strategy_name=str(result_state["teaching_strategy"]),
                    topic_id=topic.id if topic else result_state.get("active_topic_id"),
                    topic_title=topic.chapter_title if topic else result_state.get("active_topic_name"),
                    goal_title=(result_state.get("learning_goal_state") or {}).get("title")
                    or result_state.get("learning_goal"),
                    understanding_check_pending=True,
                    now=now,
                )
            except Exception:
                pass
        turn = ConversationTurn(
            id=turn_id,
            session_id=session.id,
            student_id=current_student.id,
            role="tutor",
            agent_name=active_agent,
            user_input=req.user_message,
            agent_response=final_reply,
            spoken_response=speech_text,
            intent=workflow,
            token_usage_json=token_usage_json_str,
            created_at=now,
        )
        db.add(turn)

        # 8. Multi-turn Quiz State Persistence & Evaluation Recording
        eval_res = result_state.get("evaluation_result")
        already_answered = False

        # If an active question was evaluated, record student answer and evaluation
        if pending_row and eval_res:
            active_qq, active_q = pending_row
            evaluated_topic_id = active_q.topic_id

            # Defense-in-depth: Never persist an evaluation if there is an explicit topic mismatch
            if topic and topic.id != evaluated_topic_id:
                import logging
                logging.getLogger("uvicorn.error").error(
                    "Cross-topic evaluation blocked at persistence boundary: "
                    "question topic %s != request topic %s",
                    evaluated_topic_id,
                    topic.id,
                )
                active_q.status = "abandoned"
                session.active_quiz_id = None
                session.active_question_id = None
            else:
                # Check for duplicate answer submission
                dup_check_stmt = select(StudentAnswer).where(
                    StudentAnswer.question_id == active_qq.id,
                    StudentAnswer.student_id == current_student.id,
                )
                existing_ans = (await db.execute(dup_check_stmt)).scalar_one_or_none()
                if existing_ans:
                    already_answered = True
                else:
                    student_ans = StudentAnswer(
                        id=f"ans_{uuid.uuid4().hex[:12]}",
                        quiz_id=active_q.id,
                        question_id=active_qq.id,
                        student_id=current_student.id,
                        transcript=req.user_message,
                        audio_file_id=req.audio_file_id,
                        submitted_at=now,
                    )
                    db.add(student_ans)

                    eval_record = EvaluationResult(
                        id=f"eval_{uuid.uuid4().hex[:12]}",
                        answer_id=student_ans.id,
                        student_id=current_student.id,
                        is_correct=1 if eval_res.get("is_correct") else 0,
                        score=float(eval_res.get("score", 0.0)),
                        feedback_text=eval_res.get("feedback", ""),
                        misconceptions_json=json.dumps(eval_res.get("misconception")) if eval_res.get("misconception") else None,
                        evaluated_at=now,
                    )
                    db.add(eval_record)
                    await db.flush()

                    # Phase 6.4B / Phase M: Learner Misconception Engine (only on confident evidence)
                    eval_metrics_confident = should_persist_visual_evaluation_metrics(eval_res)
                    if not already_answered and evaluated_topic_id:
                        diag_misc = eval_res.get("misconception")
                        ev_score = float(eval_res.get("score", 0.0))
                        ev_correct = bool(eval_res.get("is_correct", False))
                        if should_persist_visual_misconception(eval_res) and diag_misc:
                            await LearnerMemoryService.record_or_update_misconception(
                                db=db,
                                student_id=current_student.id,
                                topic_id=evaluated_topic_id,
                                misconception_text=diag_misc,
                                student_answer_text=req.user_message,
                            )
                        elif eval_metrics_confident and ev_correct and ev_score >= 0.8:
                            await LearnerMemoryService.resolve_misconceptions_for_topic(
                                db=db,
                                student_id=current_student.id,
                                topic_id=evaluated_topic_id,
                                resolution_evidence=f"Turn {turn_id}: Demonstrated mastery with correct answer (score={ev_score:.2f})",
                            )

                    if eval_metrics_confident:
                        if not str(active_q.id).startswith("mock_"):
                            active_q.status = "completed"
                            active_q.score_percentage = float(eval_res.get("score", 0.0)) * 100.0

                        # Remediation lifecycle persistence & increment
                        is_correct = bool(eval_res.get("is_correct", False))
                        if is_correct:
                            # Successful demonstration: reset remediation retry counter
                            session.remediation_count = 0
                        else:
                            # Failed answer: increment remediation retry count exactly once
                            session.remediation_count += 1
                            if session.remediation_count >= 3 and not str(active_q.id).startswith("mock_"):
                                # Ceiling reached: stop automatic remediation follow-up questions
                                result_state["quiz_question"] = None
                                limit_note = (
                                    "\n\n---\n"
                                    "ℹ️ **పునశ్చరణ పరిమితి ముగిసింది (Remediation Limit Reached)**:\n"
                                    "మీరు ఈ అంశంపై గరిష్టంగా 3 పునశ్చరణ ప్రయత్నాలు పూర్తి చేసుకున్నారు. "
                                    "దయచేసి ప్రాథమిక పాఠ్యాంశాన్ని మళ్లీ పరిశీలించండి లేదా ఉపాధ్యాయుడి వివరణను రివైజ్ చేయండి. "
                                    "కొత్త అభ్యసన ప్రయత్నాన్ని ప్రారంభించడానికి సిద్ధంగా ఉన్నప్పుడు 'కొత్త ప్రయత్నం' అని చెప్పండి.\n\n"
                                    "(You have completed the maximum of 3 remediation retries for this concept. "
                                    "Please review the foundational lesson or teacher explanation. "
                                    "When ready for a fresh attempt, simply ask for a fresh attempt.)"
                                )
                                final_reply += limit_note
                                result_state["final_response"] = final_reply

                if str(active_q.id).startswith("mock_"):
                    from backend.app.services.exam_preparation_service import ExamPreparationService

                    next_mock = await ExamPreparationService.get_active_mock_exam(
                        db, student_id=current_student.id, now=now
                    )
                    if next_mock is not None and isinstance(next_mock.get("current_question"), dict):
                        cq = next_mock["current_question"]
                        session.active_quiz_id = active_q.id
                        session.active_question_id = cq["id"]
                        result_state["active_mock_exam"] = next_mock
                        result_state["quiz_question"] = {
                            **cq,
                            "is_practice_simulation": True,
                            "duration_minutes": next_mock.get("duration_minutes"),
                            "remaining_seconds": next_mock.get("remaining_seconds"),
                        }
                        rem_mins = max(1, (int(next_mock.get("remaining_seconds") or 0) + 59) // 60)
                        final_reply += (
                            f"\n\n---\n**Next Mock Question ({cq.get('question_number')}/{next_mock.get('questions_total')}, ⏱️ ~{rem_mins} min left):**\n"
                            f"{cq.get('question_text', '')}"
                        )
                        result_state["final_response"] = final_reply
                    else:
                        mock_fin = await ExamPreparationService.finish_mock_exam(
                            db,
                            student_id=current_student.id,
                            mock_id=active_q.id,
                            language=current_student.preferred_language,
                            now=now,
                        )
                        session.active_quiz_id = None
                        session.active_question_id = None
                        result_state["active_mock_exam"] = mock_fin
                        result_state["quiz_question"] = None
                        final_reply += (
                            f"\n\n---\n### 🏁 Mock Practice Complete ({mock_fin.get('correct_count')}/{mock_fin.get('questions_total')} correct, "
                            f"Score: {mock_fin.get('score_percentage')}%)\n"
                            f"{(mock_fin.get('mistake_analysis') or {}).get('student_summary', '')}\n\n"
                            f"{(mock_fin.get('exam_readiness') or {}).get('student_summary', '')}"
                        )
                        result_state["final_response"] = final_reply
                else:
                    # Clear session active question unless a fresh question was generated in this turn
                    session.active_quiz_id = None
                    session.active_question_id = None

        # Check if student explicitly cancelled active quiz
        elif pending_row and result_state.get("quiz_question") is None and "రద్దు చేయబడింది" in final_reply:
            active_qq, active_q = pending_row
            active_q.status = "abandoned"
            session.active_quiz_id = None
            session.active_question_id = None
            session.remediation_count = 0

        # Phase K: If MasterOrchestrator queued a conversational timed mock simulation, persist it cleanly
        pending_mock_req = result_state.get("_pending_mock_request")
        if (
            isinstance(pending_mock_req, dict)
            and workflow == WorkflowType.QUIZ_GENERATION.value
            and not pending_row
        ):
            try:
                from backend.app.services.exam_preparation_service import ExamPreparationService

                mock_state = await ExamPreparationService.create_timed_mock_exam(
                    db,
                    current_student,
                    scope=str(pending_mock_req.get("scope") or "full_syllabus"),
                    subject_hint=pending_mock_req.get("subject_hint"),
                    topic_id=pending_mock_req.get("topic_id") or (topic.id if topic else None),
                    language=current_student.preferred_language,
                    now=now,
                )
                cq = mock_state.get("current_question") or {}
                if cq.get("id"):
                    session.active_quiz_id = mock_state["mock_id"]
                    session.active_question_id = cq["id"]
                    result_state["active_mock_exam"] = mock_state
                    result_state["quiz_question"] = {
                        **cq,
                        "is_practice_simulation": True,
                        "duration_minutes": mock_state.get("duration_minutes"),
                        "remaining_seconds": mock_state.get("remaining_seconds"),
                    }
                    final_reply = (
                        f"### 📝 టైమ్డ్ ప్రాక్టీస్ మాక్ పరీక్ష (Timed Practice Mock — Q{cq.get('question_number', 1)}/{mock_state.get('questions_total', 1)}, ⏱️ {mock_state.get('duration_minutes')} min)\n"
                        f"*Practice simulation aligned to your syllabus (no official board pattern assumed).*\n\n"
                        f"**{cq.get('topic_title', 'Syllabus')}:** {cq.get('question_text', '')}\n\n"
                        f"*Hint:* {cq.get('hint', '')}"
                    )
                    result_state["final_response"] = final_reply
                    is_fresh_quiz = False
            except Exception:
                pass

        # If a fresh question was generated (either via QUIZ_GENERATION or follow-up in EVALUATION_REMEDIATION_AND_QUIZ)
        fresh_q_data = result_state.get("quiz_question")
        is_fresh_quiz = False
        if result_state.get("active_mock_exam") is not None:
            fresh_q_data = None
        if fresh_q_data and isinstance(fresh_q_data, dict) and session.remediation_count < 3:
            if not pending_row:
                is_fresh_quiz = True
            elif workflow == WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value and fresh_q_data.get("question_text") != pending_row[0].question_text:
                is_fresh_quiz = True
            elif fresh_q_data.get("id") is None and workflow == WorkflowType.QUIZ_GENERATION.value:
                is_fresh_quiz = True

        if is_fresh_quiz and fresh_q_data:
            new_qq_id: Optional[str] = None
            new_quiz_id: Optional[str] = None
            if topic is not None:
                new_quiz_id = f"quiz_{uuid.uuid4().hex[:12]}"
                new_quiz = Quiz(
                    id=new_quiz_id,
                    session_id=session.id,
                    student_id=current_student.id,
                    topic_id=topic.id,
                    difficulty=fresh_q_data.get("difficulty", "medium"),
                    score_percentage=0.0,
                    status="in_progress",
                    created_at=now,
                )
                db.add(new_quiz)

                new_qq_id = f"qq_{uuid.uuid4().hex[:12]}"
                new_qq = QuizQuestion(
                    id=new_qq_id,
                    quiz_id=new_quiz.id,
                    student_id=current_student.id,
                    question_text=fresh_q_data.get("question_text", ""),
                    expected_answer=fresh_q_data.get("expected_answer", ""),
                    hint=fresh_q_data.get("hint", ""),
                    difficulty=fresh_q_data.get("difficulty", "medium"),
                )
                db.add(new_qq)

                session.active_quiz_id = new_quiz.id
                session.active_question_id = new_qq.id

                # Inject IDs into response object
                fresh_q_data["id"] = new_qq_id
                fresh_q_data["quiz_id"] = new_quiz.id

            # Phase R: Persist student-scoped question provenance & assessment blueprint
            try:
                from backend.app.services.question_intelligence_service import (
                    AssessmentBlueprintBuilder,
                    QuestionProvenanceService,
                )

                bp_dict = fresh_q_data.get("blueprint") or result_state.get("assessment_blueprint")
                bp_id: Optional[str] = None
                if isinstance(bp_dict, dict):
                    bp_row = await AssessmentBlueprintBuilder.persist_blueprint(db, bp_dict)
                    bp_id = bp_row.id

                await QuestionProvenanceService.record_provenance(
                    db,
                    student_id=current_student.id,
                    question_text=fresh_q_data.get("question_text", ""),
                    question_id=new_qq_id,
                    quiz_id=new_quiz_id,
                    blueprint_id=bp_id,
                    document_id=bp_dict.get("source_document_id") if isinstance(bp_dict, dict) else None,
                    topic_id=topic.id if topic else None,
                    origin_type=str(fresh_q_data.get("origin_type") or "generated_llm"),
                    question_format=str(fresh_q_data.get("question_format") or "short_answer"),
                    cognitive_level=str(fresh_q_data.get("cognitive_level") or "understand"),
                    difficulty=str(fresh_q_data.get("difficulty") or "medium"),
                    quality_report=fresh_q_data.get("quality_report") or result_state.get("question_quality_audit"),
                    provenance_version=1,
                    reuse_eligible=True,
                )
            except Exception:
                pass

        # 9. Cumulative Topic Mastery Update
        # Persist updated mastery ONLY after valid, OCR-confident evaluation and not on duplicate submission
        perf_data = result_state.get("performance_analysis")
        if eval_res and perf_data and not already_answered and should_persist_visual_evaluation_metrics(eval_res):
            # Strictly attribute mastery update to evaluated question's topic
            target_topic_id = active_q.topic_id if pending_row else (topic.id if topic else None)

            # Defense-in-depth: Never write mastery to a topic different from evaluated question's topic
            if target_topic_id and (not topic or not pending_row or topic.id == active_q.topic_id):
                new_mastery = float(perf_data.get("new_mastery", current_mastery))
                has_active_misc = len(
                    await LearnerMemoryService.get_active_misconceptions(db, current_student.id, target_topic_id)
                ) > 0
                await LearnerMemoryService.upsert_learning_progress(
                    db=db,
                    student_id=current_student.id,
                    topic_id=target_topic_id,
                    new_mastery=new_mastery,
                    score=float(eval_res.get("score", 0.0)),
                    is_correct=bool(eval_res.get("is_correct", False)),
                    has_active_misconceptions=has_active_misc,
                    now=now,
                )
                ms_rec = await AutonomousGoalService.reconcile_milestone_progress(
                    db,
                    student_id=current_student.id,
                    evaluated_topic_id=target_topic_id,
                    now=now,
                )
                refreshed_goal = await AutonomousGoalService.build_goal_progress_summary(
                    db,
                    student_id=current_student.id,
                    now=now,
                )
                if refreshed_goal is not None:
                    result_state["learning_goal_state"] = refreshed_goal

                try:
                    from backend.app.services.learning_runtime_service import LearningRuntimeService

                    await LearningRuntimeService.emit_and_process_event(
                        db,
                        student_id=current_student.id,
                        event_type="quiz_evaluated",
                        idempotency_key=f"quiz_evaluated:{turn_id}",
                        topic_id=target_topic_id,
                        payload={
                            "is_correct": bool(eval_res.get("is_correct", False)),
                            "score": float(eval_res.get("score", 0.0)),
                            "topic_title": result_state.get("active_topic_name"),
                        },
                        now=now,
                    )
                    if should_persist_visual_misconception(eval_res) and (not eval_res.get("is_correct", False) or float(eval_res.get("score", 0.0)) < 0.6):
                        await LearningRuntimeService.emit_and_process_event(
                            db,
                            student_id=current_student.id,
                            event_type="misconception_detected",
                            idempotency_key=f"misconception:{turn_id}",
                            topic_id=target_topic_id,
                            payload={"topic_title": result_state.get("active_topic_name"), "occurrence_count": 2 if session.remediation_count >= 2 else 1},
                            now=now,
                        )
                    if ms_rec.get("updated_milestones"):
                        await LearningRuntimeService.emit_and_process_event(
                            db,
                            student_id=current_student.id,
                            event_type="milestone_completed",
                            idempotency_key=f"milestone_done:{target_topic_id}:{ms_rec['updated_milestones'][0]}",
                            topic_id=target_topic_id,
                            plan_id=(refreshed_goal or {}).get("plan_id"),
                            payload={"topic_title": result_state.get("active_topic_name")},
                            now=now,
                        )
                except Exception:
                    pass
                try:
                    from backend.app.services.personal_memory_service import PersonalTeacherMemoryService

                    ev_ok = bool(eval_res.get("is_correct", False))
                    ev_sc = float(eval_res.get("score", 0.0))
                    await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
                        db,
                        student_id=current_student.id,
                        topic_id=target_topic_id,
                        topic_title=result_state.get("active_topic_name"),
                        strategy_name=result_state.get("previous_teaching_strategy")
                        or result_state.get("teaching_strategy"),
                        is_correct=ev_ok,
                        score=ev_sc,
                        misconception=eval_res.get("misconception"),
                        misconception_resolved=bool(ev_ok and ev_sc >= 0.8),
                        understanding_check_passed=bool(ev_ok and ev_sc >= 0.7),
                        retention_verified=bool(is_rev_due and ev_ok),
                        mastery_delta=round(float(new_mastery) - float(current_mastery), 3),
                        now=now,
                    )
                    stag = result_state.get("stagnation_assessment") or {}
                    if stag.get("is_stagnant"):
                        from backend.app.services.learning_runtime_service import (
                            LearningRuntimeService,
                        )

                        alt_strat = stag.get("recommended_alternative_strategy") or "worked_example_scaffold"
                        await LearningRuntimeService.upsert_task(
                            db,
                            student_id=current_student.id,
                            task_type="revisit_weak_concept",
                            idempotency_key=f"stagnation:{target_topic_id}",
                            topic_id=target_topic_id,
                            title=f"Fresh approach for {result_state.get('active_topic_name') or 'this concept'}",
                            title_telugu=f"{result_state.get('active_topic_name') or 'ఈ అంశం'} కోసం కొత్త విధానం",
                            reason=f"Longitudinal checks suggest trying {alt_strat.replace('_', ' ')} with targeted practice.",
                            priority=88,
                            metadata={"stagnation_intervention": True, "strategy": alt_strat},
                            now=now,
                        )
                except Exception:
                    pass

        # 10. Commit boundary goal proposal / confirmation prepared during read-only graph execution
        pending_confirm_id = result_state.get("_pending_goal_confirm_id")
        pending_goal_prop = result_state.get("_pending_goal_proposal")
        if pending_confirm_id:
            conf_plan = await AutonomousGoalService.confirm_goal(
                db,
                student_id=current_student.id,
                plan_id=str(pending_confirm_id),
            )
            refreshed_goal = await AutonomousGoalService.build_goal_progress_summary(
                db,
                student_id=current_student.id,
                now=now,
            )
            if refreshed_goal is not None:
                result_state["learning_goal_state"] = refreshed_goal
            if conf_plan is not None:
                try:
                    from backend.app.services.learning_runtime_service import LearningRuntimeService

                    ms = (refreshed_goal or {}).get("focus_milestone") or (refreshed_goal or {}).get("next_milestone")
                    await LearningRuntimeService.emit_and_process_event(
                        db,
                        student_id=current_student.id,
                        event_type="goal_confirmed",
                        idempotency_key=f"goal_confirmed:{conf_plan.id}",
                        plan_id=conf_plan.id,
                        topic_id=ms.get("topic_id") if isinstance(ms, dict) else None,
                        payload={"goal_title": conf_plan.title, "awaiting_confirmation": False},
                        now=now,
                    )
                except Exception:
                    pass
        elif isinstance(pending_goal_prop, dict) and pending_goal_prop.get("title"):
            prop_res = await AutonomousGoalService.propose_or_create_goal(
                db,
                current_student,
                title=str(pending_goal_prop["title"]),
                target_days=int(pending_goal_prop.get("target_days") or 7),
                explicit_topic_id=pending_goal_prop.get("explicit_topic_id"),
                topic_hint=pending_goal_prop.get("topic_hint"),
                auto_confirm=bool(pending_goal_prop.get("auto_confirm", False)),
                now=now,
            )
            refreshed_goal = await AutonomousGoalService.build_goal_progress_summary(
                db,
                student_id=current_student.id,
                now=now,
            )
            if refreshed_goal is not None:
                result_state["learning_goal_state"] = refreshed_goal
            if prop_res.get("plan") is not None:
                try:
                    from backend.app.services.learning_runtime_service import LearningRuntimeService

                    p = prop_res["plan"]
                    ms = (refreshed_goal or {}).get("focus_milestone") or (refreshed_goal or {}).get("next_milestone")
                    ev_type = "goal_confirmed" if p.status == "active" else "goal_created"
                    await LearningRuntimeService.emit_and_process_event(
                        db,
                        student_id=current_student.id,
                        event_type=ev_type,
                        idempotency_key=f"{ev_type}:{p.id}",
                        plan_id=p.id,
                        topic_id=ms.get("topic_id") if isinstance(ms, dict) else None,
                        payload={"goal_title": p.title, "awaiting_confirmation": p.status == "paused"},
                        now=now,
                    )
                except Exception:
                    pass

        commit_attempted = True
        await safe_commit_audio_artifacts_batch(
            db=db,
            artifacts=created_artifacts,
            storage_dir=STORAGE_DIR,
            storage_provider=storage_provider,
        )
    except IntegrityError as integrity_err:
        if created_files:
            await cleanup_created_audio_files(
                created_files=created_files,
                storage_dir=STORAGE_DIR,
                original_err=integrity_err,
                storage_provider=storage_provider,
            )
        await db.rollback()
        # Concurrency race handling strictly for verified duplicate quiz answer submission
        if (
            is_duplicate_answer_unique_violation(integrity_err)
            and active_question_id_str
            and student_id_str
        ):
            winning_ans_res = await db.execute(
                select(StudentAnswer).where(
                    StudentAnswer.question_id == active_question_id_str,
                    StudentAnswer.student_id == student_id_str,
                )
            )
            winning_ans = winning_ans_res.scalar_one_or_none()
            if winning_ans:
                eval_stmt = select(EvaluationResult).where(
                    EvaluationResult.answer_id == winning_ans.id
                )
                winning_eval = (await db.execute(eval_stmt)).scalar_one_or_none()
                winning_eval_dict = None
                winning_response_text = final_reply
                if winning_eval:
                    winning_response_text = winning_eval.feedback_text or final_reply
                    winning_eval_dict = {
                        "is_correct": bool(winning_eval.is_correct),
                        "score": winning_eval.score,
                        "feedback": winning_eval.feedback_text,
                        "misconception": json.loads(winning_eval.misconceptions_json) if winning_eval.misconceptions_json else None,
                    }

                return TutorTurnResponse(
                    session_id=session_id_str,
                    turn_id=turn_id,
                    workflow=workflow,
                    active_agent=active_agent,
                    response_text=winning_response_text,
                    structured_content=structured_content,
                    speech_text=winning_response_text,
                    quiz_question=result_state.get("quiz_question"),
                    evaluation_result=winning_eval_dict or result_state.get("evaluation_result"),
                    performance_analysis=result_state.get("performance_analysis"),
                    audio_url=None,
                    audio_sections=None,
                )
        raise
    except (Exception, asyncio.CancelledError) as err:
        if not commit_attempted and created_files:
            await cleanup_created_audio_files(
                created_files=created_files,
                storage_dir=STORAGE_DIR,
                original_err=err,
                storage_provider=storage_provider,
            )
        raise

    eff_lang = learner_prefs.get("preferred_language") or current_student.preferred_language
    has_img_flag = bool(
        isinstance(result_state.get("multimodal_context"), dict)
        and result_state["multimodal_context"].get("has_image")
    )
    companion_context = build_turn_companion_context(
        result_state,
        language=eff_lang,
        has_image_attachment=has_img_flag,
    )

    return TutorTurnResponse(
        session_id=session.id,
        turn_id=turn.id,
        workflow=workflow,
        active_agent=active_agent,
        response_text=final_reply,
        structured_content=structured_content,
        speech_text=speech_text,
        quiz_question=result_state.get("quiz_question"),
        evaluation_result=result_state.get("evaluation_result"),
        performance_analysis=perf_data,
        audio_url=audio_url,
        audio_sections=audio_sections,
        active_topic_id=topic.id if topic else result_state.get("active_topic_id"),
        active_topic_name=topic.chapter_title if topic else result_state.get("active_topic_name"),
        companion_context=companion_context,
    )
