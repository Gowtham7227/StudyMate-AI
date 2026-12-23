"""
Proactive Tutor & Agent-First Companion Context Service (Phase D).

Computes deterministic, student-scoped proactive recommendations, unfinished
activity detection, and contextual UI guidance using Phase C1 Knowledge Profiles,
Phase C2 Adaptive Recommendations, and LearnerMemoryService—with zero extra LLM calls.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.conversation import ConversationSession
from backend.app.db.models.quiz import Quiz, QuizQuestion
from backend.app.db.models.student import Student
from backend.app.db.models.study_plan import StudyMilestone, StudyPlan
from backend.app.services.adaptive_learning_engine import AdaptiveLearningEngine
from backend.app.services.autonomous_goal_service import AutonomousGoalService
from backend.app.services.knowledge_profile_service import KnowledgeProfileService
from backend.app.services.learner_memory_service import LearnerMemoryService


def _is_telugu(language: Optional[str]) -> bool:
    return bool(language and language.lower().startswith("te"))


async def build_companion_brief(
    session: AsyncSession,
    *,
    student: Student,
    active_topic_id: Optional[str] = None,
    now: Optional[datetime] = None,
    telemetry_sink: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Build a strictly student-isolated, zero-LLM proactive greeting and next-step
    brief when the student opens their AI companion workspace.
    """
    ref_now = now or datetime.now(timezone.utc)
    lang_pref = student.preferred_language or "te-IN"
    from backend.app.services.proactive_companion_engine import (
        decide_proactive_intervention,
        detect_proactive_opportunities,
        get_proactive_feedback_summary,
        get_student_proactive_preferences,
        record_proactive_decision_telemetry,
    )

    prefs = await get_student_proactive_preferences(
        session,
        student_id=student.id,
        fallback_language=lang_pref,
        now=ref_now,
    )
    feedback_summary = await get_proactive_feedback_summary(
        session,
        student_id=student.id,
    )
    eff_lang = prefs.get("preferred_language") or lang_pref
    te = _is_telugu(eff_lang)

    # 1. Check for unfinished quiz within last 24h (strictly scoped by student_id)
    pending_activity: Optional[Dict[str, Any]] = None
    open_quiz_stmt = (
        select(Quiz, QuizQuestion)
        .join(QuizQuestion, QuizQuestion.quiz_id == Quiz.id)
        .where(
            Quiz.student_id == student.id,
            QuizQuestion.student_id == student.id,
            Quiz.status == "in_progress",
        )
        .order_by(desc(Quiz.created_at))
        .limit(1)
    )
    open_row = (await session.execute(open_quiz_stmt)).first()
    if open_row is not None:
        quiz_obj, qq_obj = open_row
        created_at = quiz_obj.created_at
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        if (ref_now - created_at).total_seconds() <= 86400.0:
            pending_activity = {
                "type": "unfinished_quiz",
                "session_id": quiz_obj.session_id,
                "quiz_id": quiz_obj.id,
                "question_id": qq_obj.id,
                "topic_id": quiz_obj.topic_id,
                "difficulty": quiz_obj.difficulty,
                "question_preview": qq_obj.question_text[:180],
            }

    # 2. Recent session context (student-scoped)
    recent_sess_stmt = (
        select(ConversationSession)
        .where(ConversationSession.student_id == student.id)
        .order_by(desc(ConversationSession.started_at))
        .limit(1)
    )
    recent_sess = (await session.execute(recent_sess_stmt)).scalar_one_or_none()

    # 3. Knowledge Profile & Adaptive Recommendation (C1 + C2, strictly student-scoped)
    kp = await KnowledgeProfileService.build_student_knowledge_profile(
        session=session,
        student_id=student.id,
        active_topic_id=active_topic_id or (pending_activity["topic_id"] if pending_activity else None),
        now=ref_now,
    )
    rec, _, _ = await AdaptiveLearningEngine.recommend_for_quiz(
        session=session,
        student_id=student.id,
        explicit_topic_id=active_topic_id,
        knowledge_profile=kp,
        allow_personalized_topic_selection=True,
        language=eff_lang,
        now=ref_now,
    )

    # 4. Active / proposed Autonomous Learning Goal & Upcoming Milestone (student-scoped)
    goal_summary = await AutonomousGoalService.build_goal_progress_summary(
        session=session,
        student_id=student.id,
        knowledge_profile=kp,
        now=ref_now,
    )
    next_milestone = None
    if goal_summary and (goal_summary.get("focus_milestone") or goal_summary.get("next_milestone")):
        fm = goal_summary.get("focus_milestone") or goal_summary.get("next_milestone")
        next_milestone = {
            "topic_id": fm.get("topic_id"),
            "topic_title": fm.get("topic_title"),
            "scheduled_date": fm.get("target_completion_date"),
        }
    else:
        milestone_stmt = (
            select(StudyMilestone, StudyPlan)
            .join(StudyPlan, StudyMilestone.plan_id == StudyPlan.id)
            .where(
                StudyPlan.student_id == student.id,
                StudyMilestone.student_id == student.id,
                StudyMilestone.is_completed == 0,
            )
            .order_by(StudyMilestone.sequence_order.asc())
            .limit(1)
        )
        ms_row = (await session.execute(milestone_stmt)).first()
        if ms_row is not None:
            ms_obj, _plan_obj = ms_row
            next_milestone = {
                "topic_id": ms_obj.topic_id,
                "scheduled_date": ms_obj.target_completion_date.isoformat() if ms_obj.target_completion_date else None,
            }

    # 5. Compose proactive next-action decision and friendly bilingual greeting
    totals = kp.get("totals") or {}
    weak_topics = kp.get("weak_topics") or []
    revision_topics = kp.get("revision_due_topics") or []
    rep_miscs = kp.get("repeated_misconceptions") or []
    topics_started = int(totals.get("topics_started") or 0)
    evaluated_q = int(totals.get("total_evaluated_questions") or 0)

    safe_rec: Optional[Dict[str, Any]] = None
    if rec.topic_id:
        safe_rec = {
            "topic_id": rec.topic_id,
            "topic_title": rec.topic_title,
            "difficulty": rec.difficulty,
            "reason": rec.student_explanation,
            "evidence_confidence": rec.evidence_confidence,
            "evidence_level": rec.evidence_level,
            "revision_priority": rec.revision_priority,
        }

    nickname = student.nickname
    if pending_activity:
        action_type = "resume_quiz"
        target_topic_id = pending_activity.get("topic_id") or rec.topic_id
        target_topic_title = rec.topic_title or (recent_sess.active_topic if recent_sess else None) or "Active Chapter"
        greeting = (
            f"తిరిగి స్వాగతం {nickname}! మీరు {target_topic_title} లో ఒక ప్రశ్నను మధ్యలో ఆపారు — మనం అక్కడి నుండి కొనసాగిద్దామా?"
            if te
            else f"Welcome back, {nickname}! You have an unfinished question in {target_topic_title}. Ready to answer it or would you like a hint?"
        )
    elif rep_miscs or weak_topics:
        focus_entry = rep_miscs[0] if rep_miscs else weak_topics[0]
        target_topic_id = focus_entry.get("topic_id") or rec.topic_id
        target_topic_title = focus_entry.get("topic_title") or rec.topic_title or "Key Concept"
        action_type = "remediate_misconception" if rep_miscs else "weak_topic_practice"
        greeting = (
            f"నమస్కారం {nickname}! {target_topic_title} లోని కీలక భావనలను మనం కలిసి బలపరుచుకుందామా? నేను సులభంగా వివరిస్తాను."
            if te
            else f"Hi {nickname}! I noticed {target_topic_title} could use a quick reinforcement session. Want a step-by-step refresher or an easy practice question?"
        )
    elif revision_topics:
        rev_entry = revision_topics[0]
        target_topic_id = rev_entry.get("topic_id") or rec.topic_id
        target_topic_title = rev_entry.get("topic_title") or rec.topic_title or "Revision Topic"
        action_type = "spaced_revision"
        greeting = (
            f"స్వాగతం {nickname}! {target_topic_title} పునశ్చరణ సమయం వచ్చింది. ఒక చిన్న క్విజ్‌తో గుర్తు చేసుకుందామా?"
            if te
            else f"Welcome back, {nickname}! It is time for a quick review of {target_topic_title} to lock it into memory."
        )
    elif topics_started == 0 or evaluated_q < 3:
        action_type = "diagnostic_start"
        target_topic_id = rec.topic_id
        target_topic_title = rec.topic_title or "Syllabus Start"
        greeting = (
            f"నమస్కారం {nickname}! నేను మీ వ్యక్తిగత AI గురువును. మైక్‌తో మాట్లాడండి, ఫోటో అప్‌లోడ్ చేయండి లేదా {target_topic_title} తో ప్రారంభిద్దాం!"
            if te
            else f"Hello {nickname}! I'm your personal AI tutor. Speak, type, or snap a textbook photo—or let's start with a quick diagnostic check in {target_topic_title}."
        )
    else:
        action_type = "adaptive_progression"
        target_topic_id = rec.topic_id
        target_topic_title = rec.topic_title or "Next Challenge"
        greeting = (
            f"శభాష్ {nickname}! మీరు మంచి ప్రగతి సాధిస్తున్నారు. {target_topic_title} లో తదుపరి స్థాయికి వెళ్దామా?"
            if te
            else f"Great momentum, {nickname}! You're making steady progress. Ready to explore or test yourself on {target_topic_title}?"
        )

    suggested_prompts: List[Dict[str, str]] = []
    if pending_activity:
        suggested_prompts.append(
            {
                "id": "hint_pending",
                "label": "💡 సూచన ఇవ్వండి" if te else "💡 Give me a hint",
                "prompt": "Can you give me a hint for this question?" if not te else "ఈ ప్రశ్నకు ఒక చిన్న సూచన ఇవ్వండి.",
                "topic_id": target_topic_id or "",
                "action_type": "hint",
            }
        )
    if target_topic_title:
        suggested_prompts.append(
            {
                "id": "explain_focus",
                "label": f"📖 {target_topic_title} వివరించండి" if te else f"📖 Explain {target_topic_title}",
                "prompt": f"Explain {target_topic_title} step by step." if not te else f"{target_topic_title} గురించి దశలవారీగా వివరించండి.",
                "topic_id": target_topic_id or "",
                "action_type": "explain",
            }
        )
        suggested_prompts.append(
            {
                "id": "adaptive_quiz",
                "label": f"❓ {target_topic_title} క్విజ్" if te else f"❓ Quiz me on {target_topic_title}",
                "prompt": f"Quiz me on {target_topic_title}." if not te else f"{target_topic_title} పై నాకు ఒక క్విజ్ ప్రశ్న ఇవ్వండి.",
                "topic_id": target_topic_id or "",
                "action_type": "quiz",
            }
        )
    suggested_prompts.append(
        {
            "id": "study_plan",
            "label": "📅 నా ప్రగతి & ప్లాన్" if te else "📅 Review my progress",
            "prompt": "How am I doing in my studies?" if not te else "నా అభ్యాస ప్రగతి ఎలా ఉంది?",
            "topic_id": target_topic_id or "",
            "action_type": "progress",
        }
    )

    synced_tasks: List[Dict[str, Any]] = []
    try:
        from backend.app.services.learning_runtime_service import (
            LearningRuntimeService,
            serialize_task_for_student,
        )

        synced = await LearningRuntimeService.sync_student_learning_tasks(
            session,
            student_id=student.id,
            knowledge_profile=kp,
            goal_summary=goal_summary,
            now=ref_now,
        )
        synced_tasks = [
            serialize_task_for_student(t, language=eff_lang) for t in synced[:4]
        ]
    except Exception:
        synced_tasks = []

    continuity_summary: Optional[Dict[str, Any]] = None
    try:
        from backend.app.services.personal_memory_service import PersonalTeacherMemoryService

        await PersonalTeacherMemoryService.expire_stale_memories(
            session, student_id=student.id, now=ref_now
        )
        continuity_summary = await PersonalTeacherMemoryService.build_companion_continuity_summary(
            session,
            student_id=student.id,
            knowledge_profile=kp,
            goal_summary=goal_summary,
            pending_activity=pending_activity,
            adaptive_rec=safe_rec,
            language=eff_lang,
            now=ref_now,
        )
    except Exception:
        continuity_summary = None

    learning_objective: Optional[Dict[str, Any]] = None
    try:
        from backend.app.services.learning_orchestration_service import (
            compute_student_learning_orchestration,
        )

        full_obj = await compute_student_learning_orchestration(
            session,
            student_id=student.id,
            active_topic_id=target_topic_id,
            active_topic_name=target_topic_title,
            knowledge_profile=kp,
            goal_summary=goal_summary,
            language=eff_lang,
            now=ref_now,
        )
        nba = full_obj.get("next_best_action") or {}
        stag = full_obj.get("stagnation_assessment") or {}
        learning_objective = {
            "objective_title": full_obj.get("objective_title"),
            "goal_status": full_obj.get("goal_status"),
            "completed_milestones": full_obj.get("completed_milestones", 0),
            "total_milestones": full_obj.get("total_milestones", 0),
            "next_action_type": nba.get("action_type"),
            "next_action_label": nba.get("action_label"),
            "target_topic_id": nba.get("target_topic_id"),
            "target_topic_title": nba.get("target_topic_title"),
            "responsible_agent": nba.get("responsible_agent"),
            "reason": nba.get("reason"),
            "is_stagnant": bool(stag.get("is_stagnant")),
            "revision_count": len(full_obj.get("revision_queue") or []),
        }
    except Exception:
        learning_objective = None

    raw_outcome_report: Optional[Dict[str, Any]] = None
    outcome_summary: Optional[Dict[str, Any]] = None
    try:
        from backend.app.services.learning_outcome_service import LearningOutcomeService

        out_report = await LearningOutcomeService.build_student_outcome_report(
            session,
            student_id=student.id,
            knowledge_profile=kp,
            language=eff_lang,
            now=ref_now,
        )
        raw_outcome_report = out_report
        out_totals = out_report.get("totals") or {}
        outcome_summary = {
            "demonstrated_count": int(out_totals.get("demonstrated_count") or 0),
            "retained_count": int(out_totals.get("retained_count") or 0),
            "transfer_verified_count": int(out_totals.get("transfer_verified_count") or 0),
            "needs_practice_count": int(out_totals.get("needs_practice_count") or 0),
            "unverified_evidence_count": int(out_totals.get("unverified_evidence_count") or 0),
            "summary_text": out_report.get("student_summary"),
        }
    except Exception:
        raw_outcome_report = None
        outcome_summary = None

    raw_exam_readiness: Optional[Dict[str, Any]] = None
    exam_readiness_summary: Optional[Dict[str, Any]] = None
    active_mock_exam: Optional[Dict[str, Any]] = None
    try:
        from backend.app.services.exam_preparation_service import ExamPreparationService

        active_mock_exam = await ExamPreparationService.get_active_mock_exam(
            session, student_id=student.id, now=ref_now
        )
        rd = await ExamPreparationService.compute_exam_readiness(
            session,
            student_id=student.id,
            knowledge_profile=kp,
            language=eff_lang,
            now=ref_now,
        )
        raw_exam_readiness = rd
        rd_counts = rd.get("counts") or {}
        exam_readiness_summary = {
            "readiness_band": rd.get("readiness_band"),
            "evaluated_topics": int(rd_counts.get("evaluated_topics") or 0),
            "total_syllabus_topics": int(rd_counts.get("total_syllabus_topics") or 0),
            "unassessed_topics": int(rd_counts.get("unassessed_topics") or 0),
            "summary_text": rd.get("student_summary"),
        }
    except Exception:
        raw_exam_readiness = None
        exam_readiness_summary = None
        active_mock_exam = None

    opportunities = detect_proactive_opportunities(
        student_id=student.id,
        knowledge_profile=kp,
        goal_summary=goal_summary,
        pending_activity=pending_activity,
        active_mock_exam=active_mock_exam,
        open_tasks=synced_tasks,
        exam_readiness=raw_exam_readiness,
        continuity_summary=continuity_summary,
        outcome_report=raw_outcome_report,
        feedback_summary=feedback_summary,
        now=ref_now,
    )
    proactive_decision = await decide_proactive_intervention(
        session,
        student_id=student.id,
        opportunities=opportunities,
        preferences=prefs,
        in_active_turn=False,
        language=eff_lang,
        now=ref_now,
    )
    record_proactive_decision_telemetry(
        telemetry_sink,
        student_id=student.id,
        decision=proactive_decision,
    )

    if proactive_decision["should_surface"]:
        max_tasks = int(proactive_decision.get("max_tasks_to_surface") or 2)
        proactive_tasks = synced_tasks[:max_tasks]
        prim = proactive_decision.get("primary_opportunity") or {}
        if prim.get("topic_id"):
            target_topic_id = prim["topic_id"]
        if prim.get("topic_title"):
            target_topic_title = prim["topic_title"]
        if prefs.get("preferred_interaction_mode") == "voice" and not pending_activity:
            greeting = (
                f"నమస్కారం {nickname}! మైక్ నొక్కి మాట్లాడండి — {prim.get('why_recommended') or ''}"
                if te
                else f"Hi {nickname}! Tap the mic whenever you're ready — {prim.get('why_recommended') or ''}"
            ).strip()
    else:
        proactive_tasks = []
        supp = proactive_decision.get("suppression_reason")
        if supp == "opted_out":
            action_type = "no_action"
            greeting = (
                f"నమస్కారం {nickname}! మీరు ఏదైనా అంశం అడగాలనుకుంటే చెప్పండి లేదా టైప్ చేయండి."
                if te
                else f"Hi {nickname}! Proactive reminders are paused—ask or speak whenever you'd like to learn."
            )
        elif supp == "quiet_period":
            action_type = "wait"
            greeting = (
                f"నమస్కారం {nickname}! ప్రస్తుతం ప్రశాంత సమయం (Quiet hours) ఉంది. మీరు అడిగినప్పుడు నేను సహాయం చేస్తాను."
                if te
                else f"Hi {nickname}! Quiet hours are active, so I won't interrupt. Ask whenever you're ready."
            )
        elif supp == "cooldown_respected":
            action_type = "wait"

    return {
        "student_id": student.id,
        "student_nickname": nickname,
        "preferred_language": eff_lang,
        "greeting": greeting,
        "proactive_action": {
            "action_type": action_type,
            "topic_id": target_topic_id,
            "topic_title": target_topic_title,
            "recommended_difficulty": rec.difficulty if rec else "easy",
            "reason": (
                (proactive_decision.get("primary_opportunity") or {}).get("why_recommended")
                if proactive_decision.get("should_surface") and proactive_decision.get("primary_opportunity")
                else (rec.student_explanation if rec else None)
            ),
        },
        "pending_activity": pending_activity,
        "adaptive_recommendation": safe_rec,
        "next_milestone": next_milestone,
        "active_goal": goal_summary,
        "proactive_tasks": proactive_tasks,
        "proactive_decision": proactive_decision,
        "proactive_preferences": {
            "proactive_opt_in": bool(prefs.get("proactive_opt_in", True)),
            "proactive_frequency": prefs.get("proactive_frequency", "balanced"),
            "preferred_interaction_mode": prefs.get("preferred_interaction_mode", "mixed"),
            "preferred_learning_window": prefs.get("preferred_learning_window", "anytime"),
            "quiet_hours_start": prefs.get("quiet_hours_start"),
            "quiet_hours_end": prefs.get("quiet_hours_end"),
            "timezone_offset_minutes": prefs.get("timezone_offset_minutes", 330),
            "revision_cadence_days": prefs.get("revision_cadence_days"),
            "allow_voice_checkins": bool(prefs.get("allow_voice_checkins", True)),
            "in_quiet_period": bool(prefs.get("in_quiet_period", False)),
            "preferred_language": eff_lang,
            "explanation_depth": prefs.get("explanation_depth", "standard"),
            "learning_style": prefs.get("learning_style", "concept_first"),
            "revision_style": prefs.get("revision_style", "spaced_quiz"),
        },
        "continuity_summary": continuity_summary,
        "learning_objective": learning_objective,
        "outcome_summary": outcome_summary,
        "exam_readiness_summary": exam_readiness_summary,
        "active_mock_exam": active_mock_exam,
        "knowledge_totals": {
            "topics_started": topics_started,
            "topics_strong": int(totals.get("topics_strong") or 0),
            "topics_weak": int(totals.get("topics_weak") or 0),
            "topics_revision_needed": int(totals.get("topics_revision_needed") or 0),
            "evaluated_questions": evaluated_q,
        },
        "recent_session": (
            {
                "session_id": recent_sess.id,
                "active_topic": recent_sess.active_topic,
                "active_subject": recent_sess.active_subject,
            }
            if recent_sess
            else None
        ),
        "suggested_prompts": suggested_prompts[:4],
    }


def build_turn_companion_context(
    result_state: Dict[str, Any],
    *,
    language: Optional[str] = None,
    has_image_attachment: bool = False,
) -> Dict[str, Any]:
    """
    Derive contextual agent-driven UI state and proactive follow-up actions from
    a completed LangGraph turn—with zero internal prompt/reasoning exposure.
    """
    workflow = str(result_state.get("workflow") or "DIRECT_TEACHING")
    eval_res = result_state.get("evaluation_result")
    quiz_q = result_state.get("quiz_question")
    topic_id = result_state.get("active_topic_id")
    topic_name = result_state.get("active_topic_name")
    te = _is_telugu(language)

    if workflow in ("QUIZ_GENERATION", "EVALUATION_REMEDIATION_AND_QUIZ") and quiz_q:
        ui_mode = "quiz"
    elif eval_res and not eval_res.get("is_correct", True):
        ui_mode = "remediation"
    elif eval_res:
        ui_mode = "evaluation"
    elif workflow == "CONCEPT_REMEDIATION":
        ui_mode = "revision"
    elif workflow in ("STUDY_PLANNING", "STUDY_PLANNING_WITH_MENTOR", "COLLABORATIVE_LEARNING"):
        ui_mode = "planning"
    elif workflow in ("STUDENT_MENTORSHIP", "PROGRESS_CHECK"):
        ui_mode = "mentorship"
    else:
        ui_mode = "explanation"

    # Sanitize adaptive recommendation (never forward internal_explanation)
    raw_rec = result_state.get("adaptive_recommendation")
    safe_rec = None
    if isinstance(raw_rec, dict) and raw_rec.get("difficulty"):
        safe_rec = {
            "topic_id": raw_rec.get("topic_id") or topic_id,
            "topic_title": raw_rec.get("topic_title") or topic_name,
            "difficulty": raw_rec.get("difficulty"),
            "reason": raw_rec.get("student_explanation"),
            "evidence_confidence": raw_rec.get("evidence_confidence"),
            "evidence_level": raw_rec.get("evidence_level"),
            "revision_priority": raw_rec.get("revision_priority"),
        }

    # Build contextual next-action suggestions
    suggested_actions: List[Dict[str, str]] = []
    if ui_mode == "quiz":
        proactive_followup = (
            "సమాధానాన్ని టైప్ చేయండి, మాట్లాడండి లేదా నోట్‌బుక్ ఫోటో పంపండి."
            if te
            else "Answer by voice, text, or snap a photo of your written solution."
        )
        suggested_actions.append(
            {
                "id": "hint_current",
                "label": "💡 సూచన అడగండి" if te else "💡 Ask for a hint",
                "prompt": "Please give me a hint without revealing the answer." if not te else "సమాధానం చెప్పకుండా ఒక సూచన ఇవ్వండి.",
                "action_type": "hint",
            }
        )
        suggested_actions.append(
            {
                "id": "cancel_quiz",
                "label": "📖 ముందుగా కాన్సెప్ట్ వివరించండి" if te else "📖 Explain concept first",
                "prompt": "cancel quiz",
                "action_type": "cancel_quiz",
            }
        )
    elif ui_mode in ("remediation", "revision"):
        proactive_followup = (
            f"{topic_name or 'ఈ అంశం'} పై మరొక సులభమైన ప్రశ్న ప్రయత్నిద్దామా?"
            if te
            else f"Ready to test this step again in {topic_name or 'this topic'}?"
        )
        suggested_actions.append(
            {
                "id": "practice_again",
                "label": "🎯 మళ్లీ అభ్యాసం చేయండి" if te else "🎯 Try an easy practice question",
                "prompt": f"Quiz me on {topic_name}." if topic_name and not te else "నాకు ఒక సులభమైన అభ్యాస ప్రశ్న ఇవ్వండి.",
                "action_type": "quiz",
            }
        )
    elif ui_mode == "evaluation":
        proactive_followup = (
            "బాగుంది! తదుపరి ప్రశ్నకు వెళ్దామా లేదా మరో ఉదాహరణ చూద్దామా?"
            if te
            else "Nice work! Ready for the next adaptive question or another example?"
        )
        suggested_actions.append(
            {
                "id": "next_quiz",
                "label": "➡️ తదుపరి ప్రశ్న" if te else "➡️ Next question",
                "prompt": f"Quiz me on {topic_name}." if topic_name and not te else "తదుపరి క్విజ్ ప్రశ్న ఇవ్వండి.",
                "action_type": "quiz",
            }
        )
    else:
        proactive_followup = (
            "ఇప్పుడు మీ అవగాహనను ఒక చిన్న క్విజ్‌తో పరీక్షించుకుందామా?"
            if te
            else "Want a quick adaptive check on this concept, or should we work another example?"
        )
        if topic_name:
            suggested_actions.append(
                {
                    "id": "check_understanding",
                    "label": f"❓ {topic_name} పై క్విజ్" if te else f"❓ Quick check on {topic_name}",
                    "prompt": f"Quiz me on {topic_name}." if not te else f"{topic_name} పై నాకు ఒక క్విజ్ ఇవ్వండి.",
                    "action_type": "quiz",
                }
            )
            suggested_actions.append(
                {
                    "id": "worked_example",
                    "label": "✏️ మరో ఉదాహరణ చూపండి" if te else "✏️ Show another worked example",
                    "prompt": f"Show another worked example for {topic_name}." if not te else f"{topic_name} కోసం మరో ఉదాహరణ చూపండి.",
                    "action_type": "example",
                }
            )

    raw_goal = result_state.get("learning_goal_state")
    safe_goal = None
    if isinstance(raw_goal, dict) and raw_goal.get("plan_id"):
        focus_ms = raw_goal.get("focus_milestone") or raw_goal.get("next_milestone")
        safe_goal = {
            "plan_id": raw_goal.get("plan_id"),
            "title": raw_goal.get("title"),
            "status": raw_goal.get("status"),
            "awaiting_confirmation": bool(raw_goal.get("awaiting_confirmation")),
            "completed_milestones": int(raw_goal.get("completed_milestones") or 0),
            "total_milestones": int(raw_goal.get("total_milestones") or 0),
            "next_action": raw_goal.get("next_action"),
            "focus_topic_id": focus_ms.get("topic_id") if isinstance(focus_ms, dict) else None,
            "focus_topic_title": focus_ms.get("topic_title") if isinstance(focus_ms, dict) else None,
        }

    self_eval = result_state.get("tutor_self_evaluation")
    strategy_adapted = bool(isinstance(self_eval, dict) and self_eval.get("switched"))
    raw_obj = result_state.get("learning_objective")
    safe_obj = None
    if isinstance(raw_obj, dict) and raw_obj.get("objective_title"):
        nba = raw_obj.get("next_best_action") or {}
        safe_obj = {
            "objective_title": raw_obj.get("objective_title"),
            "next_action_type": nba.get("action_type"),
            "next_action_label": nba.get("action_label"),
            "reason": nba.get("reason"),
            "responsible_agent": nba.get("responsible_agent"),
            "is_stagnant": bool((raw_obj.get("stagnation_assessment") or {}).get("is_stagnant")),
        }

    raw_mm = result_state.get("multimodal_context")
    safe_mm = None
    if isinstance(raw_mm, dict) and raw_mm.get("has_image"):
        safe_mm = {
            "visual_mode": raw_mm.get("visual_mode"),
            "handwriting_legibility": raw_mm.get("handwriting_legibility"),
            "ocr_uncertain": bool(raw_mm.get("ocr_uncertain")),
            "clarification_needed": bool(raw_mm.get("clarification_needed")),
            "first_error_step": raw_mm.get("first_error_step"),
            "omitted_steps": raw_mm.get("omitted_steps") or [],
        }

    p_ctx = result_state.get("proactive_context")
    if isinstance(p_ctx, dict) and (p_ctx.get("proactive_opt_in") is False or p_ctx.get("in_quiet_period")):
        if ui_mode not in ("quiz", "evaluation", "remediation"):
            proactive_followup = None
            suggested_actions = []

    return {
        "ui_mode": ui_mode,
        "active_topic_id": topic_id,
        "active_topic_name": topic_name,
        "has_image_attachment": has_image_attachment,
        "multimodal_context": safe_mm,
        "proactive_followup": proactive_followup,
        "adaptive_recommendation": safe_rec,
        "active_goal": safe_goal,
        "learning_objective": safe_obj,
        "active_mock_exam": result_state.get("active_mock_exam"),
        "outcome_stage": (
            (result_state.get("learning_outcome_profile") or {}).get("goal_achievement", {}).get("assurance_stage")
            if isinstance(result_state.get("learning_outcome_profile"), dict)
            else None
        ),
        "teaching_strategy": result_state.get("teaching_strategy"),
        "strategy_adapted": strategy_adapted,
        "suggested_actions": suggested_actions[:3],
    }
