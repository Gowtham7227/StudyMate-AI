from typing import Optional, Dict, Any, List
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.state import (
    AgentState,
    WorkflowType,
    format_compact_knowledge_signals,
    format_personal_teacher_context,
    record_agent_handoff,
    record_agent_trace,
    record_autonomous_decision,
    resolve_student_tier_profile,
)
from backend.app.db.models.student import Student
from backend.app.services.autonomous_goal_service import (
    AutonomousGoalService,
    parse_goal_request,
)
from backend.app.services.llm_service import (
    invoke_llm_generate,
    resolve_task_model_preference,
)
from backend.app.services.token_observability import record_agent_llm_usage

_PLANNER_UNIVERSAL_PREFIX = """You are an expert Academic Study Planner.
Your mission is to produce a structured, realistic, and stress-free daily or weekly study schedule.
Key Rules:
1. Divide study blocks into 45-minute focused sessions followed by 10-minute breaks (Pomodoro technique)."""

_PLANNER_TIER_RULES: Dict[str, str] = {
    "school_primary": (
        "2. For Classes 1-5: Keep study blocks gentle and encouraging, prioritizing foundational arithmetic, "
        "curiosity-driven reading, and short daily practice."
    ),
    "school_secondary": (
        "2. For Classes 6-10: Prioritize foundational Mathematics and Science concepts, textbook exercises, "
        "and regular formula revision."
    ),
    "school_unspecified_grade": (
        "2. For Foundational Students (Grade Unspecified): Prioritize core Mathematics and Science fundamentals "
        "and steady practice without assuming a specific class level."
    ),
    "intermediate_mpc": (
        "2. For Intermediate MPC: Balance Mathematics, Physics, and Chemistry equally across problem-solving "
        "and derivation blocks."
    ),
    "intermediate_bipc": (
        "2. For Intermediate BiPC: Balance Biology (Botany/Zoology), Physics, and Chemistry equally across "
        "conceptual recall and quantitative blocks."
    ),
    "intermediate_unspecified_stream": (
        "2. For Higher-Secondary Students (Stream Unspecified): Balance core stream subjects evenly using "
        "active recall and practice blocks without assuming a specific specialization stream."
    ),
    "general_fallback": (
        "2. General Study Guidance (Tier Unspecified): Prioritize core syllabus concepts, daily revision, "
        "and balanced practice sessions without assuming grade or specialization."
    ),
}

_PLANNER_UNIVERSAL_SUFFIX = """3. Provide actionable daily milestones in clear, friendly Telugu and English.
4. Never recommend college or engineering curriculum."""


def build_planner_system_instruction(
    student_context: Optional[Dict[str, Any]] = None,
    state: Optional[AgentState] = None,
) -> str:
    """Build dynamic tier-specific study planner system instructions without leaking unrelated tiers."""
    profile = resolve_student_tier_profile(student_context, state)
    tier_rule = _PLANNER_TIER_RULES[profile["tier_key"]]
    return f"{_PLANNER_UNIVERSAL_PREFIX}\n{tier_rule}\n{_PLANNER_UNIVERSAL_SUFFIX}"


STUDY_PLANNER_SYSTEM_INSTRUCTION = build_planner_system_instruction(None)

class StudyPlanner:
    """
    Study Planner Agent:
    - Generates personalized study milestones and balanced schedules.
    - Adapts pacing according to student education tier.
    - Strictly enforces LLM budget limits before making external calls.
    """

    def __init__(
        self,
        llm_service: Optional[object] = None,
        db_session: Optional[AsyncSession] = None,
    ):
        self.llm_service = llm_service
        self.db_session = db_session

    async def _build_structured_goal_preview(self, state: AgentState) -> None:
        """
        Read-only milestone preview helper. When invoked inside create_agent_graph(),
        MasterOrchestrator has already hydrated `_pending_goal_proposal` and `learning_goal_state`
        so StudyPlanner never opens or touches db_session after orchestrator completes.
        """
        if state.get("_pending_goal_proposal") is not None:
            return
        student_id = state.get("student_id")
        if not self.db_session or not student_id:
            return
        try:
            from datetime import datetime, timedelta, timezone
            from sqlalchemy import desc
            from backend.app.db.models.study_plan import StudyPlan

            student = (
                await self.db_session.execute(select(Student).where(Student.id == student_id))
            ).scalar_one_or_none()
            if student is None:
                return

            parsed = parse_goal_request(state.get("user_message"))
            is_explicit_goal = bool(parsed.get("is_goal_request") or state.get("learning_goal"))
            goal_title = (
                state.get("learning_goal")
                or parsed.get("goal_title")
                or (f"Master {state['active_topic_name']}" if state.get("active_topic_name") else "Focused Study Plan")
            )
            target_days = int(state.get("_goal_target_days") or parsed.get("target_days") or 7)
            subject, topics = await AutonomousGoalService._find_aligned_topics_for_goal(
                self.db_session,
                student,
                explicit_topic_id=state.get("active_topic_id"),
                topic_hint=state.get("active_topic_name") or state.get("user_message") or goal_title,
            )
            if not subject or not topics:
                return

            ref_now = datetime.now(timezone.utc)
            bounded_days = max(1, min(90, target_days))
            milestones_preview: List[Dict[str, Any]] = []
            total_m = len(topics)
            for idx, t in enumerate(topics, start=1):
                day_offset = max(1, round((bounded_days * idx) / total_m))
                milestones_preview.append(
                    {
                        "sequence_order": idx,
                        "topic_id": t.id,
                        "topic_title": t.chapter_title,
                        "target_completion_date": (ref_now + timedelta(days=day_offset)).date().isoformat(),
                        "is_completed": False,
                    }
                )

            existing_summary = state.get("learning_goal_state")
            if is_explicit_goal:
                state["learning_goal"] = goal_title
                state["learning_objectives"] = [m["topic_title"] for m in milestones_preview]
                state["_pending_goal_proposal"] = {
                    "title": goal_title,
                    "target_days": bounded_days,
                    "explicit_topic_id": state.get("active_topic_id"),
                    "topic_hint": state.get("active_topic_name") or state.get("user_message"),
                    "auto_confirm": bool(state.get("_goal_auto_confirm", False)),
                }
                if not isinstance(existing_summary, dict):
                    state["learning_goal_state"] = {
                        "plan_id": "proposed",
                        "subject_id": subject.id,
                        "title": goal_title,
                        "status": "paused",
                        "awaiting_confirmation": True,
                        "completed_milestones": 0,
                        "total_milestones": len(milestones_preview),
                        "milestones": milestones_preview,
                    }
                record_autonomous_decision(
                    state,
                    agent_name="study_planner",
                    decision="proposed_learning_goal",
                    reason="Prepared curriculum-aligned learning milestones awaiting student confirmation",
                    evidence=f"milestones={len(milestones_preview)}",
                    requires_consent=True,
                )
            elif not isinstance(existing_summary, dict):
                state["learning_objectives"] = [m["topic_title"] for m in milestones_preview]
        except Exception:
            return

    async def execute(self, state: AgentState) -> AgentState:
        hops = state.get("hop_count", 0) + 1
        state["hop_count"] = hops
        state["current_agent"] = "study_planner"

        # Check LLM budget BEFORE making an LLM call
        call_count = state.get("llm_call_count", 0)
        max_budget = state.get("max_llm_budget", 1)
        if call_count >= max_budget:
            # Budget exhausted fallback
            fallback_plan = (
                "రోజూ 45 నిమిషాల వ్యవధిలో 3 సెషన్లు చదవండి (మొత్తం 2 గంటల 15 నిమిషాలు). "
                "ప్రతి సెషన్ తర్వాత 10 నిమిషాల విరామం తీసుకోండి. సబ్జెక్టుల వారీగా ఫార్ములాలు రోజూ రివైజ్ చేయండి."
            )
            state["final_response"] = fallback_plan
            state["study_plan_output"] = {"plan_text": fallback_plan}
            state["learning_plan"] = {"plan_summary": fallback_plan}
            if state.get("workflow") not in (WorkflowType.COLLABORATIVE_LEARNING.value, WorkflowType.STUDY_PLANNING_WITH_MENTOR.value):
                state["is_terminal"] = True
            record_agent_trace(
                state=state,
                agent_name="study_planner",
                outcome="budget_exhausted_fallback",
                handoff_reason="Budget limit reached; returned standard Pomodoro template",
            )
            return state

        student_ctx = state.get("student_context") or {}
        tier_profile = resolve_student_tier_profile(student_ctx, state)
        tier = tier_profile["education_level"]
        grade = tier_profile["grade_or_year"]
        stream = tier_profile["group_stream"]
        student_label = tier_profile["label"]
        lang = student_ctx.get("preferred_language") or state.get("preferred_language") or "te-IN"
        system_instruction = build_planner_system_instruction(student_ctx, state)

        await self._build_structured_goal_preview(state)
        goal_summary = state.get("learning_goal_state")
        if (
            isinstance(goal_summary, dict)
            and goal_summary.get("milestones")
            and state.get("_pending_goal_proposal") is not None
        ):
            ms_lines = "\n".join(
                f"{m['sequence_order']}. {m['topic_title']} (Target: {m.get('target_completion_date') or 'TBD'})"
                for m in goal_summary["milestones"]
            )
            consent_hint = (
                "\n\nNote: This proposed learning plan is awaiting student confirmation before activating."
                if goal_summary.get("awaiting_confirmation")
                else ""
            )
            milestone_block = f"\nVerified Syllabus Milestones ({goal_summary['title']}):\n{ms_lines}{consent_hint}"
        else:
            milestone_block = ""

        rev_note = ""
        if state.get("is_revision_due"):
            rev_note = f" Spaced repetition revision is currently DUE for: {state.get('active_topic_name', 'current topic')}. Prioritize this topic in the schedule."

        exam_prep_block = ""
        exam_plan = state.get("exam_preparation_plan")
        exam_rd = state.get("exam_readiness")
        if isinstance(exam_plan, dict) and exam_plan.get("prioritized_steps"):
            step_lines = "\n".join(
                f"- P{s['order']}: {s['topic_title']} [{s['activity_type']}] — {s['reason']}"
                for s in (exam_plan.get("prioritized_steps") or [])[:5]
            )
            rd_note = (
                f"Readiness={exam_rd.get('readiness_band')}; Evaluated={exam_rd.get('counts', {}).get('evaluated_topics', 0)}/{exam_rd.get('counts', {}).get('total_syllabus_topics', 0)}"
                if isinstance(exam_rd, dict)
                else ""
            )
            exam_prep_block = (
                f"\nExam Preparation Priority ({rd_note}, simulation only — no official board blueprint assumed):\n{step_lines}"
            )

        topic_note = f" Active Topic: {state['active_topic_name']}." if state.get("active_topic_name") else ""
        knowledge_signals = format_compact_knowledge_signals(state)
        planner_personal_ctx = format_personal_teacher_context(state, "study_planner", max_lines=3)
        prompt = (
            f"Generate a daily study plan for {student_label}.{topic_note} "
            f"Preferred response language: {lang}. "
            f"Student request: {state.get('user_message', 'Plan my studies')}.{rev_note}{milestone_block}{exam_prep_block}"
            + (f"\n{knowledge_signals}" if knowledge_signals else "")
            + (f"\n{planner_personal_ctx}" if planner_personal_ctx else "")
        )

        try:
            if self.llm_service:
                state["llm_call_count"] = call_count + 1
                preferred_model = resolve_task_model_preference(self.llm_service, "study_planner")
                res = await invoke_llm_generate(
                    self.llm_service,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=0.5,
                    preferred_model=preferred_model,
                )
                record_agent_llm_usage(
                    state,
                    agent_name="study_planner",
                    model=getattr(res, "model", None),
                    usage=getattr(res, "usage", None),
                    latency_ms=getattr(res, "latency_ms", None),
                    streamed=False,
                )
                state["final_response"] = (
                    f"{res.content}{milestone_block}" if milestone_block and goal_summary and goal_summary.get("awaiting_confirmation") else res.content
                )
                state["study_plan_output"] = {
                    "tier": tier,
                    "grade": grade,
                    "stream": stream,
                    "plan_text": state["final_response"],
                    "milestones": (goal_summary or {}).get("milestones", []),
                    "awaiting_confirmation": bool((goal_summary or {}).get("awaiting_confirmation")),
                }
                state["learning_plan"] = {
                    "tier": tier,
                    "grade": grade,
                    "stream": stream,
                    "plan_summary": state["final_response"],
                    "milestones": (goal_summary or {}).get("milestones", []),
                }
                record_agent_trace(
                    state=state,
                    agent_name="study_planner",
                    outcome="plan_formulated",
                    handoff_reason=f"Formulated personalized plan for {student_label}",
                )
            else:
                default_plan = (
                    f"45-Minute Block Plan for {student_label}:\n"
                    "1. Block 1 (45m): Concept study & core formula review.\n"
                    "2. Break (10m): Hydrate & relax eyes.\n"
                    "3. Block 2 (45m): Practice questions & problem solving.\n"
                    "4. Break (10m): Walk & reset.\n"
                    "5. Block 3 (30m): Flashcards & self-testing."
                )
                if milestone_block:
                    default_plan = f"### 🎯 Learning Goal Plan: {(goal_summary or {}).get('title', 'Study Plan')}\n{milestone_block.strip()}"
                if exam_prep_block:
                    default_plan += f"\n{exam_prep_block}"
                state["final_response"] = default_plan
                state["study_plan_output"] = {
                    "tier": tier,
                    "grade": grade,
                    "stream": stream,
                    "plan_text": default_plan,
                    "milestones": (goal_summary or {}).get("milestones", []),
                    "awaiting_confirmation": bool((goal_summary or {}).get("awaiting_confirmation")),
                }
                state["learning_plan"] = {
                    "tier": tier,
                    "grade": grade,
                    "stream": stream,
                    "plan_summary": default_plan,
                    "milestones": (goal_summary or {}).get("milestones", []),
                }
                record_agent_trace(
                    state=state,
                    agent_name="study_planner",
                    outcome="deterministic_template",
                    handoff_reason="No LLM service; returned default block plan template",
                )
        except Exception as e:
            state["error"] = f"StudyPlanner error: {e}"
            err_plan = (
                "ప్రస్తుతం స్టడీ ప్లాన్ సిద్ధం చేయడంలో సాంకేతిక సమస్య ఎదురైంది. "
                "దయచేసి రోజూ 45 నిమిషాల చొప్పున 2 సబ్జెక్టులు ప్రాక్టీస్ చేయండి."
            )
            state["final_response"] = err_plan
            record_agent_trace(
                state=state,
                agent_name="study_planner",
                outcome="error",
                error=str(e),
                handoff_reason="Exception caught during study planning",
            )

        wf = state.get("workflow")
        if wf == WorkflowType.COLLABORATIVE_LEARNING.value:
            record_agent_handoff(
                state,
                from_agent="study_planner",
                to_agent="teaching_agent",
                action="teach_milestone_concept",
                reason="Study plan milestones established; handing off to TeachingAgent",
                goal_topic_id=state.get("active_topic_id"),
            )
        elif wf == WorkflowType.STUDY_PLANNING_WITH_MENTOR.value:
            record_agent_handoff(
                state,
                from_agent="study_planner",
                to_agent="student_mentor",
                action="mentor_study_habits",
                reason="Study plan created; handing off to StudentMentor for encouragement",
                goal_topic_id=state.get("active_topic_id"),
            )
        else:
            state["is_terminal"] = True
        return state
