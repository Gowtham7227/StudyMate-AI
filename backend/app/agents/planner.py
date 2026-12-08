from typing import Optional, Dict, Any
from backend.app.agents.state import (
    AgentState,
    WorkflowType,
    format_compact_knowledge_signals,
    record_agent_trace,
    resolve_student_tier_profile,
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

    def __init__(self, llm_service: Optional[object] = None):
        self.llm_service = llm_service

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

        rev_note = ""
        if state.get("is_revision_due"):
            rev_note = f" Spaced repetition revision is currently DUE for: {state.get('active_topic_name', 'current topic')}. Prioritize this topic in the schedule."

        topic_note = f" Active Topic: {state['active_topic_name']}." if state.get("active_topic_name") else ""
        knowledge_signals = format_compact_knowledge_signals(state)
        prompt = (
            f"Generate a daily study plan for {student_label}.{topic_note} "
            f"Preferred response language: {lang}. "
            f"Student request: {state.get('user_message', 'Plan my studies')}.{rev_note}"
            + (f"\n{knowledge_signals}" if knowledge_signals else "")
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
                state["final_response"] = res.content
                state["study_plan_output"] = {
                    "tier": tier,
                    "grade": grade,
                    "stream": stream,
                    "plan_text": res.content,
                }
                state["learning_plan"] = {
                    "tier": tier,
                    "grade": grade,
                    "stream": stream,
                    "plan_summary": res.content,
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
                state["final_response"] = default_plan
                state["study_plan_output"] = {
                    "tier": tier,
                    "grade": grade,
                    "stream": stream,
                    "plan_text": default_plan,
                }
                state["learning_plan"] = {
                    "tier": tier,
                    "grade": grade,
                    "stream": stream,
                    "plan_summary": default_plan,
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

        if state.get("workflow") not in (WorkflowType.COLLABORATIVE_LEARNING.value, WorkflowType.STUDY_PLANNING_WITH_MENTOR.value):
            state["is_terminal"] = True
        return state
