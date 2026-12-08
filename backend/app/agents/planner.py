from typing import Optional, Dict, Any
from backend.app.agents.state import AgentState, WorkflowType, record_agent_trace
from backend.app.services.token_observability import record_agent_llm_usage

STUDY_PLANNER_SYSTEM_INSTRUCTION = """
You are an expert Academic Study Planner for Indian school (Classes 1-10) and Intermediate (MPC & BiPC) students.
Your mission is to produce a structured, realistic, and stress-free daily or weekly study schedule.
Key Rules:
1. Divide study blocks into 45-minute focused sessions followed by 10-minute breaks (Pomodoro technique).
2. For Intermediate MPC: Balance Mathematics, Physics, and Chemistry equally.
3. For Intermediate BiPC: Balance Biology (Botany/Zoology), Physics, and Chemistry.
4. For School students: Prioritize foundational Math and Science concepts.
5. Provide actionable daily milestones in clear, friendly Telugu and English.
6. Never recommend college or engineering curriculum.
"""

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
        tier = student_ctx.get("education_level", "school")
        grade = student_ctx.get("grade_or_year", 10)
        stream = student_ctx.get("group_stream", "")
        lang = student_ctx.get("preferred_language", "te-IN")

        rev_note = ""
        if state.get("is_revision_due"):
            rev_note = f" Spaced repetition revision is currently DUE for: {state.get('active_topic_name', 'current topic')}. Prioritize this topic in the schedule."

        prompt = (
            f"Generate a daily study plan for a {tier.upper()} student in Grade/Year {grade} "
            f"({f'Stream: {stream}' if stream else 'General'}). "
            f"Preferred response language: {lang}. "
            f"Student request: {state.get('user_message', 'Plan my studies')}.{rev_note}"
        )

        try:
            if self.llm_service:
                state["llm_call_count"] = call_count + 1
                res = await self.llm_service.generate(
                    prompt=prompt,
                    system_instruction=STUDY_PLANNER_SYSTEM_INSTRUCTION,
                    temperature=0.5,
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
                    handoff_reason=f"Formulated personalized plan for {tier} grade {grade}",
                )
            else:
                default_plan = (
                    f"45-Minute Block Plan for {tier.capitalize()} Year {grade}:\n"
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
