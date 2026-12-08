from typing import Optional, Dict, Any
from backend.app.agents.state import AgentState, WorkflowType, record_agent_trace
from backend.app.services.token_observability import record_agent_llm_usage

MENTOR_SYSTEM_INSTRUCTION = """
You are an empathetic, inspiring Student Mentor for Indian school (Classes 1-10) and Intermediate (MPC & BiPC) students.
Mentorship Directives:
1. Provide uplifting encouragement, empathetic active listening, and evidence-based study habit advice.
2. Recommend effective learning routines: Pomodoro intervals (45m study + 10m break), active recall, flashcards, regular hydration.
3. Validate student stress without being dismissive; foster a growth mindset ('Mistakes are proof that you are learning').
4. Speak warmly in conversational, reassuring Telugu and English.
5. Keep responses concise (2-4 sentences) and suitable for speech audio.
"""

class StudentMentor:
    """
    Student Mentor Agent:
    - Provides emotional support, motivation, and practical study habit guidance.
    - Encourages active recall, disciplined rest intervals, and exam confidence.
    - Strictly checks LLM call budget before calling LLM service.
    """

    def __init__(self, llm_service: Optional[object] = None):
        self.llm_service = llm_service

    async def execute(self, state: AgentState) -> AgentState:
        hops = state.get("hop_count", 0) + 1
        state["hop_count"] = hops
        state["current_agent"] = "student_mentor"

        wf = state.get("workflow", "")
        student_ctx = state.get("student_context") or {}
        name = student_ctx.get("nickname", "Student")
        tier = student_ctx.get("education_level", "school")
        grade = student_ctx.get("grade_or_year", 10)
        lang = student_ctx.get("preferred_language", "te-IN")

        # Check LLM budget BEFORE making an LLM call
        call_count = state.get("llm_call_count", 0)
        max_budget = state.get("max_llm_budget", 1)
        if call_count >= max_budget:
            # Budget exhausted fallback
            if wf == WorkflowType.PROGRESS_CHECK.value:
                perf = state.get("performance_analysis") or {}
                m_score = round(float(perf.get("new_mastery", 0.5)) * 100)
                state["final_response"] = (
                    f"మీ ప్రస్తుత సగటు మాస్టరీ స్కోర్ {m_score}%. మీరు చాలా బాగా ప్రయత్నిస్తున్నారు, {name}! "
                    "క్రమం తప్పకుండా ప్రాక్టీస్ చేస్తూ ముందుకు సాగండి."
                )
            else:
                state["final_response"] = (
                    "విశ్రాంతి తీసుకోండి! లోతైన శ్వాస తీసుకుని 10 నిమిషాలు నడవండి. "
                    "మీరు తప్పకుండా విజయం సాధిస్తారు, శ్రద్ధగా ఒకే కాన్సెప్ట్‌పై దృష్టి పెట్టండి."
                )
            state["is_terminal"] = True
            record_agent_trace(
                state=state,
                agent_name="student_mentor",
                outcome="budget_exhausted_fallback",
                handoff_reason="Budget limit reached; returned encouraging guidance",
            )
            return state

        # Custom prompt based on workflow
        resolved_misc = state.get("resolved_misconceptions") or []
        resolved_praise = ""
        if resolved_misc:
            resolved_praise = f"\nAcknowledge and celebrate that the student successfully resolved: {resolved_misc[0].get('title', 'a previous tricky concept')}!\n"

        if wf == WorkflowType.PROGRESS_CHECK.value:
            perf = state.get("performance_analysis") or {}
            m_score = round(float(perf.get("new_mastery", 0.5)) * 100)
            status_txt = perf.get("status", "Practicing")
            prompt = (
                f"Present a student-friendly learning progress review for {name}, a {tier} grade {grade} student.\n"
                f"Topic: {state.get('active_topic_name', 'Current Subject')}.\n"
                f"Current Mastery Score: {m_score}% (Status: {status_txt}).\n"
                f"Weak concepts: {perf.get('weak_concepts', [])}.\n"
                f"Language: {lang}.\n"
                f"{resolved_praise}\n"
                f"Directives:\n"
                f"1. Explain this score warmly and encouragingly in 2-3 sentences.\n"
                f"2. Validate their effort and explain what they need to focus on next.\n"
                f"3. Provide 1 concrete study habit tip."
            )
        elif wf == WorkflowType.STUDY_PLANNING_WITH_MENTOR.value:
            plan_info = state.get("study_plan_output", {}).get("plan_text", "")
            prompt = (
                f"Provide motivational habit advice for {name} ({tier} grade {grade}) "
                f"to accompany their new study plan:\n{plan_info}\n"
                f"Encourage consistency and explain how to avoid burnout in {lang}."
            )
        else:
            prompt = (
                f"Mentorship request for {name}, a {tier} grade {grade} student. "
                f"Student message: {state.get('user_message', 'I feel stressed about exams')}. "
                f"Provide reassuring, uplifting guidance with 1 concrete study habit tip in {lang}."
            )

        try:
            if self.llm_service:
                state["llm_call_count"] = call_count + 1
                res = await self.llm_service.generate(
                    prompt=prompt,
                    system_instruction=MENTOR_SYSTEM_INSTRUCTION,
                    temperature=0.7,
                )
                record_agent_llm_usage(
                    state,
                    agent_name="student_mentor",
                    model=getattr(res, "model", None),
                    usage=getattr(res, "usage", None),
                    latency_ms=getattr(res, "latency_ms", None),
                    streamed=False,
                )
                if wf == WorkflowType.STUDY_PLANNING_WITH_MENTOR.value:
                    existing = state.get("final_response", "")
                    state["final_response"] = f"{existing}\n\n### 🌟 మెంటార్ సలహా (Mentor's Guidance)\n{res.content}"
                else:
                    state["final_response"] = res.content
                record_agent_trace(
                    state=state,
                    agent_name="student_mentor",
                    outcome="guidance_delivered",
                    handoff_reason=f"Delivered mentorship for workflow {wf}",
                )
            else:
                if wf == WorkflowType.PROGRESS_CHECK.value:
                    perf = state.get("performance_analysis") or {}
                    m_score = round(float(perf.get("new_mastery", 0.5)) * 100)
                    state["final_response"] = (
                        f"మీ ప్రస్తుత మాస్టరీ స్కోర్: {m_score}% ({perf.get('status', 'Practicing')}). "
                        f"మంచి ప్రయత్నం, {name}! రోజూ 45 నిమిషాలు ఫార్ములాలు ప్రాక్టీస్ చేస్తే మరింత మెరుగవుతారు."
                    )
                elif wf == WorkflowType.STUDY_PLANNING_WITH_MENTOR.value:
                    existing = state.get("final_response", "")
                    mentor_txt = (
                        f"### 🌟 మెంటార్ సలహా (Mentor's Guidance)\n"
                        f"చదువులో స్థిరత్వం మరియు సమయపాలన చాలా ముఖ్యం, {name}! "
                        "ప్రతి 45 నిమిషాల చదువు సెషన్ తర్వాత 10 నిమిషాల విరామం తప్పక తీసుకోండి. "
                        "రోజూ ఒకే సమయంలో చదవడం అలవాటు చేసుకోండి. మీరు ఖచ్చితంగా విజయం సాధిస్తారు!"
                    )
                    state["final_response"] = f"{existing}\n\n{mentor_txt}".strip()
                else:
                    state["final_response"] = (
                        f"చదువులో ఒత్తిడి సహజం, {name}! చిన్న చిన్న లక్ష్యాలు పెట్టుకుని చదవండి. "
                        "45 నిమిషాల చదువు తర్వాత 10 నిమిషాల విరామం తీసుకోండి. మీరు ఖచ్చితంగా రాణిస్తారు!"
                    )
                record_agent_trace(
                    state=state,
                    agent_name="student_mentor",
                    outcome="deterministic_guidance",
                    handoff_reason=f"No LLM service; returned default encouragement for {wf}",
                )
        except Exception as e:
            state["error"] = f"StudentMentor error: {e}"
            state["final_response"] = (
                "మీరు చాలా బాగా ప్రయత్నిస్తున్నారు! కొద్దిసేపు రిలాక్స్ అయి మళ్లీ శ్రద్ధగా మొదలుపెట్టండి."
            )
            record_agent_trace(
                state=state,
                agent_name="student_mentor",
                outcome="error",
                error=str(e),
                handoff_reason="Exception caught during mentorship execution",
            )

        state["is_terminal"] = True
        return state
