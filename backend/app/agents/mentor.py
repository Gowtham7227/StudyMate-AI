import re
from typing import Optional, Dict, Any
from backend.app.agents.state import (
    AgentState,
    WorkflowType,
    format_compact_knowledge_signals,
    format_personal_teacher_context,
    record_agent_handoff,
    record_agent_trace,
)
from backend.app.schemas.educational_content import parse_markdown_to_blocks
from backend.app.services.llm_service import (
    invoke_llm_generate,
    resolve_task_model_preference,
)
from backend.app.services.speech_cleaner import clean_text_for_speech
from backend.app.services.token_observability import record_agent_llm_usage

_COMPLEX_MENTOR_PROGRESS_RE = re.compile(
    r"\b(advice|tip|tips|suggest|recommend|improve|why|how\s+can\s+i|what\s+should\s+i|"
    r"stress|worried|anxious|nervous|motivat\w*|encourag\w*|weak(?:ness|concepts?)?|"
    r"struggl\w*|plan|schedule|timetable|report|explain|review)\b",
    re.IGNORECASE,
)
_COMPLEX_MENTOR_TELUGU = (
    "సలహా",
    "సూచన",
    "టిప్స్",
    "భయం",
    "ఒత్తిడి",
    "ఎలా మెరుగు",
    "వివరించ",
    "రిపోర్ట్",
)
_ASK_QUESTION_COUNT_RE = re.compile(
    r"(how\s+many\s+questions|questions\s+(?:did\s+i|have\s+i)\s+answer|questions\s+answered|ఎన్ని ప్రశ్నలు)",
    re.IGNORECASE,
)
_ASK_TOPIC_PROGRESS_RE = re.compile(
    r"(\bthis\s+topic\b|\bthis\s+chapter\b|\bcurrent\s+topic\b|\bhow\s+am\s+i\s+doing\s+(?:in|on)\b|\bin\s+.+?\b)",
    re.IGNORECASE,
)
_ASK_SCORE_RE = re.compile(
    r"(\bmy\s+score\b|\bwhat\s+is\s+my\s+score\b|\bmy\s+mastery\b|\bmy\s+progress\b|\bmy\s+accuracy\b|"
    r"\bhow\s+am\s+i\s+doing\b|నా స్కోర్|నా స్కోరు|నా ప్రోగ్రెస్|ప్రగతి|నా పరిస్థితి)",
    re.IGNORECASE,
)
_ASK_OUTCOME_RE = re.compile(
    r"(\bwhat\s+(?:have\s+i|did\s+i)\s+(?:learn|learned|retain|retained)\b|"
    r"\bretain(?:ed|ing)?\b|\bapply\s+independently\b|\btransfer\b|\bmissing\s+evidence\b|"
    r"\bmy\s+learning\s+outcomes?\b|నేను ఏమి నేర్చుకున్నాను|గుర్తుంచుకున్న|నేర్చుకున్నది)",
    re.IGNORECASE,
)


def _try_build_deterministic_progress_reply(
    state: AgentState,
    lang: str,
) -> Optional[Dict[str, str]]:
    """
    Answer simple factual metric progress queries directly from verified student metrics
    when present and reliable, avoiding unnecessary LLM calls while never fabricating
    missing metrics or bypassing mentorship for complex/advice inquiries.
    """
    if state.get("workflow") != WorkflowType.PROGRESS_CHECK.value:
        return None

    msg = str(state.get("user_message") or state.get("user_query") or "").strip()
    if not msg:
        return None

    msg_lower = msg.lower()

    # Phase K deterministic replies: Exam Readiness, Pending Syllabus, and Mistake Diagnosis (0 LLM calls)
    exam_rd = state.get("exam_readiness")
    exam_mistakes = state.get("exam_mistake_analysis")
    if isinstance(exam_mistakes, dict) and exam_mistakes.get("student_summary"):
        summary_txt = str(exam_mistakes["student_summary"])
        return {
            "markdown": f"### 🔍 తప్పుల విశ్లేషణ (Mistake Analysis)\n\n{summary_txt}",
            "speech": clean_text_for_speech(summary_txt),
            "outcome": "deterministic_exam_mistake_diagnosis",
        }
    if isinstance(exam_rd, dict) and exam_rd.get("student_summary"):
        counts = exam_rd.get("counts") or {}
        pending_n = int(counts.get("unassessed_topics") or 0)
        summary_txt = str(exam_rd["student_summary"])
        lims = exam_rd.get("limitations_and_uncertainty") or []
        lim_note = f"\n\n*Note:* {lims[0]}" if lims else ""
        return {
            "markdown": f"### 🎓 పరీక్ష సిద్ధత (Exam Readiness: {exam_rd.get('readiness_band', 'early').replace('_', ' ').title()})\n\n{summary_txt}\n\n- Pending/Unassessed chapters: **{pending_n}**{lim_note}",
            "speech": clean_text_for_speech(summary_txt),
            "outcome": "deterministic_exam_readiness_report",
        }

    if _COMPLEX_MENTOR_PROGRESS_RE.search(msg_lower) or any(t in msg_lower for t in _COMPLEX_MENTOR_TELUGU):
        return None

    asks_outcome = bool(_ASK_OUTCOME_RE.search(msg))
    if asks_outcome:
        out_prof = state.get("learning_outcome_profile")
        if isinstance(out_prof, dict) and out_prof.get("student_summary"):
            summary_txt = str(out_prof["student_summary"])
            return {
                "markdown": f"### 🎯 అభ్యాస ఫలితాల నివేదిక (Learning Outcomes)\n\n{summary_txt}",
                "speech": clean_text_for_speech(summary_txt),
                "outcome": "deterministic_learning_outcome_report",
            }

    perf = state.get("performance_analysis") or {}
    metrics = perf.get("progress_metrics") if isinstance(perf.get("progress_metrics"), dict) else None
    has_direct_verified = bool(perf.get("verified_metrics"))

    if not metrics and not has_direct_verified:
        return None

    asks_count = bool(_ASK_QUESTION_COUNT_RE.search(msg))
    asks_topic = bool(
        re.search(r"\b(this\s+topic|this\s+chapter|current\s+topic)\b", msg_lower)
        or (
            re.search(r"\bhow\s+am\s+i\s+doing\s+(?:in|on)\b", msg_lower)
            and bool((metrics or {}).get("topic_name") or state.get("active_topic_name"))
        )
    )
    asks_score = bool(_ASK_SCORE_RE.search(msg))

    if not (asks_count or asks_topic or asks_score):
        return None

    is_english_pref = (lang or "").lower().startswith("en") and not any("\u0c00" <= ch <= "\u0c7f" for ch in msg)

    if metrics and metrics.get("verified"):
        q_count = metrics.get("questions_answered")
        c_count = metrics.get("correct_count", 0)
        avg_pct = metrics.get("average_score_pct")
        topics_practiced = metrics.get("topics_practiced", 0)
        overall_pct = metrics.get("overall_mastery_pct")
        topic_id = metrics.get("topic_id") or state.get("active_topic_id")
        topic_name = metrics.get("topic_name") or state.get("active_topic_name")
        has_topic_prog = bool(metrics.get("has_topic_progress"))
        t_mastery_pct = metrics.get("topic_mastery_pct")
        t_practice = int(metrics.get("topic_practice_count") or 0)
        t_q_count = int(metrics.get("topic_questions_answered") or 0)

        if asks_count:
            if q_count is None:
                return None
            if is_english_pref:
                summary = (
                    f"You have answered **{q_count}** quiz question(s) across **{topics_practiced}** topic(s)"
                    + (f", with **{c_count}** correct (average score: **{avg_pct}%**)." if q_count > 0 and avg_pct is not None else ".")
                )
            else:
                summary = (
                    f"మీరు ఇప్పటివరకు **{q_count}** క్విజ్ ప్రశ్నలకు (**{topics_practiced}** అంశాలలో) సమాధానం ఇచ్చారు"
                    + (f" — అందులో **{c_count}** సరైనవి (సగటు స్కోర్: **{avg_pct}%**)." if q_count > 0 and avg_pct is not None else ".")
                    + f"\n\n(You have answered **{q_count}** quiz question(s) across **{topics_practiced}** topic(s).)"
                )
            return {
                "markdown": f"### 📊 అభ్యాస గణాంకాలు (Progress Metrics)\n\n{summary}",
                "speech": clean_text_for_speech(summary),
                "outcome": "deterministic_progress_question_count",
            }

        if asks_topic:
            if not topic_id or not topic_name:
                return None
            if not has_topic_prog and t_q_count == 0:
                if metrics.get("metrics_source") != "database":
                    return None
                if is_english_pref:
                    summary = (
                        f"You have no recorded quiz attempts yet for **{topic_name}**. "
                        "Ask for a quick quiz when you are ready to build your score!"
                    )
                else:
                    summary = (
                        f"**{topic_name}** అంశంలో మీకు ఇంకా క్విజ్ ప్రయత్నాలు నమోదు కాలేదు. "
                        "సిద్ధంగా ఉన్నప్పుడు ఒక క్విజ్ ప్రయత్నించండి!\n\n"
                        f"(No quiz attempts recorded yet for **{topic_name}**.)"
                    )
                return {
                    "markdown": f"### 📊 అంశం పురోగతి (Topic Progress): {topic_name}\n\n{summary}",
                    "speech": clean_text_for_speech(summary),
                    "outcome": "deterministic_progress_topic_empty",
                }
            if t_mastery_pct is None:
                return None
            status_label = perf.get("status") or ("Mastered" if t_mastery_pct >= 80 else ("Practicing" if t_mastery_pct >= 50 else "Needs Remediation"))
            if is_english_pref:
                summary = (
                    f"In **{topic_name}**, your current mastery is **{t_mastery_pct}%** "
                    f"(Status: **{status_label}**, **{t_practice}** practice session(s), **{t_q_count}** quiz answer(s))."
                )
            else:
                summary = (
                    f"**{topic_name}** అంశంలో మీ ప్రస్తుత మాస్టరీ స్కోర్ **{t_mastery_pct}%** "
                    f"(స్థితి: **{status_label}**, అభ్యాసాలు: **{t_practice}**, సమాధానాలు: **{t_q_count}**).\n\n"
                    f"(In **{topic_name}**, your mastery is **{t_mastery_pct}%** across **{t_practice}** practice attempt(s).)"
                )
            return {
                "markdown": f"### 📊 అంశం పురోగతి (Topic Progress): {topic_name}\n\n{summary}",
                "speech": clean_text_for_speech(summary),
                "outcome": "deterministic_progress_topic_summary",
            }

        if asks_score:
            if q_count == 0 and topics_practiced == 0:
                if metrics.get("metrics_source") != "database":
                    return None
                if is_english_pref:
                    summary = (
                        "You haven't answered any graded quiz questions yet, so your recorded score is not available yet. "
                        "Take a quiz on any topic to see your score!"
                    )
                else:
                    summary = (
                        "మీరు ఇంకా గ్రేడ్ చేయబడిన క్విజ్ ప్రశ్నలకు సమాధానం ఇవ్వలేదు. ఏదైనా అంశంపై క్విజ్ పూర్తి చేసి మీ స్కోర్‌ను చూడండి!\n\n"
                        "(You haven't answered any graded quiz questions yet.)"
                    )
                return {
                    "markdown": f"### 📊 స్కోర్ సమాచారం (Score Summary)\n\n{summary}",
                    "speech": clean_text_for_speech(summary),
                    "outcome": "deterministic_progress_no_attempts",
                }
            display_pct = avg_pct if avg_pct is not None else overall_pct
            if display_pct is None:
                return None
            if is_english_pref:
                summary = (
                    f"Your average quiz score is **{display_pct}%** across **{q_count}** answered question(s)"
                    + (f" (overall topic mastery: **{overall_pct}%**)." if overall_pct is not None else ".")
                )
            else:
                summary = (
                    f"మీ సగటు క్విజ్ స్కోర్ **{display_pct}%** (**{q_count}** ప్రశ్నలకు సమాధానం ఇచ్చారు)"
                    + (f", మొత్తం మాస్టరీ **{overall_pct}%**." if overall_pct is not None else ".")
                    + f"\n\n(Average quiz score: **{display_pct}%** across **{q_count}** question(s).)"
                )
            return {
                "markdown": f"### 📊 స్కోర్ సమాచారం (Score Summary)\n\n{summary}",
                "speech": clean_text_for_speech(summary),
                "outcome": "deterministic_progress_score_summary",
            }

    # Explicit verified metrics supplied directly in performance_analysis (unit/graph invocation without DB)
    if has_direct_verified:
        if asks_count and perf.get("questions_answered") is not None:
            q_cnt = int(perf["questions_answered"])
            txt = f"You have answered **{q_cnt}** quiz question(s)." if is_english_pref else (
                f"మీరు ఇప్పటివరకు **{q_cnt}** ప్రశ్నలకు సమాధానం ఇచ్చారు.\n\n(You have answered **{q_cnt}** quiz question(s).)"
            )
            return {
                "markdown": f"### 📊 అభ్యాస గణాంకాలు (Progress Metrics)\n\n{txt}",
                "speech": clean_text_for_speech(txt),
                "outcome": "deterministic_progress_question_count",
            }
        if asks_score and perf.get("average_score_pct") is not None:
            s_pct = round(float(perf["average_score_pct"]))
            txt = f"Your verified score is **{s_pct}%**." if is_english_pref else (
                f"మీ ప్రస్తుత స్కోర్ **{s_pct}%**.\n\n(Your verified score is **{s_pct}%**.)"
            )
            return {
                "markdown": f"### 📊 స్కోర్ సమాచారం (Score Summary)\n\n{txt}",
                "speech": clean_text_for_speech(txt),
                "outcome": "deterministic_progress_score_summary",
            }

    return None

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

        deterministic_progress = _try_build_deterministic_progress_reply(state, lang)
        if deterministic_progress is not None:
            md_text = deterministic_progress["markdown"]
            state["final_response"] = md_text
            state["visual_content"] = md_text
            state["speech_text"] = deterministic_progress["speech"]
            blocks = parse_markdown_to_blocks(md_text)
            state["structured_content"] = {
                "title": "Progress Summary",
                "blocks": [b.model_dump() for b in blocks],
            }
            state["is_terminal"] = True
            record_agent_trace(
                state=state,
                agent_name="student_mentor",
                outcome=deterministic_progress["outcome"],
                handoff_reason="Answered simple progress query deterministically from verified metrics without LLM call",
            )
            return state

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
        mentor_personal_ctx = format_personal_teacher_context(state, "student_mentor", max_lines=3)

        if wf == WorkflowType.PROGRESS_CHECK.value:
            perf = state.get("performance_analysis") or {}
            m_score = round(float(perf.get("new_mastery", 0.5)) * 100)
            status_txt = perf.get("status", "Practicing")
            knowledge_signals = format_compact_knowledge_signals(state)
            goal_ctx = state.get("learning_goal_state") or {}
            goal_line = (
                f"Active Learning Goal: {goal_ctx.get('title')} "
                f"({goal_ctx.get('completed_milestones', 0)}/{goal_ctx.get('total_milestones', 0)} milestones).\n"
                if goal_ctx.get("title")
                else ""
            )
            prompt = (
                f"Present a student-friendly learning progress review for {name}, a {tier} grade {grade} student.\n"
                f"Topic: {state.get('active_topic_name', 'Current Subject')}.\n"
                f"Current Mastery Score: {m_score}% (Status: {status_txt}).\n"
                f"Weak concepts: {perf.get('weak_concepts', [])}.\n"
                f"{goal_line}"
                f"Language: {lang}.\n"
                f"{knowledge_signals}"
                f"{mentor_personal_ctx}"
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
                f"{mentor_personal_ctx}"
                f"Student message: {state.get('user_message', 'I feel stressed about exams')}. "
                f"Provide reassuring, uplifting guidance with 1 concrete study habit tip in {lang}."
            )

        try:
            if self.llm_service:
                state["llm_call_count"] = call_count + 1
                preferred_model = resolve_task_model_preference(self.llm_service, "student_mentor")
                res = await invoke_llm_generate(
                    self.llm_service,
                    prompt=prompt,
                    system_instruction=MENTOR_SYSTEM_INSTRUCTION,
                    temperature=0.7,
                    preferred_model=preferred_model,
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
        record_agent_handoff(
            state,
            from_agent="student_mentor",
            to_agent="end",
            action="complete_mentorship",
            reason=f"Mentorship delivered for workflow {wf}",
            goal_topic_id=state.get("active_topic_id"),
        )
        return state
