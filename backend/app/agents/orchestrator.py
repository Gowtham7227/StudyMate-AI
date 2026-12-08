import re
from typing import Dict, Any, Optional
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.state import (
    AgentState,
    WorkflowType,
    WORKFLOW_LLM_BUDGETS,
    MAX_GRAPH_HOPS,
    DEFAULT_MAX_LOOPS,
    record_agent_trace,
)
from backend.app.services.curriculum_resolver import CurriculumTopicResolver
from backend.app.services.curriculum_service import CurriculumService

# Out-of-scope keywords: higher education, professional coding, non-academic subjects
OUT_OF_SCOPE_REGEX = re.compile(
    r"\b(btech|mtech|engineering|coding|python|java|javascript|c\+\+|html|css|"
    r"crypto|bitcoin|stock\s*market|dating|movie\s*review|web\s*dev)\b",
    re.IGNORECASE
)

PROGRESS_REGEX = re.compile(
    r"\b(my\s+progress|how\s+am\s+i\s+doing|my\s+score|my\s+mastery|track\s+record|performance|report)\b",
    re.IGNORECASE
)
PROGRESS_TELUGU = ["నా ప్రోగ్రెస్", "నా స్కోర్", "నా స్కోరు", "ప్రగతి", "రిపోర్ట్", "నా పరిస్థితి"]

MENTOR_REGEX = re.compile(
    r"\b(stress|tired|exhausted|burnout|anxiety|nervous|overwhelmed?|depressed|focus|distracted|demotivated?|motivat(?:e|ion)|habit)\b",
    re.IGNORECASE
)
MENTOR_TELUGU = ["భయం", "ఒత్తిడి", "అలసట", "ఏకాగ్రత", "సలహా", "మోటివేషన్"]

STUDY_PLAN_REGEX = re.compile(
    r"\b(study\s*plan|timetable|schedule|plan\s+my|routine|daily\s*plan)\b",
    re.IGNORECASE
)
STUDY_PLAN_TELUGU = ["షెడ్యూల్", "టైమ్‌టేబుల్", "టైంటేబుల్", "ప్లాన్"]

QUIZ_REGEX = re.compile(
    r"\b(quiz|test\s+me|(?:give|ask)\s+(?:me\s+)?(?:some\s+|a\s+|practice\s+)?questions?|practice\s+questions?|start\s+quiz)\b",
    re.IGNORECASE
)
QUIZ_TELUGU = ["క్విజ్", "నన్ను పరీక్షించండి", "ప్రశ్న అడగండి", "టెస్ట్ చేయండి"]

REMEDIATION_REGEX = re.compile(
    r"\b(weak\s+(concept|topic|area|formula|point)|remediat(?:e|ion)|struggl(?:e|ing)|help\s+with\s+(?:my\s+)?(?:mistake|confusion|weakness)|improve\s+(?:my\s+)?weak|practice\s+(?:my\s+)?weak)\b",
    re.IGNORECASE
)
REMEDIATION_TELUGU = ["బలహీన", "తప్పు చేస్తున్న", "పునశ్చరణ", "సందేహం నివృత్తి", "అర్థం కాలేదు", "డౌట్ క్లియర్"]

class MasterOrchestrator:
    """
    Master Orchestrator Agent:
    - Performs deterministic intent classification, safety screening, and syllabus grounding.
    - Integrates CurriculumTopicResolver for verified curriculum context.
    - Manages multi-agent workflow selection and execution tracing.
    - Strictly enforces graph execution limits, loop counts, and circuit breaking.
    """

    def __init__(
        self,
        llm_service: Optional[object] = None,
        db_session: Optional[AsyncSession] = None,
    ):
        self.llm_service = llm_service
        self.db_session = db_session

    async def execute(self, state: AgentState) -> AgentState:
        """Process incoming user turn and route to appropriate workflow."""
        hops = state.get("hop_count", 0) + 1
        state["hop_count"] = hops
        state["current_agent"] = "orchestrator"

        # Initialize defaults if absent
        if "agent_execution_history" not in state or state["agent_execution_history"] is None:
            state["agent_execution_history"] = []
        if "loop_count" not in state:
            state["loop_count"] = 0
        if "maximum_loop_count" not in state:
            state["maximum_loop_count"] = DEFAULT_MAX_LOOPS

        msg = (state.get("user_message") or state.get("user_query") or "").strip()
        msg_lower = msg.lower()

        # Check for fresh attempt request to reset remediation loop counter
        if any(w in msg_lower for w in ["fresh attempt", "start fresh", "try again", "restart", "మళ్లీ ప్రయత్నించండి", "కొత్త ప్రయత్నం"]):
            state["loop_count"] = 0

        # Remediation retry limit check (maximum 3 retries)
        if state.get("loop_count", 0) >= state.get("maximum_loop_count", DEFAULT_MAX_LOOPS):
            state["workflow"] = WorkflowType.OUT_OF_SCOPE.value
            state["final_response"] = (
                "మీరు ఈ అంశంపై గరిష్ట పునశ్చరణ పరిమితి (3 ప్రయత్నాలు) పూర్తి చేసుకున్నారు. "
                "దయచేసి ప్రాథమిక పాఠాన్ని మొదటి నుండి పునఃపరిశీలించండి లేదా కొత్త అభ్యసన ప్రయత్నాన్ని ప్రారంభించండి.\n\n"
                "(You have reached the maximum remediation limit of 3 retries for this concept. "
                "Please review the foundational lesson from the beginning or request a fresh learning attempt.)"
            )
            state["speech_text"] = "You have reached the maximum remediation limit of 3 retries for this concept. Please review the foundational lesson or request a fresh learning attempt."
            state["is_terminal"] = True
            record_agent_trace(
                state=state,
                agent_name="orchestrator",
                outcome="remediation_limit_reached",
                handoff_reason="Maximum remediation retry count reached",
            )
            return state

        # Hop limit circuit breaker check (maximum 6 hops per turn)
        if hops >= MAX_GRAPH_HOPS:
            state["workflow"] = WorkflowType.OUT_OF_SCOPE.value
            state["final_response"] = (
                "గరిష్ట సంభాషణ పరిమితి (6 hops) పూర్తయింది. దయచేసి కొత్త సెషన్ ప్రారంభించండి. "
                "(Turn execution limit reached. Please start a new session.)"
            )
            state["is_terminal"] = True
            record_agent_trace(
                state=state,
                agent_name="orchestrator",
                outcome="circuit_breaker_triggered",
                handoff_reason="Execution hop limit reached",
            )
            return state

        # 1. Deterministic screening for out-of-scope queries (0 LLM calls)
        if OUT_OF_SCOPE_REGEX.search(msg_lower):
            state["workflow"] = WorkflowType.OUT_OF_SCOPE.value
            state["max_llm_budget"] = WORKFLOW_LLM_BUDGETS[WorkflowType.OUT_OF_SCOPE.value]
            state["final_response"] = (
                "క్షమించండి! నేను పాఠశాల (తరగతులు 1-10) మరియు ఇంటర్మీడియట్ (MPC & BiPC) "
                "సిలబస్ సబ్జెక్టులలో మాత్రమే సహాయం చేయగలను. కళాశాల ఇంజనీరింగ్ లేదా ప్రోగ్రామింగ్ అంశాలు నా పరిధిలో లేవు.\n\n"
                "(I specialize strictly in School Classes 1-10 and Intermediate MPC/BiPC subjects. "
                "College engineering or programming topics are currently out of scope.)"
            )
            state["is_terminal"] = True
            record_agent_trace(
                state=state,
                agent_name="orchestrator",
                outcome="screened_out_of_scope",
                handoff_reason="Out-of-scope keywords detected",
            )
            return state

        # 2. Check if student is answering an active quiz question
        if (state.get("quiz_question") or state.get("pending_quiz")) and not state.get("evaluation_result"):
            # Check if student explicitly requests to cancel or exit the active quiz
            if msg_lower in ["cancel quiz", "stop quiz", "exit quiz", "quit quiz", "క్విజ్ ఆపండి", "క్విజ్ వద్దు"] or any(
                msg_lower.startswith(p) for p in ["cancel quiz", "stop quiz", "exit quiz", "quit quiz"]
            ):
                state["workflow"] = WorkflowType.DIRECT_TEACHING.value
                state["quiz_question"] = None
                state["pending_quiz"] = None
                state["final_response"] = (
                    "క్విజ్ రద్దు చేయబడింది. మీరు ఏ ఇతర పాఠ్యాంశం గురించి తెలుసుకోవాలనుకుంటున్నారు?\n\n"
                    "(Quiz cancelled. What topic would you like to explore next?)"
                )
                state["speech_text"] = "Quiz cancelled. What topic would you like to explore next?"
                state["is_terminal"] = True
                record_agent_trace(
                    state=state,
                    agent_name="orchestrator",
                    outcome="quiz_cancelled",
                    handoff_reason="Student explicitly requested quiz cancellation",
                )
                return state

            # Determine evaluation workflow depth
            if any(w in msg_lower for w in ["explain and test", "again", "మళ్లీ అడుగు", "re-quiz"]):
                wf = WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value
            elif any(w in msg_lower for w in ["explain", "వివరించు", "why"]):
                wf = WorkflowType.EVALUATION_WITH_REMEDIATION.value
            else:
                wf = state.get("workflow") or WorkflowType.EVALUATION_WITH_REMEDIATION.value

            state["student_answer"] = msg
            state["workflow"] = wf
            state["max_llm_budget"] = WORKFLOW_LLM_BUDGETS.get(wf, 2)
            record_agent_trace(
                state=state,
                agent_name="orchestrator",
                outcome="routed_to_evaluation",
                handoff_reason=f"Active quiz answer submission -> {wf}",
            )
            return state

        # 3. Deterministic Intent Classification
        if PROGRESS_REGEX.search(msg_lower) or any(t in msg_lower for t in PROGRESS_TELUGU):
            wf = WorkflowType.PROGRESS_CHECK.value
            state["workflow"] = wf
            state["max_llm_budget"] = WORKFLOW_LLM_BUDGETS[wf]
            record_agent_trace(
                state=state,
                agent_name="orchestrator",
                outcome="routed_to_progress_check",
                handoff_reason="Student requested learning progress review",
            )
            return state

        if MENTOR_REGEX.search(msg_lower) or any(t in msg_lower for t in MENTOR_TELUGU):
            wf = WorkflowType.STUDENT_MENTORSHIP.value
            state["workflow"] = wf
            state["max_llm_budget"] = WORKFLOW_LLM_BUDGETS[wf]
            record_agent_trace(
                state=state,
                agent_name="orchestrator",
                outcome="routed_to_mentorship",
                handoff_reason="Student requested mentorship and motivation",
            )
            return state

        if STUDY_PLAN_REGEX.search(msg_lower) or any(t in msg_lower for t in STUDY_PLAN_TELUGU):
            if any(w in msg_lower for w in ["mentor", "guidance", "advice", "tips", "motivation", "habits", "సలహా", "సూచన", "గైడెన్స్"]):
                wf = WorkflowType.STUDY_PLANNING_WITH_MENTOR.value
            else:
                wf = WorkflowType.STUDY_PLANNING.value
            state["workflow"] = wf
            state["max_llm_budget"] = WORKFLOW_LLM_BUDGETS[wf]
            record_agent_trace(
                state=state,
                agent_name="orchestrator",
                outcome="routed_to_planner",
                handoff_reason=f"Student requested study timetable/plan -> {wf}",
            )
            return state

        # Topic-seeking educational workflows: classify intent first, then resolve
        # curriculum topic BEFORE finalizing routing so quiz/remediation/teaching
        # queries are grounded consistently.
        if (
            REMEDIATION_REGEX.search(msg_lower)
            or any(t in msg_lower for t in REMEDIATION_TELUGU)
            or (state.get("weak_concepts") and any(w in msg_lower for w in ["weak", "remediation", "improve", "fix"]))
        ):
            wf = WorkflowType.CONCEPT_REMEDIATION.value
            route_outcome = "routed_to_remediation"
            route_reason = "Student requested weak-concept remediation"
        elif QUIZ_REGEX.search(msg_lower) or any(t in msg_lower for t in QUIZ_TELUGU):
            wf = WorkflowType.QUIZ_GENERATION.value
            route_outcome = "routed_to_quiz"
            route_reason = "Student requested quiz generation"
        elif any(w in msg_lower for w in ["plan and teach", "step by step plan", "start from basics"]):
            wf = WorkflowType.COLLABORATIVE_LEARNING.value
            route_outcome = "routed_to_teaching"
            route_reason = f"Learning query routed to {wf}"
        else:
            wf = WorkflowType.DIRECT_TEACHING.value
            route_outcome = "routed_to_teaching"
            route_reason = f"Learning query routed to {wf}"

        # 4. Ground Topic-Seeking Queries with Curriculum Intelligence Engine
        if self.db_session and msg:
            try:
                res = await CurriculumTopicResolver.resolve_topic(
                    session=self.db_session,
                    query=msg,
                    student_id=state.get("student_id"),
                    student_context=state.get("student_context"),
                )
                if res.status == "resolved":
                    prev_topic_id = state.get("active_topic_id")
                    state["active_topic_id"] = res.topic_id
                    state["active_topic_name"] = res.topic_title
                    state["curriculum_topic_id"] = res.topic_id
                    state["curriculum_topic_title"] = res.topic_title
                    state["curriculum_resolution_status"] = "resolved"

                    needs_hydration = (
                        prev_topic_id != res.topic_id
                        or not state.get("verified_formulas_json")
                        or not state.get("learning_objectives_json")
                    )
                    if needs_hydration and res.topic_id:
                        topic_obj = await CurriculumService.get_topic_by_id(self.db_session, res.topic_id)
                        if topic_obj is not None:
                            state["verified_formulas_json"] = topic_obj.verified_formulas_json
                            state["learning_objectives_json"] = topic_obj.learning_objectives_json
                            state["curriculum_context"] = {
                                "source_board": topic_obj.source.board_or_state if topic_obj.source else None,
                                "textbook_edition": topic_obj.source.textbook_edition if topic_obj.source else None,
                            }
                        elif prev_topic_id != res.topic_id:
                            state["verified_formulas_json"] = None
                            state["learning_objectives_json"] = None

                elif res.status == "ambiguous":
                    state["curriculum_resolution_status"] = "ambiguous"
                    cand_text = "\n".join([f"- {c.get('topic_title')} ({c.get('chapter_title_telugu') or ''})" for c in res.candidate_topics[:4]])
                    state["final_response"] = (
                        f"మీరు ఏ అధ్యాయాన్ని నేర్చుకోవాలనుకుంటున్నారు? దయచేసి ఎంచుకోండి:\n"
                        f"{cand_text}\n\n"
                        f"(Which chapter would you like to study? Please specify:)\n{cand_text}"
                    )
                    state["is_terminal"] = True
                    state["workflow"] = WorkflowType.OUT_OF_SCOPE.value
                    record_agent_trace(
                        state=state,
                        agent_name="orchestrator",
                        outcome="ambiguous_curriculum",
                        handoff_reason="Clarification required for ambiguous subject/topic query",
                    )
                    return state

                elif res.status == "out_of_scope":
                    state["curriculum_resolution_status"] = "out_of_scope"
                    state["final_response"] = res.reason
                    state["is_terminal"] = True
                    state["workflow"] = WorkflowType.OUT_OF_SCOPE.value
                    record_agent_trace(
                        state=state,
                        agent_name="orchestrator",
                        outcome="out_of_scope_curriculum",
                        handoff_reason=res.reason,
                    )
                    return state

                elif res.status == "not_found":
                    state["curriculum_resolution_status"] = "not_found"
                    # Preserve valid pre-selected active_topic_id when the user didn't
                    # switch to another resolved/out-of-scope topic; otherwise never
                    # invent ungrounded curriculum fields.
                    if not state.get("active_topic_id"):
                        state["active_topic_name"] = None
                        state["verified_formulas_json"] = None
                        state["learning_objectives_json"] = None

            except Exception as e:
                import logging
                logging.getLogger("uvicorn.error").warning("Curriculum resolution in orchestrator error: %s", e)

        state["workflow"] = wf
        state["max_llm_budget"] = WORKFLOW_LLM_BUDGETS.get(wf, 1)
        record_agent_trace(
            state=state,
            agent_name="orchestrator",
            outcome=route_outcome,
            handoff_reason=route_reason,
        )
        return state
