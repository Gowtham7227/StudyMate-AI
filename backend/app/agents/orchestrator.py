import re
from typing import Dict, Any, Optional
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.state import (
    AgentState,
    WorkflowType,
    WORKFLOW_LLM_BUDGETS,
    MAX_GRAPH_HOPS,
    DEFAULT_MAX_LOOPS,
    record_agent_handoff,
    record_agent_trace,
    record_autonomous_decision,
)
from backend.app.services.adaptive_learning_engine import (
    AdaptiveLearningEngine,
    has_any_curriculum_topics,
    has_explicit_topic_phrase,
    validate_topic_alignment_or_context,
)
from backend.app.services.autonomous_goal_service import (
    AutonomousGoalService,
    is_goal_confirmation_message,
    parse_goal_request,
    retrieve_relevant_student_memory,
)
from backend.app.services.curriculum_resolver import CurriculumTopicResolver
from backend.app.services.curriculum_intelligence_service import (
    resolve_board_aware_curriculum_context,
)
from backend.app.services.curriculum_service import CurriculumService
from backend.app.services.multimodal_service import classify_visual_request

# Out-of-scope keywords: higher education, professional coding, non-academic subjects
OUT_OF_SCOPE_REGEX = re.compile(
    r"\b(btech|mtech|engineering|coding|python|java|javascript|c\+\+|html|css|"
    r"crypto|bitcoin|stock\s*market|dating|movie\s*review|web\s*dev)\b",
    re.IGNORECASE
)

PROGRESS_REGEX = re.compile(
    r"\b(my\s+progress|how\s+am\s+i\s+doing(?:\s+(?:in|on)\s+.+)?|what\s+is\s+my\s+(?:score|mastery|progress)|"
    r"how\s+many\s+questions(?:\s+(?:did|have)\s+i\s+answer(?:ed)?)?|questions\s+answered|"
    r"my\s+score|my\s+mastery|my\s+accuracy|track\s+record|performance|report)\b",
    re.IGNORECASE
)
PROGRESS_TELUGU = [
    "నా ప్రోగ్రెస్",
    "నా స్కోర్",
    "నా స్కోరు",
    "ప్రగతి",
    "రిపోర్ట్",
    "నా పరిస్థితి",
    "ఎన్ని ప్రశ్నలు",
]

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
    r"\b(quiz|test\s+me|(?:give|ask)\s+(?:me\s+)?(?:some\s+|a\s+|practice\s+)?questions?|practice\s+questions?|start\s+quiz"
    r"|(?:give|ask|start|take|conduct|run)\s+(?:me\s+)?(?:a\s+|an\s+)?[\w\s,-]{0,55}?\b(?:test|questions?))\b",
    re.IGNORECASE
)
QUIZ_TELUGU = ["క్విజ్", "నన్ను పరీక్షించండి", "ప్రశ్న అడగండి", "టెస్ట్ చేయండి"]

REMEDIATION_REGEX = re.compile(
    r"\b(weak\s+(concept|topic|area|formula|point)|remediat(?:e|ion)|struggl(?:e|ing)|help\s+with\s+(?:my\s+)?(?:mistake|confusion|weakness)|improve\s+(?:my\s+)?weak|practice\s+(?:my\s+)?weak)\b",
    re.IGNORECASE
)
REMEDIATION_TELUGU = ["బలహీన", "తప్పు చేస్తున్న", "పునశ్చరణ", "సందేహం నివృత్తి", "అర్థం కాలేదు", "డౌట్ క్లియర్"]

CONTINUITY_RESUME_REGEX = re.compile(
    r"^\s*(?:let'?s\s+)?(?:continue|resume|pick\s+up\s+where\s+(?:we|i)\s+left\s+off|where\s+did\s+we\s+(?:stop|leave\s+off)|what\s+were\s+we\s+(?:studying|learning)|keep\s+going)\b[\s!?.]*$",
    re.IGNORECASE,
)
CONTINUITY_RESUME_TELUGU = ["కొనసాగిద్దాం", "కొనసాగించు", "ఎక్కడ ఆపాం", "మళ్ళీ అక్కడి నుండి"]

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

        image_att = state.get("image_attachment")
        has_image = isinstance(image_att, dict) and bool(image_att.get("bytes"))
        visual_cls = classify_visual_request(
            msg,
            has_image=has_image,
            has_pending_quiz=bool(state.get("quiz_question") or state.get("pending_quiz")),
        )
        if has_image:
            existing_mm = state.get("multimodal_context") if isinstance(state.get("multimodal_context"), dict) else {}
            state["multimodal_context"] = {
                **existing_mm,
                "has_image": True,
                "visual_mode": visual_cls["visual_mode"],
            }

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
            if self.db_session and state.get("student_id") and state.get("knowledge_profile") is None:
                await self._hydrate_knowledge_profile(state)
            record_agent_trace(
                state=state,
                agent_name="orchestrator",
                outcome="routed_to_evaluation",
                handoff_reason=f"Active quiz answer submission -> {wf}",
            )
            return state

        # 2.5 Check for explicit student consent confirming a proposed learning goal (read-only lookup)
        if is_goal_confirmation_message(msg) and self.db_session and state.get("student_id"):
            from sqlalchemy import desc, select
            from backend.app.db.models.study_plan import StudyPlan

            proposed_plan = (
                await self.db_session.execute(
                    select(StudyPlan)
                    .where(
                        StudyPlan.student_id == state["student_id"],
                        StudyPlan.status == "paused",
                    )
                    .order_by(desc(StudyPlan.created_at))
                    .limit(1)
                )
            ).scalar_one_or_none()
            if proposed_plan is not None:
                await self._hydrate_knowledge_profile(state)
                await self._hydrate_goal_and_memory(state)
                goal_summary = state.get("learning_goal_state") or {}
                next_ms = (goal_summary.get("focus_milestone") or goal_summary.get("next_milestone") or {})
                next_title = next_ms.get("topic_title") or proposed_plan.title
                lang_pref = str((state.get("student_context") or {}).get("preferred_language") or state.get("preferred_language") or "te-IN")
                if lang_pref.lower().startswith("en"):
                    confirm_reply = (
                        f"✅ Learning goal confirmed and activated: **{proposed_plan.title}**.\n\n"
                        f"Your first milestone is **{next_title}**. Ask me to explain it or say 'Quiz me on {next_title}' whenever you're ready!"
                    )
                else:
                    confirm_reply = (
                        f"✅ మీ అభ్యాస లక్ష్యం నిర్ధారించబడింది: **{proposed_plan.title}**.\n\n"
                        f"మొదటి మైలురాయి: **{next_title}**. (Confirmed! First milestone: **{next_title}**.)"
                    )
                state["_pending_goal_confirm_id"] = proposed_plan.id
                state["workflow"] = WorkflowType.STUDY_PLANNING.value
                state["learning_goal"] = proposed_plan.title
                state["final_response"] = confirm_reply
                state["visual_content"] = confirm_reply
                state["is_terminal"] = True
                record_autonomous_decision(
                    state,
                    agent_name="orchestrator",
                    decision="confirmed_learning_goal",
                    reason="Student explicitly consented to activate proposed study plan",
                    evidence=f"plan_id={proposed_plan.id}",
                    requires_consent=True,
                )
                record_agent_trace(
                    state=state,
                    agent_name="orchestrator",
                    outcome="goal_confirmed",
                    handoff_reason="Queued proposed learning goal activation upon explicit student consent",
                )
                return state

        # 2.8 Cross-Session Continuity Restoration (e.g. "Let's continue." after days away)
        is_continuity_resume = bool(
            CONTINUITY_RESUME_REGEX.match(msg) or any(t in msg_lower for t in CONTINUITY_RESUME_TELUGU)
        )
        if is_continuity_resume and self.db_session and state.get("student_id"):
            await self._hydrate_knowledge_profile(state)
            await self._hydrate_goal_and_memory(state)
            try:
                from backend.app.services.personal_memory_service import PersonalTeacherMemoryService

                cont = await PersonalTeacherMemoryService.resolve_cross_session_continuity(
                    self.db_session,
                    student_id=state["student_id"],
                    knowledge_profile=state.get("knowledge_profile"),
                    goal_summary=state.get("learning_goal_state"),
                )
            except Exception:
                cont = {"has_continuity": False}

            if cont.get("has_continuity") and cont.get("target_topic_id"):
                tid = cont["target_topic_id"]
                topic_obj = await CurriculumService.get_topic_by_id(self.db_session, tid)
                if topic_obj is not None:
                    state["active_topic_id"] = topic_obj.id
                    state["active_topic_name"] = topic_obj.chapter_title
                    state["curriculum_topic_id"] = topic_obj.id
                    state["curriculum_topic_title"] = topic_obj.chapter_title
                    state["curriculum_resolution_status"] = "continuity_restored"
                    state["verified_formulas_json"] = topic_obj.verified_formulas_json
                    state["learning_objectives_json"] = topic_obj.learning_objectives_json
                    state["curriculum_context"] = {
                        "source_board": topic_obj.source.board_or_state if topic_obj.source else None,
                        "textbook_edition": topic_obj.source.textbook_edition if topic_obj.source else None,
                    }
                    # Reset board_curriculum_context so it re-resolves against the restored topic
                    state["board_curriculum_context"] = None
                    # Re-hydrate profile & memory scoped to the restored topic
                    await self._hydrate_knowledge_profile(state)
                    await self._hydrate_goal_and_memory(state, continuity_context=cont)

                if cont.get("recommended_effective_strategy") and not state.get("teaching_strategy"):
                    state["teaching_strategy"] = cont["recommended_effective_strategy"]

                # Honor stagnation intervention or next-best-action recommendation from unified objective
                stag = state.get("stagnation_assessment") or {}
                obj = state.get("learning_objective") or {}
                nba = obj.get("next_best_action") or {}
                if stag.get("is_stagnant") and cont.get("preferred_workflow") != WorkflowType.QUIZ_GENERATION.value:
                    pref_wf = WorkflowType.CONCEPT_REMEDIATION.value
                    if stag.get("recommended_alternative_strategy"):
                        state["teaching_strategy"] = stag["recommended_alternative_strategy"]
                else:
                    pref_wf = cont.get("preferred_workflow") or nba.get("recommended_workflow") or WorkflowType.DIRECT_TEACHING.value
                if pref_wf == WorkflowType.STUDY_PLANNING.value:
                    wf = WorkflowType.STUDY_PLANNING.value
                    target_node = "study_planner"
                elif pref_wf == WorkflowType.QUIZ_GENERATION.value:
                    wf = WorkflowType.QUIZ_GENERATION.value
                    target_node = "quiz_agent"
                elif pref_wf == WorkflowType.CONCEPT_REMEDIATION.value:
                    wf = WorkflowType.CONCEPT_REMEDIATION.value
                    target_node = "performance_analyst"
                else:
                    wf = WorkflowType.DIRECT_TEACHING.value
                    target_node = "teaching_agent"

                state["workflow"] = wf
                state["max_llm_budget"] = WORKFLOW_LLM_BUDGETS.get(wf, 1)
                if wf in (WorkflowType.QUIZ_GENERATION.value, WorkflowType.CONCEPT_REMEDIATION.value):
                    student_ctx = state.get("student_context") or {}
                    rec, _, _ = await AdaptiveLearningEngine.recommend_for_quiz(
                        self.db_session,
                        student_id=state.get("student_id"),
                        student_context=student_ctx,
                        explicit_topic_id=state.get("active_topic_id"),
                        active_topic_id=state.get("active_topic_id"),
                        active_topic_name=state.get("active_topic_name"),
                        knowledge_profile=state.get("knowledge_profile"),
                        workflow=wf,
                        loop_count=int(state.get("loop_count", 0) or 0),
                        weak_concepts=state.get("weak_concepts"),
                        active_misconceptions=state.get("active_misconceptions"),
                        performance_analysis=state.get("performance_analysis"),
                        allow_personalized_topic_selection=False,
                        language=student_ctx.get("preferred_language", "te-IN"),
                    )
                    state["adaptive_recommendation"] = rec.to_dict()
                    state["recommended_difficulty"] = rec.difficulty

                record_autonomous_decision(
                    state,
                    agent_name="orchestrator",
                    decision="resumed_cross_session_continuity",
                    reason=f"Restored student learning continuity cleanly ({cont.get('continuity_reason')})",
                    evidence=f"topic_id={tid}",
                    requires_consent=False,
                )
                record_agent_handoff(
                    state,
                    from_agent="orchestrator",
                    to_agent=target_node,
                    action="resume_cross_session_learning",
                    reason=f"Cross-session continuity restored -> {wf}",
                    goal_topic_id=tid,
                )
                record_agent_trace(
                    state=state,
                    agent_name="orchestrator",
                    outcome="routed_cross_session_continuity",
                    handoff_reason=f"Resumed prior learning context ({cont.get('continuity_reason')}) -> {wf}",
                )
                return state

        # 3. Deterministic Intent Classification
        from backend.app.services.exam_preparation_service import (
            ExamPreparationService,
            classify_exam_interaction_intent,
            parse_exam_goal_request,
        )

        exam_intent = classify_exam_interaction_intent(msg)
        exam_intent_type = exam_intent.get("intent_type")

        if exam_intent_type == "mistake_diagnosis" and self.db_session and state.get("student_id"):
            await self._hydrate_knowledge_profile(state)
            try:
                lang_p = str((state.get("student_context") or {}).get("preferred_language") or state.get("preferred_language") or "en-IN")
                mistakes = await ExamPreparationService.analyze_exam_mistakes(
                    self.db_session,
                    student_id=state["student_id"],
                    topic_id=state.get("active_topic_id"),
                    language=lang_p,
                )
                state["exam_mistake_analysis"] = mistakes
                if mistakes.get("recommended_focus_topic_id") and not state.get("active_topic_id"):
                    state["active_topic_id"] = mistakes["recommended_focus_topic_id"]
            except Exception:
                pass
            wf = WorkflowType.PROGRESS_CHECK.value
            state["workflow"] = wf
            state["max_llm_budget"] = WORKFLOW_LLM_BUDGETS[wf]
            await self._hydrate_goal_and_memory(state)
            record_agent_handoff(
                state,
                from_agent="orchestrator",
                to_agent="performance_analyst",
                action="diagnose_mistakes",
                reason="Student asked why mistakes occurred -> deterministic mistake diagnosis",
                goal_topic_id=state.get("active_topic_id"),
            )
            record_agent_trace(
                state=state,
                agent_name="orchestrator",
                outcome="routed_to_mistake_diagnosis",
                handoff_reason="Exam/quiz mistake diagnosis inquiry",
            )
            return state

        if exam_intent_type == "exam_readiness" and self.db_session and state.get("student_id"):
            parsed_rd = parse_exam_goal_request(msg, student_context=state.get("student_context"))
            await self._hydrate_knowledge_profile(state)
            try:
                lang_p = str((state.get("student_context") or {}).get("preferred_language") or state.get("preferred_language") or "en-IN")
                readiness = await ExamPreparationService.compute_exam_readiness(
                    self.db_session,
                    student_id=state["student_id"],
                    subject_hint=parsed_rd.get("subject_hint"),
                    days_until_exam=parsed_rd.get("days_until_exam"),
                    knowledge_profile=state.get("knowledge_profile"),
                    language=lang_p,
                )
                state["exam_readiness"] = readiness
            except Exception:
                pass
            wf = WorkflowType.PROGRESS_CHECK.value
            state["workflow"] = wf
            state["max_llm_budget"] = WORKFLOW_LLM_BUDGETS[wf]
            await self._hydrate_goal_and_memory(state)
            record_agent_handoff(
                state,
                from_agent="orchestrator",
                to_agent="performance_analyst",
                action="assess_exam_readiness",
                reason="Student asked about exam readiness or pending syllabus",
            )
            record_agent_trace(
                state=state,
                agent_name="orchestrator",
                outcome="routed_to_exam_readiness",
                handoff_reason="Evidence-based exam readiness inquiry",
            )
            return state

        if exam_intent_type in ("exam_prep", "mock_exam"):
            parsed_ex = parse_exam_goal_request(msg, student_context=state.get("student_context"))
            if exam_intent_type == "exam_prep" and parsed_ex.get("clarification_needed"):
                clar_q = parsed_ex.get("clarification_question") or "Which grade and subject are you preparing for?"
                state["workflow"] = WorkflowType.STUDY_PLANNING.value
                state["max_llm_budget"] = 0
                state["final_response"] = clar_q
                state["visual_content"] = clar_q
                state["speech_text"] = clar_q
                state["is_terminal"] = True
                record_agent_trace(
                    state=state,
                    agent_name="orchestrator",
                    outcome="exam_goal_clarification_requested",
                    handoff_reason=f"Missing essential exam fields: {parsed_ex.get('missing_fields')}",
                )
                return state

            if exam_intent_type == "mock_exam":
                if self.db_session and state.get("student_id"):
                    await self._hydrate_knowledge_profile(state)
                    try:
                        lang_p = str((state.get("student_context") or {}).get("preferred_language") or state.get("preferred_language") or "en-IN")
                        readiness = await ExamPreparationService.compute_exam_readiness(
                            self.db_session,
                            student_id=state["student_id"],
                            subject_hint=parsed_ex.get("subject_hint"),
                            knowledge_profile=state.get("knowledge_profile"),
                            language=lang_p,
                        )
                        state["exam_readiness"] = readiness
                        topics_rd = readiness.get("topics") or []
                        if not state.get("active_topic_id") and topics_rd:
                            first_t = topics_rd[0]
                            t_obj = await CurriculumService.get_topic_by_id(self.db_session, first_t["topic_id"])
                            if t_obj is not None:
                                state["active_topic_id"] = t_obj.id
                                state["active_topic_name"] = t_obj.chapter_title
                                state["curriculum_topic_id"] = t_obj.id
                                state["curriculum_topic_title"] = t_obj.chapter_title
                                state["verified_formulas_json"] = t_obj.verified_formulas_json
                                state["learning_objectives_json"] = t_obj.learning_objectives_json
                    except Exception:
                        pass
                state["_pending_mock_request"] = {
                    "scope": parsed_ex.get("mock_scope", "full_syllabus"),
                    "subject_hint": parsed_ex.get("subject_hint") or "all",
                    "topic_id": state.get("active_topic_id"),
                }
                wf = WorkflowType.QUIZ_GENERATION.value
                state["workflow"] = wf
                state["max_llm_budget"] = WORKFLOW_LLM_BUDGETS[wf]
                await self._hydrate_goal_and_memory(state)
                record_agent_handoff(
                    state,
                    from_agent="orchestrator",
                    to_agent="quiz_agent",
                    action="conduct_practice_mock_exam",
                    reason=f"Initiated {parsed_ex.get('mock_scope', 'full_syllabus')} practice simulation",
                    goal_topic_id=state.get("active_topic_id"),
                )
                record_agent_trace(
                    state=state,
                    agent_name="orchestrator",
                    outcome="routed_to_mock_exam",
                    handoff_reason="Routed exam mock request to QuizAgent",
                )
                return state

            # Autonomous exam preparation planning (preserve mentor handoff when requested)
            if any(w in msg_lower for w in ["mentor", "guidance", "advice", "tips", "motivation", "habits", "సలహా", "సూచన", "గైడెన్స్"]):
                wf = WorkflowType.STUDY_PLANNING_WITH_MENTOR.value
            else:
                wf = WorkflowType.STUDY_PLANNING.value
            state["workflow"] = wf
            state["max_llm_budget"] = WORKFLOW_LLM_BUDGETS[wf]
            state["learning_goal"] = parsed_ex.get("goal_title")
            state["_goal_target_days"] = parsed_ex.get("days_until_exam") or 30
            if self.db_session and state.get("student_id"):
                await self._hydrate_knowledge_profile(state)
                try:
                    lang_p = str((state.get("student_context") or {}).get("preferred_language") or state.get("preferred_language") or "en-IN")
                    readiness = await ExamPreparationService.compute_exam_readiness(
                        self.db_session,
                        student_id=state["student_id"],
                        subject_hint=parsed_ex.get("subject_hint"),
                        days_until_exam=parsed_ex.get("days_until_exam"),
                        knowledge_profile=state.get("knowledge_profile"),
                        language=lang_p,
                    )
                    prep_plan = await ExamPreparationService.build_autonomous_preparation_plan(
                        self.db_session,
                        student_id=state["student_id"],
                        readiness=readiness,
                        subject_hint=parsed_ex.get("subject_hint"),
                        days_until_exam=parsed_ex.get("days_until_exam"),
                        daily_study_minutes=parsed_ex.get("daily_study_minutes"),
                        language=lang_p,
                    )
                    state["exam_readiness"] = readiness
                    state["exam_preparation_plan"] = prep_plan
                    next_act = prep_plan.get("next_recommended_activity") or {}
                    if next_act.get("topic_id") and not state.get("active_topic_id"):
                        state["active_topic_id"] = next_act["topic_id"]
                        state["active_topic_name"] = next_act.get("topic_title")
                        state["curriculum_topic_id"] = next_act["topic_id"]
                        state["curriculum_topic_title"] = next_act.get("topic_title")
                except Exception:
                    pass
            await self._hydrate_goal_and_memory(state)
            if self.db_session and state.get("student_id"):
                await self._hydrate_goal_proposal_preview(
                    state,
                    goal_title=str(state.get("learning_goal") or "Exam Preparation Plan"),
                    target_days=int(state.get("_goal_target_days") or 30),
                    msg=parsed_ex.get("subject_hint") or msg,
                )
            record_agent_handoff(
                state,
                from_agent="orchestrator",
                to_agent="study_planner",
                action="build_exam_preparation_plan",
                reason="Autonomous exam goal understood; planning syllabus gap & mock roadmap",
                goal_topic_id=state.get("active_topic_id"),
                requires_consent=True,
            )
            record_agent_trace(
                state=state,
                agent_name="orchestrator",
                outcome="routed_to_exam_prep_planner",
                handoff_reason="Autonomous exam preparation plan",
            )
            return state

        if PROGRESS_REGEX.search(msg_lower) or any(t in msg_lower for t in PROGRESS_TELUGU):
            wf = WorkflowType.PROGRESS_CHECK.value
            if self.db_session and state.get("student_id"):
                await self._hydrate_student_progress_metrics(state, msg)
            state["workflow"] = wf
            state["max_llm_budget"] = WORKFLOW_LLM_BUDGETS[wf]
            if self.db_session and state.get("student_id") and state.get("knowledge_profile") is None:
                await self._hydrate_knowledge_profile(state)
            await self._hydrate_goal_and_memory(state)
            record_agent_handoff(
                state,
                from_agent="orchestrator",
                to_agent="performance_analyst",
                action="review_progress",
                reason="Student requested learning progress review",
                goal_topic_id=state.get("active_topic_id"),
            )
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
            if self.db_session and state.get("student_id") and state.get("knowledge_profile") is None:
                await self._hydrate_knowledge_profile(state)
            await self._hydrate_goal_and_memory(state)
            record_agent_handoff(
                state,
                from_agent="orchestrator",
                to_agent="student_mentor",
                action="deliver_mentorship",
                reason="Student requested mentorship and motivation",
                goal_topic_id=state.get("active_topic_id"),
            )
            record_agent_trace(
                state=state,
                agent_name="orchestrator",
                outcome="routed_to_mentorship",
                handoff_reason="Student requested mentorship and motivation",
            )
            return state

        goal_req = parse_goal_request(msg)
        if goal_req["is_goal_request"] or STUDY_PLAN_REGEX.search(msg_lower) or any(t in msg_lower for t in STUDY_PLAN_TELUGU):
            if any(w in msg_lower for w in ["mentor", "guidance", "advice", "tips", "motivation", "habits", "సలహా", "సూచన", "గైడెన్స్"]):
                wf = WorkflowType.STUDY_PLANNING_WITH_MENTOR.value
            else:
                wf = WorkflowType.STUDY_PLANNING.value
            if goal_req["is_goal_request"]:
                state["learning_goal"] = goal_req["goal_title"]
                state["_goal_target_days"] = goal_req["target_days"]
            if self.db_session and msg and not state.get("active_topic_id"):
                try:
                    t_res = await CurriculumTopicResolver.resolve_topic(
                        session=self.db_session,
                        query=msg,
                        student_id=state.get("student_id"),
                        student_context=state.get("student_context"),
                    )
                    if t_res.status == "resolved" and t_res.topic_id:
                        state["active_topic_id"] = t_res.topic_id
                        state["active_topic_name"] = t_res.topic_title
                        state["curriculum_topic_id"] = t_res.topic_id
                        state["curriculum_topic_title"] = t_res.topic_title
                except Exception:
                    pass
            state["workflow"] = wf
            state["max_llm_budget"] = WORKFLOW_LLM_BUDGETS[wf]
            if self.db_session and state.get("student_id") and state.get("knowledge_profile") is None:
                await self._hydrate_knowledge_profile(state)
            await self._hydrate_goal_and_memory(state)
            if goal_req["is_goal_request"] and self.db_session and state.get("student_id"):
                await self._hydrate_goal_proposal_preview(
                    state,
                    goal_title=goal_req["goal_title"],
                    target_days=goal_req["target_days"],
                    msg=msg,
                )
            record_agent_handoff(
                state,
                from_agent="orchestrator",
                to_agent="study_planner",
                action="decompose_learning_goal" if goal_req["is_goal_request"] else "build_study_plan",
                reason=f"Routed goal/plan request -> {wf}",
                goal_topic_id=state.get("active_topic_id"),
                requires_consent=goal_req["is_goal_request"],
            )
            record_agent_trace(
                state=state,
                agent_name="orchestrator",
                outcome="routed_to_planner",
                handoff_reason=f"Student requested study timetable/goal -> {wf}",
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
        elif has_image and visual_cls.get("is_handwritten_eval"):
            wf = WorkflowType.EVALUATION_WITH_REMEDIATION.value
            state["student_answer"] = msg
            route_outcome = "routed_to_visual_evaluation"
            route_reason = "Handwritten or visual student solution routed to multimodal evaluation"
        elif any(w in msg_lower for w in ["plan and teach", "step by step plan", "start from basics"]):
            wf = WorkflowType.COLLABORATIVE_LEARNING.value
            route_outcome = "routed_to_teaching"
            route_reason = f"Learning query routed to {wf}"
        else:
            wf = WorkflowType.DIRECT_TEACHING.value
            route_outcome = "routed_to_teaching"
            route_reason = f"Learning query routed to {wf}"

        # 4. Ground Topic-Seeking Queries with Multi-Board Curriculum Intelligence & TopicResolver
        if self.db_session and msg:
            try:
                from backend.app.services.curriculum_intelligence_service import parse_curriculum_query

                board_res = await resolve_board_aware_curriculum_context(
                    self.db_session,
                    query=msg,
                    student_id=state.get("student_id"),
                    student_context=state.get("student_context"),
                )
                if isinstance(board_res, dict) and (board_res.get("board_name") or board_res.get("student_profile")):
                    state["board_curriculum_context"] = board_res
                q_hints = parse_curriculum_query(msg)
                has_explicit_board_or_profile = bool(
                    q_hints.get("board_hint")
                    or q_hints.get("stream_hint")
                    or (isinstance(board_res, dict) and (board_res.get("student_profile") or {}).get("is_explicit"))
                )
                if (
                    has_explicit_board_or_profile
                    and isinstance(board_res, dict)
                    and board_res.get("status") == "resolved"
                ):
                    import json as _json

                    prev_topic_id = state.get("active_topic_id")
                    leg_tid = board_res.get("legacy_topic_id")
                    if leg_tid:
                        state["active_topic_id"] = leg_tid
                        state["curriculum_topic_id"] = leg_tid
                    ch_title = board_res.get("chapter_title") or board_res.get("topic_title")
                    if ch_title:
                        state["active_topic_name"] = ch_title
                        state["curriculum_topic_title"] = ch_title
                    state["curriculum_resolution_status"] = "resolved"
                    state["curriculum_context"] = {
                        "source_board": board_res.get("board_name"),
                        "textbook_edition": f"Session {board_res.get('academic_year')}",
                        "pathway": board_res.get("pathway_label"),
                        "verification_status": board_res.get("verification_status"),
                    }
                    if board_res.get("verified_formulas_json"):
                        state["verified_formulas_json"] = board_res["verified_formulas_json"]
                    if board_res.get("learning_outcomes"):
                        state["learning_objectives_json"] = _json.dumps(board_res["learning_outcomes"])
                    if leg_tid and (prev_topic_id != leg_tid or not state.get("verified_formulas_json")):
                        topic_obj = await CurriculumService.get_topic_by_id(self.db_session, leg_tid)
                        if topic_obj is not None:
                            if not state.get("verified_formulas_json") and topic_obj.verified_formulas_json:
                                state["verified_formulas_json"] = topic_obj.verified_formulas_json
                            if not state.get("learning_objectives_json") and topic_obj.learning_objectives_json:
                                state["learning_objectives_json"] = topic_obj.learning_objectives_json
                else:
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
                        pre_topic_id = state.get("active_topic_id")
                        if pre_topic_id and await has_any_curriculum_topics(self.db_session):
                            topic_obj, align_status = await validate_topic_alignment_or_context(
                                self.db_session,
                                topic_id=pre_topic_id,
                                student_id=state.get("student_id"),
                                student_context=state.get("student_context"),
                            )
                            if align_status in ("unknown_topic", "out_of_scope"):
                                state["active_topic_id"] = None
                                state["active_topic_name"] = None
                                state["curriculum_topic_id"] = None
                                state["curriculum_topic_title"] = None
                                state["verified_formulas_json"] = None
                                state["learning_objectives_json"] = None
                                state["curriculum_resolution_status"] = align_status
                                state["workflow"] = WorkflowType.OUT_OF_SCOPE.value
                                state["is_terminal"] = True
                                state["final_response"] = (
                                    "క్షమించండి! ఎంచుకున్న పాఠ్యాంశం మీ తరగతి లేదా విభాగం సిలబస్‌లో లేదు.\n\n"
                                    "(The requested topic is outside your enrolled grade or stream syllabus.)"
                                )
                                record_agent_trace(
                                    state=state,
                                    agent_name="orchestrator",
                                    outcome=f"{align_status}_active_topic",
                                    handoff_reason=f"Explicit active_topic_id rejected ({align_status})",
                                )
                                return state
                            if topic_obj is not None:
                                if not state.get("active_topic_name"):
                                    state["active_topic_name"] = topic_obj.chapter_title
                                state["curriculum_topic_id"] = topic_obj.id
                                state["curriculum_topic_title"] = topic_obj.chapter_title
                                if not state.get("verified_formulas_json"):
                                    state["verified_formulas_json"] = topic_obj.verified_formulas_json
                                if not state.get("learning_objectives_json"):
                                    state["learning_objectives_json"] = topic_obj.learning_objectives_json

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
        if (
            self.db_session
            and state.get("student_id")
            and state.get("knowledge_profile") is None
            and wf
            in (
                WorkflowType.CONCEPT_REMEDIATION.value,
                WorkflowType.COLLABORATIVE_LEARNING.value,
                WorkflowType.DIRECT_TEACHING.value,
                WorkflowType.QUIZ_GENERATION.value,
            )
        ):
            await self._hydrate_knowledge_profile(state)
        if wf in (WorkflowType.QUIZ_GENERATION.value, WorkflowType.CONCEPT_REMEDIATION.value):
            student_ctx = state.get("student_context") or {}
            allow_personalized = (
                wf == WorkflowType.QUIZ_GENERATION.value
                and not state.get("active_topic_id")
                and not has_explicit_topic_phrase(msg)
            )
            rec, selected_meta, hydrated_kp = await AdaptiveLearningEngine.recommend_for_quiz(
                self.db_session,
                student_id=state.get("student_id"),
                student_context=student_ctx,
                explicit_topic_id=(
                    state.get("active_topic_id")
                    if state.get("curriculum_resolution_status") == "resolved"
                    else None
                ),
                active_topic_id=state.get("active_topic_id"),
                active_topic_name=state.get("active_topic_name"),
                knowledge_profile=state.get("knowledge_profile"),
                workflow=wf,
                loop_count=int(state.get("loop_count", 0) or 0),
                weak_concepts=state.get("weak_concepts"),
                active_misconceptions=state.get("active_misconceptions"),
                performance_analysis=state.get("performance_analysis"),
                explicit_current_mastery=state.get("current_mastery"),
                allow_personalized_topic_selection=allow_personalized,
                language=student_ctx.get("preferred_language", "te-IN"),
            )
            if selected_meta is not None:
                state["active_topic_id"] = selected_meta["topic_id"]
                state["active_topic_name"] = selected_meta["topic_title"]
                state["curriculum_topic_id"] = selected_meta["topic_id"]
                state["curriculum_topic_title"] = selected_meta["topic_title"]
                state["verified_formulas_json"] = selected_meta.get("verified_formulas_json")
                state["learning_objectives_json"] = selected_meta.get("learning_objectives_json")
                state["curriculum_context"] = selected_meta.get("curriculum_context")
                state["curriculum_resolution_status"] = "personalized"
            if hydrated_kp is not None:
                state["knowledge_profile"] = hydrated_kp
            state["adaptive_recommendation"] = rec.to_dict()
            state["recommended_difficulty"] = rec.difficulty
        await self._hydrate_goal_and_memory(state)
        next_node = (
            "quiz_agent"
            if wf == WorkflowType.QUIZ_GENERATION.value
            else ("study_planner" if wf == WorkflowType.COLLABORATIVE_LEARNING.value else "teaching_agent")
        )
        record_agent_handoff(
            state,
            from_agent="orchestrator",
            to_agent=next_node,
            action=wf.lower(),
            reason=route_reason,
            goal_topic_id=state.get("active_topic_id"),
        )
        record_agent_trace(
            state=state,
            agent_name="orchestrator",
            outcome=route_outcome,
            handoff_reason=route_reason,
        )
        return state

    async def _hydrate_student_progress_metrics(self, state: AgentState, msg: str) -> None:
        """
        Hydrate verified, strictly student-scoped progress metrics from the database
        without inventing missing data or exposing another student's records.
        """
        student_id = state.get("student_id")
        if not self.db_session or not student_id:
            return

        from sqlalchemy import func, select, case
        from backend.app.db.models.progress import LearningProgress
        from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer

        try:
            # Resolve explicitly named topic in progress inquiry when no specific generic phrase only
            msg_lower = msg.lower()
            is_generic_this_topic = any(p in msg_lower for p in ("this topic", "this chapter", "current topic"))
            if not is_generic_this_topic:
                res = await CurriculumTopicResolver.resolve_topic(
                    session=self.db_session,
                    query=msg,
                    student_id=student_id,
                    student_context=state.get("student_context"),
                )
                if res.status == "resolved" and res.topic_id:
                    state["active_topic_id"] = res.topic_id
                    state["active_topic_name"] = res.topic_title
                    state["curriculum_topic_id"] = res.topic_id
                    state["curriculum_topic_title"] = res.topic_title

            ans_count_stmt = select(func.count(StudentAnswer.id)).where(
                StudentAnswer.student_id == student_id
            )
            questions_answered = int((await self.db_session.execute(ans_count_stmt)).scalar() or 0)

            eval_stats_stmt = select(
                func.count(EvaluationResult.id),
                func.avg(EvaluationResult.score),
                func.sum(case((EvaluationResult.is_correct == 1, 1), else_=0)),
            ).where(EvaluationResult.student_id == student_id)
            eval_row = (await self.db_session.execute(eval_stats_stmt)).one()
            evaluated_count = int(eval_row[0] or 0)
            avg_score_val = float(eval_row[1]) if eval_row[1] is not None else None
            correct_count = int(eval_row[2] or 0)

            overall_prog_stmt = select(
                func.count(LearningProgress.id),
                func.avg(LearningProgress.mastery_score),
            ).where(
                LearningProgress.student_id == student_id,
                LearningProgress.practice_count > 0,
            )
            overall_row = (await self.db_session.execute(overall_prog_stmt)).one()
            topics_practiced = int(overall_row[0] or 0)
            overall_mastery_val = float(overall_row[1]) if overall_row[1] is not None else None

            topic_id = state.get("active_topic_id")
            topic_name = state.get("active_topic_name")
            topic_mastery_pct: Optional[int] = None
            topic_practice_count = 0
            topic_questions_answered = 0
            has_topic_progress = False

            if topic_id:
                t_prog_stmt = select(LearningProgress).where(
                    LearningProgress.student_id == student_id,
                    LearningProgress.topic_id == topic_id,
                )
                t_prog = (await self.db_session.execute(t_prog_stmt)).scalar_one_or_none()
                if t_prog is not None:
                    has_topic_progress = True
                    topic_practice_count = int(t_prog.practice_count or 0)
                    topic_mastery_pct = round(float(t_prog.mastery_score) * 100)
                    state["current_mastery"] = float(t_prog.mastery_score)

                t_ans_stmt = (
                    select(func.count(StudentAnswer.id))
                    .join(QuizQuestion, StudentAnswer.question_id == QuizQuestion.id)
                    .join(Quiz, QuizQuestion.quiz_id == Quiz.id)
                    .where(
                        StudentAnswer.student_id == student_id,
                        Quiz.student_id == student_id,
                        Quiz.topic_id == topic_id,
                    )
                )
                topic_questions_answered = int((await self.db_session.execute(t_ans_stmt)).scalar() or 0)

            perf_prev = dict(state.get("performance_analysis") or {})
            if topic_mastery_pct is not None:
                perf_prev["new_mastery"] = round(topic_mastery_pct / 100.0, 2)
            elif overall_mastery_val is not None and "new_mastery" not in perf_prev:
                perf_prev["new_mastery"] = round(overall_mastery_val, 2)

            perf_prev["progress_metrics"] = {
                "verified": True,
                "metrics_source": "database",
                "questions_answered": questions_answered,
                "evaluated_count": evaluated_count,
                "correct_count": correct_count,
                "average_score_pct": round(avg_score_val * 100) if avg_score_val is not None else None,
                "topics_practiced": topics_practiced,
                "overall_mastery_pct": round(overall_mastery_val * 100) if overall_mastery_val is not None else None,
                "topic_id": topic_id,
                "topic_name": topic_name,
                "has_topic_progress": has_topic_progress,
                "topic_mastery_pct": topic_mastery_pct,
                "topic_practice_count": topic_practice_count,
                "topic_questions_answered": topic_questions_answered,
            }
            state["performance_analysis"] = perf_prev
            await self._hydrate_knowledge_profile(state)
        except Exception as exc:
            import logging
            logging.getLogger("uvicorn.error").warning(
                "Progress metric hydration in orchestrator skipped cleanly: %s", type(exc).__name__
            )

    async def _hydrate_knowledge_profile(self, state: AgentState) -> None:
        """
        Hydrate compact, strictly student-scoped KnowledgeProfile into `AgentState`
        reusing existing progress, evaluation, and misconception tables cleanly.
        """
        student_id = state.get("student_id")
        if not self.db_session or not student_id:
            return
        try:
            from backend.app.services.knowledge_profile_service import KnowledgeProfileService

            profile = await KnowledgeProfileService.build_student_knowledge_profile(
                self.db_session,
                student_id=student_id,
                active_topic_id=state.get("active_topic_id"),
            )
            state["knowledge_profile"] = profile
        except Exception as exc:
            import logging
            logging.getLogger("uvicorn.error").warning(
                "Knowledge profile hydration skipped cleanly: %s", type(exc).__name__
            )

    async def _hydrate_goal_and_memory(
        self,
        state: AgentState,
        *,
        continuity_context: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Hydrate active StudyPlan/milestone progress and bounded relevant student memory
        into AgentState without raw PII or extra LLM calls (strictly read-only).
        """
        student_id = state.get("student_id")
        goal_summary = state.get("learning_goal_state")
        if self.db_session and student_id and goal_summary is None:
            try:
                goal_summary = await AutonomousGoalService.build_goal_progress_summary(
                    self.db_session,
                    student_id=student_id,
                    knowledge_profile=state.get("knowledge_profile"),
                )
                if goal_summary is not None:
                    state["learning_goal_state"] = goal_summary
                    if not state.get("learning_goal"):
                        state["learning_goal"] = goal_summary.get("title")
            except Exception:
                goal_summary = None

        pending_tasks_compact: list = []
        personal_memories: list = []
        strategy_intel: Dict[str, Any] = {}
        last_activity: Optional[Dict[str, Any]] = None
        if self.db_session and student_id:
            try:
                from backend.app.services.learning_runtime_service import (
                    LearningRuntimeService,
                    serialize_task_for_student,
                )

                task_rows = await LearningRuntimeService.list_student_tasks(
                    self.db_session,
                    student_id=student_id,
                    include_closed=False,
                    limit=3,
                )
                pending_tasks_compact = [
                    serialize_task_for_student(t) for t in task_rows
                ]
            except Exception:
                pending_tasks_compact = []

            try:
                from backend.app.services.personal_memory_service import PersonalTeacherMemoryService

                personal_memories = await PersonalTeacherMemoryService.retrieve_relevant_memories(
                    self.db_session,
                    student_id=student_id,
                    topic_id=state.get("active_topic_id"),
                    query=state.get("user_message"),
                    limit=5,
                )
                strategy_intel = await PersonalTeacherMemoryService.get_strategy_intelligence(
                    self.db_session,
                    student_id=student_id,
                    topic_id=state.get("active_topic_id"),
                )
                if not state.get("previous_teaching_strategy") and strategy_intel.get("last_delivered_strategy"):
                    state["previous_teaching_strategy"] = strategy_intel["last_delivered_strategy"]
            except Exception:
                personal_memories = []
                strategy_intel = {}

        if state.get("active_topic_id") or state.get("active_topic_name"):
            last_activity = {
                "topic_id": state.get("active_topic_id"),
                "topic_title": state.get("active_topic_name"),
                "workflow": state.get("workflow"),
            }

        if self.db_session and student_id and state.get("proactive_context") is None:
            try:
                from backend.app.services.proactive_companion_engine import (
                    build_compact_turn_proactive_context,
                )

                student_ctx_p = state.get("student_context") or {}
                state["proactive_context"] = await build_compact_turn_proactive_context(
                    self.db_session,
                    student_id=student_id,
                    fallback_language=str(
                        student_ctx_p.get("preferred_language") or state.get("preferred_language") or "te-IN"
                    ),
                )
            except Exception:
                pass

        if self.db_session and student_id and state.get("board_curriculum_context") is None:
            try:
                state["board_curriculum_context"] = await resolve_board_aware_curriculum_context(
                    self.db_session,
                    query=str(state.get("user_message") or state.get("active_topic_name") or ""),
                    student_id=student_id,
                    student_context=state.get("student_context"),
                )
            except Exception:
                pass

        # Phase AA: Selective, curriculum-isolated textbook passage retrieval (skipped for casual/unrelated chat)
        if self.db_session and state.get("textbook_passages") is None:
            try:
                from backend.app.services.textbook_knowledge_service import (
                    TextbookRetrievalService,
                    board_to_state_code,
                    should_retrieve_textbook_passages,
                )

                bc = state.get("board_curriculum_context")
                q_str = str(state.get("user_message") or state.get("user_query") or state.get("active_topic_name") or "").strip()
                wf_low = str(state.get("workflow") or "").lower()
                if should_retrieve_textbook_passages(
                    query=q_str,
                    workflow=wf_low,
                    board_curriculum_context=bc if isinstance(bc, dict) else None,
                ) and isinstance(bc, dict) and bc.get("source_board"):
                    b_c = str(bc["source_board"])
                    state["textbook_passages"] = await TextbookRetrievalService.retrieve_passages(
                        self.db_session,
                        query=q_str,
                        board_code=b_c,
                        state_code=board_to_state_code(b_c),
                        grade_num=bc.get("class_or_year"),
                        stream_code=bc.get("stream_code"),
                        subject_name=bc.get("subject_name"),
                        medium=bc.get("medium"),
                        top_k=3,
                        verified_only=True,
                    )
                else:
                    state["textbook_passages"] = []
            except Exception:
                state["textbook_passages"] = []

        if (
            self.db_session
            and student_id
            and state.get("workflow") in (WorkflowType.QUIZ_GENERATION.value, WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value, WorkflowType.CONCEPT_REMEDIATION.value)
            and state.get("prior_question_texts") is None
        ):
            try:
                from backend.app.services.question_intelligence_service import QuestionProvenanceService

                p_texts, p_hashes = await QuestionProvenanceService.get_recent_student_question_history(
                    self.db_session,
                    student_id=student_id,
                    topic_id=state.get("active_topic_id"),
                )
                state["prior_question_texts"] = p_texts
                state["prior_question_hashes"] = sorted(p_hashes)
            except Exception:
                pass

        state["relevant_memory"] = retrieve_relevant_student_memory(
            knowledge_profile=state.get("knowledge_profile"),
            goal_summary=goal_summary,
            active_misconceptions=state.get("active_misconceptions"),
            learning_preferences=state.get("learning_preferences") or state.get("student_preferences"),
            previous_teaching_strategy=state.get("previous_teaching_strategy") or state.get("teaching_strategy"),
            pending_tasks=pending_tasks_compact,
            last_meaningful_activity=last_activity,
            personal_memories=personal_memories,
            strategy_intelligence=strategy_intel,
            continuity_context=continuity_context,
        )

        # Build Unified Student Learning Objective & Conflict Resolution cleanly (0 LLM calls)
        try:
            from backend.app.services.autonomous_goal_service import detect_confusion_signal
            from backend.app.services.learning_orchestration_service import (
                build_unified_learning_objective,
            )

            student_ctx = state.get("student_context") or {}
            rem_budget = max(
                0,
                int(state.get("max_llm_budget", 1) or 1) - int(state.get("llm_call_count", 0) or 0),
            )
            objective = build_unified_learning_objective(
                student_id=str(student_id or ""),
                knowledge_profile=state.get("knowledge_profile"),
                goal_summary=goal_summary,
                active_topic_id=state.get("active_topic_id"),
                active_topic_name=state.get("active_topic_name"),
                pending_quiz=state.get("quiz_question") or state.get("pending_quiz"),
                pending_tasks=pending_tasks_compact,
                strategy_intelligence=strategy_intel,
                curriculum_topics=None,
                recommended_difficulty=state.get("recommended_difficulty"),
                exam_readiness=state.get("exam_readiness"),
                exam_preparation_plan=state.get("exam_preparation_plan"),
                loop_count=int(state.get("loop_count", 0) or 0),
                max_loops=int(state.get("maximum_loop_count", 3) or 3),
                remaining_llm_budget=rem_budget,
                confusion_detected=detect_confusion_signal(state.get("user_message")),
                language=student_ctx.get("preferred_language") or state.get("preferred_language"),
            )
            state["learning_objective"] = objective
            state["next_best_action"] = objective.get("next_best_action")
            state["stagnation_assessment"] = objective.get("stagnation_assessment")
            state["orchestration_conflicts"] = objective.get("conflict_resolution")

            conflicts = objective.get("conflict_resolution") or {}
            if conflicts.get("has_conflicts") and state.get("recommended_difficulty"):
                state["recommended_difficulty"] = conflicts["resolved_difficulty"]
                if isinstance(state.get("adaptive_recommendation"), dict):
                    state["adaptive_recommendation"] = {
                        **state["adaptive_recommendation"],
                        "difficulty": conflicts["resolved_difficulty"],
                    }

            if self.db_session and student_id and state.get("learning_outcome_profile") is None:
                from backend.app.services.learning_outcome_service import LearningOutcomeService

                if state.get("workflow") == WorkflowType.PROGRESS_CHECK.value:
                    state["learning_outcome_profile"] = await LearningOutcomeService.build_student_outcome_report(
                        self.db_session,
                        student_id=student_id,
                        topic_id=state.get("active_topic_id"),
                        knowledge_profile=state.get("knowledge_profile"),
                        language=student_ctx.get("preferred_language") or state.get("preferred_language"),
                    )
                elif state.get("active_topic_id"):
                    state["learning_outcome_profile"] = await LearningOutcomeService.get_topic_learning_outcome(
                        self.db_session,
                        student_id=student_id,
                        topic_id=str(state["active_topic_id"]),
                    )
        except Exception:
            pass

    @staticmethod
    def decide_autonomous_task_agent_action(task_type: str) -> Dict[str, str]:
        """Deterministically route persistent task types to their target agent without LLM calls."""
        mapping = {
            "revision_due": {"agent": "quiz_agent", "workflow": WorkflowType.QUIZ_GENERATION.value},
            "resume_quiz": {"agent": "evaluation_agent", "workflow": WorkflowType.EVALUATION_WITH_REMEDIATION.value},
            "practice_misconception": {"agent": "teaching_agent", "workflow": WorkflowType.CONCEPT_REMEDIATION.value},
            "revisit_weak_concept": {"agent": "teaching_agent", "workflow": WorkflowType.CONCEPT_REMEDIATION.value},
            "complete_milestone": {"agent": "quiz_agent", "workflow": WorkflowType.QUIZ_GENERATION.value},
            "continue_goal": {"agent": "study_planner", "workflow": WorkflowType.STUDY_PLANNING.value},
        }
        return mapping.get(task_type, {"agent": "orchestrator", "workflow": WorkflowType.DIRECT_TEACHING.value})

    async def _hydrate_goal_proposal_preview(
        self,
        state: AgentState,
        *,
        goal_title: str,
        target_days: int,
        msg: str,
    ) -> None:
        """
        Compute read-only milestone preview in orchestrator BEFORE voice.py closes
        orchestrator_db_session prior to downstream streaming nodes.
        """
        student_id = state.get("student_id")
        if not self.db_session or not student_id:
            return
        try:
            from datetime import datetime, timedelta, timezone
            from sqlalchemy import select
            from backend.app.db.models.student import Student

            student = (
                await self.db_session.execute(select(Student).where(Student.id == student_id))
            ).scalar_one_or_none()
            if student is None:
                return
            subject, topics = await AutonomousGoalService._find_aligned_topics_for_goal(
                self.db_session,
                student,
                explicit_topic_id=state.get("active_topic_id"),
                topic_hint=state.get("active_topic_name") or msg or goal_title,
            )
            if not subject or not topics:
                return

            ref_now = datetime.now(timezone.utc)
            bounded_days = max(1, min(90, int(target_days or 7)))
            milestones_preview = [
                {
                    "sequence_order": idx,
                    "topic_id": t.id,
                    "topic_title": t.chapter_title,
                    "target_completion_date": (
                        ref_now + timedelta(days=max(1, round((bounded_days * idx) / len(topics))))
                    )
                    .date()
                    .isoformat(),
                    "is_completed": False,
                }
                for idx, t in enumerate(topics, start=1)
            ]
            state["learning_goal"] = goal_title
            state["learning_objectives"] = [m["topic_title"] for m in milestones_preview]
            state["_pending_goal_proposal"] = {
                "title": goal_title,
                "target_days": bounded_days,
                "explicit_topic_id": state.get("active_topic_id"),
                "topic_hint": state.get("active_topic_name") or msg,
                "auto_confirm": bool(state.get("_goal_auto_confirm", False)),
            }
            if not isinstance(state.get("learning_goal_state"), dict):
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
                agent_name="orchestrator",
                decision="proposed_learning_goal",
                reason="Prepared curriculum-aligned learning milestones awaiting student confirmation",
                evidence=f"milestones={len(milestones_preview)}",
                requires_consent=True,
            )
        except Exception:
            return
