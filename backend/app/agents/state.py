import datetime
import re
from typing import TypedDict, Optional, List, Dict, Any, Tuple
from enum import Enum

class WorkflowType(str, Enum):
    DIRECT_TEACHING = "DIRECT_TEACHING"
    QUIZ_GENERATION = "QUIZ_GENERATION"
    EVALUATION_ONLY = "EVALUATION_ONLY"
    EVALUATION_WITH_REMEDIATION = "EVALUATION_WITH_REMEDIATION"
    EVALUATION_REMEDIATION_AND_QUIZ = "EVALUATION_REMEDIATION_AND_QUIZ"
    STUDY_PLANNING = "STUDY_PLANNING"
    STUDY_PLANNING_WITH_MENTOR = "STUDY_PLANNING_WITH_MENTOR"
    STUDENT_MENTORSHIP = "STUDENT_MENTORSHIP"
    PROGRESS_CHECK = "PROGRESS_CHECK"
    CONCEPT_REMEDIATION = "CONCEPT_REMEDIATION"
    COLLABORATIVE_LEARNING = "COLLABORATIVE_LEARNING"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"

WORKFLOW_LLM_BUDGETS: Dict[str, int] = {
    WorkflowType.OUT_OF_SCOPE.value: 0,
    WorkflowType.STUDY_PLANNING.value: 1,
    WorkflowType.STUDY_PLANNING_WITH_MENTOR.value: 2,
    WorkflowType.STUDENT_MENTORSHIP.value: 1,
    WorkflowType.PROGRESS_CHECK.value: 1,
    WorkflowType.DIRECT_TEACHING.value: 1,
    WorkflowType.COLLABORATIVE_LEARNING.value: 2,
    WorkflowType.QUIZ_GENERATION.value: 1,
    WorkflowType.EVALUATION_ONLY.value: 1,
    WorkflowType.EVALUATION_WITH_REMEDIATION.value: 2,
    WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value: 3,
    WorkflowType.CONCEPT_REMEDIATION.value: 2,
}

# Authoritative Graph Hop Limit (MAX_GRAPH_HOPS = 6):
# Bounds DAG execution to at most 6 agent hops per turn, strictly preventing runaway recursion.
# The longest legitimate collaborative multi-agent path in this system requires at most 5 hops
# (e.g., orchestrator -> evaluation -> performance -> teacher -> quiz -> END).
# Setting this invariant strictly at 6 preserves full workflow execution while providing ironclad cycle termination.
MAX_GRAPH_HOPS = 6
DEFAULT_MAX_LOOPS = 3

class AgentState(TypedDict, total=False):
    # -------------------------------------------------------------------------
    # 1. Student Context & Profile
    # -------------------------------------------------------------------------
    student_id: str
    conversation_id: Optional[str]
    session_id: Optional[str]
    education_level: Optional[str]
    grade_or_year: Optional[int]
    group_stream: Optional[str]
    preferred_language: Optional[str]
    learning_preferences: Optional[Dict[str, Any]]
    student_preferences: Optional[Dict[str, Any]]
    proactive_context: Optional[Dict[str, Any]]
    active_misconceptions: Optional[List[Dict[str, Any]]]
    resolved_misconceptions: Optional[List[Dict[str, Any]]]
    is_revision_due: Optional[bool]
    student_context: Dict[str, Any]  # Preserved for backward compatibility

    # -------------------------------------------------------------------------
    # 2. Learning Intent & Curriculum Grounding
    # -------------------------------------------------------------------------
    user_query: Optional[str]
    user_message: str  # Preserved for backward compatibility
    intent: Optional[str]
    requested_subject: Optional[str]
    curriculum_topic_id: Optional[str]
    curriculum_topic_title: Optional[str]
    curriculum_resolution_status: Optional[str]
    curriculum_context: Optional[Dict[str, Any]]
    board_curriculum_context: Optional[Dict[str, Any]]
    textbook_passages: Optional[List[Dict[str, Any]]]
    active_topic_id: Optional[str]  # Preserved
    active_topic_name: Optional[str]  # Preserved
    verified_formulas_json: Optional[str]  # Preserved
    learning_objectives_json: Optional[str]  # Preserved

    # -------------------------------------------------------------------------
    # 3. Learning Plan & Milestones
    # -------------------------------------------------------------------------
    learning_goal: Optional[str]
    learning_goal_state: Optional[Dict[str, Any]]
    learning_plan: Optional[Dict[str, Any]]
    learning_objectives: Optional[List[str]]
    current_learning_step: int
    completed_steps: List[str]
    study_plan_output: Optional[Dict[str, Any]]  # Preserved
    relevant_memory: Optional[Dict[str, Any]]
    learning_objective: Optional[Dict[str, Any]]
    next_best_action: Optional[Dict[str, Any]]
    stagnation_assessment: Optional[Dict[str, Any]]
    orchestration_conflicts: Optional[Dict[str, Any]]

    # -------------------------------------------------------------------------
    # 4. Teaching & Pedagogy
    # -------------------------------------------------------------------------
    explanation: Optional[str]
    explanation_language: Optional[str]
    examples: Optional[List[str]]
    teaching_method: Optional[str]  # "standard", "remedial", "prerequisite_review", "socratic"
    teaching_strategy: Optional[str]
    previous_teaching_strategy: Optional[str]
    tutor_self_evaluation: Optional[Dict[str, Any]]
    student_understanding_signal: Optional[str]  # "understood", "confused", "needs_practice", "untested"

    # -------------------------------------------------------------------------
    # 5. Quiz & Assessment State
    # -------------------------------------------------------------------------
    quiz_id: Optional[str]
    current_question_id: Optional[str]
    quiz_question: Optional[Dict[str, Any]]  # Preserved
    quiz_questions: Optional[List[Dict[str, Any]]]
    student_answer: Optional[str]  # Preserved
    student_answers: Optional[List[Dict[str, Any]]]
    pending_quiz: Optional[Dict[str, Any]]
    quiz_status: Optional[str]
    assessment_blueprint: Optional[Dict[str, Any]]
    prior_question_texts: Optional[List[str]]
    prior_question_hashes: Optional[List[str]]
    question_quality_audit: Optional[Dict[str, Any]]

    # -------------------------------------------------------------------------
    # 6. Evaluation & Diagnosis
    # -------------------------------------------------------------------------
    evaluation_result: Optional[Dict[str, Any]]  # Preserved
    evaluation_diagnosis: Optional[Dict[str, Any]]
    correctness: Optional[bool]
    score: Optional[float]
    misconceptions: Optional[List[str]]
    remediation_recommendations: Optional[str]

    # -------------------------------------------------------------------------
    # 7. Performance & Mastery
    # -------------------------------------------------------------------------
    previous_mastery: Optional[float]
    current_mastery: Optional[float]
    weak_concepts: Optional[List[str]]
    learning_history: Optional[List[Dict[str, Any]]]
    recommended_difficulty: Optional[str]
    adaptive_recommendation: Optional[Dict[str, Any]]
    performance_analysis: Optional[Dict[str, Any]]  # Preserved
    knowledge_profile: Optional[Dict[str, Any]]
    learning_outcome_profile: Optional[Dict[str, Any]]
    exam_readiness: Optional[Dict[str, Any]]
    exam_preparation_plan: Optional[Dict[str, Any]]
    exam_mistake_analysis: Optional[Dict[str, Any]]
    active_mock_exam: Optional[Dict[str, Any]]
    _pending_mock_request: Optional[Dict[str, Any]]

    # -------------------------------------------------------------------------
    # 8. Orchestration, Safeguards & Execution Tracing
    # -------------------------------------------------------------------------
    workflow: str
    current_agent: str
    next_agent: Optional[str]
    agent_execution_history: List[Dict[str, Any]]
    agent_handoffs: List[Dict[str, Any]]
    autonomous_decisions: List[Dict[str, Any]]
    handoff_reason: Optional[str]
    correlation_id: Optional[str]
    trace_id: Optional[str]
    retry_count: int
    loop_count: int
    maximum_loop_count: int
    hop_count: int
    llm_call_count: int
    max_llm_budget: int
    llm_usage_events: List[Dict[str, Any]]
    token_usage_summary: Optional[Dict[str, Any]]
    completion_status: Optional[str]
    is_terminal: bool
    error: Optional[str]
    error_state: Optional[Dict[str, Any]]
    executed_agents: Optional[List[str]]
    agent_durations_ms: Optional[Dict[str, float]]

    # -------------------------------------------------------------------------
    # 9. Output Artifacts & Response
    # -------------------------------------------------------------------------
    conversation_history: List[Dict[str, str]]
    image_attachment: Optional[Dict[str, Any]]
    multimodal_context: Optional[Dict[str, Any]]
    final_response: str
    structured_content: Optional[Dict[str, Any]]
    speech_text: Optional[str]
    visual_content: Optional[str]


def record_agent_trace(
    state: AgentState,
    agent_name: str,
    outcome: str = "success",
    handoff_reason: Optional[str] = None,
    error: Optional[str] = None,
    duration_ms: Optional[float] = None,
) -> None:
    """Record a structured execution trace entry into the shared agent state."""
    from backend.app.services.observability import get_current_trace_context, redact_sensitive_text

    if "agent_execution_history" not in state or state["agent_execution_history"] is None:
        state["agent_execution_history"] = []

    ctx = get_current_trace_context()
    corr_id = state.get("correlation_id") or (ctx.correlation_id if ctx is not None else None)
    tr_id = state.get("trace_id") or (ctx.trace_id if ctx is not None else None)

    trace_entry = {
        "session_id": state.get("conversation_id") or state.get("session_id"),
        "correlation_id": corr_id,
        "trace_id": tr_id,
        "agent": agent_name,
        "hop": state.get("hop_count", 0),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "outcome": outcome,
        "handoff_reason": handoff_reason,
        "workflow": state.get("workflow"),
        "loop_count": state.get("loop_count", 0),
        "error": redact_sensitive_text(error) if error else None,
        "duration_ms": round(float(duration_ms), 2) if duration_ms is not None else None,
    }
    state["agent_execution_history"].append(trace_entry)


def record_agent_duration(state: AgentState, node_name: str, duration_ms: float) -> None:
    """Track cumulative execution duration per agent node in `state['agent_durations_ms']`."""
    durations = state.get("agent_durations_ms")
    if not isinstance(durations, dict):
        durations = {}
    prev = float(durations.get(node_name) or 0.0)
    durations[node_name] = round(prev + max(0.0, float(duration_ms)), 2)
    state["agent_durations_ms"] = durations


def validate_agent_transition(node_name: str, state: AgentState) -> Tuple[bool, Optional[str]]:
    """
    Validate runtime transition invariants before executing a graph node:
      1. Prevent duplicate execution of the same agent within a single turn.
      2. Block non-terminal transitions once `is_terminal` is set or hop/loop caps are reached.
      3. Enforce evaluation entry preconditions (quiz question or student answer required).
    """
    executed = state.get("executed_agents") or []
    if node_name in executed:
        return False, f"duplicate_execution:{node_name}"

    if state.get("is_terminal"):
        return False, f"already_terminal:{node_name}"

    if int(state.get("hop_count", 0) or 0) >= MAX_GRAPH_HOPS:
        return False, f"hop_limit_reached:{node_name}"

    if int(state.get("loop_count", 0) or 0) >= int(state.get("maximum_loop_count", DEFAULT_MAX_LOOPS) or DEFAULT_MAX_LOOPS):
        if node_name != "orchestrator":
            return False, f"loop_limit_reached:{node_name}"

    if node_name == "evaluation":
        has_q = isinstance(state.get("quiz_question"), dict) and bool(state.get("quiz_question"))
        has_ans = bool(str(state.get("student_answer") or state.get("user_message") or "").strip())
        if not (has_q or has_ans):
            return False, "invalid_evaluation_without_question_or_answer"

    return True, None


def record_agent_handoff(
    state: AgentState,
    *,
    from_agent: str,
    to_agent: str,
    action: str,
    reason: str,
    strategy: Optional[str] = None,
    goal_topic_id: Optional[str] = None,
    requires_consent: bool = False,
) -> Dict[str, Any]:
    """
    Record an explicit, bounded, privacy-safe multi-agent handoff contract in state.
    Never stores raw student answers, prompts, or secrets.
    """
    if "agent_handoffs" not in state or state["agent_handoffs"] is None:
        state["agent_handoffs"] = []

    contract = {
        "hop": int(state.get("hop_count", 0) or 0),
        "from_agent": from_agent,
        "to_agent": to_agent,
        "action": action,
        "reason": str(reason)[:200],
        "strategy": strategy,
        "goal_topic_id": goal_topic_id,
        "requires_consent": bool(requires_consent),
        "budget_remaining": max(
            0, int(state.get("max_llm_budget", 1) or 1) - int(state.get("llm_call_count", 0) or 0)
        ),
    }
    # Bound list length strictly to MAX_GRAPH_HOPS + 2
    state["agent_handoffs"].append(contract)
    if len(state["agent_handoffs"]) > MAX_GRAPH_HOPS + 2:
        state["agent_handoffs"] = state["agent_handoffs"][-(MAX_GRAPH_HOPS + 2):]
    return contract


def record_autonomous_decision(
    state: AgentState,
    *,
    agent_name: str,
    decision: str,
    reason: str,
    evidence: Optional[str] = None,
    requires_consent: bool = False,
) -> Dict[str, Any]:
    """Append an auditable, bounded autonomous decision trace without storing PII."""
    if "autonomous_decisions" not in state or state["autonomous_decisions"] is None:
        state["autonomous_decisions"] = []

    entry = {
        "agent": agent_name,
        "hop": int(state.get("hop_count", 0) or 0),
        "decision": decision,
        "reason": str(reason)[:200],
        "evidence": str(evidence)[:120] if evidence else None,
        "requires_consent": bool(requires_consent),
    }
    state["autonomous_decisions"].append(entry)
    if len(state["autonomous_decisions"]) > 10:
        state["autonomous_decisions"] = state["autonomous_decisions"][-10:]
    return entry


_EXPLICIT_EXPLAIN_RE = re.compile(
    r"\b(explain(?:\s+in\s+detail)?|teach(?:\s+me)?(?:\s+again)?|re[- ]?teach|"
    r"help\s+me\s+understand|walk\s+me\s+through|in\s+detail|step\s+by\s+step|why)\b",
    re.IGNORECASE,
)
_EXPLICIT_EXPLAIN_TELUGU = (
    "వివరించు",
    "వివరంగా",
    "మళ్లీ చెప్పు",
    "మళ్లీ వివరించండి",
    "ఎందుకు",
    "అర్థం కాలేదు",
)


def _has_sufficient_evaluation_explanation(eval_res: Dict[str, Any]) -> bool:
    """
    Return True only when EvaluationAgent already produced substantive feedback AND
    either a worked multi-step solution or thorough conceptual explanation.
    Generic errors/short templates fail closed (returning False) so TeachingAgent helps.
    """
    if not isinstance(eval_res, dict):
        return False

    feedback = str(eval_res.get("feedback") or "").strip()
    solution = str(eval_res.get("step_by_step_solution") or "").strip()
    fb_lower = feedback.lower()

    if not feedback or "evaluation error" in fb_lower or fb_lower.startswith("the expected answer is:"):
        return False

    has_substantive_feedback = len(feedback) >= 40 or len(feedback.split()) >= 7
    if not has_substantive_feedback:
        return False

    sol_lower = solution.lower()
    has_substantive_solution = (
        len(solution) >= 55
        or "\n" in solution
        or "step" in sol_lower
        or len(feedback) >= 120
    )
    return has_substantive_solution


def should_invoke_teacher_remediation(state: AgentState) -> Tuple[bool, str]:
    """
    Decide conservatively whether an incorrect/remediation turn needs TeachingAgent.

    Skips redundant TeachingAgent LLM generation ONLY when:
    - EvaluationAgent already provided a sufficient explanation/solution,
    - Student did not ask for detailed teaching or re-explanation, AND
    - Student is not showing repeated struggle (loop_count == 0, no prior active
      misconceptions, and < 2 accumulated weak concepts).
    """
    wf = state.get("workflow")
    if wf == WorkflowType.CONCEPT_REMEDIATION.value:
        return True, "concept_remediation_workflow"

    eval_res = state.get("evaluation_result")
    if not isinstance(eval_res, dict) or not eval_res:
        if wf in (
            WorkflowType.EVALUATION_WITH_REMEDIATION.value,
            WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value,
        ):
            return True, "missing_evaluation_result"
        return False, "no_remediation_workflow"

    if eval_res.get("is_correct") is True:
        return False, "answer_correct"

    msg = str(state.get("user_message") or state.get("user_query") or "").strip().lower()
    if _EXPLICIT_EXPLAIN_RE.search(msg) or any(tok in msg for tok in _EXPLICIT_EXPLAIN_TELUGU):
        return True, "explicit_explanation_requested"

    if int(state.get("loop_count", 0) or 0) >= 1:
        return True, "repeated_struggle_remediation_count"

    if len(state.get("active_misconceptions") or []) >= 1:
        return True, "persistent_active_misconception"

    if len(state.get("weak_concepts") or []) >= 2:
        return True, "multiple_weak_concepts"

    if not _has_sufficient_evaluation_explanation(eval_res):
        return True, "evaluation_explanation_insufficient"

    return False, "evaluation_explanation_sufficient"


def _parse_numeric_grade(raw_grade: Any) -> Optional[int]:
    """Parse integer grade or year safely without guessing when absent or invalid."""
    if raw_grade is None or isinstance(raw_grade, bool):
        return None
    if isinstance(raw_grade, int):
        return raw_grade if 1 <= raw_grade <= 12 else None
    text = str(raw_grade).strip()
    m = re.search(r"\b(\d{1,2})\b", text)
    if not m:
        return None
    val = int(m.group(1))
    return val if 1 <= val <= 12 else None


def resolve_student_tier_profile(
    student_context: Optional[Dict[str, Any]],
    fallback_state: Optional[AgentState] = None,
) -> Dict[str, Any]:
    """
    Normalize student education tier metadata without fabricating missing grade or stream.

    Returns:
        Dict with keys: `tier_key`, `education_level`, `grade_or_year`, `group_stream`, `label`.
    """
    ctx = student_context if isinstance(student_context, dict) else {}
    raw_level = ctx.get("education_level")
    if raw_level is None and isinstance(fallback_state, dict):
        raw_level = fallback_state.get("education_level")
    norm_level = str(raw_level).strip().lower() if isinstance(raw_level, str) and raw_level.strip() else None

    raw_grade = ctx.get("grade_or_year")
    if raw_grade is None and isinstance(fallback_state, dict):
        raw_grade = fallback_state.get("grade_or_year")
    grade_num = _parse_numeric_grade(raw_grade)

    raw_stream = ctx.get("group_stream")
    if raw_stream is None and isinstance(fallback_state, dict):
        raw_stream = fallback_state.get("group_stream")
    stream_norm: Optional[str] = None
    if isinstance(raw_stream, str):
        s_clean = raw_stream.strip().upper()
        if s_clean == "MPC":
            stream_norm = "MPC"
        elif s_clean == "BIPC":
            stream_norm = "BiPC"

    if norm_level in ("school", "high_school", "primary", "secondary"):
        canonical_level: Optional[str] = "school"
        if grade_num is not None and 1 <= grade_num <= 5:
            tier_key = "school_primary"
        elif grade_num is not None and 6 <= grade_num <= 10:
            tier_key = "school_secondary"
        else:
            tier_key = "school_unspecified_grade"
        label = (
            f"a school grade {grade_num} student"
            if grade_num is not None
            else "a school student (grade unspecified)"
        )
        return {
            "tier_key": tier_key,
            "education_level": canonical_level,
            "grade_or_year": grade_num,
            "group_stream": None,
            "label": label,
        }

    if norm_level in ("intermediate", "higher_secondary", "junior_college") or stream_norm in ("MPC", "BiPC"):
        canonical_level = "intermediate"
        if stream_norm == "MPC":
            tier_key = "intermediate_mpc"
        elif stream_norm == "BiPC":
            tier_key = "intermediate_bipc"
        else:
            tier_key = "intermediate_unspecified_stream"

        clean_year = grade_num if grade_num in (1, 2) else None
        if clean_year is not None and stream_norm is not None:
            label = f"an intermediate grade {clean_year} student ({stream_norm})"
        elif clean_year is not None:
            label = f"an intermediate grade {clean_year} student (stream unspecified)"
        elif stream_norm is not None:
            label = f"an intermediate student ({stream_norm})"
        else:
            label = "an intermediate student (stream unspecified)"
        return {
            "tier_key": tier_key,
            "education_level": canonical_level,
            "grade_or_year": clean_year,
            "group_stream": stream_norm,
            "label": label,
        }

    return {
        "tier_key": "general_fallback",
        "education_level": None,
        "grade_or_year": None,
        "group_stream": None,
        "label": "a student (tier/grade unspecified)",
    }


def format_compact_knowledge_signals(state: AgentState) -> str:
    """
    Format a bounded, privacy-safe summary of the student's Knowledge & Mastery Profile
    for downstream agent prompts without leaking raw answers or conversation history.
    """
    kp = state.get("knowledge_profile")
    if not isinstance(kp, dict):
        return ""

    parts: List[str] = []
    strong = [x.get("topic_title") for x in (kp.get("strong_topics") or [])[:3] if x.get("topic_title")]
    weak = [x.get("topic_title") for x in (kp.get("weak_topics") or [])[:3] if x.get("topic_title")]
    rev_due = [x.get("topic_title") for x in (kp.get("revision_due_topics") or [])[:3] if x.get("topic_title")]
    insuff = [x.get("topic_title") for x in (kp.get("insufficient_evidence_topics") or [])[:3] if x.get("topic_title")]
    declining = [x.get("topic_title") for x in (kp.get("declining_topics") or [])[:3] if x.get("topic_title")]
    rep_misc = [
        f"{x.get('title')} ({x.get('occurrence_count')}x)"
        for x in (kp.get("repeated_misconceptions") or [])[:3]
        if x.get("title")
    ]

    if strong:
        parts.append(f"- Strong topics: {', '.join(strong)}")
    if weak:
        parts.append(f"- Weak topics needing practice: {', '.join(weak)}")
    if rev_due:
        parts.append(f"- Topics due for revision: {', '.join(rev_due)}")
    if insuff:
        parts.append(f"- Insufficient-evidence topics (<3 attempts): {', '.join(insuff)}")
    if declining:
        parts.append(f"- Recent declining trend in: {', '.join(declining)}")
    if rep_misc:
        parts.append(f"- Repeated misconceptions: {', '.join(rep_misc)}")

    active_tp = kp.get("active_topic")
    if isinstance(active_tp, dict) and active_tp.get("topic_title"):
        t_status = active_tp.get("status")
        t_trend = active_tp.get("trend")
        t_ev = active_tp.get("evidence_level")
        parts.append(
            f"- Active topic ({active_tp['topic_title']}): status={t_status}, evidence={t_ev}, trend={t_trend}"
        )

    if not parts:
        return ""
    return "Knowledge Profile Signals:\n" + "\n".join(parts) + "\n"


def format_recent_conversation_context(
    state: AgentState,
    *,
    max_turns: int = 2,
    max_chars_per_msg: int = 180,
) -> str:
    """
    Format a strictly bounded summary of recent conversation turns so the tutor
    remembers prior explanations and follow-ups without unbounded prompt growth.
    """
    history = state.get("conversation_history") or []
    if not isinstance(history, list) or not history:
        return ""
    max_entries = max(2, max_turns * 2)
    recent = [
        item for item in history[-max_entries:]
        if isinstance(item, dict) and item.get("role") in ("user", "assistant") and item.get("content")
    ]
    if not recent:
        return ""
    lines: List[str] = []
    for item in recent:
        role_label = "Student" if item["role"] == "user" else "Tutor"
        snippet = str(item["content"]).replace("\n", " ").strip()
        if len(snippet) > max_chars_per_msg:
            snippet = snippet[: max_chars_per_msg - 3].rstrip() + "..."
        lines.append(f"- {role_label}: {snippet}")
    return "Recent Conversation Continuity:\n" + "\n".join(lines) + "\n"


def format_personal_teacher_context(
    state: AgentState,
    agent_role: str,
    *,
    max_lines: int = 4,
) -> str:
    """
    Format a strictly bounded, role-specific persistent memory slice plus
    board-accurate curriculum grounding for the specified agent without injecting
    raw answers, transcripts, or full-board syllabus dumps.
    """
    from backend.app.services.curriculum_intelligence_service import (
        format_curriculum_grounding_context,
    )

    lines: List[str] = []
    rel_mem = state.get("relevant_memory")
    if isinstance(rel_mem, dict):
        slices = rel_mem.get("agent_slices") or {}
        raw_lines = slices.get(agent_role) or []
        lines.extend(
            f"- {str(item).strip()[:180]}"
            for item in raw_lines[:max_lines]
            if isinstance(item, str) and item.strip()
        )
        cont = rel_mem.get("continuity_context")
        if agent_role == "teaching_agent" and isinstance(cont, dict) and cont.get("continuity_reason"):
            lines.append(f"- Resumed continuity mode: {cont['continuity_reason']} (build on prior session cleanly)")
        obj = state.get("learning_objective")
        if isinstance(obj, dict):
            nba = obj.get("next_best_action") or {}
            if agent_role == "teaching_agent" and nba.get("action_label"):
                lines.append(f"- Unified objective: {obj.get('objective_title', 'Study Progression')} | Next step: {nba['action_label']}")
            elif agent_role == "study_planner" and obj.get("revision_queue"):
                rev_titles = ", ".join(str(r.get("topic_title") or r.get("topic_id")) for r in obj["revision_queue"][:2])
                if rev_titles:
                    lines.append(f"- Priority revision queue: {rev_titles}")

    p_ctx = state.get("proactive_context")
    if isinstance(p_ctx, dict) and agent_role in ("teaching_agent", "student_mentor", "study_planner"):
        pref_mode = p_ctx.get("preferred_interaction_mode")
        if pref_mode == "voice":
            lines.append("- Delivery preference: Keep explanations crisp and natural for spoken listening.")
        elif pref_mode == "text":
            lines.append("- Delivery preference: Clear scannable structure for reading.")
        if p_ctx.get("in_quiet_period") or p_ctx.get("proactive_opt_in") is False:
            lines.append("- Quiet boundary: Answer directly without unsolicited reminders or extra nudges.")

    board_block = format_curriculum_grounding_context(state, agent_role)
    bp = state.get("assessment_blueprint")
    if isinstance(bp, dict) and agent_role in ("quiz_agent", "teaching_agent", "evaluation_agent", "study_planner"):
        fmt = bp.get("question_format") or "short_answer"
        cog = bp.get("cognitive_level") or "understand"
        ver = bp.get("verification_status") or "pending_verification"
        lines.append(
            f"- Assessment Blueprint: format={fmt}, cognitive={cog}, syllabus_status={ver} (never invent board weightage)"
        )
    diag = state.get("evaluation_diagnosis")
    if isinstance(diag, dict) and agent_role in ("teaching_agent", "study_planner", "student_mentor"):
        cat = diag.get("diagnosis_category")
        if cat:
            lines.append(f"- Recent Assessment Diagnosis: {cat}")
    if not lines and not board_block:
        return ""
    header = f"Personal Teacher Context ({agent_role}):\n" + "\n".join(lines) + "\n" if lines else ""
    return f"{header}{board_block}"
