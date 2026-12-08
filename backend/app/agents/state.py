import datetime
from typing import TypedDict, Optional, List, Dict, Any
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
    active_topic_id: Optional[str]  # Preserved
    active_topic_name: Optional[str]  # Preserved
    verified_formulas_json: Optional[str]  # Preserved
    learning_objectives_json: Optional[str]  # Preserved

    # -------------------------------------------------------------------------
    # 3. Learning Plan & Milestones
    # -------------------------------------------------------------------------
    learning_goal: Optional[str]
    learning_plan: Optional[Dict[str, Any]]
    learning_objectives: Optional[List[str]]
    current_learning_step: int
    completed_steps: List[str]
    study_plan_output: Optional[Dict[str, Any]]  # Preserved

    # -------------------------------------------------------------------------
    # 4. Teaching & Pedagogy
    # -------------------------------------------------------------------------
    explanation: Optional[str]
    explanation_language: Optional[str]
    examples: Optional[List[str]]
    teaching_method: Optional[str]  # "standard", "remedial", "prerequisite_review", "socratic"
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

    # -------------------------------------------------------------------------
    # 6. Evaluation & Diagnosis
    # -------------------------------------------------------------------------
    evaluation_result: Optional[Dict[str, Any]]  # Preserved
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
    performance_analysis: Optional[Dict[str, Any]]  # Preserved

    # -------------------------------------------------------------------------
    # 8. Orchestration, Safeguards & Execution Tracing
    # -------------------------------------------------------------------------
    workflow: str
    current_agent: str
    next_agent: Optional[str]
    agent_execution_history: List[Dict[str, Any]]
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

    # -------------------------------------------------------------------------
    # 9. Output Artifacts & Response
    # -------------------------------------------------------------------------
    conversation_history: List[Dict[str, str]]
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
    }
    state["agent_execution_history"].append(trace_entry)
