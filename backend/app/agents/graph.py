from typing import Optional, Dict, Any
from langgraph.graph import StateGraph, END
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.state import (
    AgentState,
    WorkflowType,
    MAX_GRAPH_HOPS,
    DEFAULT_MAX_LOOPS,
    record_agent_trace,
    should_invoke_teacher_remediation,
)
from backend.app.agents.orchestrator import MasterOrchestrator
from backend.app.agents.planner import StudyPlanner
from backend.app.agents.teacher import TeachingAgent
from backend.app.agents.quiz import QuizAgent
from backend.app.agents.evaluation import EvaluationAgent
from backend.app.agents.performance import PerformanceAnalyst
from backend.app.agents.mentor import StudentMentor

async def out_of_scope_node(state: AgentState) -> AgentState:
    """Terminal node for out-of-scope or redirected queries."""
    state["is_terminal"] = True
    record_agent_trace(
        state=state,
        agent_name="out_of_scope",
        outcome="terminated_out_of_scope",
        handoff_reason="Query concluded at out-of-scope terminal node",
    )
    return state

async def circuit_breaker_node(state: AgentState) -> AgentState:
    """Circuit breaker terminal node preventing graph recursion or infinite loops."""
    state["is_terminal"] = True
    state["final_response"] = (
        "గరిష్ట సంభాషణ పరిమితి (6 hops) ముగిసింది. మీ సందేశం భద్రంగా రికార్డ్ చేయబడింది.\n"
        "(Circuit breaker activated: turn execution limit reached. Output safely terminated.)"
    )
    record_agent_trace(
        state=state,
        agent_name="circuit_breaker",
        outcome="circuit_breaker_terminated",
        handoff_reason="Hop limit or loop limit circuit breaker reached",
    )
    return state

def create_agent_graph(
    llm_service: Optional[object] = None,
    db_session: Optional[AsyncSession] = None,
):
    """
    Construct and compile the 7-Agent LangGraph StateGraph.
    Enforces workflow routing, hop counter circuit breaking, and LLM call budgets.
    """
    # 1. Instantiate the 7 specialized agents
    orchestrator = MasterOrchestrator(llm_service, db_session=db_session)
    planner = StudyPlanner(llm_service, db_session=db_session)
    teacher = TeachingAgent(llm_service)
    quiz = QuizAgent(llm_service)
    evaluation = EvaluationAgent(llm_service)
    performance = PerformanceAnalyst(llm_service)
    mentor = StudentMentor(llm_service)

    # 2. Initialize StateGraph
    builder = StateGraph(AgentState)

    # 3. Add Agent Nodes
    builder.add_node("orchestrator", orchestrator.execute)
    builder.add_node("planner", planner.execute)
    builder.add_node("teacher", teacher.execute)
    builder.add_node("quiz", quiz.execute)
    builder.add_node("evaluation", evaluation.execute)
    builder.add_node("performance", performance.execute)
    builder.add_node("mentor", mentor.execute)
    builder.add_node("out_of_scope", out_of_scope_node)
    builder.add_node("circuit_breaker", circuit_breaker_node)

    # 4. Set Entry Point
    builder.set_entry_point("orchestrator")

    # 5. Define Conditional Routing from Orchestrator
    def route_orchestrator(state: AgentState) -> str:
        if state.get("hop_count", 0) >= MAX_GRAPH_HOPS or state.get("loop_count", 0) >= state.get("maximum_loop_count", DEFAULT_MAX_LOOPS):
            return "circuit_breaker"
        if state.get("is_terminal"):
            return "out_of_scope"

        wf = state.get("workflow")
        if wf == WorkflowType.OUT_OF_SCOPE.value:
            return "out_of_scope"
        elif wf in (WorkflowType.STUDY_PLANNING.value, WorkflowType.STUDY_PLANNING_WITH_MENTOR.value, WorkflowType.COLLABORATIVE_LEARNING.value):
            return "planner"
        elif wf == WorkflowType.STUDENT_MENTORSHIP.value:
            return "mentor"
        elif wf in (WorkflowType.PROGRESS_CHECK.value, WorkflowType.CONCEPT_REMEDIATION.value):
            return "performance"
        elif wf == WorkflowType.DIRECT_TEACHING.value:
            return "teacher"
        elif wf == WorkflowType.QUIZ_GENERATION.value:
            return "quiz"
        elif wf in (
            WorkflowType.EVALUATION_ONLY.value,
            WorkflowType.EVALUATION_WITH_REMEDIATION.value,
            WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value,
        ):
            return "evaluation"
        return "out_of_scope"

    builder.add_conditional_edges(
        "orchestrator",
        route_orchestrator,
        {
            "out_of_scope": "out_of_scope",
            "planner": "planner",
            "mentor": "mentor",
            "teacher": "teacher",
            "quiz": "quiz",
            "evaluation": "evaluation",
            "performance": "performance",
            "circuit_breaker": "circuit_breaker",
        }
    )

    # 6. Evaluation -> Performance (deterministic analysis)
    builder.add_edge("evaluation", "performance")

    # 7. Routing from Planner
    def route_planner(state: AgentState) -> str:
        if state.get("hop_count", 0) >= MAX_GRAPH_HOPS:
            return "circuit_breaker"

        wf = state.get("workflow")
        if wf == WorkflowType.COLLABORATIVE_LEARNING.value:
            return "teacher"  # Plan is formulated, now deliver grounded lesson
        elif wf == WorkflowType.STUDY_PLANNING_WITH_MENTOR.value:
            return "mentor"   # Schedule formulated, now mentor on study habits
        return "end"

    builder.add_conditional_edges(
        "planner",
        route_planner,
        {
            "teacher": "teacher",
            "mentor": "mentor",
            "end": END,
            "circuit_breaker": "circuit_breaker",
        }
    )

    # 8. Routing from Performance Analyst based on Workflow & Evaluation
    def route_performance(state: AgentState) -> str:
        if state.get("hop_count", 0) >= MAX_GRAPH_HOPS:
            return "circuit_breaker"

        wf = state.get("workflow")
        eval_res = state.get("evaluation_result") or {}
        is_correct = eval_res.get("is_correct", False)

        # Progress check routes to StudentMentor for encouraging review
        if wf == WorkflowType.PROGRESS_CHECK.value:
            return "mentor"

        if wf == WorkflowType.EVALUATION_ONLY.value:
            return "end"

        if wf == WorkflowType.EVALUATION_WITH_REMEDIATION.value:
            if not is_correct:
                needs_teacher, _ = should_invoke_teacher_remediation(state)
                if needs_teacher:
                    return "teacher"
            return "end"

        if wf == WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value:
            if not is_correct:
                needs_teacher, _ = should_invoke_teacher_remediation(state)
                if needs_teacher:
                    return "teacher"  # Remediation first, then follow-up quiz
            return "quiz"       # Direct to next quiz challenge

        if wf == WorkflowType.CONCEPT_REMEDIATION.value:
            return "teacher"

        return "end"

    builder.add_conditional_edges(
        "performance",
        route_performance,
        {
            "teacher": "teacher",
            "quiz": "quiz",
            "mentor": "mentor",
            "end": END,
            "circuit_breaker": "circuit_breaker",
        }
    )

    # 9. Routing from Teacher
    def route_teacher(state: AgentState) -> str:
        if state.get("hop_count", 0) >= MAX_GRAPH_HOPS:
            return "circuit_breaker"

        wf = state.get("workflow")
        # In multi-stage workflow, teacher remediation leads into a new quiz challenge
        if wf in (WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value, WorkflowType.CONCEPT_REMEDIATION.value):
            return "quiz"
        return "end"

    builder.add_conditional_edges(
        "teacher",
        route_teacher,
        {
            "quiz": "quiz",
            "end": END,
            "circuit_breaker": "circuit_breaker",
        }
    )

    # 10. Terminal Edges to END
    builder.add_edge("quiz", END)
    builder.add_edge("mentor", END)
    builder.add_edge("out_of_scope", END)
    builder.add_edge("circuit_breaker", END)

    # 11. Compile Graph
    return builder.compile()
