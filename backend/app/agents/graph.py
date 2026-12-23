import asyncio
import inspect
import time
from typing import Optional, Dict, Any, Callable
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, END
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.state import (
    AgentState,
    WorkflowType,
    MAX_GRAPH_HOPS,
    DEFAULT_MAX_LOOPS,
    record_agent_duration,
    record_agent_trace,
    should_invoke_teacher_remediation,
    validate_agent_transition,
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

def _classify_agent_error(exc: Exception) -> str:
    msg = f"{type(exc).__name__}: {exc}".lower()
    if "timeout" in msg or isinstance(exc, asyncio.TimeoutError):
        return "timeout"
    if "rate" in msg or "429" in msg or "quota" in msg or "503" in msg or "502" in msg:
        return "transient_provider_error"
    if "validation" in msg or isinstance(exc, ValueError):
        return "validation_error"
    return "agent_runtime_error"


def _has_verified_upstream_output(state: AgentState) -> bool:
    """Return True when an upstream verified evaluation or curriculum artifact already succeeded."""
    eval_res = state.get("evaluation_result")
    if isinstance(eval_res, dict) and "is_correct" in eval_res:
        return True
    plan_out = state.get("study_plan_output")
    if isinstance(plan_out, dict) and plan_out:
        return True
    return False


def _wrap_agent_node(node_name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    """
    Runtime supervisor wrapper around each LangGraph agent node:
    - Enforces transition & duplicate-execution guards
    - Measures per-agent latency safely
    - Re-raises asyncio.CancelledError without swallowing cancellation
    - Preserves verified upstream work via degraded recovery when a secondary node fails
    """
    from backend.app.services.observability import redact_sensitive_text

    accepts_config = "config" in inspect.signature(fn).parameters

    async def _guarded_node(state: AgentState, config: Optional[RunnableConfig] = None) -> AgentState:
        allowed, reason = validate_agent_transition(node_name, state)
        if not allowed:
            if str(reason).startswith("duplicate_execution:"):
                record_agent_trace(
                    state=state,
                    agent_name=node_name,
                    outcome="duplicate_execution_blocked",
                    handoff_reason=reason,
                )
                return state
            state["error_state"] = {
                "category": "invalid_state_transition",
                "agent": node_name,
                "reason": str(reason),
            }
            record_agent_trace(
                state=state,
                agent_name=node_name,
                outcome="invalid_transition_blocked",
                handoff_reason=str(reason),
            )
            return state

        executed = list(state.get("executed_agents") or [])
        executed.append(node_name)
        state["executed_agents"] = executed

        t0 = time.perf_counter()
        try:
            if accepts_config:
                out = await fn(state, config=config)
            else:
                out = await fn(state)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            record_agent_duration(out, node_name, elapsed_ms)
            if out.get("error") and _has_verified_upstream_output(out) and node_name not in ("orchestrator", "evaluation"):
                out["error_state"] = out.get("error_state") or {
                    "category": "downstream_agent_degraded",
                    "agent": node_name,
                    "detail": redact_sensitive_text(str(out["error"]))[:240],
                }
                out["completion_status"] = "degraded_recovered"
                eval_res = out.get("evaluation_result") or {}
                if isinstance(eval_res, dict) and eval_res.get("feedback"):
                    fb = str(eval_res["feedback"])
                    out["final_response"] = fb
                    out["visual_content"] = fb
                    out["speech_text"] = str(eval_res.get("speech_text") or fb)
            elif not out.get("completion_status") and not out.get("error"):
                out["completion_status"] = "completed"
            return out
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            record_agent_duration(state, node_name, elapsed_ms)
            err_cat = _classify_agent_error(exc)
            safe_msg = redact_sensitive_text(f"{type(exc).__name__}: {exc}")[:240]
            state["error_state"] = {
                "category": err_cat,
                "agent": node_name,
                "detail": safe_msg,
            }
            record_agent_trace(
                state=state,
                agent_name=node_name,
                outcome="error_recovered" if _has_verified_upstream_output(state) else "error",
                error=safe_msg,
                handoff_reason=f"Runtime guard caught {err_cat} in {node_name}",
                duration_ms=elapsed_ms,
            )
            if _has_verified_upstream_output(state) and node_name not in ("orchestrator", "evaluation"):
                # Preserve verified evaluation / study progress rather than crashing the whole turn
                state["completion_status"] = "degraded_recovered"
                if not state.get("final_response"):
                    eval_res = state.get("evaluation_result") or {}
                    fb = str(eval_res.get("feedback") or "Evaluation completed.")
                    state["final_response"] = fb
                    state["visual_content"] = fb
                    state["speech_text"] = str(eval_res.get("speech_text") or fb)
                return state

            state["error"] = f"{node_name} {err_cat}: {safe_msg}"
            state["completion_status"] = "failed"
            fallback_msg = (
                "క్షమించండి! ప్రస్తుతం సాంకేతిక అంతరాయం ఏర్పడింది. దయచేసి కొద్దిసేపటి తర్వాత మళ్లీ ప్రయత్నించండి."
            )
            if not state.get("final_response"):
                state["final_response"] = fallback_msg
                state["visual_content"] = fallback_msg
                state["speech_text"] = fallback_msg
            return state

    return _guarded_node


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
    planner = StudyPlanner(llm_service)
    teacher = TeachingAgent(llm_service)
    quiz = QuizAgent(llm_service)
    evaluation = EvaluationAgent(llm_service)
    performance = PerformanceAnalyst(llm_service)
    mentor = StudentMentor(llm_service)

    # 2. Initialize StateGraph
    builder = StateGraph(AgentState)

    # 3. Add Guarded Agent Nodes
    builder.add_node("orchestrator", _wrap_agent_node("orchestrator", orchestrator.execute))
    builder.add_node("planner", _wrap_agent_node("planner", planner.execute))
    builder.add_node("teacher", _wrap_agent_node("teacher", teacher.execute))
    builder.add_node("quiz", _wrap_agent_node("quiz", quiz.execute))
    builder.add_node("evaluation", _wrap_agent_node("evaluation", evaluation.execute))
    builder.add_node("performance", _wrap_agent_node("performance", performance.execute))
    builder.add_node("mentor", _wrap_agent_node("mentor", mentor.execute))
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
