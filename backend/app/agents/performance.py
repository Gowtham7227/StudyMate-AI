from typing import Optional, Dict, Any, List
from backend.app.agents.state import (
    AgentState,
    WorkflowType,
    record_agent_trace,
    should_invoke_teacher_remediation,
)

class PerformanceAnalyst:
    """
    Performance Analyst Agent:
    - Computes mastery progression and learning analytics deterministically.
    - Tracks historical score trends and identifies conceptual gaps.
    - Requires 0 LLM calls, strictly preserving LLM budget for remedial teaching.
    """

    def __init__(self, llm_service: Optional[object] = None):
        self.llm_service = llm_service

    async def execute(self, state: AgentState) -> AgentState:
        hops = state.get("hop_count", 0) + 1
        state["hop_count"] = hops
        state["current_agent"] = "performance_analyst"

        eval_result = state.get("evaluation_result") or {}
        score = float(eval_result.get("score", 0.0))
        is_correct = bool(eval_result.get("is_correct", False))

        # Retrieve current mastery from state if tracked
        prev_analysis = state.get("performance_analysis") or {}
        current_mastery = float(state.get("current_mastery") or prev_analysis.get("new_mastery", 0.5))

        # If turn was evaluated, update mastery via EMA
        if "score" in eval_result:
            alpha = 0.3
            new_mastery = round((current_mastery * (1.0 - alpha)) + (score * alpha), 2)
            new_mastery = max(0.0, min(1.0, new_mastery))
        else:
            new_mastery = current_mastery

        # Track weak concepts if diagnosed in evaluation or present in state
        weak = list(state.get("weak_concepts") or [])
        if eval_result.get("misconception") and eval_result["misconception"] not in weak:
            weak.append(eval_result["misconception"])

        # Classify mastery tier and recommended difficulty
        if state.get("workflow") == "CONCEPT_REMEDIATION" or (len(weak) > 0 and new_mastery < 0.7):
            status = "Needs Remediation"
            rec_diff = "easy"
            recommendation = "Fundamental concept review recommended."
        elif new_mastery >= 0.8:
            status = "Mastered"
            rec_diff = "challenging"
            recommendation = "Ready for advanced practice questions."
        elif new_mastery >= 0.5:
            status = "Practicing"
            rec_diff = "medium"
            recommendation = "Continue solving moderate practice problems."
        else:
            status = "Needs Remediation"
            rec_diff = "easy"
            recommendation = "Fundamental concept review recommended."

        wf = state.get("workflow")
        deeper_needed, deeper_reason = should_invoke_teacher_remediation(state)
        is_eval_remediation = wf in (
            WorkflowType.EVALUATION_WITH_REMEDIATION.value,
            WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value,
            WorkflowType.CONCEPT_REMEDIATION.value,
        )

        analysis = {
            "topic_id": state.get("active_topic_id"),
            "topic_name": state.get("active_topic_name", "General"),
            "turn_score": score,
            "previous_mastery": current_mastery,
            "new_mastery": new_mastery,
            "status": status,
            "recommended_difficulty": rec_diff,
            "needs_remediation": not is_correct or new_mastery < 0.6,
            "deeper_teaching_needed": deeper_needed if is_eval_remediation else False,
            "remediation_routing_reason": deeper_reason if is_eval_remediation else None,
            "recommendation": recommendation,
            "weak_concepts": weak,
        }
        if isinstance(prev_analysis.get("progress_metrics"), dict):
            analysis["progress_metrics"] = dict(prev_analysis["progress_metrics"])
        for extra_key in ("verified_metrics", "questions_answered", "average_score_pct", "practice_count"):
            if extra_key in prev_analysis:
                analysis[extra_key] = prev_analysis[extra_key]

        state["previous_mastery"] = current_mastery
        state["current_mastery"] = new_mastery
        state["recommended_difficulty"] = rec_diff
        state["weak_concepts"] = weak
        state["performance_analysis"] = analysis

        trace_reason = f"Deterministic mastery update: {current_mastery} -> {new_mastery} ({status})"
        if is_eval_remediation and not is_correct and not deeper_needed:
            trace_reason += f"; skipped redundant teacher call ({deeper_reason})"

        record_agent_trace(
            state=state,
            agent_name="performance_analyst",
            outcome="mastery_computed",
            handoff_reason=trace_reason,
        )
        return state
