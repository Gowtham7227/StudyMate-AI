from typing import Optional, Dict, Any, List
from backend.app.agents.state import AgentState, record_agent_trace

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

        analysis = {
            "topic_id": state.get("active_topic_id"),
            "topic_name": state.get("active_topic_name", "General"),
            "turn_score": score,
            "previous_mastery": current_mastery,
            "new_mastery": new_mastery,
            "status": status,
            "recommended_difficulty": rec_diff,
            "needs_remediation": not is_correct or new_mastery < 0.6,
            "recommendation": recommendation,
            "weak_concepts": weak,
        }

        state["previous_mastery"] = current_mastery
        state["current_mastery"] = new_mastery
        state["recommended_difficulty"] = rec_diff
        state["weak_concepts"] = weak
        state["performance_analysis"] = analysis

        record_agent_trace(
            state=state,
            agent_name="performance_analyst",
            outcome="mastery_computed",
            handoff_reason=f"Deterministic mastery update: {current_mastery} -> {new_mastery} ({status})",
        )
        return state
