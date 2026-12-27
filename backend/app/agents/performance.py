from typing import Optional, Dict, Any, List
from backend.app.agents.state import (
    AgentState,
    WorkflowType,
    record_agent_handoff,
    record_agent_trace,
    record_autonomous_decision,
    should_invoke_teacher_remediation,
)
from backend.app.services.adaptive_learning_engine import (
    compute_adaptive_quiz_recommendation,
)
from backend.app.services.autonomous_goal_service import (
    choose_autonomous_next_action,
    detect_confusion_signal,
    select_next_teaching_strategy,
)
from backend.app.services.knowledge_profile_service import (
    apply_in_turn_evaluation_to_profile,
    compute_evidence_confidence,
    compute_score_trend,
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

        # Integrate compact KnowledgeProfile insights without inventing historical metrics
        kp = state.get("knowledge_profile") if isinstance(state.get("knowledge_profile"), dict) else None
        if "score" in eval_result and state.get("active_topic_id"):
            kp = apply_in_turn_evaluation_to_profile(
                kp,
                student_id=state.get("student_id"),
                topic_id=state.get("active_topic_id"),
                topic_title=state.get("active_topic_name"),
                score=score,
                is_correct=is_correct,
                misconception=eval_result.get("misconception"),
            )
            if kp is not None:
                state["knowledge_profile"] = kp

        active_tp = kp.get("active_topic") if isinstance(kp, dict) and isinstance(kp.get("active_topic"), dict) else None
        student_ctx = state.get("student_context") or {}
        adaptive_rec = compute_adaptive_quiz_recommendation(
            topic_id=state.get("active_topic_id"),
            topic_title=state.get("active_topic_name"),
            topic_profile=active_tp,
            knowledge_profile=kp,
            workflow=wf,
            loop_count=int(state.get("loop_count", 0) or 0),
            weak_concepts=weak,
            active_misconceptions=state.get("active_misconceptions"),
            performance_analysis={"new_mastery": new_mastery, "recommended_difficulty": rec_diff}
            if active_tp is None
            else prev_analysis,
            explicit_current_mastery=new_mastery,
            language=student_ctx.get("preferred_language", "te-IN"),
        )
        if active_tp is not None:
            rec_diff = adaptive_rec.difficulty
            knowledge_status = active_tp.get("status", "not_started")
            evidence_level = active_tp.get("evidence_level", "none")
            confidence_score = active_tp.get("confidence_score", 0.0)
            trend = active_tp.get("trend", "insufficient_data")
        elif "score" in eval_result:
            # Single unpersisted turn evaluation -> explicitly insufficient sample confidence
            evidence_level, confidence_score = compute_evidence_confidence(1)
            knowledge_status = "insufficient_evidence"
            trend, _ = compute_score_trend([score])
        else:
            evidence_level, confidence_score = "none", 0.0
            knowledge_status = "not_started"
            trend = "insufficient_data"

        # Single or insufficient attempts must NEVER establish Mastery (AD4 safeguard)
        if status == "Mastered" and evidence_level in ("none", "insufficient"):
            status = "Practicing"
            if rec_diff == "challenging":
                rec_diff = "medium"
            recommendation = "Insufficient evidence for mastery; solve additional comparable problems."

        adaptive_rec_dict = adaptive_rec.to_dict()
        state["adaptive_recommendation"] = adaptive_rec_dict

        analysis = {
            "topic_id": state.get("active_topic_id"),
            "topic_name": state.get("active_topic_name", "General"),
            "turn_score": score,
            "previous_mastery": current_mastery,
            "new_mastery": new_mastery,
            "status": status,
            "knowledge_status": knowledge_status,
            "evidence_level": evidence_level,
            "confidence_score": confidence_score,
            "trend": trend,
            "recommended_difficulty": rec_diff,
            "adaptive_recommendation": adaptive_rec_dict,
            "needs_remediation": not is_correct or new_mastery < 0.6,
            "deeper_teaching_needed": deeper_needed if is_eval_remediation else False,
            "remediation_routing_reason": deeper_reason if is_eval_remediation else None,
            "recommendation": recommendation,
            "weak_concepts": weak,
        }
        if kp is not None:
            analysis["strong_topics"] = kp.get("strong_topics", [])
            analysis["weak_topic_profiles"] = kp.get("weak_topics", [])
            analysis["revision_due_topics"] = kp.get("revision_due_topics", [])
            analysis["insufficient_evidence_topics"] = kp.get("insufficient_evidence_topics", [])
            analysis["repeated_misconceptions"] = kp.get("repeated_misconceptions", [])
            analysis["improving_topics"] = kp.get("improving_topics", [])
            analysis["declining_topics"] = kp.get("declining_topics", [])
        if isinstance(prev_analysis.get("progress_metrics"), dict):
            analysis["progress_metrics"] = dict(prev_analysis["progress_metrics"])
        for extra_key in ("verified_metrics", "questions_answered", "average_score_pct", "practice_count"):
            if extra_key in prev_analysis:
                analysis[extra_key] = prev_analysis[extra_key]

        state["previous_mastery"] = current_mastery
        state["current_mastery"] = new_mastery
        state["recommended_difficulty"] = rec_diff
        state["weak_concepts"] = weak
        if isinstance(state.get("board_curriculum_context"), dict):
            bc = state["board_curriculum_context"]
            analysis["board_curriculum"] = {
                "board_code": bc.get("source_board"),
                "board_name": bc.get("board_name"),
                "academic_year": bc.get("academic_year"),
                "class_label": bc.get("class_label"),
                "pathway": bc.get("pathway_label"),
                "stream_code": bc.get("stream_code"),
                "verification_status": bc.get("verification_status"),
            }
        state["performance_analysis"] = analysis

        # Phase E/G/H/I: Longitudinal stagnation check, self-evaluation & autonomous next-action contract (0 LLM calls)
        rep_misc_count = max(
            [int(m.get("occurrence_count", 1) or 1) for m in (state.get("active_misconceptions") or [])] or [0]
        )
        rel_mem = state.get("relevant_memory") or {}
        try:
            from backend.app.services.learning_orchestration_service import (
                detect_learning_stagnation,
            )

            stagnation = detect_learning_stagnation(
                topic_profile=active_tp,
                strategy_stats=rel_mem.get("strategy_stats"),
                pending_tasks=rel_mem.get("pending_tasks"),
                loop_count=int(state.get("loop_count", 0) or 0),
            )
            state["stagnation_assessment"] = stagnation
            analysis["stagnation_assessment"] = stagnation
            if stagnation.get("is_stagnant"):
                analysis["deeper_teaching_needed"] = (
                    True if is_eval_remediation else analysis.get("deeper_teaching_needed", False)
                )
                record_autonomous_decision(
                    state,
                    agent_name="performance_analyst",
                    decision="stagnation_intervention_triggered",
                    reason=str(stagnation.get("reason") or "Longitudinal stagnation detected"),
                    evidence=",".join(stagnation.get("signals") or []),
                    requires_consent=False,
                )
        except Exception:
            pass
        self_eval = select_next_teaching_strategy(
            previous_strategy=state.get("previous_teaching_strategy") or state.get("teaching_strategy"),
            confusion_detected=detect_confusion_signal(state.get("user_message")),
            loop_count=int(state.get("loop_count", 0) or 0),
            eval_result=eval_result,
            repeated_misconception_count=rep_misc_count,
            learning_preferences=state.get("learning_preferences") or state.get("student_preferences"),
            effective_strategies=rel_mem.get("effective_strategies"),
            ineffective_strategies=rel_mem.get("ineffective_strategies"),
            strategy_stats=rel_mem.get("strategy_stats"),
            concept_id=state.get("active_topic_id"),
            is_revision_due=bool(state.get("is_revision_due")),
        )
        state["tutor_self_evaluation"] = self_eval
        state["teaching_strategy"] = self_eval["recommended_strategy"]

        auto_dec = choose_autonomous_next_action(state)
        record_autonomous_decision(
            state,
            agent_name="performance_analyst",
            decision=auto_dec["decision"],
            reason=auto_dec["reason"],
            evidence=auto_dec.get("evidence"),
            requires_consent=bool(auto_dec.get("requires_consent")),
        )
        if wf in (WorkflowType.EVALUATION_WITH_REMEDIATION.value, WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value):
            next_target = "teaching_agent" if (not is_correct and deeper_needed) else "end"
        elif wf == WorkflowType.PROGRESS_CHECK.value:
            next_target = "student_mentor"
        elif wf == WorkflowType.CONCEPT_REMEDIATION.value:
            next_target = "teaching_agent"
        else:
            next_target = "end"
        record_agent_handoff(
            state,
            from_agent="performance_analyst",
            to_agent=next_target,
            action=auto_dec["decision"],
            reason=auto_dec["reason"],
            strategy=self_eval["recommended_strategy"],
            goal_topic_id=state.get("active_topic_id"),
            requires_consent=bool(auto_dec.get("requires_consent")),
        )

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
