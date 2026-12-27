"""
Phase H — Self-Improving Teaching Intelligence & Quiz Quality Service.

Core architectural principle:
    Autonomy in teaching decisions; controlled governance in system changes.

Implements:
1. Evidence-driven teaching effectiveness measurement distinguishing:
   - explanation_delivered (0 post-checks)
   - explanation_understood (1 passing immediate check)
   - knowledge_demonstrated (>= 2 passing verified checks or misconception reduction)
   - knowledge_retained (spaced-repetition retention across intervals)
2. Confidence-calibrated, non-overreactive adaptive strategy ladder across:
   student + concept + strategy, with recent vs historical weighting,
   minimum observation thresholds, reversion safeguards, and full traceability.
3. Read-only, anonymized multi-student Quiz Quality Intelligence (strictly
   non-destructive; never edits/deletes curriculum content automatically).
4. Explicit Governance Policy boundary forbidding autonomous modification of
   source code, model weights, core system prompts, or safety policies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.curriculum import Topic
from backend.app.db.models.learner_memory import StudentMisconception
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer

# Approved pedagogical strategy ladder (preserved compatible order + Phase H strategies)
TEACHING_STRATEGIES: Tuple[str, ...] = (
    "standard_conceptual",
    "analogical_realworld",
    "worked_example_scaffold",
    "socratic_micro_check",
    "guided_practice",
    "misconception_repair",
    "revision_reinforcement",
)

STRATEGY_TO_MODALITY: Dict[str, str] = {
    "standard_conceptual": "conceptual_overview",
    "analogical_realworld": "analogies_and_examples",
    "worked_example_scaffold": "worked_examples",
    "socratic_micro_check": "socratic_dialogue",
    "guided_practice": "guided_practice",
    "misconception_repair": "misconception_targeted",
    "revision_reinforcement": "spaced_reinforcement",
}

MIN_STRATEGY_OBSERVATIONS: int = 2
MIN_ESTABLISHED_FOR_ANTI_OVERREACTION: int = 3
MIN_ESTABLISHED_SUCCESS_RATE: float = 0.70
MIN_PROVEN_EFFECTIVENESS_RATE: float = 0.67
INEFFECTIVE_THRESHOLD_RATE: float = 0.40
RECENT_WEIGHT: float = 0.65
HISTORICAL_WEIGHT: float = 0.35
MIN_CONFIDENCE_THRESHOLD: float = 0.50
MIN_QUIZ_QUALITY_STUDENT_SAMPLES: int = 3

VALID_LEARNING_STAGES: Tuple[str, ...] = (
    "explanation_delivered",
    "explanation_understood",
    "knowledge_demonstrated",
    "knowledge_retained",
)

# Explicit Governance & Safety Boundary Contract
RUNTIME_ADAPTATION_POLICY: Dict[str, Any] = {
    "allowed_runtime_adaptations": (
        "student_strategy_selection",
        "explanation_approach",
        "practice_sequencing",
        "revision_prioritization",
        "difficulty_recommendation",
    ),
    "prohibited_autonomous_changes": (
        "rewrite_source_code",
        "modify_model_weights",
        "alter_core_system_prompts",
        "alter_safety_policies",
        "modify_agent_routing_definitions",
        "alter_curriculum_boundaries",
        "deploy_unvalidated_logic",
    ),
}


def validate_governance_decision(adaptation_scope: str) -> bool:
    """Ensure any runtime self-improvement decision stays strictly within approved governance bounds."""
    return (
        adaptation_scope in RUNTIME_ADAPTATION_POLICY["allowed_runtime_adaptations"]
        and adaptation_scope not in RUNTIME_ADAPTATION_POLICY["prohibited_autonomous_changes"]
    )


@dataclass(frozen=True)
class StrategyDecisionTrace:
    """Auditable, privacy-safe trace explaining every teaching strategy decision."""

    selected_strategy: str
    previous_strategy: Optional[str]
    changed: bool
    decision_type: str
    reason: str
    evidence_count: int
    confidence: float
    concept_id: Optional[str]
    outcome_category: str
    learning_stage: str
    subsequent_verified_delta: Optional[float] = None
    reverted_from: Optional[str] = None
    governance_compliant: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_strategy_evidence_metrics(
    *,
    attempts: int,
    successes: int,
    failures: int,
    recent_outcomes: Optional[List[float]] = None,
    consecutive_failures: int = 0,
    retention_hits: int = 0,
    misconception_reduction_count: int = 0,
    mastery_delta: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compute calibrated effectiveness, sample confidence, weighted recency score,
    and evidence-backed learning stage deterministically (0 LLM calls).
    """
    n = max(0, int(attempts or 0))
    succ = max(0, min(n, int(successes or 0)))
    fail = max(0, int(failures or 0))
    consec_fail = max(0, int(consecutive_failures or 0))

    if n == 0:
        return {
            "evidence_count": 0,
            "meets_min_threshold": False,
            "historical_rate": 0.0,
            "recent_rate": 0.0,
            "weighted_effectiveness": 0.0,
            "confidence_score": 0.20,
            "evidence_status": "untested",
            "learning_stage": "explanation_delivered",
            "consecutive_failures": 0,
            "retention_hits": 0,
            "misconception_reduction_count": 0,
            "mastery_delta": None,
        }

    hist_rate = succ / float(n)
    clean_recent = [float(x) for x in (recent_outcomes or [])[-3:] if isinstance(x, (int, float))]
    recent_rate = (sum(clean_recent) / float(len(clean_recent))) if clean_recent else hist_rate

    weighted = (
        round((RECENT_WEIGHT * recent_rate) + (HISTORICAL_WEIGHT * hist_rate), 3)
        if clean_recent
        else round(hist_rate, 3)
    )

    if n == 1:
        # Strict sample threshold: 1 outcome cannot confer high confidence or verified mastery
        ev_status = "effective" if succ == 1 else "mixed"
        conf = 0.35 if succ == 1 else 0.30
        stage = "explanation_understood" if succ == 1 else "explanation_delivered"
    else:
        conf = min(0.95, round(0.42 + 0.11 * n, 3))
        if consec_fail >= 2 or weighted < INEFFECTIVE_THRESHOLD_RATE:
            ev_status = "ineffective"
        elif weighted >= MIN_PROVEN_EFFECTIVENESS_RATE:
            ev_status = "verified"
        else:
            ev_status = "mixed"

        if retention_hits >= 1 and weighted >= MIN_PROVEN_EFFECTIVENESS_RATE:
            stage = "knowledge_retained"
        elif succ >= 2 or (misconception_reduction_count >= 1 and weighted >= 0.5):
            stage = "knowledge_demonstrated"
        elif succ >= 1:
            stage = "explanation_understood"
        else:
            stage = "explanation_delivered"

    return {
        "evidence_count": n,
        "meets_min_threshold": n >= MIN_STRATEGY_OBSERVATIONS,
        "historical_rate": round(hist_rate, 3),
        "recent_rate": round(recent_rate, 3),
        "weighted_effectiveness": weighted,
        "confidence_score": conf,
        "evidence_status": ev_status,
        "learning_stage": stage,
        "consecutive_failures": consec_fail,
        "retention_hits": int(retention_hits or 0),
        "misconception_reduction_count": int(misconception_reduction_count or 0),
        "mastery_delta": round(float(mastery_delta), 3) if mastery_delta is not None else None,
    }


def _baseline_strategy_from_preferences(
    learning_preferences: Optional[Dict[str, Any]],
    *,
    has_active_misconception: bool = False,
    is_revision_due: bool = False,
) -> str:
    if has_active_misconception:
        return "misconception_repair"
    prefs = learning_preferences or {}
    pref_style = str(prefs.get("explanation_style") or prefs.get("preferred_style") or "").lower()
    if "step" in pref_style or "worked" in pref_style:
        return "worked_example_scaffold"
    if "visual" in pref_style or "analog" in pref_style:
        return "analogical_realworld"
    if "socratic" in pref_style:
        return "socratic_micro_check"
    if "guided" in pref_style or "practice" in pref_style:
        return "guided_practice"
    if is_revision_due:
        return "revision_reinforcement"
    return "standard_conceptual"


def select_adaptive_teaching_strategy(
    *,
    previous_strategy: Optional[str] = None,
    confusion_detected: bool = False,
    loop_count: int = 0,
    eval_result: Optional[Dict[str, Any]] = None,
    repeated_misconception_count: int = 0,
    learning_preferences: Optional[Dict[str, Any]] = None,
    effective_strategies: Optional[List[str]] = None,
    ineffective_strategies: Optional[List[str]] = None,
    strategy_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    concept_id: Optional[str] = None,
    is_revision_due: bool = False,
    stagnation_detected: bool = False,
    student_confidence: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evidence-driven, confidence-aware Teaching Strategy Selection (Phase H).

    Rules:
    1. Cold-start / insufficient evidence: use approved safe baseline strategy.
    2. Anti-overreaction: do not discard a well-evidenced effective strategy on
       one isolated incorrect answer without repeated failures or confusion.
    3. Repeated failure or confusion: select proven effective student/concept
       alternative or advance along the pedagogical ladder, avoiding ineffective ones.
    4. Reversion guard: if a newly switched strategy accumulates consecutive failures,
       revert to the best prior verified strategy or safe baseline.
    """
    stats_map = strategy_stats or {}
    prev = previous_strategy if previous_strategy in TEACHING_STRATEGIES else None
    if prev is None and loop_count >= 1:
        prev = "standard_conceptual"

    eval_incorrect = bool(
        isinstance(eval_result, dict)
        and (not eval_result.get("is_correct", True) or float(eval_result.get("score", 1.0) or 0.0) < 0.6)
    )
    has_active_misc = repeated_misconception_count >= 1 or bool(
        isinstance(eval_result, dict) and eval_result.get("misconception")
    )

    proven_bad = {s for s in (ineffective_strategies or []) if s in TEACHING_STRATEGIES}
    for s_name, st in stats_map.items():
        if s_name in TEACHING_STRATEGIES and isinstance(st, dict):
            ev_st = st.get("evidence_status")
            att = int(st.get("evidence_count") or st.get("attempt_count") or 0)
            c_fail = int(st.get("consecutive_failures") or 0)
            if (att >= MIN_STRATEGY_OBSERVATIONS and ev_st == "ineffective") or c_fail >= 2:
                proven_bad.add(s_name)

    proven_good: List[str] = []
    for s_name in effective_strategies or []:
        if s_name in TEACHING_STRATEGIES and s_name not in proven_bad and s_name not in proven_good:
            st = stats_map.get(s_name)
            # If detailed stats are present, require threshold (n >= 2) for autonomous verified promotion
            if isinstance(st, dict):
                att = int(st.get("evidence_count") or st.get("attempt_count") or 0)
                if att >= MIN_STRATEGY_OBSERVATIONS:
                    proven_good.append(s_name)
            else:
                proven_good.append(s_name)

    for s_name, st in sorted(
        stats_map.items(),
        key=lambda item: (
            float(item[1].get("weighted_effectiveness") or 0.0),
            int(item[1].get("evidence_count") or 0),
        ),
        reverse=True,
    ):
        if s_name in TEACHING_STRATEGIES and s_name not in proven_bad and s_name not in proven_good:
            att = int(st.get("evidence_count") or st.get("attempt_count") or 0)
            rate = float(st.get("weighted_effectiveness") or st.get("success_rate") or 0.0)
            if att >= MIN_STRATEGY_OBSERVATIONS and rate >= MIN_PROVEN_EFFECTIVENESS_RATE:
                proven_good.append(s_name)

    prev_stat = stats_map.get(prev, {}) if prev else {}
    prev_attempts = int(prev_stat.get("evidence_count") or prev_stat.get("attempt_count") or 0)
    prev_rate = float(prev_stat.get("weighted_effectiveness") or prev_stat.get("historical_rate") or 0.0)
    prev_consec_fail = int(prev_stat.get("consecutive_failures") or 0)
    prev_conf = float(prev_stat.get("confidence_score") or 0.2)
    prev_stage = str(prev_stat.get("learning_stage") or "explanation_delivered")

    # Anti-overreaction: if previous strategy has strong historical record (>=3 checks, >=70%)
    # and student had ONLY a single isolated miss (no explicit confusion, not in deep loop, consec_fail <= 1),
    # retain it cleanly rather than thrashing approaches prematurely.
    isolated_single_miss = (
        eval_incorrect
        and not confusion_detected
        and not stagnation_detected
        and loop_count == 0
        and prev is not None
        and prev_attempts >= MIN_ESTABLISHED_FOR_ANTI_OVERREACTION
        and prev_rate >= MIN_ESTABLISHED_SUCCESS_RATE
        and prev_consec_fail <= 1
        and repeated_misconception_count < 2
    )
    if isolated_single_miss and prev is not None:
        reason = (
            f"Retaining proven strategy '{prev}' despite single isolated miss "
            f"({prev_attempts} checks, rate={prev_rate:.2f}) to avoid premature switching"
        )
        trace = StrategyDecisionTrace(
            selected_strategy=prev,
            previous_strategy=prev,
            changed=False,
            decision_type="avoid_overreaction_retain",
            reason=reason,
            evidence_count=prev_attempts,
            confidence=prev_conf,
            concept_id=concept_id,
            outcome_category="isolated_miss_retained",
            learning_stage=prev_stage,
            governance_compliant=validate_governance_decision("student_strategy_selection"),
        )
        return {
            "effectiveness": "effective",
            "confusion_detected": False,
            "previous_strategy": prev,
            "recommended_strategy": prev,
            "switched": False,
            "include_understanding_check": True,
            "reason": reason,
            "decision_type": trace.decision_type,
            "evidence_count": prev_attempts,
            "confidence": prev_conf,
            "concept_id": concept_id,
            "learning_stage": prev_stage,
            "trace": trace.to_dict(),
        }

    overconfident_miss = (
        str(student_confidence or "").strip().lower() == "overconfident"
        and eval_incorrect
    )
    struggle_signal = bool(
        confusion_detected
        or eval_incorrect
        or loop_count >= 1
        or repeated_misconception_count >= 2
        or prev_consec_fail >= 2
        or stagnation_detected
        or overconfident_miss
    )

    if struggle_signal:
        candidates = [s for s in proven_good if s != prev and s not in proven_bad]
        reverted_from: Optional[str] = None
        if overconfident_miss and prev != "socratic_micro_check" and "socratic_micro_check" not in proven_bad:
            next_strategy = "socratic_micro_check"
            decision_type = "confidence_calibration_socratic"
            ev_cnt = prev_attempts
            conf_out = max(0.40, prev_conf)
            reason = "Selected Socratic micro-check to gently surface assumptions when high confidence met an incorrect answer"
        elif candidates:
            next_strategy = candidates[0]
            decision_type = "revert_to_verified_alternative" if prev_consec_fail >= 2 else "adapt_proven_alternative"
            reverted_from = prev if prev_consec_fail >= 2 else None
            c_stat = stats_map.get(next_strategy, {})
            ev_cnt = int(c_stat.get("evidence_count") or c_stat.get("attempt_count") or MIN_STRATEGY_OBSERVATIONS)
            conf_out = float(c_stat.get("confidence_score") or 0.65)
            reason = (
                f"Switching from '{prev or 'standard_conceptual'}' to verified effective strategy "
                f"'{next_strategy}' based on {ev_cnt} prior student observations"
            )
        elif has_active_misc and prev != "misconception_repair" and "misconception_repair" not in proven_bad:
            next_strategy = "misconception_repair"
            decision_type = "misconception_targeted"
            ev_cnt = prev_attempts
            conf_out = max(0.35, prev_conf)
            reason = "Adopting targeted misconception repair strategy due to active conceptual error"
        elif prev is not None:
            # Revert safely to baseline if an adapted non-standard strategy failed repeatedly
            if prev_consec_fail >= 2 and prev != "standard_conceptual" and "standard_conceptual" not in proven_bad:
                next_strategy = "standard_conceptual"
                decision_type = "revert_to_safe_default"
                reverted_from = prev
                reason = f"Reverting from struggling adapted strategy '{prev}' to safe conceptual baseline"
            else:
                idx = TEACHING_STRATEGIES.index(prev)
                ordered_cycle = [
                    TEACHING_STRATEGIES[(idx + offset) % len(TEACHING_STRATEGIES)]
                    for offset in range(1, len(TEACHING_STRATEGIES))
                ]
                fresh_cycle = [s for s in ordered_cycle if s not in proven_bad]
                next_strategy = (fresh_cycle or ordered_cycle)[0]
                if next_strategy == "standard_conceptual" and loop_count >= 1:
                    next_strategy = "socratic_micro_check"
                decision_type = "switch_repeated_failure" if (prev_consec_fail >= 2 or loop_count >= 1) else "switch_on_confusion"
                reason = (
                    f"Switching strategy from '{prev}' to '{next_strategy}' because prior explanation did not resolve confusion"
                    if confusion_detected
                    else f"Switching strategy from '{prev}' to '{next_strategy}' after repeated struggle or incorrect response"
                )
            ev_cnt = prev_attempts
            conf_out = max(0.30, prev_conf)
        else:
            pref_style = str((learning_preferences or {}).get("explanation_style") or "").lower()
            next_strategy = (
                "worked_example_scaffold"
                if "step" in pref_style or "worked" in pref_style
                else "analogical_realworld"
            )
            if next_strategy in proven_bad:
                next_strategy = next(
                    (s for s in TEACHING_STRATEGIES if s not in proven_bad and s != "standard_conceptual"),
                    "socratic_micro_check",
                )
            decision_type = "switch_on_confusion"
            ev_cnt = 0
            conf_out = 0.30
            reason = f"Adopting adaptive strategy '{next_strategy}' to address confusion or repeated mistake"

        trace = StrategyDecisionTrace(
            selected_strategy=next_strategy,
            previous_strategy=prev or "standard_conceptual",
            changed=True,
            decision_type=decision_type,
            reason=reason,
            evidence_count=ev_cnt,
            confidence=conf_out,
            concept_id=concept_id,
            outcome_category="needs_strategy_switch",
            learning_stage=prev_stage,
            reverted_from=reverted_from,
            governance_compliant=validate_governance_decision("student_strategy_selection"),
        )
        return {
            "effectiveness": "needs_strategy_switch",
            "confusion_detected": bool(confusion_detected or eval_incorrect),
            "previous_strategy": prev or "standard_conceptual",
            "recommended_strategy": next_strategy,
            "switched": True,
            "include_understanding_check": True,
            "reason": reason,
            "decision_type": trace.decision_type,
            "evidence_count": ev_cnt,
            "confidence": conf_out,
            "concept_id": concept_id,
            "learning_stage": prev_stage,
            "trace": trace.to_dict(),
        }

    # No current failure/confusion: prefer verified proven strategy (n >= 2)
    if proven_good:
        chosen = proven_good[0]
        c_stat = stats_map.get(chosen, {})
        ev_cnt = int(c_stat.get("evidence_count") or c_stat.get("attempt_count") or MIN_STRATEGY_OBSERVATIONS)
        conf_out = float(c_stat.get("confidence_score") or 0.65)
        stage_out = str(c_stat.get("learning_stage") or "knowledge_demonstrated")
        changed_from_bad = bool(prev and prev != chosen and prev in proven_bad)
        reason = f"Selecting verified effective teaching strategy '{chosen}' supported by {ev_cnt} observations"
        trace = StrategyDecisionTrace(
            selected_strategy=chosen,
            previous_strategy=prev,
            changed=changed_from_bad,
            decision_type="retain_proven_strategy",
            reason=reason,
            evidence_count=ev_cnt,
            confidence=conf_out,
            concept_id=concept_id,
            outcome_category="effective",
            learning_stage=stage_out,
            governance_compliant=validate_governance_decision("student_strategy_selection"),
        )
        return {
            "effectiveness": "effective",
            "confusion_detected": False,
            "previous_strategy": prev,
            "recommended_strategy": chosen,
            "switched": changed_from_bad,
            "include_understanding_check": True,
            "reason": reason,
            "decision_type": trace.decision_type,
            "evidence_count": ev_cnt,
            "confidence": conf_out,
            "concept_id": concept_id,
            "learning_stage": stage_out,
            "trace": trace.to_dict(),
        }

    # Cold start or insufficient verified evidence (< 2 observations)
    baseline = _baseline_strategy_from_preferences(
        learning_preferences,
        has_active_misconception=bool(repeated_misconception_count >= 1),
        is_revision_due=is_revision_due,
    )
    if baseline in proven_bad:
        baseline = next((s for s in TEACHING_STRATEGIES if s not in proven_bad), "worked_example_scaffold")

    is_cold = prev is None and not stats_map
    dec_type = "cold_start_default" if is_cold else "insufficient_evidence_default"
    reason = (
        f"Using safe cold-start strategy '{baseline}' (no prior student evidence yet)"
        if is_cold
        else f"Using safe baseline '{baseline}' (below minimum {MIN_STRATEGY_OBSERVATIONS}-observation threshold)"
    )
    trace = StrategyDecisionTrace(
        selected_strategy=baseline,
        previous_strategy=prev,
        changed=False,
        decision_type=dec_type,
        reason=reason,
        evidence_count=prev_attempts,
        confidence=prev_conf if prev_attempts > 0 else 0.2,
        concept_id=concept_id,
        outcome_category="untested" if not eval_result else "provisional",
        learning_stage="explanation_delivered",
        governance_compliant=validate_governance_decision("student_strategy_selection"),
    )
    return {
        "effectiveness": "untested" if not eval_result else "effective",
        "confusion_detected": False,
        "previous_strategy": prev,
        "recommended_strategy": baseline,
        "switched": False,
        "include_understanding_check": True,
        "reason": reason,
        "decision_type": dec_type,
        "evidence_count": prev_attempts,
        "confidence": trace.confidence,
        "concept_id": concept_id,
        "learning_stage": "explanation_delivered",
        "trace": trace.to_dict(),
    }


def build_phase_h_strategy_directive(
    strategy: str,
    *,
    include_understanding_check: bool = True,
) -> str:
    """Pedagogical guidance for all approved runtime teaching strategies (read-only templates)."""
    directives = {
        "standard_conceptual": (
            "Strategy: STANDARD CONCEPTUAL — Give a crisp definition, state the verified rule/formula, "
            "and illustrate with one clear example."
        ),
        "analogical_realworld": (
            "Strategy: ANALOGICAL & INTUITIVE — Do NOT repeat textbook wording. Start with an everyday "
            "real-world analogy the student can visualize, then map it step-by-step to the concept."
        ),
        "worked_example_scaffold": (
            "Strategy: WORKED-EXAMPLE SCAFFOLD — Walk through one concrete numbered problem line-by-line, "
            "highlighting why each step follows from the previous step, before generalizing."
        ),
        "socratic_micro_check": (
            "Strategy: SOCRATIC MICRO-SCAFFOLD — Keep explanation to 2-3 short lines focused on the exact "
            "sticking point, then ask ONE gentle guiding sub-question to check understanding."
        ),
        "guided_practice": (
            "Strategy: GUIDED PRACTICE — Present a partial worked skeleton and prompt the student to fill "
            "the key intermediate step together before trying a full problem."
        ),
        "misconception_repair": (
            "Strategy: TARGETED MISCONCEPTION REPAIR — Contrast the common wrong step side-by-side with "
            "the correct verified rule so the student clearly sees why the error occurred."
        ),
        "revision_reinforcement": (
            "Strategy: REVISION & REINFORCEMENT — Briefly recap the core formula/rule, link it to prior "
            "learning milestones, and pose a concise recall check."
        ),
    }
    base = directives.get(strategy, directives["standard_conceptual"])
    if include_understanding_check and strategy != "socratic_micro_check":
        base += " End with a 1-sentence understanding check before moving to the next concept."
    return base


class QuizQualityIntelligenceService:
    """
    Read-only, privacy-safe multi-student Quiz Quality Intelligence.

    Privacy & Safety Guarantees:
    - Aggregates ONLY anonymized statistics across students.
    - Enforces `MIN_QUIZ_QUALITY_STUDENT_SAMPLES` (3+ distinct students) before
      emitting quality classifications so 1 student never skews curriculum signals.
    - Never modifies, rewrites, or deletes quizzes, questions, or syllabus rows.
    """

    @classmethod
    async def analyze_topic_quiz_quality(
        cls,
        session: AsyncSession,
        *,
        topic_id: str,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        topic = await session.get(Topic, topic_id)
        topic_title = topic.chapter_title if topic else None

        # Aggregate quiz completion vs abandonment safely without fetching PII
        q_rows = list(
            (
                await session.execute(
                    select(Quiz.student_id, Quiz.difficulty, Quiz.status)
                    .where(Quiz.topic_id == topic_id)
                )
            ).all()
        )
        ev_rows = list(
            (
                await session.execute(
                    select(
                        EvaluationResult.student_id,
                        Quiz.difficulty,
                        EvaluationResult.is_correct,
                        EvaluationResult.score,
                    )
                    .join(StudentAnswer, EvaluationResult.answer_id == StudentAnswer.id)
                    .join(QuizQuestion, StudentAnswer.question_id == QuizQuestion.id)
                    .join(Quiz, QuizQuestion.quiz_id == Quiz.id)
                    .where(Quiz.topic_id == topic_id)
                )
            ).all()
        )
        misc_rows = list(
            (
                await session.execute(
                    select(
                        StudentMisconception.category,
                        func.count(StudentMisconception.id),
                    )
                    .where(
                        StudentMisconception.topic_id == topic_id,
                        StudentMisconception.status.in_(["active", "revisiting"]),
                    )
                    .group_by(StudentMisconception.category)
                )
            ).all()
        )

        distinct_students = {r[0] for r in q_rows} | {r[0] for r in ev_rows}
        total_quizzes = len(q_rows)
        abandoned_quizzes = sum(1 for r in q_rows if r[2] == "abandoned")
        evaluated_count = len(ev_rows)
        correct_count = sum(1 for r in ev_rows if int(r[2] or 0) == 1)
        partial_band_count = sum(1 for r in ev_rows if 0.2 < float(r[3] or 0.0) < 0.75)

        if len(distinct_students) < MIN_QUIZ_QUALITY_STUDENT_SAMPLES or evaluated_count < 3:
            return {
                "topic_id": topic_id,
                "topic_title": topic_title,
                "sufficient_multi_student_evidence": False,
                "distinct_students": len(distinct_students),
                "required_students": MIN_QUIZ_QUALITY_STUDENT_SAMPLES,
                "evaluated_attempts": evaluated_count,
                "quality_signals": [],
                "advisory_action": "collect_more_multi_student_evidence",
                "human_review_recommended": False,
            }

        pass_rate = correct_count / float(evaluated_count)
        abandon_rate = (abandoned_quizzes / float(total_quizzes)) if total_quizzes > 0 else 0.0
        partial_rate = partial_band_count / float(evaluated_count)
        misc_total = sum(int(m[1] or 0) for m in misc_rows)
        top_misc_category = max(misc_rows, key=lambda m: int(m[1] or 0))[0] if misc_rows else None

        signals: List[str] = []
        advisory = "calibrated_balanced"
        human_review = False

        if evaluated_count >= 5 and pass_rate >= 0.92:
            signals.append("too_easy_ceiling")
            advisory = "consider_step_up_within_syllabus"
        elif evaluated_count >= 5 and pass_rate <= 0.25:
            signals.append("high_failure_friction")
            advisory = "reinforce_prerequisites_or_foundational_tier"
            human_review = True

        if abandon_rate >= 0.30 or (partial_rate >= 0.45 and pass_rate < 0.50):
            signals.append("potentially_ambiguous_or_high_friction")
            if advisory == "calibrated_balanced":
                advisory = "human_review_wording_clarity"
            human_review = True

        if misc_total >= max(2, len(distinct_students)):
            signals.append("consistently_reveals_misconceptions")

        if not signals and 0.35 <= pass_rate <= 0.85 and abandon_rate < 0.25:
            signals.append("high_diagnostic_value")

        return {
            "topic_id": topic_id,
            "topic_title": topic_title,
            "sufficient_multi_student_evidence": True,
            "distinct_students": len(distinct_students),
            "evaluated_attempts": evaluated_count,
            "pass_rate": round(pass_rate, 3),
            "abandonment_rate": round(abandon_rate, 3),
            "top_misconception_category": top_misc_category,
            "quality_signals": signals,
            "advisory_action": advisory,
            "human_review_recommended": human_review,
        }

    @classmethod
    async def analyze_system_quiz_intelligence(
        cls,
        session: AsyncSession,
        *,
        limit: int = 8,
    ) -> Dict[str, Any]:
        """Return anonymized multi-student quiz quality report across practiced syllabus topics."""
        topic_ids = list(
            (
                await session.execute(
                    select(Quiz.topic_id)
                    .group_by(Quiz.topic_id)
                    .order_by(func.count(Quiz.id).desc())
                    .limit(max(1, min(15, int(limit))))
                )
            )
            .scalars()
            .all()
        )
        reports: List[Dict[str, Any]] = []
        for tid in topic_ids:
            rep = await cls.analyze_topic_quiz_quality(session, topic_id=tid)
            reports.append(rep)
        return {
            "topics_evaluated": len(reports),
            "min_student_threshold": MIN_QUIZ_QUALITY_STUDENT_SAMPLES,
            "governance_note": "Read-only aggregated diagnostics; curriculum content is never modified automatically.",
            "topics": reports,
        }


def record_teaching_intelligence_telemetry(
    telemetry_sink: Any,
    trace: Optional[Dict[str, Any]],
    *,
    correlation_id: Optional[str] = None,
    trace_id: Optional[str] = None,
) -> None:
    """
    Emit privacy-safe categorical & numeric teaching intelligence telemetry.
    Never logs raw student prompts, answers, transcripts, or PII.
    """
    if telemetry_sink is None or not isinstance(trace, dict) or not trace.get("selected_strategy"):
        return
    try:
        telemetry_sink.record_event(
            "teaching_intelligence_decision",
            component="teaching_intelligence",
            outcome=str(trace.get("decision_type") or "selected"),
            correlation_id=correlation_id,
            trace_id=trace_id,
            attributes={
                "strategy_selected": str(trace.get("selected_strategy")),
                "previous_strategy": str(trace.get("previous_strategy") or "none"),
                "strategy_changed": bool(trace.get("changed", False)),
                "evidence_count": int(trace.get("evidence_count") or 0),
                "confidence": round(float(trace.get("confidence") or 0.0), 3),
                "concept_id": str(trace.get("concept_id") or "unspecified"),
                "outcome_category": str(trace.get("outcome_category") or "untested"),
                "learning_stage": str(trace.get("learning_stage") or "explanation_delivered"),
                "governance_compliant": bool(trace.get("governance_compliant", True)),
            },
        )
    except Exception:
        pass
