"""
Phase I — Autonomous Learning Orchestration Service.

Connects goals, curriculum prerequisites, mastery profiles, misconceptions,
pending quizzes, Phase F tasks, Phase G continuity memory, and Phase H teaching
effectiveness into ONE unified, deterministic, explainable learning objective
and next-best-action coordinator across the seven existing agents.

Governance:
- 0 LLM calls for deterministic orchestration decisions.
- Never modifies source code, model weights, core system prompts, or curriculum rules.
- Never flags stagnation from a single incorrect answer.
- Strictly student-isolated and privacy-safe.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.models.curriculum import Topic
from backend.app.db.models.learning_runtime import LearningTask
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import Quiz
from backend.app.services.teaching_intelligence_service import (
    TEACHING_STRATEGIES,
    validate_governance_decision,
)

# Minimum evidence thresholds preventing premature stagnation or false mastery claims
MIN_STAGNATION_EVALUATED_ATTEMPTS: int = 3
MIN_STAGNATION_CONSECUTIVE_FAILURES: int = 2
MIN_STAGNATION_OVERDUE_TASKS: int = 2

VALID_NEXT_BEST_ACTIONS: Tuple[str, ...] = (
    "resume_unfinished_assessment",
    "clarify_goal_consent",
    "repair_misconception",
    "intervene_stagnation",
    "explain_differently",
    "revise_due_concept",
    "complete_active_milestone",
    "targeted_practice",
    "evaluate_understanding",
    "start_new_concept",
    "recommend_learning_break",
    "request_clarification",
)

ACTION_TO_AGENT_AND_WORKFLOW: Dict[str, Tuple[str, str]] = {
    "resume_unfinished_assessment": ("evaluation_agent", "EVALUATION_WITH_REMEDIATION"),
    "clarify_goal_consent": ("study_planner", "STUDY_PLANNING"),
    "repair_misconception": ("teaching_agent", "CONCEPT_REMEDIATION"),
    "intervene_stagnation": ("performance_analyst", "CONCEPT_REMEDIATION"),
    "explain_differently": ("teaching_agent", "CONCEPT_REMEDIATION"),
    "revise_due_concept": ("quiz_agent", "QUIZ_GENERATION"),
    "complete_active_milestone": ("quiz_agent", "QUIZ_GENERATION"),
    "targeted_practice": ("quiz_agent", "QUIZ_GENERATION"),
    "evaluate_understanding": ("quiz_agent", "QUIZ_GENERATION"),
    "start_new_concept": ("teaching_agent", "DIRECT_TEACHING"),
    "recommend_learning_break": ("student_mentor", "STUDENT_MENTORSHIP"),
    "request_clarification": ("orchestrator", "OUT_OF_SCOPE"),
}


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def detect_learning_stagnation(
    *,
    topic_profile: Optional[Dict[str, Any]] = None,
    strategy_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    pending_tasks: Optional[List[Dict[str, Any]]] = None,
    loop_count: int = 0,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Conservatively detect genuine learning stagnation from longitudinal evidence.
    Never triggers on 1 single incorrect answer or < MIN_STAGNATION_EVALUATED_ATTEMPTS
    when relying on score plateau signals alone.
    """
    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    tp = topic_profile or {}
    stats = strategy_stats or {}
    tasks = pending_tasks or []

    evaluated = int(tp.get("evaluated_questions") or 0)
    mastery = tp.get("calibrated_mastery")
    trend = str(tp.get("trend") or "insufficient_data")
    rep_misc = int(tp.get("repeated_misconception_count") or 0)
    act_misc = int(tp.get("active_misconception_count") or 0)

    ineffective_strategies = [
        s_name
        for s_name, st in stats.items()
        if isinstance(st, dict)
        and (
            int(st.get("consecutive_failures") or 0) >= MIN_STAGNATION_CONSECUTIVE_FAILURES
            or (
                int(st.get("evidence_count") or 0) >= 2
                and st.get("evidence_status") == "ineffective"
            )
        )
    ]

    overdue_tasks = 0
    for t in tasks:
        if not isinstance(t, dict):
            continue
        sched = t.get("scheduled_for")
        if isinstance(sched, str) and sched:
            try:
                sdt = datetime.fromisoformat(sched)
                if sdt.tzinfo is None:
                    sdt = sdt.replace(tzinfo=timezone.utc)
                if (ref_now - sdt).total_seconds() >= 86400.0:
                    overdue_tasks += 1
            except Exception:
                pass

    signals: List[str] = []
    obstacle_type = "none"

    if evaluated >= MIN_STAGNATION_EVALUATED_ATTEMPTS and (
        trend == "declining" or (mastery is not None and float(mastery) < 0.55)
    ):
        signals.append("repeated_low_or_declining_assessments")
        obstacle_type = "conceptual_plateau"

    if rep_misc >= 2 or act_misc >= 2:
        signals.append("recurring_misconceptions")
        obstacle_type = "recurring_misconception"

    if ineffective_strategies:
        signals.append("repeated_strategy_failure")
        if obstacle_type == "none":
            obstacle_type = "ineffective_teaching_approach"

    if loop_count >= 2:
        signals.append("in_session_remediation_stall")
        if obstacle_type == "none":
            obstacle_type = "repeated_turn_struggle"

    if overdue_tasks >= MIN_STAGNATION_OVERDUE_TASKS:
        signals.append("stalled_overdue_tasks")
        if obstacle_type == "none":
            obstacle_type = "session_stagnation"

    # Conservative gate: require >= 2 independent signals OR recurring failure on >= 3 evaluated attempts
    # OR ineffective verified strategy with >= 2 failures (1 wrong answer alone -> never stagnant!)
    has_longitudinal_stagnation = bool(
        len(signals) >= 2
        or (evaluated >= MIN_STAGNATION_EVALUATED_ATTEMPTS and trend == "declining" and mastery is not None and float(mastery) < 0.6)
        or (rep_misc >= 2 and evaluated >= 2)
        or (bool(ineffective_strategies) and evaluated >= 2)
    )

    if not has_longitudinal_stagnation:
        return {
            "is_stagnant": False,
            "obstacle_type": "none",
            "signals": signals,
            "evaluated_attempts": evaluated,
            "ineffective_strategies": ineffective_strategies,
            "recommended_alternative_strategy": None,
            "reason": (
                "Insufficient longitudinal evidence to classify stagnation."
                if evaluated < MIN_STAGNATION_EVALUATED_ATTEMPTS
                else "Learning trajectory does not indicate stagnation."
            ),
        }

    # Pick a validated alternative strategy not in `ineffective_strategies`
    alt_strategy = next(
        (s for s in ("worked_example_scaffold", "misconception_repair", "analogical_realworld", "socratic_micro_check", "guided_practice")
         if s in TEACHING_STRATEGIES and s not in ineffective_strategies),
        "socratic_micro_check",
    )

    return {
        "is_stagnant": True,
        "obstacle_type": obstacle_type,
        "signals": signals,
        "evaluated_attempts": evaluated,
        "ineffective_strategies": ineffective_strategies,
        "recommended_alternative_strategy": alt_strategy,
        "reason": f"Longitudinal evidence shows {obstacle_type} ({', '.join(signals)}); intervening with '{alt_strategy}' and targeted practice.",
    }


def prioritize_revision_topics(
    *,
    knowledge_profile: Optional[Dict[str, Any]] = None,
    curriculum_topics: Optional[List[Dict[str, Any]]] = None,
    now: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """
    Deterministically prioritize due revision topics by:
      1. Active misconceptions & weak mastery
      2. Curriculum chapter prerequisite order (`chapter_number` ascending)
      3. Revision overdue / declining trend
    Never fabricates topics outside `knowledge_profile` / `curriculum_topics`.
    """
    kp = knowledge_profile or {}
    chapter_map: Dict[str, int] = {}
    if isinstance(curriculum_topics, list):
        for idx, t in enumerate(curriculum_topics):
            if isinstance(t, dict) and t.get("topic_id"):
                chapter_map[t["topic_id"]] = int(t.get("chapter_number") or (idx + 1))

    candidates: Dict[str, Dict[str, Any]] = {}
    for bucket in ("weak_topics", "revision_due_topics", "declining_topics"):
        for item in kp.get(bucket) or []:
            if not isinstance(item, dict) or not item.get("topic_id"):
                continue
            tid = item["topic_id"]
            if tid not in candidates:
                candidates[tid] = dict(item)

    ranked: List[Tuple[Tuple[int, float, int, str], Dict[str, Any]]] = []
    for tid, item in candidates.items():
        status = str(item.get("status") or item.get("mastery_status") or "not_started")
        mastery = float(item.get("calibrated_mastery") if item.get("calibrated_mastery") is not None else 0.5)
        rep_misc = int(item.get("repeated_misconception_count") or 0)
        act_misc = int(item.get("active_misconception_count") or 0)
        trend = str(item.get("trend") or "insufficient_data")
        chap_num = int(item.get("chapter_number") or chapter_map.get(tid, 999))

        tier = 3
        if status == "weak" or rep_misc >= 1 or act_misc >= 1:
            tier = 0
        elif trend == "declining":
            tier = 1
        elif item.get("needs_revision"):
            tier = 2

        priority_score = round(
            max(0.0, 100.0 - (tier * 20.0) - (mastery * 15.0) - min(15.0, chap_num * 0.5) + min(15.0, (rep_misc + act_misc) * 5.0)),
            2,
        )
        ranked.append(
            (
                (tier, mastery, chap_num, tid),
                {
                    "topic_id": tid,
                    "topic_title": item.get("topic_title"),
                    "chapter_number": chap_num if chap_num < 999 else None,
                    "priority_score": priority_score,
                    "status": status,
                    "trend": trend,
                    "needs_revision": bool(item.get("needs_revision")),
                    "active_misconception_count": act_misc,
                },
            )
        )

    ranked.sort(key=lambda x: x[0])
    return [entry for _key, entry in ranked[:5]]


def resolve_agent_recommendation_conflict(
    *,
    proposed_difficulty: Optional[str],
    topic_profile: Optional[Dict[str, Any]] = None,
    stagnation_assessment: Optional[Dict[str, Any]] = None,
    has_active_quiz: bool = False,
    awaiting_goal_confirmation: bool = False,
    loop_count: int = 0,
    max_loops: int = 3,
    remaining_llm_budget: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Resolve conflicting recommendations across QuizAgent, PerformanceAnalyst,
    StudyPlanner, and EvaluationAgent deterministically under MasterOrchestrator.
    """
    tp = topic_profile or {}
    stag = stagnation_assessment or {}
    diff = proposed_difficulty or "easy"
    conflicts_resolved: List[str] = []

    evaluated = int(tp.get("evaluated_questions") or 0)
    status = str(tp.get("status") or "not_started")
    has_misc = int(tp.get("active_misconception_count") or 0) > 0 or int(tp.get("repeated_misconception_count") or 0) > 0

    if diff == "challenging" and (stag.get("is_stagnant") or has_misc or status == "weak" or evaluated < 3):
        diff = "easy" if (stag.get("is_stagnant") or status == "weak" or has_misc) else "medium"
        conflicts_resolved.append(
            f"Capped QuizAgent difficulty from 'challenging' to '{diff}' due to weakness/misconception/insufficient-evidence profile."
        )

    if has_active_quiz and awaiting_goal_confirmation:
        conflicts_resolved.append(
            "Prioritized active in-progress quiz evaluation over goal confirmation prompt to keep assessment coherent."
        )

    if loop_count >= max_loops:
        conflicts_resolved.append(
            "Honored remediation retry cap: paused automatic retry quiz and prioritized conceptual review/break."
        )

    if remaining_llm_budget is not None and remaining_llm_budget <= 0:
        conflicts_resolved.append(
            "Remaining LLM budget exhausted: enforced deterministic/template execution without extra model calls."
        )

    return {
        "resolved_difficulty": diff,
        "has_conflicts": bool(conflicts_resolved),
        "resolutions": conflicts_resolved,
    }


def _find_unmet_prerequisite(
    *,
    target_topic_id: Optional[str],
    curriculum_topics: Optional[List[Dict[str, Any]]],
    knowledge_profile: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Infer sequential prerequisite gaps cleanly from syllabus `chapter_number` within
    the same subject without inventing external dependencies: if chapter N is target
    and earlier chapter M < N in the same subject is 'weak' or has active misconceptions,
    surface chapter M as a prerequisite reinforcement candidate.
    """
    if not target_topic_id or not isinstance(curriculum_topics, list) or not isinstance(knowledge_profile, dict):
        return None
    target_meta = next(
        (t for t in curriculum_topics if isinstance(t, dict) and t.get("topic_id") == target_topic_id),
        None,
    )
    if not target_meta:
        return None
    t_subj = target_meta.get("subject_id")
    t_chap = int(target_meta.get("chapter_number") or 0)
    if t_chap <= 1:
        return None

    weak_by_id = {
        w.get("topic_id"): w
        for w in (knowledge_profile.get("weak_topics") or [])
        if isinstance(w, dict) and w.get("topic_id")
    }
    earlier = [
        t for t in curriculum_topics
        if isinstance(t, dict)
        and t.get("subject_id") == t_subj
        and int(t.get("chapter_number") or 0) < t_chap
        and t.get("topic_id") in weak_by_id
    ]
    if not earlier:
        return None
    earlier.sort(key=lambda t: int(t.get("chapter_number") or 0))
    prereq = earlier[0]
    return {
        "topic_id": prereq.get("topic_id"),
        "topic_title": prereq.get("chapter_title") or prereq.get("topic_title"),
        "chapter_number": prereq.get("chapter_number"),
    }


def build_unified_learning_objective(
    *,
    student_id: str,
    knowledge_profile: Optional[Dict[str, Any]] = None,
    goal_summary: Optional[Dict[str, Any]] = None,
    active_topic_id: Optional[str] = None,
    active_topic_name: Optional[str] = None,
    pending_quiz: Optional[Dict[str, Any]] = None,
    pending_tasks: Optional[List[Dict[str, Any]]] = None,
    strategy_intelligence: Optional[Dict[str, Any]] = None,
    curriculum_topics: Optional[List[Dict[str, Any]]] = None,
    recommended_difficulty: Optional[str] = None,
    exam_readiness: Optional[Dict[str, Any]] = None,
    exam_preparation_plan: Optional[Dict[str, Any]] = None,
    loop_count: int = 0,
    max_loops: int = 3,
    remaining_llm_budget: Optional[int] = None,
    confusion_detected: bool = False,
    language: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Produce ONE unified student learning objective, stagnation check, revision ranking,
    and deterministic Next Best Learning Action with traceable evidence & success criteria.
    """
    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)
    kp = knowledge_profile or {}
    gs = goal_summary or {}
    s_intel = strategy_intelligence or {}
    tasks = pending_tasks or []
    te = bool(language and language.lower().startswith("te"))

    strong_topics = [
        {"topic_id": s.get("topic_id"), "topic_title": s.get("topic_title")}
        for s in (kp.get("strong_topics") or [])
        if isinstance(s, dict) and s.get("topic_id")
    ]
    strong_ids = {s["topic_id"] for s in strong_topics}

    # Resolve active topic profile carefully
    active_tp = kp.get("active_topic") if isinstance(kp.get("active_topic"), dict) else None
    if active_tp and active_topic_id and active_tp.get("topic_id") != active_topic_id:
        active_tp = None
    if active_tp is None and active_topic_id:
        for b in ("weak_topics", "revision_due_topics", "declining_topics", "improving_topics", "developing_topics", "insufficient_evidence_topics", "strong_topics"):
            for entry in kp.get(b) or []:
                if isinstance(entry, dict) and entry.get("topic_id") == active_topic_id:
                    active_tp = entry
                    break
            if active_tp is not None:
                break

    revision_queue = prioritize_revision_topics(
        knowledge_profile=kp,
        curriculum_topics=curriculum_topics,
        now=ref_now,
    )
    stagnation = detect_learning_stagnation(
        topic_profile=active_tp,
        strategy_stats=s_intel.get("strategy_stats"),
        pending_tasks=tasks,
        loop_count=loop_count,
        now=ref_now,
    )
    conflicts = resolve_agent_recommendation_conflict(
        proposed_difficulty=recommended_difficulty,
        topic_profile=active_tp,
        stagnation_assessment=stagnation,
        has_active_quiz=bool(pending_quiz),
        awaiting_goal_confirmation=bool(gs.get("awaiting_confirmation")),
        loop_count=loop_count,
        max_loops=max_loops,
        remaining_llm_budget=remaining_llm_budget,
    )

    unmet_prereq = _find_unmet_prerequisite(
        target_topic_id=active_topic_id,
        curriculum_topics=curriculum_topics,
        knowledge_profile=kp,
    )

    # Determine next best action deterministically without repeating mastered topics needlessly
    focus_ms = gs.get("focus_milestone") or gs.get("next_milestone") or {}
    ms_topic_id = focus_ms.get("topic_id") if isinstance(focus_ms, dict) else None
    ms_topic_title = focus_ms.get("topic_title") if isinstance(focus_ms, dict) else None

    target_topic_id = active_topic_id
    target_topic_title = active_topic_name
    action_type = "start_new_concept"
    reason = "Begin learning the selected curriculum topic with clear intuitive explanation."
    evidence_refs: List[str] = []
    success_criteria = "Student demonstrates understanding through a post-explanation check or correct practice answer."
    selected_strategy = s_intel.get("recommended_effective_strategy") or "standard_conceptual"

    if pending_quiz:
        action_type = "resume_unfinished_assessment"
        target_topic_id = pending_quiz.get("topic_id") or target_topic_id
        reason = "Student has an active unfinished quiz question in progress."
        evidence_refs.append(f"quiz_id={pending_quiz.get('quiz_id', 'active')}")
        success_criteria = "Evaluate student's answer accurately and diagnose any remaining misconception."
    elif loop_count >= max_loops or (stagnation["is_stagnant"] and loop_count >= 2 and confusion_detected):
        action_type = "recommend_learning_break"
        reason = "Multiple consecutive struggle cycles reached; recommend a brief reset break before revisiting core ideas."
        evidence_refs.append(f"loop_count={loop_count}")
        success_criteria = "Student takes a brief mental reset and resumes with lower cognitive fatigue."
    elif gs.get("awaiting_confirmation") and not pending_quiz:
        action_type = "clarify_goal_consent"
        target_topic_id = ms_topic_id or target_topic_id
        target_topic_title = ms_topic_title or target_topic_title
        reason = "Proposed learning plan requires explicit student consent before activation."
        evidence_refs.append(f"plan_id={gs.get('plan_id')}")
        success_criteria = "Student confirms or adjusts the proposed learning plan."
    elif stagnation["is_stagnant"]:
        action_type = "intervene_stagnation"
        selected_strategy = stagnation.get("recommended_alternative_strategy") or "worked_example_scaffold"
        reason = stagnation["reason"]
        evidence_refs.extend(stagnation["signals"])
        success_criteria = f"Student answers >= 2 checks correctly using alternative strategy '{selected_strategy}'."
    elif active_tp and int(active_tp.get("active_misconception_count") or 0) > 0:
        action_type = "repair_misconception"
        selected_strategy = "misconception_repair"
        reason = f"Active misconception detected in {active_topic_name or active_tp.get('topic_title', 'this topic')}."
        evidence_refs.append(f"active_misconceptions={active_tp.get('active_misconception_count')}")
        success_criteria = "Misconception transitions to resolved after verified correct demonstration (>= 0.8 score)."
    elif confusion_detected:
        action_type = "explain_differently"
        selected_strategy = (
            s_intel.get("recommended_effective_strategy")
            or next(
                (s for s in ("analogical_realworld", "worked_example_scaffold", "socratic_micro_check")
                 if s not in (s_intel.get("ineffective_strategies") or [])),
                "analogical_realworld",
            )
        )
        reason = "Confusion signal detected; switch pedagogical approach cleanly without repeating prior wording."
        evidence_refs.append("confusion_signal=true")
        success_criteria = "Student confirms clarity on the understanding micro-check."
    elif unmet_prereq and (active_tp is None or int(active_tp.get("evaluated_questions") or 0) == 0):
        action_type = "revise_due_concept"
        target_topic_id = unmet_prereq["topic_id"]
        target_topic_title = unmet_prereq["topic_title"]
        selected_strategy = "worked_example_scaffold"
        reason = f"Foundational prerequisite chapter ({unmet_prereq['topic_title']}) needs strengthening before advancing."
        evidence_refs.append(f"prerequisite_weak={unmet_prereq['topic_id']}")
        success_criteria = "Prerequisite concept stabilizes cleanly before tackling dependent chapter."
    elif revision_queue and (
        not target_topic_id
        or target_topic_id in strong_ids
        or any(r["topic_id"] == target_topic_id and r.get("needs_revision") for r in revision_queue)
    ):
        top_rev = revision_queue[0]
        target_topic_id = top_rev["topic_id"]
        target_topic_title = top_rev.get("topic_title") or target_topic_title
        action_type = "revise_due_concept"
        reason = f"Prioritized revision needed for {target_topic_title or 'weak/due concept'} based on mastery and schedule evidence."
        evidence_refs.append(f"revision_priority_score={top_rev['priority_score']}")
        success_criteria = "Successful spaced recall without active misconceptions."
    elif ms_topic_id and ms_topic_id not in strong_ids and (not target_topic_id or target_topic_id in strong_ids):
        target_topic_id = ms_topic_id
        target_topic_title = ms_topic_title or target_topic_title
        ms_status = str(focus_ms.get("mastery_status") or "not_started") if isinstance(focus_ms, dict) else "not_started"
        if ms_status in ("weak", "developing", "insufficient_evidence"):
            action_type = "complete_active_milestone"
            reason = f"Advance active learning goal '{gs.get('title', 'Study Goal')}' by practicing milestone '{target_topic_title}'."
            evidence_refs.append(f"milestone_id={focus_ms.get('milestone_id', 'next')}")
            success_criteria = "Reach verified strong milestone threshold (>= 3 attempts, >= 0.5 confidence, calibrated mastery >= 0.75)."
        else:
            action_type = "start_new_concept"
            reason = f"Introduce next goal milestone '{target_topic_title}' cleanly."
            evidence_refs.append(f"milestone_topic={ms_topic_id}")
    elif active_tp and str(active_tp.get("status")) in ("weak", "developing"):
        action_type = "targeted_practice"
        reason = f"Continue adaptive practice in {target_topic_title or 'current topic'} to consolidate mastery."
        evidence_refs.append(f"status={active_tp.get('status')}")
        success_criteria = "Consistent accurate answers raising confidence and calibrated mastery."
    elif target_topic_id and target_topic_id in strong_ids:
        # Avoid repeatedly recommending already-mastered topic unless revision is due
        next_unmastered = None
        if isinstance(curriculum_topics, list):
            for ct in curriculum_topics:
                if isinstance(ct, dict) and ct.get("topic_id") and ct["topic_id"] not in strong_ids:
                    next_unmastered = ct
                    break
        if next_unmastered is not None:
            target_topic_id = next_unmastered["topic_id"]
            target_topic_title = next_unmastered.get("chapter_title") or next_unmastered.get("topic_title")
            action_type = "start_new_concept"
            reason = "Prior concept already mastered; advancing naturally to next unmastered syllabus concept."
            evidence_refs.append("skipped_already_mastered=true")
        else:
            action_type = "targeted_practice"
            reason = "Reinforcing current topic mastery with calibrated challenge practice."
            evidence_refs.append("strong_mastery_maintenance")
    elif not target_topic_id and isinstance(exam_preparation_plan, dict):
        next_exam_act = exam_preparation_plan.get("next_recommended_activity")
        if isinstance(next_exam_act, dict) and next_exam_act.get("topic_id"):
            target_topic_id = next_exam_act["topic_id"]
            target_topic_title = next_exam_act.get("topic_title") or target_topic_title
            act_k = str(next_exam_act.get("activity_type") or "")
            if act_k in ("weak_topic_remediation", "mistake_correction"):
                action_type = "repair_misconception"
            elif act_k == "retention_verification":
                action_type = "revise_due_concept"
            elif act_k in ("targeted_practice", "timed_mock_examination"):
                action_type = "targeted_practice"
            else:
                action_type = "start_new_concept"
            reason = str(next_exam_act.get("reason") or reason)
            evidence_refs.append(f"exam_activity={act_k or 'exam_prep'}")
            success_criteria = "Demonstrate verified syllabus mastery and retention before exam."

    if action_type not in VALID_NEXT_BEST_ACTIONS:
        action_type = "start_new_concept"

    resp_agent, rec_workflow = ACTION_TO_AGENT_AND_WORKFLOW.get(
        action_type, ("teaching_agent", "DIRECT_TEACHING")
    )

    objective_title = (
        gs.get("title")
        or (f"Master {target_topic_title}" if target_topic_title else "Personalized Learning Progression")
    )

    action_label_en = {
        "resume_unfinished_assessment": "Continue your unfinished question",
        "clarify_goal_consent": "Review & confirm your learning goal",
        "repair_misconception": f"Clarify concept gap in {target_topic_title or 'this topic'}",
        "intervene_stagnation": f"Try a fresh approach for {target_topic_title or 'this topic'}",
        "explain_differently": f"Re-explain {target_topic_title or 'this concept'} another way",
        "revise_due_concept": f"Guided revision on {target_topic_title or 'due topic'}",
        "complete_active_milestone": f"Practice milestone: {target_topic_title or 'next chapter'}",
        "targeted_practice": f"Targeted practice on {target_topic_title or 'current topic'}",
        "evaluate_understanding": f"Check understanding in {target_topic_title or 'current topic'}",
        "start_new_concept": f"Explore {target_topic_title or 'next concept'} step by step",
        "recommend_learning_break": "Take a brief 5-minute refresh break",
        "request_clarification": "Clarify which topic you would like to focus on",
    }.get(action_type, "Continue learning step by step")

    action_label_te = {
        "resume_unfinished_assessment": "మీ అసంపూర్ణ ప్రశ్నను కొనసాగించండి",
        "clarify_goal_consent": "మీ అభ్యాస ప్రణాళికను సమీక్షించి ప్రారంభించండి",
        "repair_misconception": f"{target_topic_title or 'ఈ అంశం'} లోని సందేహాన్ని సరిదిద్దుకుందాం",
        "intervene_stagnation": f"{target_topic_title or 'ఈ అంశం'} ను కొత్త విధానంలో నేర్చుకుందాం",
        "explain_differently": f"{target_topic_title or 'ఈ భావన'} ను మరో సులభ విధానంలో చూద్దాం",
        "revise_due_concept": f"{target_topic_title or 'అంశం'} పునశ్చరణ చేద్దాం",
        "complete_active_milestone": f"మైలురాయి అభ్యాసం: {target_topic_title or 'తదుపరి అధ్యాయం'}",
        "targeted_practice": f"{target_topic_title or 'ప్రస్తుత అంశం'} పై అభ్యాసం చేద్దాం",
        "evaluate_understanding": f"{target_topic_title or 'ప్రస్తుత అంశం'} అవగాహన పరిశీలన",
        "start_new_concept": f"{target_topic_title or 'తదుపరి భావన'} నేర్చుకుందాం",
        "recommend_learning_break": "5 నిమిషాలు విశ్రాంతి తీసుకుని తిరిగి ప్రారంభిద్దాం",
        "request_clarification": "మీరు ఏ అంశంపై దృష్టి పెట్టాలనుకుంటున్నారో చెప్పండి",
    }.get(action_type, "దశలవారీగా నేర్చుకోవడం కొనసాగిద్దాం")

    return {
        "student_id": student_id,
        "objective_title": objective_title,
        "goal_plan_id": gs.get("plan_id"),
        "goal_status": gs.get("status"),
        "completed_milestones": int(gs.get("completed_milestones") or 0),
        "total_milestones": int(gs.get("total_milestones") or 0),
        "target_topic_id": target_topic_id,
        "target_topic_title": target_topic_title,
        "already_mastered_count": len(strong_topics),
        "next_best_action": {
            "action_type": action_type,
            "action_label": action_label_te if te else action_label_en,
            "action_label_en": action_label_en,
            "action_label_te": action_label_te,
            "target_topic_id": target_topic_id,
            "target_topic_title": target_topic_title,
            "responsible_agent": resp_agent,
            "recommended_workflow": rec_workflow,
            "recommended_strategy": selected_strategy,
            "recommended_difficulty": conflicts["resolved_difficulty"],
            "reason": reason,
            "evidence_references": evidence_refs[:5],
            "success_criteria": success_criteria,
            "governance_compliant": validate_governance_decision("student_strategy_selection"),
        },
        "stagnation_assessment": stagnation,
        "revision_queue": revision_queue[:3],
        "conflict_resolution": conflicts,
        "prerequisite_gap": unmet_prereq,
        "generated_at": ref_now.isoformat(),
    }


async def compute_student_learning_orchestration(
    session: AsyncSession,
    *,
    student_id: str,
    active_topic_id: Optional[str] = None,
    active_topic_name: Optional[str] = None,
    knowledge_profile: Optional[Dict[str, Any]] = None,
    goal_summary: Optional[Dict[str, Any]] = None,
    loop_count: int = 0,
    max_loops: int = 3,
    remaining_llm_budget: Optional[int] = None,
    confusion_detected: bool = False,
    language: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Read-only DB-backed orchestrator assembling one student's Unified Learning Objective
    from Phase C–H services cleanly without duplicating writes or adding LLM calls.
    """
    from backend.app.services.autonomous_goal_service import AutonomousGoalService
    from backend.app.services.curriculum_service import CurriculumService
    from backend.app.services.knowledge_profile_service import KnowledgeProfileService
    from backend.app.services.learning_runtime_service import (
        LearningRuntimeService,
        serialize_task_for_student,
    )
    from backend.app.services.personal_memory_service import PersonalTeacherMemoryService

    ref_now = _ensure_utc(now) or datetime.now(timezone.utc)

    kp = knowledge_profile
    if kp is None:
        kp = await KnowledgeProfileService.build_student_knowledge_profile(
            session, student_id=student_id, active_topic_id=active_topic_id, now=ref_now
        )

    gs = goal_summary
    if gs is None:
        gs = await AutonomousGoalService.build_goal_progress_summary(
            session, student_id=student_id, knowledge_profile=kp, now=ref_now
        )

    open_quiz = (
        await session.execute(
            select(Quiz)
            .where(Quiz.student_id == student_id, Quiz.status == "in_progress")
            .order_by(desc(Quiz.created_at))
            .limit(1)
        )
    ).scalar_one_or_none()
    pending_quiz = (
        {
            "quiz_id": open_quiz.id,
            "topic_id": open_quiz.topic_id,
            "difficulty": open_quiz.difficulty,
        }
        if open_quiz is not None
        else None
    )

    task_rows = await LearningRuntimeService.list_student_tasks(
        session, student_id=student_id, include_closed=False, limit=4, now=ref_now
    )
    pending_tasks = [serialize_task_for_student(t, language=language) for t in task_rows]

    s_intel = await PersonalTeacherMemoryService.get_strategy_intelligence(
        session, student_id=student_id, topic_id=active_topic_id, now=ref_now
    )

    curriculum_topics: List[Dict[str, Any]] = []
    try:
        curr_payload = await CurriculumService.get_curriculum_for_student(session, student_id)
        for subj in curr_payload.get("curriculum", []):
            s_id = subj.get("subject_id")
            for t in subj.get("topics", []):
                curriculum_topics.append(
                    {
                        "topic_id": t.get("topic_id"),
                        "subject_id": s_id,
                        "chapter_title": t.get("chapter_title"),
                        "chapter_number": t.get("chapter_number"),
                    }
                )
    except Exception:
        curriculum_topics = []

    resolved_topic_name = active_topic_name
    if not resolved_topic_name and active_topic_id:
        t_obj = await session.get(Topic, active_topic_id)
        if t_obj is not None:
            resolved_topic_name = t_obj.chapter_title

    return build_unified_learning_objective(
        student_id=student_id,
        knowledge_profile=kp,
        goal_summary=gs,
        active_topic_id=active_topic_id,
        active_topic_name=resolved_topic_name,
        pending_quiz=pending_quiz,
        pending_tasks=pending_tasks,
        strategy_intelligence=s_intel,
        curriculum_topics=curriculum_topics,
        loop_count=loop_count,
        max_loops=max_loops,
        remaining_llm_budget=remaining_llm_budget,
        confusion_detected=confusion_detected,
        language=language,
        now=ref_now,
    )
