from typing import Optional, Dict, Any
from pydantic import BaseModel, Field
from backend.app.agents.state import (
    AgentState,
    WorkflowType,
    format_personal_teacher_context,
    record_agent_handoff,
    record_agent_trace,
)
from backend.app.schemas.educational_content import ContentBlock
from backend.app.services.adaptive_learning_engine import (
    compute_adaptive_quiz_recommendation,
    validate_and_enforce_quiz_metadata,
)
from backend.app.services.llm_service import (
    invoke_llm_generate,
    resolve_task_model_preference,
)
from backend.app.services.speech_cleaner import clean_text_for_speech
from backend.app.services.token_observability import record_agent_llm_usage

class QuizQuestionSchema(BaseModel):
    question_text: str = Field(description="Clear quiz question preserving standard LaTeX math notation ($...$) where appropriate")
    expected_answer: str = Field(description="Accurate, verified answer or numerical result with LaTeX notation and units")
    speech_text: Optional[str] = Field(default=None, description="Spoken-friendly question text for Gnani Timbre voice TTS without raw LaTeX")
    hint: str = Field(description="Helpful guiding hint without giving away the exact answer")
    difficulty: str = Field(description="Difficulty level: easy, medium, or challenging")

QUIZ_AGENT_SYSTEM_INSTRUCTION = """
You are a specialized Quiz Examiner for Indian school (Classes 1-10) and Intermediate (MPC & BiPC) students.
Rules:
1. Generate exactly one syllabus-grounded question based strictly on the provided verified formulas and learning objectives.
2. In question_text, preserve standard LaTeX mathematical and scientific equations ($$...$$ or $...$) for proper visual rendering.
3. In speech_text, provide a clean natural-language spoken version for Gnani Timbre voice TTS without raw LaTeX backslashes or symbols.
4. Keep the expected answer concise, with step calculation or exact formula notation.
5. Ensure the difficulty is tailored to the student's enrolled grade and stream.
6. Provide a constructive hint that guides the student's thinking.
"""

class QuizAgent:
    """
    Quiz Agent:
    - Generates syllabus-grounded, single-concept quiz questions with LaTeX preservation.
    - Separates visual question representation from TTS speech text.
    - Validates output using structured Pydantic schema.
    - Strictly checks LLM call budget before invoking the LLM service.
    """

    def __init__(self, llm_service: Optional[object] = None):
        self.llm_service = llm_service

    async def execute(self, state: AgentState) -> AgentState:
        hops = state.get("hop_count", 0) + 1
        state["hop_count"] = hops
        state["current_agent"] = "quiz_agent"

        raw_topic = state.get("active_topic_name")
        topic: Optional[str] = raw_topic.strip() if isinstance(raw_topic, str) and raw_topic.strip() else None
        topic_display = topic or "Requested Syllabus Topic"
        formulas = state.get("verified_formulas_json") or "None"

        student_ctx = state.get("student_context") or {}
        lang = student_ctx.get("preferred_language", "te-IN")
        perf = state.get("performance_analysis") or {}

        precomputed_rec = state.get("adaptive_recommendation")
        if (
            isinstance(precomputed_rec, dict)
            and precomputed_rec.get("difficulty")
            and precomputed_rec.get("topic_id") == state.get("active_topic_id")
        ):
            adaptive_rec = precomputed_rec
        else:
            adaptive_rec = compute_adaptive_quiz_recommendation(
                topic_id=state.get("active_topic_id"),
                topic_title=topic,
                knowledge_profile=state.get("knowledge_profile"),
                workflow=state.get("workflow"),
                loop_count=int(state.get("loop_count", 0) or 0),
                weak_concepts=state.get("weak_concepts"),
                active_misconceptions=state.get("active_misconceptions"),
                performance_analysis=perf,
                explicit_current_mastery=state.get("current_mastery"),
                selection_mode="active_topic" if state.get("active_topic_id") else "stateless_fallback",
                language=lang,
            ).to_dict()
            state["adaptive_recommendation"] = adaptive_rec

        target_diff = adaptive_rec["difficulty"]
        state["recommended_difficulty"] = target_diff
        outcome_prof = state.get("learning_outcome_profile") or {}
        has_active_misc = bool(state.get("active_misconceptions"))
        tp_status = adaptive_rec.get("topic_status", "not_started")
        tr_verified = bool((outcome_prof.get("knowledge_transfer") or {}).get("transfer_verified"))
        assessment_focus = (
            "transfer_application"
            if (
                not has_active_misc
                and target_diff in ("medium", "challenging")
                and tp_status in ("strong", "developing")
                and not tr_verified
            )
            else "foundational_recall"
        )

        # Check LLM budget BEFORE making an LLM call
        call_count = state.get("llm_call_count", 0)
        max_budget = state.get("max_llm_budget", 1)
        if call_count >= max_budget:
            # Deterministic budget-limit fallback question
            fallback_q = validate_and_enforce_quiz_metadata(
                {
                    "question_text": f"What is the standard formula used in {topic_display}?",
                    "expected_answer": formulas,
                    "speech_text": f"What is the standard formula used in {topic_display}?",
                    "hint": "Check your textbook summary section.",
                    "difficulty": target_diff,
                },
                adaptive_rec,
                fallback_topic_title=topic,
            )
            state["quiz_question"] = fallback_q
            state["final_response"] = (
                f"### ❓ ప్రశ్న (Question)\n{fallback_q['question_text']}\n\n"
                f"*సూచన (Hint):* {fallback_q['hint']}"
            )
            if fallback_q.get("selection_reason"):
                state["final_response"] += f"\n\n*అభ్యాస స్థాయి:* {fallback_q['selection_reason']}"
            state["visual_content"] = state["final_response"]
            state["speech_text"] = fallback_q["speech_text"]
            state["structured_content"] = {
                "title": topic_display,
                "selection_reason": fallback_q.get("selection_reason"),
                "recommended_difficulty": fallback_q["difficulty"],
                "blocks": [
                    ContentBlock(
                        type="knowledge_check",
                        question=fallback_q["question_text"],
                        hint=fallback_q["hint"],
                        answer=fallback_q["expected_answer"],
                    ).model_dump()
                ],
            }
            record_agent_trace(
                state=state,
                agent_name="quiz_agent",
                outcome="budget_exhausted_fallback",
                handoff_reason="Budget limit reached; returned deterministic fallback quiz question",
            )
            return state

        student_ctx = state.get("student_context") or {}
        tier = student_ctx.get("education_level", "school")
        grade = student_ctx.get("grade_or_year", 10)
        stream = student_ctx.get("group_stream", "")
        lang = student_ctx.get("preferred_language", "te-IN")

        objectives = state.get("learning_objectives_json") or "None"
        active_miscs = state.get("active_misconceptions") or []
        focus_concept = adaptive_rec.get("target_focus_concept")
        if not focus_concept and active_miscs:
            focus_concept = active_miscs[0].get("description", active_miscs[0].get("title", ""))
        misc_focus = ""
        if focus_concept:
            misc_focus = f"\nTargeted Diagnostic Focus (test student's understanding against known misconception): {focus_concept}\n"
        adaptive_note = adaptive_rec.get("internal_explanation", "")
        personal_ctx = format_personal_teacher_context(state, "quiz_agent")
        mm_ctx = state.get("multimodal_context") if isinstance(state.get("multimodal_context"), dict) else {}
        visual_quiz_note = (
            f"\nRecent Visual Learning Context ({mm_ctx.get('visual_mode', 'image')}): {mm_ctx.get('visual_summary')}\n"
            if mm_ctx.get("visual_summary")
            else ""
        )
        transfer_instruction = (
            "\nAssessment Focus: Design an unfamiliar real-world application or reasoning problem "
            "(why/how/predict) within this syllabus topic so memorized recall alone is insufficient.\n"
            if assessment_focus == "transfer_application"
            else ""
        )

        prompt = (
            f"Generate one syllabus-grounded quiz question for a {tier} grade {grade} student ({stream}).\n"
            f"Active Topic: {topic_display}.\n"
            f"Verified Formulas: {formulas}.\n"
            f"Learning Objectives: {objectives}.\n"
            f"Target Difficulty: {target_diff} (strictly match this deterministic difficulty).\n"
            f"Adaptive Calibration Context: {adaptive_note}\n"
            f"Language: {lang}.\n"
            f"{transfer_instruction}"
            f"{misc_focus}"
            f"{visual_quiz_note}"
            f"{personal_ctx}\n"
            "Format the question with LaTeX math ($...$) if it contains equations. "
            "Provide natural speech text for voice synthesis without raw LaTeX."
        )

        try:
            if self.llm_service:
                state["llm_call_count"] = call_count + 1
                quiz_complexity = (
                    "high"
                    if (
                        target_diff == "challenging"
                        or bool(active_miscs)
                        or state.get("workflow")
                        in (
                            WorkflowType.CONCEPT_REMEDIATION.value,
                            WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value,
                        )
                    )
                    else "standard"
                )
                preferred_model = resolve_task_model_preference(
                    self.llm_service,
                    "quiz_agent",
                    complexity=quiz_complexity,
                )
                res = await invoke_llm_generate(
                    self.llm_service,
                    prompt=prompt,
                    system_instruction=QUIZ_AGENT_SYSTEM_INSTRUCTION,
                    temperature=0.4,
                    json_schema=QuizQuestionSchema,
                    preferred_model=preferred_model,
                )
                record_agent_llm_usage(
                    state,
                    agent_name="quiz_agent",
                    model=getattr(res, "model", None),
                    usage=getattr(res, "usage", None),
                    latency_ms=getattr(res, "latency_ms", None),
                    streamed=False,
                )
                if res.parsed_json and isinstance(res.parsed_json, QuizQuestionSchema):
                    q_data = res.parsed_json.model_dump()
                else:
                    q_data = {
                        "question_text": res.content,
                        "expected_answer": "Verified formula",
                        "speech_text": clean_text_for_speech(res.content),
                        "hint": "Think about the key principles.",
                        "difficulty": target_diff,
                    }
                q_data = validate_and_enforce_quiz_metadata(
                    q_data, adaptive_rec, fallback_topic_title=topic
                )
                q_data["assessment_focus"] = assessment_focus

                state["quiz_question"] = q_data
                state["final_response"] = (
                    f"### ❓ ప్రశ్న (Question)\n{q_data['question_text']}\n\n"
                    f"*సూచన (Hint):* {q_data['hint']}"
                )
                if q_data.get("selection_reason"):
                    state["final_response"] += f"\n\n*అభ్యాస స్థాయి:* {q_data['selection_reason']}"
                state["visual_content"] = state["final_response"]
                state["speech_text"] = q_data["speech_text"]
                state["structured_content"] = {
                    "title": topic_display,
                    "selection_reason": q_data.get("selection_reason"),
                    "recommended_difficulty": q_data["difficulty"],
                    "assessment_focus": assessment_focus,
                    "blocks": [
                        ContentBlock(
                            type="knowledge_check",
                            question=q_data["question_text"],
                            hint=q_data["hint"],
                            answer=q_data["expected_answer"],
                        ).model_dump()
                    ],
                }
                record_agent_trace(
                    state=state,
                    agent_name="quiz_agent",
                    outcome="quiz_generated",
                    handoff_reason=f"Generated {target_diff} question for {topic_display} ({adaptive_rec.get('reason_code')})",
                )
                record_agent_handoff(
                    state,
                    from_agent="quiz_agent",
                    to_agent="evaluation_agent",
                    action="await_student_answer",
                    reason=f"Adaptive {target_diff} question delivered ({adaptive_rec.get('reason_code')})",
                    goal_topic_id=state.get("active_topic_id"),
                )
            else:
                q_data = validate_and_enforce_quiz_metadata(
                    {
                        "question_text": f"State the core mathematical relationship of {topic_display}.",
                        "expected_answer": formulas,
                        "speech_text": f"State the core mathematical relationship of {topic_display}.",
                        "hint": "Refer to the chapter summary.",
                        "difficulty": target_diff,
                    },
                    adaptive_rec,
                    fallback_topic_title=topic,
                )
                state["quiz_question"] = q_data
                state["final_response"] = (
                    f"### ❓ ప్రశ్న (Question)\n{q_data['question_text']}\n\n"
                    f"*సూచన (Hint):* {q_data['hint']}"
                )
                if q_data.get("selection_reason"):
                    state["final_response"] += f"\n\n*అభ్యాస స్థాయి:* {q_data['selection_reason']}"
                state["visual_content"] = state["final_response"]
                state["speech_text"] = q_data["speech_text"]
                state["structured_content"] = {
                    "title": topic_display,
                    "selection_reason": q_data.get("selection_reason"),
                    "recommended_difficulty": q_data["difficulty"],
                    "blocks": [
                        ContentBlock(
                            type="knowledge_check",
                            question=q_data["question_text"],
                            hint=q_data["hint"],
                            answer=q_data["expected_answer"],
                        ).model_dump()
                    ],
                }
                record_agent_trace(
                    state=state,
                    agent_name="quiz_agent",
                    outcome="deterministic_template",
                    handoff_reason=f"No LLM service; returned {target_diff} question for {topic_display}",
                )
        except Exception as e:
            state["error"] = f"QuizAgent error: {e}"
            q_fallback = validate_and_enforce_quiz_metadata(
                {
                    "question_text": f"State the primary formula of {topic_display}.",
                    "expected_answer": formulas,
                    "speech_text": f"State the primary formula of {topic_display}.",
                    "hint": "Recall the fundamental equation.",
                    "difficulty": target_diff,
                },
                adaptive_rec,
                fallback_topic_title=topic,
            )
            state["quiz_question"] = q_fallback
            state["final_response"] = f"### ❓ ప్రశ్న: {q_fallback['question_text']}"
            state["visual_content"] = state["final_response"]
            state["speech_text"] = q_fallback["speech_text"]
            record_agent_trace(
                state=state,
                agent_name="quiz_agent",
                outcome="error",
                error=str(e),
                handoff_reason="Exception caught during quiz generation",
            )

        return state
