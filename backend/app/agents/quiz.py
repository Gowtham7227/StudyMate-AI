import json as _json
from typing import Optional, Dict, Any, List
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
from backend.app.services.question_intelligence_service import (
    AdaptiveAssessmentPlanner,
    AssessmentBlueprintBuilder,
    QuestionQualityValidator,
)
from backend.app.services.speech_cleaner import clean_text_for_speech
from backend.app.services.token_observability import record_agent_llm_usage

class QuizQuestionSchema(BaseModel):
    question_text: str = Field(description="Clear quiz question preserving standard LaTeX math notation ($...$) where appropriate")
    expected_answer: str = Field(description="Accurate, verified answer or numerical result with LaTeX notation and units")
    speech_text: Optional[str] = Field(default=None, description="Spoken-friendly question text for Gnani Timbre voice TTS without raw LaTeX")
    hint: str = Field(description="Helpful guiding hint without giving away the exact answer")
    difficulty: str = Field(description="Difficulty level: easy, medium, or challenging")
    question_format: Optional[str] = Field(default=None, description="Pedagogical format e.g. mcq, numerical, short_answer, assertion_reasoning")
    cognitive_level: Optional[str] = Field(default=None, description="Bloom level: remember, understand, apply, analyze, evaluate, create")
    options: Optional[List[str]] = Field(default=None, description="Answer choices when question_format is mcq or multiple_select")
    data_context: Optional[str] = Field(default=None, description="Explicit table, coordinates, or figure context if diagram/graph question")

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

def _build_validated_fallback_question(
    *,
    topic_display: str,
    formulas: str,
    objectives: str,
    blueprint: Dict[str, Any],
    adaptive_rec: Dict[str, Any],
    fallback_topic_title: Optional[str],
    prior_texts: List[str],
) -> Dict[str, Any]:
    """Build an unambiguous curriculum-grounded fallback question avoiding prior duplicates."""
    target_diff = adaptive_rec["difficulty"]
    board_lbl = blueprint.get("board_name") or "curriculum"
    subj_lbl = blueprint.get("subject_name") or "subject"
    formulas_clean = formulas if (formulas and formulas != "None") else None
    parsed_objs = []
    if objectives and objectives != "None":
        try:
            loaded = _json.loads(objectives)
            if isinstance(loaded, list):
                parsed_objs = [str(x).strip() for x in loaded if str(x).strip()]
        except Exception:
            parsed_objs = [objectives.strip()]

    candidates = []
    if formulas_clean:
        candidates.append((
            f"State the standard relation or formula in {topic_display} ({board_lbl} {subj_lbl}) and describe what each variable stands for.",
            formulas_clean,
            f"Check your {topic_display} textbook formula summary carefully.",
        ))
    if parsed_objs:
        candidates.append((
            f"Explain how to achieve this {topic_display} outcome in {subj_lbl}: {parsed_objs[0]}",
            parsed_objs[0],
            f"Think step by step about the core concept in {topic_display}.",
        ))
    candidates.append((
        f"Summarize the key principle and one classroom application of {topic_display} in {subj_lbl}.",
        f"Core definition and verified principle of {topic_display}.",
        f"Review the introductory concept section of {topic_display}.",
    ))

    chosen_q, chosen_ans, chosen_hint = candidates[0]
    for q_txt, a_txt, h_txt in candidates:
        if all(q_txt.lower() != prev.lower() for prev in prior_texts):
            chosen_q, chosen_ans, chosen_hint = q_txt, a_txt, h_txt
            break

    q_out = validate_and_enforce_quiz_metadata(
        {
            "question_text": chosen_q,
            "expected_answer": chosen_ans,
            "speech_text": clean_text_for_speech(chosen_q),
            "hint": chosen_hint,
            "difficulty": target_diff,
            "question_format": "short_answer",
            "cognitive_level": blueprint.get("cognitive_level", "understand"),
            "origin_type": "deterministic_fallback",
        },
        adaptive_rec,
        fallback_topic_title=fallback_topic_title,
    )
    rep = QuestionQualityValidator.validate(q_out, blueprint=blueprint, prior_question_texts=prior_texts)
    audit = rep.to_audit_dict()
    audit["validation_status"] = "fallback"
    q_out["quality_report"] = audit
    q_out["blueprint"] = blueprint
    q_out["question_hash"] = rep.question_hash
    return q_out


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

        board_ctx = state.get("board_curriculum_context") if isinstance(state.get("board_curriculum_context"), dict) else {}
        subject_name = (board_ctx or {}).get("subject_name") or state.get("requested_subject")
        mm_eval_uncertain = bool((state.get("evaluation_result") or {}).get("ocr_uncertain"))
        assessment_plan = AdaptiveAssessmentPlanner.plan(
            user_query=state.get("user_message"),
            adaptive_recommendation=adaptive_rec,
            subject_name=subject_name,
            learning_outcome_profile=outcome_prof,
            active_misconceptions=state.get("active_misconceptions"),
            ocr_uncertain=mm_eval_uncertain,
            exam_readiness=state.get("exam_readiness"),
        )
        blueprint = AssessmentBlueprintBuilder.build_blueprint(
            board_curriculum_context=board_ctx,
            student_context=student_ctx,
            topic_id=state.get("active_topic_id"),
            topic_title=topic_display if topic else None,
            question_format=assessment_plan["question_format"],
            cognitive_level=assessment_plan["cognitive_level"],
            difficulty=target_diff,
        )
        state["assessment_blueprint"] = blueprint
        prior_texts = list(state.get("prior_question_texts") or [])
        prior_hashes = set(state.get("prior_question_hashes") or [])
        objectives = state.get("learning_objectives_json") or "None"

        # Check LLM budget BEFORE making an LLM call
        call_count = state.get("llm_call_count", 0)
        max_budget = state.get("max_llm_budget", 1)
        if call_count >= max_budget:
            # Deterministic budget-limit fallback question
            fallback_q = _build_validated_fallback_question(
                topic_display=topic_display,
                formulas=formulas,
                objectives=objectives,
                blueprint=blueprint,
                adaptive_rec=adaptive_rec,
                fallback_topic_title=topic,
                prior_texts=prior_texts,
            )
            state["question_quality_audit"] = fallback_q.get("quality_report")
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
            f"Board / Pathway: {blueprint['board_name']} ({blueprint['pathway_label']}, {blueprint['academic_year']}).\n"
            f"Subject / Chapter: {blueprint['subject_name']} -> {topic_display}.\n"
            f"Verified Formulas: {formulas}.\n"
            f"Learning Objectives: {objectives}.\n"
            f"Target Difficulty: {target_diff} (strictly match this deterministic difficulty).\n"
            f"Target Format: {assessment_plan['question_format']} | Cognitive Level: {assessment_plan['cognitive_level']}.\n"
            f"Adaptive Calibration Context: {adaptive_note}\n"
            f"Language: {lang}.\n"
            f"{transfer_instruction}"
            f"{misc_focus}"
            f"{visual_quiz_note}"
            f"{personal_ctx}\n"
            "Ensure expected_answer is unambiguous, mathematically exact, and aligned to the subject/stream. "
            "Format the question with LaTeX math ($...$) if it contains equations. "
            "Provide natural speech text for voice synthesis without raw LaTeX."
        )

        try:
            if self.llm_service:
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

                async def _invoke_once(gen_prompt: str) -> Dict[str, Any]:
                    state["llm_call_count"] = int(state.get("llm_call_count", 0) or 0) + 1
                    res = await invoke_llm_generate(
                        self.llm_service,
                        prompt=gen_prompt,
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
                    parsed_obj = getattr(res, "parsed_json", None)
                    if parsed_obj and isinstance(parsed_obj, QuizQuestionSchema):
                        parsed_d = parsed_obj.model_dump()
                    else:
                        parsed_d = None
                        if isinstance(getattr(res, "content", None), str):
                            try:
                                parsed_d = QuizQuestionSchema.model_validate_json(res.content).model_dump()
                            except Exception:
                                parsed_d = None
                        if parsed_d is None:
                            parsed_d = {
                                "question_text": getattr(res, "content", ""),
                                "expected_answer": formulas if (formulas and formulas != "None") else f"Verified syllabus concept in {topic_display}.",
                                "speech_text": clean_text_for_speech(getattr(res, "content", "")),
                                "hint": "Think about the key principles.",
                                "difficulty": target_diff,
                            }
                    if not parsed_d.get("question_format"):
                        parsed_d["question_format"] = (
                            assessment_plan.get("explicit_format")
                            or ("mcq" if parsed_d.get("options") else "short_answer")
                        )
                    if not parsed_d.get("cognitive_level"):
                        parsed_d["cognitive_level"] = assessment_plan["cognitive_level"]
                    return parsed_d

                q_data = await _invoke_once(prompt)
                q_data = validate_and_enforce_quiz_metadata(
                    q_data, adaptive_rec, fallback_topic_title=topic
                )
                q_report = QuestionQualityValidator.validate(
                    q_data,
                    blueprint=blueprint,
                    prior_question_texts=prior_texts,
                    prior_question_hashes=prior_hashes,
                    has_image_attachment=bool(state.get("image_attachment")),
                )

                origin_type = "generated_llm"
                if not q_report.passed:
                    # Bounded single regeneration if budget remains; otherwise validated fallback
                    if int(state.get("llm_call_count", 0) or 0) < max_budget:
                        regen_prompt = (
                            f"{prompt}\n\n"
                            f"CORRECTION REQUIRED: Previous candidate failed quality validation on: "
                            f"{', '.join(q_report.blocking_issues)}. "
                            "Generate a clean, non-duplicate, mathematically verified replacement."
                        )
                        q_data = validate_and_enforce_quiz_metadata(
                            await _invoke_once(regen_prompt),
                            adaptive_rec,
                            fallback_topic_title=topic,
                        )
                        q_report = QuestionQualityValidator.validate(
                            q_data,
                            blueprint=blueprint,
                            prior_question_texts=prior_texts,
                            prior_question_hashes=prior_hashes,
                            has_image_attachment=bool(state.get("image_attachment")),
                        )
                        if q_report.passed:
                            q_report.validation_status = "regenerated"

                if not q_report.passed:
                    q_data = _build_validated_fallback_question(
                        topic_display=topic_display,
                        formulas=formulas,
                        objectives=objectives,
                        blueprint=blueprint,
                        adaptive_rec=adaptive_rec,
                        fallback_topic_title=topic,
                        prior_texts=prior_texts,
                    )
                    audit_dict = dict(q_data.get("quality_report") or {})
                    audit_dict["rejected_issues"] = q_report.blocking_issues
                else:
                    audit_dict = q_report.to_audit_dict()
                    q_data["origin_type"] = origin_type
                    q_data["quality_report"] = audit_dict
                    q_data["blueprint"] = blueprint
                    q_data["question_hash"] = q_report.question_hash

                state["question_quality_audit"] = audit_dict
                q_data["assessment_focus"] = assessment_focus
                q_data["question_format"] = q_data.get("question_format") or assessment_plan["question_format"]
                q_data["cognitive_level"] = q_data.get("cognitive_level") or assessment_plan["cognitive_level"]

                state["quiz_question"] = q_data
                opts_block = ""
                if isinstance(q_data.get("options"), list) and q_data["options"]:
                    opts_block = "\n" + "\n".join(f"- {o}" for o in q_data["options"][:6]) + "\n"
                state["final_response"] = (
                    f"### ❓ ప్రశ్న (Question)\n{q_data['question_text']}\n{opts_block}\n"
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
                    "question_format": q_data["question_format"],
                    "cognitive_level": q_data["cognitive_level"],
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
                    handoff_reason=f"Generated {target_diff} question for {topic_display} ({adaptive_rec.get('reason_code')}, quality={audit_dict.get('validation_status')})",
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
                q_data = _build_validated_fallback_question(
                    topic_display=topic_display,
                    formulas=formulas,
                    objectives=objectives,
                    blueprint=blueprint,
                    adaptive_rec=adaptive_rec,
                    fallback_topic_title=topic,
                    prior_texts=prior_texts,
                )
                state["question_quality_audit"] = q_data.get("quality_report")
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
            q_fallback = _build_validated_fallback_question(
                topic_display=topic_display,
                formulas=formulas,
                objectives=objectives,
                blueprint=blueprint,
                adaptive_rec=adaptive_rec,
                fallback_topic_title=topic,
                prior_texts=prior_texts,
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
