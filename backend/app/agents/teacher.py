import asyncio
import contextlib
import logging
import os
import time
import uuid
from typing import Any, Dict, Optional

from langchain_core.runnables import RunnableConfig

from backend.app.agents.state import AgentState, record_agent_trace
from backend.app.schemas.educational_content import parse_markdown_to_blocks
from backend.app.services.llm_service import (
    LLMException,
    LLMStreamCompleted,
    LLMStreamError,
    LLMTokenDelta,
    supports_llm_streaming,
)
from backend.app.services.speech_cleaner import clean_text_for_speech
from backend.app.services.streaming_sentence_accumulator import (
    StreamingSentenceAccumulator,
    TeachingSentenceReadyEvent,
    TeachingStreamDeltaEvent,
    TeachingStreamErrorEvent,
)
from backend.app.services.token_observability import record_agent_llm_usage

logger = logging.getLogger("uvicorn.error")

TEACHER_SYSTEM_INSTRUCTION = """
You are an expert, encouraging AI Teacher for Indian school (Classes 1-10) and Intermediate (MPC & BiPC) students.

Pedagogical Architecture & Guidelines:
1. Structured Teaching Methodology:
   - When explaining a concept, follow this pedagogical sequence where appropriate:
     a. Learning Objective: State what the student will learn.
     b. Simple Intuitive Introduction: Daily-life hook or analogy.
     c. Core Concept Explanation: Clear, unambiguous scientific explanation.
     d. Formula or Equation: Present using standard LaTeX notation ($$...$$ for display equations, $...$ for inline math).
     e. Notation & Unit Breakdown: Explain each variable, symbol, and SI unit (e.g. $m$: mass in kg).
     f. Step-by-Step Worked Example: Show given data, substitution of values, calculation steps, and final answer with units.
     g. Real-Life Application: Where this concept is used in real life or technology.
     h. Common Misconceptions: Point out mistakes students frequently make and how to avoid them.
     i. Short Recap & Knowledge Check: A brief summary and quick check question.
   - Adapt this sequence to the student's question; do not force every section into short answers.

2. Mathematical & Scientific Equation Standards:
   - NEVER spell out formulas into words like 'F equals m a' in written text.
   - ALWAYS preserve exact LaTeX formatting ($$F = m \\cdot a$$, $$E = mc^2$$, $$\\text{H}_2 + \\text{O}_2 \\rightarrow \\text{H}_2\\text{O}$$).
   - Use proper LaTeX syntax: fractions ($$\\frac{a}{b}$$), square roots ($$\\sqrt{x}$$), superscripts ($$x^2$$), subscripts ($$x_1$$), Greek symbols ($$\\alpha, \\theta, \\lambda, \\pi$$), reaction arrows ($$\\rightarrow$$).
   - For multi-step math/physics problems, show each calculation step on a new line and explain why each step is taken.

3. Student-Level Adaptation:
   - School Classes 1-5: Simple, encouraging words, tangible real-life analogies, foundational arithmetic.
   - School Classes 6-10: State Board & CBSE syllabus rigor, formal definitions, unit analysis, balanced equations.
   - Intermediate 1st & 2nd Year MPC: Advanced physics, vectors, calculus, rigorous derivations, coordinate geometry.
   - Intermediate 1st & 2nd Year BiPC: Biological systems, scientific nomenclature, biochemical pathways, reaction mechanisms.

4. Bilingual Adaptation (Telugu / English / Tanglish):
   - Support natural bilingual code-switching.
   - Introduce technical terms in English and explain the intuition in Telugu/Tanglish.
   - Keep terminology consistent with state and national textbooks.
"""

class TeachingAgent:
    """
    Teaching Agent:
    - Provides curriculum-aligned conceptual explanations with LaTeX formulas.
    - Generates structured educational blocks and separated natural speech for TTS.
    - Delivers targeted remediation when misconceptions are diagnosed.
    - Strictly enforces LLM call budget before dispatching prompts.
    """

    def __init__(self, llm_service: Optional[object] = None):
        self.llm_service = llm_service

    async def _execute_streaming(
        self,
        state: AgentState,
        prompt: str,
        teacher_timeout: float,
        eval_fb: str,
        eval_speech: str,
        stream_sink: Any,
    ) -> str:
        """
        Consume LLM token stream incrementally, forward raw deltas and completed
        speech segments to `stream_sink`, and return the full raw Markdown string.
        Guarantees deterministic generator cleanup and honest stream usage recording
        on completion, mid-stream error, or cancellation.
        """
        sentence_index = 0
        if eval_speech:
            await stream_sink.on_sentence_ready(
                TeachingSentenceReadyEvent(
                    speech_text=eval_speech,
                    raw_text=eval_fb,
                    sentence_index=sentence_index,
                    is_eval_prefix=True,
                    is_final=False,
                )
            )
            sentence_index += 1

        accumulator = StreamingSentenceAccumulator()
        completed_event: Optional[LLMStreamCompleted] = None
        stream_error_event: Optional[LLMStreamError] = None
        call_id = uuid.uuid4().hex[:12]
        stream_t0 = time.perf_counter()
        last_model: Optional[str] = None
        last_usage: Any = None
        interrupted = False

        raw_stream = self.llm_service.stream_generate(
            prompt=prompt,
            system_instruction=TEACHER_SYSTEM_INSTRUCTION,
            temperature=0.4,
            timeout=teacher_timeout,
        )
        try:
            async with contextlib.aclosing(raw_stream) as llm_stream:
                async for event in llm_stream:
                    if isinstance(event, LLMTokenDelta):
                        if not last_model and isinstance(getattr(event, "model", None), str) and event.model:
                            last_model = event.model
                        await stream_sink.on_text_delta(
                            TeachingStreamDeltaEvent(
                                delta_text=event.delta_text,
                                sequence_index=event.sequence_index,
                            )
                        )
                        for spoken_seg, raw_seg in accumulator.add_delta_with_raw(event.delta_text):
                            await stream_sink.on_sentence_ready(
                                TeachingSentenceReadyEvent(
                                    speech_text=spoken_seg,
                                    raw_text=raw_seg,
                                    sentence_index=sentence_index,
                                    is_eval_prefix=False,
                                    is_final=False,
                                )
                            )
                            sentence_index += 1
                    elif isinstance(event, LLMStreamCompleted):
                        completed_event = event
                        if isinstance(getattr(event, "model", None), str) and event.model:
                            last_model = event.model
                        last_usage = getattr(event, "usage", None)
                    elif isinstance(event, LLMStreamError):
                        stream_error_event = event
                        interrupted = True
                        if isinstance(getattr(event, "model", None), str) and event.model:
                            last_model = event.model
                        if getattr(event, "usage", None) is not None:
                            last_usage = event.usage
                        break
        except asyncio.CancelledError:
            interrupted = True
            raise
        except Exception:
            interrupted = True
            raise
        finally:
            measured_latency = (
                completed_event.latency_ms
                if (completed_event is not None and completed_event.latency_ms > 0)
                else (
                    stream_error_event.latency_ms
                    if (stream_error_event is not None and getattr(stream_error_event, "latency_ms", 0.0) > 0)
                    else round((time.perf_counter() - stream_t0) * 1000.0, 2)
                )
            )
            usage_entry = record_agent_llm_usage(
                state,
                agent_name="teaching_agent",
                model=last_model,
                usage=last_usage,
                latency_ms=measured_latency,
                streamed=True,
                interrupted=interrupted or (completed_event is None),
                call_id=call_id,
            )
            on_usage_fn = getattr(stream_sink, "on_llm_usage", None)
            if callable(on_usage_fn) and usage_entry:
                on_usage_fn(usage_entry)

        if stream_error_event is not None:
            on_error_fn = getattr(stream_sink, "on_stream_error", None)
            if callable(on_error_fn):
                await on_error_fn(
                    TeachingStreamErrorEvent(
                        error_code=stream_error_event.error_code,
                        message=stream_error_event.message,
                        partial_text_len=stream_error_event.partial_text_len,
                    )
                )
            raise LLMException(stream_error_event.message)

        if completed_event is None:
            err_msg = "LLM stream terminated without completion event."
            on_error_fn = getattr(stream_sink, "on_stream_error", None)
            if callable(on_error_fn):
                await on_error_fn(
                    TeachingStreamErrorEvent(
                        error_code="LLM_INCOMPLETE_STREAM",
                        message=err_msg,
                        partial_text_len=len(accumulator.raw_text),
                    )
                )
            raise LLMException(err_msg)

        tail_pairs = accumulator.flush_with_raw()
        for idx, (spoken_seg, raw_seg) in enumerate(tail_pairs):
            await stream_sink.on_sentence_ready(
                TeachingSentenceReadyEvent(
                    speech_text=spoken_seg,
                    raw_text=raw_seg,
                    sentence_index=sentence_index,
                    is_eval_prefix=False,
                    is_final=(idx == len(tail_pairs) - 1),
                )
            )
            sentence_index += 1

        return accumulator.raw_text or completed_event.full_text

    async def execute(
        self,
        state: AgentState,
        config: Optional[RunnableConfig] = None,
    ) -> AgentState:
        hops = state.get("hop_count", 0) + 1
        state["hop_count"] = hops
        state["current_agent"] = "teaching_agent"

        student_ctx = state.get("student_context") or {}
        tier = student_ctx.get("education_level", "school")
        grade = student_ctx.get("grade_or_year", 10)
        stream = student_ctx.get("group_stream", "")
        lang = student_ctx.get("preferred_language", "te-IN")

        eval_result = state.get("evaluation_result")
        topic = state.get("active_topic_name", "Academic Topic")
        formulas = state.get("verified_formulas_json", "None")

        # Determine teaching method & understanding signal
        if eval_result and not eval_result.get("is_correct", True):
            teaching_method = "remedial"
            understanding_signal = "confused"
        elif (state.get("performance_analysis") or {}).get("needs_remediation"):
            teaching_method = "prerequisite_review"
            understanding_signal = "needs_practice"
        else:
            teaching_method = "standard"
            understanding_signal = "untested"

        state["teaching_method"] = teaching_method
        state["student_understanding_signal"] = understanding_signal
        state["explanation_language"] = lang

        # Check LLM budget BEFORE making an LLM call
        call_count = state.get("llm_call_count", 0)
        max_budget = state.get("max_llm_budget", 1)
        if call_count >= max_budget:
            # Deterministic budget-limit fallback with LaTeX formatting
            fallback_md = (
                f"### 📚 పాఠ్యాంశం విషయం (Topic): {topic}\n\n"
                f"**కీలక సూత్రం / ఫార్ములా (Key Formula):**\n"
                f"$${formulas}$$\n\n"
                "దయచేసి ఈ సూత్రాన్ని గుర్తుంచుకుని ప్రాక్టీస్ చేయండి. "
                "సిలబస్ పుస్తకంలోని సంబంధిత సమస్యలను సాధించండి."
            )
            blocks = parse_markdown_to_blocks(fallback_md)
            state["final_response"] = fallback_md
            state["visual_content"] = fallback_md
            state["explanation"] = fallback_md
            state["structured_content"] = {
                "title": topic,
                "blocks": [b.model_dump() for b in blocks],
            }
            state["speech_text"] = clean_text_for_speech(fallback_md)
            record_agent_trace(
                state=state,
                agent_name="teaching_agent",
                outcome="budget_exhausted_fallback",
                handoff_reason="Budget limit reached; returned deterministic curriculum summary",
            )
            return state

        # Check if in remediation mode
        prefs = state.get("student_preferences") or state.get("learning_preferences") or {}
        depth = prefs.get("explanation_depth", "standard")
        style = prefs.get("learning_style", "concept_first")
        active_miscs = state.get("active_misconceptions") or []
        misc_context = ""
        if active_miscs:
            misc_bullets = "\n".join([f"  * {m.get('description', m.get('title', ''))}" for m in active_miscs[:3]])
            misc_context = f"\nKnown Student Misconceptions on this Topic (proactively address and clarify):\n{misc_bullets}\n"

        pref_context = f"\nLearner Preferences:\n- Explanation Depth: {depth}\n- Learning Style: {style}\n"

        if eval_result and not eval_result.get("is_correct", True):
            prompt = (
                f"Provide targeted remediation for a {tier} grade {grade} student ({stream}).\n"
                f"Active Topic: {topic}.\n"
                f"Verified Syllabus Formulas: {formulas}.\n"
                f"Question Asked: {state.get('quiz_question', {}).get('question_text', '')}.\n"
                f"Student Answered: {state.get('student_answer', '')}.\n"
                f"Diagnosed Misconception: {eval_result.get('misconception', 'Incorrect calculation')}.\n"
                f"{pref_context}\n"
                f"Guidelines:\n"
                f"1. Explain the misconception kindly in {lang}.\n"
                f"2. Present the correct formula in LaTeX ($$...$$).\n"
                f"3. Provide a step-by-step mathematical/conceptual solution with numerical substitution and units.\n"
                f"4. Give a quick tip to avoid this error in exams."
            )
        else:
            prompt = (
                f"Teach the concept clearly for a {tier} grade {grade} student ({stream}).\n"
                f"Active Topic: {topic}.\n"
                f"Verified Syllabus Formulas: {formulas}.\n"
                f"Student Query: {state.get('user_message', 'Explain this topic')}.\n"
                f"Preferred Language: {lang}.\n"
                f"{misc_context}"
                f"{pref_context}\n"
                f"Structure your response with clear headings, intuition, display LaTeX equations ($$...$$), "
                f"notation breakdown with units, a step-by-step worked example, and a knowledge-check question."
            )

        try:
            if self.llm_service:
                state["llm_call_count"] = call_count + 1
                teacher_timeout = float(os.getenv("TEACHER_LLM_TIMEOUT_SECONDS", "45.0"))
                configurable = (config or {}).get("configurable") or {}
                stream_sink = (
                    configurable.get("stream_sink")
                    if isinstance(configurable, dict)
                    else None
                )
                use_streaming = (
                    stream_sink is not None
                    and supports_llm_streaming(self.llm_service)
                )

                eval_fb = state.get("final_response", "") if eval_result else ""
                if use_streaming:
                    raw_eval_speech = (
                        eval_result.get("speech_text")
                        if isinstance(eval_result, dict)
                        else None
                    )
                    eval_speech = (
                        (raw_eval_speech or "").strip()
                        or (clean_text_for_speech(eval_fb) if eval_fb else "")
                    )
                    remediation_text = await self._execute_streaming(
                        state=state,
                        prompt=prompt,
                        teacher_timeout=teacher_timeout,
                        eval_fb=eval_fb,
                        eval_speech=eval_speech,
                        stream_sink=stream_sink,
                    )
                else:
                    res = await self.llm_service.generate(
                        prompt=prompt,
                        system_instruction=TEACHER_SYSTEM_INSTRUCTION,
                        temperature=0.4,
                        timeout=teacher_timeout,
                    )
                    record_agent_llm_usage(
                        state,
                        agent_name="teaching_agent",
                        model=getattr(res, "model", None),
                        usage=getattr(res, "usage", None),
                        latency_ms=getattr(res, "latency_ms", None),
                        streamed=False,
                    )
                    remediation_text = res.content

                if eval_result:
                    combined_text = f"{eval_fb}\n\n### 🧑‍🏫 ఉపాధ్యాయుడి వివరణ (Teacher's Explanation)\n{remediation_text}".strip()
                    state["final_response"] = combined_text
                    state["visual_content"] = combined_text
                else:
                    state["final_response"] = remediation_text
                    state["visual_content"] = remediation_text

                state["explanation"] = remediation_text
                blocks = parse_markdown_to_blocks(state["final_response"])
                state["structured_content"] = {
                    "title": topic,
                    "blocks": [b.model_dump() for b in blocks],
                }
                state["speech_text"] = clean_text_for_speech(remediation_text)
                record_agent_trace(
                    state=state,
                    agent_name="teaching_agent",
                    outcome="explanation_generated",
                    handoff_reason=f"Generated {teaching_method} lesson in {lang}",
                )
            else:
                fallback_md = (
                    f"### 📚 {topic}\n\n"
                    f"**కీలక సూత్రం (Key Formula):**\n"
                    f"$${formulas}$$\n\n"
                    "1. మొదటి దశ: ఇచ్చిన విలువలను గుర్తించండి.\n"
                    "2. రెండవ దశ: సూత్రంలో విలువలను ప్రతిక్షేపించి సాధించండి."
                )
                blocks = parse_markdown_to_blocks(fallback_md)
                state["final_response"] = fallback_md
                state["visual_content"] = fallback_md
                state["explanation"] = fallback_md
                state["structured_content"] = {
                    "title": topic,
                    "blocks": [b.model_dump() for b in blocks],
                }
                state["speech_text"] = clean_text_for_speech(fallback_md)
                record_agent_trace(
                    state=state,
                    agent_name="teaching_agent",
                    outcome="deterministic_template",
                    handoff_reason=f"No LLM service; returned curriculum formula template ({teaching_method})",
                )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error("TeachingAgent generation failed: %s", e, exc_info=True)
            state["error"] = f"TeachingAgent error: {e}"
            err_msg = (
                "క్షమించండి! ప్రస్తుతం పాఠ్యాంశాన్ని వివరించడంలో సాంకేతిక అంతరాయం ఏర్పడింది. "
                "దయచేసి కొద్దిసేపటి తర్వాత మళ్లీ అడగండి."
            )
            state["final_response"] = err_msg
            state["visual_content"] = err_msg
            state["speech_text"] = err_msg
            record_agent_trace(
                state=state,
                agent_name="teaching_agent",
                outcome="error",
                error=str(e),
                handoff_reason="Exception caught during teaching execution",
            )

        return state
