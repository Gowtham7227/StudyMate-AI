"""
Phase S Deterministic Journey Orchestration Test Framework.

Provides reusable, offline, deterministic helpers for simulating complete
end-to-end student learning journeys across:
- Registration / auth & CSRF handling
- Multi-board curriculum onboarding (`PUT /api/v1/curriculum/profile`)
- Multi-turn text, multimodal image, and voice WebSocket sessions
- Timed mock exams & autonomous exam preparation
- Phase J learning outcome measurement (asserting anti-cheat invariants)
- Mocked LLM, STT, and TTS providers (zero paid API calls)
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
import uuid

from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.agents.evaluation import EvaluationResultSchema
from backend.app.agents.quiz import QuizQuestionSchema
from backend.app.api.security import create_access_token, generate_csrf_token, get_db
from backend.app.db.migrations import run_migrations
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.curriculum import Topic
from backend.app.db.models.learner_memory import LearnerPreference, StudentMisconception
from backend.app.db.models.learning_runtime import LearningTask
from backend.app.db.models.personal_memory import StudentLearningMemory
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.question_intelligence import (
    AssessmentBlueprint,
    QuestionProvenanceRecord,
)
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.models.study_plan import StudyMilestone, StudyPlan
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.main import app
from backend.app.services.curriculum_intelligence_service import (
    sync_official_curriculum_registry,
)
from backend.app.services.learning_outcome_service import LearningOutcomeService
from backend.app.services.llm_service import LLMResponse, TokenUsage
from backend.app.services.voice_contracts import (
    AudioChunkReady,
    AudioChunkStarted,
    AudioStreamCompleted,
    BaseSTTAdapter,
    BaseTTSAdapter,
    STTCapabilities,
    STTCompleted,
    SynthesisResponse,
    TTSCapabilities,
    TranscriptFinal,
    TranscriptionResponse,
)

# Valid 1x1 transparent PNG bytes for multimodal upload tests
TINY_PNG_BYTES: bytes = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
TINY_PNG_B64: str = base64.b64encode(TINY_PNG_BYTES).decode("ascii")


class DeterministicJourneyLLM:
    """
    Deterministic multi-agent mock LLM responding cleanly to all structured Pydantic
    schemas across TeachingAgent, QuizAgent, EvaluationAgent, StudyPlanner, and StudentMentor.
    Tracks call history and adapts output based on teaching strategy / question index so
    journeys never produce identical repeated questions or explanations.
    """

    supports_multimodal = True

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self._quiz_seq: int = 0
        self.force_ocr_uncertain: bool = False
        self.fail_next_call: bool = False

    async def generate(self, prompt: str = "", **kwargs) -> LLMResponse:
        if self.fail_next_call:
            self.fail_next_call = False
            raise RuntimeError("Simulated transient LLM provider error")

        schema = kwargs.get("json_schema")
        sys_inst = str(kwargs.get("system_instruction") or "")
        self.calls.append(
            {
                "schema": getattr(schema, "__name__", None),
                "has_image": bool(kwargs.get("image_bytes")),
                "prompt_head": prompt[:120],
            }
        )
        usage = TokenUsage(input_tokens=45, output_tokens=30, total_tokens=75)

        if schema is QuizQuestionSchema:
            self._quiz_seq += 1
            n = self._quiz_seq
            p_low = prompt.lower()
            if "physical science" in p_low or "laws of motion" in p_low or "force" in p_low:
                a_val = 2 * n
                f_val = a_val * 5
                q_obj = QuizQuestionSchema(
                    question_text=f"Question #{n}: If a body of mass $5\\text{{ kg}}$ accelerates at ${a_val}\\text{{ m/s}}^2$, calculate the applied net force.",
                    expected_answer=f"{f_val} N",
                    speech_text=f"Question {n}: If a 5 kilogram body accelerates at {a_val} meters per second squared, calculate the net force.",
                    hint="Use Newton's Second Law F = m * a.",
                    difficulty="easy" if "easy" in p_low else ("challenging" if "challenging" in p_low else "medium"),
                    question_format="numerical",
                    cognitive_level="apply",
                )
            elif "botany" in p_low or "photosynthesis" in p_low:
                q_obj = QuizQuestionSchema(
                    question_text=f"Question #{n}: In C3 and C4 photosynthesis, why do bundle-sheath chloroplasts minimize photorespiration?",
                    expected_answer="High CO2 concentration around RuBisCO in bundle sheath cells suppresses oxygenase activity.",
                    speech_text=f"Question {n}: Explain why bundle sheath chloroplasts reduce photorespiration.",
                    hint="Think about Kranz anatomy and RuBisCO carboxylation.",
                    difficulty="medium",
                    question_format="application_scenario",
                    cognitive_level="analyze",
                )
            elif "challenging" in p_low or "application" in p_low or "unfamiliar" in p_low:
                c_val = 6 + n * 0
                q_obj = QuizQuestionSchema(
                    question_text=f"Application Problem #{n}: A rectangular garden has perimeter 22 m and area {28 + n} m^2? Using quadratic modeling $x^2 - 5x + 6 = 0$, determine its characteristic dimensions.",
                    expected_answer="2, 3",
                    speech_text=f"Application problem {n}: Solve the quadratic relationship x squared minus 5x plus 6 equals zero for its characteristic roots.",
                    hint="Factorise the quadratic into (x - r1)(x - r2) = 0.",
                    difficulty="challenging",
                    question_format="application_scenario",
                    cognitive_level="evaluate",
                )
            else:
                q_obj = QuizQuestionSchema(
                    question_text=f"Question #{n}: Solve the quadratic equation $x^2 - 5x + 6 = 0$ (Set {n}).",
                    expected_answer="2, 3",
                    speech_text=f"Question {n}: Find the roots of x squared minus five x plus six equals zero.",
                    hint="Split the middle term -5x into -2x and -3x.",
                    difficulty="easy" if "easy" in p_low else ("challenging" if "challenging" in p_low else "medium"),
                    question_format="short_answer",
                    cognitive_level="apply",
                )
            return LLMResponse(
                content=q_obj.question_text,
                parsed_json=q_obj,
                model="gemini-2.5-flash",
                usage=usage,
                latency_ms=8,
            )

        if schema is EvaluationResultSchema:
            p_low = prompt.lower()
            is_img = bool(kwargs.get("image_bytes"))
            if is_img and (self.force_ocr_uncertain or "unclear" in p_low or "blurry" in p_low):
                ev_obj = EvaluationResultSchema(
                    is_correct=False,
                    score=0.0,
                    misconception=None,
                    step_by_step_solution=None,
                    feedback="The uploaded handwriting image appears slightly blurry, so I will not mark this wrong. Please upload a clearer photo or type your answer.",
                    speech_text="Your photo was slightly blurry, so I did not deduct any score. Please type or share a clear image.",
                    ocr_uncertain=True,
                    handwriting_legibility="unreadable",
                    visual_evidence_confident=False,
                    diagnosis_category="uncertain_visual_evidence",
                )
            elif "wrong_sign" in p_low or "-2, -3" in p_low or "10 n" in p_low and "question #2" in p_low:
                ev_obj = EvaluationResultSchema(
                    is_correct=False,
                    score=0.4,
                    misconception="Sign reversal when reading factored roots (x - a)(x - b) = 0",
                    step_by_step_solution="$$x^2 - 5x + 6 = (x - 2)(x - 3) = 0 \\implies x = 2, 3$$",
                    feedback="1. Good factoring setup. 2. Sign error at final roots (-2, -3 instead of +2, +3). 3. Setting x-2=0 gives x=+2. 4. Flip the sign when transposing. 5. If (x-4)(x-1)=0, what are the roots?",
                    speech_text="Good start! Remember to flip the sign when solving x minus 2 equals zero.",
                    diagnosis_category="conceptual_misunderstanding",
                    what_was_correct="Identified root factors with magnitude 2 and 3.",
                    where_mistake_occurred="Sign extraction from factored form.",
                    why_it_was_incorrect="Setting (x - r) = 0 gives x = +r, not -r.",
                    how_to_correct="Transpose constant terms across the equals sign cleanly.",
                    follow_up_question="If (x - 4)(x - 1) = 0, what are the positive roots?",
                )
            elif "2, 3" in p_low or "kranz" in p_low or "rubisco" in p_low or "co2" in p_low or "10 n" in p_low or "20 n" in p_low or "x=2" in p_low or "x = 2, 3" in p_low or "f = ma" in p_low or "correct" in p_low:
                ev_obj = EvaluationResultSchema(
                    is_correct=True,
                    score=1.0,
                    misconception=None,
                    step_by_step_solution="$$x = 2, 3$$",
                    feedback="Excellent! Your solution and reasoning match the verified syllabus principle.",
                    speech_text="Excellent work! Your answer and reasoning are completely right.",
                    diagnosis_category="correct_complete",
                    what_was_correct="Accurate mathematical reasoning and final result.",
                )
            else:
                ev_obj = EvaluationResultSchema(
                    is_correct=False,
                    score=0.2,
                    misconception="Incomplete formula substitution",
                    step_by_step_solution="Apply the verified chapter formula carefully step by step.",
                    feedback="Let us review the core concept and work through a fresh example step by step.",
                    speech_text="Let us review the concept together and try another step.",
                    diagnosis_category="conceptual_misunderstanding",
                )
            return LLMResponse(
                content=ev_obj.feedback,
                parsed_json=ev_obj,
                model="gemini-2.5-flash",
                usage=usage,
                latency_ms=9,
            )

        if "study plan" in sys_inst.lower() or "timetable" in prompt.lower() or "exam prep" in prompt.lower() or "study planner" in sys_inst.lower():
            plan_txt = (
                "### Focused Study & Exam Preparation Schedule\n"
                "- **Priority 1:** Weak & Misconception Concepts (25 min daily)\n"
                "- **Priority 2:** Spaced Application Practice & Timed Mock Checks (20 min)\n"
                "*Readiness reflects evaluated evidence cleanly without promising any examination score.*"
            )
            return LLMResponse(
                content=plan_txt,
                parsed_json=None,
                model="gemini-2.5-flash",
                usage=usage,
                latency_ms=7,
            )

        if "mentor" in sys_inst.lower() or "encouragement" in prompt.lower():
            mentor_txt = (
                "You are building steady momentum! Focus on explaining each step clearly "
                "before checking your final answer."
            )
            return LLMResponse(
                content=mentor_txt,
                parsed_json=None,
                model="gemini-2.5-flash",
                usage=usage,
                latency_ms=6,
            )

        strat = "worked_example"
        if "socratic" in sys_inst.lower() or "socratic" in prompt.lower():
            strat = "socratic_micro_check"
        elif "visual" in prompt.lower() or "diagram" in prompt.lower():
            strat = "visual_step_breakdown"
        exp_text = (
            f"[{strat}] Step-by-step syllabus explanation aligned to your selected board. "
            "Notice each factor $(x - r)$ gives root $x = +r$. Let us verify with a check question!"
        )
        return LLMResponse(
            content=exp_text,
            parsed_json=None,
            model="gemini-2.5-flash",
            usage=usage,
            latency_ms=8,
        )


class MockJourneySTTAdapter(BaseSTTAdapter):
    """Deterministic STT adapter supporting streamed transcripts in EN/TE/Tanglish."""

    def __init__(self, transcripts: List[str]) -> None:
        self._transcripts = list(transcripts)
        self._idx = 0

    @property
    def provider_name(self) -> str:
        return "mock_stt"

    @property
    def capabilities(self) -> STTCapabilities:
        return STTCapabilities(
            provider_name="mock_stt",
            supported_languages=["en-IN", "te-IN"],
            supports_streaming=True,
        )

    async def transcribe(self, audio_data, lang_hints=None, **kwargs) -> TranscriptionResponse:
        txt = self._transcripts[min(self._idx, len(self._transcripts) - 1)]
        self._idx += 1
        return TranscriptionResponse(transcript=txt, language="te-IN", provider="mock_stt")

    async def stream_transcribe(
        self,
        audio_stream: AsyncIterator[bytes],
        language_code="indic-auto",
        language_candidates=None,
        sample_rate=16000,
        session_id=None,
        turn_id=None,
        **kwargs,
    ):
        async for _chunk in audio_stream:
            pass
        txt = self._transcripts[min(self._idx, len(self._transcripts) - 1)]
        self._idx += 1
        yield TranscriptFinal(session_id=session_id or "", turn_id=turn_id or "", text=txt)
        yield STTCompleted(session_id=session_id or "", turn_id=turn_id or "", final_text=txt)


class MockJourneyTTSAdapter(BaseTTSAdapter):
    """Deterministic TTS adapter synthesizing safe dummy WAV/PCM bytes cleanly."""

    def __init__(self) -> None:
        self.synthesized_texts: List[str] = []

    @property
    def provider_name(self) -> str:
        return "mock_tts"

    @property
    def capabilities(self) -> TTSCapabilities:
        return TTSCapabilities(
            provider_name="mock_tts",
            supported_languages=["en-IN", "te-IN"],
            supported_voices=["default"],
            supports_streaming=True,
        )

    async def synthesize(self, text: str, voice=None, language=None, **kwargs) -> SynthesisResponse:
        self.synthesized_texts.append(text)
        return SynthesisResponse(audio_bytes=b"RIFF\x24\x00\x00\x00WAVEfmt ", format="wav", provider="mock_tts")

    async def stream_synthesize(
        self,
        text_stream,
        voice=None,
        language=None,
        session_id=None,
        turn_id=None,
        **kwargs,
    ):
        collected = []
        if isinstance(text_stream, str):
            collected.append(text_stream)
        else:
            async for seg in text_stream:
                if seg:
                    collected.append(str(seg))
        self.synthesized_texts.append(" ".join(collected))
        gen_id = int(kwargs.get("turn_gen_id") or 1)
        yield AudioChunkStarted(session_id=session_id or "", turn_id=turn_id or "", turn_gen_id=gen_id, chunk_index=0)
        yield AudioChunkReady(
            session_id=session_id or "",
            turn_id=turn_id or "",
            turn_gen_id=gen_id,
            chunk_index=0,
            audio_bytes=b"\x01\x02" * 64,
            is_first_chunk=True,
            is_final_chunk=True,
        )
        yield AudioStreamCompleted(session_id=session_id or "", turn_id=turn_id or "", turn_gen_id=gen_id, total_chunks=1)


@dataclass
class JourneyStudentHandle:
    student_id: str
    nickname: str
    token: str
    csrf_token: str
    cookie_csrf: str

    @property
    def headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "X-CSRF-Token": self.csrf_token,
            "Cookie": f"csrf_token={self.cookie_csrf}",
        }


@dataclass
class JourneyContext:
    engine: Any
    session_maker: async_sessionmaker[AsyncSession]
    client: AsyncClient
    llm: DeterministicJourneyLLM

    async def register_student(
        self,
        *,
        nickname: str = "Karthik",
        education_level: str = "school",
        grade_or_year: int = 10,
        group_stream: Optional[str] = None,
        preferred_language: str = "en-IN",
    ) -> JourneyStudentHandle:
        resp = await self.client.post(
            "/api/v1/auth/register",
            json={
                "nickname": nickname,
                "education_level": education_level,
                "grade_or_year": grade_or_year,
                "group_stream": group_stream,
                "preferred_language": preferred_language,
                "parent_acknowledged": True,
            },
        )
        assert resp.status_code in (200, 201), f"Registration failed: {resp.text}"
        data = resp.json()
        cookie_csrf = resp.cookies.get("csrf_token") or ""
        header_csrf = data.get("csrf_token") or cookie_csrf
        # Keep client cookie jar clean so concurrent/multiple students rely strictly on per-student headers
        self.client.cookies.clear()
        return JourneyStudentHandle(
            student_id=data["student_id"],
            nickname=nickname,
            token=data["access_token"],
            csrf_token=header_csrf,
            cookie_csrf=cookie_csrf or header_csrf,
        )

    async def select_curriculum(
        self,
        stu: JourneyStudentHandle,
        *,
        board_code: str,
        class_or_year: int,
        subjects: List[str],
        stream_code: Optional[str] = None,
        medium: str = "en-IN",
        confirm_change: bool = True,
    ) -> Dict[str, Any]:
        resp = await self.client.put(
            "/api/v1/curriculum/profile",
            headers=stu.headers,
            json={
                "board_code": board_code,
                "class_or_year": class_or_year,
                "stream_code": stream_code,
                "subjects": subjects,
                "medium": medium,
                "confirm_change": confirm_change,
            },
        )
        assert resp.status_code == 200, f"Curriculum update failed: {resp.text}"
        return resp.json()

    async def turn(
        self,
        stu: JourneyStudentHandle,
        *,
        message: str,
        session_id: Optional[str] = None,
        active_topic_id: Optional[str] = None,
        image_base64: Optional[str] = None,
        image_mime_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"user_message": message}
        if session_id:
            payload["session_id"] = session_id
        if active_topic_id:
            payload["active_topic_id"] = active_topic_id
        if image_base64 and image_mime_type:
            payload["image_base64"] = image_base64
            payload["image_mime_type"] = image_mime_type
        resp = await self.client.post("/api/v1/tutor/turn", headers=stu.headers, json=payload)
        assert resp.status_code == 200, f"Tutor turn failed ({resp.status_code}): {resp.text}"
        return resp.json()

    async def get_outcome_report(
        self,
        stu: JourneyStudentHandle,
        *,
        topic_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        async with self.session_maker() as s:
            return await LearningOutcomeService.build_student_outcome_report(
                s,
                student_id=stu.student_id,
                topic_id=topic_id,
            )

    async def seed_spaced_evaluations(
        self,
        stu: JourneyStudentHandle,
        *,
        topic_id: str,
        scores_hours_ago: List[Tuple[float, bool, float]],
    ) -> None:
        """Seed historical Quiz/Answer/Evaluation rows spaced across time for retention/mastery journeys."""
        now = datetime.now(timezone.utc)
        async with self.session_maker() as s:
            for idx, (hours_ago, is_corr, score_val) in enumerate(scores_hours_ago):
                ts = now - timedelta(hours=hours_ago)
                qz_id = f"qz_hist_{uuid.uuid4().hex[:10]}"
                qq_id = f"qq_hist_{uuid.uuid4().hex[:10]}"
                ans_id = f"ans_hist_{uuid.uuid4().hex[:10]}"
                ev_id = f"ev_hist_{uuid.uuid4().hex[:10]}"
                s.add(Quiz(id=qz_id, student_id=stu.student_id, topic_id=topic_id, difficulty="medium", score_percentage=score_val * 100.0, status="completed", created_at=ts))
                s.add(QuizQuestion(id=qq_id, quiz_id=qz_id, student_id=stu.student_id, question_text=f"Historical Probe #{idx+1} for {topic_id}", expected_answer="2, 3", hint="Solve", difficulty="medium"))
                s.add(StudentAnswer(id=ans_id, quiz_id=qz_id, question_id=qq_id, student_id=stu.student_id, transcript="2, 3" if is_corr else "wrong", submitted_at=ts))
                s.add(EvaluationResult(id=ev_id, answer_id=ans_id, student_id=stu.student_id, is_correct=1 if is_corr else 0, score=score_val, feedback_text="Evaluated", evaluated_at=ts))
            await s.commit()
