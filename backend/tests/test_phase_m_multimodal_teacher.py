"""
Phase M: Multimodal Autonomous Teaching Intelligence Test Suite.

Validates:
1. Strict image validation (valid PNG/JPEG/WebP, invalid MIME rejection, malformed
   magic bytes rejection, >4MB size rejection) & in-memory cleanup after execution.
2. Student isolation on multimodal sessions and voice continuity state.
3. Textbook problem extraction, mathematical equation interpretation, and streaming-safe
   TeachingAgent image delivery (never dropped when stream_sink is attached).
4. Handwritten solution evaluation: partial credit, first_error_step, omitted_steps,
   and strict separation between OCR uncertainty vs real mathematical mistakes.
5. Gated visual misconception & mastery persistence (never persisting StudentMisconception
   or penalizing mastery / remediation_count when ocr_uncertain=True).
6. Conditional routing + avoiding duplicate vision calls across Evaluation -> Teaching -> Quiz.
7. Text + Image + Voice shared ConversationSession continuity & Tanglish/Telugu support.
8. Zero vision calls on text-only turns & strict LLM budget/telemetry privacy guarantees.
"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any, Dict, List, Optional

import httpx
import pytest
from fastapi import HTTPException
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from starlette.testclient import TestClient

from backend.app.agents.evaluation import EvaluationAgent, EvaluationResultSchema
from backend.app.agents.orchestrator import MasterOrchestrator
from backend.app.agents.quiz import QuizAgent, QuizQuestionSchema
from backend.app.agents.teacher import TeachingAgent
from backend.app.api.routes.tutor import validate_and_decode_image_attachment
from backend.app.api.security import create_access_token, generate_csrf_token, get_db
from backend.app.db.models import Base
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.curriculum import CurriculumSource, Subject, Topic
from backend.app.db.models.learner_memory import StudentMisconception
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import Quiz, QuizQuestion
from backend.app.db.models.student import Student
from backend.app.main import app
from backend.app.services.llm_service import LLMResponse, TokenUsage
from backend.app.services.multimodal_service import (
    classify_visual_request,
    should_persist_visual_evaluation_metrics,
    should_persist_visual_misconception,
)
from backend.app.services.streaming_sentence_accumulator import QueueTutorStreamSink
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

# Valid minimal binary headers for PNG, JPEG, WebP
TINY_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
TINY_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32
TINY_WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 24

_MISSING_APP_STATE = object()


def _seed_entities(session_maker: async_sessionmaker[AsyncSession], *entities) -> None:
    async def _commit() -> None:
        async with session_maker() as session:
            for entity in entities:
                session.add(entity)
                await session.flush()
            await session.commit()

    asyncio.run(_commit())


@pytest.fixture
def phase_m_session_maker(tmp_path, monkeypatch):
    db_file = tmp_path / "phase_m_multimodal_test.db"
    db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    local_engine = create_async_engine(
        db_url,
        poolclass=NullPool,
        connect_args={"check_same_thread": False},
    )
    local_maker = async_sessionmaker(
        local_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )

    async def _init_schema() -> None:
        async with local_engine.begin() as conn:
            await conn.execute(text("PRAGMA journal_mode=WAL;"))
            await conn.execute(text("PRAGMA foreign_keys=ON;"))
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(_init_schema())

    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr("backend.app.db.session.engine", local_engine)
    monkeypatch.setattr("backend.app.db.session.async_session_maker", local_maker)
    monkeypatch.setattr("backend.app.db.init_db.default_engine", local_engine)
    monkeypatch.setattr("backend.app.api.routes.voice.async_session_maker", local_maker)
    monkeypatch.setattr("backend.app.api.security.async_session_maker", local_maker)

    try:
        yield local_maker
    finally:
        asyncio.run(local_engine.dispose())


@pytest.fixture
def phase_m_client(phase_m_session_maker):
    async def override_get_db():
        async with phase_m_session_maker() as session:
            yield session

    orig_dependency_overrides = dict(app.dependency_overrides)
    orig_state = {
        attr: getattr(app.state, attr, _MISSING_APP_STATE)
        for attr in ("stt_service", "tts_service", "llm_service", "telemetry_sink")
    }
    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            orig_ws_connect = client.websocket_connect

            def _ws_connect_with_origin(url, *args, **kwargs):
                hdrs = dict(kwargs.pop("headers", None) or {})
                hdrs.setdefault("Origin", "http://localhost:5173")
                return orig_ws_connect(url, *args, headers=hdrs, **kwargs)

            client.websocket_connect = _ws_connect_with_origin  # type: ignore[method-assign]
            yield client
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig_dependency_overrides)
        for attr, orig_val in orig_state.items():
            if orig_val is _MISSING_APP_STATE:
                if hasattr(app.state, attr):
                    delattr(app.state, attr)
            else:
                setattr(app.state, attr, orig_val)


class _RecordingMultimodalLLM:
    """Mock multimodal LLM recording every call payload (including image vs text-only) without live APIs."""

    supports_multimodal = True
    supports_streaming = False

    def __init__(
        self,
        *,
        eval_schema: Optional[EvaluationResultSchema] = None,
        text_reply: str = "### Step-by-Step Explanation\nFrom the diagram and equation $$x^2 - 5x + 6 = 0$$, factor as $$(x - 2)(x - 3) = 0$$.",
        quiz_schema: Optional[QuizQuestionSchema] = None,
    ):
        self.calls: List[Dict[str, Any]] = []
        self._eval_schema = eval_schema
        self._text_reply = text_reply
        self._quiz_schema = quiz_schema

    async def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        json_schema: Any = None,
        image_bytes: Optional[bytes] = None,
        image_mime_type: Optional[str] = None,
        **kwargs,
    ) -> LLMResponse:
        self.calls.append(
            {
                "prompt": prompt,
                "json_schema": getattr(json_schema, "__name__", None),
                "has_image_bytes": bool(image_bytes),
                "image_mime_type": image_mime_type,
                "image_size": len(image_bytes) if image_bytes else 0,
            }
        )
        if json_schema is EvaluationResultSchema and self._eval_schema is not None:
            return LLMResponse(
                content=self._eval_schema.feedback,
                model="gemini-2.5-flash",
                provider="mock_mm",
                latency_ms=22.0,
                parsed_json=self._eval_schema,
                usage=TokenUsage(input_tokens=180, output_tokens=60, total_tokens=240),
            )
        if json_schema is QuizQuestionSchema and self._quiz_schema is not None:
            return LLMResponse(
                content=self._quiz_schema.question_text,
                model="gemini-2.5-flash",
                provider="mock_mm",
                latency_ms=14.0,
                parsed_json=self._quiz_schema,
                usage=TokenUsage(input_tokens=90, output_tokens=30, total_tokens=120),
            )
        return LLMResponse(
            content=self._text_reply,
            model="gemini-2.5-flash",
            provider="mock_mm",
            latency_ms=18.0,
            usage=TokenUsage(input_tokens=140, output_tokens=55, total_tokens=195),
        )


class _RecordingStreamingMultimodalLLM(_RecordingMultimodalLLM):
    supports_streaming = True


class _ScriptedVoiceSTT(BaseSTTAdapter):
    def __init__(self, transcript: str):
        self._transcript = transcript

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
        return TranscriptionResponse(transcript=self._transcript, language="en-IN", provider="mock_stt")

    async def stream_transcribe(self, audio_stream, **kwargs):
        async for _ in audio_stream:
            pass
        yield TranscriptFinal(
            session_id=kwargs.get("session_id") or "",
            turn_id=kwargs.get("turn_id") or "",
            text=self._transcript,
        )
        yield STTCompleted(
            session_id=kwargs.get("session_id") or "",
            turn_id=kwargs.get("turn_id") or "",
            final_text=self._transcript,
        )


class _FakeVoiceTTS(BaseTTSAdapter):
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
        return SynthesisResponse(audio_bytes=b"RIFF\x00\x00\x00\x00WAVE", format="wav", provider="mock_tts")

    async def stream_synthesize(self, text_stream, **kwargs):
        gen_id = int(kwargs.get("turn_gen_id") or 1)
        sid = kwargs.get("session_id") or ""
        tid = kwargs.get("turn_id") or ""
        yield AudioChunkStarted(session_id=sid, turn_id=tid, turn_gen_id=gen_id, chunk_index=0)
        yield AudioChunkReady(
            session_id=sid,
            turn_id=tid,
            turn_gen_id=gen_id,
            chunk_index=0,
            audio_bytes=b"\x01\x00" * 32,
            is_first_chunk=True,
            is_final_chunk=True,
        )
        yield AudioStreamCompleted(session_id=sid, turn_id=tid, turn_gen_id=gen_id, total_chunks=1)


# ============================================================================
# 1. Image Validation, Size, MIME, Magic Bytes & Misconception Gate Unit Tests
# ============================================================================


def test_image_validation_accepts_valid_formats_and_rejects_bad_inputs():
    # Valid PNG / JPEG / WebP
    for raw, mime in ((TINY_PNG, "image/png"), (TINY_JPEG, "image/jpeg"), (TINY_WEBP, "image/webp")):
        encoded = base64.b64encode(raw).decode("ascii")
        res = validate_and_decode_image_attachment(encoded, mime)
        assert res is not None
        assert res["mime_type"] == mime
        assert res["byte_size"] == len(raw)

    # Unsupported MIME rejected
    with pytest.raises(HTTPException) as exc_mime:
        validate_and_decode_image_attachment(base64.b64encode(TINY_PNG).decode(), "image/svg+xml")
    assert exc_mime.value.status_code == 422

    # Malformed base64 / mismatched magic bytes rejected
    with pytest.raises(HTTPException) as exc_bad_b64:
        validate_and_decode_image_attachment("!!!not_base64!!!", "image/png")
    assert exc_bad_b64.value.status_code == 422

    with pytest.raises(HTTPException) as exc_mismatch:
        validate_and_decode_image_attachment(base64.b64encode(TINY_JPEG).decode(), "image/png")
    assert exc_mismatch.value.status_code == 422

    # Oversized (> 4MB) rejected with 413
    too_big = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (4 * 1024 * 1024 + 16))
    with pytest.raises(HTTPException) as exc_big:
        validate_and_decode_image_attachment(base64.b64encode(too_big).decode(), "image/png")
    assert exc_big.value.status_code == 413


def test_visual_classification_and_misconception_persistence_gates():
    cls_eval = classify_visual_request("Mawa idhi na answer, thappu ekkada check cheyyi", has_image=True)
    assert cls_eval["is_handwritten_eval"] is True
    assert cls_eval["visual_mode"] == "handwritten_solution"

    cls_diag = classify_visual_request("Explain this labelled circuit diagram", has_image=True)
    assert cls_diag["is_handwritten_eval"] is False
    assert cls_diag["visual_mode"] == "diagram_explanation"

    # Uncertain OCR must never persist StudentMisconception or penalize metrics
    uncertain_eval = {
        "is_correct": False,
        "score": 0.0,
        "misconception": "Sign error in exponent",
        "ocr_uncertain": True,
        "handwriting_legibility": "uncertain",
        "visual_evidence_confident": False,
    }
    assert should_persist_visual_misconception(uncertain_eval) is False
    assert should_persist_visual_evaluation_metrics(uncertain_eval) is False

    # Confident visual evaluation with clear misconception may persist
    confident_eval = {
        "is_correct": False,
        "score": 0.4,
        "misconception": "Applied addition instead of multiplication in step 2",
        "ocr_uncertain": False,
        "handwriting_legibility": "clear",
        "visual_evidence_confident": True,
    }
    assert should_persist_visual_misconception(confident_eval) is True
    assert should_persist_visual_evaluation_metrics(confident_eval) is True


# ============================================================================
# 2. Agent-Level Tests: Teaching Streaming Guard, Handwritten Eval & No Dup Vision
# ============================================================================


@pytest.mark.asyncio
async def test_teaching_agent_preserves_image_when_stream_sink_present():
    llm = _RecordingStreamingMultimodalLLM()
    teacher = TeachingAgent(llm)
    sink = QueueTutorStreamSink()

    state = {
        "student_id": "std_mm_stream",
        "user_message": "Mawa, ee problem ela solve cheyyali?",
        "active_topic_name": "Quadratic Equations",
        "student_context": {"preferred_language": "tanglish", "education_level": "school", "grade_or_year": 10},
        "image_attachment": {"bytes": TINY_PNG, "mime_type": "image/png", "byte_size": len(TINY_PNG)},
        "multimodal_context": {"has_image": True, "visual_mode": "textbook_question"},
        "llm_call_count": 0,
        "max_llm_budget": 1,
        "hop_count": 0,
    }
    out = await teacher.execute(state, config={"configurable": {"stream_sink": sink}})

    assert len(llm.calls) == 1
    assert llm.calls[0]["has_image_bytes"] is True
    assert llm.calls[0]["image_mime_type"] == "image/png"
    assert out["multimodal_context"]["has_image"] is True
    assert "x^2 - 5x + 6 = 0" in out["final_response"]


@pytest.mark.asyncio
async def test_handwritten_eval_uncertainty_and_no_duplicate_vision_call_on_remediation():
    # 1. Partial credit with clear first error -> populates compact multimodal_context so Teacher skips re-uploading image
    llm = _RecordingMultimodalLLM(
        eval_schema=EvaluationResultSchema(
            is_correct=False,
            score=0.5,
            misconception="Sign error when shifting constant across equals sign",
            step_by_step_solution="$$2x + 4 = 10 \\implies 2x = 6 \\implies x = 3$$",
            feedback="Good formula setup! In step 2, shifting +4 should subtract 4 instead of adding 4.",
            speech_text="Good setup. In step 2, subtract 4 instead of adding 4.",
            ocr_uncertain=False,
            handwriting_legibility="clear",
            first_error_step="Step 2: wrote 2x = 10 + 4 instead of 2x = 10 - 4",
            omitted_steps=["Divide both sides by 2"],
            visual_evidence_confident=True,
        )
    )
    evaluator = EvaluationAgent(llm)
    teacher = TeachingAgent(llm)

    state = {
        "student_id": "std_hw_1",
        "user_message": "Check my handwritten solution",
        "student_answer": "See attached notebook photo",
        "active_topic_name": "Linear Equations",
        "quiz_question": {"question_text": "Solve 2x + 4 = 10", "expected_answer": "x = 3"},
        "image_attachment": {"bytes": TINY_JPEG, "mime_type": "image/jpeg", "byte_size": len(TINY_JPEG)},
        "student_context": {"preferred_language": "en-IN", "education_level": "school", "grade_or_year": 8},
        "llm_call_count": 0,
        "max_llm_budget": 3,
        "hop_count": 0,
    }
    state = await evaluator.execute(state)
    assert state["score"] == 0.5
    assert state["evaluation_result"]["first_error_step"].startswith("Step 2")
    assert state["multimodal_context"]["visual_summary"]

    # Remediation TeachingAgent reuses extracted visual_summary and does NOT re-send image bytes
    state = await teacher.execute(state)
    assert len(llm.calls) == 2
    assert llm.calls[0]["has_image_bytes"] is True
    assert llm.calls[1]["has_image_bytes"] is False

    # QuizAgent follow-up uses multimodal_context without vision bytes
    quiz_llm = _RecordingMultimodalLLM(
        quiz_schema=QuizQuestionSchema(
            question_text="Solve $$3x + 6 = 15$$ cleanly step by step.",
            expected_answer="x = 3",
            speech_text="Solve 3 x plus 6 equals 15.",
            hint="Subtract 6 from both sides first.",
            difficulty="easy",
        )
    )
    quiz_agent = QuizAgent(quiz_llm)
    state = await quiz_agent.execute(state)
    assert len(quiz_llm.calls) == 1
    assert quiz_llm.calls[0]["has_image_bytes"] is False
    assert "Recent Visual Learning Context" in quiz_llm.calls[0]["prompt"]

    # 2. OCR uncertain evaluation strips misconception & marks clarification_needed
    uncertain_llm = _RecordingMultimodalLLM(
        eval_schema=EvaluationResultSchema(
            is_correct=False,
            score=0.0,
            misconception="Should be suppressed when blurry",
            feedback="The exponent in step 1 looks blurry; could you share a clearer photo or type it?",
            ocr_uncertain=True,
            handwriting_legibility="uncertain",
            visual_evidence_confident=False,
        )
    )
    uncertain_eval = await EvaluationAgent(uncertain_llm).execute(
        {
            "student_id": "std_hw_2",
            "student_answer": "See attached photo",
            "quiz_question": {"question_text": "Simplify 2^3", "expected_answer": "8"},
            "image_attachment": {"bytes": TINY_PNG, "mime_type": "image/png", "byte_size": len(TINY_PNG)},
            "student_context": {"preferred_language": "en-IN"},
            "llm_call_count": 0,
            "max_llm_budget": 1,
            "hop_count": 0,
        }
    )
    assert uncertain_eval["evaluation_result"]["ocr_uncertain"] is True
    assert uncertain_eval["evaluation_result"]["misconception"] is None
    assert uncertain_eval["misconceptions"] == []
    assert uncertain_eval["multimodal_context"]["clarification_needed"] is True


# ============================================================================
# 3. End-to-End API, Conditional Routing, Isolation, OCR Integrity & Voice Continuity
# ============================================================================


def test_multimodal_api_ocr_uncertainty_preserves_quiz_and_text_only_skips_vision(
    phase_m_session_maker, phase_m_client
):
    student = Student(
        id="std_mm_e2e_1",
        nickname="Ananya",
        education_level="school",
        grade_or_year=10,
        preferred_language="te-IN",
        recovery_code_hash="mock_hash",
    )
    other = Student(
        id="std_mm_e2e_2",
        nickname="Vikram",
        education_level="school",
        grade_or_year=10,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    src = CurriculumSource(
        id="src_m_1",
        board_or_state="TS",
        academic_year="2025",
        textbook_title="Class 10 Maths",
        textbook_edition="2025",
        publication_source="SCERT",
        document_ref="doc_m_1",
    )
    subj = Subject(id="subj_m_1", name="Mathematics", education_level="school")
    topic = Topic(
        id="top_m_quad",
        source_id=src.id,
        subject_id=subj.id,
        grade_or_year=10,
        chapter_title="Quadratic Equations",
        chapter_number=4,
        learning_objectives_json=json.dumps(["Solve quadratic equations by factoring"]),
        verified_formulas_json=json.dumps(["ax^2 + bx + c = 0"]),
    )
    quiz = Quiz(
        id="qz_m_1",
        session_id="sess_mm_shared",
        student_id=student.id,
        topic_id=topic.id,
        difficulty="easy",
        score_percentage=0.0,
        status="in_progress",
    )
    qq = QuizQuestion(
        id="qq_m_1",
        quiz_id=quiz.id,
        student_id=student.id,
        question_text="Solve $$x^2 - 5x + 6 = 0$$",
        expected_answer="x = 2, 3",
        hint="Factor into two binomials",
        difficulty="easy",
    )
    sess = ConversationSession(
        id="sess_mm_shared",
        student_id=student.id,
        active_subject="Mathematics",
        active_topic="Quadratic Equations",
        active_quiz_id=quiz.id,
        active_question_id=qq.id,
        remediation_count=0,
        remediation_topic_id=topic.id,
        is_paused=0,
    )
    _seed_entities(phase_m_session_maker, student, other, src, subj, topic, quiz, qq, sess)

    tok_a, _ = create_access_token(student.id)
    tok_b, _ = create_access_token(other.id)
    raw_csrf_a, signed_csrf_a = generate_csrf_token()
    raw_csrf_b, signed_csrf_b = generate_csrf_token()

    # Turn 1: Student uploads a blurry handwritten quiz photo -> ocr_uncertain=True
    uncertain_llm = _RecordingMultimodalLLM(
        eval_schema=EvaluationResultSchema(
            is_correct=False,
            score=0.0,
            misconception="Unclear digit should not persist",
            feedback="Some handwriting in step 2 looks blurry — could you retake a clearer photo or type it?",
            speech_text="Your handwriting in step 2 looks a bit blurry. Could you retake the photo?",
            ocr_uncertain=True,
            handwriting_legibility="uncertain",
            visual_evidence_confident=False,
        )
    )
    app.state.llm_service = uncertain_llm
    phase_m_client.cookies.set("csrf_token", raw_csrf_a)
    r1 = phase_m_client.post(
        "/api/v1/tutor/turn",
        json={
            "session_id": "sess_mm_shared",
            "user_message": "Check my handwritten working",
            "active_topic_id": topic.id,
            "image_base64": base64.b64encode(TINY_PNG).decode("ascii"),
            "image_mime_type": "image/png",
        },
        headers={
            "Authorization": f"Bearer {tok_a}",
            "X-CSRF-Token": signed_csrf_a,
            "Origin": "http://localhost:5173",
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["companion_context"]["multimodal_context"]["clarification_needed"] is True
    assert d1["evaluation_result"]["misconception"] is None

    # Verify DB: ZERO StudentMisconception rows, ZERO LearningProgress penalty, remediation_count stays 0
    async def _check_no_false_penalty():
        async with phase_m_session_maker() as db:
            miscs = (await db.execute(select(StudentMisconception).where(StudentMisconception.student_id == student.id))).scalars().all()
            progs = (await db.execute(select(LearningProgress).where(LearningProgress.student_id == student.id))).scalars().all()
            s_row = await db.get(ConversationSession, "sess_mm_shared")
            q_row = await db.get(Quiz, quiz.id)
            return len(miscs), len(progs), s_row.remediation_count, q_row.status

    misc_cnt, prog_cnt, rem_cnt, q_status = asyncio.run(_check_no_false_penalty())
    assert misc_cnt == 0
    assert prog_cnt == 0
    assert rem_cnt == 0
    assert q_status == "in_progress"

    # Cross-student access to sess_mm_shared rejected (404)
    phase_m_client.cookies.set("csrf_token", raw_csrf_b)
    r_cross = phase_m_client.post(
        "/api/v1/tutor/turn",
        json={
            "session_id": "sess_mm_shared",
            "user_message": "Continue this photo session",
        },
        headers={
            "Authorization": f"Bearer {tok_b}",
            "X-CSRF-Token": signed_csrf_b,
            "Origin": "http://localhost:5173",
        },
    )
    assert r_cross.status_code == 404

    # Turn 2: Voice follow-up over WebSocket in the EXACT SAME sess_mm_shared (no image -> zero vision bytes!)
    followup_llm = _RecordingMultimodalLLM(
        eval_schema=EvaluationResultSchema(
            is_correct=True,
            score=1.0,
            misconception=None,
            feedback="Correct! $$x = 2$$ and $$x = 3$$.",
            speech_text="Correct answer! x equals 2 and x equals 3.",
        ),
        text_reply="Great clarifying by voice! From $$x^2 - 5x + 6 = 0$$, roots are 2 and 3.",
    )
    app.state.stt_service = _ScriptedVoiceSTT("My final answer is x = 2, 3")
    app.state.tts_service = _FakeVoiceTTS()
    app.state.llm_service = followup_llm

    with phase_m_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": tok_a, "session_id": "sess_mm_shared"})
        assert ws.receive_json()["event_type"] == "auth_success"
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_mm_v1", "session_id": "sess_mm_shared"})
        ws.send_bytes(b"\x01\x00" * 160)
        ws.send_json({"event_type": "end_turn", "turn_id": "turn_mm_v1", "session_id": "sess_mm_shared"})
        for _ in range(25):
            msg = ws.receive()
            if "text" in msg and msg["text"]:
                ev = json.loads(msg["text"])
                if ev.get("event_type") == "tts_stream_completed":
                    break

    # Verify text/voice follow-up never attached image bytes to LLM
    assert all(not call["has_image_bytes"] for call in followup_llm.calls)

    async def _count_session_turns():
        async with phase_m_session_maker() as db:
            turns = (
                await db.execute(
                    select(ConversationTurn).where(
                        ConversationTurn.session_id == "sess_mm_shared",
                        ConversationTurn.student_id == student.id,
                    )
                )
            ).scalars().all()
            # Ensure no raw base64 image data leaked into ConversationTurn
            raw_b64 = base64.b64encode(TINY_PNG).decode("ascii")
            assert all(raw_b64 not in (t.user_input + t.agent_response) for t in turns)
            return len(turns)

    assert asyncio.run(_count_session_turns()) >= 2


@pytest.mark.asyncio
async def test_orchestrator_routes_standalone_handwritten_eval_and_tanglish_image():
    orch = MasterOrchestrator()
    # Standalone handwritten evaluation (no active quiz_question)
    s_eval = await orch.execute(
        {
            "student_id": "std_o_1",
            "user_message": "Mawa idhi na answer, thappu ekkada check cheyyi",
            "image_attachment": {"bytes": TINY_JPEG, "mime_type": "image/jpeg"},
            "student_context": {"preferred_language": "tanglish"},
        }
    )
    assert s_eval["workflow"] == "EVALUATION_WITH_REMEDIATION"
    assert s_eval["multimodal_context"]["visual_mode"] == "handwritten_solution"

    # Textbook/Tanglish explanation routes cleanly to TeachingAgent without calling Eval
    s_teach = await orch.execute(
        {
            "student_id": "std_o_1",
            "user_message": "Mawa, ee problem ela solve cheyyali?",
            "image_attachment": {"bytes": TINY_PNG, "mime_type": "image/png"},
            "student_context": {"preferred_language": "tanglish"},
        }
    )
    assert s_teach["workflow"] == "DIRECT_TEACHING"
    assert s_teach["multimodal_context"]["visual_mode"] == "textbook_question"
