"""
Phase 6.4E Step 4: End-to-End Offline Verification Tests for Streaming Voice Pipeline.

Covers all 14 Step 4 integration scenarios:
1. TutorTextDeltaEvent / TutorResponseReadyEvent contracts & discriminated union.
2. Ordered progressive tutor_text_delta delivery before authoritative tutor_response_ready.
3. Incremental TTS sentence 0 audio emission before delayed sentence 1 finishes streaming.
4. Zero DB sessions held open during LLM generation or TTS audio playback.
5. Pre-teacher shielded evaluation & learner-memory commit surviving mid-audio cancellation.
6. Mid-stream TTS failure leaving committed DB records and text delivery intact.
7. Producer backpressure unblocking immediately when TTS consumer aborts on full queue.
8. Explicit tts_sentence_queue closure on both normal completion and mid-stream LLM error.
9. Barge-in cancellation leaving zero orphan tasks or unclosed generators.
10. WebSocket disconnect mid-stream cleanup without hanging.
11. Stale turn_gen_id suppression across deltas, ready events, and AITU audio frames.
12. Teacher -> Quiz multi-hop preservation (remediation + quiz blocks, speech, and DB state).
13. Batch fallback for MagicMock/non-streaming LLMs and batch-only agents (Planner, Mentor).
14. GnaniTimbreAdapter fail-closed behavior in WebSocket streaming mode.
"""

import asyncio
import datetime
import json
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, Type
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import WebSocketDisconnect
from pydantic import BaseModel, TypeAdapter
from sqlalchemy import select
from starlette.websockets import WebSocketState

from backend.app.agents.evaluation import EvaluationResultSchema
from backend.app.agents.quiz import QuizQuestionSchema
from backend.app.api.routes import voice as voice_route
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.curriculum import CurriculumSource, Subject, Topic
from backend.app.db.models.learner_memory import StudentMisconception
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.session import async_session_maker
from backend.app.services.llm_service import (
    LLMResponse,
    LLMService,
    LLMStreamCompleted,
    LLMStreamError,
    LLMTokenDelta,
    MockStreamingLLMAdapter,
    TokenUsage,
    supports_llm_streaming,
)
from backend.app.services.tts_service import GnaniTimbreAdapter, MockStreamingTTSAdapter
from backend.app.services.voice_contracts import (
    AudioChunkStarted,
    AudioStreamCompleted,
    BaseTTSAdapter,
    ServerControlEvent,
    TTSCapabilities,
    TTSException,
    TutorResponseReadyEvent,
    TutorTextDeltaEvent,
)
from backend.app.services.voice_framing import (
    AITU_MAGIC,
    FLAG_IS_FIRST_CHUNK,
    FRAME_MAGIC,
    HEADER_SIZE_BYTES,
    unpack_audio_frame,
)


def _make_fake_websocket(
    *,
    fail_send_after: Optional[int] = None,
) -> MagicMock:
    ws = MagicMock()
    ws.client_state = WebSocketState.CONNECTED
    ws.sent_texts: List[str] = []
    ws.sent_events: List[Dict[str, Any]] = []
    ws.sent_frames: List[bytes] = []

    async def _send_text(msg: str) -> None:
        if fail_send_after is not None and len(ws.sent_texts) >= fail_send_after:
            ws.client_state = WebSocketState.DISCONNECTED
            raise WebSocketDisconnect(code=1001)
        ws.sent_texts.append(msg)
        ws.sent_events.append(json.loads(msg))

    async def _send_bytes(data: bytes) -> None:
        ws.sent_frames.append(data)

    async def _close(code: int = 1000) -> None:
        ws.client_state = WebSocketState.DISCONNECTED

    ws.send_text = AsyncMock(side_effect=_send_text)
    ws.send_bytes = AsyncMock(side_effect=_send_bytes)
    ws.close = AsyncMock(side_effect=_close)
    return ws


async def _seed_student_and_session(
    *,
    with_topic_and_quiz: bool = False,
) -> Dict[str, Any]:
    uid = uuid.uuid4().hex[:8]
    student_id = f"std_e2e_{uid}"
    session_id = f"sess_e2e_{uid}"
    turn_id = f"turn_e2e_{uid}"
    now = datetime.datetime.now(datetime.timezone.utc)
    topic_id: Optional[str] = None
    quiz_id: Optional[str] = None
    qq_id: Optional[str] = None

    async with async_session_maker() as session:
        async with session.begin():
            student = Student(
                id=student_id,
                nickname="StreamStudent",
                education_level="school",
                grade_or_year=10,
                preferred_language="en-IN",
                recovery_code_hash="mock_hash",
            )
            session.add(student)

            if with_topic_and_quiz:
                src_id = f"src_{uid}"
                subj_id = f"subj_{uid}"
                topic_id = f"top_{uid}"
                quiz_id = f"quiz_{uid}"
                qq_id = f"qq_{uid}"

                session.add(
                    CurriculumSource(
                        id=src_id,
                        board_or_state="CBSE",
                        academic_year="2025-26",
                        textbook_title="Science Class 10",
                        textbook_edition="1st",
                        publication_source="NCERT",
                        document_ref=f"doc_{uid}",
                    )
                )
                session.add(
                    Subject(
                        id=subj_id,
                        name="Physics",
                        education_level="school",
                        group_stream=None,
                    )
                )
                session.add(
                    Topic(
                        id=topic_id,
                        source_id=src_id,
                        subject_id=subj_id,
                        grade_or_year=10,
                        chapter_number=1,
                        chapter_title="Laws of Motion",
                        verified_formulas_json='["F = m * a"]',
                        learning_objectives_json='["Understand Newton second law"]',
                    )
                )

            conv_sess = ConversationSession(
                id=session_id,
                student_id=student_id,
                active_subject="Physics" if with_topic_and_quiz else "General",
                active_topic="Laws of Motion" if with_topic_and_quiz else "General",
                remediation_topic_id=topic_id,
                is_paused=0,
                started_at=now,
            )
            session.add(conv_sess)
            await session.flush()

            if with_topic_and_quiz and topic_id and quiz_id and qq_id:
                session.add(
                    Quiz(
                        id=quiz_id,
                        session_id=session_id,
                        student_id=student_id,
                        topic_id=topic_id,
                        difficulty="medium",
                        score_percentage=0.0,
                        status="in_progress",
                        created_at=now,
                    )
                )
                session.add(
                    QuizQuestion(
                        id=qq_id,
                        quiz_id=quiz_id,
                        student_id=student_id,
                        question_text="What is the SI unit of Force?",
                        expected_answer="Newton ($N = kg \\cdot m/s^2$)",
                        hint="Think mass times acceleration.",
                        difficulty="medium",
                    )
                )
                conv_sess.active_quiz_id = quiz_id
                conv_sess.active_question_id = qq_id

    return {
        "student_id": student_id,
        "session_id": session_id,
        "turn_id": turn_id,
        "topic_id": topic_id,
        "quiz_id": quiz_id,
        "question_id": qq_id,
    }


def _start_sender_loop(
    tts_out_queue: asyncio.Queue,
    ws: MagicMock,
    get_turn_fn,
    get_gen_fn,
) -> tuple[list[asyncio.Task], Any]:
    sender_tasks: list[asyncio.Task] = []

    def _start_sender() -> None:
        task = asyncio.create_task(
            voice_route._tts_sender(
                queue=tts_out_queue,
                websocket=ws,
                get_active_turn_fn=get_turn_fn,
                get_active_gen_fn=get_gen_fn,
            )
        )
        sender_tasks.append(task)

    return sender_tasks, _start_sender


class _GatedStreamingLLM(LLMService):
    """Deterministic streaming LLM with an explicit gate between sentence 0 and sentence 1."""

    def __init__(
        self,
        *,
        sentence_1_chunks: List[str],
        sentence_2_chunks: List[str],
        sentence_1_emitted: asyncio.Event,
        sentence_2_gate: asyncio.Event,
    ) -> None:
        self.sentence_1_chunks = sentence_1_chunks
        self.sentence_2_chunks = sentence_2_chunks
        self.sentence_1_emitted = sentence_1_emitted
        self.sentence_2_gate = sentence_2_gate
        self.closed_count = 0
        self.cancelled_count = 0
        self.stream_calls = 0

    @property
    def supports_streaming(self) -> bool:
        return True

    async def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        json_schema: Optional[Type[BaseModel]] = None,
        timeout: float = 45.0,
    ) -> LLMResponse:
        full_text = "".join(self.sentence_1_chunks + self.sentence_2_chunks)
        return LLMResponse(
            content=full_text,
            model="gated-mock",
            usage=TokenUsage(total_tokens=10),
            latency_ms=1.0,
        )

    async def stream_generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        timeout: float = 45.0,
        chunk_idle_timeout: float = 15.0,
    ) -> AsyncIterator[Any]:
        self.stream_calls += 1
        seq = 0
        acc: List[str] = []
        try:
            for piece in self.sentence_1_chunks:
                acc.append(piece)
                yield LLMTokenDelta(
                    model="gated-mock",
                    sequence_index=seq,
                    delta_text=piece,
                    accumulated_chars=sum(len(p) for p in acc),
                )
                seq += 1

            self.sentence_1_emitted.set()
            await self.sentence_2_gate.wait()

            for piece in self.sentence_2_chunks:
                acc.append(piece)
                yield LLMTokenDelta(
                    model="gated-mock",
                    sequence_index=seq,
                    delta_text=piece,
                    accumulated_chars=sum(len(p) for p in acc),
                )
                seq += 1

            yield LLMStreamCompleted(
                model="gated-mock",
                sequence_index=seq,
                full_text="".join(acc),
                usage=TokenUsage(prompt_tokens=10, candidate_tokens=20, total_tokens=30),
                first_token_ms=1.0,
                latency_ms=5.0,
            )
        except asyncio.CancelledError:
            self.cancelled_count += 1
            raise
        finally:
            self.closed_count += 1


class _FailingStreamingTTSAdapter(BaseTTSAdapter):
    """Streaming TTS adapter that emits one chunk or raises TTSException immediately."""

    def __init__(self, *, fail_immediately: bool = True) -> None:
        self.fail_immediately = fail_immediately

    @property
    def provider_name(self) -> str:
        return "failing_mock_tts"

    @property
    def capabilities(self) -> TTSCapabilities:
        return TTSCapabilities(
            provider_name="failing_mock_tts",
            supports_streaming=True,
            supports_chunked_synthesis=True,
            supported_languages=["en-IN", "te-IN"],
            supported_voices=["default"],
        )

    async def synthesize(self, text: str, voice=None, language="te-IN", sample_rate=16000) -> bytes:
        return b""

    async def stream_synthesize(
        self,
        text_stream,
        voice=None,
        language=None,
        session_id="",
        turn_id="",
        sample_rate=16000,
        turn_gen_id: int = 0,
    ):
        yield AudioChunkStarted(
            turn_id=turn_id,
            session_id=session_id,
            turn_gen_id=turn_gen_id,
        )
        # Consume at least one item if AsyncIterator, then fail
        if not isinstance(text_stream, str):
            async for _ in text_stream:
                if self.fail_immediately:
                    break
        raise TTSException("Simulated streaming TTS failure")


# ============================================================================
# 1. Voice Contract Additive Fields & Discriminated Union
# ============================================================================


def test_voice_contract_tutor_text_delta_and_response_ready_fields():
    adapter = TypeAdapter(ServerControlEvent)
    delta = TutorTextDeltaEvent(
        turn_id="t1",
        session_id="s1",
        turn_gen_id=4,
        agent_name="teaching_agent",
        delta_text="Force equals ",
        sequence_number=0,
    )
    parsed_delta = adapter.validate_json(delta.model_dump_json())
    assert isinstance(parsed_delta, TutorTextDeltaEvent)
    assert parsed_delta.delta_text == "Force equals "
    assert parsed_delta.sequence_number == 0

    default_ready = TutorResponseReadyEvent(turn_id="t1", session_id="s1", turn_gen_id=4)
    assert default_ready.is_streamed is False
    assert default_ready.stream_status == "batch"

    streamed_ready = adapter.validate_json(
        TutorResponseReadyEvent(
            turn_id="t1",
            session_id="s1",
            turn_gen_id=4,
            response_text="Force equals mass times acceleration.",
            is_streamed=True,
            stream_status="completed",
        ).model_dump_json()
    )
    assert isinstance(streamed_ready, TutorResponseReadyEvent)
    assert streamed_ready.is_streamed is True
    assert streamed_ready.stream_status == "completed"


# ============================================================================
# 2. Ordered Progressive Deltas Before TutorResponseReadyEvent
# ============================================================================


@pytest.mark.asyncio
async def test_streaming_llm_emits_ordered_tutor_text_delta_before_response_ready():
    ids = await _seed_student_and_session()
    ws = _make_fake_websocket()
    tts_out_queue: asyncio.Queue = asyncio.Queue(maxsize=32)
    sender_tasks, start_sender = _start_sender_loop(
        tts_out_queue, ws, lambda: ids["turn_id"], lambda: 5
    )

    chunks = ["Newton's ", "second law ", "states $$F = m \\cdot a$$. ", "Clear and simple!"]
    llm = MockStreamingLLMAdapter(chunks=chunks, chunk_delay_seconds=0.0)
    tts = MockStreamingTTSAdapter(chunk_duration_ms=50.0)

    await voice_route._execute_cognitive_turn(
        student_id=ids["student_id"],
        session_id=ids["session_id"],
        turn_id=ids["turn_id"],
        turn_gen_id=5,
        user_message="Explain Newton second law",
        websocket=ws,
        tts_adapter=tts,
        llm_service=llm,
        get_active_turn_fn=lambda: ids["turn_id"],
        get_active_gen_fn=lambda: 5,
        tts_out_queue=tts_out_queue,
        start_tts_sender_fn=start_sender,
    )
    if sender_tasks:
        await asyncio.gather(*sender_tasks, return_exceptions=True)

    delta_events = [e for e in ws.sent_events if e["event_type"] == "tutor_text_delta"]
    ready_indices = [i for i, e in enumerate(ws.sent_events) if e["event_type"] == "tutor_response_ready"]
    assert len(ready_indices) == 1
    ready_idx = ready_indices[0]
    delta_indices = [i for i, e in enumerate(ws.sent_events) if e["event_type"] == "tutor_text_delta"]

    assert len(delta_events) == len(chunks)
    assert [e["sequence_number"] for e in delta_events] == [0, 1, 2, 3]
    assert all(idx < ready_idx for idx in delta_indices)
    assert "".join(e["delta_text"] for e in delta_events) == "".join(chunks)

    ready_evt = ws.sent_events[ready_idx]
    assert ready_evt["is_streamed"] is True
    assert ready_evt["stream_status"] == "completed"
    assert ready_evt["response_text"] == "".join(chunks)
    assert llm.stream_calls == 1
    assert llm.closed_count == 1
    assert len(ws.sent_frames) >= 1

    async with async_session_maker() as session:
        turn = await session.get(ConversationTurn, ids["turn_id"])
        assert turn is not None
        assert turn.agent_response == "".join(chunks)


# ============================================================================
# 3. Sentence 0 TTS Starts Before Sentence 1 Finishes Streaming
# ============================================================================


@pytest.mark.asyncio
async def test_sentence_one_tts_starts_and_emits_aitu_before_llm_stream_completes():
    ids = await _seed_student_and_session()
    ws = _make_fake_websocket()
    tts_out_queue: asyncio.Queue = asyncio.Queue(maxsize=32)
    sender_tasks, start_sender = _start_sender_loop(
        tts_out_queue, ws, lambda: ids["turn_id"], lambda: 9
    )

    s1_emitted = asyncio.Event()
    s2_gate = asyncio.Event()
    first_frame_sent = asyncio.Event()
    orig_send_bytes = ws.send_bytes

    async def _notify_send_bytes(data: bytes) -> None:
        await orig_send_bytes(data)
        first_frame_sent.set()

    ws.send_bytes = AsyncMock(side_effect=_notify_send_bytes)

    llm = _GatedStreamingLLM(
        sentence_1_chunks=["Inertia resists changes in motion. "],
        sentence_2_chunks=["More mass means more inertia."],
        sentence_1_emitted=s1_emitted,
        sentence_2_gate=s2_gate,
    )
    tts = MockStreamingTTSAdapter(chunk_duration_ms=50.0)

    turn_task = asyncio.create_task(
        voice_route._execute_cognitive_turn(
            student_id=ids["student_id"],
            session_id=ids["session_id"],
            turn_id=ids["turn_id"],
            turn_gen_id=9,
            user_message="Teach me about inertia",
            websocket=ws,
            tts_adapter=tts,
            llm_service=llm,
            get_active_turn_fn=lambda: ids["turn_id"],
            get_active_gen_fn=lambda: 9,
            tts_out_queue=tts_out_queue,
            start_tts_sender_fn=start_sender,
        )
    )

    # Wait until sentence 0 has streamed AND first binary AITU frame is sent WHILE sentence 1 is gated!
    await asyncio.wait_for(s1_emitted.wait(), timeout=2.0)
    await asyncio.wait_for(first_frame_sent.wait(), timeout=2.0)

    assert any(e["event_type"] == "tts_chunk_started" for e in ws.sent_events)
    assert any(e["event_type"] == "tutor_text_delta" for e in ws.sent_events)
    assert not any(e["event_type"] == "tutor_response_ready" for e in ws.sent_events)

    header, payload = unpack_audio_frame(ws.sent_frames[0])
    assert ws.sent_frames[0][:4] == b"AITU"
    assert header.magic == AITU_MAGIC
    assert header.header_size == HEADER_SIZE_BYTES
    assert header.turn_gen_id == 9
    assert (header.flags & FLAG_IS_FIRST_CHUNK) != 0
    assert len(payload) == header.payload_len

    # Release sentence 1 and let turn finish cleanly
    s2_gate.set()
    await asyncio.wait_for(turn_task, timeout=3.0)
    if sender_tasks:
        await asyncio.gather(*sender_tasks, return_exceptions=True)

    assert any(e["event_type"] == "tts_stream_completed" for e in ws.sent_events)
    assert llm.closed_count == 1


# ============================================================================
# 4. Zero DB Sessions Held During LLM Generation or TTS Playback
# ============================================================================


@pytest.mark.asyncio
async def test_no_db_session_held_open_during_llm_streaming_or_tts_playback():
    ids = await _seed_student_and_session()
    ws = _make_fake_websocket()
    tts_out_queue: asyncio.Queue = asyncio.Queue(maxsize=32)
    sender_tasks, start_sender = _start_sender_loop(
        tts_out_queue, ws, lambda: ids["turn_id"], lambda: 2
    )

    open_sessions = 0
    observed_during_llm: List[int] = []
    observed_during_tts: List[int] = []
    real_maker = async_session_maker

    class _CountingSession:
        def __init__(self, inner):
            nonlocal open_sessions
            self._inner = inner
            self._closed = False
            open_sessions += 1

        async def __aenter__(self):
            return await self._inner.__aenter__()

        async def __aexit__(self, exc_type, exc, tb):
            nonlocal open_sessions
            try:
                return await self._inner.__aexit__(exc_type, exc, tb)
            finally:
                if not self._closed:
                    self._closed = True
                    open_sessions -= 1

        async def close(self):
            nonlocal open_sessions
            try:
                return await self._inner.close()
            finally:
                if not self._closed:
                    self._closed = True
                    open_sessions -= 1

        def __getattr__(self, item):
            return getattr(self._inner, item)

    class _SessionSpyLLM(MockStreamingLLMAdapter):
        async def stream_generate(self, *args, **kwargs):
            observed_during_llm.append(open_sessions)
            async for ev in super().stream_generate(*args, **kwargs):
                observed_during_llm.append(open_sessions)
                yield ev

    tts_playback_gate = asyncio.Event()
    tts_playback_entered = asyncio.Event()

    class _SessionSpyTTS(MockStreamingTTSAdapter):
        async def stream_synthesize(self, *args, **kwargs):
            count = 0
            async for ev in super().stream_synthesize(*args, **kwargs):
                if isinstance(ev, AudioChunkStarted):
                    count += 1
                    tts_playback_entered.set()
                    await tts_playback_gate.wait()
                observed_during_tts.append(open_sessions)
                yield ev

    llm = _SessionSpyLLM(chunks=["Gravity pulls objects together. ", "Acceleration due to gravity is $9.8$ m/s^2."])
    tts = _SessionSpyTTS(chunk_duration_ms=50.0)

    with patch.object(voice_route, "async_session_maker", side_effect=lambda: _CountingSession(real_maker())):
        turn_task = asyncio.create_task(
            voice_route._execute_cognitive_turn(
                student_id=ids["student_id"],
                session_id=ids["session_id"],
                turn_id=ids["turn_id"],
                turn_gen_id=2,
                user_message="Explain gravity",
                websocket=ws,
                tts_adapter=tts,
                llm_service=llm,
                get_active_turn_fn=lambda: ids["turn_id"],
                get_active_gen_fn=lambda: 2,
                tts_out_queue=tts_out_queue,
                start_tts_sender_fn=start_sender,
            )
        )
        await asyncio.wait_for(tts_playback_entered.wait(), timeout=2.0)
        # Allow any post-LLM ConversationTurn commit transaction to finish while TTS playback is stalled!
        await asyncio.sleep(0.05)
        observed_while_tts_stalled = open_sessions
        tts_playback_gate.set()
        await asyncio.wait_for(turn_task, timeout=3.0)
    if sender_tasks:
        await asyncio.gather(*sender_tasks, return_exceptions=True)

    assert observed_during_llm and all(cnt == 0 for cnt in observed_during_llm)
    assert observed_while_tts_stalled == 0
    assert observed_during_tts and all(cnt == 0 for cnt in observed_during_tts)
    assert open_sessions == 0


# ============================================================================
# 5. Pre-Teacher Evaluation & Learner Memory Survive Audio Cancellation
# ============================================================================


@pytest.mark.asyncio
async def test_pre_teacher_evaluation_and_memory_commit_survives_audio_cancellation():
    ids = await _seed_student_and_session(with_topic_and_quiz=True)
    ws = _make_fake_websocket()
    tts_out_queue: asyncio.Queue = asyncio.Queue(maxsize=32)
    sender_tasks, start_sender = _start_sender_loop(
        tts_out_queue, ws, lambda: ids["turn_id"], lambda: 11
    )

    def _json_factory(schema: Type[BaseModel]) -> BaseModel:
        if schema is EvaluationResultSchema:
            return EvaluationResultSchema(
                is_correct=False,
                score=0.2,
                misconception="Confused Joule with Newton",
                feedback="Not quite. Force is measured in Newtons.",
                speech_text="Not quite. Force is measured in Newtons.",
            )
        raise AssertionError(f"Unexpected schema {schema}")

    s1_emitted = asyncio.Event()
    s2_gate = asyncio.Event()

    class _EvalThenGatedTeacherLLM(_GatedStreamingLLM):
        async def generate(self, prompt, system_instruction=None, temperature=0.7, json_schema=None, timeout=45.0):
            if json_schema is EvaluationResultSchema:
                parsed = _json_factory(EvaluationResultSchema)
                return LLMResponse(
                    content=parsed.model_dump_json(),
                    model="eval-mock",
                    usage=TokenUsage(total_tokens=15),
                    latency_ms=1.0,
                    parsed_json=parsed,
                )
            return await super().generate(prompt, system_instruction, temperature, json_schema, timeout)

    llm = _EvalThenGatedTeacherLLM(
        sentence_1_chunks=["Remember Newton equals kilogram meters per second squared. "],
        sentence_2_chunks=["Joule is for energy."],
        sentence_1_emitted=s1_emitted,
        sentence_2_gate=s2_gate,
    )
    tts = MockStreamingTTSAdapter(chunk_duration_ms=50.0)

    turn_task = asyncio.create_task(
        voice_route._execute_cognitive_turn(
            student_id=ids["student_id"],
            session_id=ids["session_id"],
            turn_id=ids["turn_id"],
            turn_gen_id=11,
            user_message="explain Joules",
            websocket=ws,
            tts_adapter=tts,
            llm_service=llm,
            get_active_turn_fn=lambda: ids["turn_id"],
            get_active_gen_fn=lambda: 11,
            tts_out_queue=tts_out_queue,
            start_tts_sender_fn=start_sender,
        )
    )

    # Cancel right after TeachingAgent has started emitting (performance checkpoint has settled)
    await asyncio.wait_for(s1_emitted.wait(), timeout=2.0)
    await asyncio.sleep(0.03)
    turn_task.cancel("user_barge_in_mid_remediation")
    with pytest.raises(asyncio.CancelledError):
        await turn_task
    if sender_tasks:
        await asyncio.gather(*sender_tasks, return_exceptions=True)

    # Verify evaluation, misconception, and LearningProgress are STILL persisted despite cancellation
    async with async_session_maker() as session:
        ans = (
            await session.execute(
                select(StudentAnswer).where(
                    StudentAnswer.question_id == ids["question_id"],
                    StudentAnswer.student_id == ids["student_id"],
                )
            )
        ).scalar_one_or_none()
        assert ans is not None

        ev = (
            await session.execute(
                select(EvaluationResult).where(EvaluationResult.answer_id == ans.id)
            )
        ).scalar_one_or_none()
        assert ev is not None
        assert ev.is_correct == 0
        assert ev.score == pytest.approx(0.2)

        misc = (
            await session.execute(
                select(StudentMisconception).where(
                    StudentMisconception.student_id == ids["student_id"],
                    StudentMisconception.topic_id == ids["topic_id"],
                )
            )
        ).scalar_one_or_none()
        assert misc is not None
        assert "Newton" in misc.description

        prog = (
            await session.execute(
                select(LearningProgress).where(
                    LearningProgress.student_id == ids["student_id"],
                    LearningProgress.topic_id == ids["topic_id"],
                )
            )
        ).scalar_one_or_none()
        assert prog is not None
        assert prog.practice_count == 1


# ============================================================================
# 6. Mid-Stream TTS Failure Does Not Roll Back DB Commit
# ============================================================================


@pytest.mark.asyncio
async def test_tts_failure_after_commit_does_not_fail_turn_or_rollback_db():
    ids = await _seed_student_and_session()
    ws = _make_fake_websocket()
    tts_out_queue: asyncio.Queue = asyncio.Queue(maxsize=32)
    sender_tasks, start_sender = _start_sender_loop(
        tts_out_queue, ws, lambda: ids["turn_id"], lambda: 6
    )

    chunks = ["Energy is conserved in an isolated system. ", "It transforms forms without vanishing."]
    llm = MockStreamingLLMAdapter(chunks=chunks, chunk_delay_seconds=0.0)
    failing_tts = _FailingStreamingTTSAdapter(fail_immediately=True)

    await voice_route._execute_cognitive_turn(
        student_id=ids["student_id"],
        session_id=ids["session_id"],
        turn_id=ids["turn_id"],
        turn_gen_id=6,
        user_message="Explain conservation of energy",
        websocket=ws,
        tts_adapter=failing_tts,
        llm_service=llm,
        get_active_turn_fn=lambda: ids["turn_id"],
        get_active_gen_fn=lambda: 6,
        tts_out_queue=tts_out_queue,
        start_tts_sender_fn=start_sender,
    )
    if sender_tasks:
        await asyncio.gather(*sender_tasks, return_exceptions=True)

    assert any(e["event_type"] == "tutor_text_delta" for e in ws.sent_events)
    ready = [e for e in ws.sent_events if e["event_type"] == "tutor_response_ready"]
    assert len(ready) == 1
    assert ready[0]["response_text"] == "".join(chunks)
    assert any(e["event_type"] == "tts_chunk_failed" or e.get("warning_code") == "TTS_ERROR" for e in ws.sent_events)

    async with async_session_maker() as session:
        turn = await session.get(ConversationTurn, ids["turn_id"])
        assert turn is not None
        assert turn.agent_response == "".join(chunks)


# ============================================================================
# 7. Producer Unblocks Immediately When Consumer Aborts on Full Queue
# ============================================================================


@pytest.mark.asyncio
async def test_producer_unblocks_immediately_when_tts_consumer_aborts_on_full_queue():
    sink = voice_route._VoiceStreamSink(
        turn_id="t_full",
        turn_gen_id=1,
        get_active_turn_fn=lambda: "t_full",
        get_active_gen_fn=lambda: 1,
        tts_sentence_maxsize=1,
    )
    # Fill queue capacity=1
    await sink.enqueue_tts_sentence("First queued sentence.")
    assert sink.tts_sentence_queue.qsize() == 1

    blocked_producer = asyncio.create_task(
        sink.enqueue_tts_sentence("Second blocked sentence.")
    )
    await asyncio.sleep(0.02)
    assert not blocked_producer.done()

    # Simulate TTS consumer exiting/aborting via iter_tts_sentences finally or abort_tts
    gen = sink.iter_tts_sentences()
    first = await gen.__anext__()
    assert first == "First queued sentence."
    await gen.aclose()  # sets sink.tts_consumer_aborted

    # Now fill capacity again and push another while aborted — must return immediately without blocking
    sink.tts_sentence_queue.put_nowait("Another item.")
    await asyncio.wait_for(sink.enqueue_tts_sentence("Should never hang."), timeout=0.5)
    await asyncio.wait_for(blocked_producer, timeout=0.5)


# ============================================================================
# 8. Queue Closes Cleanly on Both Normal and Error Paths
# ============================================================================


@pytest.mark.asyncio
async def test_tts_sentence_queue_closes_cleanly_on_normal_and_error_paths():
    # Case A: Normal completion with trailing sentence lacking punctuation delimiter
    ids_a = await _seed_student_and_session()
    ws_a = _make_fake_websocket()
    q_a: asyncio.Queue = asyncio.Queue(maxsize=32)
    s_a, start_a = _start_sender_loop(q_a, ws_a, lambda: ids_a["turn_id"], lambda: 1)
    llm_a = MockStreamingLLMAdapter(chunks=["First complete sentence. ", "Unpunctuated trailing fragment"])
    tts_a = MockStreamingTTSAdapter(chunk_duration_ms=50.0)

    await asyncio.wait_for(
        voice_route._execute_cognitive_turn(
            student_id=ids_a["student_id"],
            session_id=ids_a["session_id"],
            turn_id=ids_a["turn_id"],
            turn_gen_id=1,
            user_message="Explain waves",
            websocket=ws_a,
            tts_adapter=tts_a,
            llm_service=llm_a,
            get_active_turn_fn=lambda: ids_a["turn_id"],
            get_active_gen_fn=lambda: 1,
            tts_out_queue=q_a,
            start_tts_sender_fn=start_a,
        ),
        timeout=3.0,
    )
    if s_a:
        await asyncio.gather(*s_a, return_exceptions=True)
    assert any(e["event_type"] == "tts_stream_completed" for e in ws_a.sent_events)

    # Case B: Mid-stream LLM error
    ids_b = await _seed_student_and_session()
    ws_b = _make_fake_websocket()
    q_b: asyncio.Queue = asyncio.Queue(maxsize=32)
    s_b, start_b = _start_sender_loop(q_b, ws_b, lambda: ids_b["turn_id"], lambda: 2)
    llm_b = MockStreamingLLMAdapter(
        chunks=["First complete sentence. ", "Second chunk interrupted."],
        fail_after_chunk=1,
    )
    tts_b = MockStreamingTTSAdapter(chunk_duration_ms=50.0)

    before_tasks = {t for t in asyncio.all_tasks() if not t.done()}
    await asyncio.wait_for(
        voice_route._execute_cognitive_turn(
            student_id=ids_b["student_id"],
            session_id=ids_b["session_id"],
            turn_id=ids_b["turn_id"],
            turn_gen_id=2,
            user_message="Explain waves",
            websocket=ws_b,
            tts_adapter=tts_b,
            llm_service=llm_b,
            get_active_turn_fn=lambda: ids_b["turn_id"],
            get_active_gen_fn=lambda: 2,
            tts_out_queue=q_b,
            start_tts_sender_fn=start_b,
        ),
        timeout=3.0,
    )
    if s_b:
        await asyncio.gather(*s_b, return_exceptions=True)
    after_tasks = {t for t in asyncio.all_tasks() if not t.done()}
    assert after_tasks <= before_tasks
    assert llm_b.closed_count == 1
    assert any(e["event_type"] == "tts_stream_completed" for e in ws_b.sent_events)
    assert any(e["event_type"] == "tutor_response_ready" for e in ws_b.sent_events)

    # Case C: Unhandled graph runtime exception aborts TTS queue cleanly and emits COGNITIVE_TURN_ERROR
    ids_c = await _seed_student_and_session()
    ws_c = _make_fake_websocket()
    q_c: asyncio.Queue = asyncio.Queue(maxsize=32)
    s_c, start_c = _start_sender_loop(q_c, ws_c, lambda: ids_c["turn_id"], lambda: 3)

    class _ExplodingGraph:
        async def astream(self, *args, **kwargs):
            yield {"orchestrator": {"workflow": "DIRECT_TEACHING"}}
            raise RuntimeError("Simulated graph crash")

    llm_c = MockStreamingLLMAdapter(chunks=["Unused"])
    tts_c = MockStreamingTTSAdapter(chunk_duration_ms=50.0)
    with patch("backend.app.api.routes.voice.create_agent_graph", return_value=_ExplodingGraph()):
        await asyncio.wait_for(
            voice_route._execute_cognitive_turn(
                student_id=ids_c["student_id"],
                session_id=ids_c["session_id"],
                turn_id=ids_c["turn_id"],
                turn_gen_id=3,
                user_message="Trigger graph crash",
                websocket=ws_c,
                tts_adapter=tts_c,
                llm_service=llm_c,
                get_active_turn_fn=lambda: ids_c["turn_id"],
                get_active_gen_fn=lambda: 3,
                tts_out_queue=q_c,
                start_tts_sender_fn=start_c,
            ),
            timeout=3.0,
        )
    if s_c:
        await asyncio.gather(*s_c, return_exceptions=True)
    assert {t for t in asyncio.all_tasks() if not t.done()} <= before_tasks
    assert any(e.get("warning_code") == "COGNITIVE_TURN_ERROR" for e in ws_c.sent_events)


# ============================================================================
# 9. Barge-In Cancels LLM & TTS Cleanly With Zero Orphan Tasks
# ============================================================================


@pytest.mark.asyncio
async def test_barge_in_cancels_llm_tts_and_leaves_no_orphan_tasks_or_generators():
    ids = await _seed_student_and_session()
    ws = _make_fake_websocket()
    tts_out_queue: asyncio.Queue = asyncio.Queue(maxsize=32)
    sender_tasks, start_sender = _start_sender_loop(
        tts_out_queue, ws, lambda: ids["turn_id"], lambda: 4
    )

    s1_emitted = asyncio.Event()
    s2_gate = asyncio.Event()
    llm = _GatedStreamingLLM(
        sentence_1_chunks=["Step one explains force. "],
        sentence_2_chunks=["Step two explains mass."],
        sentence_1_emitted=s1_emitted,
        sentence_2_gate=s2_gate,
    )
    tts = MockStreamingTTSAdapter(chunk_duration_ms=50.0)

    before_tasks = {t for t in asyncio.all_tasks() if not t.done()}
    turn_task = asyncio.create_task(
        voice_route._execute_cognitive_turn(
            student_id=ids["student_id"],
            session_id=ids["session_id"],
            turn_id=ids["turn_id"],
            turn_gen_id=4,
            user_message="Explain force and mass",
            websocket=ws,
            tts_adapter=tts,
            llm_service=llm,
            get_active_turn_fn=lambda: ids["turn_id"],
            get_active_gen_fn=lambda: 4,
            tts_out_queue=tts_out_queue,
            start_tts_sender_fn=start_sender,
        )
    )

    await asyncio.wait_for(s1_emitted.wait(), timeout=2.0)
    await asyncio.sleep(0.02)
    turn_task.cancel("client_barge_in")
    with pytest.raises(asyncio.CancelledError):
        await turn_task

    if sender_tasks:
        await asyncio.gather(*sender_tasks, return_exceptions=True)

    after_tasks = {t for t in asyncio.all_tasks() if not t.done()}
    assert after_tasks <= before_tasks
    assert llm.cancelled_count == 1
    assert llm.closed_count == 1


# ============================================================================
# 10. WebSocket Disconnect Mid-Stream Cleans Up Without Hanging
# ============================================================================


@pytest.mark.asyncio
async def test_websocket_disconnect_mid_stream_cleans_up_without_hanging():
    ids = await _seed_student_and_session()
    ws = _make_fake_websocket(fail_send_after=1)
    tts_out_queue: asyncio.Queue = asyncio.Queue(maxsize=32)
    sender_tasks, start_sender = _start_sender_loop(
        tts_out_queue, ws, lambda: ids["turn_id"], lambda: 1
    )

    llm = MockStreamingLLMAdapter(
        chunks=["First chunk. ", "Second chunk. ", "Third chunk. ", "Fourth chunk."],
        chunk_delay_seconds=0.01,
    )
    tts = MockStreamingTTSAdapter(chunk_duration_ms=50.0)

    before_tasks = {t for t in asyncio.all_tasks() if not t.done()}
    await asyncio.wait_for(
        voice_route._execute_cognitive_turn(
            student_id=ids["student_id"],
            session_id=ids["session_id"],
            turn_id=ids["turn_id"],
            turn_gen_id=1,
            user_message="Explain photosynthesis",
            websocket=ws,
            tts_adapter=tts,
            llm_service=llm,
            get_active_turn_fn=lambda: ids["turn_id"],
            get_active_gen_fn=lambda: 1,
            tts_out_queue=tts_out_queue,
            start_tts_sender_fn=start_sender,
        ),
        timeout=3.0,
    )
    if sender_tasks:
        await asyncio.gather(*sender_tasks, return_exceptions=True)

    after_tasks = {t for t in asyncio.all_tasks() if not t.done()}
    assert after_tasks <= before_tasks
    assert llm.closed_count == 1


# ============================================================================
# 11. Stale turn_gen_id Suppresses Deltas, Ready Event, and Audio Frames
# ============================================================================


@pytest.mark.asyncio
async def test_stale_turn_gen_id_suppresses_deltas_ready_and_audio_frames():
    ids = await _seed_student_and_session()
    ws = _make_fake_websocket()
    tts_out_queue: asyncio.Queue = asyncio.Queue(maxsize=32)
    active_gen = 3

    sender_tasks, start_sender = _start_sender_loop(
        tts_out_queue, ws, lambda: ids["turn_id"], lambda: active_gen
    )

    s1_emitted = asyncio.Event()
    s2_gate = asyncio.Event()
    llm = _GatedStreamingLLM(
        sentence_1_chunks=["Old turn start. "],
        sentence_2_chunks=["Old turn late continuation."],
        sentence_1_emitted=s1_emitted,
        sentence_2_gate=s2_gate,
    )
    tts = MockStreamingTTSAdapter(chunk_duration_ms=50.0)

    turn_task = asyncio.create_task(
        voice_route._execute_cognitive_turn(
            student_id=ids["student_id"],
            session_id=ids["session_id"],
            turn_id=ids["turn_id"],
            turn_gen_id=3,
            user_message="Explain pressure",
            websocket=ws,
            tts_adapter=tts,
            llm_service=llm,
            get_active_turn_fn=lambda: ids["turn_id"],
            get_active_gen_fn=lambda: active_gen,
            tts_out_queue=tts_out_queue,
            start_tts_sender_fn=start_sender,
        )
    )

    await asyncio.wait_for(s1_emitted.wait(), timeout=2.0)
    await asyncio.sleep(0.02)
    # Supersede generation 3 -> 4 mid-turn
    active_gen = 4
    s2_gate.set()
    await asyncio.wait_for(turn_task, timeout=3.0)
    if sender_tasks:
        await asyncio.gather(*sender_tasks, return_exceptions=True)

    # Ready event for stale generation 3 must NEVER be emitted, nor late second delta
    assert not any(e["event_type"] == "tutor_response_ready" for e in ws.sent_events)
    deltas = [e for e in ws.sent_events if e["event_type"] == "tutor_text_delta"]
    assert all("late continuation" not in e["delta_text"] for e in deltas)
    assert all(unpack_audio_frame(f)[0].turn_gen_id == 3 for f in ws.sent_frames)


# ============================================================================
# 12. Teacher -> Quiz Multi-Hop Preserves Remediation, Quiz & DB State
# ============================================================================


@pytest.mark.asyncio
async def test_teacher_to_quiz_multihop_preserves_remediation_quiz_and_db():
    ids = await _seed_student_and_session(with_topic_and_quiz=True)
    ws = _make_fake_websocket()
    tts_out_queue: asyncio.Queue = asyncio.Queue(maxsize=32)
    sender_tasks, start_sender = _start_sender_loop(
        tts_out_queue, ws, lambda: ids["turn_id"], lambda: 15
    )

    synthesized_texts: List[str] = []

    class _RecordingTTS(MockStreamingTTSAdapter):
        async def stream_synthesize(self, text_stream, **kwargs):
            async def _capture(stream):
                async for s in stream:
                    synthesized_texts.append(s)
                    yield s

            async for ev in super().stream_synthesize(
                text_stream if isinstance(text_stream, str) else _capture(text_stream),
                **kwargs,
            ):
                yield ev

    def _json_factory(schema: Type[BaseModel]) -> BaseModel:
        if schema is EvaluationResultSchema:
            return EvaluationResultSchema(
                is_correct=False,
                score=0.3,
                misconception="Forgot acceleration units",
                feedback="Close, but Force needs meters per second squared.",
                speech_text="Close, but Force needs meters per second squared.",
            )
        if schema is QuizQuestionSchema:
            return QuizQuestionSchema(
                question_text="What force moves $2\\text{ kg}$ at $3\\text{ m/s}^2$?",
                expected_answer="$6\\text{ N}$",
                speech_text="What force moves two kilograms at three meters per second squared?",
                hint="Multiply mass by acceleration.",
                difficulty="easy",
            )
        raise AssertionError(f"Unexpected schema {schema}")

    llm = MockStreamingLLMAdapter(
        chunks=["Remember $$F = m \\cdot a$$. ", "Multiply mass and acceleration cleanly."],
        chunk_delay_seconds=0.0,
        json_response_factory=_json_factory,
    )
    tts = _RecordingTTS(chunk_duration_ms=50.0)

    # Keyword "explain and test" routes Orchestrator -> Evaluation -> Performance -> Teacher -> Quiz
    await voice_route._execute_cognitive_turn(
        student_id=ids["student_id"],
        session_id=ids["session_id"],
        turn_id=ids["turn_id"],
        turn_gen_id=15,
        user_message="explain and test kg*m/s",
        websocket=ws,
        tts_adapter=tts,
        llm_service=llm,
        get_active_turn_fn=lambda: ids["turn_id"],
        get_active_gen_fn=lambda: 15,
        tts_out_queue=tts_out_queue,
        start_tts_sender_fn=start_sender,
    )
    if sender_tasks:
        await asyncio.gather(*sender_tasks, return_exceptions=True)

    ready_events = [e for e in ws.sent_events if e["event_type"] == "tutor_response_ready"]
    assert len(ready_events) == 1
    ready = ready_events[0]
    assert ready["is_streamed"] is True
    assert ready["stream_status"] == "completed"
    assert "F = m" in ready["response_text"]
    assert "ప్రశ్న" in ready["response_text"] or "Question" in ready["response_text"]
    assert ready["quiz_question"] is not None
    assert ready["quiz_question"]["id"] is not None
    assert ready["evaluation_result"] is not None
    assert ready["evaluation_result"]["is_correct"] is False

    blocks = ready["structured_content"]["blocks"]
    block_types = [b["type"] for b in blocks]
    assert "knowledge_check" in block_types
    assert len(blocks) >= 2

    # Ensure TTS synthesized evaluation/remediation AND follow-up quiz speech
    joined_tts = " ".join(synthesized_texts)
    assert "three meters per second squared" in joined_tts
    assert "Multiply mass and acceleration" in joined_tts

    async with async_session_maker() as session:
        conv_sess = await session.get(ConversationSession, ids["session_id"])
        assert conv_sess is not None
        assert conv_sess.active_quiz_id == ready["quiz_question"]["quiz_id"]
        assert conv_sess.active_question_id == ready["quiz_question"]["id"]
        assert conv_sess.remediation_count == 1


# ============================================================================
# 13. Batch Fallback for Non-Streaming LLM, MagicMock, and Batch-Only Agents
# ============================================================================


@pytest.mark.asyncio
async def test_batch_fallback_for_non_streaming_llm_and_magicmock_and_batch_only_agents():
    # Part A: MagicMock LLM falls back strictly to graph.ainvoke(batch)
    assert supports_llm_streaming(MagicMock()) is False
    ids_a = await _seed_student_and_session()
    ws_a = _make_fake_websocket()
    q_a: asyncio.Queue = asyncio.Queue(maxsize=32)
    mock_graph = MagicMock()
    mock_graph.ainvoke = AsyncMock(
        return_value={
            "final_response": "Batch fallback explanation.",
            "speech_text": "Batch fallback explanation.",
            "workflow": "DIRECT_TEACHING",
            "current_agent": "TeacherAgent",
        }
    )

    with patch("backend.app.api.routes.voice.create_agent_graph", return_value=mock_graph):
        await voice_route._execute_cognitive_turn(
            student_id=ids_a["student_id"],
            session_id=ids_a["session_id"],
            turn_id=ids_a["turn_id"],
            turn_gen_id=1,
            user_message="Explain optics",
            websocket=ws_a,
            tts_adapter=None,
            llm_service=MagicMock(),
            get_active_turn_fn=lambda: ids_a["turn_id"],
            get_active_gen_fn=lambda: 1,
            tts_out_queue=q_a,
            start_tts_sender_fn=lambda: None,
        )

    mock_graph.ainvoke.assert_awaited_once()
    assert not any(e["event_type"] == "tutor_text_delta" for e in ws_a.sent_events)
    ready_a = [e for e in ws_a.sent_events if e["event_type"] == "tutor_response_ready"]
    assert len(ready_a) == 1
    assert ready_a[0]["is_streamed"] is False
    assert ready_a[0]["stream_status"] == "batch"

    # Part B: StudyPlanner & StudentMentor remain batch-only even when LLM supports streaming
    for msg in ("Make a daily study plan for physics", "I feel stressed about exams, motivate me"):
        ids_b = await _seed_student_and_session()
        ws_b = _make_fake_websocket()
        q_b: asyncio.Queue = asyncio.Queue(maxsize=32)
        s_b, start_b = _start_sender_loop(q_b, ws_b, lambda tid=ids_b["turn_id"]: tid, lambda: 1)
        llm_b = MockStreamingLLMAdapter(chunks=["Stay calm and follow one step daily."])
        tts_b = MockStreamingTTSAdapter(chunk_duration_ms=50.0)

        await voice_route._execute_cognitive_turn(
            student_id=ids_b["student_id"],
            session_id=ids_b["session_id"],
            turn_id=ids_b["turn_id"],
            turn_gen_id=1,
            user_message=msg,
            websocket=ws_b,
            tts_adapter=tts_b,
            llm_service=llm_b,
            get_active_turn_fn=lambda tid=ids_b["turn_id"]: tid,
            get_active_gen_fn=lambda: 1,
            tts_out_queue=q_b,
            start_tts_sender_fn=start_b,
        )
        if s_b:
            await asyncio.gather(*s_b, return_exceptions=True)

        assert llm_b.stream_calls == 0
        assert not any(e["event_type"] == "tutor_text_delta" for e in ws_b.sent_events)
        assert any(e["event_type"] == "tutor_response_ready" for e in ws_b.sent_events)


# ============================================================================
# 14. GnaniTimbreAdapter Fails Closed in WebSocket Streaming Mode
# ============================================================================


@pytest.mark.asyncio
async def test_gnani_timbre_adapter_fails_closed_for_websocket_streaming():
    ids = await _seed_student_and_session()
    ws = _make_fake_websocket()
    tts_out_queue: asyncio.Queue = asyncio.Queue(maxsize=32)
    gnani = GnaniTimbreAdapter(api_key="dummy_test_key")
    assert gnani.capabilities.supports_streaming is False

    llm = MockStreamingLLMAdapter(chunks=["Work equals force times displacement. ", "SI unit is Joule."])

    with patch.object(gnani, "stream_synthesize", wraps=gnani.stream_synthesize) as spy_stream:
        await voice_route._execute_cognitive_turn(
            student_id=ids["student_id"],
            session_id=ids["session_id"],
            turn_id=ids["turn_id"],
            turn_gen_id=8,
            user_message="Define mechanical work",
            websocket=ws,
            tts_adapter=gnani,
            llm_service=llm,
            get_active_turn_fn=lambda: ids["turn_id"],
            get_active_gen_fn=lambda: 8,
            tts_out_queue=tts_out_queue,
            start_tts_sender_fn=lambda: None,
        )

    spy_stream.assert_not_called()
    assert len(ws.sent_frames) == 0
    assert any(e["event_type"] == "tutor_text_delta" for e in ws.sent_events)
    ready = [e for e in ws.sent_events if e["event_type"] == "tutor_response_ready"]
    assert len(ready) == 1
    assert ready[0]["is_streamed"] is True
