"""
Phase 6.4E Step 5: Streaming Voice Telemetry Tests (Offline).

Covers:
1. Accurate first-token, text-delta, and LLM generation latency calculations.
2. Accurate first-audio-chunk, first-audio-frame, STT, and sentence-to-audio latencies.
3. Strict per-turn metric isolation via `(turn_id, turn_gen_id)` and concurrent updates.
4. Missing timestamp handling (`None` vs measured `0.0`).
5. Cancellation and failure outcomes (plus immutability after terminal state).
6. Full gateway integration check via `_execute_cognitive_turn` + `_tts_sender` verifying zero
   transcript, prompt, model output, or stack-trace leakage into telemetry or logs, while
   preserving `ConversationTurn.latency_breakdown_json` semantics.
"""

import asyncio
import datetime
import json
import logging
import uuid
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock

import pytest
from starlette.websockets import WebSocketState

from backend.app.api.routes import voice as voice_route
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.student import Student
from backend.app.db.session import async_session_maker
from backend.app.services.llm_service import MockStreamingLLMAdapter
from backend.app.services.streaming_telemetry import (
    StreamingTelemetryStore,
    StreamingTurnTelemetry,
)
from backend.app.services.tts_service import GnaniTimbreAdapter, MockStreamingTTSAdapter


class _FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def test_first_token_and_generation_latency_calculation():
    clock = _FakeClock(10.0)
    tel = StreamingTurnTelemetry(turn_id="t1", turn_gen_id=1, _clock=clock)

    tel.mark_turn_accepted()
    clock.advance(0.025)
    tel.mark_llm_started(is_streamed=True)
    clock.advance(0.040)
    tel.mark_first_llm_token()
    clock.advance(0.005)
    tel.mark_text_delta_sent()
    # Second token must not overwrite first_llm_token_at or first_text_delta_sent_at
    clock.advance(0.050)
    tel.mark_first_llm_token()
    tel.mark_text_delta_sent()
    clock.advance(0.030)
    tel.mark_llm_finished()
    tel.mark_completed()

    metrics = tel.compute_metrics()
    assert metrics["llm_ttft_ms"] == pytest.approx(40.0)
    assert metrics["time_to_first_text_delta_ms"] == pytest.approx(70.0)
    assert metrics["llm_generation_duration_ms"] == pytest.approx(125.0)
    assert metrics["total_voice_turn_duration_ms"] == pytest.approx(150.0)
    assert tel.deltas_emitted == 2


def test_first_audio_latency_and_sentence_delay_calculation():
    clock = _FakeClock(50.0)
    tel = StreamingTurnTelemetry(turn_id="t_audio", turn_gen_id=4, _clock=clock)

    tel.mark_turn_accepted()
    clock.advance(0.080)
    tel.mark_stt_final()
    clock.advance(0.010)
    tel.mark_llm_started(is_streamed=True)
    clock.advance(0.030)
    tel.mark_first_llm_token()
    clock.advance(0.020)
    tel.mark_sentence_ready()
    tel.mark_tts_started(is_streamed=True)
    clock.advance(0.015)
    tel.mark_tts_chunk_produced()
    clock.advance(0.005)
    tel.mark_audio_frame_sent()
    clock.advance(0.100)
    tel.mark_completed()

    metrics = tel.compute_metrics()
    assert metrics["stt_finalization_latency_ms"] == pytest.approx(80.0)
    assert metrics["time_to_first_audio_chunk_ms"] == pytest.approx(155.0)
    assert metrics["time_to_first_audio_frame_ms"] == pytest.approx(160.0)
    assert metrics["sentence_to_first_tts_chunk_ms"] == pytest.approx(15.0)
    assert metrics["sentence_to_audio_delay_ms"] == pytest.approx(20.0)
    assert metrics["total_voice_turn_duration_ms"] == pytest.approx(260.0)


def test_missing_timestamps_stay_none_distinct_from_measured_zero():
    clock = _FakeClock(200.0)
    tel = StreamingTurnTelemetry(turn_id="t_zero", turn_gen_id=2, _clock=clock)

    tel.mark_turn_accepted()
    tel.mark_llm_started(is_streamed=True)
    # Zero elapsed before first token — valid 0.0 measurement, NOT None
    tel.mark_first_llm_token()
    tel.mark_completed()

    summary = tel.to_summary_dict()
    metrics = summary["metrics_ms"]
    assert metrics["llm_ttft_ms"] == 0.0
    assert metrics["total_voice_turn_duration_ms"] == 0.0
    # Unreached STT & TTS stages MUST stay None (unavailable)
    assert metrics["stt_finalization_latency_ms"] is None
    assert metrics["time_to_first_audio_chunk_ms"] is None
    assert metrics["time_to_first_audio_frame_ms"] is None
    assert metrics["sentence_to_audio_delay_ms"] is None
    assert summary["available_timestamps"]["first_llm_token"] is True
    assert summary["available_timestamps"]["first_tts_chunk"] is False


def test_cancellation_and_failure_outcomes_immutable_once_terminal():
    clock = _FakeClock(10.0)
    t_cancel = StreamingTurnTelemetry(turn_id="t_c", turn_gen_id=1, _clock=clock)
    t_cancel.mark_turn_accepted()
    clock.advance(0.05)
    t_cancel.mark_cancelled("user_barge_in")
    # Later mark_completed must NOT overwrite cancelled terminal outcome
    clock.advance(0.10)
    t_cancel.mark_completed()
    assert t_cancel.outcome == "cancelled"
    assert t_cancel.cancel_reason == "user_barge_in"
    assert t_cancel.compute_metrics()["total_voice_turn_duration_ms"] == pytest.approx(50.0)

    t_fail = StreamingTurnTelemetry(turn_id="t_f", turn_gen_id=2, _clock=clock)
    t_fail.mark_turn_accepted()
    clock.advance(0.02)
    t_fail.mark_failed("LLM_TIMEOUT Traceback secret line 99")
    assert t_fail.outcome == "failed"
    assert t_fail.error_code is not None and "\n" not in t_fail.error_code
    assert t_fail.compute_metrics()["total_voice_turn_duration_ms"] == pytest.approx(20.0)


def test_per_turn_and_concurrent_store_isolation():
    clock = _FakeClock(1.0)
    store = StreamingTelemetryStore(max_entries=5, clock=clock)

    rec1 = store.start_turn("turn_shared", 1)
    clock.advance(0.020)
    rec2 = store.start_turn("turn_shared", 2)

    clock.advance(0.010)
    rec1.mark_llm_started(is_streamed=True)
    clock.advance(0.050)
    rec1.mark_first_llm_token()
    rec2.mark_llm_started(is_streamed=False)
    clock.advance(0.005)
    rec1.mark_cancelled("superseded")
    clock.advance(0.025)
    rec2.mark_first_llm_token()
    rec2.mark_completed()

    assert store.get("turn_shared", 1) is rec1
    assert store.get("turn_shared", 2) is rec2
    assert store.get_by_gen(1) is rec1
    assert store.get_by_gen(2) is rec2

    m1 = rec1.compute_metrics()
    m2 = rec2.compute_metrics()
    assert m1["llm_ttft_ms"] == pytest.approx(50.0)
    assert m2["llm_ttft_ms"] == pytest.approx(30.0)
    assert rec1.outcome == "cancelled"
    assert rec2.outcome == "completed"


@pytest.mark.asyncio
async def test_gateway_telemetry_full_pipeline_no_pii_or_transcript_and_preserves_db_commit(caplog):
    uid = uuid.uuid4().hex[:8]
    student_id = f"std_tel_{uid}"
    session_id = f"sess_tel_{uid}"
    turn_id = f"turn_tel_{uid}"
    secret_user_msg = "Explain PRIVATE_USER_PROMPT_SECRET_987 in Telugu."
    secret_llm_token = "SECRET_MODEL_OUTPUT_TOKEN_456 is inertia. "

    async with async_session_maker() as session:
        async with session.begin():
            session.add(
                Student(
                    id=student_id,
                    nickname="TelemetryStudent",
                    education_level="school",
                    grade_or_year=10,
                    preferred_language="en-IN",
                    recovery_code_hash="mock_hash",
                )
            )
            session.add(
                ConversationSession(
                    id=session_id,
                    student_id=student_id,
                    active_subject="General",
                    active_topic="General",
                    is_paused=0,
                    started_at=datetime.datetime.now(datetime.timezone.utc),
                )
            )

    ws = MagicMock()
    ws.client_state = WebSocketState.CONNECTED
    ws.sent_texts: List[str] = []
    ws.sent_frames: List[bytes] = []
    ws.send_text = AsyncMock(side_effect=lambda m: ws.sent_texts.append(m))
    ws.send_bytes = AsyncMock(side_effect=lambda b: ws.sent_frames.append(b))

    store = StreamingTelemetryStore()
    telemetry = store.start_turn(turn_id=turn_id, turn_gen_id=7)
    telemetry.mark_stt_final()
    tts_out_queue: asyncio.Queue = asyncio.Queue(maxsize=32)
    sender_tasks: List[asyncio.Task] = []

    def _start_sender():
        sender_tasks.append(
            asyncio.create_task(
                voice_route._tts_sender(
                    queue=tts_out_queue,
                    websocket=ws,
                    get_active_turn_fn=lambda: turn_id,
                    get_active_gen_fn=lambda: 7,
                    telemetry_lookup_fn=store.get_by_gen,
                )
            )
        )

    llm = MockStreamingLLMAdapter(chunks=[secret_llm_token, "Second sentence finishes."])
    tts = MockStreamingTTSAdapter(chunk_duration_ms=50.0)

    with caplog.at_level(logging.INFO):
        await voice_route._execute_cognitive_turn(
            student_id=student_id,
            session_id=session_id,
            turn_id=turn_id,
            turn_gen_id=7,
            user_message=secret_user_msg,
            websocket=ws,
            tts_adapter=tts,
            llm_service=llm,
            get_active_turn_fn=lambda: turn_id,
            get_active_gen_fn=lambda: 7,
            tts_out_queue=tts_out_queue,
            start_tts_sender_fn=_start_sender,
            telemetry=telemetry,
        )
    if sender_tasks:
        await asyncio.gather(*sender_tasks, return_exceptions=True)

    summary = telemetry.to_summary_dict()
    serialized = json.dumps(summary)
    assert summary["outcome"] == "completed"
    assert summary["turn_id"] == turn_id
    assert summary["turn_gen_id"] == 7
    assert summary["is_llm_streamed"] is True
    assert summary["is_tts_streamed"] is True
    assert summary["counts"]["deltas_emitted"] == 2
    assert summary["counts"]["audio_frames_sent"] >= 1
    for m_name in (
        "stt_finalization_latency_ms",
        "llm_ttft_ms",
        "llm_generation_duration_ms",
        "time_to_first_text_delta_ms",
        "time_to_first_audio_chunk_ms",
        "time_to_first_audio_frame_ms",
        "sentence_to_audio_delay_ms",
        "total_voice_turn_duration_ms",
    ):
        assert isinstance(summary["metrics_ms"][m_name], float)
        assert summary["metrics_ms"][m_name] >= 0.0

    # Privacy checks: no prompt, transcript, student name, or LLM text anywhere in telemetry or telemetry log
    assert "PRIVATE_USER_PROMPT_SECRET_987" not in serialized
    assert "SECRET_MODEL_OUTPUT_TOKEN_456" not in serialized
    assert "TelemetryStudent" not in serialized
    tel_logs = [r.message for r in caplog.records if "Streaming voice turn telemetry" in str(r.message)]
    assert len(tel_logs) == 1
    assert "PRIVATE_USER_PROMPT_SECRET_987" not in tel_logs[0]
    assert "SECRET_MODEL_OUTPUT_TOKEN_456" not in tel_logs[0]

    # DB latency_breakdown_json semantics remain untouched (None when no explicit DB timing passed)
    async with async_session_maker() as session:
        turn_row = await session.get(ConversationTurn, turn_id)
        assert turn_row is not None
        assert turn_row.latency_breakdown_json is None


@pytest.mark.asyncio
async def test_telemetry_batch_tts_keeps_audio_metrics_none_while_recording_llm():
    uid = uuid.uuid4().hex[:8]
    student_id = f"std_tel_b_{uid}"
    session_id = f"sess_tel_b_{uid}"
    turn_id = f"turn_tel_b_{uid}"

    async with async_session_maker() as session:
        async with session.begin():
            session.add(
                Student(
                    id=student_id,
                    nickname="BatchTTSStudent",
                    education_level="school",
                    grade_or_year=10,
                    preferred_language="en-IN",
                    recovery_code_hash="mock_hash",
                )
            )
            session.add(
                ConversationSession(
                    id=session_id,
                    student_id=student_id,
                    active_subject="General",
                    active_topic="General",
                    is_paused=0,
                    started_at=datetime.datetime.now(datetime.timezone.utc),
                )
            )

    ws = MagicMock()
    ws.client_state = WebSocketState.CONNECTED
    ws.send_text = AsyncMock()
    ws.send_bytes = AsyncMock()

    store = StreamingTelemetryStore()
    rec = store.start_turn(turn_id=turn_id, turn_gen_id=3)
    llm = MockStreamingLLMAdapter(chunks=["Work equals force times distance."])
    gnani = GnaniTimbreAdapter(api_key="dummy_key")

    await voice_route._execute_cognitive_turn(
        student_id=student_id,
        session_id=session_id,
        turn_id=turn_id,
        turn_gen_id=3,
        user_message="Define work",
        websocket=ws,
        tts_adapter=gnani,
        llm_service=llm,
        get_active_turn_fn=lambda: turn_id,
        get_active_gen_fn=lambda: 3,
        tts_out_queue=asyncio.Queue(maxsize=16),
        start_tts_sender_fn=lambda: None,
        telemetry=rec,
    )

    metrics = rec.compute_metrics()
    assert rec.outcome == "completed"
    assert rec.is_llm_streamed is True
    assert rec.is_tts_streamed is False
    assert metrics["llm_ttft_ms"] is not None
    assert metrics["time_to_first_audio_chunk_ms"] is None
    assert metrics["time_to_first_audio_frame_ms"] is None
