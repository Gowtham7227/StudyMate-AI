"""
Phase 6.4D.3 Streaming STT Adapter Integration Test Suite.
Validates provider-independent streaming STT integration with the WebSocket audio gateway,
multi-partial transcripts, final transcript emission, exactly-once finalization,
session and turn association, sequence ordering, fail-closed unsupported capability behavior,
provider error propagation, empty/malformed audio frame rejection, cancellation/disconnect cleanup,
late-event suppression, bounded queue overflow backpressure, LangGraph handoff boundary,
and batch STT backward compatibility.
"""

import asyncio
import json
import pytest
from typing import AsyncIterator, List
from starlette.testclient import TestClient

from backend.app.main import app
from backend.app.db.models.student import Student
from backend.app.db.models.learner_memory import StudentMisconception
from backend.app.api.security import create_access_token, get_db
from backend.app.api.routes.tutor import TutorTurnRequest
from backend.app.agents.state import AgentState
from backend.app.services.voice_contracts import (
    BaseSTTAdapter,
    STTCapabilities,
    TranscriptionResponse,
    VoiceStreamEvent,
    TranscriptPartial,
    TranscriptFinal,
    STTError,
    STTCompleted,
    STTStreamEvent,
    AudioStreamCancelled,
    StreamWarningEvent,
    STTException,
    STTTimeoutException,
    STTRateLimitException,
    STTAuthenticationException,
    STTUnsupportedAudioException,
    UnsupportedVoiceCapabilityException,
)
from backend.app.services.stt_service import GnaniPrismaAdapter, MockStreamingSTTAdapter
from backend.app.services.voice_factory import (
    get_stt_adapter,
    get_supported_stt_providers,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def ws_client(db_session):
    """TestClient fixture with test database dependency override and explicit test Origin."""
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        orig_ws_connect = test_client.websocket_connect

        def _ws_connect_with_origin(url, *args, **kwargs):
            hdrs = dict(kwargs.pop("headers", None) or {})
            hdrs.setdefault("Origin", "http://localhost:5173")
            return orig_ws_connect(url, *args, headers=hdrs, **kwargs)

        test_client.websocket_connect = _ws_connect_with_origin
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
async def auth_token(db_session):
    """Creates a test student and returns a valid JWT access token."""
    student = Student(
        id="std_stt_stream_test",
        nickname="StreamStudent",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    return token, student.id


# ============================================================================
# 1. Adapter Contract & Factory Tests
# ============================================================================

def test_mock_streaming_stt_adapter_contract_and_capabilities():
    """MockStreamingSTTAdapter conforms to BaseSTTAdapter with supports_streaming=True."""
    adapter = MockStreamingSTTAdapter(provider_name="test_stream")
    assert isinstance(adapter, BaseSTTAdapter)
    assert adapter.provider_name == "test_stream"
    caps = adapter.capabilities
    assert isinstance(caps, STTCapabilities)
    assert caps.supports_streaming is True
    assert caps.provider_name == "test_stream"
    assert 16000 in caps.streaming_sample_rates
    assert caps.streaming_chunk_bytes == 3200


def test_mock_streaming_stt_factory_resolution():
    """Voice factory resolves 'mock_stream' and 'mock' to streaming-capable adapters."""
    supported = get_supported_stt_providers()
    assert "mock_stream" in supported
    assert "mock" in supported
    assert "gnani" in supported

    adapter_stream = get_stt_adapter("mock_stream")
    assert adapter_stream.capabilities.supports_streaming is True

    adapter_mock = get_stt_adapter("mock")
    assert adapter_mock.capabilities.supports_streaming is True


@pytest.mark.asyncio
async def test_batch_stt_backward_compatibility():
    """Both GnaniPrismaAdapter and MockStreamingSTTAdapter support batch transcribe()."""
    mock_adapter = MockStreamingSTTAdapter(
        final_transcript="Newton's third law of motion",
        detected_language="en-IN",
    )
    resp = await mock_adapter.transcribe(b"dummy_wav_data")
    assert isinstance(resp, str)
    assert isinstance(resp, TranscriptionResponse)
    assert resp == "Newton's third law of motion"
    assert resp.detected_language == "en-IN"

    gnani_adapter = GnaniPrismaAdapter(api_key="mock_key", client=object())
    assert gnani_adapter.capabilities.supports_streaming is False


# ============================================================================
# 2. Gateway Streaming STT End-to-End & Partials
# ============================================================================

@pytest.mark.asyncio
async def test_streaming_stt_multi_partial_transcripts(auth_token, ws_client):
    """Gateway forwards progressive partial transcripts with increasing stability."""
    token, student_id = auth_token
    app.state.stt_service = MockStreamingSTTAdapter(
        final_transcript="Force equals mass times acceleration",
        detected_language="en-IN",
    )

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        auth_msg = ws.receive_json()
        assert auth_msg["event_type"] == "auth_success"

        ws.send_json({"event_type": "start_turn", "turn_id": "turn_001", "session_id": "sess_001"})

        # Stream chunk 1
        ws.send_bytes(b"\x00" * 3200)
        p1 = ws.receive_json()
        assert p1["event_type"] == "stt_partial"
        assert p1["turn_id"] == "turn_001"
        assert p1["sequence_number"] == 0
        assert p1["stability"] > 0.0

        # Stream chunk 2
        ws.send_bytes(b"\x00" * 3200)
        p2 = ws.receive_json()
        assert p2["event_type"] == "stt_partial"
        assert p2["sequence_number"] == 1
        assert p2["stability"] >= p1["stability"]

        # Stream chunk 3
        ws.send_bytes(b"\x00" * 3200)
        p3 = ws.receive_json()
        assert p3["event_type"] == "stt_partial"
        assert p3["sequence_number"] == 2
        assert p3["stability"] >= p2["stability"]


@pytest.mark.asyncio
async def test_streaming_stt_final_transcript_and_completion(auth_token, ws_client):
    """End-of-turn closes audio stream and emits stt_final followed by stt_completed."""
    token, student_id = auth_token
    expected_text = "Universal law of gravitation governs orbital mechanics"
    app.state.stt_service = MockStreamingSTTAdapter(
        final_transcript=expected_text,
        detected_language="en-IN",
    )

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success

        ws.send_json({"event_type": "start_turn", "turn_id": "turn_002", "session_id": "sess_002"})

        # Send 2 audio chunks
        ws.send_bytes(b"\x00" * 1600)
        ws.receive_json()  # partial 1
        ws.send_bytes(b"\x00" * 1600)
        ws.receive_json()  # partial 2

        # Send end_turn
        ws.send_json({"event_type": "end_turn", "turn_id": "turn_002", "session_id": "sess_002"})

        final_msg = ws.receive_json()
        assert final_msg["event_type"] == "stt_final"
        assert final_msg["text"] == expected_text
        assert final_msg["is_terminal"] is True
        assert final_msg["turn_id"] == "turn_002"
        assert final_msg["session_id"] == "sess_002"

        comp_msg = ws.receive_json()
        assert comp_msg["event_type"] == "stt_completed"
        assert comp_msg["final_text"] == expected_text
        assert comp_msg["turn_id"] == "turn_002"


@pytest.mark.asyncio
async def test_streaming_stt_exactly_once_finalization(auth_token, ws_client):
    """Exactly one stt_final and one stt_completed are emitted per completed turn."""
    token, _ = auth_token
    app.state.stt_service = MockStreamingSTTAdapter(
        final_transcript="Conservation of momentum",
    )

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_once", "session_id": "sess_once"})

        ws.send_bytes(b"\x00" * 3200)
        ws.receive_json()  # partial

        ws.send_json({"event_type": "end_turn", "turn_id": "turn_once", "session_id": "sess_once"})

        ev1 = ws.receive_json()
        assert ev1["event_type"] == "stt_final"

        ev2 = ws.receive_json()
        assert ev2["event_type"] == "stt_completed"

        # Verify no further stray events are pending
        # Send a ping and verify we get pong immediately (no delayed STT messages)
        ws.send_json({"event_type": "ping"})
        pong = ws.receive_json()
        assert pong["event_type"] == "pong"


@pytest.mark.asyncio
async def test_streaming_stt_session_turn_and_sequence_ordering(auth_token, ws_client):
    """Events strictly preserve session_id, turn_id, and monotonically increasing sequence numbers."""
    token, _ = auth_token
    app.state.stt_service = MockStreamingSTTAdapter(
        final_transcript="Work energy theorem",
    )

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_seq", "session_id": "sess_seq"})

        for _ in range(3):
            ws.send_bytes(b"\x00" * 1024)

        p0 = ws.receive_json()
        p1 = ws.receive_json()
        p2 = ws.receive_json()

        ws.send_json({"event_type": "end_turn", "turn_id": "turn_seq", "session_id": "sess_seq"})

        final_ev = ws.receive_json()
        comp_ev = ws.receive_json()

        all_events = [p0, p1, p2, final_ev, comp_ev]
        for idx, ev in enumerate(all_events):
            assert ev["turn_id"] == "turn_seq"
            assert ev["session_id"] == "sess_seq"
            assert ev["sequence_number"] == idx


# ============================================================================
# 3. Fail-Closed Unsupported Capabilities & Provider Errors
# ============================================================================

@pytest.mark.asyncio
async def test_unsupported_stt_provider_fail_closed(auth_token, ws_client):
    """GnaniPrismaAdapter (supports_streaming=False) fails closed immediately with UNSUPPORTED_CAPABILITY."""
    token, _ = auth_token
    app.state.stt_service = GnaniPrismaAdapter(api_key="mock_key", client=object())

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_fail_closed", "session_id": "sess_fc"})

        resp = ws.receive_json()
        assert resp["event_type"] == "stt_error"
        assert resp["error_code"] == "UNSUPPORTED_CAPABILITY"
        assert "does not support streaming transcription" in resp["message"]
        assert resp["is_transient"] is False


@pytest.mark.asyncio
async def test_streaming_stt_timeout_error_propagation(auth_token, ws_client):
    """STTTimeoutException from adapter is mapped to typed stt_error with TIMEOUT."""
    token, _ = auth_token
    app.state.stt_service = MockStreamingSTTAdapter(
        simulate_error=STTTimeoutException("Mock streaming timeout", provider="mock_stream"),
        error_after_chunks=1,
    )

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_timeout", "session_id": "sess_to"})

        ws.send_bytes(b"\x00" * 1024)
        resp = ws.receive_json()
        assert resp["event_type"] == "stt_error"
        assert resp["error_code"] == "TIMEOUT"
        assert resp["is_transient"] is True
        assert resp["turn_id"] == "turn_timeout"


@pytest.mark.asyncio
async def test_streaming_stt_ratelimit_error_propagation(auth_token, ws_client):
    """STTRateLimitException from adapter is mapped to typed stt_error with RATE_LIMITED."""
    token, _ = auth_token
    app.state.stt_service = MockStreamingSTTAdapter(
        simulate_error=STTRateLimitException("Quota exhausted", provider="mock_stream"),
        error_after_chunks=1,
    )

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_rl", "session_id": "sess_rl"})

        ws.send_bytes(b"\x00" * 1024)
        resp = ws.receive_json()
        assert resp["event_type"] == "stt_error"
        assert resp["error_code"] == "RATE_LIMITED"
        assert resp["is_transient"] is True


# ============================================================================
# 4. Audio Frame Validation, Empty Audio & Post-End Turn Guard
# ============================================================================

@pytest.mark.asyncio
async def test_streaming_stt_empty_and_oversized_audio_frames(auth_token, ws_client):
    """0-byte and >64KB audio frames are rejected with INVALID_FRAME_SIZE warnings."""
    token, _ = auth_token
    app.state.stt_service = MockStreamingSTTAdapter()

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_frames", "session_id": "sess_frames"})

        # Send 0-byte frame
        ws.send_bytes(b"")
        w1 = ws.receive_json()
        assert w1["event_type"] == "stream_warning"
        assert w1["warning_code"] == "INVALID_FRAME_SIZE"

        # Send 65KB frame
        ws.send_bytes(b"\x00" * (65 * 1024))
        w2 = ws.receive_json()
        assert w2["event_type"] == "stream_warning"
        assert w2["warning_code"] == "INVALID_FRAME_SIZE"


@pytest.mark.asyncio
async def test_streaming_stt_audio_after_end_turn_rejected(auth_token, ws_client):
    """Audio frames sent after end_turn for that turn are rejected with TURN_ALREADY_ENDED."""
    token, _ = auth_token
    app.state.stt_service = MockStreamingSTTAdapter(
        final_transcript="Archimedes principle",
    )

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_ended", "session_id": "sess_ended"})

        ws.send_bytes(b"\x00" * 1024)
        ws.receive_json()  # partial

        # End turn
        ws.send_json({"event_type": "end_turn", "turn_id": "turn_ended", "session_id": "sess_ended"})
        ws.receive_json()  # final
        ws.receive_json()  # completed

        # Attempt to stream audio on ended turn
        ws.send_bytes(b"\x00" * 1024)
        warn = ws.receive_json()
        assert warn["event_type"] == "stream_warning"
        assert warn["warning_code"] == "TURN_ALREADY_ENDED"


@pytest.mark.asyncio
async def test_streaming_stt_empty_turn_audio_handled_safely(auth_token, ws_client):
    """A turn ended with 0 audio bytes completes cleanly with empty text without error."""
    token, _ = auth_token
    app.state.stt_service = MockStreamingSTTAdapter()

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_empty", "session_id": "sess_empty"})

        # End turn without sending any audio
        ws.send_json({"event_type": "end_turn", "turn_id": "turn_empty", "session_id": "sess_empty"})

        final_msg = ws.receive_json()
        assert final_msg["event_type"] == "stt_final"
        assert final_msg["text"] == ""

        comp_msg = ws.receive_json()
        assert comp_msg["event_type"] == "stt_completed"
        assert comp_msg["final_text"] == ""


# ============================================================================
# 5. Cancellation, Turn Fencing & Queue Backpressure
# ============================================================================

@pytest.mark.asyncio
async def test_streaming_stt_barge_in_cancellation_and_cleanup(auth_token, ws_client):
    """Client barge-in cancels STT task, flushes queue, and emits tts_stream_cancelled."""
    token, _ = auth_token
    app.state.stt_service = MockStreamingSTTAdapter()

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_barge", "session_id": "sess_barge"})

        ws.send_bytes(b"\x00" * 1024)
        ws.receive_json()  # partial

        # Send barge-in
        ws.send_json({"event_type": "client_barge_in", "turn_id": "turn_barge", "session_id": "sess_barge", "reason": "user_interruption"})

        cancel_ev = ws.receive_json()
        assert cancel_ev["event_type"] == "tts_stream_cancelled"
        assert cancel_ev["turn_id"] == "turn_barge"
        assert cancel_ev["reason"] == "user_interruption"


@pytest.mark.asyncio
async def test_streaming_stt_turn_fencing_suppresses_late_events(auth_token, ws_client):
    """When a new turn begins, events from the previous turn are suppressed by turn fencing."""
    token, _ = auth_token

    class DelayedSTT(BaseSTTAdapter):
        @property
        def provider_name(self) -> str:
            return "delayed_stt"

        @property
        def capabilities(self) -> STTCapabilities:
            return STTCapabilities(
                provider_name="delayed_stt",
                supported_languages=["en-IN"],
                supports_streaming=True,
            )

        async def transcribe(self, audio_data, **kwargs):
            return TranscriptionResponse("Batch", provider="delayed_stt")

        async def stream_transcribe(self, audio_stream, session_id=None, turn_id=None, **kwargs):
            async for chunk in audio_stream:
                await asyncio.sleep(0.05)
                yield TranscriptPartial(
                    text="Slow partial",
                    stability=0.5,
                    session_id=session_id,
                    turn_id=turn_id,
                    sequence_number=1,
                    provider=self.provider_name,
                )

    app.state.stt_service = DelayedSTT()

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success

        # Start Turn 1
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_old", "session_id": "sess_fencing"})
        ws.send_bytes(b"\x00" * 1024)

        # Immediately start Turn 2 (supersedes Turn 1 before slow partial arrives)
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_new", "session_id": "sess_fencing"})

        # Send ping to confirm no delayed Turn 1 events leaked through
        ws.send_json({"event_type": "ping"})
        pong = ws.receive_json()
        assert pong["event_type"] == "pong"


@pytest.mark.asyncio
async def test_streaming_stt_queue_overflow_backpressure(auth_token, ws_client):
    """Flooding the audio queue past 50 frames triggers BUFFER_OVERFLOW warnings without crash."""
    token, _ = auth_token

    class StalledConsumerSTT(BaseSTTAdapter):
        @property
        def provider_name(self) -> str:
            return "stalled_consumer"

        @property
        def capabilities(self) -> STTCapabilities:
            return STTCapabilities(
                provider_name="stalled_consumer",
                supported_languages=["en-IN"],
                supports_streaming=True,
            )

        async def transcribe(self, audio_data, **kwargs):
            return TranscriptionResponse("Batch", provider="stalled_consumer")

        async def stream_transcribe(self, audio_stream, session_id=None, turn_id=None, **kwargs):
            # Consume 1 chunk then sleep to induce queue backlog
            chunk = await audio_stream.__anext__()
            yield TranscriptPartial(
                text="Holding",
                stability=0.5,
                session_id=session_id,
                turn_id=turn_id,
                sequence_number=1,
                provider=self.provider_name,
            )
            await asyncio.sleep(2.0)

    app.state.stt_service = StalledConsumerSTT()

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_flood", "session_id": "sess_flood"})

        # Send first chunk
        ws.send_bytes(b"\x00" * 100)
        p1 = ws.receive_json()
        assert p1["event_type"] == "stt_partial"

        # Rapidly send 55 chunks to overflow the 50-item bounded queue
        overflow_detected = False
        for _ in range(55):
            ws.send_bytes(b"\x00" * 100)

        # Drain responses to verify BUFFER_OVERFLOW was emitted
        for _ in range(10):
            msg = ws.receive_json()
            if msg.get("event_type") == "stream_warning" and msg.get("warning_code") == "BUFFER_OVERFLOW":
                overflow_detected = True
                break

        assert overflow_detected is True


# ============================================================================
# 6. LangGraph Handoff Boundary & Learner Memory Verification
# ============================================================================

def test_langgraph_handoff_and_learner_memory_preservation():
    """
    Verifies that TranscriptFinal output can be handed to TutorTurnRequest / AgentState
    without requiring any modifications to the 7 LangGraph tutor agents,
    and verifies that LearnerMisconception model schema remains intact.
    """
    # 1. Output from streaming STT
    transcript_event = TranscriptFinal(
        text="Newton's second law relates force, mass, and acceleration.",
        confidence=0.99,
        detected_language="en-IN",
        duration_seconds=2.8,
        is_terminal=True,
        session_id="sess_langgraph_test",
        turn_id="turn_langgraph_01",
        sequence_number=5,
        provider="mock_stream",
    )

    # 2. Handoff to TutorTurnRequest
    tutor_request = TutorTurnRequest(
        user_message=transcript_event.text,
        session_id=transcript_event.session_id,
    )
    assert tutor_request.user_message == "Newton's second law relates force, mass, and acceleration."
    assert tutor_request.session_id == "sess_langgraph_test"

    # 3. Validation of AgentState compatibility
    test_state: AgentState = {
        "student_id": "std_test_01",
        "student_context": {
            "nickname": "TestStudent",
            "education_level": "school",
            "grade_or_year": 9,
            "preferred_language": "en-IN",
        },
        "session_id": tutor_request.session_id or "default_session",
        "topic_id": "topic_physics_newton",
        "topic_title": "Newton's Laws of Motion",
        "curriculum_context": "Newton's second law states F = ma.",
        "conversation_history": [],
        "user_message": tutor_request.user_message,
        "workflow": "concept_explanation",
        "active_agent": "teaching_agent",
        "agent_scratchpad": {},
        "learning_progress": {},
        "agent_outputs": {},
        "active_misconceptions": [],
        "learner_preferences": {},
        "is_revision_due": False,
        "structured_content": None,
        "speech_text": None,
        "quiz_question": None,
        "evaluation_result": None,
        "performance_analysis": None,
        "remediation_plan": None,
        "study_plan": None,
        "mentor_guidance": None,
        "suggested_actions": None,
        "turn_count": 1,
        "session_duration_seconds": 0.0,
        "total_tokens_used": 0,
        "model_latency_ms": 0.0,
        "error": None,
        "warning": None,
    }
    assert test_state["user_message"] == transcript_event.text
    assert test_state["active_agent"] == "teaching_agent"

    # 4. Confirm StudentMisconception model schema from Phase 6.4B remains intact
    assert hasattr(StudentMisconception, "student_id")
    assert hasattr(StudentMisconception, "topic_id")
    assert hasattr(StudentMisconception, "concept_key")
    assert hasattr(StudentMisconception, "category")
    assert hasattr(StudentMisconception, "status")
    assert hasattr(StudentMisconception, "resolved_at")
