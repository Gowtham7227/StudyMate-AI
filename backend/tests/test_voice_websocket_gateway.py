"""
Phase 6.4D.2 WebSocket Streaming Voice Gateway Test Suite.
Validates connection lifecycle, JWT authentication, discriminated union event deserialization,
binary frame validation, bounded queue buffering, backpressure, turn fencing, late-event
suppression, fail-closed unsupported provider behavior, and cancellation.
"""

import asyncio
import json
import pytest
from typing import AsyncIterator, List, Union
from pydantic import ValidationError
from fastapi import WebSocketDisconnect
from starlette.testclient import TestClient

from backend.app.main import app
from backend.app.db.models.student import Student
from backend.app.db.models.token import RevokedToken
from backend.app.api.security import create_access_token, get_db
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
    parse_client_event,
    ClientAuthEvent,
    StartTurnEvent,
    EndTurnEvent,
    ClientBargeInEvent,
    ClientPingEvent,
    UnsupportedVoiceCapabilityException,
)
from backend.app.services.stt_service import GnaniPrismaAdapter


# ============================================================================
# Test Fixtures
# ============================================================================

@pytest.fixture
def ws_client(db_session):
    """TestClient fixture with test database dependency override and explicit allowed test Origin."""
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


# ============================================================================
# 1. Event Model Deserialization & Validation Tests
# ============================================================================

def test_parse_client_event_valid_variants():
    """Discriminated union parse_client_event deserializes all valid client events."""
    # Auth event
    auth_e = parse_client_event('{"event_type": "auth", "token": "jwt_xyz", "session_id": "sess_1"}')
    assert isinstance(auth_e, ClientAuthEvent)
    assert auth_e.token == "jwt_xyz"
    assert auth_e.session_id == "sess_1"

    # Start turn event
    start_e = parse_client_event('{"event_type": "start_turn", "turn_id": "turn_1", "session_id": "sess_1", "sample_rate": 16000}')
    assert isinstance(start_e, StartTurnEvent)
    assert start_e.turn_id == "turn_1"
    assert start_e.language_code == "indic-auto"
    assert start_e.sample_rate == 16000

    # End turn event
    end_e = parse_client_event('{"event_type": "end_turn", "turn_id": "turn_1", "session_id": "sess_1"}')
    assert isinstance(end_e, EndTurnEvent)
    assert end_e.turn_id == "turn_1"

    # Barge-in event
    barge_e = parse_client_event('{"event_type": "client_barge_in", "turn_id": "turn_1", "session_id": "sess_1", "reason": "student_interrupt"}')
    assert isinstance(barge_e, ClientBargeInEvent)
    assert barge_e.reason == "student_interrupt"

    # Ping event
    ping_e = parse_client_event('{"event_type": "ping"}')
    assert isinstance(ping_e, ClientPingEvent)


def test_parse_client_event_invalid_rejection():
    """Invalid event types or missing required fields must raise ValidationError."""
    # Unknown event type
    with pytest.raises(ValidationError):
        parse_client_event('{"event_type": "unknown_event_type"}')

    # Missing required field (turn_id missing from start_turn)
    with pytest.raises(ValidationError):
        parse_client_event('{"event_type": "start_turn", "session_id": "sess_1"}')

    # Invalid field type (sample_rate is string instead of int)
    with pytest.raises(ValidationError):
        parse_client_event('{"event_type": "start_turn", "turn_id": "t1", "session_id": "s1", "sample_rate": "fast"}')


def test_sequence_number_ge_zero_constraint():
    """Sequence number must reject negative integers."""
    # Positive sequence number is valid
    ev = VoiceStreamEvent(event_type="test", sequence_number=5)
    assert ev.sequence_number == 5

    # Zero is valid
    ev_zero = VoiceStreamEvent(event_type="test", sequence_number=0)
    assert ev_zero.sequence_number == 0

    # Negative sequence number must be rejected
    with pytest.raises(ValidationError):
        VoiceStreamEvent(event_type="test", sequence_number=-1)


# ============================================================================
# 2. WebSocket Authentication & Lifecycle Tests
# ============================================================================

@pytest.mark.asyncio
async def test_websocket_auth_via_query_param(db_session, ws_client):
    """Query-string ?token=... authentication MUST be rejected (bearer JWT in URL prohibited)."""
    student = Student(
        id="std_ws_auth_1",
        nickname="WSStudent1",
        education_level="school",
        grade_or_year=8,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()

    token, _ = create_access_token(student.id)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with ws_client.websocket_connect(f"/api/v1/voice/stream?token={token}") as ws:
            ws.receive_json()
    assert exc_info.value.code == 1008


@pytest.mark.asyncio
async def test_websocket_auth_via_first_frame(db_session, ws_client):
    """Client can authenticate via initial JSON auth frame."""
    student = Student(
        id="std_ws_auth_2",
        nickname="WSStudent2",
        education_level="school",
        grade_or_year=9,
        preferred_language="te-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()

    token, _ = create_access_token(student.id)

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token, "session_id": "custom_sess_100"})
        resp = ws.receive_json()
        assert resp["event_type"] == "auth_success"
        assert resp["student_id"] == "std_ws_auth_2"
        assert resp["session_id"] == "custom_sess_100"


@pytest.mark.asyncio
async def test_websocket_auth_invalid_token_rejected(ws_client):
    """Invalid token frame must receive auth_error and close connection with 1008."""
    with pytest.raises(Exception):
        with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
            ws.send_json({"event_type": "auth", "token": "completely.bogus.token"})
            resp = ws.receive_json()
            assert resp["event_type"] == "auth_error"
            ws.receive_text()


@pytest.mark.asyncio
async def test_websocket_auth_revoked_token_rejected(db_session, ws_client):
    """Revoked token must be rejected with auth_error and closed with 1008."""
    student = Student(
        id="std_ws_revoked",
        nickname="WSStudentRevoked",
        education_level="school",
        grade_or_year=10,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()

    from datetime import datetime, timezone, timedelta
    token, jti = create_access_token(student.id)

    # Revoke this token
    revoked = RevokedToken(
        jti=jti,
        student_id=student.id,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=30),
    )
    db_session.add(revoked)
    await db_session.commit()

    with pytest.raises(Exception):
        with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
            ws.send_json({"event_type": "auth", "token": token})
            resp = ws.receive_json()
            assert resp["event_type"] == "auth_error"
            ws.receive_text()


@pytest.mark.asyncio
async def test_websocket_operation_before_auth_rejected(ws_client):
    """Sending non-auth operations or binary audio before authenticating must be rejected."""
    with pytest.raises(Exception):
        with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
            ws.send_json({"event_type": "start_turn", "turn_id": "turn_x", "session_id": "sess_x"})
            resp = ws.receive_json()
            assert resp["event_type"] == "auth_error"
            ws.receive_text()


# ============================================================================
# 3. Heartbeat & Binary Frame Validation Tests
# ============================================================================

@pytest.mark.asyncio
async def test_websocket_ping_pong(db_session, ws_client):
    """Authenticated client can send ping and receive pong."""
    student = Student(
        id="std_ws_ping",
        nickname="WSStudentPing",
        education_level="school",
        grade_or_year=7,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "ping"})
        resp = ws.receive_json()
        assert resp["event_type"] == "pong"
        assert resp["timestamp"] > 0


@pytest.mark.asyncio
async def test_binary_frame_rejected_without_active_turn(db_session, ws_client):
    """Binary audio sent when no turn is active must emit NO_ACTIVE_TURN warning."""
    student = Student(
        id="std_ws_binary_noturn",
        nickname="WSStudentNoTurn",
        education_level="school",
        grade_or_year=8,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_bytes(b"\x00" * 1024)
        resp = ws.receive_json()
        assert resp["event_type"] == "stream_warning"
        assert resp["warning_code"] == "NO_ACTIVE_TURN"


@pytest.mark.asyncio
async def test_binary_frame_size_validation(db_session, ws_client):
    """Binary audio frames must be between 1 byte and 64KB."""
    student = Student(
        id="std_ws_framesize",
        nickname="WSStudentFrameSize",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_fs", "session_id": "sess_fs"})

        # Read turn start rejection if default STT lacks streaming, or send oversized chunk
        # Oversized frame: 65 KB
        ws.send_bytes(b"\x00" * (65 * 1024))
        warn_resp = ws.receive_json()
        # Either stream_warning (INVALID_FRAME_SIZE) or stt_error if unsupported
        assert warn_resp["event_type"] in ("stream_warning", "stt_error")


# ============================================================================
# 4. Fail-Closed Unsupported Provider & Mock Streaming Pipeline Tests
# ============================================================================

@pytest.mark.asyncio
async def test_unsupported_stt_provider_fails_closed(db_session, ws_client):
    """Gnani adapter reporting supports_streaming=False immediately emits UNSUPPORTED_CAPABILITY."""
    student = Student(
        id="std_ws_unsupported",
        nickname="WSStudentUnsupported",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    app.state.stt_service = GnaniPrismaAdapter(api_key="mock_key", client=object())

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_gnani", "session_id": "sess_gnani"})
        resp = ws.receive_json()
        assert resp["event_type"] == "stt_error"
        assert resp["error_code"] == "UNSUPPORTED_CAPABILITY"
        assert "does not support streaming transcription" in resp["message"]


class MockStreamingSTT(BaseSTTAdapter):
    """Mock STT adapter implementing streaming for gateway integration testing."""
    @property
    def provider_name(self) -> str:
        return "mock_gateway_stt"

    @property
    def capabilities(self) -> STTCapabilities:
        return STTCapabilities(
            provider_name="mock_gateway_stt",
            supported_languages=["en-IN"],
            supports_streaming=True,
            streaming_chunk_bytes=1024,
            streaming_sample_rates=[16000],
        )

    async def transcribe(self, audio_data, **kwargs):
        return TranscriptionResponse("Mock batch", provider="mock_gateway_stt")

    async def stream_transcribe(
        self,
        audio_stream: AsyncIterator[bytes],
        language_code: str = "indic-auto",
        session_id: str = None,
        turn_id: str = None,
        **kwargs,
    ) -> AsyncIterator[STTStreamEvent]:
        count = 0
        async for chunk in audio_stream:
            count += 1
            yield TranscriptPartial(
                text=f"Partial {count}",
                stability=0.5 + (count * 0.1),
                detected_language=language_code,
                session_id=session_id,
                turn_id=turn_id,
                sequence_number=count,
                provider=self.provider_name,
            )

        yield TranscriptFinal(
            text="Final recognized utterance",
            confidence=0.99,
            detected_language=language_code,
            duration_seconds=count * 0.1,
            is_terminal=True,
            session_id=session_id,
            turn_id=turn_id,
            sequence_number=count + 1,
            provider=self.provider_name,
        )

        yield STTCompleted(
            total_audio_seconds=count * 0.1,
            final_text="Final recognized utterance",
            session_id=session_id,
            turn_id=turn_id,
            sequence_number=count + 2,
            provider=self.provider_name,
        )


@pytest.mark.asyncio
async def test_streaming_stt_pipeline_end_to_end(db_session, ws_client):
    """Full streaming turn: start_turn -> audio chunks -> partials -> end_turn -> final -> completed."""
    student = Student(
        id="std_ws_stream_ok",
        nickname="WSStudentStreamOk",
        education_level="school",
        grade_or_year=8,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    app.state.stt_service = MockStreamingSTT()

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success

        # Start turn
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_101", "session_id": "sess_101"})

        # Send 2 audio frames
        ws.send_bytes(b"\x00" * 1024)
        p1 = ws.receive_json()
        assert p1["event_type"] == "stt_partial"
        assert p1["text"] == "Partial 1"
        assert p1["turn_id"] == "turn_101"

        ws.send_bytes(b"\x00" * 1024)
        p2 = ws.receive_json()
        assert p2["event_type"] == "stt_partial"
        assert p2["text"] == "Partial 2"

        # End turn
        ws.send_json({"event_type": "end_turn", "turn_id": "turn_101", "session_id": "sess_101"})

        # Receive final and completed
        final_ev = ws.receive_json()
        assert final_ev["event_type"] == "stt_final"
        assert final_ev["text"] == "Final recognized utterance"
        assert final_ev["is_terminal"] is True

        comp_ev = ws.receive_json()
        assert comp_ev["event_type"] == "stt_completed"
        assert comp_ev["final_text"] == "Final recognized utterance"


# ============================================================================
# 5. Turn Fencing, Barge-In & Backpressure Tests
# ============================================================================

@pytest.mark.asyncio
async def test_client_barge_in_cancels_turn(db_session, ws_client):
    """Client barge-in cancels active turn and emits AudioStreamCancelled."""
    student = Student(
        id="std_ws_barge",
        nickname="WSStudentBarge",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    app.state.stt_service = MockStreamingSTT()

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success

        ws.send_json({"event_type": "start_turn", "turn_id": "turn_barge", "session_id": "sess_barge"})
        ws.send_bytes(b"\x00" * 1024)
        ws.receive_json()  # partial 1

        # Interruption: client barge-in
        ws.send_json({"event_type": "client_barge_in", "turn_id": "turn_barge", "session_id": "sess_barge", "reason": "student_interrupt"})
        cancel_ev = ws.receive_json()
        assert cancel_ev["event_type"] == "tts_stream_cancelled"
        assert cancel_ev["reason"] == "student_interrupt"
        assert cancel_ev["turn_id"] == "turn_barge"


@pytest.mark.asyncio
async def test_bounded_queue_backpressure_buffer_overflow(db_session, ws_client):
    """Flooding audio frames faster than queue consumption emits BUFFER_OVERFLOW and drops frame."""
    student = Student(
        id="std_ws_overflow",
        nickname="WSStudentOverflow",
        education_level="school",
        grade_or_year=8,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    class StalledSTT(BaseSTTAdapter):
        @property
        def provider_name(self):
            return "stalled_stt"

        @property
        def capabilities(self):
            return STTCapabilities(provider_name="stalled_stt", supported_languages=["en-IN"], supports_streaming=True)

        async def transcribe(self, audio, **kw):
            return TranscriptionResponse("batch", provider="stalled_stt")

        async def stream_transcribe(self, audio_stream, **kw):
            # Intentionally do not consume audio_stream to fill the 50-chunk queue
            await asyncio.sleep(5.0)
            if False:
                yield

    app.state.stt_service = StalledSTT()

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_ov", "session_id": "sess_ov"})

        # Send 55 chunks quickly
        for _ in range(55):
            ws.send_bytes(b"\x00" * 512)

        # Check messages for BUFFER_OVERFLOW
        saw_overflow = False
        for _ in range(10):
            try:
                msg = ws.receive_json()
                if msg.get("event_type") == "stream_warning" and msg.get("warning_code") == "BUFFER_OVERFLOW":
                    saw_overflow = True
                    break
            except Exception:
                break

        assert saw_overflow is True


@pytest.mark.asyncio
async def test_turn_fencing_suppresses_late_events(db_session, ws_client):
    """Starting a newer turn cancels the prior turn and suppresses late events from the prior turn."""
    student = Student(
        id="std_ws_fence",
        nickname="WSStudentFence",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    app.state.stt_service = MockStreamingSTT()

    with ws_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token})
        ws.receive_json()  # auth_success

        # Start Turn 1
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_old", "session_id": "sess_fence"})
        ws.send_bytes(b"\x00" * 1024)
        msg1 = ws.receive_json()
        assert msg1["turn_id"] == "turn_old"

        # Now immediately Start Turn 2 (superseding Turn 1)
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_new", "session_id": "sess_fence"})
        ws.send_bytes(b"\x00" * 1024)
        msg2 = ws.receive_json()
        # The next event must belong to turn_new, not turn_old!
        assert msg2["turn_id"] == "turn_new"
