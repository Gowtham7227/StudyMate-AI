"""
Verification and Acceptance Test Suite for Phase 6.4D.5:
Full-Duplex Voice Session Implementation.

Tests:
1. 24-byte Inbound Microphone Framing Protocol (pack_mic_frame, unpack_mic_frame, fallback).
2. Cognitive Commit Boundary and Transaction Isolation (commit_cognitive_turn_atomic).
3. WebSocket Session Ownership and Multi-Tab Isolation ((student_id, session_id) scoping).
4. Full-Duplex End-to-End Orchestration:
   Inbound Mic Frames -> STT -> Tutor Graph -> DB Atomic Commit -> TutorResponseReadyEvent -> Streaming TTS Frames.
5. Student Barge-In Interruption, Turn-Fencing, and Generation ID Rollover.
"""

import asyncio
import json
import struct
import time
import uuid
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from sqlalchemy import select
from sqlalchemy.pool import NullPool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect, WebSocketState

from backend.app.main import create_app
from backend.app.db.models import Base
from backend.app.db.models.student import Student
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.services.voice_contracts import (
    AudioChunkStarted,
    AudioChunkReady,
    AudioStreamCompleted,
    AudioStreamCancelled,
    StartTurnEvent,
    EndTurnEvent,
    ClientBargeInEvent,
    ClientPlaybackCompleted,
    ClientGetConfigEvent,
    TutorResponseReadyEvent,
    SessionConfigEvent,
    StreamWarningEvent,
    TranscriptPartial,
    TranscriptFinal,
    STTCompleted,
)
from backend.app.services.voice_framing import (
    pack_mic_frame,
    unpack_mic_frame,
    is_mic_frame,
    unpack_inbound_audio_frame,
    unpack_audio_frame,
    MicFrameHeader,
    AudioFrameHeader,
    AITU_MAGIC,
    AITM_MAGIC,
    MIC_HEADER_SIZE_BYTES,
    HEADER_SIZE_BYTES,
    CODEC_RAW_PCM,
    MAX_AUDIO_FRAME_BYTES,
)
from backend.app.services.stt_service import MockStreamingSTTAdapter
from backend.app.services.tts_service import MockStreamingTTSAdapter
from backend.app.api.routes.voice import (
    commit_cognitive_turn_atomic,
    _execute_cognitive_turn,
    _active_voice_sessions,
    _sessions_lock,
)
from backend.app.db.models.quiz import Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.learner_memory import StudentMisconception
from backend.app.services.learner_memory_service import LearnerMemoryService
from backend.app.api.security import create_access_token


@pytest.fixture(autouse=True)
def isolated_nullpool_voice_db(tmp_path, monkeypatch):
    """
    Use a per-test NullPool SQLite DB so connections never linger across
    closed pytest/TestClient ProactorEventLoops on Windows.
    """
    db_file = tmp_path / f"voice_test_{uuid.uuid4().hex[:8]}.db"
    test_url = f"sqlite+aiosqlite:///{db_file}"
    local_engine = create_async_engine(
        test_url,
        poolclass=NullPool,
        connect_args={"check_same_thread": False},
    )
    local_session_maker = async_sessionmaker(
        local_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )

    async def _init_schema():
        async with local_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(_init_schema())

    monkeypatch.setattr("backend.app.db.session.engine", local_engine)
    monkeypatch.setattr("backend.app.db.session.async_session_maker", local_session_maker)
    monkeypatch.setattr("backend.app.db.init_db.default_engine", local_engine)
    monkeypatch.setattr("backend.app.api.routes.voice.async_session_maker", local_session_maker)
    yield local_session_maker
    asyncio.run(local_engine.dispose())


# ============================================================================
# 1. 24-Byte Inbound Microphone Framing Protocol Tests
# ============================================================================

class TestInboundMicFramingProtocol:
    """Tests for the 24-byte inbound microphone binary framing protocol."""

    def test_pack_and_unpack_mic_frame_roundtrip(self):
        """Packing and unpacking 24-byte AITM frame preserves exact big-endian header and payload."""
        payload = b"\x00\x01\x02\x03" * 100  # 400 bytes PCM
        header = MicFrameHeader(
            magic=AITM_MAGIC,
            version=1,
            codec_id=CODEC_RAW_PCM,
            turn_gen_id=42,
            sequence_number=7,
            payload_len=len(payload),
        )
        packed = pack_mic_frame(header, payload)
        assert len(packed) == MIC_HEADER_SIZE_BYTES + len(payload)
        assert packed[:4] == b"AITM"

        unpacked_header, unpacked_payload = unpack_mic_frame(packed)
        assert unpacked_header.magic == AITM_MAGIC
        assert unpacked_header.version == 1
        assert unpacked_header.codec_id == CODEC_RAW_PCM
        assert unpacked_header.turn_gen_id == 42
        assert unpacked_header.sequence_number == 7
        assert unpacked_header.payload_len == len(payload)
        assert unpacked_payload == payload

    def test_unpack_truncated_mic_frame_raises(self):
        """Frames smaller than 24 bytes raise ValueError."""
        truncated = b"AITM\x00\x01\x00\x01"  # Only 8 bytes
        with pytest.raises(ValueError, match="Mic frame truncated"):
            unpack_mic_frame(truncated)

    def test_unpack_invalid_magic_raises(self):
        """Frames with invalid magic raise ValueError."""
        header_bytes = struct.pack(">IHHQII", 0xDEADBEEF, 1, CODEC_RAW_PCM, 1, 0, 10)
        with pytest.raises(ValueError, match="Invalid mic frame magic"):
            unpack_mic_frame(header_bytes + b"\x00" * 10)

    def test_unpack_unsupported_version_raises(self):
        """Frames with unsupported protocol version raise ValueError."""
        header_bytes = struct.pack(">IHHQII", AITM_MAGIC, 2, CODEC_RAW_PCM, 1, 0, 10)
        with pytest.raises(ValueError, match="Unsupported mic frame version"):
            unpack_mic_frame(header_bytes + b"\x00" * 10)

    def test_unpack_unsupported_codec_raises(self):
        """Frames with unsupported codec ID raise ValueError."""
        header_bytes = struct.pack(">IHHQII", AITM_MAGIC, 1, 0x0099, 1, 0, 10)
        with pytest.raises(ValueError, match="Unsupported mic codec ID"):
            unpack_mic_frame(header_bytes + b"\x00" * 10)

    def test_unpack_payload_len_mismatch_raises(self):
        """Declared payload length not matching actual buffer length raises ValueError."""
        header_bytes = struct.pack(">IHHQII", AITM_MAGIC, 1, CODEC_RAW_PCM, 1, 0, 100)
        with pytest.raises(ValueError, match="Mic framing payload length mismatch"):
            unpack_mic_frame(header_bytes + b"\x00" * 50)  # Only 50 bytes provided

    def test_unpack_oversized_payload_raises(self):
        """Payload exceeding 64KB raises ValueError."""
        header_bytes = struct.pack(">IHHQII", AITM_MAGIC, 1, CODEC_RAW_PCM, 1, 0, 70000)
        with pytest.raises(ValueError, match="Oversized mic audio payload"):
            unpack_mic_frame(header_bytes + b"\x00" * 70000)

    def test_unpack_inbound_audio_frame_fallback_raw_pcm(self):
        """Legacy raw PCM audio without AITM magic is passed through cleanly."""
        raw_pcm = b"\x00\x00\x10\x27" * 50  # 200 bytes raw PCM
        hdr, payload = unpack_inbound_audio_frame(raw_pcm)
        assert hdr is None
        assert payload == raw_pcm

    def test_is_mic_frame_detection(self):
        """is_mic_frame accurately detects AITM magic prefix."""
        assert is_mic_frame(b"AITM\x00\x01\x00\x01") is True
        assert is_mic_frame(b"AITU\x00\x01\x00\x01") is False
        assert is_mic_frame(b"RIFF\x00\x00\x00\x00") is False
        assert is_mic_frame(b"") is False


# ============================================================================
# 2. Cognitive Commit Boundary and Transaction Isolation Tests
# ============================================================================

class TestCognitiveCommitBoundary:
    """Tests for commit_cognitive_turn_atomic, cancellation semantics, and latency_breakdown_json."""

    @pytest.mark.asyncio
    async def test_commit_cognitive_turn_atomic_persists_turn_without_telemetry_in_latency_json(self):
        """Atomic turn persistence creates ConversationSession if absent and inserts ConversationTurn without overloading latency_breakdown_json."""
        student_id = f"std_test_{uuid.uuid4().hex[:8]}"
        session_id = f"sess_test_{uuid.uuid4().hex[:8]}"
        turn_id = f"turn_test_{uuid.uuid4().hex[:8]}"

        # First, ensure student exists in DB
        from backend.app.db.session import async_session_maker
        async with async_session_maker() as session:
            student = Student(
                id=student_id,
                nickname="CognitiveStudent",
                education_level="school",
                grade_or_year=10,
                preferred_language="en-IN",
                recovery_code_hash="mock_hash",
            )
            session.add(student)
            await session.commit()

        # Invoke commit_cognitive_turn_atomic without latency_breakdown
        await commit_cognitive_turn_atomic(
            student_id=student_id,
            session_id=session_id,
            turn_id=turn_id,
            user_message="Explain inertia.",
            agent_response="Inertia is the resistance of an object to changes in its state of motion.",
            spoken_response="Inertia is the resistance of an object to changes in its motion.",
            agent_name="TeacherAgent",
            intent="DIRECT_TEACHING",
            turn_gen_id=3,
            interrupted=False,
            played_ms=1250.0,
        )

        # Verify database records
        async with async_session_maker() as session:
            turn = await session.get(ConversationTurn, turn_id)
            assert turn is not None
            assert turn.session_id == session_id
            assert turn.student_id == student_id
            assert turn.role == "tutor"
            assert turn.agent_name == "TeacherAgent"
            assert turn.user_input == "Explain inertia."
            assert "Inertia" in turn.agent_response
            assert turn.spoken_response is not None

            # Correction 2: Verify latency_breakdown_json does NOT contain interruption/playback telemetry
            assert turn.latency_breakdown_json is None

    @pytest.mark.asyncio
    async def test_legitimate_latency_breakdown_json_preserved(self):
        """Legitimate latency timing measurements passed to commit_cognitive_turn_atomic are preserved as valid JSON."""
        student_id = f"std_test_{uuid.uuid4().hex[:8]}"
        session_id = f"sess_test_{uuid.uuid4().hex[:8]}"
        turn_id = f"turn_test_{uuid.uuid4().hex[:8]}"

        from backend.app.db.session import async_session_maker
        async with async_session_maker() as session:
            student = Student(
                id=student_id,
                nickname="LatencyStudent",
                education_level="school",
                grade_or_year=10,
                preferred_language="en-IN",
                recovery_code_hash="mock_hash",
            )
            session.add(student)
            await session.commit()

        latency_data = {
            "stt_latency_ms": 145.2,
            "llm_latency_ms": 420.0,
            "tts_first_chunk_ms": 65.8,
        }

        await commit_cognitive_turn_atomic(
            student_id=student_id,
            session_id=session_id,
            turn_id=turn_id,
            user_message="Define momentum.",
            agent_response="Momentum is mass times velocity.",
            spoken_response="Momentum is mass times velocity.",
            agent_name="TeacherAgent",
            intent="DIRECT_TEACHING",
            latency_breakdown=latency_data,
        )

        async with async_session_maker() as session:
            turn = await session.get(ConversationTurn, turn_id)
            assert turn is not None
            assert turn.latency_breakdown_json is not None
            parsed_latency = json.loads(turn.latency_breakdown_json)
            assert parsed_latency == latency_data
            # Confirm no interruption fields leaked into latency JSON
            assert "turn_gen_id" not in parsed_latency
            assert "interrupted" not in parsed_latency
            assert "played_ms" not in parsed_latency

    @pytest.mark.asyncio
    async def test_cancellation_during_commit_settles_and_propagates_cancelled_error(self):
        """Correction 1: Cancellation during _execute_cognitive_turn commit awaits commit settlement, preserves DB, and re-raises original CancelledError."""
        student_id = f"std_test_{uuid.uuid4().hex[:8]}"
        session_id = f"sess_test_{uuid.uuid4().hex[:8]}"
        turn_id = f"turn_test_{uuid.uuid4().hex[:8]}"

        from backend.app.db.session import async_session_maker
        async with async_session_maker() as session:
            student = Student(
                id=student_id,
                nickname="CancelStudent",
                education_level="school",
                grade_or_year=10,
                preferred_language="en-IN",
                recovery_code_hash="mock_hash",
            )
            session.add(student)
            await session.commit()

        commit_started = asyncio.Event()
        commit_release = asyncio.Event()
        real_commit = commit_cognitive_turn_atomic

        async def delayed_commit(**kwargs):
            commit_started.set()
            await commit_release.wait()
            return await real_commit(**kwargs)

        mock_ws = MagicMock()
        mock_ws.client_state = WebSocketState.CONNECTED
        mock_ws.send_text = AsyncMock()
        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "final_response": "Commit must succeed even under cancellation.",
            "speech_text": "Commit must succeed.",
            "workflow": "DIRECT_TEACHING",
            "current_agent": "TeacherAgent",
        })

        with (
            patch("backend.app.api.routes.voice.create_agent_graph", return_value=mock_graph),
            patch("backend.app.api.routes.voice.commit_cognitive_turn_atomic", side_effect=delayed_commit),
        ):
            turn_task = asyncio.create_task(
                _execute_cognitive_turn(
                    student_id=student_id,
                    session_id=session_id,
                    turn_id=turn_id,
                    turn_gen_id=1,
                    user_message="Testing cancellation safety.",
                    websocket=mock_ws,
                    tts_adapter=None,
                    llm_service=MagicMock(),
                    get_active_turn_fn=lambda: turn_id,
                    get_active_gen_fn=lambda: 1,
                    tts_out_queue=asyncio.Queue(),
                    start_tts_sender_fn=lambda: None,
                )
            )
            await commit_started.wait()
            turn_task.cancel("barge_in_reason_123")
            await asyncio.sleep(0.01)
            commit_release.set()

            with pytest.raises(asyncio.CancelledError) as exc_info:
                await turn_task
            assert "barge_in_reason_123" in str(exc_info.value)

        # Outbound TutorResponseReadyEvent must NOT have been sent after cancellation
        mock_ws.send_text.assert_not_called()

        # Verify commit settled safely in DB despite parent task cancellation
        async with async_session_maker() as session:
            turn = await session.get(ConversationTurn, turn_id)
            assert turn is not None
            assert turn.user_input == "Testing cancellation safety."
            assert turn.latency_breakdown_json is None

    @pytest.mark.asyncio
    async def test_commit_failure_during_cancellation_propagates_exception(self):
        """Correction 1: If commit_cognitive_turn_atomic fails while parent is cancelled, the commit exception is retrieved and raised."""
        student_id = f"std_test_{uuid.uuid4().hex[:8]}"
        session_id = f"sess_test_{uuid.uuid4().hex[:8]}"
        turn_id = f"turn_test_{uuid.uuid4().hex[:8]}"

        from backend.app.db.session import async_session_maker
        async with async_session_maker() as session:
            session.add(Student(
                id=student_id,
                nickname="FailCommitStudent",
                education_level="school",
                grade_or_year=10,
                preferred_language="en-IN",
                recovery_code_hash="mock_hash",
            ))
            await session.commit()

        commit_started = asyncio.Event()
        commit_release = asyncio.Event()
        simulated_db_error = RuntimeError("Simulated DB connection lost during commit")

        async def failing_commit(**kwargs):
            commit_started.set()
            await commit_release.wait()
            raise simulated_db_error

        mock_ws = MagicMock()
        mock_ws.client_state = WebSocketState.CONNECTED
        mock_ws.send_text = AsyncMock()
        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "final_response": "Answer",
            "speech_text": "Answer",
            "workflow": "DIRECT_TEACHING",
            "current_agent": "TeacherAgent",
        })

        with (
            patch("backend.app.api.routes.voice.create_agent_graph", return_value=mock_graph),
            patch("backend.app.api.routes.voice.commit_cognitive_turn_atomic", side_effect=failing_commit),
        ):
            turn_task = asyncio.create_task(
                _execute_cognitive_turn(
                    student_id=student_id,
                    session_id=session_id,
                    turn_id=turn_id,
                    turn_gen_id=1,
                    user_message="Failing commit query",
                    websocket=mock_ws,
                    tts_adapter=None,
                    llm_service=MagicMock(),
                    get_active_turn_fn=lambda: turn_id,
                    get_active_gen_fn=lambda: 1,
                    tts_out_queue=asyncio.Queue(),
                    start_tts_sender_fn=lambda: None,
                )
            )
            await commit_started.wait()
            turn_task.cancel()
            await asyncio.sleep(0.01)
            commit_release.set()

            with pytest.raises(RuntimeError, match="Simulated DB connection lost"):
                await turn_task

    @pytest.mark.asyncio
    async def test_repeated_cancellation_does_not_abort_commit_or_close_session_early(self):
        """Correction 1: Repeated cancellations during commit cannot abort the commit or close the DB session before transaction settlement."""
        student_id = f"std_test_{uuid.uuid4().hex[:8]}"
        session_id = f"sess_test_{uuid.uuid4().hex[:8]}"
        turn_id = f"turn_test_{uuid.uuid4().hex[:8]}"

        from backend.app.db.session import async_session_maker
        async with async_session_maker() as session:
            session.add(Student(
                id=student_id,
                nickname="RepeatCancelStudent",
                education_level="school",
                grade_or_year=10,
                preferred_language="en-IN",
                recovery_code_hash="mock_hash",
            ))
            await session.commit()

        lifecycle_events = []
        commit_started = asyncio.Event()
        commit_release = asyncio.Event()
        real_session_maker = async_session_maker

        class TrackedTx:
            def __init__(self, inner_tx):
                self._inner = inner_tx

            async def __aenter__(self):
                lifecycle_events.append("tx_begin")
                return await self._inner.__aenter__()

            async def __aexit__(self, exc_type, exc, tb):
                commit_started.set()
                await commit_release.wait()
                res = await self._inner.__aexit__(exc_type, exc, tb)
                lifecycle_events.append("tx_settled")
                return res

        class TrackedSession:
            def __init__(self, inner_session):
                self._inner = inner_session

            async def __aenter__(self):
                lifecycle_events.append("session_open")
                await self._inner.__aenter__()
                return self

            async def __aexit__(self, exc_type, exc, tb):
                res = await self._inner.__aexit__(exc_type, exc, tb)
                lifecycle_events.append("session_closed")
                return res

            def begin(self):
                return TrackedTx(self._inner.begin())

            def __getattr__(self, item):
                return getattr(self._inner, item)

        def session_factory_spy():
            return TrackedSession(real_session_maker())

        mock_ws = MagicMock()
        mock_ws.client_state = WebSocketState.CONNECTED
        mock_ws.send_text = AsyncMock()
        mock_graph = MagicMock()
        mock_graph.ainvoke = AsyncMock(return_value={
            "final_response": "Persistent data survives repeated cancel calls.",
            "speech_text": "Persistent data survives.",
            "workflow": "DIRECT_TEACHING",
            "current_agent": "TeacherAgent",
        })

        async def _commit_proxy(**kwargs):
            with patch("backend.app.api.routes.voice.async_session_maker", side_effect=session_factory_spy):
                return await commit_cognitive_turn_atomic(**kwargs)

        with (
            patch("backend.app.api.routes.voice.create_agent_graph", return_value=mock_graph),
            patch("backend.app.api.routes.voice.commit_cognitive_turn_atomic", side_effect=_commit_proxy),
        ):
            task = asyncio.create_task(
                _execute_cognitive_turn(
                    student_id=student_id,
                    session_id=session_id,
                    turn_id=turn_id,
                    turn_gen_id=2,
                    user_message="Testing repeated cancellation.",
                    websocket=mock_ws,
                    tts_adapter=None,
                    llm_service=MagicMock(),
                    get_active_turn_fn=lambda: turn_id,
                    get_active_gen_fn=lambda: 2,
                    tts_out_queue=asyncio.Queue(),
                    start_tts_sender_fn=lambda: None,
                )
            )
            await commit_started.wait()
            # Issue repeated cancellations while commit transaction is open
            task.cancel("cancel_1")
            await asyncio.sleep(0)
            task.cancel("cancel_2")
            await asyncio.sleep(0)
            task.cancel("cancel_3")
            await asyncio.sleep(0.01)

            # Session MUST NOT be closed yet because tx has not settled
            assert "session_closed" not in lifecycle_events
            commit_release.set()

            with pytest.raises(asyncio.CancelledError):
                await task

        # Verify exact ordering: tx settled BEFORE session_closed
        assert lifecycle_events == ["session_open", "tx_begin", "tx_settled", "session_closed"]

        async with async_session_maker() as session:
            turn = await session.get(ConversationTurn, turn_id)
            assert turn is not None
            assert turn.user_input == "Testing repeated cancellation."

    @pytest.mark.asyncio
    async def test_no_duplicate_records_on_recommit_and_quiz_learner_memory_intact(self):
        """Correction 1: Re-committing with identical turn_id is idempotent and does not duplicate ConversationTurn, Quiz, or LearnerMemory rows."""
        student_id = f"std_test_{uuid.uuid4().hex[:8]}"
        session_id = f"sess_test_{uuid.uuid4().hex[:8]}"
        turn_id = f"turn_test_{uuid.uuid4().hex[:8]}"
        topic_id = f"topic_test_{uuid.uuid4().hex[:8]}"

        from backend.app.db.session import async_session_maker
        async with async_session_maker() as session:
            session.add(Student(
                id=student_id,
                nickname="IdempotencyStudent",
                education_level="school",
                grade_or_year=10,
                preferred_language="en-IN",
                recovery_code_hash="mock_hash",
            ))
            await session.commit()

            # Record learner misconception across two flushed updates and check idempotency
            await LearnerMemoryService.record_or_update_misconception(
                db=session,
                student_id=student_id,
                topic_id=topic_id,
                misconception_text="Confuses force with momentum",
                student_answer_text="Force is mv",
            )
            await session.flush()
            await LearnerMemoryService.record_or_update_misconception(
                db=session,
                student_id=student_id,
                topic_id=topic_id,
                misconception_text="Confuses force with momentum",
                student_answer_text="Force is mv",
            )
            await session.commit()

        # Initial commit
        await commit_cognitive_turn_atomic(
            student_id=student_id,
            session_id=session_id,
            turn_id=turn_id,
            user_message="Initial query.",
            agent_response="Initial answer.",
            spoken_response="Initial answer.",
            agent_name="TeacherAgent",
            intent="DIRECT_TEACHING",
        )

        # Idempotent re-commit with updated answer
        await commit_cognitive_turn_atomic(
            student_id=student_id,
            session_id=session_id,
            turn_id=turn_id,
            user_message="Initial query.",
            agent_response="Updated answer upon retry.",
            spoken_response="Updated answer.",
            agent_name="TeacherAgent",
            intent="DIRECT_TEACHING",
        )

        async with async_session_maker() as session:
            turns = (await session.execute(
                select(ConversationTurn).where(ConversationTurn.id == turn_id)
            )).scalars().all()
            assert len(turns) == 1
            assert turns[0].agent_response == "Updated answer upon retry."

            miscs = (await session.execute(
                select(StudentMisconception).where(
                    StudentMisconception.student_id == student_id,
                    StudentMisconception.topic_id == topic_id,
                )
            )).scalars().all()
            assert len(miscs) == 1
            assert miscs[0].occurrence_count == 2


# ============================================================================
# 3. WebSocket Session Ownership and Multi-Tab Isolation Tests
# ============================================================================

class TestWebSocketSessionOwnership:
    """Tests for session scoping per (student_id, session_id)."""

    @pytest.fixture
    def app_client(self):
        app = create_app()
        with TestClient(app) as client:
            app.state.stt_service = MockStreamingSTTAdapter()
            app.state.tts_service = MockStreamingTTSAdapter(chunk_duration_ms=50.0)
            orig_ws_connect = client.websocket_connect

            def _ws_connect_with_origin(url, *args, **kwargs):
                hdrs = dict(kwargs.pop("headers", None) or {})
                hdrs.setdefault("Origin", "http://localhost:5173")
                return orig_ws_connect(url, *args, headers=hdrs, **kwargs)

            client.websocket_connect = _ws_connect_with_origin
            yield client

    @patch("backend.app.api.routes.voice._authenticate_token", new_callable=AsyncMock)
    def test_duplicate_session_connection_rejected(self, mock_auth, app_client):
        """Connecting with identical (student_id, session_id) while active is rejected with WS 1008."""
        mock_auth.return_value = "std_dup_test"
        fixed_session_id = "sess_unique_001"

        with app_client.websocket_connect("/api/v1/voice/stream") as ws1:
            # Authenticate ws1
            ws1.send_json({"event_type": "auth", "token": "valid_token", "session_id": fixed_session_id})
            auth1 = ws1.receive_json()
            assert auth1["event_type"] == "auth_success"
            assert auth1["session_id"] == fixed_session_id

            # Attempt second connection ws2 with same session_id
            with pytest.raises(WebSocketDisconnect) as exc_info:
                with app_client.websocket_connect("/api/v1/voice/stream") as ws2:
                    ws2.send_json({"event_type": "auth", "token": "valid_token", "session_id": fixed_session_id})
                    msg = ws2.receive_json()
                    assert msg["event_type"] == "auth_error"
                    assert "Duplicate connection" in msg["message"]
                    ws2.receive_text()  # Triggers WebSocketDisconnect

            assert exc_info.value.code == 1008

    @patch("backend.app.api.routes.voice._authenticate_token", new_callable=AsyncMock)
    def test_multi_tab_different_session_id_allowed(self, mock_auth, app_client):
        """Connecting multiple tabs with different session_id for the same student succeeds concurrently."""
        mock_auth.return_value = "std_multitab_test"

        with app_client.websocket_connect("/api/v1/voice/stream") as ws_tab1:
            ws_tab1.send_json({"event_type": "auth", "token": "valid_token", "session_id": "sess_tab_physics"})
            auth1 = ws_tab1.receive_json()
            assert auth1["event_type"] == "auth_success"
            assert auth1["session_id"] == "sess_tab_physics"

            with app_client.websocket_connect("/api/v1/voice/stream") as ws_tab2:
                ws_tab2.send_json({"event_type": "auth", "token": "valid_token", "session_id": "sess_tab_math"})
                auth2 = ws_tab2.receive_json()
                assert auth2["event_type"] == "auth_success"
                assert auth2["session_id"] == "sess_tab_math"

                # Both sockets remain active and healthy
                ws_tab1.send_json({"event_type": "ping"})
                pong1 = ws_tab1.receive_json()
                assert pong1["event_type"] == "pong"

                ws_tab2.send_json({"event_type": "ping"})
                pong2 = ws_tab2.receive_json()
                assert pong2["event_type"] == "pong"


# ============================================================================
# 4. Full-Duplex End-to-End Orchestration Tests
# ============================================================================

class TestFullDuplexOrchestration:
    """Tests for end-to-end voice session: mic frames -> STT -> Graph -> DB -> TTS frames."""

    @pytest.fixture
    def full_app_client(self):
        app = create_app()
        # Mock STT yielding partial -> final -> completed
        stt = MockStreamingSTTAdapter(
            final_transcript="What is Newton's second law of motion?",
            partial_transcripts=["What is", "What is Newton's second law"],
        )
        tts = MockStreamingTTSAdapter(chunk_duration_ms=50.0)
        from backend.app.services.llm_service import LLMResponse, TokenUsage
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(return_value=LLMResponse(
            content="Newton's second law states that Force is equal to mass times acceleration: F = ma.",
            model="gemini-mock",
            usage=TokenUsage(total_tokens=25),
            latency_ms=10.0,
        ))
        with TestClient(app) as client:
            app.state.llm_service = mock_llm
            app.state.stt_service = stt
            app.state.tts_service = tts
            orig_ws_connect = client.websocket_connect

            def _ws_connect_with_origin(url, *args, **kwargs):
                hdrs = dict(kwargs.pop("headers", None) or {})
                hdrs.setdefault("Origin", "http://localhost:5173")
                return orig_ws_connect(url, *args, headers=hdrs, **kwargs)

            client.websocket_connect = _ws_connect_with_origin
            yield client

    @patch("backend.app.api.routes.voice._authenticate_token", new_callable=AsyncMock)
    def test_session_config_query_and_flag(self, mock_auth, full_app_client):
        """Client can request SessionConfigEvent via query parameter or ClientGetConfigEvent."""
        mock_auth.return_value = "std_config_test"

        # 1. Via query param ?config=true
        with full_app_client.websocket_connect("/api/v1/voice/stream?config=true") as ws:
            ws.send_json({"event_type": "auth", "token": "valid_token"})
            auth_msg = ws.receive_json()
            assert auth_msg["event_type"] == "auth_success"
            cfg_msg = ws.receive_json()
            assert cfg_msg["event_type"] == "session_config"
            assert cfg_msg["sample_rate"] == 16000
            assert cfg_msg["inbound_protocol"] == "AITM_v1"
            assert cfg_msg["outbound_protocol"] == "AITU_v1"

        # 2. Via ClientGetConfigEvent
        with full_app_client.websocket_connect("/api/v1/voice/stream") as ws:
            ws.send_json({"event_type": "auth", "token": "valid_token"})
            ws.receive_json()  # auth_success

            ws.send_json({"event_type": "get_config"})
            cfg_msg = ws.receive_json()
            assert cfg_msg["event_type"] == "session_config"
            assert cfg_msg["sample_rate"] == 16000

    @patch("backend.app.api.routes.voice._authenticate_token", new_callable=AsyncMock)
    def test_full_duplex_mic_to_stt_to_graph_to_tts_stream(self, mock_auth, full_app_client):
        """Full cognitive turn: Inbound AITM mic frames produce STT transcripts, tutor response, and outbound AITU frames."""
        mock_auth.return_value = "std_e2e_student"
        turn_id = "turn_e2e_001"
        session_id = "sess_e2e_001"

        # Ensure student exists
        from backend.app.db.session import async_session_maker
        async def _seed():
            async with async_session_maker() as session:
                st = await session.get(Student, "std_e2e_student")
                if not st:
                    st = Student(
                        id="std_e2e_student",
                        nickname="E2EStudent",
                        education_level="school",
                        grade_or_year=9,
                        preferred_language="en-IN",
                        recovery_code_hash="mock_hash",
                    )
                    session.add(st)
                    await session.commit()
        asyncio.run(_seed())

        with full_app_client.websocket_connect("/api/v1/voice/stream") as ws:
            ws.send_json({"event_type": "auth", "token": "valid_token", "session_id": session_id})
            auth_msg = ws.receive_json()
            assert auth_msg["event_type"] == "auth_success"

            # 1. Start audio turn
            ws.send_json({
                "event_type": "start_turn",
                "turn_id": turn_id,
                "session_id": session_id,
                "sample_rate": 16000,
            })

            # 2. Send 24-byte framed AITM microphone frames
            pcm_chunk = b"\x00\x00\x10\x27" * 400  # 1600 bytes PCM (~50ms)
            for seq in range(1, 4):
                mic_hdr = MicFrameHeader(
                    magic=AITM_MAGIC,
                    version=1,
                    codec_id=CODEC_RAW_PCM,
                    turn_gen_id=1,
                    sequence_number=seq,
                    payload_len=len(pcm_chunk),
                )
                ws.send_bytes(pack_mic_frame(mic_hdr, pcm_chunk))

            # 3. Client concludes speech
            ws.send_json({
                "event_type": "end_turn",
                "turn_id": turn_id,
                "session_id": session_id,
            })

            # 4. Receive STT streaming events: partial -> final -> completed
            received_events = []
            tutor_ready_event = None
            first_audio_frame = None

            for _ in range(30):
                msg = ws.receive()
                if "text" in msg:
                    evt = json.loads(msg["text"])
                    print("RECEIVED TEXT EVENT:", evt.get("event_type"), evt)
                    received_events.append(evt.get("event_type"))
                    if evt.get("event_type") == "tutor_response_ready":
                        tutor_ready_event = evt
                    elif evt.get("event_type") in ("tts_stream_completed", "stream_warning"):
                        break
                elif "bytes" in msg:
                    print("RECEIVED BINARY FRAME:", len(msg["bytes"]), "bytes")
                    if first_audio_frame is None:
                        first_audio_frame = msg["bytes"]

            # Assert STT sequence
            assert "stt_partial" in received_events
            assert "stt_final" in received_events
            assert "stt_completed" in received_events

            # Assert TutorResponseReadyEvent was emitted
            assert tutor_ready_event is not None
            assert tutor_ready_event["turn_id"] == turn_id
            assert tutor_ready_event["session_id"] == session_id
            assert tutor_ready_event["turn_gen_id"] == 1
            assert len(tutor_ready_event["response_text"]) > 0

            # Assert outbound binary audio frames received with 32-byte header
            assert first_audio_frame is not None
            hdr, pcm = unpack_audio_frame(first_audio_frame)
            assert hdr.magic == AITU_MAGIC
            assert hdr.turn_gen_id == 1
            assert hdr.codec_id == CODEC_RAW_PCM
            assert len(pcm) == hdr.payload_len

            # 5. Client acknowledges speaker playback completion
            ws.send_json({
                "event_type": "client_playback_completed",
                "turn_id": turn_id,
                "session_id": session_id,
                "turn_gen_id": 1,
                "total_played_ms": 250.0,
            })

            # Send ping to ensure server processed ClientPlaybackCompleted before closing
            ws.send_json({"event_type": "ping"})
            pong = ws.receive_json()
            assert pong["event_type"] == "pong"

        # 6. Verify ConversationTurn persisted without polluting latency_breakdown_json
        async def _verify_db():
            async with async_session_maker() as session:
                turn_row = await session.get(ConversationTurn, turn_id)
                assert turn_row is not None
                assert turn_row.latency_breakdown_json is None
        asyncio.run(_verify_db())

    @patch("backend.app.api.routes.voice._authenticate_token", new_callable=AsyncMock)
    def test_barge_in_during_tutor_speaking_cancels_and_fences(self, mock_auth, full_app_client):
        """Student barge-in during speech synthesis halts TTS output, emits AudioStreamCancelled, and preserves DB."""
        mock_auth.return_value = "std_barge_student"
        turn_id = "turn_barge_001"
        session_id = "sess_barge_001"

        with full_app_client.websocket_connect("/api/v1/voice/stream") as ws:
            ws.send_json({"event_type": "auth", "token": "valid_token", "session_id": session_id})
            ws.receive_json()  # auth_success

            # Start synthesis
            ws.send_json({
                "event_type": "client_synthesize",
                "turn_id": turn_id,
                "session_id": session_id,
                "text": "This is a detailed explanation of Newton's third law of motion.",
            })

            # Wait for first binary frame
            first_frame_seen = False
            while not first_frame_seen:
                msg = ws.receive()
                if "bytes" in msg:
                    first_frame_seen = True

            # Send student barge-in interruption
            ws.send_json({
                "event_type": "client_barge_in",
                "turn_id": turn_id,
                "session_id": session_id,
                "reason": "student_interrupting",
            })

            # Expect AudioStreamCancelled event
            cancelled_event = None
            for _ in range(15):
                msg = ws.receive()
                if "text" in msg:
                    parsed = json.loads(msg["text"])
                    if parsed.get("event_type") == "tts_stream_cancelled":
                        cancelled_event = parsed
                        break

            assert cancelled_event is not None
            assert cancelled_event["event_type"] == "tts_stream_cancelled"
            assert cancelled_event["turn_id"] == turn_id
            assert cancelled_event["reason"] == "student_interrupting"
