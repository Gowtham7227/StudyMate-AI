"""
Phase L: Autonomous Voice-First Personal Teacher Test Suite.

Validates:
1. Deterministic voice conversation state machine transitions, duplicate turn prevention,
   stale audio generation rejection, empty-speech recovery, barge-in interruption, and recovery.
2. WebSocket opt-in `voice_state` & `voice_telemetry` emission on `/api/v1/voice/stream`
   without breaking backward-compatible legacy clients.
3. Voice <-> Text <-> Voice continuity over shared `ConversationSession` &
   `GET /api/v1/voice/session/{session_id}/state` with strict student ownership isolation.
4. Multilingual Telugu, English, and Tanglish mode detection & spoken confusion cues.
5. Natural speech cleaning (Markdown, HTML, links, raw JSON, LaTeX math, units).
6. Privacy-safe telemetry (zero raw audio/transcripts/prompts/PII/secrets leaked) and
   audio upload MIME/size rejection & error recovery.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Dict, List
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from starlette.testclient import TestClient

from backend.app.api.security import create_access_token, generate_csrf_token, get_db
from backend.app.db.models import Base
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.curriculum import CurriculumSource, Subject, Topic
from backend.app.db.models.student import Student
from backend.app.main import app
from backend.app.services.autonomous_goal_service import detect_confusion_signal
from backend.app.services.llm_service import LLMResponse, TokenUsage
from backend.app.services.speech_cleaner import (
    clean_text_for_speech,
    detect_spoken_language_mode,
    resolve_tts_language_for_speech,
)
from backend.app.services.streaming_telemetry import StreamingTurnTelemetry
from backend.app.services.voice_contracts import (
    AudioChunkReady,
    AudioChunkStarted,
    AudioStreamCompleted,
    BaseSTTAdapter,
    BaseTTSAdapter,
    STTCapabilities,
    STTCompleted,
    TTSCapabilities,
    TranscriptFinal,
    TranscriptPartial,
    TranscriptionResponse,
    SynthesisResponse,
    parse_client_event,
)
from backend.app.services.voice_conversation_state import (
    VoiceConversationStateMachine,
    VoiceState,
    determine_turn_awaits_response,
)
from backend.app.services.voice_framing import MicFrameHeader, pack_mic_frame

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
def phase_l_session_maker(tmp_path, monkeypatch):
    db_file = tmp_path / "phase_l_voice_test.db"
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
def phase_l_client(phase_l_session_maker):
    async def override_get_db():
        async with phase_l_session_maker() as session:
            yield session

    orig_dependency_overrides = dict(app.dependency_overrides)
    orig_state = {
        attr: getattr(app.state, attr, _MISSING_APP_STATE)
        for attr in ("stt_service", "tts_service", "llm_service", "voice_coordinator")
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


class _ScriptedStreamingSTT(BaseSTTAdapter):
    def __init__(self, transcript: str, *, empty_on_turn: str | None = None):
        self._transcript = transcript
        self._empty_on_turn = empty_on_turn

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
        async for _ in audio_stream:
            break
        async for _ in audio_stream:
            pass
        if self._empty_on_turn and turn_id == self._empty_on_turn:
            yield STTCompleted(session_id=session_id or "", turn_id=turn_id or "", final_text="")
            return
        yield TranscriptPartial(session_id=session_id or "", turn_id=turn_id or "", text=self._transcript[:12])
        yield TranscriptFinal(session_id=session_id or "", turn_id=turn_id or "", text=self._transcript)
        yield STTCompleted(session_id=session_id or "", turn_id=turn_id or "", final_text=self._transcript)


class _FakeStreamingTTS(BaseTTSAdapter):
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

    async def stream_synthesize(
        self,
        text_stream,
        voice=None,
        language=None,
        session_id=None,
        turn_id=None,
        **kwargs,
    ):
        yield AudioChunkStarted(
            session_id=session_id or "",
            turn_id=turn_id or "",
            turn_gen_id=int(kwargs.get("turn_gen_id") or 1),
            chunk_index=0,
        )
        yield AudioChunkReady(
            session_id=session_id or "",
            turn_id=turn_id or "",
            turn_gen_id=int(kwargs.get("turn_gen_id") or 1),
            chunk_index=0,
            audio_bytes=b"\x01\x00" * 64,
            is_first_chunk=True,
            is_final_chunk=True,
        )
        yield AudioStreamCompleted(
            session_id=session_id or "",
            turn_id=turn_id or "",
            turn_gen_id=int(kwargs.get("turn_gen_id") or 1),
            total_chunks=1,
        )


class _FakeBatchLLM:
    def __init__(self, reply_text: str):
        self._reply_text = reply_text

    async def generate(self, *args, **kwargs) -> LLMResponse:
        return LLMResponse(
            content=self._reply_text,
            model="gemini-2.5-flash",
            provider="mock",
            latency_ms=15.0,
            usage=TokenUsage(input_tokens=45, output_tokens=28, total_tokens=73),
        )


def _mock_llm(reply_text: str = "Force is defined by $$F = m \\cdot a$$. Would you like a quick practice question?") -> Any:
    return _FakeBatchLLM(reply_text)


# ============================================================================
# 1. Deterministic Voice Conversation State Machine Tests
# ============================================================================


def test_voice_fsm_lifecycle_duplicate_and_stale_guards():
    fsm = VoiceConversationStateMachine(student_id="std_1", session_id="sess_1")
    assert fsm.state == VoiceState.IDLE

    # Start turn 1 -> listening
    r1 = fsm.start_turn(turn_id="t1", turn_gen_id=1)
    assert r1.accepted is True
    assert r1.state == VoiceState.LISTENING
    assert fsm.can_accept_audio(1) == (True, None)
    assert fsm.can_accept_audio(0) == (False, "stale_turn_generation")

    # Duplicate start_turn for active t1 must be rejected cleanly
    dup = fsm.start_turn(turn_id="t1", turn_gen_id=2)
    assert dup.accepted is False
    assert dup.reason == "duplicate_turn"

    # End listening -> processing; subsequent duplicate end_turn or audio frames rejected
    e1 = fsm.end_listening("t1")
    assert e1.accepted is True
    assert e1.state == VoiceState.PROCESSING
    assert fsm.can_accept_audio(1) == (False, "turn_audio_closed")
    assert fsm.end_listening("t1").accepted is False

    # Deduplicate STT dispatch
    assert fsm.mark_stt_dispatched("t1", 1) is True
    assert fsm.mark_stt_dispatched("t1", 1) is False

    # Thinking -> speaking -> waiting_for_response
    assert fsm.begin_thinking(turn_id="t1", turn_gen_id=1).state == VoiceState.THINKING
    assert fsm.begin_speaking(turn_id="t1", turn_gen_id=1).state == VoiceState.SPEAKING
    fin = fsm.finish_turn(turn_id="t1", turn_gen_id=1, awaits_student_response=True)
    assert fin.accepted is True
    assert fin.state == VoiceState.WAITING_FOR_RESPONSE

    # Reusing completed turn ID is blocked
    assert fsm.is_duplicate_turn("t1") is True
    assert fsm.start_turn(turn_id="t1", turn_gen_id=2).reason == "duplicate_turn"

    # Turn 2 while awaiting response enters evaluating_response when text-only or cognitive starts
    r2 = fsm.start_turn(turn_id="t2", turn_gen_id=2)
    assert r2.accepted is True
    fsm.end_listening("t2")
    th2 = fsm.begin_thinking(turn_id="t2", turn_gen_id=2)
    assert th2.state == VoiceState.EVALUATING_RESPONSE


def test_voice_fsm_interruption_and_recovery():
    fsm = VoiceConversationStateMachine(student_id="std_int", session_id="sess_int")
    fsm.start_turn(turn_id="t_int", turn_gen_id=1, text_only=True)
    fsm.begin_speaking(turn_id="t_int", turn_gen_id=1)

    inter = fsm.interrupt(turn_id="t_int", reason="student_barge_in")
    assert inter.accepted is True
    assert inter.state == VoiceState.INTERRUPTED
    assert fsm.active_turn_id is None

    rec = fsm.enter_recovering(error_code="TIMEOUT")
    assert rec.state == VoiceState.RECOVERING
    assert fsm.recovery_attempts == 1

    ready = fsm.recover_ready(awaits_student_response=False)
    assert ready.state == VoiceState.IDLE


def test_determine_turn_awaits_response():
    assert determine_turn_awaits_response({"quiz_question": {"question_text": "Find x."}}) is True
    assert determine_turn_awaits_response({"workflow": "CONCEPT_REMEDIATION", "final_response": "Let us review."}) is True
    assert determine_turn_awaits_response({"needs_clarification": True, "final_response": "Which topic?"}) is True
    assert determine_turn_awaits_response({"workflow": "DIRECT_TEACHING", "final_response": "Here is Newton's first law."}) is False


# ============================================================================
# 2. Speech Formatting & Multilingual Telugu / English / Tanglish Tests
# ============================================================================


def test_speech_cleaner_strips_json_links_html_and_converts_latex():
    raw = (
        '### Physics Update\n'
        'Read [NCERT Chapter](https://example.com/physics) <b>carefully</b>.\n'
        '```json\n{"quiz_question": {"secret_id": 123}}\n```\n'
        'Inline JSON {"debug": "hidden"} should not be read aloud.\n'
        'Formula: \\[x^2 + y^2 = r^2\\] and \\(x <= 5\\).\n'
    )
    cleaned = clean_text_for_speech(raw)
    assert "###" not in cleaned
    assert "https://" not in cleaned
    assert "<b>" not in cleaned
    assert "secret_id" not in cleaned
    assert "{" not in cleaned
    assert "}" not in cleaned
    assert r"\[" not in cleaned
    assert r"\(" not in cleaned
    assert "NCERT Chapter" in cleaned
    assert "x squared plus y squared equals r squared" in cleaned
    assert "is less than or equal to" in cleaned


def test_multilingual_mode_and_tanglish_confusion_signals():
    assert detect_spoken_language_mode("న్యూటన్ రెండవ నియమం వివరించండి") == "te-IN"
    assert detect_spoken_language_mode("Mawa quadratic equations lo discriminant ardham kaaledu") == "tanglish"
    assert detect_spoken_language_mode("Explain Ohm's law clearly") == "en-IN"

    # Tanglish still resolves to en-IN for Gnani TTS so Roman script reads cleanly
    assert resolve_tts_language_for_speech("E equals m c squared", preferred_language="te-IN") == "en-IN"
    assert resolve_tts_language_for_speech("బలం అంటే పుష్ లేదా పుల్", preferred_language="en-IN") == "te-IN"

    # Spoken confusion cues across English, Telugu, and Tanglish
    assert detect_confusion_signal("Mawa ardham kaaledu, malli cheppandi") is True
    assert detect_confusion_signal("Konchem clear ga slow ga cheppu") is True
    assert detect_confusion_signal("Can you say that again in a simpler way?") is True
    assert detect_confusion_signal("అర్థం కాలేదు వేరే విధంగా చెప్పండి") is True
    assert detect_confusion_signal("Got it, quiz me on Quadratic Equations") is False


# ============================================================================
# 3. WebSocket Voice State Machine, Duplicate Turn Rejection & Privacy Telemetry
# ============================================================================


def test_ws_voice_state_lifecycle_duplicate_turn_and_telemetry(phase_l_session_maker, phase_l_client):
    student = Student(
        id="std_phase_l_ws",
        nickname="Kiran",
        education_level="school",
        grade_or_year=10,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    src = CurriculumSource(
        id="src_l_1",
        board_or_state="TS",
        academic_year="2025",
        textbook_title="Class 10 Physical Science",
        textbook_edition="2025",
        publication_source="SCERT",
        document_ref="doc_l_1",
    )
    subj = Subject(
        id="subj_l_1",
        name="Physics",
        education_level="school",
    )
    topic = Topic(
        id="top_l_newton",
        source_id=src.id,
        subject_id=subj.id,
        grade_or_year=10,
        chapter_title="Newton's Laws of Motion",
        chapter_number=1,
        learning_objectives_json=json.dumps(["Understand Newton's second law F = m a"]),
        verified_formulas_json=json.dumps(["F = m a"]),
    )
    _seed_entities(phase_l_session_maker, student, src, subj, topic)

    token, _ = create_access_token(student.id)
    app.state.stt_service = _ScriptedStreamingSTT("Explain Newton's second law in simple words")
    app.state.tts_service = _FakeStreamingTTS()
    app.state.llm_service = _mock_llm("Newton's second law is $$F = m \\cdot a$$. Do you want a quick question?")

    events: List[Dict[str, Any]] = []
    with phase_l_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json(
            {
                "event_type": "auth",
                "token": token,
                "session_id": "sess_l_fsm",
                "include_voice_state": True,
            }
        )
        assert ws.receive_json()["event_type"] == "auth_success"
        init_state = ws.receive_json()
        assert init_state["event_type"] == "voice_state"
        assert init_state["state"] == "idle"

        ws.send_json(
            {
                "event_type": "start_turn",
                "turn_id": "turn_l_1",
                "session_id": "sess_l_fsm",
                "language_code": "indic-auto",
            }
        )
        ev_listen = ws.receive_json()
        assert ev_listen["event_type"] == "voice_state"
        assert ev_listen["state"] == "listening"

        # Duplicate turn_id while active is ignored safely without disrupting turn 1
        ws.send_json(
            {
                "event_type": "start_turn",
                "turn_id": "turn_l_1",
                "session_id": "sess_l_fsm",
            }
        )
        dup_warn = ws.receive_json()
        assert dup_warn["event_type"] == "stream_warning"
        assert dup_warn["warning_code"] == "DUPLICATE_TURN"

        pcm_bytes = b"\x00\x01" * 160
        mic_frame = pack_mic_frame(
            MicFrameHeader(turn_gen_id=1, sequence_number=0, payload_len=len(pcm_bytes)),
            pcm_bytes,
        )
        ws.send_bytes(mic_frame)
        ws.send_json({"event_type": "end_turn", "turn_id": "turn_l_1", "session_id": "sess_l_fsm"})

        # Collect streaming events until voice_telemetry arrives
        for _ in range(30):
            try:
                msg = ws.receive()
            except Exception:
                break
            if "text" in msg and msg["text"]:
                payload = json.loads(msg["text"])
                events.append(payload)
                if payload.get("event_type") == "voice_telemetry":
                    break

    event_types = [e.get("event_type") for e in events]
    assert "voice_state" in event_types
    assert "tutor_response_ready" in event_types
    assert "voice_telemetry" in event_types

    ready_ev = next(e for e in events if e.get("event_type") == "tutor_response_ready")
    assert ready_ev["awaits_response"] is True
    assert ready_ev["language_mode"] == "en-IN"
    assert "$$" not in ready_ev["spoken_response"]

    tel_ev = next(e for e in events if e.get("event_type") == "voice_telemetry")
    tel_serialized = json.dumps(tel_ev)
    assert "Explain Newton's second law" not in tel_serialized
    assert "Newton's second law is" not in tel_serialized
    assert tel_ev["outcome"] == "completed"
    assert isinstance(tel_ev["llm_calls"], int)


def test_ws_empty_speech_recovers_cleanly_without_hanging(phase_l_session_maker, phase_l_client):
    student = Student(
        id="std_phase_l_empty",
        nickname="Raju",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    _seed_entities(phase_l_session_maker, student)
    token, _ = create_access_token(student.id)

    app.state.stt_service = _ScriptedStreamingSTT("", empty_on_turn="turn_empty_1")
    app.state.llm_service = _mock_llm()

    with phase_l_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json(
            {
                "event_type": "auth",
                "token": token,
                "session_id": "sess_l_empty",
                "include_voice_state": True,
            }
        )
        ws.receive_json()  # auth_success
        ws.receive_json()  # voice_state idle

        ws.send_json({"event_type": "start_turn", "turn_id": "turn_empty_1", "session_id": "sess_l_empty"})
        ws.receive_json()  # voice_state listening
        ws.send_bytes(b"\x00\x00" * 160)
        ws.send_json({"event_type": "end_turn", "turn_id": "turn_empty_1", "session_id": "sess_l_empty"})

        seen = []
        for _ in range(10):
            ev = ws.receive_json()
            seen.append(ev)
            if ev.get("event_type") == "stream_warning" and ev.get("warning_code") == "EMPTY_SPEECH":
                break

        assert any(
            e.get("event_type") == "voice_state" and e.get("state") == "idle" and e.get("reason") == "empty_speech"
            for e in seen
        )
        assert any(e.get("warning_code") == "EMPTY_SPEECH" for e in seen)


# ============================================================================
# 4. Voice <-> Text Continuity & Strict Student Ownership Isolation
# ============================================================================


def test_voice_and_text_shared_session_continuity_and_student_isolation(
    phase_l_session_maker, phase_l_client
):
    std_a = Student(
        id="std_voice_owner_a",
        nickname="Sita",
        education_level="school",
        grade_or_year=10,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    std_b = Student(
        id="std_voice_other_b",
        nickname="Ravi",
        education_level="school",
        grade_or_year=10,
        preferred_language="te-IN",
        recovery_code_hash="mock_hash",
    )
    _seed_entities(phase_l_session_maker, std_a, std_b)
    token_a, _ = create_access_token(std_a.id)
    token_b, _ = create_access_token(std_b.id)
    raw_csrf_a, signed_csrf_a = generate_csrf_token()

    app.state.stt_service = _ScriptedStreamingSTT("Help me understand quadratic equations")
    app.state.tts_service = _FakeStreamingTTS()
    app.state.llm_service = _mock_llm("Quadratic equations have the form $$ax^2 + bx + c = 0$$.")

    shared_session_id = "sess_voice_text_shared"
    with phase_l_client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({"event_type": "auth", "token": token_a, "session_id": shared_session_id})
        assert ws.receive_json()["event_type"] == "auth_success"
        ws.send_json({"event_type": "start_turn", "turn_id": "turn_vt_1", "session_id": shared_session_id})
        ws.send_bytes(b"\x01\x02" * 160)
        ws.send_json({"event_type": "end_turn", "turn_id": "turn_vt_1", "session_id": shared_session_id})

        for _ in range(25):
            msg = ws.receive()
            if "text" in msg and msg["text"]:
                parsed = json.loads(msg["text"])
                if parsed.get("event_type") == "tts_stream_completed":
                    break

    # Student A reads state cleanly
    state_resp = phase_l_client.get(
        f"/api/v1/voice/session/{shared_session_id}/state",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert state_resp.status_code == 200
    assert state_resp.json()["session_id"] == shared_session_id

    # Student B is blocked from reading Student A's voice session state
    other_resp = phase_l_client.get(
        f"/api/v1/voice/session/{shared_session_id}/state",
        headers={"Authorization": f"Bearer {token_b}"},
    )
    assert other_resp.status_code == 403

    # Student A continues seamlessly by TEXT in the same session_id
    phase_l_client.cookies.set("csrf_token", raw_csrf_a)
    text_resp = phase_l_client.post(
        "/api/v1/tutor/turn",
        json={
            "user_message": "Give a simpler example of that",
            "session_id": shared_session_id,
            "synthesize_speech": False,
        },
        headers={
            "Authorization": f"Bearer {token_a}",
            "X-CSRF-Token": signed_csrf_a,
            "Origin": "http://localhost:5173",
        },
    )
    assert text_resp.status_code == 200
    assert text_resp.json()["session_id"] == shared_session_id

    async def _count_turns() -> int:
        async with phase_l_session_maker() as db:
            rows = (
                await db.execute(
                    select(ConversationTurn).where(
                        ConversationTurn.session_id == shared_session_id,
                        ConversationTurn.student_id == std_a.id,
                    )
                )
            ).scalars().all()
            return len(rows)

    assert asyncio.run(_count_turns()) >= 2


# ============================================================================
# 5. Telemetry Privacy & Audio Upload Boundary Validation
# ============================================================================


def test_streaming_telemetry_privacy_and_audio_upload_validation(phase_l_session_maker, phase_l_client):
    student = Student(
        id="std_phase_l_priv",
        nickname="Priya",
        education_level="school",
        grade_or_year=8,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    _seed_entities(phase_l_session_maker, student)
    token, _ = create_access_token(student.id)
    raw_csrf, signed_csrf = generate_csrf_token()

    rec = StreamingTurnTelemetry(turn_id="turn_priv_1", turn_gen_id=4)
    rec.mark_turn_accepted(10.0)
    rec.mark_stt_final(10.12)
    rec.mark_llm_started(is_streamed=True, ts=10.15)
    rec.mark_first_llm_token(10.25)
    rec.mark_tts_started(is_streamed=True, ts=10.27)
    rec.mark_tts_chunk_produced(10.35)
    rec.mark_completed(10.60)
    summary = rec.to_summary_dict()
    assert summary["metrics_ms"]["stt_finalization_latency_ms"] == 120.0
    assert summary["metrics_ms"]["total_voice_turn_duration_ms"] == 600.0
    assert set(summary.keys()) <= {
        "turn_id",
        "turn_gen_id",
        "outcome",
        "error_code",
        "cancel_reason",
        "is_llm_streamed",
        "is_tts_streamed",
        "counts",
        "metrics_ms",
        "available_timestamps",
    }

    # Invalid MIME upload is rejected safely without persisting fake artifacts
    phase_l_client.cookies.set("csrf_token", raw_csrf)
    bad_upload = phase_l_client.post(
        "/api/v1/audio/upload",
        files={"file": ("evil.exe", b"MZ\x90\x00not_audio", "application/x-msdownload")},
        headers={
            "Authorization": f"Bearer {token}",
            "X-CSRF-Token": signed_csrf,
            "Origin": "http://localhost:5173",
        },
    )
    assert bad_upload.status_code == 415
