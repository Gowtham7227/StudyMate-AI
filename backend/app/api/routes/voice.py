"""
Low-Latency WebSocket Audio Gateway (/api/v1/voice/stream).
Provides bidirectional streaming audio communication, JWT connection authentication,
bounded audio buffering with explicit backpressure, turn fencing, and provider-independent
streaming orchestration.
"""

import asyncio
import contextlib
from dataclasses import dataclass
import datetime
import json
import logging
import threading
import uuid
from typing import Optional, Dict, Any, Callable, Tuple, List, Union, AsyncIterator, Awaitable

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends, HTTPException, status
from starlette.websockets import WebSocketState
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.session import (
    async_session_maker,
    get_session_dialect_name,
    supports_row_locking,
)
from backend.app.db.models.student import Student
from backend.app.db.models.token import RevokedToken
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.curriculum import Topic
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import Quiz, QuizQuestion, StudentAnswer, EvaluationResult
from backend.app.api.middleware import is_origin_allowed
from backend.app.api.rate_limiter import (
    RateLimiter,
    StudentRateLimiter,
    llm_provider_quota,
    resolve_client_ip,
    stt_provider_quota,
    tts_provider_quota,
)
from backend.app.api.routes.tutor import is_duplicate_answer_unique_violation
from backend.app.api.security import get_db, decode_access_token, get_current_student
from backend.app.config import format_client_error, make_correlation_id, normalize_origin, sanitize_error_for_log
from backend.app.services.voice_contracts import (
    parse_client_event,
    ClientAuthEvent,
    ClientGetConfigEvent,
    StartTurnEvent,
    EndTurnEvent,
    ClientBargeInEvent,
    ClientPingEvent,
    ClientPlaybackCompleted,
    ClientSynthesizeEvent,
    AuthSuccessEvent,
    AuthErrorEvent,
    PongEvent,
    StreamWarningEvent,
    TutorTextDeltaEvent,
    TutorResponseReadyEvent,
    VoiceStateEvent,
    VoiceTelemetryEvent,
    SessionConfigEvent,
    STTError,
    STTCompleted,
    AudioChunkStarted,
    AudioChunkReady,
    AudioChunkFailed,
    AudioStreamCompleted,
    AudioStreamCancelled,
    UnsupportedVoiceCapabilityException,
    STTException,
    STTTimeoutException,
    STTAuthenticationException,
    STTUnsupportedAudioException,
    STTRateLimitException,
    TTSException,
    TTSTimeoutException,
    TTSAuthenticationException,
    TTSRateLimitException,
)
from backend.app.services.voice_framing import (
    pack_audio_frame,
    unpack_audio_frame,
    AudioFrameHeader,
    extract_pcm_from_wav,
    unpack_inbound_audio_frame,
    MicFrameHeader,
    AITU_MAGIC,
    AITM_MAGIC,
    FRAME_MAGIC,
    FRAME_VERSION,
    HEADER_SIZE_BYTES,
    MIC_HEADER_SIZE_BYTES,
    CODEC_RAW_PCM,
    CODEC_WAV,
    FLAG_IS_FINAL_CHUNK,
    FLAG_IS_SENTENCE_END,
    FLAG_IS_FIRST_CHUNK,
)
from backend.app.agents.graph import create_agent_graph
from backend.app.agents.state import AgentState, WorkflowType
from backend.app.services.learner_memory_service import LearnerMemoryService
from backend.app.services.curriculum_service import CurriculumService
from backend.app.services.llm_service import supports_llm_streaming
from backend.app.services.multimodal_service import (
    should_persist_visual_evaluation_metrics,
    should_persist_visual_misconception,
)
from backend.app.services.speech_cleaner import (
    clean_text_for_speech,
    detect_spoken_language_mode,
    resolve_tts_language_for_speech,
)
from backend.app.services.voice_conversation_state import (
    VoiceConversationStateMachine,
    VoiceState,
    determine_turn_awaits_response,
    live_voice_state_registry,
)
from backend.app.services.streaming_sentence_accumulator import (
    TeachingSentenceReadyEvent,
    TeachingStreamDeltaEvent,
    TeachingStreamErrorEvent,
)
from backend.app.services.streaming_telemetry import (
    StreamingTelemetryStore,
    StreamingTurnTelemetry,
)
from backend.app.services.observability import (
    correlation_scope,
    ensure_correlation_id,
    get_current_trace_context,
    normalize_correlation_id,
)
from backend.app.services.token_observability import (
    merge_usage_events,
    record_usage_telemetry,
    summarize_llm_usage,
)
from backend.app.services.shutdown import get_shutdown_coordinator
from backend.app.services.tts_service import split_sentences_for_speech
from backend.app.services.voice_coordinator import (
    LocalVoiceSessionCoordinator,
    SessionLease,
    StaleTurnGenerationError,
    VoiceSessionCoordinator,
)

logger = logging.getLogger("uvicorn.error")

router = APIRouter(prefix="/voice", tags=["Voice Stream"])

# Streaming gateway configuration constants
MAX_AUDIO_FRAME_BYTES: int = 64 * 1024  # 64 KB maximum per binary audio chunk
AUDIO_QUEUE_MAXSIZE: int = 50           # Bounded queue buffer (approx 5 sec of 100ms chunks)
AUTH_TIMEOUT_SECONDS: float = 5.0       # Timeout waiting for client auth frame

ws_connect_ip_limiter = RateLimiter(
    "voice_ws_ip",
    limit=30,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_WS_CONNECT_IP_PER_MIN",
)
ws_connect_student_limiter = StudentRateLimiter(
    "voice_ws",
    limit=30,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_WS_CONNECT_STUDENT_PER_MIN",
)
voice_turn_student_limiter = StudentRateLimiter(
    "voice_turn",
    limit=30,
    window_seconds=60,
    limit_env_var="RATE_LIMIT_VOICE_TURN_PER_MIN",
)

# Multi-tab and session isolation mapping: (student_id, session_id) -> WebSocket
# ARCHITECTURAL LIMITATION NOTE:
# This connection registry is strictly process-local (in-memory per Python/ASGI worker process).
# It provides mutual exclusion for same-session connections within a single server worker.
# It does NOT provide multi-worker or distributed ownership safety across separate worker
# processes or nodes. No distributed registry or external coordinator is authorized in Phase 6.4D.5.
@dataclass
class _ActiveVoiceConnection:
    websocket: WebSocket
    shutdown_event: asyncio.Event
    done_event: asyncio.Event
    endpoint_task: Optional[asyncio.Task] = None
    awaiting_receive: bool = False


_active_voice_sessions: Dict[Tuple[str, str], WebSocket] = {}
_active_voice_connections: Dict[WebSocket, _ActiveVoiceConnection] = {}
_connections_lock = threading.Lock()
_sessions_lock = asyncio.Lock()
_voice_coordinator: VoiceSessionCoordinator = LocalVoiceSessionCoordinator()


async def _receive_or_shutdown(
    websocket: WebSocket,
    conn_entry: _ActiveVoiceConnection,
    *,
    timeout: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """
    Execute `websocket.receive()` directly on the endpoint task (preserving zero-overhead
    ASGI/TestClient disconnect semantics) while enabling clean wake-up when server
    shutdown cancels blocked receives and `shutdown_event` is set.
    """
    if conn_entry.shutdown_event.is_set():
        return None

    conn_entry.awaiting_receive = True
    try:
        if timeout is not None:
            return await asyncio.wait_for(websocket.receive(), timeout=timeout)
        return await websocket.receive()
    except asyncio.CancelledError:
        if conn_entry.shutdown_event.is_set():
            current = asyncio.current_task()
            if current is not None and hasattr(current, "uncancel"):
                current.uncancel()
            return None
        raise
    finally:
        conn_entry.awaiting_receive = False


async def drain_active_voice_sessions(timeout: float = 10.0) -> int:
    """
    Close active voice WebSockets with `WS_1001_GOING_AWAY`, release blocked
    `websocket.receive()` calls, and wait up to `timeout` seconds for every
    session's `finally:` cleanup (shielded DB commits & lease release) to settle.
    """
    with _connections_lock:
        snapshot = list(_active_voice_connections.items())
        entries: List[_ActiveVoiceConnection] = []
        for ws_obj, entry in snapshot:
            is_finished = entry.done_event.is_set() or (
                entry.endpoint_task is not None and entry.endpoint_task.done()
            )
            is_connected = getattr(ws_obj, "client_state", None) == WebSocketState.CONNECTED
            if is_finished or not is_connected:
                # Prune stale/disconnected entries so they cannot leak or be double-counted.
                _active_voice_connections.pop(ws_obj, None)
                continue
            if not entry.shutdown_event.is_set():
                entry.shutdown_event.set()
                entries.append(entry)

    if not entries:
        return 0

    closed_count = 0
    for entry in entries:
        if entry.websocket.client_state == WebSocketState.CONNECTED:
            try:
                await entry.websocket.close(
                    code=status.WS_1001_GOING_AWAY,
                    reason="Server shutting down",
                )
                closed_count += 1
            except Exception:
                pass

    # Yield one loop tick so normal close-ack disconnects proceed, then wake any
    # connection still blocked inside `websocket.receive()`.
    await asyncio.sleep(0)
    current = asyncio.current_task()
    for entry in entries:
        if (
            not entry.done_event.is_set()
            and entry.awaiting_receive
            and entry.endpoint_task is not None
            and entry.endpoint_task is not current
            and not entry.endpoint_task.done()
        ):
            entry.endpoint_task.cancel()

    budget = max(0.1, float(timeout))
    waiters = [entry.done_event.wait() for entry in entries if not entry.done_event.is_set()]
    if waiters:
        try:
            await asyncio.wait_for(asyncio.gather(*waiters, return_exceptions=True), timeout=budget)
        except asyncio.TimeoutError:
            logger.warning("Timed out after %.2fs waiting for %d voice session(s) to finish cleanup.", budget, len(waiters))
    return closed_count


async def _authenticate_token(token: str, db: Optional[AsyncSession] = None) -> Optional[str]:
    """
    Validate JWT access token signature, expiration, revocation status, and student existence.
    Returns authenticated student_id on success, or None on failure.
    """
    try:
        payload = decode_access_token(token)
        student_id = payload.get("sub")
        jti = payload.get("jti")
        if not student_id or not jti:
            return None

        if db is not None:
            # Check if token jti has been revoked
            revoked_res = await db.execute(
                select(RevokedToken).where(RevokedToken.jti == jti)
            )
            if revoked_res.scalar_one_or_none():
                return None

            # Verify student exists in database
            student_res = await db.execute(
                select(Student).where(Student.id == student_id)
            )
            student = student_res.scalar_one_or_none()
            if not student:
                return None
        else:
            async with async_session_maker() as session:
                revoked_res = await session.execute(
                    select(RevokedToken).where(RevokedToken.jti == jti)
                )
                if revoked_res.scalar_one_or_none():
                    return None

                student_res = await session.execute(
                    select(Student).where(Student.id == student_id)
                )
                student = student_res.scalar_one_or_none()
                if not student:
                    return None

        return str(student_id)
    except Exception as exc:
        logger.debug("WebSocket auth validation failed (%s)", type(exc).__name__)
        return None


async def _stt_worker(
    stt_adapter: Any,
    audio_queue: asyncio.Queue,
    websocket: WebSocket,
    session_id: str,
    turn_id: str,
    language_code: Optional[str],
    sample_rate: int,
    get_active_turn_fn: Callable[[], Optional[str]],
    on_stt_completed_fn: Optional[Callable[[str], None]] = None,
    on_stt_empty_fn: Optional[Callable[[], None]] = None,
    telemetry: Optional[StreamingTurnTelemetry] = None,
) -> None:
    """
    Background worker consuming audio frames from audio_queue, invoking the STT adapter's
    stream_transcribe generator, and forwarding events to the WebSocket client with turn-fencing.
    """
    async def audio_stream_generator():
        while True:
            chunk = await audio_queue.get()
            if chunk is None:
                # Sentinel indicating end of utterance/turn
                break
            yield chunk

    stream_gen = None
    try:
        stream_gen = stt_adapter.stream_transcribe(
            audio_stream=audio_stream_generator(),
            language_code=language_code or "indic-auto",
            sample_rate=sample_rate,
            session_id=session_id,
            turn_id=turn_id,
        )
        async for event in stream_gen:
            # Turn fencing: If the turn was superseded or cancelled, suppress late events!
            if get_active_turn_fn() != turn_id:
                logger.debug(
                    "Turn fencing suppressed late STT event for turn %s (current: %s)",
                    turn_id,
                    get_active_turn_fn(),
                )
                break

            if websocket.client_state == WebSocketState.CONNECTED:
                await websocket.send_text(event.model_dump_json())

            if isinstance(event, STTCompleted):
                if telemetry is not None:
                    telemetry.mark_stt_final()
                final_text = (getattr(event, "final_text", "") or "").strip()
                if final_text:
                    if on_stt_completed_fn:
                        on_stt_completed_fn(final_text)
                else:
                    if on_stt_empty_fn:
                        on_stt_empty_fn()

    except UnsupportedVoiceCapabilityException as exc:
        if telemetry is not None:
            telemetry.mark_failed("stt_unsupported_capability")
        if websocket.client_state == WebSocketState.CONNECTED and get_active_turn_fn() == turn_id:
            err_event = STTError(
                error_code="UNSUPPORTED_CAPABILITY",
                message="Speech-to-text provider does not support streaming transcription.",
                session_id=session_id,
                turn_id=turn_id,
                is_transient=False,
            )
            await websocket.send_text(err_event.model_dump_json())
    except asyncio.CancelledError:
        # Normal task cancellation on barge-in, new turn, or disconnect
        pass
    except STTException as exc:
        corr_id = make_correlation_id()
        logger.error("STT provider exception [ref=%s] for turn %s: %s", corr_id, turn_id, sanitize_error_for_log(exc))
        if websocket.client_state == WebSocketState.CONNECTED and get_active_turn_fn() == turn_id:
            error_code = "PROVIDER_ERROR"
            public_msg = "Speech recognition provider error occurred."
            if isinstance(exc, STTTimeoutException):
                error_code = "TIMEOUT"
                public_msg = "Speech recognition timed out."
            elif isinstance(exc, STTAuthenticationException):
                error_code = "AUTHENTICATION_FAILED"
                public_msg = "Speech recognition authentication is unavailable."
            elif isinstance(exc, STTUnsupportedAudioException):
                error_code = "UNSUPPORTED_AUDIO"
                public_msg = "Submitted audio could not be processed."
            elif isinstance(exc, STTRateLimitException):
                error_code = "RATE_LIMITED"
                public_msg = "Speech recognition service is currently rate limited."

            err_event = STTError(
                error_code=error_code,
                message=format_client_error(public_msg, corr_id),
                session_id=session_id,
                turn_id=turn_id,
                is_transient=getattr(exc, "is_transient", True),
            )
            await websocket.send_text(err_event.model_dump_json())
    except Exception as exc:
        corr_id = make_correlation_id()
        logger.error("STT streaming worker exception [ref=%s] for turn %s: %s", corr_id, turn_id, sanitize_error_for_log(exc))
        if websocket.client_state == WebSocketState.CONNECTED and get_active_turn_fn() == turn_id:
            err_event = STTError(
                error_code="STT_STREAM_ERROR",
                message=format_client_error("Speech recognition encountered an internal error.", corr_id),
                session_id=session_id,
                turn_id=turn_id,
                is_transient=True,
            )
            await websocket.send_text(err_event.model_dump_json())
    finally:
        if stream_gen is not None:
            try:
                await stream_gen.aclose()
            except Exception:
                pass


async def _tts_sender(
    queue: asyncio.Queue,
    websocket: WebSocket,
    get_active_turn_fn: Callable[[], Optional[str]],
    get_active_gen_fn: Callable[[], Optional[int]],
    telemetry_lookup_fn: Optional[Callable[[Optional[int]], Optional[StreamingTurnTelemetry]]] = None,
) -> None:
    """
    Consumer task reading packed binary frames and terminal completion events from queue
    and transmitting in strict FIFO order via websocket.
    Enforces turn fencing on generation ID.
    """
    import struct
    try:
        while True:
            item = await queue.get()
            if item is None:
                # Terminal sentinel
                break

            if isinstance(item, AudioStreamCompleted):
                if (
                    websocket.client_state == WebSocketState.CONNECTED
                    and get_active_turn_fn() == item.turn_id
                    and get_active_gen_fn() == item.turn_gen_id
                ):
                    await websocket.send_text(item.model_dump_json())
                break

            if isinstance(item, (bytes, bytearray)):
                # Validate turn_gen_id in header (bytes 16..24)
                frame_gen: Optional[int] = None
                if len(item) >= 32:
                    frame_gen = struct.unpack_from(">Q", item, 16)[0]
                    if get_active_gen_fn() != frame_gen:
                        logger.debug(
                            "Turn fencing suppressed outbound audio frame (frame gen %s vs active %s)",
                            frame_gen,
                            get_active_gen_fn(),
                        )
                        continue

                if websocket.client_state == WebSocketState.CONNECTED:
                    await websocket.send_bytes(item)
                    if telemetry_lookup_fn is not None:
                        rec = telemetry_lookup_fn(frame_gen if frame_gen is not None else get_active_gen_fn())
                        if rec is not None:
                            rec.mark_audio_frame_sent()
    except asyncio.CancelledError:
        pass
    except Exception as exc:
        logger.debug("TTS sender loop exception: %s", exc)


async def _tts_worker(
    tts_adapter: Any,
    text: Optional[Union[str, AsyncIterator[str]]],
    tts_out_queue: asyncio.Queue,
    websocket: WebSocket,
    session_id: str,
    turn_id: str,
    turn_gen_id: int,
    voice: Optional[str],
    language: Optional[str],
    sample_rate: int,
    get_active_turn_fn: Callable[[], Optional[str]],
    get_active_gen_fn: Callable[[], Optional[int]],
    *,
    text_stream: Optional[Union[str, AsyncIterator[str]]] = None,
    telemetry: Optional[StreamingTurnTelemetry] = None,
) -> None:
    """
    Background worker consuming a batch string or incremental AsyncIterator[str]
    sentence stream, invoking the TTS adapter's stream_synthesize generator, packing
    32-byte binary AITU frames into tts_out_queue with lossless backpressure, soft
    stall warning (5s), and hard stall abort (15s).
    """
    effective_text_stream: Union[str, AsyncIterator[str]] = (
        text_stream if text_stream is not None else (text if text is not None else "")
    )
    stream_gen = None
    first_chunk_emitted = False
    try:
        if telemetry is not None:
            telemetry.mark_tts_started(
                is_streamed=bool(
                    getattr(getattr(tts_adapter, "capabilities", None), "supports_streaming", False) is True
                )
            )
        stream_gen = tts_adapter.stream_synthesize(
            text_stream=effective_text_stream,
            voice=voice,
            language=language,
            session_id=session_id,
            turn_id=turn_id,
            sample_rate=sample_rate,
            turn_gen_id=turn_gen_id,
        )
        async for event in stream_gen:
            # Turn fencing: If the turn was superseded or cancelled, drop chunk/event!
            if get_active_turn_fn() != turn_id or get_active_gen_fn() != turn_gen_id:
                logger.debug(
                    "Turn fencing suppressed late TTS event for turn %s gen %s (current: %s gen %s)",
                    turn_id,
                    turn_gen_id,
                    get_active_turn_fn(),
                    get_active_gen_fn(),
                )
                break

            if isinstance(event, AudioChunkStarted):
                if telemetry is not None:
                    telemetry.mark_tts_started(is_streamed=True)
                if websocket.client_state == WebSocketState.CONNECTED:
                    await websocket.send_text(event.model_dump_json())

            elif isinstance(event, AudioChunkReady):
                if telemetry is not None:
                    telemetry.mark_tts_chunk_produced()
                raw_bytes = event.audio_bytes
                if raw_bytes.startswith(b"RIFF"):
                    try:
                        pcm_bytes = extract_pcm_from_wav(raw_bytes)[0]
                    except Exception as parse_err:
                        logger.warning("WAV parsing failed in TTS worker: %s", parse_err)
                        pcm_bytes = raw_bytes
                else:
                    pcm_bytes = raw_bytes

                flags = 0
                if getattr(event, "is_final_chunk", False):
                    flags |= FLAG_IS_FINAL_CHUNK
                if getattr(event, "is_sentence_end", False):
                    flags |= FLAG_IS_SENTENCE_END
                if not first_chunk_emitted:
                    flags |= FLAG_IS_FIRST_CHUNK
                    first_chunk_emitted = True

                sentence_idx = int(getattr(event, "sentence_index", 0) or 0)
                raw_chunk_in_sent = getattr(event, "chunk_in_sentence", None)
                if raw_chunk_in_sent is None:
                    raw_chunk_in_sent = getattr(event, "chunk_index", 0)
                chunk_in_sent = int(raw_chunk_in_sent or 0)

                header = AudioFrameHeader(
                    magic=FRAME_MAGIC,
                    version=FRAME_VERSION,
                    header_size=HEADER_SIZE_BYTES,
                    codec_id=CODEC_RAW_PCM,
                    sample_rate=sample_rate,
                    channels=1,
                    bit_depth=16,
                    flags=flags,
                    turn_gen_id=turn_gen_id,
                    sentence_index=sentence_idx,
                    chunk_in_sentence=chunk_in_sent,
                    payload_len=len(pcm_bytes),
                )
                frame = pack_audio_frame(header, pcm_bytes)

                # Lossless backpressure with stall detection
                try:
                    tts_out_queue.put_nowait(frame)
                except asyncio.QueueFull:
                    try:
                        await asyncio.wait_for(tts_out_queue.put(frame), timeout=5.0)
                    except asyncio.TimeoutError:
                        if websocket.client_state == WebSocketState.CONNECTED:
                            await websocket.send_text(
                                StreamWarningEvent(
                                    warning_code="CLIENT_STALLED",
                                    message="Outbound audio queue full for 5s; client playback is stalled.",
                                    session_id=session_id,
                                    turn_id=turn_id,
                                ).model_dump_json()
                            )
                        try:
                            await asyncio.wait_for(tts_out_queue.put(frame), timeout=10.0)
                        except asyncio.TimeoutError:
                            logger.warning(
                                "Hard stall abort for turn %s: client unresponsive for 15s", turn_id
                            )
                            if websocket.client_state == WebSocketState.CONNECTED:
                                await websocket.send_text(
                                    AudioStreamCancelled(
                                        reason="client_stall_timeout",
                                        session_id=session_id,
                                        turn_id=turn_id,
                                        turn_gen_id=turn_gen_id,
                                    ).model_dump_json()
                                )
                                await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
                            return

            elif isinstance(event, AudioStreamCompleted):
                # Put completion event into sender queue so it is transmitted in strict FIFO order after all audio frames!
                await tts_out_queue.put(event)

            elif isinstance(event, AudioChunkFailed):
                if (
                    websocket.client_state == WebSocketState.CONNECTED
                    and get_active_turn_fn() == turn_id
                    and get_active_gen_fn() == turn_gen_id
                ):
                    await websocket.send_text(event.model_dump_json())

    except UnsupportedVoiceCapabilityException as exc:
        if websocket.client_state == WebSocketState.CONNECTED and get_active_turn_fn() == turn_id:
            err_event = AudioChunkFailed(
                chunk_index=0,
                error_code="UNSUPPORTED_CAPABILITY",
                message="Text-to-speech provider does not support streaming synthesis.",
                session_id=session_id,
                turn_id=turn_id,
                turn_gen_id=turn_gen_id,
                is_transient=False,
            )
            await websocket.send_text(err_event.model_dump_json())
    except asyncio.CancelledError:
        raise
    except TTSException as exc:
        corr_id = make_correlation_id()
        logger.error("TTS provider exception [ref=%s] for turn %s: %s", corr_id, turn_id, sanitize_error_for_log(exc))
        if websocket.client_state == WebSocketState.CONNECTED and get_active_turn_fn() == turn_id:
            err_event = AudioChunkFailed(
                chunk_index=0,
                error_code="PROVIDER_ERROR",
                message=format_client_error("Text-to-speech synthesis failed.", corr_id),
                session_id=session_id,
                turn_id=turn_id,
                turn_gen_id=turn_gen_id,
                is_transient=getattr(exc, "is_transient", True),
            )
            await websocket.send_text(err_event.model_dump_json())
    except Exception as exc:
        corr_id = make_correlation_id()
        logger.error("TTS streaming worker exception [ref=%s] for turn %s: %s", corr_id, turn_id, sanitize_error_for_log(exc))
        if websocket.client_state == WebSocketState.CONNECTED and get_active_turn_fn() == turn_id:
            err_event = AudioChunkFailed(
                chunk_index=0,
                error_code="TTS_STREAM_ERROR",
                message=format_client_error("Text-to-speech streaming encountered an internal error.", corr_id),
                session_id=session_id,
                turn_id=turn_id,
                turn_gen_id=turn_gen_id,
                is_transient=True,
            )
            await websocket.send_text(err_event.model_dump_json())
    finally:
        if stream_gen is not None:
            try:
                await stream_gen.aclose()
            except Exception:
                pass
        if (
            effective_text_stream is not None
            and not isinstance(effective_text_stream, str)
            and hasattr(effective_text_stream, "aclose")
        ):
            try:
                await effective_text_stream.aclose()
            except Exception:
                pass
        try:
            tts_out_queue.put_nowait(None)
        except Exception:
            pass


def _is_transient_lock_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("locked", "busy", "deadlock", "serialization"))


async def commit_cognitive_turn_atomic(
    student_id: str,
    session_id: str,
    turn_id: str,
    user_message: str,
    agent_response: str,
    spoken_response: str,
    agent_name: str,
    intent: str,
    latency_breakdown: Optional[Dict[str, Any]] = None,
    token_usage_json: Optional[str] = None,
    turn_gen_id: Optional[int] = None,
    interrupted: bool = False,
    played_ms: Optional[float] = None,
) -> None:
    """
    Persists ConversationTurn and initializes or updates ConversationSession
    atomically within an isolated database transaction.

    Uses dialect-aware `ON CONFLICT` upserts for `ConversationSession` / `ConversationTurn`
    so concurrent multi-worker requests never collide on session initialization or retried turns.

    Correction 2: Does NOT overload latency_breakdown_json with general-purpose telemetry.
    latency_breakdown_json strictly stores legitimate latency timing metrics if provided;
    interruption telemetry (turn_gen_id, interrupted, played_ms) is kept in transient
    session/WebSocket memory.
    """
    now = datetime.datetime.now(datetime.timezone.utc)
    latency_json_str = json.dumps(latency_breakdown) if latency_breakdown is not None else None

    for attempt in range(3):
        try:
            async with async_session_maker() as session:
                async with session.begin():
                    insert_fn = pg_insert if get_session_dialect_name(session) == "postgresql" else sqlite_insert
                    sess_stmt = select(ConversationSession).where(
                        ConversationSession.id == session_id,
                        ConversationSession.student_id == student_id,
                    )
                    if supports_row_locking(session):
                        sess_stmt = sess_stmt.with_for_update()
                    conv_sess = (await session.execute(sess_stmt)).scalar_one_or_none()
                    if not conv_sess:
                        # Ensure student exists to satisfy foreign key constraint
                        st_row = await session.get(Student, student_id)
                        if not st_row:
                            await session.execute(
                                insert_fn(Student)
                                .values(
                                    id=student_id,
                                    nickname="Student",
                                    education_level="school",
                                    grade_or_year=10,
                                    preferred_language="en-IN",
                                    recovery_code_hash="mock_hash",
                                    parent_acknowledged=0,
                                    created_at=now,
                                    updated_at=now,
                                )
                                .on_conflict_do_nothing(index_elements=["id"])
                            )

                        await session.execute(
                            insert_fn(ConversationSession)
                            .values(
                                id=session_id,
                                student_id=student_id,
                                active_subject="General",
                                active_topic="General",
                                remediation_count=0,
                                is_paused=0,
                                started_at=now,
                            )
                            .on_conflict_do_nothing(index_elements=["id"])
                        )
                        conv_sess = (await session.execute(sess_stmt)).scalar_one_or_none()
                        if conv_sess is None:
                            raise PermissionError(
                                "Conversation session belongs to another student."
                            )

                    await session.execute(
                        insert_fn(ConversationTurn)
                        .values(
                            id=turn_id,
                            session_id=session_id,
                            student_id=student_id,
                            role="tutor",
                            agent_name=agent_name or "TeacherAgent",
                            user_input=user_message,
                            agent_response=agent_response,
                            spoken_response=spoken_response,
                            intent=intent or "DIRECT_TEACHING",
                            latency_breakdown_json=latency_json_str,
                            token_usage_json=token_usage_json,
                            created_at=now,
                        )
                        .on_conflict_do_update(
                            index_elements=["id"],
                            set_={
                                "agent_response": agent_response,
                                "spoken_response": spoken_response,
                                "agent_name": agent_name or "TeacherAgent",
                                "intent": intent or "DIRECT_TEACHING",
                                "latency_breakdown_json": latency_json_str,
                                "token_usage_json": token_usage_json,
                            },
                        )
                    )
            return
        except OperationalError as op_err:
            if not _is_transient_lock_error(op_err) or attempt == 2:
                raise
            await asyncio.sleep(0.02 * (2 ** attempt))


class _VoiceStreamSink:
    """
    Bounded dual-queue bridge connecting TeachingAgent's incremental callbacks
    to outbound WebSocket `tutor_text_delta` delivery and incremental `_tts_worker`.
    """

    def __init__(
        self,
        *,
        turn_id: str,
        turn_gen_id: int,
        get_active_turn_fn: Callable[[], Optional[str]],
        get_active_gen_fn: Callable[[], Optional[int]],
        telemetry: Optional[StreamingTurnTelemetry] = None,
        text_delta_maxsize: int = 256,
        tts_sentence_maxsize: int = 32,
    ) -> None:
        self._turn_id = turn_id
        self._turn_gen_id = turn_gen_id
        self._get_active_turn_fn = get_active_turn_fn
        self._get_active_gen_fn = get_active_gen_fn
        self._telemetry = telemetry
        self.text_delta_queue: asyncio.Queue[Optional[Tuple[str, str, int]]] = asyncio.Queue(
            maxsize=text_delta_maxsize
        )
        self.tts_sentence_queue: asyncio.Queue[Optional[str]] = asyncio.Queue(
            maxsize=tts_sentence_maxsize
        )
        self.tts_consumer_aborted = asyncio.Event()
        self.active_agent_name: str = "teaching_agent"
        self.deltas_dropped: int = 0
        self.sentences_enqueued: int = 0
        self.errors: List[TeachingStreamErrorEvent] = []
        self.llm_usage_events: List[Dict[str, Any]] = []
        self._text_closed = False
        self._tts_closed = False

    def on_llm_usage(self, usage_event: Dict[str, Any]) -> None:
        if isinstance(usage_event, dict) and usage_event:
            self.llm_usage_events = merge_usage_events(self.llm_usage_events, [usage_event])

    def is_turn_active(self) -> bool:
        return (
            self._get_active_turn_fn() == self._turn_id
            and self._get_active_gen_fn() == self._turn_gen_id
        )

    async def on_text_delta(self, event: TeachingStreamDeltaEvent) -> None:
        if self._text_closed or not event.delta_text or not self.is_turn_active():
            return
        if self._telemetry is not None:
            self._telemetry.mark_first_llm_token()
        try:
            self.text_delta_queue.put_nowait(
                (self.active_agent_name, event.delta_text, event.sequence_index)
            )
        except asyncio.QueueFull:
            # Drop excess UI delta non-blockingly; authoritative full text comes in TutorResponseReadyEvent.
            self.deltas_dropped += 1
            if self._telemetry is not None:
                self._telemetry.mark_delta_dropped()

    async def on_sentence_ready(self, event: TeachingSentenceReadyEvent) -> None:
        await self.enqueue_tts_sentence(event.speech_text)

    async def enqueue_tts_sentence(self, speech_text: Optional[str]) -> None:
        cleaned = (speech_text or "").strip()
        if not cleaned or self._tts_closed or self.tts_consumer_aborted.is_set() or not self.is_turn_active():
            return
        try:
            self.tts_sentence_queue.put_nowait(cleaned)
            self.sentences_enqueued += 1
            if self._telemetry is not None:
                self._telemetry.mark_sentence_ready()
            return
        except asyncio.QueueFull:
            pass

        put_task = asyncio.create_task(self.tts_sentence_queue.put(cleaned))
        abort_task = asyncio.create_task(self.tts_consumer_aborted.wait())
        try:
            done, pending = await asyncio.wait(
                {put_task, abort_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            if put_task in done and not put_task.cancelled() and put_task.exception() is None:
                self.sentences_enqueued += 1
                if self._telemetry is not None:
                    self._telemetry.mark_sentence_ready()
        except BaseException:
            for t in (put_task, abort_task):
                if not t.done():
                    t.cancel()
            await asyncio.gather(put_task, abort_task, return_exceptions=True)
            raise

    async def on_stream_error(self, event: TeachingStreamErrorEvent) -> None:
        self.errors.append(event)

    def close_text(self) -> None:
        if self._text_closed:
            return
        self._text_closed = True
        try:
            self.text_delta_queue.put_nowait(None)
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                self.text_delta_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self.text_delta_queue.put_nowait(None)

    async def aclose_tts(self) -> None:
        if self._tts_closed:
            return
        self._tts_closed = True
        if self.tts_consumer_aborted.is_set():
            return
        try:
            self.tts_sentence_queue.put_nowait(None)
            return
        except asyncio.QueueFull:
            pass

        put_task = asyncio.create_task(self.tts_sentence_queue.put(None))
        abort_task = asyncio.create_task(self.tts_consumer_aborted.wait())
        try:
            _, pending = await asyncio.wait(
                {put_task, abort_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        except BaseException:
            for t in (put_task, abort_task):
                if not t.done():
                    t.cancel()
            await asyncio.gather(put_task, abort_task, return_exceptions=True)
            self.abort_tts()
            raise

    def abort_tts(self) -> None:
        self._tts_closed = True
        self.tts_consumer_aborted.set()
        while True:
            try:
                self.tts_sentence_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        with contextlib.suppress(asyncio.QueueFull):
            self.tts_sentence_queue.put_nowait(None)

    async def iter_tts_sentences(self) -> AsyncIterator[str]:
        try:
            while True:
                if self.tts_consumer_aborted.is_set() or not self.is_turn_active():
                    break
                item = await self.tts_sentence_queue.get()
                if item is None:
                    break
                if item:
                    yield item
        finally:
            self.tts_consumer_aborted.set()


async def _await_shielded_task(task: asyncio.Task) -> Any:
    """Await a commit task inside a shield loop so barge-in cannot abort settlement."""
    cancelled_err: Optional[asyncio.CancelledError] = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            if cancelled_err is None:
                cancelled_err = exc
        except Exception:
            break

    if task.cancelled():
        raise cancelled_err or asyncio.CancelledError()

    exc = task.exception()
    if exc is not None:
        raise exc

    result = task.result()
    if cancelled_err is not None:
        raise cancelled_err
    return result


async def commit_evaluation_and_memory_atomic(
    *,
    student_id: str,
    session_id: str,
    turn_id: str,
    user_message: str,
    eval_res: Dict[str, Any],
    perf_data: Optional[Dict[str, Any]],
    pending_quiz_meta: Optional[Dict[str, Any]],
    explicit_topic_id: Optional[str],
    fallback_mastery: float = 0.5,
    turn_gen_id: Optional[int] = None,
    coordinator: Optional[VoiceSessionCoordinator] = None,
    session_lease: Optional[SessionLease] = None,
) -> bool:
    """
    Persist evaluation results, learner misconceptions, remediation counts,
    and spaced-repetition LearningProgress updates in an isolated transaction.
    Validates optional coordinator turn generation / lease fencing prior to
    committing durable writes so stale turns cannot overwrite newer learning state.
    Recovers safely from concurrent duplicate quiz answer collisions
    (`uq_answer_question_student`) with full rollback of losing writes.
    Returns True if remediation retry ceiling (>= 3) was reached.
    """
    if coordinator is not None and turn_gen_id is not None:
        is_valid = await coordinator.validate_turn_generation(
            student_id,
            session_id,
            turn_gen_id,
            lease=session_lease,
        )
        if not is_valid:
            raise StaleTurnGenerationError(
                f"Refusing durable evaluation commit for stale turn {turn_id} (gen={turn_gen_id})."
            )

    now = datetime.datetime.now(datetime.timezone.utc)
    active_question_id = pending_quiz_meta.get("question_id") if pending_quiz_meta else None

    for attempt in range(3):
        already_answered = False
        remediation_limit_reached = False
        try:
            async with async_session_maker() as session:
                try:
                    async with session.begin():
                        sess_stmt = select(ConversationSession).where(
                            ConversationSession.id == session_id,
                            ConversationSession.student_id == student_id,
                        )
                        if supports_row_locking(session):
                            sess_stmt = sess_stmt.with_for_update()
                        conv_sess = (await session.execute(sess_stmt)).scalar_one_or_none()

                        active_qq = None
                        active_q = None
                        if pending_quiz_meta:
                            qq_stmt = select(QuizQuestion).where(
                                QuizQuestion.id == pending_quiz_meta["question_id"],
                                QuizQuestion.student_id == student_id,
                            )
                            q_stmt = select(Quiz).where(
                                Quiz.id == pending_quiz_meta["quiz_id"],
                                Quiz.student_id == student_id,
                            )
                            if supports_row_locking(session):
                                qq_stmt = qq_stmt.with_for_update()
                                q_stmt = q_stmt.with_for_update()
                            active_qq = (await session.execute(qq_stmt)).scalar_one_or_none()
                            active_q = (await session.execute(q_stmt)).scalar_one_or_none()

                        if active_qq and active_q:
                            evaluated_topic_id = active_q.topic_id
                            if explicit_topic_id and explicit_topic_id != evaluated_topic_id:
                                active_q.status = "abandoned"
                                if conv_sess:
                                    conv_sess.active_quiz_id = None
                                    conv_sess.active_question_id = None
                                return False

                            dup_stmt = select(StudentAnswer).where(
                                StudentAnswer.question_id == active_qq.id,
                                StudentAnswer.student_id == student_id,
                            )
                            existing_ans = (await session.execute(dup_stmt)).scalar_one_or_none()
                            if existing_ans:
                                already_answered = True
                                if conv_sess:
                                    remediation_limit_reached = int(conv_sess.remediation_count or 0) >= 3
                            else:
                                student_ans = StudentAnswer(
                                    id=f"ans_{uuid.uuid4().hex[:12]}",
                                    quiz_id=active_q.id,
                                    question_id=active_qq.id,
                                    student_id=student_id,
                                    transcript=user_message,
                                    audio_file_id=None,
                                    submitted_at=now,
                                )
                                session.add(student_ans)

                                ev_score = float(eval_res.get("score", 0.0))
                                ev_correct = bool(eval_res.get("is_correct", False))
                                eval_record = EvaluationResult(
                                    id=f"eval_{uuid.uuid4().hex[:12]}",
                                    answer_id=student_ans.id,
                                    student_id=student_id,
                                    is_correct=1 if ev_correct else 0,
                                    score=ev_score,
                                    feedback_text=eval_res.get("feedback", ""),
                                    misconceptions_json=(
                                        json.dumps(eval_res.get("misconception"))
                                        if eval_res.get("misconception")
                                        else None
                                    ),
                                    evaluated_at=now,
                                )
                                session.add(eval_record)
                                await session.flush()

                                diag_misc = eval_res.get("misconception")
                                if evaluated_topic_id:
                                    if should_persist_visual_misconception(eval_res) and diag_misc:
                                        await LearnerMemoryService.record_or_update_misconception(
                                            db=session,
                                            student_id=student_id,
                                            topic_id=evaluated_topic_id,
                                            misconception_text=diag_misc,
                                            student_answer_text=user_message,
                                        )
                                    elif should_persist_visual_evaluation_metrics(eval_res) and ev_correct and ev_score >= 0.8:
                                        await LearnerMemoryService.resolve_misconceptions_for_topic(
                                            db=session,
                                            student_id=student_id,
                                            topic_id=evaluated_topic_id,
                                            resolution_evidence=f"Voice Turn {turn_id}: Demonstrated mastery (score={ev_score:.2f})",
                                        )

                                if should_persist_visual_evaluation_metrics(eval_res):
                                    active_q.status = "completed"
                                    active_q.score_percentage = ev_score * 100.0

                                    if conv_sess:
                                        if ev_correct:
                                            conv_sess.remediation_count = 0
                                        else:
                                            conv_sess.remediation_count += 1
                                            if conv_sess.remediation_count >= 3:
                                                remediation_limit_reached = True
                                        conv_sess.active_quiz_id = None
                                        conv_sess.active_question_id = None
                        elif explicit_topic_id:
                            topic_exists = await session.get(Topic, explicit_topic_id)
                            if topic_exists:
                                diag_misc = eval_res.get("misconception")
                                ev_score = float(eval_res.get("score", 0.0))
                                ev_correct = bool(eval_res.get("is_correct", False))
                                if diag_misc and (not ev_correct or ev_score < 0.6):
                                    await LearnerMemoryService.record_or_update_misconception(
                                        db=session,
                                        student_id=student_id,
                                        topic_id=explicit_topic_id,
                                        misconception_text=diag_misc,
                                        student_answer_text=user_message,
                                    )
                                elif ev_correct and ev_score >= 0.8:
                                    await LearnerMemoryService.resolve_misconceptions_for_topic(
                                        db=session,
                                        student_id=student_id,
                                        topic_id=explicit_topic_id,
                                        resolution_evidence=f"Voice Turn {turn_id}: Demonstrated mastery (score={ev_score:.2f})",
                                    )

                        target_topic_id = active_q.topic_id if active_q else explicit_topic_id
                        if perf_data and not already_answered and target_topic_id and should_persist_visual_evaluation_metrics(eval_res):
                            topic_row = await session.get(Topic, target_topic_id)
                            if topic_row is not None:
                                new_mastery = float(perf_data.get("new_mastery", fallback_mastery))
                                has_active_misc = (
                                    len(
                                        await LearnerMemoryService.get_active_misconceptions(
                                            session, student_id, target_topic_id
                                        )
                                    )
                                    > 0
                                )
                                await LearnerMemoryService.upsert_learning_progress(
                                    db=session,
                                    student_id=student_id,
                                    topic_id=target_topic_id,
                                    new_mastery=new_mastery,
                                    score=float(eval_res.get("score", 0.0)),
                                    is_correct=bool(eval_res.get("is_correct", False)),
                                    has_active_misconceptions=has_active_misc,
                                    now=now,
                                )
                                from backend.app.services.autonomous_goal_service import (
                                    AutonomousGoalService,
                                )

                                await AutonomousGoalService.reconcile_milestone_progress(
                                    session,
                                    student_id=student_id,
                                    evaluated_topic_id=target_topic_id,
                                    now=now,
                                )
                                try:
                                    from backend.app.services.learning_runtime_service import (
                                        LearningRuntimeService,
                                    )

                                    await LearningRuntimeService.emit_and_process_event(
                                        session,
                                        student_id=student_id,
                                        event_type="quiz_evaluated",
                                        idempotency_key=f"voice_quiz_eval:{turn_id}",
                                        topic_id=target_topic_id,
                                        payload={
                                            "is_correct": bool(eval_res.get("is_correct", False)),
                                            "score": float(eval_res.get("score", 0.0)),
                                            "topic_title": topic_row.chapter_title,
                                        },
                                        now=now,
                                    )
                                except Exception:
                                    pass
                                try:
                                    from backend.app.services.personal_memory_service import (
                                        PersonalTeacherMemoryService,
                                    )

                                    ev_ok = bool(eval_res.get("is_correct", False))
                                    ev_sc = float(eval_res.get("score", 0.0))
                                    await PersonalTeacherMemoryService.record_teaching_effectiveness_observation(
                                        session,
                                        student_id=student_id,
                                        topic_id=target_topic_id,
                                        topic_title=topic_row.chapter_title,
                                        is_correct=ev_ok,
                                        score=ev_sc,
                                        misconception=eval_res.get("misconception"),
                                        misconception_resolved=bool(ev_ok and ev_sc >= 0.8),
                                        understanding_check_passed=bool(ev_ok and ev_sc >= 0.7),
                                        now=now,
                                    )
                                except Exception:
                                    pass

                    return remediation_limit_reached
                except IntegrityError as integrity_err:
                    await session.rollback()
                    if active_question_id and is_duplicate_answer_unique_violation(integrity_err):
                        async with async_session_maker() as verify_session:
                            winning_ans = (
                                await verify_session.execute(
                                    select(StudentAnswer).where(
                                        StudentAnswer.question_id == active_question_id,
                                        StudentAnswer.student_id == student_id,
                                    )
                                )
                            ).scalar_one_or_none()
                            if winning_ans is not None:
                                sess_row = (
                                    await verify_session.execute(
                                        select(ConversationSession).where(
                                            ConversationSession.id == session_id,
                                            ConversationSession.student_id == student_id,
                                        )
                                    )
                                ).scalar_one_or_none()
                                logger.info(
                                    "Recovered safely from duplicate voice answer race on question %s for student %s.",
                                    active_question_id,
                                    student_id,
                                )
                                return bool(sess_row and int(sess_row.remediation_count or 0) >= 3)
                    raise
        except OperationalError as op_err:
            if not _is_transient_lock_error(op_err) or attempt == 2:
                raise
            await asyncio.sleep(0.02 * (2 ** attempt))

    return False


async def commit_generated_quiz_atomic(
    *,
    student_id: str,
    session_id: str,
    topic_id: Optional[str],
    quiz_question_data: Dict[str, Any],
) -> Optional[Dict[str, str]]:
    """
    Persist a generated follow-up Quiz + QuizQuestion atomically when a valid
    curriculum topic_id exists, and bind it to ConversationSession.
    """
    if not topic_id or not quiz_question_data:
        return None
    now = datetime.datetime.now(datetime.timezone.utc)
    for attempt in range(3):
        try:
            async with async_session_maker() as session:
                async with session.begin():
                    topic_row = await session.get(Topic, topic_id)
                    if topic_row is None:
                        return None
                    sess_stmt = select(ConversationSession).where(
                        ConversationSession.id == session_id,
                        ConversationSession.student_id == student_id,
                    )
                    if supports_row_locking(session):
                        sess_stmt = sess_stmt.with_for_update()
                    conv_sess = (await session.execute(sess_stmt)).scalar_one_or_none()
                    if conv_sess is None:
                        return None

                    new_quiz_id = f"quiz_{uuid.uuid4().hex[:12]}"
                    new_qq_id = f"qq_{uuid.uuid4().hex[:12]}"
                    new_quiz = Quiz(
                        id=new_quiz_id,
                        session_id=conv_sess.id,
                        student_id=student_id,
                        topic_id=topic_id,
                        difficulty=quiz_question_data.get("difficulty", "medium"),
                        score_percentage=0.0,
                        status="in_progress",
                        created_at=now,
                    )
                    new_qq = QuizQuestion(
                        id=new_qq_id,
                        quiz_id=new_quiz_id,
                        student_id=student_id,
                        question_text=quiz_question_data.get("question_text", ""),
                        expected_answer=quiz_question_data.get("expected_answer", ""),
                        hint=quiz_question_data.get("hint", ""),
                        difficulty=quiz_question_data.get("difficulty", "medium"),
                    )
                    session.add(new_quiz)
                    session.add(new_qq)
                    conv_sess.active_quiz_id = new_quiz_id
                    conv_sess.active_question_id = new_qq_id
                    if topic_row.chapter_title:
                        conv_sess.active_topic = topic_row.chapter_title

                    # Phase R + S integration: record question provenance for voice quizzes too
                    from backend.app.services.question_intelligence_service import (
                        QuestionProvenanceService,
                    )

                    await QuestionProvenanceService.record_provenance(
                        session,
                        student_id=student_id,
                        question_text=new_qq.question_text,
                        question_id=new_qq.id,
                        quiz_id=new_quiz.id,
                        topic_id=topic_id,
                        origin_type=str(quiz_question_data.get("origin_type") or "generated_llm"),
                        question_format=str(quiz_question_data.get("question_format") or "short_answer"),
                        cognitive_level=str(quiz_question_data.get("cognitive_level") or "understand"),
                        difficulty=str(quiz_question_data.get("difficulty") or new_quiz.difficulty),
                        quality_report=quiz_question_data.get("quality_report"),
                        provenance_version=1,
                        reuse_eligible=True,
                    )
                    return {"id": new_qq_id, "quiz_id": new_quiz_id}
        except OperationalError as op_err:
            if not _is_transient_lock_error(op_err) or attempt == 2:
                raise
            await asyncio.sleep(0.02 * (2 ** attempt))
    return None


async def _drain_text_deltas_to_websocket(
    *,
    sink: _VoiceStreamSink,
    websocket: WebSocket,
    turn_id: str,
    session_id: str,
    turn_gen_id: int,
    telemetry: Optional[StreamingTurnTelemetry] = None,
) -> None:
    """Forward queued `tutor_text_delta` events over WebSocket in FIFO order."""
    while True:
        item = await sink.text_delta_queue.get()
        if item is None:
            break
        agent_name, delta_text, seq_num = item
        if not sink.is_turn_active():
            continue
        if websocket.client_state != WebSocketState.CONNECTED:
            continue
        event = TutorTextDeltaEvent(
            turn_id=turn_id,
            session_id=session_id,
            turn_gen_id=turn_gen_id,
            agent_name=agent_name,
            delta_text=delta_text,
            sequence_number=seq_num,
        )
        try:
            await websocket.send_text(event.model_dump_json())
            if telemetry is not None:
                telemetry.mark_text_delta_sent()
        except Exception as exc:
            logger.debug("Failed sending tutor_text_delta for turn %s: %s", turn_id, exc)
            break


def _combine_structured_content(
    first: Optional[Dict[str, Any]],
    second: Optional[Dict[str, Any]],
    fallback_title: str,
) -> Optional[Dict[str, Any]]:
    if not first:
        return second
    if not second:
        return first
    first_blocks = list(first.get("blocks") or [])
    second_blocks = list(second.get("blocks") or [])
    return {
        "title": first.get("title") or second.get("title") or fallback_title,
        "blocks": first_blocks + second_blocks,
    }


async def _execute_cognitive_turn(
    student_id: str,
    session_id: str,
    turn_id: str,
    turn_gen_id: int,
    user_message: str,
    websocket: WebSocket,
    tts_adapter: Any,
    llm_service: Any,
    get_active_turn_fn: Callable[[], Optional[str]],
    get_active_gen_fn: Callable[[], Optional[int]],
    tts_out_queue: asyncio.Queue,
    start_tts_sender_fn: Callable[[], None],
    telemetry: Optional[StreamingTurnTelemetry] = None,
    coordinator: Optional[VoiceSessionCoordinator] = None,
    session_lease: Optional[SessionLease] = None,
    correlation_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    fsm: Optional[VoiceConversationStateMachine] = None,
    emit_voice_state_fn: Optional[Callable[..., Awaitable[None]]] = None,
    include_voice_state: bool = False,
    turn_language: Optional[str] = None,
) -> None:
    with correlation_scope(
        correlation_id=correlation_id,
        trace_id=trace_id,
        session_id=session_id,
        turn_id=turn_id,
    ) as trace_ctx:
        await _execute_cognitive_turn_scoped(
            student_id=student_id,
            session_id=session_id,
            turn_id=turn_id,
            turn_gen_id=turn_gen_id,
            user_message=user_message,
            websocket=websocket,
            tts_adapter=tts_adapter,
            llm_service=llm_service,
            get_active_turn_fn=get_active_turn_fn,
            get_active_gen_fn=get_active_gen_fn,
            tts_out_queue=tts_out_queue,
            start_tts_sender_fn=start_tts_sender_fn,
            telemetry=telemetry,
            coordinator=coordinator,
            session_lease=session_lease,
            trace_ctx=trace_ctx,
            fsm=fsm,
            emit_voice_state_fn=emit_voice_state_fn,
            include_voice_state=include_voice_state,
            turn_language=turn_language,
        )


async def _execute_cognitive_turn_scoped(
    *,
    student_id: str,
    session_id: str,
    turn_id: str,
    turn_gen_id: int,
    user_message: str,
    websocket: WebSocket,
    tts_adapter: Any,
    llm_service: Any,
    get_active_turn_fn: Callable[[], Optional[str]],
    get_active_gen_fn: Callable[[], Optional[int]],
    tts_out_queue: asyncio.Queue,
    start_tts_sender_fn: Callable[[], None],
    telemetry: Optional[StreamingTurnTelemetry],
    coordinator: Optional[VoiceSessionCoordinator],
    session_lease: Optional[SessionLease],
    trace_ctx: Any,
    fsm: Optional[VoiceConversationStateMachine] = None,
    emit_voice_state_fn: Optional[Callable[..., Awaitable[None]]] = None,
    include_voice_state: bool = False,
    turn_language: Optional[str] = None,
) -> None:
    """Internal scoped execution wrapper propagating isolated TraceContext through voice turns."""
    turn_telemetry = (
        telemetry
        if telemetry is not None
        else StreamingTurnTelemetry(turn_id=turn_id, turn_gen_id=turn_gen_id)
    )
    turn_telemetry.mark_turn_accepted()

    if get_active_turn_fn() != turn_id or get_active_gen_fn() != turn_gen_id:
        turn_telemetry.mark_cancelled("superseded")
        return

    sink: Optional[_VoiceStreamSink] = None
    delta_sender_task: Optional[asyncio.Task] = None
    tts_consumer_task: Optional[asyncio.Task] = None
    commit_exc: Optional[BaseException] = None
    eval_commit_exc: Optional[BaseException] = None
    result_state: Dict[str, Any] = {}
    recorded_usage_summary: Optional[Dict[str, Any]] = None

    try:
        student = None
        learner_prefs: Dict[str, Any] = {}
        history: List[Dict[str, str]] = []
        active_topic_id: Optional[str] = None
        topic = None
        pending_quiz_meta: Optional[Dict[str, Any]] = None
        pending_quiz_dict: Optional[Dict[str, Any]] = None
        current_mastery: float = 0.5
        active_misconceptions: List[Dict[str, Any]] = []
        remediation_count: int = 0
        now_utc = datetime.datetime.now(datetime.timezone.utc)

        async with async_session_maker() as session:
            student_res = await session.execute(select(Student).where(Student.id == student_id))
            student = student_res.scalar_one_or_none()
            if not student:
                logger.error("Student %s not found for cognitive turn %s", student_id, turn_id)
                return

            sess_stmt = select(ConversationSession).where(
                ConversationSession.id == session_id,
                ConversationSession.student_id == student_id,
            )
            conv_sess = (await session.execute(sess_stmt)).scalar_one_or_none()
            if conv_sess:
                active_topic_id = conv_sess.remediation_topic_id
                remediation_count = int(conv_sess.remediation_count or 0)
                if conv_sess.active_question_id:
                    pq_stmt = (
                        select(QuizQuestion, Quiz)
                        .join(Quiz, QuizQuestion.quiz_id == Quiz.id)
                        .where(
                            QuizQuestion.id == conv_sess.active_question_id,
                            QuizQuestion.student_id == student_id,
                            Quiz.session_id == session_id,
                            Quiz.student_id == student_id,
                            Quiz.status == "in_progress",
                        )
                    )
                    pending_row = (await session.execute(pq_stmt)).first()
                    if pending_row:
                        active_qq, active_q = pending_row
                        q_created = active_q.created_at
                        if q_created.tzinfo is None:
                            q_created = q_created.replace(tzinfo=datetime.timezone.utc)
                        if (now_utc - q_created).total_seconds() <= 86400.0:
                            pending_quiz_meta = {
                                "question_id": active_qq.id,
                                "quiz_id": active_q.id,
                                "topic_id": active_q.topic_id,
                                "question_text": active_qq.question_text,
                            }
                            pending_quiz_dict = {
                                "id": active_qq.id,
                                "quiz_id": active_q.id,
                                "question_text": active_qq.question_text,
                                "expected_answer": active_qq.expected_answer,
                                "hint": active_qq.hint,
                                "difficulty": active_qq.difficulty,
                                "topic_id": active_q.topic_id,
                            }
                            if not active_topic_id and active_q.topic_id:
                                active_topic_id = active_q.topic_id

            turns_stmt = (
                select(ConversationTurn)
                .where(
                    ConversationTurn.session_id == session_id,
                    ConversationTurn.student_id == student_id,
                )
                .order_by(ConversationTurn.created_at.desc())
                .limit(5)
            )
            turn_rows = (await session.execute(turns_stmt)).scalars().all()
            prior_teach_turns = 0
            for t in reversed(turn_rows):
                history.append({"role": "user", "content": t.user_input})
                history.append({"role": "assistant", "content": t.agent_response})
                if t.agent_name == "teaching_agent":
                    prior_teach_turns += 1
            from backend.app.services.autonomous_goal_service import get_last_teaching_strategy

            previous_voice_strategy = get_last_teaching_strategy(
                student_id,
                session_id,
                prior_teach_turns=prior_teach_turns,
            )

            learner_prefs = await LearnerMemoryService.get_learner_preferences(
                db=session,
                student_id=student_id,
                default_language=getattr(student, "preferred_language", "en-IN"),
            )

        if active_topic_id:
            async with async_session_maker() as session:
                topic = await CurriculumService.get_topic_by_id(session, active_topic_id)
                if topic:
                    prog_stmt = select(LearningProgress).where(
                        LearningProgress.student_id == student_id,
                        LearningProgress.topic_id == topic.id,
                    )
                    prog_row = (await session.execute(prog_stmt)).scalar_one_or_none()
                    if prog_row:
                        current_mastery = float(prog_row.mastery_score)
                    active_misconceptions = await LearnerMemoryService.get_active_misconceptions(
                        db=session,
                        student_id=student_id,
                        topic_id=topic.id,
                    )

        student_lang = learner_prefs.get("preferred_language") or getattr(student, "preferred_language", "en-IN")
        initial_state: AgentState = {
            "student_id": student_id,
            "conversation_id": session_id,
            "session_id": session_id,
            "correlation_id": trace_ctx.correlation_id,
            "trace_id": trace_ctx.trace_id,
            "student_context": {
                "nickname": getattr(student, "nickname", "Student"),
                "education_level": getattr(student, "education_level", "high_school"),
                "grade_or_year": getattr(student, "grade_or_year", "10th"),
                "group_stream": getattr(student, "group_stream", "General"),
                "preferred_language": student_lang,
            },
            "learning_preferences": learner_prefs,
            "student_preferences": learner_prefs,
            "active_misconceptions": active_misconceptions,
            "is_revision_due": False,
            "curriculum_context": {
                "source_board": topic.source.board_or_state if topic and topic.source else None,
                "textbook_edition": topic.source.textbook_edition if topic and topic.source else None,
            },
            "active_topic_id": topic.id if topic else active_topic_id,
            "active_topic_name": topic.chapter_title if topic else None,
            "verified_formulas_json": topic.verified_formulas_json if topic else None,
            "learning_objectives_json": topic.learning_objectives_json if topic else None,
            "user_message": user_message,
            "conversation_history": history,
            "previous_teaching_strategy": previous_voice_strategy,
            "hop_count": 0,
            "loop_count": remediation_count,
            "maximum_loop_count": 3,
            "llm_call_count": 0,
            "max_llm_budget": 1,
            "llm_usage_events": [],
            "token_usage_summary": None,
            "is_terminal": False,
            "quiz_question": pending_quiz_dict,
            "pending_quiz": pending_quiz_dict,
            "performance_analysis": {"new_mastery": current_mastery},
        }

        use_llm_streaming = supports_llm_streaming(llm_service)
        tts_streaming_enabled = bool(
            tts_adapter
            and getattr(getattr(tts_adapter, "capabilities", None), "supports_streaming", False) is True
        )
        eval_committed = False
        remediation_limit_reached = False
        result_state: Dict[str, Any] = dict(initial_state)

        # 3. Execute LangGraph tutor agents (dual path: streaming vs batch fallback)
        if llm_service is not None:
            async with async_session_maker() as quota_session:
                llm_quota = await llm_provider_quota.check(quota_session, raise_on_limit=False)
            if not llm_quota.allowed:
                turn_telemetry.mark_failed("provider_rate_limited")
                if websocket.client_state == WebSocketState.CONNECTED and get_active_turn_fn() == turn_id:
                    await websocket.send_text(
                        StreamWarningEvent(
                            warning_code="PROVIDER_RATE_LIMITED",
                            message=f"LLM provider quota exceeded. Retry after {llm_quota.retry_after_seconds}s.",
                            session_id=session_id,
                            turn_id=turn_id,
                        ).model_dump_json()
                    )
                return

        turn_telemetry.mark_llm_started(is_streamed=use_llm_streaming)
        if fsm is not None:
            tr_think = fsm.begin_thinking(
                turn_id=turn_id,
                turn_gen_id=turn_gen_id,
                is_evaluating=bool(pending_quiz_dict),
            )
            live_voice_state_registry.update(fsm)
            if emit_voice_state_fn is not None and tr_think.accepted:
                await emit_voice_state_fn(
                    tr_think.state.value,
                    previous_state=tr_think.previous_state.value,
                    turn_id=turn_id,
                    turn_gen_id=turn_gen_id,
                    awaits_response=fsm.awaits_student_response,
                    reason="cognitive_started",
                    next_action="answer_evaluation" if pending_quiz_dict else "response_generation",
                )
        tts_language_hint = resolve_tts_language_for_speech(user_message, preferred_language=student_lang) if (not turn_language or turn_language in ("indic-auto", "auto")) else turn_language
        if not use_llm_streaming:
            async with async_session_maker() as db_session:
                graph = create_agent_graph(llm_service=llm_service, db_session=db_session)
                result_state = await graph.ainvoke(initial_state)
            turn_telemetry.mark_llm_finished()

            if get_active_turn_fn() != turn_id or get_active_gen_fn() != turn_gen_id:
                logger.debug("Cognitive turn %s superseded after graph execution; dropping.", turn_id)
                turn_telemetry.mark_cancelled("superseded")
                return
            if coordinator is not None and not await coordinator.validate_turn_generation(
                student_id, session_id, turn_gen_id, lease=session_lease
            ):
                logger.debug("Coordinator fenced stale cognitive turn %s gen %s prior to eval commit.", turn_id, turn_gen_id)
                turn_telemetry.mark_cancelled("superseded")
                return

            eval_res = result_state.get("evaluation_result")
            if isinstance(eval_res, dict):
                resolved_topic_id = result_state.get("active_topic_id") or (topic.id if topic else None)
                eval_task = asyncio.create_task(
                    commit_evaluation_and_memory_atomic(
                        student_id=student_id,
                        session_id=session_id,
                        turn_id=turn_id,
                        user_message=user_message,
                        eval_res=eval_res,
                        perf_data=result_state.get("performance_analysis"),
                        pending_quiz_meta=pending_quiz_meta,
                        explicit_topic_id=resolved_topic_id,
                        fallback_mastery=current_mastery,
                        turn_gen_id=turn_gen_id,
                        coordinator=coordinator,
                        session_lease=session_lease,
                    )
                )
                try:
                    remediation_limit_reached = await _await_shielded_task(eval_task)
                    eval_committed = True
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    eval_commit_exc = exc
                    raise
        else:
            sink = _VoiceStreamSink(
                turn_id=turn_id,
                turn_gen_id=turn_gen_id,
                get_active_turn_fn=get_active_turn_fn,
                get_active_gen_fn=get_active_gen_fn,
                telemetry=turn_telemetry,
            )
            delta_sender_task = asyncio.create_task(
                _drain_text_deltas_to_websocket(
                    sink=sink,
                    websocket=websocket,
                    turn_id=turn_id,
                    session_id=session_id,
                    turn_gen_id=turn_gen_id,
                    telemetry=turn_telemetry,
                )
            )
            if tts_streaming_enabled and sink.is_turn_active():
                start_tts_sender_fn()
                tts_consumer_task = asyncio.create_task(
                    _tts_worker(
                        tts_adapter=tts_adapter,
                        text=None,
                        text_stream=sink.iter_tts_sentences(),
                        tts_out_queue=tts_out_queue,
                        websocket=websocket,
                        session_id=session_id,
                        turn_id=turn_id,
                        turn_gen_id=turn_gen_id,
                        voice=None,
                        language=tts_language_hint,
                        sample_rate=16000,
                        get_active_turn_fn=get_active_turn_fn,
                        get_active_gen_fn=get_active_gen_fn,
                        telemetry=turn_telemetry,
                    )
                )

            orchestrator_db_session = async_session_maker()
            graph = create_agent_graph(llm_service=llm_service, db_session=orchestrator_db_session)
            teacher_saw_node = False
            teacher_reply: Optional[str] = None
            teacher_structured: Optional[Dict[str, Any]] = None
            teacher_speech: Optional[str] = None
            quiz_saw_node = False
            graph_aborted = False

            try:
                async for update in graph.astream(
                    initial_state,
                    stream_mode="updates",
                    config={"configurable": {"stream_sink": sink}},
                ):
                    if not isinstance(update, dict):
                        continue
                    for node_name, node_state in update.items():
                        if isinstance(node_state, dict):
                            result_state.update(node_state)

                        if node_name == "orchestrator" and orchestrator_db_session is not None:
                            await orchestrator_db_session.close()
                            orchestrator_db_session = None

                        if node_name == "performance" and not eval_committed:
                            eval_res_mid = result_state.get("evaluation_result")
                            if isinstance(eval_res_mid, dict):
                                resolved_topic_id = result_state.get("active_topic_id") or (topic.id if topic else None)
                                eval_task = asyncio.create_task(
                                    commit_evaluation_and_memory_atomic(
                                        student_id=student_id,
                                        session_id=session_id,
                                        turn_id=turn_id,
                                        user_message=user_message,
                                        eval_res=eval_res_mid,
                                        perf_data=result_state.get("performance_analysis"),
                                        pending_quiz_meta=pending_quiz_meta,
                                        explicit_topic_id=resolved_topic_id,
                                        fallback_mastery=current_mastery,
                                        turn_gen_id=turn_gen_id,
                                        coordinator=coordinator,
                                        session_lease=session_lease,
                                    )
                                )
                                try:
                                    remediation_limit_reached = await _await_shielded_task(eval_task)
                                    eval_committed = True
                                except asyncio.CancelledError:
                                    raise
                                except Exception as exc:
                                    eval_commit_exc = exc
                                    raise

                        if node_name == "teacher":
                            teacher_saw_node = True
                            teacher_reply = result_state.get("final_response")
                            teacher_structured = result_state.get("structured_content")
                            teacher_speech = result_state.get("speech_text")
                            wf_after_teacher = result_state.get("workflow")
                            if wf_after_teacher not in (
                                WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value,
                                WorkflowType.CONCEPT_REMEDIATION.value,
                            ):
                                await sink.aclose_tts()

                        if node_name == "quiz":
                            quiz_saw_node = True
                            quiz_reply = result_state.get("final_response", "")
                            q_dict = result_state.get("quiz_question")
                            quiz_speech = (
                                result_state.get("speech_text")
                                or (q_dict.get("speech_text") if isinstance(q_dict, dict) else None)
                                or clean_text_for_speech(quiz_reply)
                            )
                            quiz_structured = result_state.get("structured_content")
                            if teacher_saw_node and teacher_reply:
                                result_state["final_response"] = f"{teacher_reply}\n\n---\n\n{quiz_reply}".strip()
                                result_state["structured_content"] = _combine_structured_content(
                                    teacher_structured,
                                    quiz_structured,
                                    result_state.get("active_topic_name") or "Remediation & Quiz",
                                )
                                if teacher_speech and quiz_speech:
                                    result_state["speech_text"] = f"{teacher_speech} {quiz_speech}".strip()
                            if quiz_speech and (teacher_saw_node or sink.sentences_enqueued == 0):
                                await sink.enqueue_tts_sentence(quiz_speech)
                            await sink.aclose_tts()

                # Fallback for non-streaming agents (StudyPlanner, StudentMentor, OutOfScope, or Teacher budget fallback)
                if sink.sentences_enqueued == 0 and not quiz_saw_node:
                    fallback_speech = result_state.get("speech_text") or clean_text_for_speech(
                        result_state.get("final_response", "")
                    )
                    if fallback_speech:
                        for seg in split_sentences_for_speech(fallback_speech):
                            await sink.enqueue_tts_sentence(seg)
            except BaseException:
                graph_aborted = True
                sink.abort_tts()
                raise
            finally:
                if orchestrator_db_session is not None:
                    with contextlib.suppress(Exception):
                        await orchestrator_db_session.close()
                sink.close_text()
                if not graph_aborted:
                    await sink.aclose_tts()
                    turn_telemetry.mark_llm_finished()

            if get_active_turn_fn() != turn_id or get_active_gen_fn() != turn_gen_id:
                logger.debug("Cognitive turn %s superseded after graph stream; dropping.", turn_id)
                turn_telemetry.mark_cancelled("superseded")
                return

        final_reply = result_state.get("final_response", "")
        workflow = result_state.get("workflow", "DIRECT_TEACHING")
        active_agent = result_state.get("current_agent", "TeacherAgent")
        speech_text = result_state.get("speech_text")
        if not speech_text:
            speech_text = clean_text_for_speech(final_reply)
        spoken_language_mode = detect_spoken_language_mode(
            final_reply or speech_text or user_message,
            preferred_language=student_lang,
        )
        effective_tts_language = (
            resolve_tts_language_for_speech(speech_text or final_reply, preferred_language=student_lang)
            if (not turn_language or turn_language in ("indic-auto", "auto"))
            else turn_language
        )
        awaits_response = determine_turn_awaits_response(result_state)

        structured_content = result_state.get("structured_content")
        quiz_question = result_state.get("quiz_question")
        eval_res = result_state.get("evaluation_result")

        if remediation_limit_reached:
            result_state["quiz_question"] = None
            quiz_question = None

        if isinstance(eval_res, dict) and not eval_committed:
            resolved_topic_id = result_state.get("active_topic_id") or (topic.id if topic else None)
            eval_task = asyncio.create_task(
                commit_evaluation_and_memory_atomic(
                    student_id=student_id,
                    session_id=session_id,
                    turn_id=turn_id,
                    user_message=user_message,
                    eval_res=eval_res,
                    perf_data=result_state.get("performance_analysis"),
                    pending_quiz_meta=pending_quiz_meta,
                    explicit_topic_id=resolved_topic_id,
                    fallback_mastery=current_mastery,
                    turn_gen_id=turn_gen_id,
                    coordinator=coordinator,
                    session_lease=session_lease,
                )
            )
            try:
                await _await_shielded_task(eval_task)
                eval_committed = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                eval_commit_exc = exc
                raise

        if coordinator is not None and not await coordinator.validate_turn_generation(
            student_id, session_id, turn_gen_id, lease=session_lease
        ):
            logger.debug("Coordinator fenced stale cognitive turn %s gen %s prior to turn commit.", turn_id, turn_gen_id)
            turn_telemetry.mark_cancelled("superseded")
            return

        merged_usage_events = merge_usage_events(
            result_state.get("llm_usage_events"),
            sink.llm_usage_events if sink is not None else None,
        )
        recorded_usage_summary = summarize_llm_usage(
            merged_usage_events,
            correlation_id=trace_ctx.correlation_id,
        )
        token_usage_json_str = json.dumps(recorded_usage_summary, separators=(",", ":"))

        from backend.app.services.autonomous_goal_service import record_last_teaching_strategy

        record_last_teaching_strategy(
            student_id,
            session_id,
            result_state.get("teaching_strategy"),
        )
        # Record teaching strategy delivery in PersonalTeacherMemoryService when teaching occurred
        executed_agents = {
            h.get("agent")
            for h in (result_state.get("agent_execution_history") or [])
            if isinstance(h, dict)
        }
        if (
            "teaching_agent" in executed_agents or active_agent == "TeacherAgent"
        ) and result_state.get("teaching_strategy"):
            try:
                from backend.app.services.personal_memory_service import PersonalTeacherMemoryService

                async with async_session_maker() as mem_session:
                    async with mem_session.begin():
                        await PersonalTeacherMemoryService.record_teaching_delivery(
                            mem_session,
                            student_id=student_id,
                            strategy_name=str(result_state["teaching_strategy"]),
                            topic_id=result_state.get("active_topic_id") or (topic.id if topic else None),
                            topic_title=result_state.get("active_topic_name") or (topic.chapter_title if topic else None),
                            goal_title=(result_state.get("learning_goal_state") or {}).get("title")
                            or result_state.get("learning_goal"),
                            understanding_check_pending=True,
                            now=now_utc,
                        )
            except Exception:
                pass
        # 4. Cognitive Commit Boundary: Atomic persistence shielded from cancellation
        commit_task = asyncio.create_task(
            commit_cognitive_turn_atomic(
                student_id=student_id,
                session_id=session_id,
                turn_id=turn_id,
                user_message=user_message,
                agent_response=final_reply,
                spoken_response=speech_text,
                agent_name=active_agent,
                intent=workflow,
                latency_breakdown=None,
                token_usage_json=token_usage_json_str,
                turn_gen_id=turn_gen_id,
                interrupted=False,
                played_ms=0.0,
            )
        )
        cancelled_err: Optional[asyncio.CancelledError] = None
        while not commit_task.done():
            try:
                await asyncio.shield(commit_task)
            except asyncio.CancelledError as exc:
                if cancelled_err is None:
                    cancelled_err = exc
            except Exception:
                break

        if commit_task.cancelled():
            raise cancelled_err or asyncio.CancelledError()

        commit_exc = commit_task.exception()
        if commit_exc is not None:
            logger.error("Cognitive commit task failed for turn %s: %s", turn_id, commit_exc, exc_info=commit_exc)
            if (
                cancelled_err is None
                and websocket.client_state == WebSocketState.CONNECTED
                and get_active_turn_fn() == turn_id
            ):
                await websocket.send_text(
                    StreamWarningEvent(
                        warning_code="COGNITIVE_TURN_ERROR",
                        message=f"Tutor turn commit failed: {str(commit_exc)}",
                        session_id=session_id,
                        turn_id=turn_id,
                    ).model_dump_json()
                )
            raise commit_exc

        if cancelled_err is not None:
            logger.debug("Cognitive turn %s commit settled successfully; re-raising original CancelledError.", turn_id)
            raise cancelled_err

        # Persist follow-up generated quiz if applicable and topic exists
        if isinstance(quiz_question, dict) and (
            not pending_quiz_meta or quiz_question.get("question_text") != pending_quiz_meta.get("question_text")
        ):
            resolved_topic_id = result_state.get("active_topic_id") or (topic.id if topic else None)
            if resolved_topic_id:
                quiz_commit_task = asyncio.create_task(
                    commit_generated_quiz_atomic(
                        student_id=student_id,
                        session_id=session_id,
                        topic_id=resolved_topic_id,
                        quiz_question_data=quiz_question,
                    )
                )
                with contextlib.suppress(Exception):
                    persisted_ids = await _await_shielded_task(quiz_commit_task)
                    if persisted_ids:
                        quiz_question["id"] = persisted_ids["id"]
                        quiz_question["quiz_id"] = persisted_ids["quiz_id"]

        # Check turn fencing before outbound transmission
        if get_active_turn_fn() != turn_id or get_active_gen_fn() != turn_gen_id:
            logger.debug("Cognitive turn %s gen %s superseded after DB commit; skipping speech.", turn_id, turn_gen_id)
            turn_telemetry.mark_cancelled("superseded")
            return

        # Drain queued `tutor_text_delta` frames before sending authoritative `TutorResponseReadyEvent`
        if delta_sender_task is not None:
            if sink is not None:
                sink.close_text()
            try:
                await asyncio.wait_for(delta_sender_task, timeout=2.0)
            except asyncio.TimeoutError:
                delta_sender_task.cancel()
                with contextlib.suppress(BaseException):
                    await delta_sender_task

        # 5. Dispatch TutorResponseReadyEvent
        if websocket.client_state == WebSocketState.CONNECTED:
            ready_event = TutorResponseReadyEvent(
                turn_id=turn_id,
                session_id=session_id,
                turn_gen_id=turn_gen_id,
                agent_name=active_agent,
                response_text=final_reply,
                spoken_response=speech_text,
                structured_content=structured_content,
                quiz_question=quiz_question,
                evaluation_result=eval_res,
                spoken_language=effective_tts_language,
                language_mode=spoken_language_mode,
                awaits_response=awaits_response,
                is_streamed=bool(use_llm_streaming),
                stream_status="completed" if use_llm_streaming else "batch",
            )
            await websocket.send_text(ready_event.model_dump_json())

        # 6. Stream / await synthesized speech audio chunks
        if (use_llm_streaming and tts_consumer_task is not None) or (
            not use_llm_streaming
            and tts_streaming_enabled
            and get_active_turn_fn() == turn_id
            and get_active_gen_fn() == turn_gen_id
        ):
            if fsm is not None:
                tr_speak = fsm.begin_speaking(turn_id=turn_id, turn_gen_id=turn_gen_id)
                live_voice_state_registry.update(fsm)
                if emit_voice_state_fn is not None and tr_speak.accepted and tr_speak.previous_state != VoiceState.SPEAKING:
                    await emit_voice_state_fn(
                        tr_speak.state.value,
                        previous_state=tr_speak.previous_state.value,
                        turn_id=turn_id,
                        turn_gen_id=turn_gen_id,
                        awaits_response=awaits_response,
                        language=spoken_language_mode,
                        reason="tts_streaming",
                    )

        if use_llm_streaming:
            if tts_consumer_task is not None:
                try:
                    await tts_consumer_task
                except asyncio.CancelledError:
                    raise
                except Exception as tts_err:
                    logger.warning("Streaming TTS worker exited with error after commit for turn %s: %s", turn_id, tts_err)
        elif (
            tts_streaming_enabled
            and get_active_turn_fn() == turn_id
            and get_active_gen_fn() == turn_gen_id
        ):
            start_tts_sender_fn()
            await _tts_worker(
                tts_adapter=tts_adapter,
                text=speech_text,
                tts_out_queue=tts_out_queue,
                websocket=websocket,
                session_id=session_id,
                turn_id=turn_id,
                turn_gen_id=turn_gen_id,
                voice=None,
                language=effective_tts_language,
                sample_rate=16000,
                get_active_turn_fn=get_active_turn_fn,
                get_active_gen_fn=get_active_gen_fn,
                telemetry=turn_telemetry,
            )

        if sink is not None and sink.errors:
            turn_telemetry.mark_failed(sink.errors[0].error_code)
            if fsm is not None:
                fsm.enter_recovering(error_code=sink.errors[0].error_code)
                live_voice_state_registry.update(fsm)
        elif get_active_turn_fn() != turn_id or get_active_gen_fn() != turn_gen_id:
            turn_telemetry.mark_cancelled("superseded")
        else:
            turn_telemetry.mark_completed()
            if fsm is not None:
                tr_done = fsm.finish_turn(
                    turn_id=turn_id,
                    turn_gen_id=turn_gen_id,
                    awaits_student_response=awaits_response,
                    language=spoken_language_mode,
                )
                live_voice_state_registry.update(fsm)
                if emit_voice_state_fn is not None and tr_done.accepted:
                    await emit_voice_state_fn(
                        tr_done.state.value,
                        previous_state=tr_done.previous_state.value,
                        turn_id=turn_id,
                        turn_gen_id=turn_gen_id,
                        awaits_response=awaits_response,
                        language=spoken_language_mode,
                        reason="turn_completed",
                        next_action="await_student_answer" if awaits_response else "ready",
                    )
            if include_voice_state and websocket.client_state == WebSocketState.CONNECTED:
                metrics_ms = turn_telemetry.compute_metrics()
                agg_usage = (recorded_usage_summary or {}).get("aggregate") or {}
                await websocket.send_text(
                    VoiceTelemetryEvent(
                        session_id=session_id,
                        turn_id=turn_id,
                        turn_gen_id=turn_gen_id,
                        outcome=turn_telemetry.outcome,
                        stt_latency_ms=metrics_ms.get("stt_finalization_latency_ms"),
                        llm_ttft_ms=metrics_ms.get("llm_ttft_ms"),
                        llm_generation_ms=metrics_ms.get("llm_generation_duration_ms"),
                        tts_ttfb_ms=metrics_ms.get("time_to_first_audio_chunk_ms"),
                        end_to_end_ms=metrics_ms.get("total_voice_turn_duration_ms"),
                        llm_calls=int(agg_usage.get("llm_call_count") or 0),
                        total_tokens=agg_usage.get("total_tokens"),
                    ).model_dump_json()
                )

    except asyncio.CancelledError:
        logger.debug("Cognitive turn %s cancelled by barge-in or new turn.", turn_id)
        turn_telemetry.mark_cancelled("barge_in_or_cancel")
        raise
    except StaleTurnGenerationError:
        logger.debug("Cognitive turn %s fenced as stale generation %s prior to commit.", turn_id, turn_gen_id)
        turn_telemetry.mark_cancelled("superseded")
        return
    except Exception as exc:
        turn_telemetry.mark_failed(type(exc).__name__)
        if (commit_exc is not None and commit_exc is exc) or (eval_commit_exc is not None and eval_commit_exc is exc):
            raise
        logger.error("Cognitive turn %s encountered unexpected exception: %s", turn_id, exc, exc_info=True)
        if fsm is not None:
            tr_rec = fsm.enter_recovering(error_code=type(exc).__name__)
            live_voice_state_registry.update(fsm)
            if emit_voice_state_fn is not None and tr_rec.accepted:
                with contextlib.suppress(Exception):
                    await emit_voice_state_fn(
                        tr_rec.state.value,
                        previous_state=tr_rec.previous_state.value,
                        turn_id=turn_id,
                        turn_gen_id=turn_gen_id,
                        reason=type(exc).__name__,
                    )
        if websocket.client_state == WebSocketState.CONNECTED and get_active_turn_fn() == turn_id:
            await websocket.send_text(
                StreamWarningEvent(
                    warning_code="COGNITIVE_TURN_ERROR",
                    message="Response generation encountered a temporary error. Please try again.",
                    session_id=session_id,
                    turn_id=turn_id,
                ).model_dump_json()
            )
    finally:
        if sink is not None:
            sink.close_text()
            sink.abort_tts()
        for bg_task in (delta_sender_task, tts_consumer_task):
            if bg_task is not None and not bg_task.done():
                bg_task.cancel()
        pending_bg = [t for t in (delta_sender_task, tts_consumer_task) if t is not None]
        if pending_bg:
            await asyncio.gather(*pending_bg, return_exceptions=True)
        if tts_consumer_task is not None:
            with contextlib.suppress(asyncio.QueueFull):
                tts_out_queue.put_nowait(None)
        if turn_telemetry.outcome == "in_progress":
            turn_telemetry.mark_cancelled("interrupted")
        summary_dict = turn_telemetry.to_summary_dict()
        logger.info("Streaming voice turn telemetry: %s", json.dumps(summary_dict))
        op_sink = getattr(getattr(websocket, "app", None), "state", None)
        tel_sink = getattr(op_sink, "telemetry_sink", None) if op_sink is not None else None
        if recorded_usage_summary is None:
            merged_usage_events = merge_usage_events(
                result_state.get("llm_usage_events"),
                sink.llm_usage_events if sink is not None else None,
            )
            recorded_usage_summary = summarize_llm_usage(
                merged_usage_events,
                correlation_id=trace_ctx.correlation_id,
            )
        record_usage_telemetry(
            tel_sink,
            recorded_usage_summary,
            component="voice",
            correlation_id=trace_ctx.correlation_id,
            trace_id=trace_ctx.trace_id,
        )
        if tel_sink is not None:
            tel_sink.record_event(
                "voice_turn",
                component="voice",
                outcome=turn_telemetry.outcome,
                correlation_id=trace_ctx.correlation_id,
                trace_id=trace_ctx.trace_id,
                duration_ms=summary_dict.get("metrics_ms", {}).get("total_voice_turn_duration_ms"),
                attributes={
                    "turn_id": turn_id,
                    "turn_gen_id": turn_gen_id,
                    "error_code": summary_dict.get("error_code"),
                    "cancel_reason": summary_dict.get("cancel_reason"),
                },
            )


@router.get("/session/{session_id}/state")
async def get_voice_session_state(
    session_id: str,
    current_student: Student = Depends(get_current_student),
    db: AsyncSession = Depends(get_db),
):
    """
    Retrieve student-scoped conversational continuity and deterministic voice state
    for resuming a session across reconnects or switching between voice and text.
    """
    from backend.app.db.models.student import Student as StudentModel

    _ = StudentModel
    sess_row = (
        await db.execute(
            select(ConversationSession).where(ConversationSession.id == session_id)
        )
    ).scalar_one_or_none()
    if sess_row is not None and sess_row.student_id != current_student.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied for voice session owned by another student.",
        )

    live_state = live_voice_state_registry.get(current_student.id, session_id)
    awaits_response = bool(sess_row and sess_row.active_question_id)
    default_state = (
        VoiceState.WAITING_FOR_RESPONSE.value
        if awaits_response
        else VoiceState.IDLE.value
    )
    preferred_lang = getattr(current_student, "preferred_language", "en-IN") or "en-IN"
    return {
        "session_id": session_id,
        "student_id": current_student.id,
        "state": (live_state or {}).get("state", default_state),
        "awaits_student_response": bool(
            (live_state or {}).get("awaits_student_response", awaits_response)
        ),
        "active_turn_id": (live_state or {}).get("active_turn_id"),
        "active_turn_gen_id": (live_state or {}).get("active_turn_gen_id"),
        "last_completed_turn_id": (live_state or {}).get("last_completed_turn_id"),
        "active_topic_id": sess_row.remediation_topic_id if sess_row else None,
        "active_topic": sess_row.active_topic if sess_row else None,
        "active_question_id": sess_row.active_question_id if sess_row else None,
        "preferred_language": (live_state or {}).get("preferred_language", preferred_lang),
        "is_live_connected": live_state is not None,
    }


@router.websocket("/stream")
async def voice_stream_endpoint(
    websocket: WebSocket,
    db: AsyncSession = Depends(get_db),
) -> None:
    """
    WebSocket streaming endpoint for bidirectional voice interaction (WSS /api/v1/voice/stream).
    Validates Origin and rejects query-string JWTs BEFORE accepting the handshake,
    then enforces first-frame JSON JWT authentication, session scoping, bounded buffering,
    turn fencing, and full-duplex orchestration.
    """
    ws_corr_id = ensure_correlation_id(
        websocket.headers.get("x-correlation-id") or websocket.headers.get("x-request-id")
    )
    ws_trace_id = normalize_correlation_id(websocket.headers.get("x-trace-id"))

    # 0. Reject new WebSocket upgrades cleanly if server is shutting down
    if get_shutdown_coordinator().is_shutting_down():
        logger.info("Rejected WebSocket upgrade during server shutdown (1001 Going Away).")
        await websocket.close(code=status.WS_1001_GOING_AWAY, reason="Server shutting down")
        return

    # 1. Validate Origin header strictly BEFORE accepting connection
    origin = websocket.headers.get("origin")
    if not origin:
        logger.warning("Rejected WebSocket upgrade missing Origin header.")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    if not is_origin_allowed(origin):
        safe_origin = normalize_origin(origin)[:128]
        logger.warning("Rejected WebSocket upgrade from disallowed origin: %s", safe_origin)
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    # 2. Reject bearer JWT authentication via URL query parameter (?token=...)
    if "token" in websocket.query_params:
        logger.warning("Rejected WebSocket upgrade attempting query-string token authentication.")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    # 2b. Pre-accept IP handshake rate limit (honors TRUSTED_PROXY_IPS)
    ws_client_ip = resolve_client_ip(websocket)
    ip_quota = await ws_connect_ip_limiter.consume(
        db, ws_client_ip, scope="ip", raise_on_limit=False
    )
    if not ip_quota.allowed:
        logger.warning("Rejected WebSocket upgrade exceeding IP handshake rate limit.")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket.accept()

    conn_entry = _ActiveVoiceConnection(
        websocket=websocket,
        shutdown_event=asyncio.Event(),
        done_event=asyncio.Event(),
        endpoint_task=asyncio.current_task(),
    )
    with _connections_lock:
        _active_voice_connections[websocket] = conn_entry

    student_id: Optional[str] = None
    session_id: Optional[str] = None
    coordinator = getattr(websocket.app.state, "voice_coordinator", None) or _voice_coordinator
    session_lease: Optional[SessionLease] = None
    entered_stream_loop = False
    try:
        if get_shutdown_coordinator().is_shutting_down():
            conn_entry.shutdown_event.set()
            if websocket.client_state == WebSocketState.CONNECTED:
                await websocket.close(code=status.WS_1001_GOING_AWAY, reason="Server shutting down")
            return

        # 3. Require first-frame JSON authentication before any streaming operations
        try:
            first_msg = await _receive_or_shutdown(
                websocket,
                conn_entry,
                timeout=AUTH_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            await websocket.send_text(
                AuthErrorEvent(message="Authentication handshake timed out.").model_dump_json()
            )
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        if first_msg is None or first_msg.get("type") == "websocket.disconnect":
            return

        if "text" not in first_msg:
            await websocket.send_text(
                AuthErrorEvent(message="Initial message must be a JSON authentication frame.").model_dump_json()
            )
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        try:
            client_event = parse_client_event(first_msg["text"])
        except Exception as parse_err:
            corr_id = make_correlation_id()
            logger.warning("Invalid WebSocket auth frame [ref=%s] (%s)", corr_id, type(parse_err).__name__)
            await websocket.send_text(
                AuthErrorEvent(message=format_client_error("Invalid authentication frame.", corr_id)).model_dump_json()
            )
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        if not isinstance(client_event, ClientAuthEvent):
            await websocket.send_text(
                AuthErrorEvent(
                    message="Authentication required before streaming operations."
                ).model_dump_json()
            )
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        student_id = await _authenticate_token(client_event.token, db=db)
        if not student_id:
            await websocket.send_text(
                AuthErrorEvent(message="Authentication failed: invalid, expired, or revoked token.").model_dump_json()
            )
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        ws_std_quota = await ws_connect_student_limiter.consume_for_student(
            db, student_id, raise_on_limit=False
        )
        if not ws_std_quota.allowed:
            await websocket.send_text(
                AuthErrorEvent(
                    message=f"Rate limit exceeded: retry after {ws_std_quota.retry_after_seconds}s."
                ).model_dump_json()
            )
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        if get_shutdown_coordinator().is_shutting_down():
            conn_entry.shutdown_event.set()
            if websocket.client_state == WebSocketState.CONNECTED:
                await websocket.close(code=status.WS_1001_GOING_AWAY, reason="Server shutting down")
            return

        session_id = client_event.session_id or f"sess_{uuid.uuid4().hex[:12]}"

        # Enforce session uniqueness per (student_id, session_id) via coordinator lease + local socket registry
        session_key = (student_id, session_id)
        async with _sessions_lock:
            with _connections_lock:
                existing_ws = _active_voice_sessions.get(session_key)
                is_existing_connected = (
                    existing_ws is not None
                    and existing_ws.client_state == WebSocketState.CONNECTED
                )
            if is_existing_connected:
                    logger.warning(
                        "Duplicate WebSocket connection for student %s session %s rejected.",
                        student_id, session_id,
                    )
                    await websocket.send_text(
                        AuthErrorEvent(message="Duplicate connection for active session. Close existing session first.").model_dump_json()
                    )
                    await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
                    return
            session_lease = await coordinator.acquire_lease(student_id, session_id)
            if session_lease is None:
                logger.warning(
                    "Voice coordinator rejected duplicate session lease for student %s session %s.",
                    student_id, session_id,
                )
                await websocket.send_text(
                    AuthErrorEvent(message="Duplicate connection for active session. Close existing session first.").model_dump_json()
                )
                await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
                return
            with _connections_lock:
                _active_voice_sessions[session_key] = websocket

        include_config = (
            websocket.query_params.get("config") in ("1", "true", "True")
            or bool(getattr(client_event, "include_config", False) if "client_event" in locals() else False)
        )
        include_voice_state = (
            websocket.query_params.get("voice_state") in ("1", "true", "True")
            or bool(getattr(client_event, "include_voice_state", False) if "client_event" in locals() else False)
        )
        initial_awaits = False
        student_pref_lang = "en-IN"
        if include_voice_state:
            try:
                sess_init = (
                    await db.execute(
                        select(ConversationSession).where(
                            ConversationSession.id == session_id,
                            ConversationSession.student_id == student_id,
                        )
                    )
                ).scalar_one_or_none()
                if sess_init and sess_init.active_question_id:
                    initial_awaits = True
                st_init = await db.get(Student, student_id)
                if st_init and st_init.preferred_language:
                    student_pref_lang = st_init.preferred_language
            except Exception:
                pass

        await websocket.send_text(
            AuthSuccessEvent(student_id=student_id, session_id=session_id).model_dump_json()
        )

        if include_config:
            await websocket.send_text(
                SessionConfigEvent(
                    session_id=session_id,
                    student_id=student_id,
                    sample_rate=16000,
                    inbound_protocol="AITM_v1",
                    outbound_protocol="AITU_v1",
                ).model_dump_json()
            )
        entered_stream_loop = True
    finally:
        if not entered_stream_loop:
            try:
                if session_lease is not None:
                    try:
                        await coordinator.release_lease(session_lease)
                    except Exception:
                        pass
            finally:
                with _connections_lock:
                    if student_id and session_id and _active_voice_sessions.get((student_id, session_id)) is websocket:
                        _active_voice_sessions.pop((student_id, session_id), None)
                    _active_voice_connections.pop(websocket, None)
                conn_entry.done_event.set()

    # 3. Connection is authenticated — enter streaming message loop
    active_turn_id: Optional[str] = None
    current_turn_gen_id: int = 0
    active_turn_gen_id: Optional[int] = None
    active_session_id: str = session_id or ""
    turn_audio_closed: bool = False
    last_inbound_seq: int = -1
    audio_queue: asyncio.Queue[Optional[bytes]] = asyncio.Queue(maxsize=AUDIO_QUEUE_MAXSIZE)
    tts_out_queue: asyncio.Queue[Optional[bytes]] = asyncio.Queue(maxsize=20)
    stt_task: Optional[asyncio.Task] = None
    cognitive_task: Optional[asyncio.Task] = None
    tts_task: Optional[asyncio.Task] = None
    tts_sender_task: Optional[asyncio.Task] = None
    # Transient turn telemetry mapping for active session (Correction 2: not persisted in DB)
    session_turn_telemetry: Dict[str, Dict[str, Any]] = {}
    telemetry_store = StreamingTelemetryStore(max_entries=100)
    active_turn_language: Optional[str] = None
    fsm = VoiceConversationStateMachine(
        student_id=student_id or "",
        session_id=active_session_id,
        initial_awaits_response=initial_awaits,
        preferred_language=student_pref_lang,
    )
    live_voice_state_registry.update(fsm)

    async def emit_voice_state(
        state_val: str,
        *,
        previous_state: Optional[str] = None,
        turn_id: Optional[str] = None,
        turn_gen_id: Optional[int] = None,
        awaits_response: Optional[bool] = None,
        language: Optional[str] = None,
        reason: Optional[str] = None,
        next_action: Optional[str] = None,
    ) -> None:
        if not include_voice_state or websocket.client_state != WebSocketState.CONNECTED:
            return
        await websocket.send_text(
            VoiceStateEvent(
                state=state_val,
                previous_state=previous_state,
                session_id=active_session_id,
                turn_id=turn_id,
                turn_gen_id=turn_gen_id,
                awaits_response=bool(fsm.awaits_student_response if awaits_response is None else awaits_response),
                language=language or fsm.preferred_language,
                reason=reason,
                next_action=next_action,
            ).model_dump_json()
        )

    if include_voice_state:
        await emit_voice_state(
            fsm.state.value,
            awaits_response=fsm.awaits_student_response,
            language=fsm.preferred_language,
            reason="session_ready",
            next_action="await_student_answer" if fsm.awaits_student_response else "ready",
        )

    def get_active_turn() -> Optional[str]:
        return active_turn_id

    def get_active_gen() -> Optional[int]:
        return active_turn_gen_id

    def start_tts_sender() -> None:
        nonlocal tts_sender_task
        if tts_sender_task and not tts_sender_task.done():
            tts_sender_task.cancel()
        tts_sender_task = asyncio.create_task(
            _tts_sender(
                queue=tts_out_queue,
                websocket=websocket,
                get_active_turn_fn=get_active_turn,
                get_active_gen_fn=get_active_gen,
                telemetry_lookup_fn=telemetry_store.get_by_gen,
            )
        )

    def _consume_task_exception(done_task: asyncio.Task) -> None:
        if not done_task.cancelled():
            done_task.exception()

    def on_stt_empty() -> None:
        nonlocal active_turn_id, turn_audio_closed
        tr_empty = fsm.complete_empty_speech()
        live_voice_state_registry.update(fsm)
        active_turn_id = None
        turn_audio_closed = False
        if include_voice_state and websocket.client_state == WebSocketState.CONNECTED:
            async def _notify_empty():
                await emit_voice_state(
                    tr_empty.state.value,
                    previous_state=tr_empty.previous_state.value,
                    reason="empty_speech",
                    awaits_response=fsm.awaits_student_response,
                )
                await websocket.send_text(
                    StreamWarningEvent(
                        warning_code="EMPTY_SPEECH",
                        message="I didn't catch that clearly. Please speak again or type your question.",
                        session_id=active_session_id,
                    ).model_dump_json()
                )
            t_empty = asyncio.create_task(_notify_empty())
            t_empty.add_done_callback(_consume_task_exception)

    def on_stt_completed(final_text: str) -> None:
        nonlocal cognitive_task
        if active_turn_id is None or not fsm.mark_stt_dispatched(active_turn_id, active_turn_gen_id):
            logger.debug("Duplicate or stale STT completion suppressed for turn %s gen %s", active_turn_id, active_turn_gen_id)
            return
        if cognitive_task and not cognitive_task.done():
            cognitive_task.cancel()
        turn_rec = None
        if active_turn_id is not None:
            turn_rec = telemetry_store.get(active_turn_id, active_turn_gen_id)
            if turn_rec is None:
                turn_rec = telemetry_store.start_turn(active_turn_id, active_turn_gen_id)
        cognitive_task = asyncio.create_task(
            _execute_cognitive_turn(
                student_id=student_id,
                session_id=active_session_id,
                turn_id=active_turn_id,
                turn_gen_id=active_turn_gen_id,
                user_message=final_text,
                websocket=websocket,
                tts_adapter=tts_adapter,
                llm_service=llm_service,
                get_active_turn_fn=get_active_turn,
                get_active_gen_fn=get_active_gen,
                tts_out_queue=tts_out_queue,
                start_tts_sender_fn=start_tts_sender,
                telemetry=turn_rec,
                coordinator=coordinator,
                session_lease=session_lease,
                correlation_id=ws_corr_id,
                trace_id=ws_trace_id,
                fsm=fsm,
                emit_voice_state_fn=emit_voice_state,
                include_voice_state=include_voice_state,
                turn_language=active_turn_language,
            )
        )
        cognitive_task.add_done_callback(_consume_task_exception)

    stt_adapter = getattr(websocket.app.state, "stt_service", None)
    tts_adapter = getattr(websocket.app.state, "tts_service", None)
    llm_service = getattr(websocket.app.state, "llm_service", None)

    try:
        while True:
            msg = await _receive_or_shutdown(websocket, conn_entry)
            if msg is None or msg["type"] == "websocket.disconnect":
                break

            # Handle JSON client control events
            if "text" in msg:
                raw_text = msg["text"]
                try:
                    event = parse_client_event(raw_text)
                except Exception as parse_err:
                    corr_id = make_correlation_id()
                    logger.warning("Invalid WebSocket client event [ref=%s] (%s)", corr_id, type(parse_err).__name__)
                    await websocket.send_text(
                        StreamWarningEvent(
                            warning_code="INVALID_CLIENT_EVENT",
                            message=format_client_error("Invalid client control event.", corr_id),
                            session_id=session_id,
                            turn_id=active_turn_id,
                        ).model_dump_json()
                    )
                    continue

                if isinstance(event, ClientPingEvent):
                    if session_lease is not None:
                        renewed = await coordinator.renew_lease(session_lease)
                        if renewed is not None:
                            session_lease = renewed
                    await websocket.send_text(PongEvent().model_dump_json())

                elif isinstance(event, ClientGetConfigEvent):
                    await websocket.send_text(
                        SessionConfigEvent(
                            session_id=active_session_id,
                            student_id=student_id or "",
                            sample_rate=16000,
                            inbound_protocol="AITM_v1",
                            outbound_protocol="AITU_v1",
                        ).model_dump_json()
                    )

                elif isinstance(event, StartTurnEvent):
                    if fsm.is_duplicate_turn(event.turn_id):
                        await websocket.send_text(
                            StreamWarningEvent(
                                warning_code="DUPLICATE_TURN",
                                message="Ignored duplicate turn request.",
                                session_id=event.session_id or active_session_id,
                                turn_id=event.turn_id,
                            ).model_dump_json()
                        )
                        continue

                    # Enforce turn-level student quota & provider quota (zero DB writes on audio frames)
                    turn_quota = await voice_turn_student_limiter.consume_for_student(
                        db, student_id, raise_on_limit=False
                    )
                    if not turn_quota.allowed:
                        await websocket.send_text(
                            StreamWarningEvent(
                                warning_code="RATE_LIMITED",
                                message=(
                                    f"Voice turn rate limit exceeded: maximum {turn_quota.limit} turns per window. "
                                    f"Retry after {turn_quota.retry_after_seconds}s."
                                ),
                                session_id=event.session_id or active_session_id,
                                turn_id=event.turn_id,
                            ).model_dump_json()
                        )
                        continue

                    if event.text:
                        prov_quota = await tts_provider_quota.check(db, raise_on_limit=False)
                    else:
                        prov_quota = await stt_provider_quota.check(db, raise_on_limit=False)
                    if not prov_quota.allowed:
                        await websocket.send_text(
                            StreamWarningEvent(
                                warning_code="PROVIDER_RATE_LIMITED",
                                message=f"AI provider quota exceeded. Retry after {prov_quota.retry_after_seconds}s.",
                                session_id=event.session_id or active_session_id,
                                turn_id=event.turn_id,
                            ).model_dump_json()
                        )
                        continue

                    # Cancel any prior active tasks and flush leftover queues
                    if stt_task and not stt_task.done():
                        stt_task.cancel()
                    if cognitive_task and not cognitive_task.done():
                        cognitive_task.cancel()
                    if tts_task and not tts_task.done():
                        tts_task.cancel()
                    if tts_sender_task and not tts_sender_task.done():
                        tts_sender_task.cancel()
                    while not audio_queue.empty():
                        try:
                            audio_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    while not tts_out_queue.empty():
                        try:
                            tts_out_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break

                    if active_turn_id is not None:
                        prev_rec = telemetry_store.get(active_turn_id, active_turn_gen_id)
                        if prev_rec is not None:
                            prev_rec.mark_cancelled("superseded_by_new_turn")

                    if session_lease is not None:
                        assigned_gen = await coordinator.next_turn_generation(session_lease)
                        if assigned_gen is None:
                            await websocket.send_text(
                                StreamWarningEvent(
                                    warning_code="SESSION_LEASE_LOST",
                                    message="Voice session ownership lease expired or was superseded.",
                                    session_id=active_session_id,
                                    turn_id=event.turn_id,
                                ).model_dump_json()
                            )
                            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
                            break
                        current_turn_gen_id = assigned_gen
                    else:
                        current_turn_gen_id += 1
                    active_turn_gen_id = current_turn_gen_id
                    active_turn_id = event.turn_id
                    active_turn_language = event.language_code
                    if event.session_id:
                        active_session_id = event.session_id
                    fsm.session_id = active_session_id
                    tr_start = fsm.start_turn(
                        turn_id=event.turn_id,
                        turn_gen_id=active_turn_gen_id,
                        text_only=bool(event.text),
                        language=event.language_code,
                    )
                    live_voice_state_registry.update(fsm)
                    turn_audio_closed = False
                    last_inbound_seq = -1
                    audio_queue = asyncio.Queue(maxsize=AUDIO_QUEUE_MAXSIZE)
                    tts_out_queue = asyncio.Queue(maxsize=20)
                    current_turn_rec = telemetry_store.start_turn(
                        turn_id=event.turn_id,
                        turn_gen_id=active_turn_gen_id,
                    )
                    if tr_start.accepted:
                        await emit_voice_state(
                            tr_start.state.value,
                            previous_state=tr_start.previous_state.value,
                            turn_id=event.turn_id,
                            turn_gen_id=active_turn_gen_id,
                            awaits_response=fsm.awaits_student_response,
                            language=fsm.preferred_language,
                            reason="start_turn",
                        )

                    if event.text:
                        # Client requested speech synthesis for this turn
                        if not tts_adapter or not getattr(tts_adapter.capabilities, "supports_streaming", False):
                            provider = getattr(tts_adapter, "provider_name", "unknown")
                            current_turn_rec.mark_failed("tts_unsupported_capability")
                            await websocket.send_text(
                                AudioChunkFailed(
                                    chunk_index=0,
                                    error_code="UNSUPPORTED_CAPABILITY",
                                    message=f"TTS provider '{provider}' does not support streaming synthesis.",
                                    session_id=active_session_id,
                                    turn_id=event.turn_id,
                                    turn_gen_id=active_turn_gen_id,
                                    is_transient=False,
                                ).model_dump_json()
                            )
                        else:
                            start_tts_sender()
                            tts_task = asyncio.create_task(
                                _tts_worker(
                                    tts_adapter=tts_adapter,
                                    text=event.text,
                                    tts_out_queue=tts_out_queue,
                                    websocket=websocket,
                                    session_id=active_session_id,
                                    turn_id=event.turn_id,
                                    turn_gen_id=active_turn_gen_id,
                                    voice=None,
                                    language=event.language_code,
                                    sample_rate=event.sample_rate,
                                    get_active_turn_fn=get_active_turn,
                                    get_active_gen_fn=get_active_gen,
                                    telemetry=current_turn_rec,
                                )
                            )
                    else:
                        # Check STT adapter streaming capability
                        if not stt_adapter or not getattr(stt_adapter.capabilities, "supports_streaming", False):
                            provider = getattr(stt_adapter, "provider_name", "unknown")
                            current_turn_rec.mark_failed("stt_unsupported_capability")
                            await websocket.send_text(
                                STTError(
                                    error_code="UNSUPPORTED_CAPABILITY",
                                    message=f"STT provider '{provider}' does not support streaming transcription.",
                                    session_id=active_session_id,
                                    turn_id=event.turn_id,
                                    is_transient=False,
                                ).model_dump_json()
                            )
                        else:
                            stt_task = asyncio.create_task(
                                _stt_worker(
                                    stt_adapter=stt_adapter,
                                    audio_queue=audio_queue,
                                    websocket=websocket,
                                    session_id=active_session_id,
                                    turn_id=event.turn_id,
                                    language_code=event.language_code,
                                    sample_rate=event.sample_rate,
                                    get_active_turn_fn=get_active_turn,
                                    on_stt_completed_fn=on_stt_completed,
                                    on_stt_empty_fn=on_stt_empty,
                                    telemetry=current_turn_rec,
                                )
                            )

                elif isinstance(event, ClientSynthesizeEvent):
                    # Enforce turn-level student & TTS provider quotas before cancelling/synthesizing
                    synth_quota = await voice_turn_student_limiter.consume_for_student(
                        db, student_id, raise_on_limit=False
                    )
                    if not synth_quota.allowed:
                        await websocket.send_text(
                            StreamWarningEvent(
                                warning_code="RATE_LIMITED",
                                message=(
                                    f"Voice synthesis rate limit exceeded. "
                                    f"Retry after {synth_quota.retry_after_seconds}s."
                                ),
                                session_id=event.session_id or active_session_id,
                                turn_id=event.turn_id,
                            ).model_dump_json()
                        )
                        continue

                    prov_quota = await tts_provider_quota.check(db, raise_on_limit=False)
                    if not prov_quota.allowed:
                        await websocket.send_text(
                            StreamWarningEvent(
                                warning_code="PROVIDER_RATE_LIMITED",
                                message=f"TTS provider quota exceeded. Retry after {prov_quota.retry_after_seconds}s.",
                                session_id=event.session_id or active_session_id,
                                turn_id=event.turn_id,
                            ).model_dump_json()
                        )
                        continue

                    # Explicit streaming speech synthesis request
                    if stt_task and not stt_task.done():
                        stt_task.cancel()
                    if cognitive_task and not cognitive_task.done():
                        cognitive_task.cancel()
                    if tts_task and not tts_task.done():
                        tts_task.cancel()
                    if tts_sender_task and not tts_sender_task.done():
                        tts_sender_task.cancel()
                    while not audio_queue.empty():
                        try:
                            audio_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    while not tts_out_queue.empty():
                        try:
                            tts_out_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break

                    if session_lease is not None:
                        assigned_gen = await coordinator.next_turn_generation(session_lease)
                        if assigned_gen is None:
                            await websocket.send_text(
                                StreamWarningEvent(
                                    warning_code="SESSION_LEASE_LOST",
                                    message="Voice session ownership lease expired or was superseded.",
                                    session_id=active_session_id,
                                    turn_id=event.turn_id,
                                ).model_dump_json()
                            )
                            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
                            break
                        current_turn_gen_id = assigned_gen
                    else:
                        current_turn_gen_id += 1
                    active_turn_gen_id = current_turn_gen_id
                    active_turn_id = event.turn_id
                    if event.session_id:
                        active_session_id = event.session_id
                    turn_audio_closed = True
                    tts_out_queue = asyncio.Queue(maxsize=20)

                    if not tts_adapter or not getattr(tts_adapter.capabilities, "supports_streaming", False):
                        provider = getattr(tts_adapter, "provider_name", "unknown")
                        await websocket.send_text(
                            AudioChunkFailed(
                                chunk_index=0,
                                error_code="UNSUPPORTED_CAPABILITY",
                                message=f"TTS provider '{provider}' does not support streaming synthesis.",
                                session_id=active_session_id,
                                turn_id=event.turn_id,
                                turn_gen_id=active_turn_gen_id,
                                is_transient=False,
                            ).model_dump_json()
                        )
                    else:
                        start_tts_sender()
                        tts_task = asyncio.create_task(
                            _tts_worker(
                                tts_adapter=tts_adapter,
                                text=event.text,
                                tts_out_queue=tts_out_queue,
                                websocket=websocket,
                                session_id=active_session_id,
                                turn_id=event.turn_id,
                                turn_gen_id=active_turn_gen_id,
                                voice=event.voice,
                                language=event.language,
                                sample_rate=event.sample_rate,
                                get_active_turn_fn=get_active_turn,
                                get_active_gen_fn=get_active_gen,
                            )
                        )

                elif isinstance(event, EndTurnEvent):
                    tr_end = fsm.end_listening(event.turn_id)
                    if event.turn_id == active_turn_id and tr_end.accepted:
                        live_voice_state_registry.update(fsm)
                        turn_audio_closed = True
                        await emit_voice_state(
                            tr_end.state.value,
                            previous_state=tr_end.previous_state.value,
                            turn_id=event.turn_id,
                            turn_gen_id=active_turn_gen_id,
                            awaits_response=fsm.awaits_student_response,
                            reason="end_turn",
                        )
                        # Feed None sentinel into queue to indicate end of audio input
                        try:
                            audio_queue.put_nowait(None)
                        except asyncio.QueueFull:
                            # Drop one frame to ensure terminal sentinel is delivered
                            try:
                                audio_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                pass
                            audio_queue.put_nowait(None)

                elif isinstance(event, ClientPlaybackCompleted):
                    logger.debug(
                        "Client playback completed for turn %s (played: %s ms, gen: %s)",
                        event.turn_id,
                        event.total_played_ms,
                        event.turn_gen_id,
                    )
                    session_turn_telemetry[event.turn_id] = {
                        "turn_gen_id": event.turn_gen_id,
                        "interrupted": False,
                        "played_ms": event.total_played_ms,
                    }

                elif isinstance(event, ClientBargeInEvent):
                    if active_turn_id == event.turn_id or active_turn_id is not None:
                        cancelled_turn = active_turn_id or event.turn_id
                        cancelled_gen = active_turn_gen_id
                        await coordinator.publish_barge_in(
                            student_id,
                            active_session_id,
                            cancelled_turn,
                            turn_gen_id=cancelled_gen,
                            reason=event.reason or "client_barge_in",
                            source_worker_id=session_lease.worker_id if session_lease else None,
                        )
                        cancelled_rec = telemetry_store.get(cancelled_turn, cancelled_gen)
                        if cancelled_rec is not None:
                            cancelled_rec.mark_cancelled(event.reason or "client_barge_in")
                        session_turn_telemetry[cancelled_turn] = {
                            "turn_gen_id": cancelled_gen,
                            "interrupted": True,
                            "played_ms": 0.0,
                        }
                        active_turn_id = None
                        active_turn_gen_id = None
                        turn_audio_closed = False
                        tr_int = fsm.interrupt(
                            turn_id=cancelled_turn,
                            reason=event.reason or "client_barge_in",
                        )
                        live_voice_state_registry.update(fsm)
                        if stt_task and not stt_task.done():
                            stt_task.cancel()
                        if cognitive_task and not cognitive_task.done():
                            cognitive_task.cancel()
                        if tts_task and not tts_task.done():
                            tts_task.cancel()
                        if tts_sender_task and not tts_sender_task.done():
                            tts_sender_task.cancel()
                        while not audio_queue.empty():
                            try:
                                audio_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                break
                        while not tts_out_queue.empty():
                            try:
                                tts_out_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                break

                        await websocket.send_text(
                            AudioStreamCancelled(
                                reason=event.reason or "client_barge_in",
                                session_id=event.session_id or active_session_id,
                                turn_id=cancelled_turn,
                                turn_gen_id=cancelled_gen,
                            ).model_dump_json()
                        )
                        await emit_voice_state(
                            tr_int.state.value,
                            previous_state=tr_int.previous_state.value,
                            turn_id=cancelled_turn,
                            turn_gen_id=cancelled_gen,
                            awaits_response=fsm.awaits_student_response,
                            reason=event.reason or "client_barge_in",
                        )

            # Handle binary PCM audio chunks
            elif "bytes" in msg:
                audio_bytes = msg["bytes"]
                if not active_turn_id:
                    await websocket.send_text(
                        StreamWarningEvent(
                            warning_code="NO_ACTIVE_TURN",
                            message="Audio frame rejected: no active turn in progress.",
                            session_id=session_id,
                        ).model_dump_json()
                    )
                    continue

                if turn_audio_closed:
                    await websocket.send_text(
                        StreamWarningEvent(
                            warning_code="TURN_ALREADY_ENDED",
                            message="Audio frame rejected: turn audio input already completed.",
                            session_id=session_id,
                            turn_id=active_turn_id,
                        ).model_dump_json()
                    )
                    continue

                try:
                    mic_header, pcm_payload = unpack_inbound_audio_frame(audio_bytes)
                except ValueError as parse_err:
                    corr_id = make_correlation_id()
                    logger.warning("Malformed microphone frame [ref=%s] (%s)", corr_id, type(parse_err).__name__)
                    await websocket.send_text(
                        StreamWarningEvent(
                            warning_code="MALFORMED_MIC_FRAME",
                            message=format_client_error("Rejected malformed microphone frame.", corr_id),
                            session_id=session_id,
                            turn_id=active_turn_id,
                        ).model_dump_json()
                    )
                    continue

                if mic_header is not None:
                    # Fencing check on inbound mic frame
                    if active_turn_gen_id is not None and mic_header.turn_gen_id < active_turn_gen_id:
                        logger.debug(
                            "Dropping late inbound mic frame for turn %s (frame gen %s vs active gen %s)",
                            active_turn_id,
                            mic_header.turn_gen_id,
                            active_turn_gen_id,
                        )
                        continue

                    # Sequence tracking for logging packet order / loss
                    if last_inbound_seq >= 0 and mic_header.sequence_number != last_inbound_seq + 1:
                        logger.warning(
                            "Inbound mic sequence gap for turn %s: expected %d, got %d",
                            active_turn_id,
                            last_inbound_seq + 1,
                            mic_header.sequence_number,
                        )
                    last_inbound_seq = mic_header.sequence_number
                else:
                    pcm_payload = audio_bytes

                if len(pcm_payload) == 0 or len(pcm_payload) > MAX_AUDIO_FRAME_BYTES:
                    await websocket.send_text(
                        StreamWarningEvent(
                            warning_code="INVALID_FRAME_SIZE",
                            message=f"Audio frame size {len(pcm_payload)} invalid (allowed: 1 to 64KB).",
                            session_id=session_id,
                            turn_id=active_turn_id,
                        ).model_dump_json()
                    )
                    continue

                if audio_queue.full():
                    # Backpressure: drop intermediate audio frame and warn client
                    await websocket.send_text(
                        StreamWarningEvent(
                            warning_code="BUFFER_OVERFLOW",
                            message="Audio queue capacity exceeded (50 frames); dropping audio chunk.",
                            session_id=session_id,
                            turn_id=active_turn_id,
                        ).model_dump_json()
                    )
                else:
                    audio_queue.put_nowait(pcm_payload)

    except WebSocketDisconnect:
        logger.info(
            "Voice stream WebSocket disconnected for session %s (student: %s)",
            session_id,
            student_id,
        )
    finally:
        try:
            if session_lease is not None:
                await coordinator.release_lease(session_lease)

            if active_turn_id is not None:
                disc_rec = telemetry_store.get(active_turn_id, active_turn_gen_id)
                if disc_rec is not None:
                    disc_rec.mark_cancelled("websocket_disconnect")
            active_turn_id = None
            active_turn_gen_id = None
            pending_tasks = []
            for task in (stt_task, cognitive_task, tts_task, tts_sender_task):
                if task and not task.done():
                    task.cancel()
                    pending_tasks.append(task)
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            while not audio_queue.empty():
                try:
                    audio_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            while not tts_out_queue.empty():
                try:
                    tts_out_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
        finally:
            if student_id:
                live_voice_state_registry.remove(student_id, active_session_id or session_id or "")
            with _connections_lock:
                if student_id and session_id:
                    session_key = (student_id, session_id)
                    if _active_voice_sessions.get(session_key) is websocket:
                        _active_voice_sessions.pop(session_key, None)
                _active_voice_connections.pop(websocket, None)
            conn_entry.done_event.set()
