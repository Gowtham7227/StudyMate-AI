"""
Phase 6.4D.1 Streaming Voice Contracts & Typed Event Models Test Suite.
Validates additive streaming contracts, capabilities descriptors, typed event models,
fail-closed UnsupportedVoiceCapabilityException semantics, and mock streaming adapters.
"""

import asyncio
import pytest
from typing import AsyncIterator, List, Union

from backend.app.services.voice_contracts import (
    BaseSTTAdapter,
    BaseTTSAdapter,
    STTCapabilities,
    TTSCapabilities,
    TranscriptionResponse,
    SynthesisResponse,
    VoiceProviderException,
    UnsupportedVoiceCapabilityException,
    VoiceStreamEvent,
    TranscriptPartial,
    TranscriptFinal,
    STTError,
    STTCompleted,
    STTStreamEvent,
    AudioChunkStarted,
    AudioChunkReady,
    AudioChunkFailed,
    AudioStreamCompleted,
    AudioStreamCancelled,
    TTSStreamEvent,
)
from backend.app.services.stt_service import GnaniPrismaAdapter
from backend.app.services.tts_service import GnaniTimbreAdapter


# ============================================================================
# 1. Exception Hierarchy & Capabilities Tests
# ============================================================================

def test_unsupported_voice_capability_exception_hierarchy():
    """UnsupportedVoiceCapabilityException must inherit from VoiceProviderException with is_transient=False."""
    exc = UnsupportedVoiceCapabilityException("Streaming unsupported", provider="gnani")
    assert isinstance(exc, VoiceProviderException)
    assert exc.provider == "gnani"
    assert exc.is_transient is False
    assert "Streaming unsupported" in str(exc)


def test_stt_capabilities_streaming_defaults():
    """STTCapabilities must default to supports_streaming=False without breaking existing usage."""
    caps = STTCapabilities(
        provider_name="test_stt",
        supported_languages=["en-IN", "te-IN"],
    )
    assert caps.supports_streaming is False
    assert caps.streaming_chunk_bytes is None
    assert caps.streaming_sample_rates == [16000]

    # Explicit streaming capabilities
    streaming_caps = STTCapabilities(
        provider_name="streaming_stt",
        supported_languages=["en-IN"],
        supports_streaming=True,
        streaming_chunk_bytes=1024,
        streaming_sample_rates=[16000, 8000],
    )
    assert streaming_caps.supports_streaming is True
    assert streaming_caps.streaming_chunk_bytes == 1024
    assert streaming_caps.streaming_sample_rates == [16000, 8000]


def test_tts_capabilities_streaming_defaults():
    """TTSCapabilities must default to supports_streaming=False and supports_chunk_streaming=False."""
    caps = TTSCapabilities(
        provider_name="test_tts",
        supported_languages=["en-IN"],
        supported_voices=["Pranav"],
    )
    assert caps.supports_streaming is False
    assert caps.supports_chunk_streaming is False

    # Explicit streaming capabilities
    streaming_caps = TTSCapabilities(
        provider_name="streaming_tts",
        supported_languages=["en-IN"],
        supported_voices=["Pranav"],
        supports_streaming=True,
        supports_chunk_streaming=True,
    )
    assert streaming_caps.supports_streaming is True
    assert streaming_caps.supports_chunk_streaming is True


# ============================================================================
# 2. Typed Streaming Event Models Tests
# ============================================================================

def test_base_voice_stream_event_defaults():
    """VoiceStreamEvent must generate timestamp, default sequence_number=0, provider='unknown'."""
    event = VoiceStreamEvent(event_type="custom_ping")
    assert event.event_type == "custom_ping"
    assert event.session_id is None
    assert event.turn_id is None
    assert event.sequence_number == 0
    assert event.timestamp > 0
    assert event.provider == "unknown"


def test_stt_event_models():
    """Verify serialization, defaults, and attributes of STT streaming events."""
    # TranscriptPartial
    partial = TranscriptPartial(
        text="Newton's second",
        stability=0.85,
        detected_language="en-IN",
        duration_seconds=1.2,
        session_id="sess_1",
        turn_id="turn_1",
        sequence_number=1,
        provider="mock_stt",
    )
    assert partial.event_type == "stt_partial"
    assert partial.text == "Newton's second"
    assert partial.stability == 0.85
    assert partial.detected_language == "en-IN"
    assert partial.duration_seconds == 1.2
    assert partial.sequence_number == 1

    # TranscriptFinal
    final = TranscriptFinal(
        text="Newton's second law states that F equals ma.",
        confidence=0.97,
        detected_language="en-IN",
        duration_seconds=3.4,
        session_id="sess_1",
        turn_id="turn_1",
        sequence_number=2,
        is_terminal=True,
        provider="mock_stt",
    )
    assert final.event_type == "stt_final"
    assert final.text == "Newton's second law states that F equals ma."
    assert final.confidence == 0.97
    assert final.is_terminal is True
    assert final.sequence_number == 2

    # STTError
    err = STTError(
        error_code="WS_DISCONNECTED",
        message="WebSocket closed unexpectedly",
        is_transient=True,
        session_id="sess_1",
        turn_id="turn_1",
        sequence_number=3,
    )
    assert err.event_type == "stt_error"
    assert err.error_code == "WS_DISCONNECTED"
    assert err.is_transient is True

    # STTCompleted
    completed = STTCompleted(
        total_audio_seconds=3.4,
        final_text="Newton's second law states that F equals ma.",
        session_id="sess_1",
        turn_id="turn_1",
        sequence_number=4,
    )
    assert completed.event_type == "stt_completed"
    assert completed.total_audio_seconds == 3.4
    assert completed.final_text == "Newton's second law states that F equals ma."


def test_tts_event_models():
    """Verify serialization, defaults, and attributes of TTS streaming events."""
    # AudioChunkStarted
    started = AudioChunkStarted(
        section_index=0,
        sentence_index=0,
        text="Force equals mass times acceleration.",
        voice="Pranav",
        language="en-IN",
        session_id="sess_2",
        turn_id="turn_2",
        sequence_number=1,
    )
    assert started.event_type == "tts_chunk_started"
    assert started.sentence_index == 0
    assert started.text == "Force equals mass times acceleration."
    assert started.voice == "Pranav"

    # AudioChunkReady
    chunk = AudioChunkReady(
        section_index=0,
        sentence_index=0,
        chunk_index=0,
        audio_bytes=b"RIFFmockaudio",
        mime_type="audio/wav",
        duration_ms=450.0,
        is_final_chunk=False,
        session_id="sess_2",
        turn_id="turn_2",
        sequence_number=2,
    )
    assert chunk.event_type == "tts_chunk_ready"
    assert chunk.audio_bytes == b"RIFFmockaudio"
    assert chunk.duration_ms == 450.0
    assert chunk.is_final_chunk is False

    # AudioChunkFailed
    failed = AudioChunkFailed(
        section_index=0,
        sentence_index=1,
        error_code="TIMBRE_SYNTHESIS_FAILED",
        message="Synthesis timed out for sentence 1",
        is_transient=True,
        session_id="sess_2",
        turn_id="turn_2",
        sequence_number=3,
    )
    assert failed.event_type == "tts_chunk_failed"
    assert failed.error_code == "TIMBRE_SYNTHESIS_FAILED"
    assert failed.is_transient is True

    # AudioStreamCompleted
    completed = AudioStreamCompleted(
        total_chunks=5,
        total_duration_ms=2500.0,
        session_id="sess_2",
        turn_id="turn_2",
        sequence_number=4,
    )
    assert completed.event_type == "tts_stream_completed"
    assert completed.total_chunks == 5
    assert completed.total_duration_ms == 2500.0

    # AudioStreamCancelled
    cancelled = AudioStreamCancelled(
        reason="barge_in_detected",
        cancelled_at_chunk_index=2,
        session_id="sess_2",
        turn_id="turn_2",
        sequence_number=5,
    )
    assert cancelled.event_type == "tts_stream_cancelled"
    assert cancelled.reason == "barge_in_detected"
    assert cancelled.cancelled_at_chunk_index == 2


# ============================================================================
# 3. Default Adapter Fail-Closed Streaming Tests
# ============================================================================

@pytest.mark.asyncio
async def test_gnani_prisma_adapter_rejects_streaming():
    """GnaniPrismaAdapter does not support streaming and must raise UnsupportedVoiceCapabilityException."""
    adapter = GnaniPrismaAdapter(api_key="mock_key", client=object())
    assert adapter.capabilities.supports_streaming is False

    async def dummy_audio_stream() -> AsyncIterator[bytes]:
        yield b"\x00" * 1024

    with pytest.raises(UnsupportedVoiceCapabilityException) as exc_info:
        async for _ in adapter.stream_transcribe(dummy_audio_stream()):
            pass

    assert exc_info.value.provider == "gnani"
    assert "does not support streaming transcription" in str(exc_info.value)


@pytest.mark.asyncio
async def test_gnani_timbre_adapter_rejects_streaming():
    """GnaniTimbreAdapter does not support streaming and must raise UnsupportedVoiceCapabilityException."""
    adapter = GnaniTimbreAdapter(api_key="mock_key", client=object())
    assert adapter.capabilities.supports_streaming is False

    with pytest.raises(UnsupportedVoiceCapabilityException) as exc_info:
        async for _ in adapter.stream_synthesize("Hello student"):
            pass

    assert exc_info.value.provider == "gnani"
    assert "does not support streaming synthesis" in str(exc_info.value)


# ============================================================================
# 4. Mock Streaming STT & TTS Adapter Implementations
# ============================================================================

class MockStreamingSTTAdapter(BaseSTTAdapter):
    """Reference implementation of a streaming-capable STT adapter."""

    @property
    def provider_name(self) -> str:
        return "mock_stream_stt"

    @property
    def capabilities(self) -> STTCapabilities:
        return STTCapabilities(
            provider_name="mock_stream_stt",
            supported_languages=["en-IN", "te-IN"],
            supports_streaming=True,
            streaming_chunk_bytes=1024,
            streaming_sample_rates=[16000],
        )

    async def transcribe(self, audio_data, **kwargs) -> TranscriptionResponse:
        return TranscriptionResponse("Batch transcript", provider="mock_stream_stt")

    async def stream_transcribe(
        self,
        audio_stream: AsyncIterator[bytes],
        language_code: str = "indic-auto",
        session_id: str = None,
        turn_id: str = None,
        **kwargs,
    ) -> AsyncIterator[STTStreamEvent]:
        # Validate capability first (standard guard)
        if not self.capabilities.supports_streaming:
            raise UnsupportedVoiceCapabilityException("Streaming unsupported", provider=self.provider_name)

        chunk_count = 0
        async for chunk in audio_stream:
            chunk_count += 1
            if chunk_count == 1:
                yield TranscriptPartial(
                    text="Newton's",
                    stability=0.6,
                    detected_language=language_code,
                    session_id=session_id,
                    turn_id=turn_id,
                    sequence_number=chunk_count,
                    provider=self.provider_name,
                )
            elif chunk_count == 2:
                yield TranscriptPartial(
                    text="Newton's second law",
                    stability=0.85,
                    detected_language=language_code,
                    session_id=session_id,
                    turn_id=turn_id,
                    sequence_number=chunk_count,
                    provider=self.provider_name,
                )

        yield TranscriptFinal(
            text="Newton's second law states F=ma",
            confidence=0.98,
            detected_language=language_code,
            duration_seconds=chunk_count * 0.1,
            is_terminal=True,
            session_id=session_id,
            turn_id=turn_id,
            sequence_number=chunk_count + 1,
            provider=self.provider_name,
        )

        yield STTCompleted(
            total_audio_seconds=chunk_count * 0.1,
            final_text="Newton's second law states F=ma",
            session_id=session_id,
            turn_id=turn_id,
            sequence_number=chunk_count + 2,
            provider=self.provider_name,
        )


class MockStreamingTTSAdapter(BaseTTSAdapter):
    """Reference implementation of a streaming-capable TTS adapter."""

    @property
    def provider_name(self) -> str:
        return "mock_stream_tts"

    @property
    def capabilities(self) -> TTSCapabilities:
        return TTSCapabilities(
            provider_name="mock_stream_tts",
            supported_languages=["en-IN"],
            supported_voices=["Pranav"],
            supports_streaming=True,
            supports_chunk_streaming=True,
        )

    async def synthesize(self, text: str, **kwargs) -> SynthesisResponse:
        return SynthesisResponse(b"RIFFmock", provider="mock_stream_tts")

    async def stream_synthesize(
        self,
        text_stream: Union[AsyncIterator[str], str],
        voice: str = "Pranav",
        language: str = "en-IN",
        session_id: str = None,
        turn_id: str = None,
        **kwargs,
    ) -> AsyncIterator[TTSStreamEvent]:
        if not self.capabilities.supports_streaming:
            raise UnsupportedVoiceCapabilityException("Streaming unsupported", provider=self.provider_name)

        seq = 0
        if isinstance(text_stream, str):
            sentences = [text_stream]
        else:
            sentences = [s async for s in text_stream]

        for s_idx, sentence in enumerate(sentences):
            seq += 1
            yield AudioChunkStarted(
                section_index=0,
                sentence_index=s_idx,
                text=sentence,
                voice=voice,
                language=language,
                session_id=session_id,
                turn_id=turn_id,
                sequence_number=seq,
                provider=self.provider_name,
            )

            # Emit 2 audio chunks per sentence
            for c_idx in range(2):
                seq += 1
                yield AudioChunkReady(
                    section_index=0,
                    sentence_index=s_idx,
                    chunk_index=c_idx,
                    audio_bytes=f"AUDIO_CHUNK_{s_idx}_{c_idx}".encode("utf-8"),
                    mime_type="audio/wav",
                    duration_ms=250.0,
                    is_final_chunk=(c_idx == 1 and s_idx == len(sentences) - 1),
                    session_id=session_id,
                    turn_id=turn_id,
                    sequence_number=seq,
                    provider=self.provider_name,
                )

        seq += 1
        yield AudioStreamCompleted(
            total_chunks=len(sentences) * 2,
            total_duration_ms=len(sentences) * 500.0,
            session_id=session_id,
            turn_id=turn_id,
            sequence_number=seq,
            provider=self.provider_name,
        )


@pytest.mark.asyncio
async def test_mock_streaming_stt_adapter_pipeline():
    """Mock streaming STT yields partials, final, and completed events with correct sequencing."""
    adapter = MockStreamingSTTAdapter()

    async def audio_gen():
        for _ in range(3):
            yield b"\x00" * 1024

    events: List[STTStreamEvent] = []
    async for event in adapter.stream_transcribe(
        audio_gen(),
        language_code="en-IN",
        session_id="sess_100",
        turn_id="turn_100",
    ):
        events.append(event)

    # 2 partials + 1 final + 1 completed = 4 events
    assert len(events) == 4
    assert isinstance(events[0], TranscriptPartial)
    assert events[0].text == "Newton's"
    assert events[0].sequence_number == 1

    assert isinstance(events[1], TranscriptPartial)
    assert events[1].text == "Newton's second law"
    assert events[1].sequence_number == 2

    assert isinstance(events[2], TranscriptFinal)
    assert events[2].text == "Newton's second law states F=ma"
    assert events[2].confidence == 0.98
    assert events[2].is_terminal is True
    assert events[2].sequence_number == 4

    assert isinstance(events[3], STTCompleted)
    assert events[3].final_text == "Newton's second law states F=ma"
    assert events[3].sequence_number == 5


@pytest.mark.asyncio
async def test_mock_streaming_tts_adapter_pipeline():
    """Mock streaming TTS yields started, ready chunks, and completed events with correct sequencing."""
    adapter = MockStreamingTTSAdapter()

    async def text_gen():
        yield "First sentence."
        yield "Second sentence."

    events: List[TTSStreamEvent] = []
    async for event in adapter.stream_synthesize(
        text_gen(),
        voice="Pranav",
        language="en-IN",
        session_id="sess_200",
        turn_id="turn_200",
    ):
        events.append(event)

    # For 2 sentences: (1 started + 2 ready) * 2 + 1 completed = 7 events
    assert len(events) == 7

    assert isinstance(events[0], AudioChunkStarted)
    assert events[0].text == "First sentence."

    assert isinstance(events[1], AudioChunkReady)
    assert events[1].chunk_index == 0

    assert isinstance(events[2], AudioChunkReady)
    assert events[2].chunk_index == 1

    assert isinstance(events[3], AudioChunkStarted)
    assert events[3].text == "Second sentence."

    assert isinstance(events[4], AudioChunkReady)
    assert events[4].chunk_index == 0

    assert isinstance(events[5], AudioChunkReady)
    assert events[5].chunk_index == 1
    assert events[5].is_final_chunk is True

    assert isinstance(events[6], AudioStreamCompleted)
    assert events[6].total_chunks == 4
    assert events[6].total_duration_ms == 1000.0


# ============================================================================
# 5. Generator Cancellation & Barge-In Semantics
# ============================================================================

@pytest.mark.asyncio
async def test_streaming_generator_cancellation_aclose():
    """Closing an active streaming generator via aclose() halts execution cleanly."""
    adapter = MockStreamingTTSAdapter()

    gen = adapter.stream_synthesize("Continuous stream test sentence")
    first_event = await gen.__anext__()
    assert isinstance(first_event, AudioChunkStarted)

    # Consumer cancels/closes generator (e.g. barge-in or client disconnect)
    await gen.aclose()

    with pytest.raises(StopAsyncIteration):
        await gen.__anext__()


@pytest.mark.asyncio
async def test_streaming_task_cancellation():
    """Cancelling an asyncio task consuming a streaming generator raises CancelledError and terminates cleanly."""
    adapter = MockStreamingTTSAdapter()
    received_events = []

    async def consumer():
        async for event in adapter.stream_synthesize("Task cancellation sentence"):
            received_events.append(event)
            await asyncio.sleep(0.05)

    task = asyncio.create_task(consumer())
    await asyncio.sleep(0.01)  # allow first event to be received
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(received_events) >= 1
    assert isinstance(received_events[0], AudioChunkStarted)
