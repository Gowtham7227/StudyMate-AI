"""
Provider-Independent Voice Architecture Contracts and Models.
Defines standardized interfaces, capability descriptors, request/response models,
and typed provider exceptions for Speech-to-Text (STT) and Text-to-Speech (TTS).
"""

from abc import ABC, abstractmethod
import time
from typing import Optional, List, Dict, Any, Union, AsyncIterator, Literal, Annotated
from pathlib import Path
from pydantic import BaseModel, Field, TypeAdapter


# ============================================================================
# 1. Standardized Typed Provider Exceptions
# ============================================================================

class VoiceProviderException(Exception):
    """Root base exception for all voice provider errors."""
    def __init__(self, message: str, provider: str = "unknown", is_transient: bool = False):
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.is_transient = is_transient


class UnsupportedVoiceCapabilityException(VoiceProviderException):
    """Raised when an operation (e.g. streaming) is not supported by the voice adapter."""
    def __init__(self, message: str, provider: str = "unknown"):
        super().__init__(message, provider=provider, is_transient=False)


class STTException(VoiceProviderException):
    """Custom exception raised when speech-to-text transcription fails."""
    def __init__(self, message: str, provider: str = "gnani", is_transient: bool = False):
        super().__init__(message, provider=provider, is_transient=is_transient)


class STTTimeoutException(STTException):
    """Raised when speech-to-text provider times out."""
    def __init__(self, message: str, provider: str = "gnani"):
        super().__init__(message, provider=provider, is_transient=True)


class STTAuthenticationException(STTException):
    """Raised when speech-to-text provider authentication or API key fails."""
    def __init__(self, message: str, provider: str = "gnani"):
        super().__init__(message, provider=provider, is_transient=False)


class STTUnsupportedAudioException(STTException):
    """Raised when speech-to-text receives an unsupported audio payload or format."""
    def __init__(self, message: str, provider: str = "gnani"):
        super().__init__(message, provider=provider, is_transient=False)


class STTRateLimitException(STTException):
    """Raised when speech-to-text provider rate limit or quota is exceeded."""
    def __init__(self, message: str, provider: str = "gnani"):
        super().__init__(message, provider=provider, is_transient=True)


class TTSException(VoiceProviderException):
    """Custom exception raised when text-to-speech synthesis fails."""
    def __init__(self, message: str, provider: str = "gnani", is_transient: bool = False):
        super().__init__(message, provider=provider, is_transient=is_transient)


class TTSTimeoutException(TTSException):
    """Custom exception raised when text-to-speech synthesis times out."""
    def __init__(self, message: str, provider: str = "gnani"):
        super().__init__(message, provider=provider, is_transient=True)


class TTSAuthenticationException(TTSException):
    """Raised when text-to-speech provider authentication or API key fails."""
    def __init__(self, message: str, provider: str = "gnani"):
        super().__init__(message, provider=provider, is_transient=False)


class TTSUnsupportedLanguageException(TTSException):
    """Raised when text-to-speech voice or language is unsupported by the provider."""
    def __init__(self, message: str, provider: str = "gnani"):
        super().__init__(message, provider=provider, is_transient=False)


class TTSRateLimitException(TTSException):
    """Raised when text-to-speech provider rate limit or quota is exceeded."""
    def __init__(self, message: str, provider: str = "gnani"):
        super().__init__(message, provider=provider, is_transient=True)


# ============================================================================
# 2. Standardized Request and Response Models
# ============================================================================

class AudioInput(BaseModel):
    """Standardized representation of audio input for transcription."""
    data: Optional[bytes] = None
    file_path: Optional[str] = None
    mime_type: str = "audio/wav"
    duration_seconds: Optional[float] = None


class TranscriptionRequest(BaseModel):
    """Standardized request parameters for speech-to-text transcription."""
    audio: Union[bytes, str, Path, AudioInput]
    language_candidates: List[str] = Field(default_factory=lambda: ["te-IN", "en-IN"])
    model: Optional[str] = None
    format: str = "transcribe"


class TranscriptionResponse(str):
    """
    Standardized transcription response conforming to BaseSTTAdapter contract.
    Inherits from str so that any existing callers or assertions treating the response
    as a plain string (e.g., `assert transcript == "text"` or `resp["transcript"] = transcript`)
    continue to work without changes, while exposing structured metadata attributes.
    """
    transcript: str
    detected_language: Optional[str]
    confidence: Optional[float]
    duration_seconds: Optional[float]
    provider: str
    model: Optional[str]
    raw_metadata: Dict[str, Any]

    def __new__(
        cls,
        transcript: str,
        detected_language: Optional[str] = None,
        confidence: Optional[float] = None,
        duration_seconds: Optional[float] = None,
        provider: str = "gnani",
        model: Optional[str] = None,
        raw_metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ):
        clean_text = transcript.strip() if transcript else ""
        instance = super().__new__(cls, clean_text)
        instance.transcript = clean_text
        instance.detected_language = detected_language
        instance.confidence = confidence
        instance.duration_seconds = duration_seconds
        instance.provider = provider
        instance.model = model
        merged_meta = dict(raw_metadata or {})
        merged_meta.update(kwargs)
        instance.raw_metadata = merged_meta
        for k, v in kwargs.items():
            setattr(instance, k, v)
        return instance


class SynthesisRequest(BaseModel):
    """Standardized request parameters for text-to-speech synthesis."""
    text: str
    voice: Optional[str] = None
    language: Optional[str] = None
    model: Optional[str] = None


class SynthesisResponse(bytes):
    """
    Standardized synthesis response conforming to BaseTTSAdapter contract.
    Inherits from bytes so that any existing callers or tests treating the result
    as raw audio bytes (e.g., `audio_bytes[:4] == b"RIFF"`, `len(audio_bytes)`)
    continue to work without changes, while exposing structured metadata attributes.
    """
    audio_bytes: bytes
    mime_type: str
    language: Optional[str]
    voice: Optional[str]
    provider: str
    model: Optional[str]
    duration_seconds: Optional[float]

    def __new__(
        cls,
        audio_bytes: bytes,
        mime_type: str = "audio/wav",
        language: Optional[str] = None,
        voice: Optional[str] = None,
        provider: str = "gnani",
        model: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        **kwargs: Any,
    ):
        instance = super().__new__(cls, audio_bytes)
        instance.audio_bytes = audio_bytes
        instance.mime_type = mime_type
        instance.language = language
        instance.voice = voice
        instance.provider = provider
        instance.model = model
        instance.duration_seconds = duration_seconds
        for k, v in kwargs.items():
            setattr(instance, k, v)
        return instance

    @property
    def byte_size(self) -> int:
        return len(self)


# ============================================================================
# 3. Provider Capabilities Descriptors
# ============================================================================

class STTCapabilities(BaseModel):
    """Descriptor of an STT provider's capabilities."""
    provider_name: str
    supported_languages: List[str]
    supports_language_detection: bool = True
    supports_word_timestamps: bool = False
    supported_audio_formats: List[str] = Field(
        default_factory=lambda: ["audio/wav", "audio/mp3", "audio/ogg", "audio/webm", "audio/m4a"]
    )
    supports_streaming: bool = False
    streaming_chunk_bytes: Optional[int] = None
    streaming_sample_rates: List[int] = Field(default_factory=lambda: [16000])


class TTSCapabilities(BaseModel):
    """Descriptor of a TTS provider's capabilities."""
    provider_name: str
    supported_languages: List[str]
    supported_voices: List[str]
    supported_output_formats: List[str] = Field(default_factory=lambda: ["audio/wav", "audio/pcm"])
    supports_streaming: bool = False
    supports_native_streaming: bool = False
    supports_sentence_chunking: bool = False
    supports_chunk_streaming: bool = False


# ============================================================================
# 4. Standardized Streaming Audio Event Models
# ============================================================================

class VoiceStreamEvent(BaseModel):
    """Base event model for all streaming audio events."""
    event_type: str
    session_id: Optional[str] = None
    turn_id: Optional[str] = None
    turn_gen_id: Optional[int] = None
    sequence_number: int = Field(default=0, ge=0)
    timestamp: float = Field(default_factory=time.time)
    provider: str = "unknown"


# STT Streaming Events
class TranscriptPartial(VoiceStreamEvent):
    """Interim / partial speech-to-text transcription result."""
    event_type: Literal["stt_partial"] = "stt_partial"
    text: str
    stability: Optional[float] = None
    detected_language: Optional[str] = None
    duration_seconds: Optional[float] = None


class TranscriptFinal(VoiceStreamEvent):
    """Final, verified speech-to-text transcription result for an utterance/turn."""
    event_type: Literal["stt_final"] = "stt_final"
    text: str
    confidence: Optional[float] = None
    detected_language: Optional[str] = None
    duration_seconds: Optional[float] = None
    is_terminal: bool = True


class STTError(VoiceStreamEvent):
    """Error event emitted during speech-to-text streaming."""
    event_type: Literal["stt_error"] = "stt_error"
    error_code: str = "PROVIDER_ERROR"
    message: str
    is_transient: bool = False


class STTCompleted(VoiceStreamEvent):
    """Terminal event marking completion of STT streaming for a turn."""
    event_type: Literal["stt_completed"] = "stt_completed"
    total_audio_seconds: Optional[float] = None
    final_text: str = ""


STTStreamEvent = Annotated[
    Union[TranscriptPartial, TranscriptFinal, STTError, STTCompleted],
    Field(discriminator="event_type"),
]


# TTS Streaming Events
class AudioChunkStarted(VoiceStreamEvent):
    """Emitted when audio synthesis begins for a sentence or section."""
    event_type: Literal["tts_chunk_started"] = "tts_chunk_started"
    section_index: int = 0
    sentence_index: int = 0
    text: str = ""
    voice: Optional[str] = None
    language: Optional[str] = None


class AudioChunkReady(VoiceStreamEvent):
    """Emitted when an audio chunk is synthesized and ready for streaming playback."""
    event_type: Literal["tts_chunk_ready"] = "tts_chunk_ready"
    section_index: int = 0
    sentence_index: int = 0
    chunk_index: int = 0
    chunk_in_sentence: Optional[int] = None
    audio_bytes: bytes
    mime_type: str = "audio/wav"
    duration_ms: Optional[float] = None
    is_final_chunk: bool = False
    is_sentence_end: bool = False


class AudioChunkFailed(VoiceStreamEvent):
    """Emitted when synthesis of a specific chunk fails."""
    event_type: Literal["tts_chunk_failed"] = "tts_chunk_failed"
    section_index: int = 0
    sentence_index: int = 0
    error_code: str = "SYNTHESIS_FAILED"
    message: str
    is_transient: bool = False


class AudioStreamCompleted(VoiceStreamEvent):
    """Emitted when the entire TTS stream completes successfully."""
    event_type: Literal["tts_stream_completed"] = "tts_stream_completed"
    total_chunks: int = 0
    total_duration_ms: Optional[float] = None


class AudioStreamCancelled(VoiceStreamEvent):
    """Emitted when TTS streaming is cancelled due to barge-in or client disconnect."""
    event_type: Literal["tts_stream_cancelled"] = "tts_stream_cancelled"
    reason: str = "cancelled"
    cancelled_at_chunk_index: Optional[int] = None


TTSStreamEvent = Annotated[
    Union[
        AudioChunkStarted,
        AudioChunkReady,
        AudioChunkFailed,
        AudioStreamCompleted,
        AudioStreamCancelled,
    ],
    Field(discriminator="event_type"),
]


# Client-to-Server Streaming Events
class ClientAuthEvent(BaseModel):
    """Client authentication frame sent upon WebSocket connection."""
    event_type: Literal["auth"] = "auth"
    token: str
    session_id: Optional[str] = None
    include_config: Optional[bool] = False
    include_voice_state: Optional[bool] = False


class ClientGetConfigEvent(BaseModel):
    """Client request to query active stream configuration and protocols."""
    event_type: Literal["get_config"] = "get_config"


class StartTurnEvent(BaseModel):
    """Client message signalling the beginning of an audio turn."""
    event_type: Literal["start_turn"] = "start_turn"
    turn_id: str
    session_id: str
    language_code: Optional[str] = "indic-auto"
    sample_rate: int = 16000
    text: Optional[str] = None


class EndTurnEvent(BaseModel):
    """Client message signalling the end of an audio stream for a turn."""
    event_type: Literal["end_turn"] = "end_turn"
    turn_id: str
    session_id: str


class ClientBargeInEvent(BaseModel):
    """Client message signalling student interruption/barge-in."""
    event_type: Literal["client_barge_in"] = "client_barge_in"
    turn_id: str
    session_id: str
    reason: Optional[str] = "student_speaking"


class ClientPingEvent(BaseModel):
    """Client keepalive heartbeat ping."""
    event_type: Literal["ping"] = "ping"


class ClientPlaybackCompleted(BaseModel):
    """Client notification that speaker audio playback has concluded."""
    event_type: Literal["client_playback_completed"] = "client_playback_completed"
    turn_id: str
    session_id: str
    turn_gen_id: Optional[int] = None
    total_played_ms: Optional[float] = None
    timestamp: float = Field(default_factory=time.time)


class ClientSynthesizeEvent(BaseModel):
    """Client request to synthesize text into streaming audio."""
    event_type: Literal["client_synthesize"] = "client_synthesize"
    turn_id: str
    session_id: str
    text: str
    voice: Optional[str] = None
    language: Optional[str] = None
    sample_rate: int = 16000
    timestamp: float = Field(default_factory=time.time)


ClientStreamEvent = Annotated[
    Union[
        ClientAuthEvent,
        ClientGetConfigEvent,
        StartTurnEvent,
        EndTurnEvent,
        ClientBargeInEvent,
        ClientPingEvent,
        ClientPlaybackCompleted,
        ClientSynthesizeEvent,
    ],
    Field(discriminator="event_type"),
]


# Server-to-Client Control Events
class AuthSuccessEvent(BaseModel):
    """Server confirmation of successful WebSocket authentication."""
    event_type: Literal["auth_success"] = "auth_success"
    student_id: str
    session_id: str
    timestamp: float = Field(default_factory=time.time)


class AuthErrorEvent(BaseModel):
    """Server notification of failed authentication before disconnect."""
    event_type: Literal["auth_error"] = "auth_error"
    message: str
    timestamp: float = Field(default_factory=time.time)


class PongEvent(BaseModel):
    """Server heartbeat response to client ping."""
    event_type: Literal["pong"] = "pong"
    timestamp: float = Field(default_factory=time.time)


class StreamWarningEvent(BaseModel):
    """Server notification of non-fatal stream warning (e.g. buffer overflow, late chunk)."""
    event_type: Literal["stream_warning"] = "stream_warning"
    warning_code: str
    message: str
    session_id: Optional[str] = None
    turn_id: Optional[str] = None
    timestamp: float = Field(default_factory=time.time)


class TutorTextDeltaEvent(BaseModel):
    """Additive server notification carrying an incremental tutor Markdown token delta."""
    event_type: Literal["tutor_text_delta"] = "tutor_text_delta"
    turn_id: str
    session_id: str
    turn_gen_id: int
    agent_name: str = "teaching_agent"
    delta_text: str
    sequence_number: int = Field(default=0, ge=0)
    timestamp: float = Field(default_factory=time.time)


class TutorResponseReadyEvent(BaseModel):
    """Server notification containing the synthesized agent cognitive response prior to/alongside audio streaming."""
    event_type: Literal["tutor_response_ready"] = "tutor_response_ready"
    turn_id: str
    session_id: str
    turn_gen_id: int
    agent_name: str = "TeacherAgent"
    response_text: str = ""
    spoken_response: str = ""
    structured_content: Optional[Dict[str, Any]] = None
    quiz_question: Optional[Dict[str, Any]] = None
    evaluation_result: Optional[Dict[str, Any]] = None
    ui_commands: Optional[List[Dict[str, Any]]] = None
    spoken_language: Optional[str] = None
    language_mode: Optional[str] = None
    awaits_response: bool = False
    is_streamed: bool = False
    stream_status: Literal["batch", "completed", "partial_cancelled"] = "batch"
    timestamp: float = Field(default_factory=time.time)


class VoiceStateEvent(BaseModel):
    """Server notification announcing deterministic voice conversation state transitions."""
    event_type: Literal["voice_state"] = "voice_state"
    state: Literal[
        "idle",
        "listening",
        "processing",
        "thinking",
        "speaking",
        "interrupted",
        "waiting_for_response",
        "evaluating_response",
        "recovering",
    ]
    previous_state: Optional[str] = None
    session_id: str
    turn_id: Optional[str] = None
    turn_gen_id: Optional[int] = None
    awaits_response: bool = False
    language: Optional[str] = None
    reason: Optional[str] = None
    next_action: Optional[str] = None
    timestamp: float = Field(default_factory=time.time)


class VoiceTelemetryEvent(BaseModel):
    """Privacy-safe latency and LLM usage summary emitted after a voice turn settles."""
    event_type: Literal["voice_telemetry"] = "voice_telemetry"
    session_id: str
    turn_id: str
    turn_gen_id: Optional[int] = None
    outcome: Literal["completed", "cancelled", "failed", "in_progress"] = "completed"
    stt_latency_ms: Optional[float] = None
    llm_ttft_ms: Optional[float] = None
    llm_generation_ms: Optional[float] = None
    tts_ttfb_ms: Optional[float] = None
    end_to_end_ms: Optional[float] = None
    llm_calls: int = 0
    total_tokens: Optional[int] = None
    timestamp: float = Field(default_factory=time.time)


class SessionConfigEvent(BaseModel):
    """Server notification emitted upon successful authentication to confirm stream parameters."""
    event_type: Literal["session_config"] = "session_config"
    session_id: str
    student_id: str
    sample_rate: int = 16000
    inbound_protocol: str = "AITM_v1"
    outbound_protocol: str = "AITU_v1"
    timestamp: float = Field(default_factory=time.time)


ServerControlEvent = Annotated[
    Union[
        AuthSuccessEvent,
        AuthErrorEvent,
        PongEvent,
        StreamWarningEvent,
        TutorTextDeltaEvent,
        TutorResponseReadyEvent,
        VoiceStateEvent,
        VoiceTelemetryEvent,
        SessionConfigEvent,
    ],
    Field(discriminator="event_type"),
]


_CLIENT_EVENT_ADAPTER = TypeAdapter(ClientStreamEvent)


def parse_client_event(data: Union[str, Dict[str, Any]]) -> ClientStreamEvent:
    """
    Deserialize and validate an incoming client WebSocket JSON frame
    using the discriminated union ClientStreamEvent.
    Raises pydantic.ValidationError on unknown event_type or invalid fields.
    """
    if isinstance(data, str):
        return _CLIENT_EVENT_ADAPTER.validate_json(data)
    return _CLIENT_EVENT_ADAPTER.validate_python(data)


# ============================================================================
# 5. Abstract Provider Contracts
# ============================================================================

class BaseSTTAdapter(ABC):
    """Abstract provider-independent contract for Speech-to-Text adapters."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Name of the STT provider (e.g. 'gnani')."""
        pass

    @property
    @abstractmethod
    def capabilities(self) -> STTCapabilities:
        """Supported capabilities for this STT adapter."""
        pass

    @abstractmethod
    async def transcribe(
        self,
        audio_data: Union[bytes, str, Path],
        lang_hints: Optional[List[str]] = None,
        **kwargs: Any
    ) -> TranscriptionResponse:
        """
        Transcribe given audio data (raw bytes or audio file path).
        Returns standardized TranscriptionResponse.
        """
        pass

    async def stream_transcribe(
        self,
        audio_stream: AsyncIterator[bytes],
        language_code: Optional[str] = "indic-auto",
        language_candidates: Optional[List[str]] = None,
        sample_rate: int = 16000,
        session_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        **kwargs: Any,
    ) -> AsyncIterator[STTStreamEvent]:
        """
        Stream audio chunks to the STT provider and yield typed transcription events.

        This additive method defaults to raising UnsupportedVoiceCapabilityException
        if the adapter does not support streaming transcription.
        Adapters declaring supports_streaming=True must override this generator method.

        Raises:
            UnsupportedVoiceCapabilityException: If streaming is not supported by this adapter.
        """
        if not getattr(self.capabilities, "supports_streaming", False):
            raise UnsupportedVoiceCapabilityException(
                f"STT provider '{self.provider_name}' does not support streaming transcription.",
                provider=self.provider_name,
            )
        raise NotImplementedError(
            f"STT provider '{self.provider_name}' declared streaming capability but has not implemented stream_transcribe."
        )
        if False:
            yield


class BaseTTSAdapter(ABC):
    """Abstract provider-independent contract for Text-to-Speech adapters."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Name of the TTS provider (e.g. 'gnani')."""
        pass

    @property
    @abstractmethod
    def capabilities(self) -> TTSCapabilities:
        """Supported capabilities for this TTS adapter."""
        pass

    @abstractmethod
    async def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        language: Optional[str] = None,
        **kwargs: Any
    ) -> SynthesisResponse:
        """
        Synthesize text to speech audio bytes.
        Returns standardized SynthesisResponse.
        """
        pass

    async def stream_synthesize(
        self,
        text_stream: Union[AsyncIterator[str], str],
        voice: Optional[str] = None,
        language: Optional[str] = None,
        session_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        **kwargs: Any,
    ) -> AsyncIterator[TTSStreamEvent]:
        """
        Stream text chunks/sentences to the TTS provider and yield typed audio chunk events.

        This additive method defaults to raising UnsupportedVoiceCapabilityException
        if the adapter does not support streaming synthesis.
        Adapters declaring supports_streaming=True must override this generator method.

        Raises:
            UnsupportedVoiceCapabilityException: If streaming is not supported by this adapter.
        """
        if not getattr(self.capabilities, "supports_streaming", False):
            raise UnsupportedVoiceCapabilityException(
                f"TTS provider '{self.provider_name}' does not support streaming synthesis.",
                provider=self.provider_name,
            )
        raise NotImplementedError(
            f"TTS provider '{self.provider_name}' declared streaming capability but has not implemented stream_synthesize."
        )
        if False:
            yield
