import os
import sys
import asyncio
import tempfile
from pathlib import Path
from typing import Optional, List, Union, Dict, Any, AsyncIterator

from backend.app.services.observability import ProviderHealthRegistry, sanitize_code

from backend.app.services.voice_contracts import (
    BaseSTTAdapter,
    STTCapabilities,
    AudioInput,
    TranscriptionRequest,
    TranscriptionResponse,
    VoiceProviderException,
    STTException,
    STTTimeoutException,
    STTAuthenticationException,
    STTUnsupportedAudioException,
    STTRateLimitException,
    TranscriptPartial,
    TranscriptFinal,
    STTCompleted,
    STTStreamEvent,
)

# Backward-compatible alias for existing imports
STTService = BaseSTTAdapter


class GnaniPrismaAdapter(BaseSTTAdapter):
    """
    Decoupled adapter wrapping GnaniSTTClient conforming to BaseSTTAdapter contract.
    Configured with model 'prisma-v3.0', bilingual routing ['te-IN', 'en-IN'],
    robust socket retry logic for transient WinError 10053 errors, and standardized responses.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "prisma-v3.0",
        default_langs: Optional[List[str]] = None,
        max_retries: int = 3,
        client: Optional[object] = None,
        health_registry: Optional[ProviderHealthRegistry] = None,
    ):
        self.api_key = api_key or os.getenv("GNANI_API_KEY")
        self.model = model
        self.default_langs = default_langs or ["te-IN", "en-IN"]
        self.max_retries = max_retries
        self._health_registry: Optional[ProviderHealthRegistry] = health_registry
        if self._health_registry is not None:
            self._health_registry.register_provider(
                "stt:gnani",
                provider_type="stt",
                provider_name="gnani",
                model_or_target=self.model,
            )

        if client is not None:
            self._client = client
        else:
            if not self.api_key:
                raise ValueError("GNANI_API_KEY missing. Cannot initialize GnaniPrismaAdapter.")
            try:
                from gnani.stt import GnaniSTTClient
                self._client = GnaniSTTClient(api_key=self.api_key)
            except ImportError:
                raise RuntimeError("gnani-vachana package is required for GnaniPrismaAdapter.")

    @property
    def provider_name(self) -> str:
        """Name of the STT provider."""
        return "gnani"

    @property
    def capabilities(self) -> STTCapabilities:
        """Supported capabilities for Gnani Prisma STT."""
        return STTCapabilities(
            provider_name="gnani",
            supported_languages=["te-IN", "en-IN", "hi-IN", "ta-IN", "kn-IN"],
            supports_language_detection=True,
            supports_word_timestamps=False,
            supported_audio_formats=["audio/wav", "audio/mp3", "audio/webm", "audio/ogg", "audio/m4a"],
        )

    def _is_transient_error(self, exc: Exception) -> bool:
        """Check if an exception is a transient network or socket error."""
        msg = str(exc).lower()
        if "10053" in msg or "aborted" in msg or "reset" in msg or "connection" in msg or "timeout" in msg:
            return True
        return False

    def _map_provider_exception(self, exc: Exception) -> STTException:
        """Normalize raw provider exceptions to typed STTException hierarchy."""
        msg = str(exc).lower()
        if "unauthorized" in msg or "forbidden" in msg or "api_key" in msg or "auth" in msg or "401" in msg or "403" in msg:
            return STTAuthenticationException(f"Gnani STT authentication failed: {exc}", provider="gnani")
        if "timeout" in msg or "timed out" in msg:
            return STTTimeoutException(f"Gnani STT request timed out: {exc}", provider="gnani")
        if "rate limit" in msg or "429" in msg or "quota" in msg:
            return STTRateLimitException(f"Gnani STT rate limit exceeded: {exc}", provider="gnani")
        if "format" in msg or "unsupported" in msg or "corrupt" in msg:
            return STTUnsupportedAudioException(f"Gnani STT unsupported audio: {exc}", provider="gnani")
        return STTException(f"Gnani STT transcription failed: {exc}", provider="gnani", is_transient=self._is_transient_error(exc))

    def _sync_transcribe(self, file_path: str, lang_candidates: List[str]) -> TranscriptionResponse:
        """Internal synchronous call to Gnani STT client returning standardized TranscriptionResponse."""
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries):
            try:
                result = self._client.transcribe(
                    audio=file_path,
                    model=self.model,
                    language_code="indic-auto",
                    language_candidates=lang_candidates,
                    format="transcribe",
                )
                text = ""
                detected_lang: Optional[str] = None
                raw_meta: Dict[str, Any] = {}
                if isinstance(result, dict):
                    text = (result.get("transcript") or "").strip()
                    detected_lang = result.get("language_code") or result.get("detected_language")
                    raw_meta = result
                elif isinstance(result, str):
                    text = result.strip()

                if self._health_registry is not None:
                    self._health_registry.record_success_sync("stt:gnani")

                return TranscriptionResponse(
                    transcript=text,
                    detected_language=detected_lang or (lang_candidates[0] if lang_candidates else "te-IN"),
                    provider="gnani",
                    model=self.model,
                    raw_metadata=raw_meta,
                )
            except Exception as e:
                last_exc = e
                if not self._is_transient_error(e) or attempt == self.max_retries - 1:
                    break
                import time
                time.sleep(0.3 * (2 ** attempt))

        # Secondary fallback: direct single-language transcription if indic-auto failed
        for fb_lang in lang_candidates:
            try:
                result = self._client.transcribe(
                    audio=file_path,
                    language_code=fb_lang,
                    format="transcribe",
                )
                text = ""
                raw_meta = {}
                if isinstance(result, dict):
                    text = (result.get("transcript") or "").strip()
                    raw_meta = result
                elif isinstance(result, str):
                    text = result.strip()

                return TranscriptionResponse(
                    transcript=text,
                    detected_language=fb_lang,
                    provider="gnani",
                    model=self.model,
                    raw_metadata=raw_meta,
                )
            except Exception:
                pass

        if last_exc:
            mapped_exc = self._map_provider_exception(last_exc)
            if self._health_registry is not None:
                self._health_registry.record_failure_sync(
                    "stt:gnani",
                    error_code=sanitize_code(type(mapped_exc).__name__, "STTException"),
                    is_transient=self._is_transient_error(last_exc),
                )
            raise mapped_exc
        raise STTException(f"STT transcription failed after {self.max_retries} attempts with no result.")

    async def transcribe(
        self,
        audio_data: Union[bytes, str, Path],
        lang_hints: Optional[List[str]] = None,
        **kwargs: Any
    ) -> TranscriptionResponse:
        """
        Asynchronously transcribe audio using asyncio.to_thread to keep the event loop non-blocking.
        Conforms to BaseSTTAdapter contract and returns standardized TranscriptionResponse.
        """
        candidates = lang_hints or self.default_langs
        temp_file_created = False
        target_path: str = ""

        try:
            if isinstance(audio_data, bytes):
                temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                temp_file.write(audio_data)
                temp_file.flush()
                temp_file.close()
                target_path = temp_file.name
                temp_file_created = True
            else:
                target_path = str(audio_data)

            if not os.path.exists(target_path):
                raise STTException(f"Audio file path does not exist: {target_path}")

            return await asyncio.to_thread(self._sync_transcribe, target_path, candidates)

        finally:
            if temp_file_created and os.path.exists(target_path):
                try:
                    os.unlink(target_path)
                except Exception:
                    pass


class MockStreamingSTTAdapter(BaseSTTAdapter):
    """
    Provider-independent reference streaming STT adapter.
    Conforms to BaseSTTAdapter with supports_streaming=True.
    Used for local testing, staging, and environments without live provider credentials.
    Consumes incremental audio chunks from an AsyncIterator[bytes] and yields typed STTStreamEvents.
    """

    def __init__(
        self,
        provider_name: str = "mock_stream",
        supported_languages: Optional[List[str]] = None,
        sample_rates: Optional[List[int]] = None,
        partial_transcripts: Optional[List[str]] = None,
        final_transcript: str = "Newton's second law states that force equals mass times acceleration.",
        detected_language: str = "en-IN",
        confidence: float = 0.98,
        simulate_error: Optional[Exception] = None,
        error_after_chunks: Optional[int] = None,
        **kwargs: Any,
    ):
        self._provider_name = provider_name
        self._supported_languages = supported_languages or ["en-IN", "te-IN", "hi-IN"]
        self._sample_rates = sample_rates or [16000]
        self._partial_transcripts = partial_transcripts
        self._final_transcript = final_transcript
        self._detected_language = detected_language
        self._confidence = confidence
        self._simulate_error = simulate_error
        self._error_after_chunks = error_after_chunks

    @property
    def provider_name(self) -> str:
        """Name of the STT provider."""
        return self._provider_name

    @property
    def capabilities(self) -> STTCapabilities:
        """Supported capabilities for MockStreamingSTTAdapter."""
        return STTCapabilities(
            provider_name=self._provider_name,
            supported_languages=self._supported_languages,
            supports_language_detection=True,
            supports_word_timestamps=False,
            supported_audio_formats=["audio/wav", "audio/pcm", "audio/mp3", "audio/webm", "audio/ogg"],
            supports_streaming=True,
            streaming_chunk_bytes=3200,
            streaming_sample_rates=self._sample_rates,
        )

    async def transcribe(
        self,
        audio_data: Union[bytes, str, Path],
        lang_hints: Optional[List[str]] = None,
        **kwargs: Any
    ) -> TranscriptionResponse:
        """Batch transcription conforming to BaseSTTAdapter contract."""
        if self._simulate_error and self._error_after_chunks is None:
            raise self._simulate_error
        return TranscriptionResponse(
            self._final_transcript,
            detected_language=self._detected_language,
            confidence=self._confidence,
            duration_seconds=3.0,
            provider=self._provider_name,
            model="mock-stream-v1",
        )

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
        Stream audio chunks and yield typed STT events:
        TranscriptPartial -> TranscriptFinal -> STTCompleted.
        Supports cancellation and error simulation.
        """
        seq = 0
        chunk_count = 0
        total_bytes = 0
        active_lang = language_code if language_code and language_code != "indic-auto" else self._detected_language

        try:
            async for chunk in audio_stream:
                chunk_count += 1
                total_bytes += len(chunk)

                if self._error_after_chunks is not None and chunk_count >= self._error_after_chunks:
                    if self._simulate_error:
                        raise self._simulate_error
                    raise STTException("Simulated mid-stream provider error.", provider=self._provider_name)

                # Determine partial transcript text
                if self._partial_transcripts and (chunk_count - 1) < len(self._partial_transcripts):
                    partial_text = self._partial_transcripts[chunk_count - 1]
                else:
                    words = self._final_transcript.split()
                    word_count = min(chunk_count * 2, len(words))
                    partial_text = " ".join(words[:word_count]) if words else f"Recognized chunk {chunk_count}"

                stability = min(0.3 + (chunk_count * 0.15), 0.95)
                yield TranscriptPartial(
                    text=partial_text,
                    stability=round(stability, 2),
                    detected_language=active_lang,
                    duration_seconds=round(total_bytes / (sample_rate * 2), 3),
                    session_id=session_id,
                    turn_id=turn_id,
                    sequence_number=seq,
                    provider=self._provider_name,
                )
                seq += 1

            if self._simulate_error and self._error_after_chunks is None:
                raise self._simulate_error

            # Audio stream completed normally (sentinel received)
            calc_duration = round(total_bytes / (sample_rate * 2), 3) if total_bytes > 0 else 0.0
            final_text = self._final_transcript if total_bytes > 0 else ""

            yield TranscriptFinal(
                text=final_text,
                confidence=self._confidence if total_bytes > 0 else 0.0,
                detected_language=active_lang,
                duration_seconds=calc_duration,
                is_terminal=True,
                session_id=session_id,
                turn_id=turn_id,
                sequence_number=seq,
                provider=self._provider_name,
            )
            seq += 1

            yield STTCompleted(
                total_audio_seconds=calc_duration,
                final_text=final_text,
                session_id=session_id,
                turn_id=turn_id,
                sequence_number=seq,
                provider=self._provider_name,
            )
            seq += 1

        except asyncio.CancelledError:
            raise
        except GeneratorExit:
            return
