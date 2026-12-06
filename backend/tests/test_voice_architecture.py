"""
Phase 6.4C Provider-Independent Voice Architecture Verification Suite.
Validates abstract contracts, standardized request/response models, typed exceptions,
Gnani STT and TTS adapters, provider factory and registry, and thread/async safety.
"""

import os
import sys
import pytest
import asyncio
from unittest.mock import MagicMock, AsyncMock, patch

from backend.app.services.voice_contracts import (
    BaseSTTAdapter,
    BaseTTSAdapter,
    STTCapabilities,
    TTSCapabilities,
    AudioInput,
    TranscriptionRequest,
    TranscriptionResponse,
    SynthesisRequest,
    SynthesisResponse,
    VoiceProviderException,
    STTException,
    STTTimeoutException,
    STTAuthenticationException,
    STTUnsupportedAudioException,
    STTRateLimitException,
    TTSException,
    TTSTimeoutException,
    TTSAuthenticationException,
    TTSUnsupportedLanguageException,
    TTSRateLimitException,
)
from backend.app.services.stt_service import GnaniPrismaAdapter, STTService
from backend.app.services.tts_service import GnaniTimbreAdapter, TTSService
from backend.app.services.voice_factory import (
    get_stt_adapter,
    get_tts_adapter,
    register_stt_provider,
    register_tts_provider,
    get_supported_stt_providers,
    get_supported_tts_providers,
)


# ============================================================================
# 1. Contract & Abstract Base Class Compliance Tests
# ============================================================================

def test_stt_adapter_cannot_be_instantiated_directly():
    """BaseSTTAdapter is abstract and cannot be instantiated directly."""
    with pytest.raises(TypeError):
        BaseSTTAdapter()


def test_tts_adapter_cannot_be_instantiated_directly():
    """BaseTTSAdapter is abstract and cannot be instantiated directly."""
    with pytest.raises(TypeError):
        BaseTTSAdapter()


def test_backward_compatibility_aliases():
    """STTService and TTSService aliases point to abstract base contracts."""
    assert STTService is BaseSTTAdapter
    assert TTSService is BaseTTSAdapter


# ============================================================================
# 2. Standardized Response Models & Type Subclassing
# ============================================================================

def test_transcription_response_string_subclassing():
    """
    TranscriptionResponse must subclass str for seamless backward compatibility
    with code expecting plain string, while exposing rich typed metadata.
    """
    resp = TranscriptionResponse(
        "Newton's second law",
        raw_text="Newton's second law",
        provider="gnani",
        detected_language="en-IN",
        confidence=0.98,
        duration_seconds=3.2,
        model="prisma-v3.0",
    )

    # String behavior
    assert isinstance(resp, str)
    assert resp == "Newton's second law"
    assert resp.startswith("Newton")
    assert len(resp) == len("Newton's second law")
    assert resp.upper() == "NEWTON'S SECOND LAW"

    # Metadata attributes
    assert resp.provider == "gnani"
    assert resp.detected_language == "en-IN"
    assert resp.confidence == 0.98
    assert resp.duration_seconds == 3.2
    assert resp.model == "prisma-v3.0"


def test_synthesis_response_bytes_subclassing():
    """
    SynthesisResponse must subclass bytes for seamless backward compatibility
    with code expecting raw audio bytes, while exposing rich typed metadata.
    """
    sample_wav = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
    resp = SynthesisResponse(
        sample_wav,
        mime_type="audio/wav",
        duration_seconds=1.5,
        provider="gnani",
        voice="Pranav",
        sample_rate=16000,
    )

    # Bytes behavior
    assert isinstance(resp, bytes)
    assert resp[:4] == b"RIFF"
    assert len(resp) == len(sample_wav)
    assert resp == sample_wav

    # Metadata attributes
    assert resp.mime_type == "audio/wav"
    assert resp.duration_seconds == 1.5
    assert resp.provider == "gnani"
    assert resp.voice == "Pranav"
    assert resp.sample_rate == 16000
    assert resp.byte_size == len(sample_wav)


# ============================================================================
# 3. Standardized Exception Hierarchy Tests
# ============================================================================

def test_voice_exception_hierarchy():
    """Verify that typed exceptions inherit properly from VoiceProviderException."""
    stt_err = STTTimeoutException("STT timed out", provider="gnani")
    assert isinstance(stt_err, STTException)
    assert isinstance(stt_err, VoiceProviderException)
    assert stt_err.is_transient is True
    assert stt_err.provider == "gnani"

    tts_err = TTSAuthenticationException("Invalid API key", provider="gnani")
    assert isinstance(tts_err, TTSException)
    assert isinstance(tts_err, VoiceProviderException)
    assert tts_err.is_transient is False

    unsupported_lang = TTSUnsupportedLanguageException("Lang not supported", provider="gnani")
    assert isinstance(unsupported_lang, TTSException)

    rate_limit = TTSRateLimitException("Quota exceeded", provider="gnani")
    assert isinstance(rate_limit, TTSException)
    assert rate_limit.is_transient is True


# ============================================================================
# 4. Gnani STT Adapter Contract & Behavior Tests
# ============================================================================

@pytest.mark.asyncio
async def test_gnani_stt_adapter_properties_and_success(tmp_path):
    """GnaniPrismaAdapter satisfies BaseSTTAdapter contract and returns TranscriptionResponse."""
    mock_client = MagicMock()
    mock_client.transcribe.return_value = "Force is equal to mass times acceleration."

    adapter = GnaniPrismaAdapter(
        api_key="mock_key",
        model="prisma-v3.0",
        client=mock_client,
    )

    assert adapter.provider_name == "gnani"
    assert isinstance(adapter.capabilities, STTCapabilities)
    assert adapter.capabilities.provider_name == "gnani"
    assert "te-IN" in adapter.capabilities.supported_languages
    assert "en-IN" in adapter.capabilities.supported_languages

    # Create dummy audio file
    dummy_wav = tmp_path / "test.wav"
    dummy_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")

    result = await adapter.transcribe(str(dummy_wav), lang_hints=["te-IN", "en-IN"])

    assert isinstance(result, TranscriptionResponse)
    assert isinstance(result, str)
    assert result == "Force is equal to mass times acceleration."
    assert result.provider == "gnani"
    assert result.model == "prisma-v3.0"
    assert result.detected_language in ("te-IN", "en-IN", None)


@pytest.mark.asyncio
async def test_gnani_stt_adapter_transient_retry(tmp_path):
    """GnaniPrismaAdapter retries transient WinError 10053 socket drops."""
    mock_client = MagicMock()
    # First call fails with transient socket error, second succeeds
    sock_error = OSError(10053, "An established connection was aborted by the software in your host machine")
    mock_client.transcribe.side_effect = [sock_error, "Retried transcript successfully."]

    adapter = GnaniPrismaAdapter(
        api_key="mock_key",
        max_retries=3,
        client=mock_client,
    )

    dummy_wav = tmp_path / "test_retry.wav"
    dummy_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")

    result = await adapter.transcribe(str(dummy_wav))
    assert result == "Retried transcript successfully."
    assert mock_client.transcribe.call_count == 2


@pytest.mark.asyncio
async def test_gnani_stt_adapter_maps_exceptions(tmp_path):
    """GnaniPrismaAdapter maps client errors to typed STTException."""
    mock_client = MagicMock()
    mock_client.transcribe.side_effect = TimeoutError("Connection timed out after 10s")

    adapter = GnaniPrismaAdapter(
        api_key="mock_key",
        client=mock_client,
    )

    dummy_wav = tmp_path / "test_timeout.wav"
    dummy_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")

    with pytest.raises(STTTimeoutException) as exc_info:
        await adapter.transcribe(str(dummy_wav))
    assert exc_info.value.provider == "gnani"
    assert exc_info.value.is_transient is True


# ============================================================================
# 5. Gnani TTS Adapter Contract & Behavior Tests
# ============================================================================

@pytest.mark.asyncio
async def test_gnani_tts_adapter_properties_and_success(tmp_path):
    """GnaniTimbreAdapter satisfies BaseTTSAdapter contract and returns SynthesisResponse."""
    fake_wav_data = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00data\x00\x00\x00\x00"

    def fake_sync_worker(*args, **kwargs):
        # Emulate _sync_synthesize_worker writing output file
        output_file = kwargs.get("output_file")
        if output_file:
            with open(output_file, "wb") as f:
                f.write(fake_wav_data)
        return SynthesisResponse(
            fake_wav_data,
            mime_type="audio/wav",
            provider="gnani",
            voice="Pranav",
        )

    mock_client = MagicMock()
    adapter = GnaniTimbreAdapter(
        api_key="mock_key",
        client=mock_client,
        temp_dir=str(tmp_path),
    )

    assert adapter.provider_name == "gnani"
    assert isinstance(adapter.capabilities, TTSCapabilities)
    assert adapter.capabilities.provider_name == "gnani"
    assert "te-IN" in adapter.capabilities.supported_languages
    assert "Pranav" in adapter.capabilities.supported_voices

    with patch.object(adapter, "_sync_synthesize_worker", side_effect=fake_sync_worker):
        result = await adapter.synthesize(text="Hello student", voice="Pranav", language="en-IN")

        assert isinstance(result, SynthesisResponse)
        assert isinstance(result, bytes)
        assert result[:4] == b"RIFF"
        assert result.provider == "gnani"
        assert result.voice == "Pranav"
        assert result.mime_type == "audio/wav"


# ============================================================================
# 6. Voice Factory & Provider Registry Tests
# ============================================================================

def test_voice_factory_default_providers():
    """Factory returns Gnani adapters by default."""
    mock_stt_client = MagicMock()
    stt_adapter = get_stt_adapter("gnani", client=mock_stt_client)
    assert isinstance(stt_adapter, GnaniPrismaAdapter)
    assert stt_adapter.provider_name == "gnani"

    mock_tts_client = MagicMock()
    tts_adapter = get_tts_adapter("gnani", client=mock_tts_client)
    assert isinstance(tts_adapter, GnaniTimbreAdapter)
    assert tts_adapter.provider_name == "gnani"


def test_voice_factory_unsupported_stt_provider_fails_closed():
    """Requesting an unsupported STT provider fails clearly with supported list."""
    with pytest.raises(ValueError) as exc_info:
        get_stt_adapter("unsupported_stt_vendor")
    err_msg = str(exc_info.value)
    assert "Unsupported STT provider" in err_msg
    assert "unsupported_stt_vendor" in err_msg
    assert "gnani" in err_msg


def test_voice_factory_unsupported_tts_provider_fails_closed():
    """Requesting an unsupported TTS provider fails clearly with supported list."""
    with pytest.raises(ValueError) as exc_info:
        get_tts_adapter("unsupported_tts_vendor")
    err_msg = str(exc_info.value)
    assert "Unsupported TTS provider" in err_msg
    assert "unsupported_tts_vendor" in err_msg
    assert "gnani" in err_msg


def test_voice_factory_missing_credentials_fails_closed(monkeypatch):
    """Factory fails safely when required provider credentials are missing."""
    monkeypatch.delenv("GNANI_API_KEY", raising=False)

    with pytest.raises((ValueError, RuntimeError)) as exc_info:
        get_stt_adapter("gnani", api_key=None, client=None)
    assert "GNANI_API_KEY missing" in str(exc_info.value)


def test_voice_factory_custom_provider_registration():
    """Custom provider can be registered and retrieved through factory."""
    class CustomMockSTT(BaseSTTAdapter):
        @property
        def provider_name(self) -> str:
            return "custom_mock"

        @property
        def capabilities(self) -> STTCapabilities:
            return STTCapabilities(provider_name="custom_mock", supported_languages=["en-US"])

        async def transcribe(self, audio, **kwargs):
            return TranscriptionResponse("custom mock transcript", provider="custom_mock")

    register_stt_provider("custom_mock", CustomMockSTT)
    assert "custom_mock" in get_supported_stt_providers()

    adapter = get_stt_adapter("custom_mock")
    assert isinstance(adapter, CustomMockSTT)
    assert adapter.provider_name == "custom_mock"


def test_register_invalid_class_raises_type_error():
    """Registering a class not inheriting from base adapter raises TypeError."""
    class InvalidAdapter:
        pass

    with pytest.raises(TypeError):
        register_stt_provider("invalid", InvalidAdapter)

    with pytest.raises(TypeError):
        register_tts_provider("invalid", InvalidAdapter)


# ============================================================================
# 7. Route Integration Tests with Standardized Voice Adapters
# ============================================================================

from backend.app.main import app
from backend.app.db.models.student import Student
from backend.app.api.security import create_access_token
import backend.app.api.routes.audio as audio_mod


@pytest.mark.asyncio
async def test_audio_routes_stt_standardized_adapter_integration(client, db_session, tmp_path, monkeypatch):
    """Audio upload and transcribe route seamlessly interoperates with BaseSTTAdapter."""
    storage_dir = str(tmp_path / "audio_voice_arch")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)

    student = Student(
        id="std_voice_arch_1",
        nickname="VoiceArchStudent",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    headers = {"Authorization": f"Bearer {token}"}

    # Standardized mock STT adapter
    class MockSTT(BaseSTTAdapter):
        @property
        def provider_name(self) -> str:
            return "mock_voice"

        @property
        def capabilities(self) -> STTCapabilities:
            return STTCapabilities(provider_name="mock_voice", supported_languages=["en-IN"])

        async def transcribe(self, audio, **kwargs):
            return TranscriptionResponse(
                "Standardized transcription text.",
                provider="mock_voice",
                detected_language="en-IN",
                confidence=0.99,
            )

    app.state.stt_service = MockSTT()

    # Upload WAV with transcribe=True
    wav_content = b"RIFF\x28\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x44\xac\x00\x00\x88\x58\x01\x00\x02\x00\x10\x00data\x04\x00\x00\x00\x00\x00\x00\x00"
    files = {"file": ("test.wav", wav_content, "audio/wav")}

    resp = await client.post("/api/v1/audio/upload?transcribe=true", files=files, headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["transcript"] == "Standardized transcription text."
    assert "audio_id" in data


@pytest.mark.asyncio
async def test_audio_routes_stt_typed_exception_handling(client, db_session, tmp_path, monkeypatch):
    """Audio transcribe route maps STT exception cleanly to HTTP 502."""
    storage_dir = str(tmp_path / "audio_voice_arch_err")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)

    student = Student(
        id="std_voice_arch_2",
        nickname="VoiceArchStudent2",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    headers = {"Authorization": f"Bearer {token}"}

    class FailingSTT(BaseSTTAdapter):
        @property
        def provider_name(self) -> str:
            return "failing_voice"

        @property
        def capabilities(self) -> STTCapabilities:
            return STTCapabilities(provider_name="failing_voice", supported_languages=["en-IN"])

        async def transcribe(self, audio, **kwargs):
            raise STTTimeoutException("STT provider socket timed out", provider="failing_voice")

    app.state.stt_service = FailingSTT()

    # Upload file first without transcribe
    wav_content = b"RIFF\x28\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x44\xac\x00\x00\x88\x58\x01\x00\x02\x00\x10\x00data\x04\x00\x00\x00\x00\x00\x00\x00"
    files = {"file": ("test.wav", wav_content, "audio/wav")}
    upload_res = await client.post("/api/v1/audio/upload", files=files, headers=headers)
    assert upload_res.status_code == 200
    audio_id = upload_res.json()["audio_id"]

    # Now call explicit transcribe endpoint
    resp = await client.post(f"/api/v1/audio/{audio_id}/transcribe", headers=headers)
    assert resp.status_code == 502
    assert "STT transcription failed" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_audio_routes_tts_standardized_adapter_integration(client, db_session, tmp_path, monkeypatch):
    """Audio synthesize route seamlessly interoperates with BaseTTSAdapter."""
    storage_dir = str(tmp_path / "audio_voice_arch_tts")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)

    student = Student(
        id="std_voice_arch_3",
        nickname="VoiceArchStudent3",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    headers = {"Authorization": f"Bearer {token}"}

    sample_wav = b"RIFF\x28\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x44\xac\x00\x00\x88\x58\x01\x00\x02\x00\x10\x00data\x04\x00\x00\x00\x00\x00\x00\x00"

    class MockTTS(BaseTTSAdapter):
        @property
        def provider_name(self) -> str:
            return "mock_tts"

        @property
        def capabilities(self) -> TTSCapabilities:
            return TTSCapabilities(
                provider_name="mock_tts",
                supported_languages=["en-IN", "te-IN"],
                supported_voices=["Pranav"],
            )

        async def synthesize(self, text: str, **kwargs):
            return SynthesisResponse(
                sample_wav,
                mime_type="audio/wav",
                provider="mock_tts",
                voice="Pranav",
            )

    app.state.tts_service = MockTTS()

    resp = await client.post("/api/v1/audio/synthesize", json={"text": "Synthesize this text."}, headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert "audio_id" in data
    assert "audio_url" in data
    assert data["byte_size"] == len(sample_wav)
    assert data["mime_type"] == "audio/wav"


@pytest.mark.asyncio
async def test_audio_routes_tts_typed_exception_handling(client, db_session, tmp_path, monkeypatch):
    """Audio synthesize route maps TTS exception cleanly to HTTP 502."""
    storage_dir = str(tmp_path / "audio_voice_arch_tts_err")
    os.makedirs(storage_dir, exist_ok=True)
    monkeypatch.setattr(audio_mod, "STORAGE_DIR", storage_dir)

    student = Student(
        id="std_voice_arch_4",
        nickname="VoiceArchStudent4",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    headers = {"Authorization": f"Bearer {token}"}

    class FailingTTS(BaseTTSAdapter):
        @property
        def provider_name(self) -> str:
            return "failing_tts"

        @property
        def capabilities(self) -> TTSCapabilities:
            return TTSCapabilities(
                provider_name="failing_tts",
                supported_languages=["en-IN"],
                supported_voices=["Pranav"],
            )

        async def synthesize(self, text: str, **kwargs):
            raise TTSTimeoutException("TTS synthesis timed out after 8s", provider="failing_tts")

    app.state.tts_service = FailingTTS()

    resp = await client.post("/api/v1/audio/synthesize", json={"text": "Synthesize error text."}, headers=headers)
    assert resp.status_code == 502
    assert "TTS synthesis failed" in resp.json()["detail"]


def test_voice_factory_env_variable_resolution(monkeypatch):
    """Factory correctly resolves STT_PROVIDER and TTS_PROVIDER from environment."""
    monkeypatch.setenv("STT_PROVIDER", "gnani")
    monkeypatch.setenv("TTS_PROVIDER", "gnani")
    mock_stt_client = MagicMock()
    mock_tts_client = MagicMock()

    stt = get_stt_adapter(client=mock_stt_client)
    assert stt.provider_name == "gnani"

    tts = get_tts_adapter(client=mock_tts_client)
    assert tts.provider_name == "gnani"

    monkeypatch.setenv("STT_PROVIDER", "invalid_vendor_from_env")
    with pytest.raises(ValueError) as exc:
        get_stt_adapter()
    assert "invalid_vendor_from_env" in str(exc.value)
