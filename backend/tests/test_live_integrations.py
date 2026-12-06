import os
import pytest

from backend.app.config import load_environment
from backend.app.services.stt_service import GnaniPrismaAdapter
from backend.app.services.tts_service import GnaniTimbreAdapter
from backend.app.services.llm_service import GeminiAdapter

# Load environment via configured AI_TUTOR_ENV_FILE or ambient environment
load_environment()

has_gemini_key = bool(os.getenv("GEMINI_API_KEY"))
has_gnani_key = bool(os.getenv("GNANI_API_KEY"))

@pytest.mark.integration
@pytest.mark.skipif(not has_gemini_key, reason="GEMINI_API_KEY not configured for live integration test")
@pytest.mark.asyncio
async def test_live_gemini_generation():
    """
    Live integration test verifying GeminiAdapter connects to official Gemini API,
    generates educational content, tracks latency, and captures token profiling.
    """
    # Use verified active lightweight model
    adapter = GeminiAdapter(
        primary_model=os.getenv("GEMINI_PRIMARY_MODEL", "gemini-3.5-flash-lite"),
        fallback_models=["gemini-3.5-flash", "gemini-3.6-flash"],
    )

    response = await adapter.generate(
        prompt="Explain what a cell is in one sentence for a grade 8 student.",
        system_instruction="You are a science tutor. Be brief.",
        temperature=0.3,
        timeout=20.0,
    )

    assert response.content is not None
    assert len(response.content) > 10
    assert response.latency_ms > 0
    assert response.usage.total_tokens > 0


@pytest.mark.integration
@pytest.mark.skipif(not has_gnani_key, reason="GNANI_API_KEY not configured for live integration test")
@pytest.mark.asyncio
async def test_live_gnani_tts_synthesis():
    """
    Live integration test verifying GnaniTimbreAdapter generates valid WAV audio
    with the 'timbre-v2.5' model and Telugu script detection.
    """
    adapter = GnaniTimbreAdapter(
        model="timbre-v2.5",
        default_voice="Pranav",
    )

    audio_bytes = await adapter.synthesize(
        text="నమస్కారం విద్యార్థి! ఈరోజు మనం వృత్తాల గురించి నేర్చుకుందాం.",
        voice="Pranav",
    )

    assert isinstance(audio_bytes, bytes)
    assert len(audio_bytes) > 500
    # WAV audio header check
    assert audio_bytes[:4] == b"RIFF"
    assert b"WAVE" in audio_bytes[:16]


@pytest.mark.integration
@pytest.mark.skipif(not has_gnani_key, reason="GNANI_API_KEY not configured for live integration test")
@pytest.mark.asyncio
async def test_live_gnani_stt_transcription():
    """
    Live integration test verifying GnaniPrismaAdapter transcribes audio
    using model 'prisma-v3.0' and bilingual routing.
    """
    # 1. Synthesize known audio sample via live TTS first
    tts_adapter = GnaniTimbreAdapter(model="timbre-v2.5", default_voice="Pranav")
    test_phrase = "నమస్కారం"
    audio_wav = await tts_adapter.synthesize(text=test_phrase, voice="Pranav")

    # 2. Transcribe using live STT adapter
    stt_adapter = GnaniPrismaAdapter(
        model="prisma-v3.0",
        default_langs=["te-IN", "en-IN"],
        max_retries=2,
    )

    transcript = await stt_adapter.transcribe(audio_wav)
    assert isinstance(transcript, str)
    assert len(transcript) > 0
