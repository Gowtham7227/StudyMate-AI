import os
import pytest
from unittest.mock import MagicMock, patch
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.services.stt_service import GnaniPrismaAdapter, STTException
from backend.app.services.tts_service import (
    GnaniTimbreAdapter,
    clean_text_for_speech,
    detect_tts_language,
    TTSException,
)
from backend.app.services.llm_service import (
    GeminiAdapter,
    LLMResponse,
    LLMException,
)
from backend.app.services.curriculum_service import CurriculumService
from backend.app.db.models.student import Student
from backend.app.db.models.curriculum import CurriculumSource, Subject, Topic

# ==========================================
# 1. STT Service Tests
# ==========================================

@pytest.mark.asyncio
async def test_stt_transcribe_success(tmp_path):
    mock_client = MagicMock()
    mock_client.transcribe.return_value = {"transcript": "నమస్కారం గురువుగారు", "status": "success"}

    adapter = GnaniPrismaAdapter(api_key="dummy_key", client=mock_client)
    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"RIFFdummywavdata")

    transcript = await adapter.transcribe(str(audio_file))
    assert transcript == "నమస్కారం గురువుగారు"
    assert mock_client.transcribe.call_count == 1

@pytest.mark.asyncio
async def test_stt_transcribe_retry_on_socket_error(tmp_path):
    mock_client = MagicMock()
    # First call raises WinError 10053 transient error, second call succeeds
    mock_client.transcribe.side_effect = [
        Exception("WinError 10053: An established connection was aborted by software"),
        {"transcript": "ద్వితీయ ప్రయత్నం విజయవంతం"},
    ]

    adapter = GnaniPrismaAdapter(api_key="dummy_key", max_retries=3, client=mock_client)
    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"RIFFdummywavdata")

    transcript = await adapter.transcribe(str(audio_file))
    assert transcript == "ద్వితీయ ప్రయత్నం విజయవంతం"
    assert mock_client.transcribe.call_count == 2

@pytest.mark.asyncio
async def test_stt_transcribe_exhaustion_failure(tmp_path):
    mock_client = MagicMock()
    # Consistently raise fatal socket error across all attempts and fallbacks
    mock_client.transcribe.side_effect = Exception("Connection aborted: WinError 10053")

    adapter = GnaniPrismaAdapter(api_key="dummy_key", max_retries=2, client=mock_client)
    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"RIFFdummywavdata")

    with pytest.raises(STTException) as excinfo:
        await adapter.transcribe(str(audio_file))
    assert "STT transcription failed" in str(excinfo.value)

@pytest.mark.asyncio
async def test_stt_transcribe_bytes_cleanup():
    mock_client = MagicMock()
    captured_paths = []

    def fake_transcribe(audio, **kwargs):
        captured_paths.append(audio)
        assert os.path.exists(audio)
        return {"transcript": "Bytes audio recognized"}

    mock_client.transcribe.side_effect = fake_transcribe

    adapter = GnaniPrismaAdapter(api_key="dummy_key", client=mock_client)
    audio_bytes = b"RIFFtestheaderdata"

    transcript = await adapter.transcribe(audio_bytes)
    assert transcript == "Bytes audio recognized"
    assert len(captured_paths) == 1
    # Verify temporary file was deleted after execution
    assert not os.path.exists(captured_paths[0])


# ==========================================
# 2. TTS Service Tests
# ==========================================

def test_clean_text_for_speech():
    raw_markdown = """
    # Chapter 1: Mathematics
    Here is a formula: **x^2 - 4x + 4 = 0**
    * Point 1: `(-g, -f)` represents the center.
    * Point 2: Radius formula is `sqrt(g^2 + f^2 - c)`.
    - Point 3: H2O is water.
    """
    cleaned = clean_text_for_speech(raw_markdown)
    assert "#" not in cleaned
    assert "`" not in cleaned
    # Ensure formula parts and signs are preserved
    assert "x^2 - 4x + 4 = 0" in cleaned
    assert "(-g, -f)" in cleaned
    assert "sqrt(g^2 + f^2 - c)" in cleaned
    assert "H2O is water" in cleaned

def test_clean_text_preserves_multiplication_and_math_operators():
    """
    Regression test ensuring mathematical multiplication (e.g. 2*x, 3 * y),
    negative coordinates, LaTeX symbols, and formulas are strictly preserved
    while markdown formatting (bold, italics, headers) is removed.
    """
    # 1. Multiplication expressions
    t1 = clean_text_for_speech("Solve 2*x + 5 = 15.")
    assert "2 * x" in t1 or "2*x" in t1
    assert "5 = 15" in t1

    t2 = clean_text_for_speech("Area = 3 * y and (a + b) * (a - b)")
    assert "3 * y" in t2
    assert "(a + b) * (a - b)" in t2

    # 2. Negative coordinates and minus signs
    t3 = clean_text_for_speech("**Important:** The center of circle is `(-g, -f)`.")
    assert "Important:" in t3
    assert "**" not in t3
    assert "(-g, -f)" in t3

    # 3. Formula with minus and radicals
    t4 = clean_text_for_speech("Radius formula: `sqrt(g^2 + f^2 - c)`.")
    assert "sqrt(g^2 + f^2 - c)" in t4

    # 4. LaTeX and markdown italics distinction
    t5 = clean_text_for_speech("*Note:* Check $x - h$ and $2 \\times 3$.")
    assert "*Note:*" not in t5
    assert "Note: Check x - h" in t5
    assert "2 * 3" in t5

    # 5. Telugu text with mathematical equation
    t6 = clean_text_for_speech("వృత్తం సమీకరణం: x^2 + y^2 + 2*g*x + 2*f*y + c = 0")
    assert "వృత్తం సమీకరణం:" in t6
    assert "2 * g * x" in t6 or "2*g*x" in t6

def test_detect_tts_language():
    telugu_text = "వృత్తం యొక్క కేంద్రం (-g, -f)."
    english_text = "The center of the circle is (-g, -f)."
    mixed_text = "This is Physics భౌతిక శాస్త్రం."

    assert detect_tts_language(telugu_text) == "te-IN"
    assert detect_tts_language(english_text) == "en-IN"
    assert detect_tts_language(mixed_text) == "te-IN"
    assert detect_tts_language("") == "te-IN"

@pytest.mark.asyncio
async def test_tts_synthesize_success():
    mock_client = MagicMock()

    def fake_synthesize(text, voice, model, language, output_file):
        with open(output_file, "wb") as f:
            f.write(b"RIFFfakespeechwavdata")

    mock_client.synthesize.side_effect = fake_synthesize

    adapter = GnaniTimbreAdapter(api_key="dummy_key", client=mock_client)
    audio_bytes = await adapter.synthesize("నమస్కారం", voice="Pranav")

    assert audio_bytes == b"RIFFfakespeechwavdata"
    assert mock_client.synthesize.call_count == 1

@pytest.mark.asyncio
async def test_tts_synthesize_empty_input():
    mock_client = MagicMock()
    adapter = GnaniTimbreAdapter(api_key="dummy_key", client=mock_client)
    audio_bytes = await adapter.synthesize("   ")
    assert audio_bytes == b""
    assert mock_client.synthesize.call_count == 0


# ==========================================
# 3. LLM Service Tests
# ==========================================

class SampleQuizItem(BaseModel):
    question: str
    correct_answer: str

@pytest.mark.asyncio
async def test_gemini_generate_success_and_profiling():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "Newton's first law of motion states..."
    mock_response.usage_metadata.prompt_token_count = 25
    mock_response.usage_metadata.candidates_token_count = 50
    mock_response.usage_metadata.total_token_count = 75

    mock_client.models.generate_content.return_value = mock_response

    adapter = GeminiAdapter(
        api_key="dummy_key",
        primary_model="gemini-3.5-flash",
        client=mock_client,
    )

    res = await adapter.generate(
        prompt="Explain Newton's first law",
        system_instruction="You are a physics tutor",
    )

    assert "Newton's first law" in res.content
    assert res.model == "gemini-3.5-flash"
    assert res.usage.prompt_tokens == 25
    assert res.usage.candidate_tokens == 50
    assert res.usage.total_tokens == 75
    assert res.latency_ms >= 0

@pytest.mark.asyncio
async def test_gemini_health_cache_ttl():
    mock_client = MagicMock()
    mock_client.models.get.return_value = MagicMock(name="gemini-3.5-flash")

    adapter = GeminiAdapter(
        api_key="dummy_key",
        primary_model="gemini-3.5-flash",
        client=mock_client,
    )

    # First check invokes client.models.get
    assert adapter.is_model_healthy("gemini-3.5-flash") is True
    assert mock_client.models.get.call_count == 1

    # Second check within TTL must NOT invoke client.models.get again
    assert adapter.is_model_healthy("gemini-3.5-flash") is True
    assert mock_client.models.get.call_count == 1

@pytest.mark.asyncio
async def test_gemini_fallback_on_primary_failure():
    mock_client = MagicMock()
    fallback_response = MagicMock()
    fallback_response.text = "Fallback answer from secondary model"
    fallback_response.usage_metadata = None

    # First call (primary model) fails with 404/quota, second call (fallback model) succeeds
    mock_client.models.generate_content.side_effect = [
        Exception("Model not found 404: gemini-3.5-flash"),
        fallback_response,
    ]

    adapter = GeminiAdapter(
        api_key="dummy_key",
        primary_model="gemini-3.5-flash",
        fallback_models=["gemini-3.5-flash-lite"],
        client=mock_client,
    )

    res = await adapter.generate("Test prompt")
    assert res.content == "Fallback answer from secondary model"
    assert res.model == "gemini-3.5-flash-lite"
    assert mock_client.models.generate_content.call_count == 2

@pytest.mark.asyncio
async def test_gemini_structured_json_schema():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = '{"question": "What is the speed of light?", "correct_answer": "3x10^8 m/s"}'
    mock_response.usage_metadata = None

    mock_client.models.generate_content.return_value = mock_response

    adapter = GeminiAdapter(
        api_key="dummy_key",
        primary_model="gemini-3.5-flash",
        client=mock_client,
    )

    res = await adapter.generate(
        prompt="Generate a physics quiz question",
        json_schema=SampleQuizItem,
    )

    assert res.parsed_json is not None
    assert isinstance(res.parsed_json, SampleQuizItem)
    assert res.parsed_json.question == "What is the speed of light?"
    assert res.parsed_json.correct_answer == "3x10^8 m/s"


# ==========================================
# 4. Curriculum Service Database Tests
# ==========================================

@pytest.mark.asyncio
async def test_curriculum_service_queries(db_session: AsyncSession):
    # 1. Seed Curriculum Source
    ncert_source = CurriculumSource(
        id="src_ncert_10",
        board_or_state="NCERT",
        academic_year="2025-2026",
        textbook_title="Class 10 Science",
        textbook_edition="NCERT Edition 2024-25",
        publication_source="NCERT Publication Division",
        document_ref="NCERT-Class10-Science-Ch10",
    )
    db_session.add(ncert_source)

    # 2. Seed Subject & Topic
    science_subject = Subject(
        id="subj_sc_10",
        name="Science",
        education_level="school",
        group_stream=None,
    )
    db_session.add(science_subject)

    light_topic = Topic(
        id="topic_light_10",
        source_id="src_ncert_10",
        subject_id="subj_sc_10",
        grade_or_year=10,
        chapter_number=10,
        chapter_title="Light: Reflection and Refraction",
        section_name="Reflection & Mirrors",
        learning_objectives_json='["Understand reflection", "Spherical mirrors"]',
        verified_formulas_json='{"mirror_formula": "1/f = 1/v + 1/u"}',
    )
    db_session.add(light_topic)

    # 3. Seed Students: One School Class 10, One Intermediate 1st Year MPC
    school_student = Student(
        id="student_school_001",
        nickname="Ravi",
        education_level="school",
        grade_or_year=10,
        group_stream=None,
        recovery_code_hash="mock_rec_hash_school",
    )
    inter_student = Student(
        id="student_inter_001",
        nickname="Pooja",
        education_level="intermediate",
        grade_or_year=1,
        group_stream="MPC",
        recovery_code_hash="mock_rec_hash_inter",
    )
    db_session.add_all([school_student, inter_student])
    await db_session.commit()

    # 4. Query student curriculum
    curriculum = await CurriculumService.get_curriculum_for_student(
        db_session, "student_school_001"
    )
    assert curriculum["education_level"] == "school"
    assert curriculum["grade_or_year"] == 10
    assert len(curriculum["curriculum"]) == 1
    assert curriculum["curriculum"][0]["subject_name"] == "Science"
    assert curriculum["curriculum"][0]["source_board"] == "NCERT"
    assert len(curriculum["curriculum"][0]["topics"]) == 1
    assert curriculum["curriculum"][0]["topics"][0]["chapter_title"] == "Light: Reflection and Refraction"

    # 5. Verify Topic Alignment
    # Class 10 student should align with Class 10 topic
    is_valid_school = await CurriculumService.validate_topic_alignment(
        db_session, "student_school_001", "topic_light_10"
    )
    assert is_valid_school is True

    # Intermediate student should NOT align with Class 10 topic
    is_valid_inter = await CurriculumService.validate_topic_alignment(
        db_session, "student_inter_001", "topic_light_10"
    )
    assert is_valid_inter is False
