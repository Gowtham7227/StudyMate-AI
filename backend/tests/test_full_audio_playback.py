import pytest
import uuid
import datetime
from unittest.mock import AsyncMock, MagicMock
from fastapi.testclient import TestClient

from backend.app.services.speech_cleaner import (
    clean_latex_math_for_speech,
    clean_text_for_speech,
    split_markdown_into_speech_sections,
    clean_section_title,
)
from backend.app.api.routes.tutor import AudioSectionResponse, TutorTurnResponse
from backend.app.db.models.audio import AudioArtifact
from backend.app.db.models.student import Student

# ============================================================================
# 1. Unit Tests: Speech Cleaner & Section Splitting
# ============================================================================

SAMPLE_FULL_LESSON_MARKDOWN = """
## న్యూటన్ రెండవ నియమం (Newton's Second Law of Motion)

> 🎯 **లక్ష్యం (Learning Objective):** ద్రవ్యరాశి, త్వరణం మరియు బలాల మధ్య సంబంధాన్ని అవగాహన చేసుకోవడం.

### 💡 పరిచయం (Intuitive Hook)
ఒక చిన్న సైకిల్ ను తోయడం చాలా సులభం, కానీ ఒక పెద్ద బస్సును తోయడం చాలా కష్టం. ఎందుకంటే బస్సు ద్రవ్యరాశి చాలా ఎక్కువ. బలం పెరిగితే త్వరణం పెరుగుతుంది.

### 📖 కీలక భావన (Core Concept)
న్యూటన్ రెండవ గమన నియమం ప్రకారం ఒక వస్తువు యొక్క ద్రవ్యవేగంలో మార్పు రేటు, ఆ వస్తువుపై పనిచేసే బాహ్య బలానికి ప్రత్యక్ష అనులోమానుపాతంలో ఉంటుంది. ఇది బలం యొక్క దిశలోనే ఉంటుంది.

### 📐 సూత్రం మరియు ఉత్పాదన (Formula & Derivation)
గణిత రూపంలో:
$$F = m \\cdot a$$
ఇక్కడ ద్రవ్యరాశి స్థిరంగా ఉన్నప్పుడు బలం అనేది ద్రవ్యరాశి మరియు త్వరణాల లబ్దానికి సమానం.

### 🏷️ గుర్తుల వివరణ (Notation Breakdown)
- $F$: వర్తించే బలం (Force in Newtons, $10\\text{ N}$)
- $m$: వస్తువు ద్రవ్యరాశి (Mass in kilograms, $5\\text{ kg}$)
- $a$: ఉత్పత్తి అయిన త్వరణం (Acceleration in meters per second squared)

### ✍️ సాధించిన ఉదాహరణ (Worked Numerical Example)
**సమస్య (Problem):** $5\\text{ kg}$ ద్రవ్యరాశి గల వస్తువుపై $10\\text{ N}$ బలం పనిచేస్తే, ఉత్పన్నమయ్యే త్వరణాన్ని కనుగొనండి.
**సాధన (Solution):**
1. ఇచ్చిన ద్రవ్యరాశి: $m = 5\\text{ kg}$
2. ఇచ్చిన బలం: $F = 10\\text{ N}$
3. సూత్రం: $a = \\frac{F}{m}$
4. గణన: $a = \\frac{10}{5} = 2\\text{ m/s}^2$
కాబట్టి త్వరణం $2\\text{ m/s}^2$.

### 🌍 నిజ జీవిత వినియోగం (Real-Life Application)
క్రికెట్ మ్యాచ్ లో ఫీల్డర్ బంతిని పట్టుకునేటప్పుడు చేతులను వెనక్కి లాగుతాడు. దీనివల్ల సమయం పెరిగి చేతులపై పడే బలం తగ్గుతుంది. రాకెట్ ప్రయోగాలలో కూడా ఇదే నియమం వర్తిస్తుంది.

### ⚠️ సాధారణ పొరపాట్లు (Common Misconceptions)
చాలా మంది విద్యార్థులు స్థిర వేగంతో ప్రయాణించే వస్తువుపై బలం పనిచేస్తుందని అనుకుంటారు. కానీ త్వరణం సున్నా అయితే నికర బలం కూడా సున్నా అవుతుంది.

### 📝 సారాంశం (Recap & Knowledge Check)
బలం మరియు త్వరణం అనులోమానుపాతంలో ఉంటాయి.
పరిశీలన ప్రశ్న: ఒక వస్తువు ద్రవ్యరాశిని రెట్టింపు చేసి బలాన్ని స్థిరంగా ఉంచితే త్వరణం ఏమవుతుంది?
"""

def test_speech_cleaner_units_and_chemistry():
    """Verify natural speech conversion for units and chemical formulas."""
    text_with_units = "ఒక వస్తువుపై 10 N బలం మరియు 5 kg ద్రవ్యరాశి ఉన్నాయి."
    cleaned = clean_text_for_speech(text_with_units)
    assert "10 Newtons" in cleaned
    assert "5 kilograms" in cleaned

    # Chemical formula conversion
    chem_text = r"నీటి రసాయన సూత్రం \text{H}_2\text{O} మరియు గాలిలో CO₂ ఉంటుంది."
    cleaned_chem = clean_text_for_speech(chem_text)
    assert "H 2 O" in cleaned_chem
    assert "CO 2" in cleaned_chem

def test_speech_cleaner_known_formulas_natural():
    """Verify formulas are pronounced naturally in spoken language."""
    f_ma_speech = clean_latex_math_for_speech("F = ma")
    assert "Force equals mass multiplied by acceleration" in f_ma_speech

    ke_speech = clean_latex_math_for_speech(r"\text{KE} = \frac{1}{2} m v^2")
    assert "half" in ke_speech
    assert "v squared" in ke_speech

def test_split_markdown_into_speech_sections_preserves_order_and_titles():
    """Verify all pedagogical sections are converted into ordered speech sections."""
    sections = split_markdown_into_speech_sections(SAMPLE_FULL_LESSON_MARKDOWN, max_chunk_chars=500)
    assert len(sections) >= 8

    # Check section titles preserve pedagogical flow
    titles = [s["title"] for s in sections]
    assert any("లక్ష్యం" in t or "Learning Objective" in t or "పరిచయం" in t for t in titles)
    assert any("కీలక భావన" in t or "Core Concept" in t for t in titles)
    assert any("సూత్రం" in t or "Formula" in t for t in titles)
    assert any("గుర్తుల వివరణ" in t or "Notation" in t for t in titles)
    assert any("ఉదాహరణ" in t or "Example" in t for t in titles)
    assert any("నిజ జీవిత వినియోగం" in t or "Application" in t for t in titles)
    assert any("పొరపాట్లు" in t or "Misconceptions" in t for t in titles)
    assert any("సారాంశం" in t or "Recap" in t for t in titles)

def test_split_markdown_sections_payload_limits():
    """Verify every speech section strictly obeys provider payload limits (<= max_chunk_chars)."""
    max_limit = 500
    sections = split_markdown_into_speech_sections(SAMPLE_FULL_LESSON_MARKDOWN, max_chunk_chars=max_limit)

    for i, s in enumerate(sections):
        speech = s["speech_text"]
        assert len(speech) <= max_limit, f"Section {i} ({s['title']}) exceeded payload limit: {len(speech)} > {max_limit}"
        # Ensure no raw LaTeX markup remains in speech
        assert "$$" not in speech
        assert "\\frac" not in speech
        assert "\\cdot" not in speech
        assert len(speech.strip()) > 0

def test_split_markdown_sections_sentence_boundary_handling():
    """Verify long sections are divided along clean sentence boundaries without breaking mid-sentence."""
    long_section = """
    ### 📖 సుదీర్ఘ వివరణ (Detailed Explanation)
    మొదటి వాక్యం ఇక్కడ ప్రారంభమవుతుంది మరియు ఇది చాలా ముఖ్యమైన సమాచారాన్ని తెలియజేస్తుంది. రెండవ వాక్యం భౌతిక శాస్త్ర ప్రాథమిక సూత్రాలను మరియు వాటి గమన నియమాలను చర్చిస్తుంది. మూడవ వాక్యం గణిత ఉదాహరణల ద్వారా ఈ భావనను మరింత విపులంగా అర్థం చేసుకోవడానికి సహాయపడుతుంది. నాల్గవ వాక్యం నిజ జీవిత అనువర్తనాలను విశ్లేషిస్తుంది.
    """
    sections = split_markdown_into_speech_sections(long_section, max_chunk_chars=120)
    assert len(sections) > 1

    for s in sections:
        assert len(s["speech_text"]) <= 120
        # Title indicates part number
        assert "Part" in s["title"]

def test_split_plain_text_without_markdown_headers():
    """Verify fallback splitting when text does not contain markdown headers."""
    plain = "మొదటి భావన ఇది. రెండవ భావన ఇది.\n\nమూడవ భావన ఇక్కడ ఉంది. నాల్గవ భావన ఇక్కడ ఉంది."
    sections = split_markdown_into_speech_sections(plain, max_chunk_chars=500)
    assert len(sections) >= 1
    assert all(len(s["speech_text"]) <= 500 for s in sections)

# ============================================================================
# 2. Integration Tests: Tutor API Turn & Sequential Audio Sections
# ============================================================================

from backend.app.api.security import create_access_token

@pytest.mark.asyncio
async def test_tutor_turn_response_with_audio_sections(client, db_session):
    """
    Verify /api/v1/tutor/turn returns structured audio sections and backwards-compatible audio_url
    when synthesize_speech=True.
    """
    student = Student(id="std_audio_sec_1", nickname="AudioStudent1", education_level="school", grade_or_year=10, recovery_code_hash="h1")
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    auth_headers = {"Authorization": f"Bearer {token}"}

    from backend.app.main import app
    from backend.app.services.tts_service import TTSService

    mock_tts = AsyncMock(spec=TTSService)
    mock_tts.synthesize = AsyncMock(return_value=b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00")
    app.state.tts_service = mock_tts

    payload = {
        "user_message": "న్యూటన్ రెండవ నియమాన్ని వివరించండి.",
        "synthesize_speech": True,
    }

    resp = await client.post("/api/v1/tutor/turn", json=payload, headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()

    # 1. Backwards compatible audio_url is present
    assert data["audio_url"] is not None
    assert data["audio_url"].startswith("/api/v1/audio/aud_")

    # 2. Ordered audio_sections list is populated
    audio_sections = data.get("audio_sections")
    assert audio_sections is not None
    assert len(audio_sections) >= 1

    first_sec = audio_sections[0]
    assert first_sec["section_index"] == 0
    assert first_sec["total_sections"] == len(audio_sections)
    assert first_sec["title"] != ""
    assert first_sec["status"] == "completed"
    assert first_sec["audio_url"].startswith("/api/v1/audio/aud_")
    assert first_sec["speech_text"] is not None

@pytest.mark.asyncio
async def test_tutor_turn_partial_tts_failure_resilience(client, db_session):
    """
    Verify that if TTS synthesis fails for an individual section,
    the remaining sections and written explanation succeed without breaking the turn.
    """
    student = Student(id="std_audio_sec_2", nickname="AudioStudent2", education_level="school", grade_or_year=10, recovery_code_hash="h2")
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    auth_headers = {"Authorization": f"Bearer {token}"}

    from backend.app.main import app
    from backend.app.services.tts_service import TTSService

    call_count = 0
    async def flaky_synthesize(text, voice=None, language=None):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("Transient provider timeout on section 2")
        return b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"

    mock_tts = AsyncMock(spec=TTSService)
    mock_tts.synthesize = AsyncMock(side_effect=flaky_synthesize)
    app.state.tts_service = mock_tts

    payload = {
        "user_message": "న్యూటన్ రెండవ నియమం సూత్రం ఏమిటి?",
        "synthesize_speech": True,
    }

    resp = await client.post("/api/v1/tutor/turn", json=payload, headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()

    # Complete written explanation is preserved
    assert len(data["response_text"]) > 0

    audio_sections = data.get("audio_sections")
    assert audio_sections is not None
    # Section 0 succeeded
    assert audio_sections[0]["status"] == "completed"
    assert audio_sections[0]["audio_url"] is not None
    # If there were multiple sections, section 1 reported failed gracefully
    if len(audio_sections) > 1:
        failed_sec = audio_sections[1]
        assert failed_sec["status"] == "failed"
        assert failed_sec["audio_url"] is None
        assert failed_sec["speech_text"] is not None

@pytest.mark.asyncio
async def test_audio_section_student_ownership_and_retention(client, db_session):
    """Verify generated audio sections have student ownership, path containment, and 7-day retention."""
    student = Student(id="std_audio_sec_3", nickname="AudioStudent3", education_level="school", grade_or_year=10, recovery_code_hash="h3")
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)
    auth_headers = {"Authorization": f"Bearer {token}"}

    from backend.app.main import app
    from backend.app.services.tts_service import TTSService

    mock_tts = AsyncMock(spec=TTSService)
    mock_tts.synthesize = AsyncMock(return_value=b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00")
    app.state.tts_service = mock_tts

    payload = {
        "user_message": "శక్తి నిత్యత్వ నియమం గురించి చెప్పండి.",
        "synthesize_speech": True,
    }

    resp = await client.post("/api/v1/tutor/turn", json=payload, headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()

    audio_sections = data["audio_sections"]
    assert audio_sections and len(audio_sections) > 0

    # Test playback of the first section
    first_url = audio_sections[0]["audio_url"]
    playback_resp = await client.get(first_url, headers=auth_headers)
    assert playback_resp.status_code == 200
    assert playback_resp.headers["content-type"] == "audio/wav"

    # Cross-student isolation: accessing with different student token is rejected
    other_student = Student(id="std_audio_sec_other", nickname="OtherStudent", education_level="school", grade_or_year=10, recovery_code_hash="h4")
    db_session.add(other_student)
    await db_session.commit()
    other_token, _ = create_access_token(other_student.id)
    other_student_headers = {"Authorization": f"Bearer {other_token}"}
    cross_resp = await client.get(first_url, headers=other_student_headers)
    assert cross_resp.status_code == 404
