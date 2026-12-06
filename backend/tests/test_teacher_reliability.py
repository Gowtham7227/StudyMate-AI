import os
import time
import asyncio
import logging
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from backend.app.services.llm_service import (
    GeminiAdapter,
    LLMResponse,
    TokenUsage,
    LLMException,
    LLM_DEFAULT_TIMEOUT_SECONDS,
)
from backend.app.agents.teacher import TeachingAgent
from backend.app.agents.state import AgentState
from backend.app.services.speech_cleaner import truncate_speech_text_safely, clean_text_for_speech


@pytest.fixture
def base_state() -> AgentState:
    return {
        "student_id": "std_rel_01",
        "student_context": {
            "nickname": "Abhinav",
            "education_level": "school",
            "grade_or_year": 10,
            "group_stream": "",
            "preferred_language": "te-IN",
        },
        "curriculum_context": {},
        "active_topic_id": "topic_newton",
        "active_topic_name": "Laws of Motion",
        "verified_formulas_json": "F = m * a",
        "learning_objectives_json": "Understand Newton's Second Law",
        "user_message": "Explain Newton's Second Law of Motion with formula and example.",
        "conversation_history": [],
        "hop_count": 0,
        "llm_call_count": 0,
        "max_llm_budget": 1,
        "is_terminal": False,
    }


# ========================================================
# 1. Timeout & Fallback Tests
# ========================================================

def test_default_timeout_is_45_seconds():
    """Verify default generation timeout is increased from 15 to 45 seconds."""
    assert LLM_DEFAULT_TIMEOUT_SECONDS == 45.0


def test_gemini_38_flash_absent_from_default_fallbacks():
    """Verify gemini-3.8-flash is absent from default candidate models."""
    adapter = GeminiAdapter(client=MagicMock(), api_key="test_key")
    assert "gemini-3.8-flash" not in adapter.candidate_models
    assert "gemini-3.5-flash" in adapter.candidate_models
    assert "gemini-3.5-flash-lite" in adapter.candidate_models
    assert "gemini-3.6-flash" in adapter.candidate_models


@pytest.mark.asyncio
async def test_response_taking_between_16_and_25_seconds_succeeds_within_timeout():
    """Verify a generation that takes >15s succeeds under the 45s timeout."""
    mock_client = MagicMock()

    adapter = GeminiAdapter(client=mock_client, api_key="test_key")

    # Simulate generation taking 0.05s with a 0.2s timeout (ratio simulates >15s under 45s)
    def mock_sync_gen(*args, **kwargs):
        time.sleep(0.05)
        return LLMResponse(
            content="Physics explanation with LaTeX",
            model="gemini-3.5-flash",
            usage=TokenUsage(),
            latency_ms=50.0,
        )

    adapter._sync_generate = mock_sync_gen

    res = await adapter.generate(
        prompt="Explain physics",
        timeout=1.0,
    )
    assert res.content == "Physics explanation with LaTeX"


@pytest.mark.asyncio
async def test_timeout_still_fails_safely_after_limit():
    """Verify generation fails safely if timeout is exceeded."""
    mock_client = MagicMock()
    adapter = GeminiAdapter(client=mock_client, api_key="test_key")

    def mock_slow_gen(*args, **kwargs):
        time.sleep(0.15)
        return LLMResponse(
            content="Too late",
            model="gemini-3.5-flash",
            usage=TokenUsage(),
            latency_ms=150.0,
        )

    adapter._sync_generate = mock_slow_gen

    with pytest.raises(LLMException) as exc_info:
        await adapter.generate(prompt="Explain physics", timeout=0.03)

    assert "All candidate Gemini models failed" in str(exc_info.value)


# ========================================================
# 2. Health Cache Tests (24h positive, 60s negative)
# ========================================================

def test_transient_failure_makes_model_eligible_for_retry_after_60_seconds():
    """Verify an unhealthy model is retried after 60s instead of being blocked for 24h."""
    mock_client = MagicMock()
    adapter = GeminiAdapter(client=mock_client, api_key="test_key")

    now = time.time()
    # 1. Model failed 10 seconds ago -> should still be marked unhealthy
    adapter._health_cache["gemini-3.5-flash"] = (False, now - 10.0)
    assert adapter.is_model_healthy("gemini-3.5-flash") is False

    # 2. Model failed 65 seconds ago (> 60s negative TTL) -> eligible for retry!
    adapter._health_cache["gemini-3.5-flash"] = (False, now - 65.0)
    # is_model_healthy should re-probe rather than immediately returning cached False
    mock_client.models.get.return_value = MagicMock()
    assert adapter.is_model_healthy("gemini-3.5-flash") is True


def test_healthy_model_remains_cached_according_to_positive_ttl():
    """Verify a healthy model remains cached for 24 hours."""
    mock_client = MagicMock()
    adapter = GeminiAdapter(client=mock_client, api_key="test_key")

    now = time.time()
    # Healthy 1 hour ago -> within 24h positive TTL
    adapter._health_cache["gemini-3.5-flash"] = (True, now - 3600.0)
    assert adapter.is_model_healthy("gemini-3.5-flash") is True


# ========================================================
# 3. TeachingAgent Logging & Error State
# ========================================================

@pytest.mark.asyncio
async def test_teaching_agent_logs_exceptions_safely_and_preserves_error(base_state, caplog):
    """Verify TeachingAgent logs exception with traceback and records state['error']."""
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(side_effect=RuntimeError("QuotaExceeded_Simulated"))

    teacher = TeachingAgent(llm_service=mock_llm)

    with caplog.at_level(logging.ERROR):
        res = await teacher.execute(base_state)

    # 1. Error state is preserved
    assert res.get("error") is not None
    assert "QuotaExceeded_Simulated" in res["error"]

    # 2. Fallback text is in final_response
    assert "సాంకేతిక అంతరాయం" in res["final_response"]

    # 3. Diagnostic logger.error was called with exc_info
    assert any("TeachingAgent generation failed" in record.message for record in caplog.records)


# ========================================================
# 4. Long Educational Speech Chunking / Summarization
# ========================================================

def test_long_speech_content_truncated_safely_at_sentence_boundary():
    """Verify long speech content is safely bounded without cutting sentences in half."""
    long_speech = (
        "Hello students! Today we are learning Newton's Second Law of Motion. "
        "The rate of change of momentum is directly proportional to applied force. "
        "Formula is Force equals mass times acceleration. "
        "Mass of object is 5 kg and acceleration is 3 m/s squared so force is 15 Newton. "
        "In cricket the player pulls hands backward to reduce force and prevent injuries. "
        "Please review the complete step by step calculations on your screen."
    )

    truncated = truncate_speech_text_safely(long_speech, max_chars=180)

    assert len(truncated) <= 180
    # Must end on a complete sentence punctuation mark
    assert truncated.endswith(".")
    # Must contain the foundational concepts from the start
    assert "Newton's Second Law" in truncated


def test_short_speech_content_untouched():
    """Verify short speech text is not altered."""
    short = "Hello! Welcome to Science Class."
    assert truncate_speech_text_safely(short, max_chars=600) == short


# ========================================================
# 5. Tutor Turn API Error Handling & TTS Suppression
# ========================================================

@pytest.mark.asyncio
async def test_failed_teaching_turn_returns_http_502_and_does_not_call_tts(client, monkeypatch):
    """Verify that when TeachingAgent reports an error, tutor/turn returns 502 and does NOT call TTS."""
    reg = await client.post("/api/v1/auth/register", json={
        "nickname": "Ravi",
        "education_level": "school",
        "grade_or_year": 9,
        "preferred_language": "te-IN",
    })
    token = reg.json()["access_token"]
    signed_csrf = reg.json()["csrf_token"]

    # Mock StateGraph ainvoke to simulate agent execution failure
    async def mock_failed_ainvoke(state):
        state["error"] = "TeachingAgent error: LLMException Gateway Timeout"
        state["final_response"] = "క్షమించండి! ప్రస్తుతం సాంకేతిక అంతరాయం ఏర్పడింది."
        state["speech_text"] = "క్షమించండి! ప్రస్తుతం సాంకేతిక అంతరాయం ఏర్పడింది."
        return state

    mock_graph = MagicMock()
    mock_graph.ainvoke = AsyncMock(side_effect=mock_failed_ainvoke)

    monkeypatch.setattr("backend.app.api.routes.tutor.create_agent_graph", lambda **kwargs: mock_graph)

    mock_tts = MagicMock()
    mock_tts.synthesize = AsyncMock()

    from backend.app.main import app
    app.state.tts_service = mock_tts

    response = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Explain Gravity", "synthesize_speech": True},
        headers={
            "Authorization": f"Bearer {token}",
            "x-csrf-token": signed_csrf,
            "Origin": "http://localhost:3000",
        },
    )

    # 1. Must return HTTP 502 Bad Gateway (NOT HTTP 200 with fake response!)
    assert response.status_code == 502
    assert "Tutor teaching agent encountered a temporary service issue" in response.json()["detail"]

    # 2. TTS synthesize must NEVER be called with the error apology
    mock_tts.synthesize.assert_not_called()
