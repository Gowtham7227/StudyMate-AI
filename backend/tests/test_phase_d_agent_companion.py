"""
Phase D Regression Tests — Agent-First Companion, Proactive Brief,
Conversation Continuity, Multimodal Image Validation, and Security Isolation.
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.agents.state import format_recent_conversation_context
from backend.app.agents.teacher import TeachingAgent
from backend.app.db.models.conversation import ConversationTurn
from backend.app.db.models.learner_memory import StudentMisconception
from backend.app.db.models.quiz import Quiz, QuizQuestion
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.services.llm_service import LLMResponse, TokenUsage


# Minimal valid 1x1 PNG binary (89 50 4E 47 0D 0A 1A 0A ...)
_VALID_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00"
    b"\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)
_VALID_PNG_B64 = base64.b64encode(_VALID_PNG_BYTES).decode("ascii")


@pytest.mark.asyncio
async def test_companion_brief_requires_authentication(client):
    res = await client.get("/api/v1/tutor/companion-brief")
    assert res.status_code == 401


@pytest.mark.asyncio
async def test_proactive_companion_brief_new_student_telugu_and_english(client, db_session: AsyncSession):
    await seed_curriculum(db_session)

    # Register Telugu student
    reg_te = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "Kiran",
            "education_level": "school",
            "grade_or_year": 10,
            "preferred_language": "te-IN",
        },
    )
    assert reg_te.status_code == 201
    tok_te = reg_te.json()["access_token"]

    res_te = await client.get(
        "/api/v1/tutor/companion-brief",
        headers={"Authorization": f"Bearer {tok_te}"},
    )
    assert res_te.status_code == 200
    d_te = res_te.json()
    assert d_te["student_nickname"] == "Kiran"
    assert d_te["proactive_action"]["action_type"] == "diagnostic_start"
    assert d_te["proactive_action"]["recommended_difficulty"] == "easy"
    assert "నమస్కారం Kiran" in d_te["greeting"]
    assert d_te["knowledge_totals"]["topics_started"] == 0
    assert len(d_te["suggested_prompts"]) >= 2

    # Register English student
    reg_en = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "Maya",
            "education_level": "school",
            "grade_or_year": 10,
            "preferred_language": "en-IN",
        },
    )
    assert reg_en.status_code == 201
    tok_en = reg_en.json()["access_token"]

    res_en = await client.get(
        "/api/v1/tutor/companion-brief",
        headers={"Authorization": f"Bearer {tok_en}"},
    )
    assert res_en.status_code == 200
    d_en = res_en.json()
    assert "Hello Maya" in d_en["greeting"]


@pytest.mark.asyncio
async def test_proactive_brief_detects_unfinished_quiz_and_isolates_students(
    client, db_session: AsyncSession
):
    await seed_curriculum(db_session)

    # Student A has an active unfinished quiz + active misconception
    reg_a = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "StudentA",
            "education_level": "school",
            "grade_or_year": 10,
            "preferred_language": "en-IN",
        },
    )
    id_a = reg_a.json()["student_id"]
    tok_a = reg_a.json()["access_token"]

    # Student B has zero history
    reg_b = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "StudentB",
            "education_level": "school",
            "grade_or_year": 10,
            "preferred_language": "en-IN",
        },
    )
    tok_b = reg_b.json()["access_token"]

    now = datetime.now(timezone.utc)
    qz = Quiz(
        id="qz_open_a1",
        student_id=id_a,
        topic_id="top_math_10_quad",
        difficulty="easy",
        status="in_progress",
        created_at=now - timedelta(minutes=10),
    )
    qq = QuizQuestion(
        id="qq_open_a1",
        quiz_id="qz_open_a1",
        student_id=id_a,
        question_text="Find the discriminant of $x^2 + 4x + 4 = 0$.",
        expected_answer="0",
        hint="Use b^2 - 4ac.",
        difficulty="easy",
    )
    misc = StudentMisconception(
        id="misc_d_a1",
        student_id=id_a,
        topic_id="top_math_10_quad",
        concept_key="discriminant_sign",
        title="Sign confusion in discriminant",
        description="Mixed minus sign in b^2 - 4ac.",
        occurrence_count=2,
        status="active",
    )
    db_session.add_all([qz, qq, misc])
    await db_session.commit()

    # Brief for Student A sees unfinished quiz
    res_a = await client.get(
        "/api/v1/tutor/companion-brief",
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert res_a.status_code == 200
    data_a = res_a.json()
    assert data_a["proactive_action"]["action_type"] == "resume_quiz"
    assert data_a["pending_activity"]["quiz_id"] == "qz_open_a1"
    assert "discriminant" in data_a["pending_activity"]["question_preview"]

    # Brief for Student B is strictly isolated (never sees Student A's quiz or misconception)
    res_b = await client.get(
        "/api/v1/tutor/companion-brief",
        headers={"Authorization": f"Bearer {tok_b}"},
    )
    assert res_b.status_code == 200
    data_b = res_b.json()
    assert data_b["pending_activity"] is None
    assert data_b["proactive_action"]["action_type"] == "diagnostic_start"


@pytest.mark.asyncio
async def test_conversation_memory_bounded_prompt_continuity():
    state = {
        "conversation_history": [
            {"role": "user", "content": "Old turn 1 " + ("x" * 250)},
            {"role": "assistant", "content": "Old reply 1"},
            {"role": "user", "content": "What is discriminant?"},
            {"role": "assistant", "content": "Discriminant D equals b^2 - 4ac."},
            {"role": "user", "content": "Why does D > 0 give 2 real roots?"},
            {"role": "assistant", "content": "Because sqrt(D) adds and subtracts cleanly."},
        ]
    }
    snippet = format_recent_conversation_context(state, max_turns=2, max_chars_per_msg=100)
    assert "Recent Conversation Continuity:" in snippet
    # Older turn 1 was trimmed out (only last 2 turns = 4 messages included)
    assert "Old turn 1" not in snippet
    assert "Discriminant D equals b^2 - 4ac." in snippet
    assert "Because sqrt(D) adds and subtracts cleanly." in snippet


@pytest.mark.asyncio
async def test_multimodal_image_validation_and_teaching_handoff(client, db_session: AsyncSession):
    await seed_curriculum(db_session)
    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "PhotoStudent",
            "education_level": "school",
            "grade_or_year": 10,
            "preferred_language": "en-IN",
        },
    )
    token = reg.json()["access_token"]
    csrf = reg.json()["csrf_token"]
    headers = {"Authorization": f"Bearer {token}", "X-CSRF-Token": csrf}

    # 1. Invalid MIME rejected with 422
    bad_mime = await client.post(
        "/api/v1/tutor/turn",
        json={
            "user_message": "Explain this diagram",
            "image_base64": _VALID_PNG_B64,
            "image_mime_type": "image/svg+xml",
        },
        headers=headers,
    )
    assert bad_mime.status_code == 422

    # 2. Magic-byte mismatch (declares jpeg, sends PNG bytes) rejected with 422
    bad_magic = await client.post(
        "/api/v1/tutor/turn",
        json={
            "user_message": "Explain this diagram",
            "image_base64": _VALID_PNG_B64,
            "image_mime_type": "image/jpeg",
        },
        headers=headers,
    )
    assert bad_magic.status_code == 422

    # 3. Valid PNG flows to multimodal-capable LLM adapter and returns companion_context
    mock_mm = MagicMock()
    mock_mm.supports_multimodal = True
    mock_mm.supports_model_routing = False
    mock_mm.generate = AsyncMock(
        return_value=LLMResponse(
            content="From your textbook photo, $$x^2 - 5x + 6 = 0$$ factors into $$(x-2)(x-3)=0$$.",
            model="gemini-3.5-flash",
            usage=TokenUsage(prompt_tokens=110, candidate_tokens=50, total_tokens=160),
            latency_ms=30.0,
        )
    )
    orig_llm = getattr(client._transport.app.state, "llm_service", None)
    client._transport.app.state.llm_service = mock_mm
    try:
        res = await client.post(
            "/api/v1/tutor/turn",
            json={
                "user_message": "Explain this Quadratic Equations photo",
                "image_base64": _VALID_PNG_B64,
                "image_mime_type": "image/png",
            },
            headers=headers,
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["active_topic_id"] == "top_math_10_quad"
        assert data["companion_context"]["ui_mode"] == "explanation"
        assert data["companion_context"]["has_image_attachment"] is True
        assert len(data["companion_context"]["suggested_actions"]) >= 1

        # Verify image bytes & mime were passed cleanly into LLM generate()
        call_kwargs = mock_mm.generate.call_args.kwargs
        assert call_kwargs["image_bytes"] == _VALID_PNG_BYTES
        assert call_kwargs["image_mime_type"] == "image/png"
        assert "textbook/notebook photo" in call_kwargs["prompt"].lower()

        # Verify raw base64 is NOT stored in ConversationTurn history
        turn_row = (
            await db_session.execute(
                select(ConversationTurn).where(ConversationTurn.id == data["turn_id"])
            )
        ).scalar_one()
        assert _VALID_PNG_B64 not in turn_row.user_input
    finally:
        client._transport.app.state.llm_service = orig_llm


@pytest.mark.asyncio
async def test_teaching_agent_includes_bounded_history_context():
    mock_llm = MagicMock()
    mock_llm.supports_multimodal = False
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content="Building on the discriminant $$D = b^2 - 4ac$$ we covered earlier...",
            model="gemini-3.5-flash",
            usage=TokenUsage(prompt_tokens=90, candidate_tokens=30, total_tokens=120),
            latency_ms=15.0,
        )
    )
    agent = TeachingAgent(llm_service=mock_llm)
    state = {
        "student_id": "std_hist_1",
        "student_context": {"education_level": "school", "grade_or_year": 10, "preferred_language": "en-IN"},
        "active_topic_name": "Quadratic Equations",
        "verified_formulas_json": '["D = b^2 - 4ac"]',
        "user_message": "Can you give an example?",
        "conversation_history": [
            {"role": "user", "content": "What is discriminant?"},
            {"role": "assistant", "content": "D = b^2 - 4ac determines root nature."},
        ],
        "hop_count": 0,
        "llm_call_count": 0,
        "max_llm_budget": 1,
        "llm_usage_events": [],
        "agent_execution_history": [],
    }
    out = await agent.execute(state)
    assert out["llm_call_count"] == 1
    sent_prompt = mock_llm.generate.call_args.kwargs["prompt"]
    assert "Recent Conversation Continuity:" in sent_prompt
    assert "What is discriminant?" in sent_prompt
