"""
Phase A — Privacy-Safe LLM Token Usage & Cost Observability Regression Tests.

Covers:
1. Usage capture across all five LLM-calling agents (Teaching, Quiz, Evaluation,
   StudyPlanner, StudentMentor) and zero-call agents (MasterOrchestrator, PerformanceAnalyst).
2. Multiple invocations by the same agent within a single turn (copy-on-write isolation).
3. Multi-agent graph aggregation (`EVALUATION_REMEDIATION_AND_QUIZ`: Evaluation + Teacher + Quiz).
4. Primary model vs. fallback model attribution in both `generate()` and `stream_generate()`.
5. Streamed usage aggregation without double counting.
6. Interrupted streams (`LLMStreamError` & `asyncio.CancelledError`) recording partial/unavailable
   usage honestly without fabricating totals.
7. Missing or partial provider `usage_metadata` represented explicitly (`None` / `unavailable`).
8. Configured per-1M-token input/output cost estimation, unknown model returning `None` cost,
   and resilience to malformed pricing config.
9. HTTP `/api/v1/tutor/turn` persistence to `ConversationTurn.token_usage_json` and telemetry.
10. WebSocket `_execute_cognitive_turn_scoped` streaming + batch persistence and barge-in telemetry.
11. Strict privacy & redaction preservation (prompts/answers/PII/secrets/pricing rates absent).
"""

from __future__ import annotations

import asyncio
import datetime
import json
import types as py_types
import uuid
from typing import Any, Dict, Optional
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from starlette.websockets import WebSocketState

from backend.app.agents.evaluation import EvaluationAgent, EvaluationResultSchema
from backend.app.agents.graph import create_agent_graph
from backend.app.agents.mentor import StudentMentor
from backend.app.agents.orchestrator import MasterOrchestrator
from backend.app.agents.performance import PerformanceAnalyst
from backend.app.agents.planner import StudyPlanner
from backend.app.agents.quiz import QuizAgent, QuizQuestionSchema
from backend.app.agents.state import WorkflowType
from backend.app.agents.teacher import TeachingAgent
from backend.app.api.routes import voice as voice_route
from backend.app.api.security import create_access_token, get_db, hash_secret
from backend.app.db.models import Base
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.curriculum import CurriculumSource, Subject, Topic
from backend.app.db.models.quiz import Quiz, QuizQuestion
from backend.app.db.models.student import Student
from backend.app.main import app
from backend.app.services.llm_service import (
    GeminiAdapter,
    LLMResponse,
    MockStreamingLLMAdapter,
    TokenUsage,
)
from backend.app.services.observability import (
    LocalOperationalTelemetrySink,
    correlation_scope,
)
from backend.app.services.streaming_sentence_accumulator import (
    QueueTutorStreamSink,
    TeachingSentenceReadyEvent,
    TeachingStreamDeltaEvent,
)
from backend.app.services.token_observability import (
    USAGE_SCHEMA_VERSION,
    ModelPricing,
    estimate_call_cost_usd,
    load_model_pricing_from_env,
    summarize_llm_usage,
)
from backend.app.services.tts_service import MockStreamingTTSAdapter


def _base_state(**overrides: Any) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "student_id": "std_obs_01",
        "correlation_id": "corr_obs_123456",
        "student_context": {
            "nickname": "Asha",
            "education_level": "school",
            "grade_or_year": 10,
            "group_stream": None,
            "preferred_language": "en-IN",
        },
        "active_topic_id": "top_obs_01",
        "active_topic_name": "Laws of Motion",
        "verified_formulas_json": "F = m * a",
        "learning_objectives_json": '["Newton second law"]',
        "user_message": "Explain Newton's second law",
        "conversation_history": [],
        "hop_count": 0,
        "loop_count": 0,
        "maximum_loop_count": 3,
        "llm_call_count": 0,
        "max_llm_budget": 3,
        "llm_usage_events": [],
        "token_usage_summary": None,
        "is_terminal": False,
        "agent_execution_history": [],
    }
    state.update(overrides)
    return state


def _make_fake_ws() -> MagicMock:
    ws = MagicMock()
    ws.client_state = WebSocketState.CONNECTED
    ws.sent_texts = []
    ws.sent_events = []
    ws.sent_frames = []

    async def _send_text(msg: str) -> None:
        ws.sent_texts.append(msg)
        ws.sent_events.append(json.loads(msg))

    async def _send_bytes(data: bytes) -> None:
        ws.sent_frames.append(data)

    ws.send_text = AsyncMock(side_effect=_send_text)
    ws.send_bytes = AsyncMock(side_effect=_send_bytes)
    ws.close = AsyncMock()
    return ws


# ============================================================================
# 1. Per-Agent Usage Capture & Deterministic Agents
# ============================================================================


@pytest.mark.asyncio
async def test_all_five_llm_agents_capture_usage_and_deterministic_agents_zero():
    orch_res = await MasterOrchestrator().execute(_base_state(user_message="Explain F=ma"))
    assert orch_res["llm_usage_events"] == []

    perf_res = await PerformanceAnalyst().execute(
        _base_state(evaluation_result={"is_correct": True, "score": 1.0})
    )
    assert perf_res["llm_usage_events"] == []

    agent_specs = [
        (
            TeachingAgent,
            "teaching_agent",
            LLMResponse(
                content="Force equals mass times acceleration: $$F = m \\cdot a$$.",
                model="gemini-3.5-flash",
                usage=TokenUsage(prompt_tokens=120, candidate_tokens=60, total_tokens=180),
                latency_ms=42.5,
            ),
            {},
        ),
        (
            QuizAgent,
            "quiz_agent",
            LLMResponse(
                content='{"question_text": "What is $F$?", "expected_answer": "m*a", "hint": "2nd law", "difficulty": "medium"}',
                model="gemini-3.5-flash-lite",
                usage=TokenUsage(prompt_tokens=90, candidate_tokens=45, total_tokens=135),
                latency_ms=25.0,
                parsed_json=QuizQuestionSchema(
                    question_text="What is $F$?",
                    expected_answer="m*a",
                    hint="2nd law",
                    difficulty="medium",
                ),
            ),
            {},
        ),
        (
            EvaluationAgent,
            "evaluation_agent",
            LLMResponse(
                content='{"is_correct": true, "score": 1.0, "feedback": "Correct!"}',
                model="gemini-3.5-flash",
                usage=TokenUsage(prompt_tokens=110, candidate_tokens=30, total_tokens=140),
                latency_ms=31.0,
                parsed_json=EvaluationResultSchema(is_correct=True, score=1.0, feedback="Correct!"),
            ),
            {
                "quiz_question": {
                    "question_text": "State Newton's second law of motion in words.",
                    "expected_answer": "Force equals mass times acceleration",
                },
                "student_answer": "Force equals mass multiplied by acceleration",
            },
        ),
        (
            StudyPlanner,
            "study_planner",
            LLMResponse(
                content="Block 1 (45m): Physics",
                model="gemini-3.5-flash",
                usage=TokenUsage(prompt_tokens=80, candidate_tokens=50, total_tokens=130),
                latency_ms=28.0,
            ),
            {"user_message": "Create my study plan"},
        ),
        (
            StudentMentor,
            "student_mentor",
            LLMResponse(
                content="Stay consistent with 45-minute focused study blocks!",
                model="gemini-3.5-flash-lite",
                usage=TokenUsage(prompt_tokens=70, candidate_tokens=35, total_tokens=105),
                latency_ms=19.5,
            ),
            {"workflow": WorkflowType.STUDENT_MENTORSHIP.value},
        ),
    ]

    for agent_cls, expected_name, response_obj, extra_state in agent_specs:
        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(return_value=response_obj)
        agent = agent_cls(llm_service=mock_llm)
        state = _base_state(**extra_state)
        out = await agent.execute(state)

        summary = summarize_llm_usage(out)
        assert summary["version"] == USAGE_SCHEMA_VERSION
        assert summary["llm_calls"] == 1
        assert summary["totals"]["input_tokens"] == response_obj.usage.prompt_tokens
        assert summary["totals"]["output_tokens"] == response_obj.usage.candidate_tokens
        assert summary["totals"]["total_tokens"] == response_obj.usage.total_tokens
        assert summary["totals"]["availability"] == "complete"
        assert expected_name in summary["by_agent"]
        assert summary["by_agent"][expected_name]["calls"] == 1
        assert response_obj.model in summary["by_model"]
        assert summary["by_model"][response_obj.model]["calls"] == 1


# ============================================================================
# 2 & 3. Same-Agent Multiple Calls & Multi-Agent Graph Accumulation
# ============================================================================


@pytest.mark.asyncio
async def test_multiple_calls_same_agent_and_copy_on_write_isolation():
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        side_effect=[
            LLMResponse(
                content="First lesson.",
                model="gemini-3.5-flash",
                usage=TokenUsage(prompt_tokens=100, candidate_tokens=40, total_tokens=140),
                latency_ms=20.0,
            ),
            LLMResponse(
                content="Second lesson.",
                model="gemini-3.5-flash-lite",
                usage=TokenUsage(prompt_tokens=150, candidate_tokens=60, total_tokens=210),
                latency_ms=15.0,
            ),
        ]
    )

    teacher = TeachingAgent(llm_service=mock_llm)
    seed_events = []
    state1 = _base_state(llm_usage_events=seed_events, max_llm_budget=5)
    after1 = await teacher.execute(state1)
    assert seed_events == []  # copy-on-write protects input list reference

    after1["llm_call_count"] = 1
    after2 = await teacher.execute(after1)

    summary = summarize_llm_usage(after2)
    assert summary["llm_calls"] == 2
    assert summary["totals"]["input_tokens"] == 250
    assert summary["totals"]["output_tokens"] == 100
    assert summary["totals"]["total_tokens"] == 350
    assert summary["by_agent"]["teaching_agent"]["calls"] == 2
    assert summary["by_agent"]["teaching_agent"]["total_tokens"] == 350
    assert summary["by_model"]["gemini-3.5-flash"]["calls"] == 1
    assert summary["by_model"]["gemini-3.5-flash-lite"]["calls"] == 1


@pytest.mark.asyncio
async def test_multi_agent_graph_aggregates_all_three_agents_across_workflow():
    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        side_effect=[
            LLMResponse(
                content='{"is_correct": false, "score": 0.2, "misconception": "Inverted formula", "feedback": "Incorrect."}',
                model="gemini-3.5-flash",
                usage=TokenUsage(prompt_tokens=100, candidate_tokens=50, total_tokens=150),
                latency_ms=30.0,
                parsed_json=EvaluationResultSchema(
                    is_correct=False,
                    score=0.2,
                    misconception="Inverted formula",
                    feedback="Incorrect.",
                ),
            ),
            LLMResponse(
                content="Use $$F = m \\cdot a$$ rather than dividing.",
                model="gemini-3.5-flash",
                usage=TokenUsage(prompt_tokens=200, candidate_tokens=120, total_tokens=320),
                latency_ms=55.0,
            ),
            LLMResponse(
                content='{"question_text": "Find $F$ when $m=2, a=3$.", "expected_answer": "6 N", "hint": "Multiply", "difficulty": "easy"}',
                model="gemini-3.5-flash-lite",
                usage=TokenUsage(prompt_tokens=110, candidate_tokens=40, total_tokens=150),
                latency_ms=22.0,
                parsed_json=QuizQuestionSchema(
                    question_text="Find $F$ when $m=2, a=3$.",
                    expected_answer="6 N",
                    hint="Multiply",
                    difficulty="easy",
                ),
            ),
        ]
    )

    graph = create_agent_graph(llm_service=mock_llm)
    state = _base_state(
        user_message="explain and test: F = m / a",
        quiz_question={"question_text": "Formula for force?", "expected_answer": "F = m * a"},
    )
    out = await graph.ainvoke(state)

    summary = summarize_llm_usage(out)
    assert out["llm_call_count"] == 3
    assert summary["llm_calls"] == 3
    assert summary["totals"]["input_tokens"] == 410
    assert summary["totals"]["output_tokens"] == 210
    assert summary["totals"]["total_tokens"] == 620
    assert set(summary["by_agent"].keys()) == {"evaluation_agent", "teaching_agent", "quiz_agent"}
    assert summary["by_model"]["gemini-3.5-flash"]["calls"] == 2
    assert summary["by_model"]["gemini-3.5-flash"]["total_tokens"] == 470
    assert summary["by_model"]["gemini-3.5-flash-lite"]["calls"] == 1
    assert summary["by_model"]["gemini-3.5-flash-lite"]["total_tokens"] == 150


# ============================================================================
# 4, 5, 6 & 7. Fallback Model Attribution, Streaming, Interrupts & Missing Usage
# ============================================================================


@pytest.mark.asyncio
async def test_fallback_model_attribution_batch_and_stream_without_double_count():
    # Batch fallback: primary fails -> fallback succeeds
    def _sync_gen_content(*, model, contents, config=None):
        if model == "gemini-primary":
            raise RuntimeError("Primary 503")
        return py_types.SimpleNamespace(
            text="Fallback explanation.",
            usage_metadata=py_types.SimpleNamespace(
                prompt_token_count=45,
                candidates_token_count=15,
                total_token_count=60,
            ),
        )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = _sync_gen_content
    adapter = GeminiAdapter(
        api_key="dummy",
        primary_model="gemini-primary",
        fallback_models=["gemini-backup-lite"],
        client=mock_client,
    )

    teacher = TeachingAgent(llm_service=adapter)
    batch_out = await teacher.execute(_base_state(max_llm_budget=1))
    batch_summary = summarize_llm_usage(batch_out)
    assert batch_summary["llm_calls"] == 1
    assert "gemini-backup-lite" in batch_summary["by_model"]
    assert "gemini-primary" not in batch_summary["by_model"]
    assert batch_summary["totals"]["input_tokens"] == 45
    assert batch_summary["totals"]["output_tokens"] == 15

    # Stream fallback via async client: primary fails pre-delta -> fallback streams 2 chunks cleanly
    class _FakeAsyncModels:
        async def generate_content_stream(self, *, model, contents, config=None):
            if model == "gemini-stream-primary":
                raise RuntimeError("Pre-delta failure")

            async def _gen():
                yield py_types.SimpleNamespace(
                    text="Stream chunk 1. ",
                    usage_metadata=py_types.SimpleNamespace(
                        prompt_token_count=50,
                        candidates_token_count=5,
                        total_token_count=55,
                    ),
                )
                yield py_types.SimpleNamespace(
                    text="Stream chunk 2.",
                    usage_metadata=py_types.SimpleNamespace(
                        prompt_token_count=50,
                        candidates_token_count=18,
                        total_token_count=68,
                    ),
                )

            return _gen()

    fake_stream_client = py_types.SimpleNamespace(
        aio=py_types.SimpleNamespace(models=_FakeAsyncModels()),
        models=py_types.SimpleNamespace(),
    )
    stream_adapter = GeminiAdapter(
        api_key="dummy",
        primary_model="gemini-stream-primary",
        fallback_models=["gemini-stream-fallback"],
        client=fake_stream_client,
    )
    sink = QueueTutorStreamSink()
    sink_records = []
    sink.on_llm_usage = lambda ev: sink_records.append(ev)  # type: ignore[attr-defined]

    stream_out = await TeachingAgent(llm_service=stream_adapter).execute(
        _base_state(max_llm_budget=1),
        config={"configurable": {"stream_sink": sink}},
    )
    stream_summary = summarize_llm_usage(stream_out)
    assert stream_summary["llm_calls"] == 1
    assert stream_summary["totals"]["input_tokens"] == 50
    assert stream_summary["totals"]["output_tokens"] == 18
    assert stream_summary["totals"]["total_tokens"] == 68
    assert stream_summary["by_agent"]["teaching_agent"]["streamed_calls"] == 1
    assert stream_summary["by_agent"]["teaching_agent"]["interrupted_calls"] == 0
    assert "gemini-stream-fallback" in stream_summary["by_model"]
    assert len(sink_records) == 1
    assert sink_records[0]["call_id"] == stream_out["llm_usage_events"][0]["call_id"]


@pytest.mark.asyncio
async def test_interrupted_stream_and_missing_metadata_never_fabricate_tokens():
    # 1. Provider metadata completely missing in batch response
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = py_types.SimpleNamespace(
        text="No metadata returned.",
        usage_metadata=None,
    )
    adapter_no_meta = GeminiAdapter(api_key="dummy", primary_model="m-no-meta", client=mock_client)
    res_state = await TeachingAgent(llm_service=adapter_no_meta).execute(_base_state())
    s_no_meta = summarize_llm_usage(res_state)
    assert s_no_meta["llm_calls"] == 1
    assert s_no_meta["totals"]["input_tokens"] is None
    assert s_no_meta["totals"]["output_tokens"] is None
    assert s_no_meta["totals"]["total_tokens"] is None
    assert s_no_meta["totals"]["availability"] == "unavailable"
    assert s_no_meta["totals"]["cost_status"] == "unknown"
    assert s_no_meta["totals"]["estimated_cost_usd"] is None

    # 2. Mid-stream error in MockStreamingLLMAdapter (no usage metadata -> unavailable, interrupted=1)
    failing_stream = MockStreamingLLMAdapter(
        chunks=["First partial chunk. ", "Unreached second chunk."],
        fail_after_chunk=1,
        error_code="MOCK_DROP",
    )
    sink = QueueTutorStreamSink()
    err_state = await TeachingAgent(llm_service=failing_stream).execute(
        _base_state(),
        config={"configurable": {"stream_sink": sink}},
    )
    s_err = summarize_llm_usage(err_state)
    assert s_err["llm_calls"] == 1
    assert s_err["by_agent"]["teaching_agent"]["interrupted_calls"] == 1
    assert s_err["totals"]["availability"] == "unavailable"
    assert s_err["totals"]["total_tokens"] is None

    # 3. CancelledError during streaming notifies sink cleanly without inventing totals
    slow_stream = MockStreamingLLMAdapter(
        chunks=["Delta 1 ", "Delta 2 ", "Delta 3"],
        chunk_delay_seconds=0.25,
    )
    first_seen = asyncio.Event()
    captured_on_cancel = []

    class _WatchSink:
        async def on_text_delta(self, event: TeachingStreamDeltaEvent) -> None:
            first_seen.set()

        async def on_sentence_ready(self, event: TeachingSentenceReadyEvent) -> None:
            pass

        def on_llm_usage(self, ev: Dict[str, Any]) -> None:
            captured_on_cancel.append(ev)

    cancel_task = asyncio.create_task(
        TeachingAgent(llm_service=slow_stream).execute(
            _base_state(),
            config={"configurable": {"stream_sink": _WatchSink()}},
        )
    )
    await first_seen.wait()
    cancel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancel_task

    assert len(captured_on_cancel) == 1
    assert captured_on_cancel[0]["interrupted"] is True
    assert captured_on_cancel[0]["streamed"] is True
    assert captured_on_cancel[0]["availability"] == "unavailable"
    assert captured_on_cancel[0]["total_tokens"] is None


# ============================================================================
# 8. Configurable Model Pricing & Cost Estimation
# ============================================================================


def test_configurable_model_pricing_and_unknown_model_behavior(monkeypatch):
    # Unconfigured env -> empty pricing -> unknown cost (None, never 0.0)
    monkeypatch.delenv("LLM_MODEL_PRICING_JSON", raising=False)
    assert load_model_pricing_from_env() == {}
    cost_unknown, status_unknown = estimate_call_cost_usd(
        model="gemini-3.5-flash",
        input_tokens=1000,
        output_tokens=500,
    )
    assert cost_unknown is None
    assert status_unknown == "unknown"

    # Malformed pricing JSON -> fails open safely without crashing
    assert load_model_pricing_from_env("{bad json") == {}
    assert load_model_pricing_from_env('{"m1": {"input_per_1m_usd": -1, "output_per_1m_usd": 2}}') == {}

    # Configured separate input/output pricing per 1M tokens
    pricing_json = json.dumps(
        {
            "custom-flash": {"input_per_1m_usd": 0.15, "output_per_1m_usd": 0.60},
            "custom-lite": {"input_per_1m_usd": 0.05, "output_per_1m_usd": 0.20},
        }
    )
    monkeypatch.setenv("LLM_MODEL_PRICING_JSON", pricing_json)
    pricing_map = load_model_pricing_from_env()
    assert pricing_map["custom-flash"] == ModelPricing(0.15, 0.60)

    # Exact calculation: 500k input * $0.15 + 250k output * $0.60 = $0.075 + $0.15 = $0.225
    est_cost, est_status = estimate_call_cost_usd(
        model="custom-flash",
        input_tokens=500_000,
        output_tokens=250_000,
        pricing_map=pricing_map,
    )
    assert est_status == "estimated"
    assert est_cost == pytest.approx(0.225)

    # Total-only partial usage (no input/output split) -> cannot guess cost -> unknown
    partial_cost, partial_status = estimate_call_cost_usd(
        model="custom-flash",
        input_tokens=None,
        output_tokens=None,
        pricing_map=pricing_map,
    )
    assert partial_cost is None
    assert partial_status == "unknown"

    # Mixed priced + unpriced models in summary -> partial cost status
    summary = summarize_llm_usage(
        [
            {
                "call_id": "c1",
                "agent": "evaluation_agent",
                "model": "custom-lite",
                "input_tokens": 100_000,
                "output_tokens": 50_000,
                "total_tokens": 150_000,
                "availability": "complete",
                "latency_ms": 10.0,
                "streamed": False,
                "interrupted": False,
            },
            {
                "call_id": "c2",
                "agent": "teaching_agent",
                "model": "unpriced-model",
                "input_tokens": 1000,
                "output_tokens": 500,
                "total_tokens": 1500,
                "availability": "complete",
                "latency_ms": 20.0,
                "streamed": False,
                "interrupted": False,
            },
        ],
        pricing_map=pricing_map,
    )
    assert summary["totals"]["cost_label"] == "estimate"
    assert summary["totals"]["cost_status"] == "partial"
    # 100k*0.05/1M + 50k*0.20/1M = 0.005 + 0.01 = 0.015
    assert summary["totals"]["estimated_cost_usd"] == pytest.approx(0.015)


# ============================================================================
# 9, 10 & 11. HTTP Persistence, WebSocket Persistence & Privacy Redaction
# ============================================================================


@pytest.mark.asyncio
async def test_http_tutor_turn_persists_token_usage_json_and_telemetry_safely(tmp_path, monkeypatch):
    db_file = tmp_path / "http_token_obs.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file.as_posix()}",
        poolclass=NullPool,
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    session_factory = async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False, autocommit=False, autoflush=False
    )

    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA journal_mode=WAL;"))
        await conn.execute(text("PRAGMA foreign_keys=ON;"))
        await conn.run_sync(Base.metadata.create_all)

    async with session_factory() as seed_session:
        student = Student(
            id="std_http_obs_1",
            nickname="SecretNicknameKavya",
            education_level="school",
            grade_or_year=10,
            preferred_language="en-IN",
            recovery_code_hash=hash_secret("secret_recovery_code"),
        )
        src = CurriculumSource(
            id="src_http_obs",
            board_or_state="NCERT",
            academic_year="2024-25",
            textbook_title="Physics 10",
            textbook_edition="2024",
            publication_source="NCERT",
            document_ref="REF-10",
        )
        subj = Subject(id="sub_http_obs", name="Science", education_level="school", group_stream=None)
        top = Topic(
            id="top_http_obs",
            source_id=src.id,
            subject_id=subj.id,
            grade_or_year=10,
            chapter_number=1,
            chapter_title="Laws of Motion",
            verified_formulas_json="F = m * a",
            learning_objectives_json='["Second law"]',
        )
        seed_session.add_all([student, src, subj, top])
        await seed_session.commit()

    monkeypatch.setenv(
        "LLM_MODEL_PRICING_JSON",
        json.dumps({"gemini-3.5-flash": {"input_per_1m_usd": 0.2, "output_per_1m_usd": 0.8}}),
    )

    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            content="CONFIDENTIAL_MODEL_EXPLANATION: Force equals mass times acceleration.",
            model="gemini-3.5-flash",
            usage=TokenUsage(prompt_tokens=200, candidate_tokens=100, total_tokens=300),
            latency_ms=44.0,
        )
    )
    tel_sink = LocalOperationalTelemetrySink()

    async def override_get_db():
        async with session_factory() as session:
            yield session

    missing = object()
    orig_overrides = dict(app.dependency_overrides)
    orig_llm = getattr(app.state, "llm_service", missing)
    orig_tel = getattr(app.state, "telemetry_sink", missing)

    app.dependency_overrides[get_db] = override_get_db
    app.state.llm_service = mock_llm
    app.state.telemetry_sink = tel_sink

    token, _ = create_access_token("std_http_obs_1")
    secret_question = "SECRET_STUDENT_QUERY_DO_NOT_LOG Explain F=ma"

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
            resp = await ac.post(
                "/api/v1/tutor/turn",
                json={"user_message": secret_question, "active_topic_id": "top_http_obs"},
                headers={"Authorization": f"Bearer {token}", "X-Correlation-ID": "corr_http_obs_99"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert "CONFIDENTIAL_MODEL_EXPLANATION" in body["response_text"]
            # Student-facing HTTP response must never leak pricing configuration
            assert "input_per_1m_usd" not in json.dumps(body)

        async with session_factory() as verify_session:
            turn_row = (
                await verify_session.execute(
                    select(ConversationTurn).where(ConversationTurn.id == body["turn_id"])
                )
            ).scalar_one()
            assert turn_row.token_usage_json is not None
            usage_doc = json.loads(turn_row.token_usage_json)
            assert usage_doc["version"] == USAGE_SCHEMA_VERSION
            assert usage_doc["correlation_id"] == "corr_http_obs_99"
            assert usage_doc["llm_calls"] == 1
            assert usage_doc["totals"]["input_tokens"] == 200
            assert usage_doc["totals"]["output_tokens"] == 100
            assert usage_doc["totals"]["total_tokens"] == 300
            assert usage_doc["totals"]["cost_status"] == "estimated"
            assert usage_doc["totals"]["estimated_cost_usd"] == pytest.approx(0.00012)
            assert usage_doc["by_agent"]["teaching_agent"]["calls"] == 1
            assert usage_doc["by_model"]["gemini-3.5-flash"]["calls"] == 1

            # Privacy guarantees: no prompts, answers, nicknames, API keys, or pricing tables
            raw_json = turn_row.token_usage_json
            for forbidden in (
                secret_question,
                "CONFIDENTIAL_MODEL_EXPLANATION",
                "SecretNicknameKavya",
                "input_per_1m_usd",
            ):
                assert forbidden not in raw_json

        # OperationalTelemetrySink numeric metrics & redacted event
        summary = tel_sink.get_summary()
        assert summary["metrics"]["llm.llm_calls_per_turn"]["last"] == 1.0
        assert summary["metrics"]["llm.llm_input_tokens"]["last"] == 200.0
        assert summary["metrics"]["llm.llm_output_tokens"]["last"] == 100.0
        assert summary["metrics"]["llm.llm_total_tokens"]["last"] == 300.0
        assert summary["metrics"]["llm.llm_estimated_cost_micro_usd"]["last"] == pytest.approx(120.0)

        usage_events = tel_sink.get_recent_events(limit=10, component="llm")
        assert len(usage_events) == 1
        assert usage_events[0]["event_name"] == "llm_turn_usage"
        assert usage_events[0]["attributes"]["channel"] == "tutor"
        assert usage_events[0]["attributes"]["estimated_cost_usd"] == pytest.approx(0.00012)
        serialized_tel = json.dumps(usage_events)
        assert secret_question not in serialized_tel
        assert "CONFIDENTIAL_MODEL_EXPLANATION" not in serialized_tel
        assert "input_per_1m_usd" not in serialized_tel

        # Existing scrubber remains unweakened for sensitive attribute keys
        scrub_ev = tel_sink.record_event(
            "secret_check",
            component="test",
            attributes={"token": "raw_jwt_secret", "prompt": "hidden", "api_key": "AIzaSecret123"},
        )
        assert scrub_ev.attributes["token"] == "[REDACTED]"
        assert scrub_ev.attributes["prompt"] == "[REDACTED]"
        assert scrub_ev.attributes["api_key"] == "[REDACTED]"
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig_overrides)
        if orig_llm is missing:
            app.state.__dict__.pop("llm_service", None)
        else:
            app.state.llm_service = orig_llm
        if orig_tel is missing:
            app.state.__dict__.pop("telemetry_sink", None)
        else:
            app.state.telemetry_sink = orig_tel
        await engine.dispose()


@pytest.mark.asyncio
async def test_voice_websocket_persists_streamed_usage_once_and_captures_barge_in(tmp_path, monkeypatch):
    db_file = tmp_path / "voice_token_obs.db"
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_file.as_posix()}",
        poolclass=NullPool,
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    session_factory = async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False, autocommit=False, autoflush=False
    )

    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA journal_mode=WAL;"))
        await conn.execute(text("PRAGMA foreign_keys=ON;"))
        await conn.run_sync(Base.metadata.create_all)

    uid = uuid.uuid4().hex[:8]
    student_id = f"std_vobs_{uid}"
    session_id = f"sess_vobs_{uid}"
    turn_id = f"turn_vobs_{uid}"

    async with session_factory() as seed_session:
        seed_session.add(
            Student(
                id=student_id,
                nickname="VoiceObsStudent",
                education_level="school",
                grade_or_year=9,
                preferred_language="en-IN",
                recovery_code_hash="mock_hash",
            )
        )
        seed_session.add(
            ConversationSession(
                id=session_id,
                student_id=student_id,
                active_subject="Physics",
                active_topic="Laws of Motion",
            )
        )
        await seed_session.commit()

    monkeypatch.setattr(voice_route, "async_session_maker", session_factory)

    tel_sink = LocalOperationalTelemetrySink()
    ws = _make_fake_ws()
    ws.app = py_types.SimpleNamespace(state=py_types.SimpleNamespace(telemetry_sink=tel_sink))
    tts_queue: asyncio.Queue = asyncio.Queue(maxsize=32)

    stream_llm = MockStreamingLLMAdapter(
        chunks=["Newton's law: ", "$F = ma$."],
        model_name="mock-streaming-llm",
    )
    tts_adapter = MockStreamingTTSAdapter(chunk_delay_seconds=0.0)
    active_turn = turn_id
    active_gen = 1

    try:
        with correlation_scope("corr_voice_obs_1", session_id=session_id, turn_id=turn_id) as trace_ctx:
            await voice_route._execute_cognitive_turn_scoped(
                student_id=student_id,
                session_id=session_id,
                turn_id=turn_id,
                turn_gen_id=1,
                user_message="Explain Newton second law",
                websocket=ws,
                tts_adapter=tts_adapter,
                llm_service=stream_llm,
                get_active_turn_fn=lambda: active_turn,
                get_active_gen_fn=lambda: active_gen,
                tts_out_queue=tts_queue,
                start_tts_sender_fn=lambda: None,
                telemetry=None,
                coordinator=None,
                session_lease=None,
                trace_ctx=trace_ctx,
            )

        async with session_factory() as verify_session:
            row = (
                await verify_session.execute(
                    select(ConversationTurn).where(ConversationTurn.id == turn_id)
                )
            ).scalar_one()
            assert row.token_usage_json is not None
            usage_doc = json.loads(row.token_usage_json)
            # Counted ONCE (not doubled between sink.on_llm_usage and agent state)
            assert usage_doc["llm_calls"] == 1
            assert usage_doc["by_agent"]["teaching_agent"]["calls"] == 1
            assert usage_doc["by_agent"]["teaching_agent"]["streamed_calls"] == 1
            assert usage_doc["by_model"]["mock-streaming-llm"]["calls"] == 1
            assert usage_doc["totals"]["total_tokens"] > 0

        assert tel_sink.get_summary()["metrics"]["llm.llm_calls_per_turn"]["count"] == 1

        # 2. Mid-stream barge-in cancellation still records interrupted usage telemetry honestly
        cancel_turn_id = f"turn_vobs_cancel_{uid}"
        cancel_llm = MockStreamingLLMAdapter(
            chunks=["Chunk one ", "Chunk two ", "Chunk three"],
            chunk_delay_seconds=0.25,
            model_name="mock-cancel-stream",
        )
        ws_cancel = _make_fake_ws()
        ws_cancel.app = py_types.SimpleNamespace(state=py_types.SimpleNamespace(telemetry_sink=tel_sink))
        cancel_tts_q: asyncio.Queue = asyncio.Queue(maxsize=32)

        with correlation_scope("corr_voice_cancel_2", session_id=session_id, turn_id=cancel_turn_id) as trace_ctx2:
            task = asyncio.create_task(
                voice_route._execute_cognitive_turn_scoped(
                    student_id=student_id,
                    session_id=session_id,
                    turn_id=cancel_turn_id,
                    turn_gen_id=2,
                    user_message="Explain Newton law",
                    websocket=ws_cancel,
                    tts_adapter=tts_adapter,
                    llm_service=cancel_llm,
                    get_active_turn_fn=lambda: cancel_turn_id,
                    get_active_gen_fn=lambda: 2,
                    tts_out_queue=cancel_tts_q,
                    start_tts_sender_fn=lambda: None,
                    telemetry=None,
                    coordinator=None,
                    session_lease=None,
                    trace_ctx=trace_ctx2,
                )
            )
            for _ in range(50):
                if ws_cancel.sent_events:
                    break
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert tel_sink.get_summary()["metrics"]["llm.llm_calls_per_turn"]["count"] == 2
        recent_usage = tel_sink.get_recent_events(limit=10, component="llm")
        assert len(recent_usage) == 2
        assert recent_usage[0]["correlation_id"] == "corr_voice_cancel_2"
        assert recent_usage[0]["attributes"]["channel"] == "voice"
        assert recent_usage[0]["attributes"]["availability"] == "unavailable"
        assert "mock-cancel-stream" in recent_usage[0]["attributes"]["models_used"]
    finally:
        await engine.dispose()
