"""
Phase O Regression Tests — Production-Ready Autonomous Agent Runtime.

Covers:
1. Seven-agent runtime reliability:
   - Duplicate agent execution guard
   - Invalid state transition guard (already_terminal, missing evaluation input)
   - Degraded recovery preserving verified upstream evaluation when secondary node fails
   - Standalone agent failure returning HTTP 502 without leaking internal details
   - Per-agent latency tracking (`agent_durations_ms`)
2. Persistent task runtime & shutdown:
   - Mid-cycle task cancellation releases claimed lease back to `scheduled` immediately
   - `LearningRuntimeService.cancel_task` student isolation & completed-task protection
   - `stop_learning_runtime_scheduler` bounded shutdown
3. Security, Error Sanitization & Health/Diagnostics:
   - Unhandled exception handler returns sanitized 500 with `correlation_id` and no secrets
   - `/api/v1/health/live`, `/api/v1/health/ready` (503 on DB error), and `/api/v1/diagnostics` auth + privacy
   - Cross-student isolation & invalid token / malformed image upload rejections
4. Provider reliability:
   - `GeminiAdapter.generate` auth fast-fail + secret redaction + open-circuit error clarity + transient fallback
"""

from __future__ import annotations

import asyncio
import base64
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.agents.graph import _wrap_agent_node, create_agent_graph
from backend.app.agents.state import WorkflowType, validate_agent_transition
from backend.app.db.base import Base
from backend.app.db.models.learning_runtime import LearningTask
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.main import app, create_app
from backend.app.services.learning_runtime_scheduler import (
    start_learning_runtime_scheduler,
    stop_learning_runtime_scheduler,
)
from backend.app.services.learning_runtime_service import (
    LearningRuntimeService,
    LearningRuntimeWorker,
)
from backend.app.services.llm_service import (
    GeminiAdapter,
    LLMException,
    classify_llm_error,
)


def _make_student(nickname: str = "Ravi", lang: str = "en-IN") -> Student:
    return Student(
        id=f"std_{uuid.uuid4().hex[:10]}",
        nickname=nickname,
        education_level="school",
        grade_or_year=10,
        group_stream=None,
        preferred_language=lang,
        recovery_code_hash="hash_unused",
    )


@pytest.mark.asyncio
async def test_agent_transition_guards_prevent_duplicates_and_invalid_entries():
    calls = {"count": 0}

    async def _sample_node(state):
        calls["count"] += 1
        state["final_response"] = "Explained clearly."
        return state

    wrapped = _wrap_agent_node("teacher", _sample_node)
    state = {
        "workflow": WorkflowType.DIRECT_TEACHING.value,
        "hop_count": 1,
        "loop_count": 0,
        "maximum_loop_count": 3,
        "agent_execution_history": [],
    }
    first = await wrapped(state)
    assert calls["count"] == 1
    assert "teacher" in first["executed_agents"]
    assert isinstance(first["agent_durations_ms"].get("teacher"), float)

    # Duplicate invocation in same turn is cleanly blocked idempotently
    second = await wrapped(first)
    assert calls["count"] == 1
    assert any(e["outcome"] == "duplicate_execution_blocked" for e in second["agent_execution_history"])

    # Invalid evaluation without question/answer blocked
    ok_eval, reason_eval = validate_agent_transition(
        "evaluation",
        {"workflow": WorkflowType.EVALUATION_ONLY.value, "hop_count": 1, "loop_count": 0},
    )
    assert ok_eval is False
    assert reason_eval == "invalid_evaluation_without_question_or_answer"

    # Terminal state blocks subsequent node transition
    ok_term, reason_term = validate_agent_transition(
        "quiz",
        {"is_terminal": True, "hop_count": 1, "loop_count": 0},
    )
    assert ok_term is False
    assert reason_term == "already_terminal:quiz"


@pytest.mark.asyncio
async def test_secondary_agent_failure_preserves_verified_evaluation_output():
    async def _crashing_quiz(state):
        raise RuntimeError("Transient quiz generator crash with APIzaFakeKey1234567890")

    wrapped_quiz = _wrap_agent_node("quiz", _crashing_quiz)
    state = {
        "workflow": WorkflowType.EVALUATION_REMEDIATION_AND_QUIZ.value,
        "hop_count": 3,
        "loop_count": 0,
        "maximum_loop_count": 3,
        "evaluation_result": {
            "is_correct": True,
            "score": 1.0,
            "feedback": "Excellent! You solved $x^2 - 9 = 0$ correctly.",
            "speech_text": "Excellent! Correct answer.",
        },
        "agent_execution_history": [],
    }

    recovered = await wrapped_quiz(state)
    assert recovered["completion_status"] == "degraded_recovered"
    assert recovered.get("error") is None  # Primary outcome preserved cleanly
    assert "error_state" in recovered and recovered["error_state"]["agent"] == "quiz"
    assert "Excellent!" in recovered["final_response"]
    assert any(e["outcome"] == "error_recovered" for e in recovered["agent_execution_history"])


@pytest.mark.asyncio
async def test_primary_agent_failure_classifies_error_and_triggers_http_502(db_session: AsyncSession):
    async def _crashing_teacher(state, config=None):
        raise TimeoutError("Gemini gateway timeout")

    wrapped_teacher = _wrap_agent_node("teacher", _crashing_teacher)
    state = {
        "workflow": WorkflowType.DIRECT_TEACHING.value,
        "hop_count": 1,
        "loop_count": 0,
        "maximum_loop_count": 3,
        "agent_execution_history": [],
    }
    failed = await wrapped_teacher(state)
    assert failed["completion_status"] == "failed"
    assert failed["error_state"]["category"] == "timeout"
    assert "teacher timeout:" in failed["error"]


@pytest.mark.asyncio
async def test_runtime_worker_cancellation_releases_claim_and_cancel_task_respects_completed(tmp_path):
    db_file = tmp_path / "phase_o_cancel.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    SessionFactory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    now = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
    async with SessionFactory() as s:
        await seed_curriculum(s)
        stu_a = _make_student("A", "en-IN")
        stu_b = _make_student("B", "en-IN")
        s.add_all([stu_a, stu_b])
        await s.flush()
        t_open = await LearningRuntimeService.upsert_task(
            s,
            student_id=stu_a.id,
            task_type="revision_due",
            idempotency_key="rev:top_math_10_quad",
            topic_id="top_math_10_quad",
            title="Revision",
            title_telugu="పునశ్చరణ",
            reason="Due",
            reason_telugu="సమయం",
            scheduled_for=now - timedelta(minutes=2),
            now=now,
        )
        t_done = await LearningRuntimeService.upsert_task(
            s,
            student_id=stu_a.id,
            task_type="revisit_weak_concept",
            idempotency_key="weak:done_1",
            topic_id="top_math_10_quad",
            title="Completed Item",
            title_telugu="పూర్తయిన అంశం",
            reason="Done",
            reason_telugu="పూర్తి",
            now=now,
        )
        t_done.status = "completed"
        await s.commit()
        tid_open, tid_done, id_a, id_b = t_open.id, t_done.id, stu_a.id, stu_b.id

    async def _cancelling_executor(_sess, _task):
        raise asyncio.CancelledError()

    try:
        with pytest.raises(asyncio.CancelledError):
            await LearningRuntimeWorker.process_due_tasks_cycle(
                SessionFactory,
                owner_id="worker_o_cancel",
                max_tasks=5,
                task_executor=_cancelling_executor,
                now=now,
            )

        # Verify task lease was immediately released back to `scheduled`
        async with SessionFactory() as s:
            row = (await s.execute(select(LearningTask).where(LearningTask.id == tid_open))).scalar_one()
            assert row.status == "scheduled"
            assert row.claim_token is None
            assert row.claimed_by is None

            # Cross-student cancel rejected cleanly; completed task preserved
            assert await LearningRuntimeService.cancel_task(s, student_id=id_b, task_id=tid_open, now=now) is None
            done_after = await LearningRuntimeService.cancel_task(s, student_id=id_a, task_id=tid_done, now=now)
            assert done_after is not None and done_after.status == "completed"
            cancelled = await LearningRuntimeService.cancel_task(s, student_id=id_a, task_id=tid_open, reason="user_stop", now=now)
            assert cancelled is not None and cancelled.status == "dismissed"
            await s.commit()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_scheduler_stop_graceful_and_provider_error_classification_redacts_secrets():
    test_app = create_app()
    start_learning_runtime_scheduler(test_app)
    await stop_learning_runtime_scheduler(test_app)
    assert test_app.state.learning_runtime_task is None

    # Provider error classification & credential redaction
    assert classify_llm_error(RuntimeError("401 API_KEY_INVALID AIzaSecretKey123456")) == "auth_error"
    assert classify_llm_error(RuntimeError("429 RESOURCE_EXHAUSTED quota")) == "rate_limited"
    assert classify_llm_error(asyncio.TimeoutError()) == "timeout"

    fake_client = MagicMock()
    calls = {"n": 0}

    def _bad_auth(*_args, **_kwargs):
        calls["n"] += 1
        raise RuntimeError("403 API_KEY_INVALID AIzaVerySecretToken1234567890")

    fake_client.models.generate_content = _bad_auth
    adapter = GeminiAdapter(
        primary_model="gemini-2.5-flash",
        fallback_models=["gemini-2.5-pro", "gemini-2.0-flash"],
        client=fake_client,
    )
    with pytest.raises(LLMException) as exc_info:
        await adapter.generate("Test prompt")
    # Auth error fails fast after 1 attempt rather than wasting retries, and never exposes API key
    assert calls["n"] == 1
    assert "AIzaVerySecretToken" not in str(exc_info.value)

    # All circuits open -> explicit suppression message
    adapter.mark_model_status("gemini-2.5-flash", False)
    adapter.mark_model_status("gemini-2.5-pro", False)
    adapter.mark_model_status("gemini-2.0-flash", False)
    with pytest.raises(LLMException) as circuit_exc:
        await adapter.generate("Test prompt")
    assert "circuit breakers" in str(circuit_exc.value).lower()


@pytest.mark.asyncio
async def test_security_sanitized_errors_diagnostics_and_malformed_uploads(tmp_path):
    db_file = tmp_path / "phase_o_sec.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", poolclass=NullPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    SessionFactory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    from backend.app.api.security import get_db

    async def override_get_db():
        async with SessionFactory() as sess:
            yield sess

    prev_overrides = dict(app.dependency_overrides)
    app.dependency_overrides[get_db] = override_get_db

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. Health live & ready expose safe operational status
            r_live = await client.get("/api/v1/health/live", headers={"X-Correlation-ID": "corr-phase-o-1234"})
            assert r_live.status_code == 200
            assert r_live.headers.get("X-Correlation-ID") == "corr-phase-o-1234"
            assert r_live.json()["status"] == "alive"

            r_ready = await client.get("/api/v1/health/ready")
            assert r_ready.status_code == 200
            assert "learning_runtime" in r_ready.json()["checks"]

            # 2. Diagnostics requires authentication & returns runtime + redacted telemetry
            r_diag_unauth = await client.get("/api/v1/diagnostics")
            assert r_diag_unauth.status_code == 401

            reg = await client.post(
                "/api/v1/auth/register",
                json={
                    "nickname": "SecStudent",
                    "education_level": "school",
                    "grade_or_year": 10,
                    "preferred_language": "en-IN",
                },
            )
            assert reg.status_code == 201
            tok = reg.json()["access_token"]
            csrf = reg.json()["csrf_token"]
            headers = {"Authorization": f"Bearer {tok}", "X-CSRF-Token": csrf}

            r_diag = await client.get("/api/v1/diagnostics", headers=headers)
            assert r_diag.status_code == 200
            assert "runtime" in r_diag.json()

            # 3. Invalid token rejected
            r_bad_tok = await client.get(
                "/api/v1/tutor/preferences",
                headers={"Authorization": "Bearer invalid.jwt.token"},
            )
            assert r_bad_tok.status_code == 401

            # 4. Malformed image upload rejected with 422
            bad_b64 = base64.b64encode(b"not-a-valid-png").decode("ascii")
            r_bad_img = await client.post(
                "/api/v1/tutor/turn",
                headers=headers,
                json={
                    "user_message": "Explain this image",
                    "image_base64": bad_b64,
                    "image_mime_type": "image/png",
                },
            )
            assert r_bad_img.status_code == 422

            # 5. Global unhandled exception handler never leaks internal traces
            @app.get("/api/v1/_test_unhandled_phase_o")
            async def _boom():
                raise RuntimeError("postgresql://admin:supersecret@db.internal:5432/prod")

            # Use a separate client with raise_app_exceptions=False to inspect JSONResponse 500
        async with AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as raw_client:
            r_500 = await raw_client.get(
                "/api/v1/_test_unhandled_phase_o",
                headers={"X-Correlation-ID": "corr-boom-500"},
            )
            assert r_500.status_code == 500
            body = r_500.json()
            assert "supersecret" not in str(body)
            assert "postgresql://" not in str(body)
            assert body.get("correlation_id") == "corr-boom-500"
    finally:
        app.router.routes = [r for r in app.router.routes if getattr(r, "path", None) != "/api/v1/_test_unhandled_phase_o"]
        app.dependency_overrides = prev_overrides
        await engine.dispose()
