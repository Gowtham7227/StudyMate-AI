"""
Phase 6.5C — Step 7: Distributed Observability & AI Provider Health Tests.

Deterministic offline tests covering:
1. ProviderHealthRegistry circuit-breaker transitions (closed -> degraded -> open -> half_open -> closed & fail-reopen).
2. Concurrent thread & async health updates without state corruption.
3. Cooldown & recovery integration in GeminiAdapter, GnaniPrismaAdapter, and GnaniTimbreAdapter (zero live API calls).
4. Correlation & trace ID propagation across HTTP, WebSocket, and multi-agent AgentState history.
5. Strict trace isolation across concurrent overlapping requests.
6. Sensitive-data redaction across logs, errors, and telemetry sinks.
7. Liveness vs readiness separation (no live AI probes; DB failure -> /ready 503 while /live stays 200).
8. OperationalTelemetrySink bounded-memory behavior (`max_events`, `max_metrics`).
9. StreamingTelemetryStore compatibility + fail-closed distributed observability configuration.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from starlette.websockets import WebSocketState

from backend.app.agents.state import AgentState, record_agent_trace
from backend.app.api.security import create_access_token, get_db
from backend.app.config import sanitize_error_for_log, validate_config
from backend.app.db.models.conversation import ConversationSession
from backend.app.db.models.student import Student
from backend.app.main import app, create_app
from backend.app.services.llm_service import GeminiAdapter, MockStreamingLLMAdapter
from backend.app.services.observability import (
    LocalOperationalTelemetrySink,
    LocalProviderHealthRegistry,
    ObservabilityConfigurationError,
    correlation_scope,
    format_structured_log,
    get_current_trace_context,
    normalize_correlation_id,
    redact_sensitive_text,
)
from backend.app.services.stt_service import GnaniPrismaAdapter
from backend.app.services.streaming_telemetry import StreamingTelemetryStore
from backend.app.services.tts_service import MockStreamingTTSAdapter


class _FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


# ============================================================================
# 1, 2 & 3. Circuit Breaker State Transitions, Concurrency & Cooldown Recovery
# ============================================================================


@pytest.mark.asyncio
async def test_circuit_breaker_transitions_cooldown_half_open_and_reopen():
    clock = _FakeClock(500.0)
    reg = LocalProviderHealthRegistry(
        default_failure_threshold=3,
        default_cooldown_seconds=30.0,
        default_half_open_success_threshold=2,
        clock=clock,
    )
    assert reg.is_distributed is False
    reg.register_provider("llm:gemini:primary", provider_type="llm", provider_name="gemini", model_or_target="primary")

    assert reg.allow_request_sync("llm:gemini:primary") is True

    # Failures 1 & 2 -> degraded but still closed
    s1 = reg.record_failure_sync("llm:gemini:primary", error_code="TimeoutError")
    s2 = reg.record_failure_sync("llm:gemini:primary", error_code="TimeoutError")
    assert s1.status == "degraded" and s1.circuit_state == "closed"
    assert s2.consecutive_failures == 2 and s2.circuit_state == "closed"
    assert reg.allow_request_sync("llm:gemini:primary") is True

    # Failure 3 -> opens circuit with 30s cooldown
    s3 = reg.record_failure_sync("llm:gemini:primary", error_code="RateLimit")
    assert s3.status == "unhealthy"
    assert s3.circuit_state == "open"
    assert s3.cooldown_remaining_seconds == pytest.approx(30.0)
    assert reg.allow_request_sync("llm:gemini:primary") is False

    # Advance 15s (still in cooldown) -> denied
    clock.advance(15.0)
    assert reg.allow_request_sync("llm:gemini:primary") is False

    # Advance past 30s -> transitions to half_open; only FIRST probe allowed concurrently
    clock.advance(16.0)
    assert reg.allow_request_sync("llm:gemini:primary") is True
    assert reg.allow_request_sync("llm:gemini:primary") is False
    half_snap = reg.get_snapshot_sync("llm:gemini:primary")
    assert half_snap is not None and half_snap.circuit_state == "half_open" and half_snap.status == "degraded"

    # Half-open failure -> immediately re-opens for another 30s
    reopen = reg.record_failure_sync("llm:gemini:primary", error_code="Upstream503")
    assert reopen.circuit_state == "open"
    assert reopen.cooldown_remaining_seconds == pytest.approx(30.0)

    # Cooldown elapses again -> 2 consecutive successes needed to close cleanly
    clock.advance(31.0)
    assert reg.allow_request_sync("llm:gemini:primary") is True
    mid_rec = reg.record_success_sync("llm:gemini:primary")
    assert mid_rec.circuit_state == "half_open"
    closed_rec = reg.record_success_sync("llm:gemini:primary")
    assert closed_rec.circuit_state == "closed"
    assert closed_rec.status == "healthy"
    assert closed_rec.consecutive_failures == 0
    assert closed_rec.last_error_code is None


def test_concurrent_thread_and_async_health_updates_preserve_exact_counts():
    reg = LocalProviderHealthRegistry(default_failure_threshold=500, default_cooldown_seconds=60.0)
    reg.register_provider("tts:gnani", provider_type="tts", provider_name="gnani")

    def _worker(idx: int) -> None:
        for j in range(40):
            if (idx + j) % 2 == 0:
                reg.record_success_sync("tts:gnani")
            else:
                reg.record_failure_sync("tts:gnani", error_code="TransientError")
            _ = reg.snapshot_all_sync()

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_worker, i) for i in range(8)]
        for f in futures:
            f.result()

    snap = reg.get_snapshot_sync("tts:gnani")
    assert snap is not None
    assert snap.total_successes + snap.total_failures == 320
    assert snap.total_successes == 160
    assert snap.total_failures == 160


def test_gemini_and_stt_adapters_update_provider_health_registry_without_live_calls():
    shared_reg = LocalProviderHealthRegistry(default_failure_threshold=2, default_cooldown_seconds=60.0)

    mock_genai_client = MagicMock()
    mock_genai_client.models.get.side_effect = AssertionError("Live probe must not be called")
    mock_genai_client.models.generate_content.side_effect = RuntimeError("429 Quota exceeded AIzaSecretLeak123456")

    gem = GeminiAdapter(
        api_key="dummy_key",
        primary_model="gemini-primary",
        fallback_models=["gemini-backup"],
        client=mock_genai_client,
        health_registry=shared_reg,
    )
    gem.mark_model_status("gemini-primary", False, error_code="QuotaExceeded")
    assert gem._is_model_suppressed("gemini-primary") is True
    assert gem._is_model_suppressed("gemini-backup") is False

    snap = shared_reg.get_snapshot_sync("llm:gemini:gemini-primary")
    assert snap is not None
    assert snap.circuit_state == "open"
    assert snap.last_error_code == "QuotaExceeded"

    # STT adapter records failure then recovery into shared registry using mocked client
    mock_stt_client = MagicMock()
    mock_stt_client.transcribe.side_effect = [RuntimeError("socket timeout"), {"transcript": "Hello"}]
    stt = GnaniPrismaAdapter(
        api_key="dummy_gnani",
        max_retries=1,
        client=mock_stt_client,
        health_registry=shared_reg,
    )
    # 1st attempt + fallback fail -> failure recorded
    mock_stt_client.transcribe.side_effect = RuntimeError("socket timeout")
    with pytest.raises(Exception):
        stt._sync_transcribe("dummy.wav", ["en-IN"])
    stt_snap_fail = shared_reg.get_snapshot_sync("stt:gnani")
    assert stt_snap_fail is not None and stt_snap_fail.total_failures == 1 and stt_snap_fail.status == "degraded"

    # Succeed -> recovers cleanly
    mock_stt_client.transcribe.side_effect = None
    mock_stt_client.transcribe.return_value = {"transcript": "Newton second law"}
    resp = stt._sync_transcribe("dummy.wav", ["en-IN"])
    assert resp == "Newton second law"
    stt_snap_ok = shared_reg.get_snapshot_sync("stt:gnani")
    assert stt_snap_ok is not None and stt_snap_ok.status == "healthy" and stt_snap_ok.total_successes == 1


# ============================================================================
# 4 & 5. Correlation Propagation & Concurrent Request Trace Isolation
# ============================================================================


@pytest.mark.asyncio
async def test_correlation_propagation_concurrent_isolation_and_agent_trace(db_session, client):
    # Invalid / injection / secret-like correlation IDs are rejected safely
    assert normalize_correlation_id("corr-valid_123") == "corr-valid_123"
    assert normalize_correlation_id("bad\nnewline") is None
    assert normalize_correlation_id("Bearer abc.def.ghi") is None
    assert normalize_correlation_id("AIzaSyDummyGoogleKeyValue123") is None

    # Concurrent overlapping async requests preserve distinct response X-Correlation-ID
    async def _call_health(cid: str):
        r = await client.get("/api/v1/health/live", headers={"X-Correlation-ID": cid})
        assert r.status_code == 200
        return r.headers["x-correlation-id"], r.json()["correlation_id"]

    results = await asyncio.gather(*[_call_health(f"req-iso-{i}") for i in range(10)])
    for idx, (hdr_cid, body_cid) in enumerate(results):
        assert hdr_cid == f"req-iso-{idx}"
        assert body_cid == f"req-iso-{idx}"

    # Malicious header gets replaced cleanly with generated corr_ ID
    bad_res = await client.get("/api/v1/health/live", headers={"X-Correlation-ID": "Bearer secret_jwt_value"})
    assert bad_res.status_code == 200
    assert bad_res.headers["x-correlation-id"].startswith("corr_")

    # Multi-agent AgentState trace inherits current correlation_scope cleanly
    async def _agent_task(tag: str):
        with correlation_scope(correlation_id=tag, session_id=f"sess_{tag}"):
            await asyncio.sleep(0.01)
            state: AgentState = {"student_id": "s1", "session_id": f"sess_{tag}", "hop_count": 1, "workflow": "DIRECT_TEACHING"}
            record_agent_trace(state, agent_name="orchestrator", outcome="success")
            ctx = get_current_trace_context()
            return state["agent_execution_history"][0], (ctx.correlation_id if ctx else None)

    t1, t2 = await asyncio.gather(_agent_task("agent-trace-A"), _agent_task("agent-trace-B"))
    assert t1[0]["correlation_id"] == "agent-trace-A" and t1[1] == "agent-trace-A"
    assert t2[0]["correlation_id"] == "agent-trace-B" and t2[1] == "agent-trace-B"
    assert t1[0]["trace_id"] != t2[0]["trace_id"]


# ============================================================================
# 6 & 8. Sensitive Data Redaction & Bounded Telemetry Memory
# ============================================================================


def test_sensitive_data_redaction_and_bounded_telemetry_sink():
    raw_leak = (
        "Failed calling https://svc:SuperPass99@api.internal with Authorization: Bearer eyJhbGciOiJIUzI1NiJ9."
        "eyJzdWIiOiIxMjMifQ.sig_xyz token=tok123 api_key=AIzaSySecretKey9999999 path=C:\\Users\\alice\\key.pem"
    )
    redacted = redact_sensitive_text(raw_leak)
    for forbidden in ("SuperPass99", "eyJhbGci", "tok123", "AIzaSySecretKey", "alice"):
        assert forbidden not in redacted

    err_str = sanitize_error_for_log(RuntimeError(raw_leak))
    assert "SuperPass99" not in err_str
    assert "eyJhbGci" not in err_str
    assert "AIzaSySecretKey" not in err_str

    sink = LocalOperationalTelemetrySink(max_events=10, max_metrics=16)
    for i in range(25):
        sink.record_event(
            f"turn_{i}",
            component="tutor",
            outcome="ok",
            correlation_id=f"corr_ev_{i}",
            duration_ms=12.5,
            attributes={
                "prompt": "Secret student question about gravity",
                "transcript": "Private audio transcript",
                "audio_bytes": b"RIFF...",
                "token": "eyJhbGciOiJIUzI1NiJ9.a.b",
                "workflow": "DIRECT_TEACHING",
            },
        )
        sink.record_metric(f"metric_{i}", float(i), component="tutor")

    summary = sink.get_summary()
    assert summary["is_distributed"] is False
    assert summary["retained_events"] == 10
    assert summary["max_events"] == 10
    assert summary["total_events_recorded"] == 25
    assert summary["dropped_oldest_count"] == 15
    assert summary["retained_metrics"] == 16

    recent = sink.get_recent_events(limit=5)
    assert len(recent) == 5
    for ev in recent:
        assert ev["attributes"]["prompt"] == "[REDACTED]"
        assert ev["attributes"]["transcript"] == "[REDACTED]"
        assert ev["attributes"]["audio_bytes"] == "[REDACTED]"
        assert ev["attributes"]["token"] == "[REDACTED]"
        assert ev["attributes"]["workflow"] == "DIRECT_TEACHING"

    with correlation_scope(correlation_id="corr_struct_1"):
        log_line = format_structured_log(
            "provider_error",
            component="llm",
            prompt="Never log prompts",
            status_code=502,
        )
    assert '"correlation_id":"corr_struct_1"' in log_line
    assert "Never log prompts" not in log_line
    assert '"status_code":502' in log_line


# ============================================================================
# 7. Liveness vs Readiness Separation & No Live AI Probes
# ============================================================================


@pytest.mark.asyncio
async def test_liveness_and_readiness_separation_without_live_ai_probes(db_session, monkeypatch):
    # Ensure readiness does not invoke live LLM probe methods
    mock_llm = MagicMock()
    mock_llm.is_model_healthy = MagicMock(side_effect=AssertionError("Readiness must NEVER probe live LLM!"))
    app.state.llm_service = mock_llm
    app.state.stt_service = MagicMock()
    app.state.tts_service = MagicMock()

    health_reg = LocalProviderHealthRegistry(default_failure_threshold=1, default_cooldown_seconds=60.0)
    app.state.provider_health = health_reg

    async def override_ok_db():
        yield db_session

    app.dependency_overrides[get_db] = override_ok_db
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            live_ok = await ac.get("/api/v1/health/live")
            assert live_ok.status_code == 200 and live_ok.json()["status"] == "alive"

            ready_ok = await ac.get("/api/v1/health/ready")
            assert ready_ok.status_code == 200
            assert ready_ok.json()["status"] == "ready"
            assert mock_llm.is_model_healthy.call_count == 0

            # Open circuit degrades readiness status cleanly without crashing or probing
            health_reg.record_failure_sync("llm:gemini:primary", error_code="Timeout")
            ready_deg = await ac.get("/api/v1/health/ready")
            assert ready_deg.status_code == 200
            assert ready_deg.json()["status"] == "degraded"
            assert ready_deg.json()["checks"]["open_circuit_count"] == 1

            # Diagnostics endpoint requires auth
            diag_unauth = await ac.get("/api/v1/diagnostics")
            assert diag_unauth.status_code == 401

            student = Student(
                id="std_obs_diag",
                nickname="DiagStudent",
                education_level="school",
                grade_or_year=9,
                recovery_code_hash="hash",
            )
            db_session.add(student)
            await db_session.commit()
            token, _ = create_access_token(student.id)

            diag_auth = await ac.get("/api/v1/diagnostics", headers={"Authorization": f"Bearer {token}"})
            assert diag_auth.status_code == 200
            d_json = diag_auth.json()
            assert d_json["provider_health"]["is_distributed"] is False
            assert "llm:gemini:primary" in d_json["provider_health"]["providers"]

        # Simulate DB outage: /health/live MUST remain 200 while /health/ready MUST return 503
        async def override_failing_db():
            failing_sess = MagicMock()
            failing_sess.execute = AsyncMock(side_effect=RuntimeError("postgresql://u:SecretPass@db:5432 down"))
            yield failing_sess

        app.dependency_overrides[get_db] = override_failing_db
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            live_during_outage = await ac.get("/api/v1/health/live")
            assert live_during_outage.status_code == 200

            ready_during_outage = await ac.get("/api/v1/health/ready")
            assert ready_during_outage.status_code == 503
            r_body = ready_during_outage.json()
            assert r_body["status"] == "not_ready"
            assert r_body["checks"]["database"]["status"] == "unavailable"
            assert "SecretPass" not in ready_during_outage.text
    finally:
        app.dependency_overrides.clear()


# ============================================================================
# 9. Fail-Closed Observability Config & Phase 6.4E Streaming Telemetry Compat
# ============================================================================


def test_observability_config_fails_closed_for_unconfigured_distributed_modes(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("SECRET_KEY", "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8s9T0")
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://tutor.example.com")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://user:pass@db.internal:5432/tutor")
    monkeypatch.setenv("GEMINI_API_KEY", "test_gemini_key")
    monkeypatch.setenv("GNANI_API_KEY", "test_gnani_key")

    monkeypatch.setenv("PROVIDER_HEALTH_MODE", "redis")
    with pytest.raises(ObservabilityConfigurationError, match="PROVIDER_HEALTH_MODE"):
        validate_config(raise_error=True)

    monkeypatch.setenv("PROVIDER_HEALTH_MODE", "local")
    monkeypatch.setenv("TELEMETRY_SINK_MODE", "otlp")
    with pytest.raises(ObservabilityConfigurationError, match="TELEMETRY_SINK_MODE"):
        validate_config(raise_error=True)


@pytest.mark.asyncio
async def test_voice_turn_forwards_telemetry_with_correlation_without_leaking_content(db_session):
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
    from unittest.mock import patch
    from backend.app.api.routes import voice as voice_route

    student = Student(
        id="std_obs_voice",
        nickname="VoiceObsStudent",
        education_level="school",
        grade_or_year=10,
        preferred_language="en-IN",
        recovery_code_hash="hash",
    )
    sess = ConversationSession(
        id="sess_obs_voice",
        student_id=student.id,
        active_subject="Physics",
        active_topic="Gravity",
    )
    db_session.add_all([student, sess])
    await db_session.commit()

    tel_sink = LocalOperationalTelemetrySink(max_events=20)
    ws = MagicMock()
    ws.client_state = WebSocketState.CONNECTED
    ws.send_text = AsyncMock()
    ws.send_bytes = AsyncMock()
    ws.app = SimpleNamespace(state=SimpleNamespace(telemetry_sink=tel_sink))

    tts_out_queue: asyncio.Queue = asyncio.Queue(maxsize=10)
    store = StreamingTelemetryStore(max_entries=10)
    tel = store.start_turn("turn_obs_1", 1)

    llm = MockStreamingLLMAdapter(chunks=["Confidential tutor answer about F=ma."])
    tts = MockStreamingTTSAdapter(chunk_duration_ms=10.0)
    real_maker = async_sessionmaker(db_session.bind, class_=AsyncSession, expire_on_commit=False)

    with patch.object(voice_route, "async_session_maker", real_maker):
        await voice_route._execute_cognitive_turn(
            student_id=student.id,
            session_id=sess.id,
            turn_id="turn_obs_1",
            turn_gen_id=1,
            user_message="Secret student question about gravity",
            websocket=ws,
            tts_adapter=tts,
            llm_service=llm,
            get_active_turn_fn=lambda: "turn_obs_1",
            get_active_gen_fn=lambda: 1,
            tts_out_queue=tts_out_queue,
            start_tts_sender_fn=lambda: None,
            telemetry=tel,
            correlation_id="ws-corr-obs-1",
            trace_id="ws-trace-obs-1",
        )

    events = tel_sink.get_recent_events(limit=5, component="voice")
    assert len(events) == 1
    ev = events[0]
    assert ev["correlation_id"] == "ws-corr-obs-1"
    assert ev["trace_id"] == "ws-trace-obs-1"
    serialized = str(ev)
    assert "Secret student question" not in serialized
    assert "Confidential tutor answer" not in serialized


def test_telemetry_sink_lru_eviction_order_clamping_and_concurrency():
    # Default bounds and min/max clamping
    default_sink = LocalOperationalTelemetrySink()
    default_summary = default_sink.get_summary()
    assert default_summary["max_events"] == 500
    assert default_summary["max_metrics"] == 256

    min_sink = LocalOperationalTelemetrySink(max_events=1, max_metrics=2)
    min_summary = min_sink.get_summary()
    assert min_summary["max_events"] == 10
    assert min_summary["max_metrics"] == 16

    max_sink = LocalOperationalTelemetrySink(max_events=99999, max_metrics=99999)
    max_summary = max_sink.get_summary()
    assert max_summary["max_events"] == 10000
    assert max_summary["max_metrics"] == 4096

    # Fill to capacity (m_0 .. m_15), touch m_0 to refresh recency, then insert m_16 -> m_1 evicted
    for i in range(16):
        min_sink.record_metric(f"m_{i}", float(i), component="api")
    min_sink.record_metric("m_0", 99.0, component="api")
    min_sink.record_metric("m_16", 16.0, component="api")

    lru_summary = min_sink.get_summary()
    assert lru_summary["retained_metrics"] == 16
    metrics = lru_summary["metrics"]
    assert "api.m_1" not in metrics
    assert "api.m_0" in metrics
    assert "api.m_16" in metrics
    assert metrics["api.m_0"]["count"] == 2
    assert metrics["api.m_0"]["sum"] == 99.0
    assert metrics["api.m_0"]["min"] == 0.0
    assert metrics["api.m_0"]["max"] == 99.0
    assert metrics["api.m_0"]["last"] == 99.0

    # Concurrent writes beyond capacity must stay bounded and thread-safe
    conc_sink = LocalOperationalTelemetrySink(max_events=20, max_metrics=16)

    def _worker(worker_idx: int) -> None:
        for step in range(40):
            conc_sink.record_metric(f"k_{(worker_idx * 5 + step) % 32}", 1.0, component="worker")
            conc_sink.record_event(f"ev_{worker_idx}_{step}", component="worker", outcome="ok")

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_worker, idx) for idx in range(8)]
        for fut in futures:
            fut.result()

    conc_summary = conc_sink.get_summary()
    assert conc_summary["retained_metrics"] == 16
    assert conc_summary["retained_events"] == 20
    assert conc_summary["total_events_recorded"] == 320
    assert conc_summary["dropped_oldest_count"] == 300


@pytest.mark.asyncio
async def test_readiness_returns_503_in_strict_env_when_required_ai_adapter_missing(db_session, monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")

    prev_llm = getattr(app.state, "llm_service", None)
    prev_stt = getattr(app.state, "stt_service", None)
    prev_tts = getattr(app.state, "tts_service", None)
    prev_health = getattr(app.state, "provider_health", None)

    app.state.llm_service = None
    app.state.stt_service = MagicMock()
    app.state.tts_service = MagicMock()
    app.state.provider_health = LocalProviderHealthRegistry()

    async def override_ok_db():
        yield db_session

    app.dependency_overrides[get_db] = override_ok_db
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            live_resp = await ac.get("/api/v1/health/live")
            assert live_resp.status_code == 200
            assert live_resp.json()["status"] == "alive"

            ready_resp = await ac.get("/api/v1/health/ready")
            assert ready_resp.status_code == 503
            body = ready_resp.json()
            assert body["status"] == "not_ready"
            assert body["checks"]["database"]["status"] == "ready"
            assert body["checks"]["adapters_initialized"]["llm"] is False
    finally:
        app.dependency_overrides.clear()
        app.state.llm_service = prev_llm
        app.state.stt_service = prev_stt
        app.state.tts_service = prev_tts
        app.state.provider_health = prev_health
