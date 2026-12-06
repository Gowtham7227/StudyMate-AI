"""
Phase 6.5C Step 3: AI Endpoint Rate Limits, Provider Quotas, and WebSocket Quota Tests.

Exercises isolated temporary SQLite databases (WAL mode, FK enforcement) and
mocked PostgreSQL dialect compilation without touching `backend/tutor_app.db` or
calling live AI APIs.
"""

import asyncio
import datetime
import ipaddress
import json
import struct
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import HTTPException
from sqlalchemy import select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from starlette.testclient import TestClient

from backend.app.api.rate_limiter import (
    ProviderQuotaLimiter,
    RateLimiter,
    StudentRateLimiter,
    acquire_ai_concurrency_slot,
    cleanup_expired_rate_limits,
    resolve_client_ip,
)
from backend.app.api.security import create_access_token, get_db
from backend.app.db.models import Base, CurriculumSource, RateLimitRecord, Student, Subject, Topic
from backend.app.main import app
from backend.app.services.llm_service import LLMResponse, TokenUsage
from backend.app.services.stt_service import MockStreamingSTTAdapter
from backend.app.services.tts_service import MockStreamingTTSAdapter


CREATE_AUDIO_TRIGGER_SQL = """
CREATE TRIGGER IF NOT EXISTS trg_cleanup_audio_before_delete
BEFORE DELETE ON audio_artifacts
FOR EACH ROW
BEGIN
    UPDATE student_answers
    SET audio_file_id = NULL
    WHERE audio_file_id = OLD.id AND student_id = OLD.student_id;
END;
"""


async def _create_isolated_engine(db_path: Path):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA journal_mode=WAL;"))
        await conn.execute(text("PRAGMA foreign_keys=ON;"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text(CREATE_AUDIO_TRIGGER_SQL))
    return engine


async def _seed_students_and_topic(maker):
    now = datetime.datetime.now(datetime.timezone.utc)
    async with maker() as s:
        async with s.begin():
            for sid, nick in (("std_rl_a", "Ravi"), ("std_rl_b", "Ananya")):
                s.add(
                    Student(
                        id=sid,
                        nickname=nick,
                        education_level="school",
                        grade_or_year=10,
                        preferred_language="te-IN",
                        recovery_code_hash="hash_1",
                        parent_acknowledged=1,
                        created_at=now,
                        updated_at=now,
                    )
                )
            s.add(
                CurriculumSource(
                    id="src_rl_1",
                    board_or_state="NCERT",
                    academic_year="2024",
                    textbook_title="Science 10",
                    textbook_edition="1st",
                    publication_source="NCERT",
                    document_ref="DOC-RL",
                )
            )
            s.add(Subject(id="sub_rl_1", name="Science", education_level="school"))
            s.add(
                Topic(
                    id="top_rl_1",
                    source_id="src_rl_1",
                    subject_id="sub_rl_1",
                    grade_or_year=10,
                    chapter_number=1,
                    chapter_title="Light Reflection",
                    learning_objectives_json='["Laws of reflection"]',
                )
            )


async def _assert_sqlite_clean(engine):
    async with engine.connect() as conn:
        assert [r[0] for r in (await conn.execute(text("PRAGMA integrity_check;"))).fetchall()] == ["ok"]
        assert (await conn.execute(text("PRAGMA foreign_key_check;"))).fetchall() == []


def _mock_request(client_host: str, headers: dict | None = None):
    req = MagicMock()
    req.client = MagicMock()
    req.client.host = client_host
    req.headers = headers or {}
    return req


@pytest.mark.asyncio
async def test_student_level_rate_limits_and_independent_student_quotas(tmp_path, monkeypatch):
    engine = await _create_isolated_engine(tmp_path / "student_quotas.db")
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setenv("RATE_LIMIT_TUTOR_TURN_PER_MIN", "2")
    monkeypatch.setenv("RATE_LIMIT_TUTOR_TURN_IP_PER_MIN", "100")
    monkeypatch.setenv("RATE_LIMIT_AUDIO_SYNTH_PER_MIN", "2")
    monkeypatch.setenv("RATE_LIMIT_AUDIO_SYNTH_IP_PER_MIN", "100")
    monkeypatch.setenv("RATE_LIMIT_AUDIO_TRANSCRIBE_PER_MIN", "2")
    monkeypatch.setenv("RATE_LIMIT_AUDIO_TRANSCRIBE_IP_PER_MIN", "100")
    monkeypatch.setenv("RATE_LIMIT_PROVIDER_LLM_PER_MIN", "100")
    monkeypatch.setenv("RATE_LIMIT_PROVIDER_TTS_PER_MIN", "100")
    monkeypatch.setenv("RATE_LIMIT_PROVIDER_STT_PER_MIN", "100")
    audio_dir = tmp_path / "audio_store"
    audio_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("backend.app.api.routes.audio.STORAGE_DIR", str(audio_dir))

    try:
        await _seed_students_and_topic(maker)

        async def _override_get_db():
            async with maker() as s:
                yield s

        app.dependency_overrides[get_db] = _override_get_db
        orig_llm = getattr(app.state, "llm_service", None)
        orig_tts = getattr(app.state, "tts_service", None)
        orig_stt = getattr(app.state, "stt_service", None)

        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(
            return_value=LLMResponse(
                content="Light reflects cleanly.",
                model="gemini-mock",
                usage=TokenUsage(total_tokens=10),
                latency_ms=5.0,
            )
        )
        fake_wav = b"RIFF" + (100).to_bytes(4, "little") + b"WAVEfmt " + b"\x00" * 36
        mock_tts = MagicMock()
        mock_tts.synthesize = AsyncMock(return_value=fake_wav)
        mock_stt = MagicMock()
        mock_stt.transcribe = AsyncMock(return_value="hello world")

        app.state.llm_service = mock_llm
        app.state.tts_service = mock_tts
        app.state.stt_service = mock_stt

        tok_a, _ = create_access_token("std_rl_a")
        tok_b, _ = create_access_token("std_rl_b")

        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://localhost:8000") as client:
                hdr_a = {"Authorization": f"Bearer {tok_a}"}
                hdr_b = {"Authorization": f"Bearer {tok_b}"}

                # 1. /tutor/turn student quota: A consumes 2, 3rd returns 429 + Retry-After; B succeeds!
                for _ in range(2):
                    r = await client.post(
                        "/api/v1/tutor/turn",
                        json={"user_message": "Explain reflection", "active_topic_id": "top_rl_1"},
                        headers=hdr_a,
                    )
                    assert r.status_code == 200

                r_blocked = await client.post(
                    "/api/v1/tutor/turn",
                    json={"user_message": "Explain reflection", "active_topic_id": "top_rl_1"},
                    headers=hdr_a,
                )
                assert r_blocked.status_code == 429
                assert int(r_blocked.headers["Retry-After"]) >= 1

                r_b = await client.post(
                    "/api/v1/tutor/turn",
                    json={"user_message": "Explain reflection", "active_topic_id": "top_rl_1"},
                    headers=hdr_b,
                )
                assert r_b.status_code == 200

                # 2. /audio/synthesize student quota: A consumes 2, 3rd returns 429; B succeeds!
                for _ in range(2):
                    rs = await client.post(
                        "/api/v1/audio/synthesize",
                        json={"text": "Test speech"},
                        headers=hdr_a,
                    )
                    assert rs.status_code == 200

                rs_blocked = await client.post(
                    "/api/v1/audio/synthesize",
                    json={"text": "Test speech"},
                    headers=hdr_a,
                )
                assert rs_blocked.status_code == 429
                assert int(rs_blocked.headers["Retry-After"]) >= 1

                rs_b = await client.post(
                    "/api/v1/audio/synthesize",
                    json={"text": "Test speech"},
                    headers=hdr_b,
                )
                assert rs_b.status_code == 200

                # 3. /audio/{audio_id}/transcribe student quota: upload valid WAV for A & B, then check 429 on 3rd
                wav_payload = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + b"\x00" * 28
                up_a = await client.post(
                    "/api/v1/audio/upload",
                    files={"file": ("a.wav", wav_payload, "audio/wav")},
                    headers=hdr_a,
                )
                assert up_a.status_code == 200
                aud_a = up_a.json()["audio_id"]

                up_b = await client.post(
                    "/api/v1/audio/upload",
                    files={"file": ("b.wav", wav_payload, "audio/wav")},
                    headers=hdr_b,
                )
                assert up_b.status_code == 200
                aud_b = up_b.json()["audio_id"]

                for _ in range(2):
                    rt = await client.post(f"/api/v1/audio/{aud_a}/transcribe", headers=hdr_a)
                    assert rt.status_code == 200
                rt_blocked = await client.post(f"/api/v1/audio/{aud_a}/transcribe", headers=hdr_a)
                assert rt_blocked.status_code == 429
                assert int(rt_blocked.headers["Retry-After"]) >= 1

                rt_b = await client.post(f"/api/v1/audio/{aud_b}/transcribe", headers=hdr_b)
                assert rt_b.status_code == 200
        finally:
            app.dependency_overrides.clear()
            app.state.llm_service = orig_llm
            app.state.tts_service = orig_tts
            app.state.stt_service = orig_stt

        await _assert_sqlite_clean(engine)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_requests_at_limit_boundary_no_lost_increments(tmp_path):
    engine = await _create_isolated_engine(tmp_path / "boundary_conc.db")
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    limiter = StudentRateLimiter("conc_tutor", limit=3, window_seconds=60)
    try:
        async def _hit():
            async with maker() as s:
                return await limiter.consume_for_student(s, "std_boundary_1", raise_on_limit=False)

        results = await asyncio.gather(*[_hit() for _ in range(6)])
        allowed_count = sum(1 for r in results if r.allowed)
        denied_count = sum(1 for r in results if not r.allowed)
        assert allowed_count == 3
        assert denied_count == 3
        assert all(r.retry_after_seconds >= 1 for r in results)

        async with maker() as s:
            rec = (
                await s.execute(
                    select(RateLimitRecord).where(RateLimitRecord.key == "conc_tutor:std:std_boundary_1")
                )
            ).scalar_one()
            assert rec.count == 4  # capped cleanly at limit + 1

        await _assert_sqlite_clean(engine)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_provider_quota_and_process_local_concurrency_guard(tmp_path, monkeypatch):
    engine = await _create_isolated_engine(tmp_path / "provider_quota.db")
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setenv("RATE_LIMIT_TUTOR_TURN_PER_MIN", "100")
    monkeypatch.setenv("RATE_LIMIT_TUTOR_TURN_IP_PER_MIN", "100")
    monkeypatch.setenv("RATE_LIMIT_AUDIO_SYNTH_PER_MIN", "100")
    monkeypatch.setenv("RATE_LIMIT_AUDIO_SYNTH_IP_PER_MIN", "100")
    monkeypatch.setenv("RATE_LIMIT_PROVIDER_TTS_PER_MIN", "2")
    monkeypatch.setenv("RATE_LIMIT_PROVIDER_LLM_PER_MIN", "100")
    try:
        await _seed_students_and_topic(maker)

        async def _override_get_db():
            async with maker() as s:
                yield s

        app.dependency_overrides[get_db] = _override_get_db
        orig_llm = getattr(app.state, "llm_service", None)
        orig_tts = getattr(app.state, "tts_service", None)

        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(
            return_value=LLMResponse(
                content="Answer text.",
                model="gemini-mock",
                usage=TokenUsage(total_tokens=10),
                latency_ms=5.0,
            )
        )
        fake_wav = b"RIFF" + (100).to_bytes(4, "little") + b"WAVEfmt " + b"\x00" * 36
        mock_tts = MagicMock()
        mock_tts.synthesize = AsyncMock(return_value=fake_wav)
        app.state.llm_service = mock_llm
        app.state.tts_service = mock_tts

        tok_a, _ = create_access_token("std_rl_a")
        tok_b, _ = create_access_token("std_rl_b")
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://localhost:8000") as client:
                # Student A uses 1st TTS provider slot via /audio/synthesize
                r1 = await client.post(
                    "/api/v1/audio/synthesize",
                    json={"text": "One"},
                    headers={"Authorization": f"Bearer {tok_a}"},
                )
                assert r1.status_code == 200
                # Student B uses 2nd TTS provider slot via /tutor/turn?synthesize_speech=true
                r2 = await client.post(
                    "/api/v1/tutor/turn",
                    json={"user_message": "Hi", "active_topic_id": "top_rl_1", "synthesize_speech": True},
                    headers={"Authorization": f"Bearer {tok_b}"},
                )
                assert r2.status_code == 200
                # Shared provider TTS quota exhausted -> 429 even for Student B!
                r3 = await client.post(
                    "/api/v1/audio/synthesize",
                    json={"text": "Three"},
                    headers={"Authorization": f"Bearer {tok_b}"},
                )
                assert r3.status_code == 429
                assert "provider request quota" in r3.json()["detail"].lower()
                assert int(r3.headers["Retry-After"]) >= 1
        finally:
            app.dependency_overrides.clear()
            app.state.llm_service = orig_llm
            app.state.tts_service = orig_tts

        # Verify process-local concurrency guard returns 503 when saturated
        async with acquire_ai_concurrency_slot("unit_test_sem", max_concurrency=1, timeout_seconds=0.1):
            with pytest.raises(HTTPException) as exc_info:
                async with acquire_ai_concurrency_slot("unit_test_sem", max_concurrency=1, timeout_seconds=0.05):
                    pass
            assert exc_info.value.status_code == 503
            assert exc_info.value.headers["Retry-After"] == "2"

        await _assert_sqlite_clean(engine)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_websocket_quota_enforcement_and_no_db_writes_per_audio_frame(tmp_path, monkeypatch):
    engine = await _create_isolated_engine(tmp_path / "ws_quota.db")
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setenv("RATE_LIMIT_WS_CONNECT_IP_PER_MIN", "10")
    monkeypatch.setenv("RATE_LIMIT_WS_CONNECT_STUDENT_PER_MIN", "2")
    monkeypatch.setenv("RATE_LIMIT_VOICE_TURN_PER_MIN", "2")
    monkeypatch.setenv("RATE_LIMIT_PROVIDER_STT_PER_MIN", "100")
    monkeypatch.setenv("RATE_LIMIT_PROVIDER_TTS_PER_MIN", "100")
    monkeypatch.setenv("RATE_LIMIT_PROVIDER_LLM_PER_MIN", "100")

    try:
        await _seed_students_and_topic(maker)

        async def _override_get_db():
            async with maker() as s:
                yield s

        app.dependency_overrides[get_db] = _override_get_db
        orig_stt = getattr(app.state, "stt_service", None)
        orig_tts = getattr(app.state, "tts_service", None)
        orig_llm = getattr(app.state, "llm_service", None)
        app.state.stt_service = MockStreamingSTTAdapter(chunk_delay_ms=1.0)
        app.state.tts_service = MockStreamingTTSAdapter(chunk_delay_ms=1.0)
        app.state.llm_service = None

        tok_a, _ = create_access_token("std_rl_a")
        try:
            with TestClient(app) as client:
                headers = {"Origin": "http://localhost:5173"}

                # Connection 1: send 2 StartTurnEvents (consume turn quota = 2) + 5 binary mic frames + ping
                with client.websocket_connect("/api/v1/voice/stream", headers=headers) as ws:
                    ws.send_text(json.dumps({"event_type": "auth", "token": tok_a, "session_id": "sess_q1"}))
                    auth_resp = json.loads(ws.receive_text())
                    assert auth_resp["event_type"] == "auth_success"

                    ws.send_text(json.dumps({"event_type": "start_turn", "turn_id": "t1", "session_id": "sess_q1"}))
                    # Send 5 binary frames + ping: must NOT consume turn quota!
                    for _ in range(5):
                        ws.send_bytes(b"\x01\x02" * 160)
                    ws.send_text(json.dumps({"event_type": "ping"}))
                    ws.send_text(json.dumps({"event_type": "end_turn", "turn_id": "t1", "session_id": "sess_q1"}))

                    ws.send_text(json.dumps({"event_type": "start_turn", "turn_id": "t2", "session_id": "sess_q1"}))
                    # 3rd turn MUST emit StreamWarningEvent(RATE_LIMITED)
                    ws.send_text(json.dumps({"event_type": "start_turn", "turn_id": "t3", "session_id": "sess_q1"}))

                    saw_rate_limited = False
                    for _ in range(20):
                        msg = json.loads(ws.receive_text())
                        if msg.get("event_type") == "stream_warning" and msg.get("warning_code") == "RATE_LIMITED":
                            saw_rate_limited = True
                            break
                    assert saw_rate_limited is True

                # Verify voice_turn record stayed strictly at count == 3 (2 allowed + 1 capped reject), unaffected by 5 audio frames
                async with maker() as s:
                    turn_rec = (
                        await s.execute(
                            select(RateLimitRecord).where(RateLimitRecord.key == "voice_turn:std:std_rl_a")
                        )
                    ).scalar_one()
                    assert turn_rec.count == 3

                # Connection 2 consumes 2nd connect quota; Connection 3 is rejected at student WS quota
                with client.websocket_connect("/api/v1/voice/stream", headers=headers) as ws2:
                    ws2.send_text(json.dumps({"event_type": "auth", "token": tok_a, "session_id": "sess_q2"}))
                    assert json.loads(ws2.receive_text())["event_type"] == "auth_success"

                with client.websocket_connect("/api/v1/voice/stream", headers=headers) as ws3:
                    ws3.send_text(json.dumps({"event_type": "auth", "token": tok_a, "session_id": "sess_q3"}))
                    err_msg = json.loads(ws3.receive_text())
                    assert err_msg["event_type"] == "auth_error"
                    assert "rate limit exceeded" in err_msg["message"].lower()
        finally:
            app.dependency_overrides.clear()
            app.state.stt_service = orig_stt
            app.state.tts_service = orig_tts
            app.state.llm_service = orig_llm

        await _assert_sqlite_clean(engine)
    finally:
        await engine.dispose()


def test_trusted_untrusted_proxy_and_ipv4_ipv6_extraction():
    # Direct untrusted peer cannot spoof X-Forwarded-For (IPv4)
    untrusted_req = _mock_request("198.51.100.40", {"x-forwarded-for": "1.2.3.4"})
    assert resolve_client_ip(untrusted_req, trusted_networks=[ipaddress.ip_network("10.0.0.0/8")]) == "198.51.100.40"

    # Empty proxy config ignores X-Forwarded-For safely
    assert resolve_client_ip(_mock_request("10.0.0.5", {"x-forwarded-for": "203.0.113.9"}), trusted_networks=[]) == "10.0.0.5"

    # IPv4 and bracketed IPv6 extraction through trusted proxy
    proxy_nets = [ipaddress.ip_network("10.0.0.0/8"), ipaddress.ip_network("2001:db8:1::/48")]
    assert (
        resolve_client_ip(
            _mock_request("10.0.0.5:443", {"x-forwarded-for": "203.0.113.77:51000"}),
            trusted_networks=proxy_nets,
        )
        == "203.0.113.77"
    )
    assert (
        resolve_client_ip(
            _mock_request("[2001:db8:1::10]:443", {"x-forwarded-for": "[2606:4700:4700::1111]:9000"}),
            trusted_networks=proxy_nets,
        )
        == "2606:4700:4700::1111"
    )


@pytest.mark.asyncio
async def test_expired_rate_limit_cleanup_and_transient_db_rollback(tmp_path):
    engine = await _create_isolated_engine(tmp_path / "cleanup_and_err.db")
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        now = datetime.datetime.now(datetime.timezone.utc)
        async with maker() as s:
            async with s.begin():
                s.add_all(
                    [
                        RateLimitRecord(
                            key="expired_1",
                            count=5,
                            reset_at=now - datetime.timedelta(seconds=30),
                        ),
                        RateLimitRecord(
                            key="active_1",
                            count=2,
                            reset_at=now + datetime.timedelta(seconds=60),
                        ),
                    ]
                )

        async with maker() as s:
            pruned = await cleanup_expired_rate_limits(s, now=now)
            await s.commit()
            assert pruned == 1

            remaining = [r.key for r in (await s.execute(select(RateLimitRecord))).scalars().all()]
            assert remaining == ["active_1"]

        # Transient OperationalError rollback & exhaustion check
        mock_db = AsyncMock(spec=AsyncSession)
        mock_db.bind = MagicMock()
        mock_db.bind.dialect = postgresql.dialect()
        mock_db.execute.side_effect = OperationalError("UPDATE", {}, Exception("transient lock"))
        limiter = StudentRateLimiter("err_test", limit=5, window_seconds=60)
        with pytest.raises(OperationalError):
            await limiter.consume_for_student(mock_db, "std_x", raise_on_limit=True)
        assert mock_db.rollback.await_count == 3

        await _assert_sqlite_clean(engine)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_postgresql_dialect_compilation_for_rate_limit_and_cleanup():
    mock_pg_db = AsyncMock(spec=AsyncSession)
    mock_pg_bind = MagicMock()
    mock_pg_bind.dialect = postgresql.dialect()
    mock_pg_db.bind = mock_pg_bind

    compiled_sql = []

    async def _capture(stmt, *args, **kwargs):
        sql = str(stmt.compile(dialect=postgresql.dialect()))
        compiled_sql.append(sql)
        res = MagicMock()
        res.one.return_value = (1, datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=60))
        res.rowcount = 2
        return res

    mock_pg_db.execute.side_effect = _capture

    sl = StudentRateLimiter("tutor_turn", limit=30, window_seconds=60)
    pq = ProviderQuotaLimiter("llm", limit=120, window_seconds=60)
    d1 = await sl.consume_for_student(mock_pg_db, "std_pg_1", raise_on_limit=False)
    d2 = await pq.check(mock_pg_db, raise_on_limit=False)
    pruned = await cleanup_expired_rate_limits(mock_pg_db)

    assert d1.allowed is True and d1.key == "tutor_turn:std:std_pg_1"
    assert d2.allowed is True and d2.key == "provider_quota:prov:llm"
    assert pruned == 2
    assert any("INSERT INTO rate_limit_records" in s and "ON CONFLICT (key) DO UPDATE" in s and "RETURNING" in s for s in compiled_sql)
    assert any("DELETE FROM rate_limit_records" in s for s in compiled_sql)
