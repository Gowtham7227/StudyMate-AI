"""
Phase 6.5E — Step 2: Server-Level Graceful WebSocket Shutdown Tests.

Deterministic offline tests covering:
1. SIGTERM handler (`GracefulVoiceServer.handle_exit` & `install_sigterm_hook`) marks shutdown state.
2. `GracefulVoiceServer.shutdown()` drains active WebSockets BEFORE `uvicorn.Server.shutdown()`.
3. New `/api/v1/voice/stream` handshakes are rejected with `WS_1001_GOING_AWAY` during shutdown.
4. Active connected WebSockets receive close code `1001`, blocked `receive()` unblocks immediately,
   in-flight shielded cognitive DB commits complete, and `VoiceSessionCoordinator` leases release.
5. Shutdown drain respects bounded timeout and does not hang indefinitely.
6. Fresh application lifecycle & repeated `lifespan(app)` cycles leave zero stale shutdown state.
7. Normal WebSocket auth and ping/pong remain unaffected.
"""

from __future__ import annotations

import asyncio
import json
import signal
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import status
from starlette.testclient import TestClient
from starlette.websockets import WebSocketState
import uvicorn

from backend.app.api.routes import voice as voice_route
from backend.app.api.security import create_access_token, get_db
from backend.app.db.init_db import init_db
from backend.app.db.models.conversation import ConversationSession, ConversationTurn
from backend.app.db.models.student import Student
from backend.app.main import app, lifespan
from backend.app.server import GracefulVoiceServer, build_uvicorn_config
from backend.app.services.llm_service import MockStreamingLLMAdapter
from backend.app.services.shutdown import (
    ShutdownCoordinator,
    get_shutdown_coordinator,
    install_sigterm_hook,
    restore_signal_hooks,
)
from backend.app.services.tts_service import MockStreamingTTSAdapter
from backend.app.services.voice_coordinator import LocalVoiceSessionCoordinator


def _make_fake_streaming_websocket(*, app_state: SimpleNamespace):
    """Create a realistic async WebSocket test double with queue-backed receive()."""
    inbound_queue: asyncio.Queue = asyncio.Queue()
    sent_texts = []
    close_calls = []

    ws = MagicMock()
    ws.client_state = WebSocketState.CONNECTED
    ws.application_state = WebSocketState.CONNECTED
    ws.headers = {"origin": "http://localhost:5173"}
    ws.query_params = {}
    ws.client = SimpleNamespace(host="127.0.0.1", port=54321)
    ws.app = SimpleNamespace(state=app_state)

    async def _accept():
        return None

    async def _receive():
        return await inbound_queue.get()

    async def _send_text(data: str):
        sent_texts.append(json.loads(data))

    async def _send_bytes(data: bytes):
        return None

    async def _close(code: int = 1000, reason: str = ""):
        close_calls.append((code, reason))
        ws.client_state = WebSocketState.DISCONNECTED
        ws.application_state = WebSocketState.DISCONNECTED

    ws.accept = AsyncMock(side_effect=_accept)
    ws.receive = AsyncMock(side_effect=_receive)
    ws.send_text = AsyncMock(side_effect=_send_text)
    ws.send_bytes = AsyncMock(side_effect=_send_bytes)
    ws.close = AsyncMock(side_effect=_close)
    ws._inbound_queue = inbound_queue
    ws._sent_texts = sent_texts
    ws._close_calls = close_calls
    return ws


# ============================================================================
# 1. Server-Level SIGTERM Signaling & Drain Ordering
# ============================================================================


def test_graceful_voice_server_sigterm_marks_coordinator_and_wraps_handle_exit():
    coord = get_shutdown_coordinator()
    coord.end_lifecycle()
    assert coord.is_shutting_down() is False

    cfg = build_uvicorn_config(
        app="backend.app.main:app",
        host="127.0.0.1",
        port=8000,
        workers=1,
        timeout_graceful_shutdown=15,
    )
    server = GracefulVoiceServer(config=cfg)
    assert server.should_exit is False

    sigterm = getattr(signal, "SIGTERM", signal.SIGINT)
    try:
        server.handle_exit(sigterm, None)
        assert coord.is_shutting_down() is True
        assert server.should_exit is True
    finally:
        coord.end_lifecycle()


def test_sigterm_wrapper_hook_marks_shutdown_and_forwards_to_previous_handler():
    coord = ShutdownCoordinator(default_timeout_seconds=5.0)
    coord.begin_lifecycle()
    called = []

    sigterm = getattr(signal, "SIGTERM", None)
    if sigterm is None:
        pytest.skip("SIGTERM unavailable on platform")

    orig = signal.getsignal(sigterm)
    try:
        signal.signal(sigterm, lambda s, f: called.append(s))
        saved = install_sigterm_hook(coord)
        assert sigterm in saved

        signal.raise_signal(sigterm)
        assert coord.is_shutting_down() is True
        assert called == [sigterm]

        restore_signal_hooks(saved)
        assert signal.getsignal(sigterm) is not None
    finally:
        signal.signal(sigterm, orig)
        coord.end_lifecycle()


@pytest.mark.asyncio
async def test_graceful_voice_server_shutdown_drains_before_super_shutdown():
    coord = get_shutdown_coordinator()
    coord.end_lifecycle()
    order = []

    async def _fake_drain(timeout: float) -> int:
        order.append(("drain", round(timeout, 2)))
        return 1

    coord.register_drain_handler(_fake_drain)
    coord.begin_lifecycle(drain_timeout=10.0)

    cfg = build_uvicorn_config(timeout_graceful_shutdown=10)
    server = GracefulVoiceServer(config=cfg)

    async def _fake_super_shutdown(self, sockets=None):
        order.append(("super_shutdown", None))

    try:
        with patch.object(uvicorn.Server, "shutdown", new=_fake_super_shutdown):
            await server.shutdown()

        assert order[0][0] == "drain"
        assert order[1][0] == "super_shutdown"
        assert coord.is_shutting_down() is True
    finally:
        coord.unregister_drain_handler(_fake_drain)
        coord.end_lifecycle()
        # Re-register default voice drain handler cleanly
        coord.register_drain_handler(voice_route.drain_active_voice_sessions)


# ============================================================================
# 2. New Handshake Rejection (WS_1001_GOING_AWAY) During Shutdown
# ============================================================================


@pytest.mark.asyncio
async def test_new_voice_handshake_rejected_with_1001_during_shutdown(db_session):
    coord = get_shutdown_coordinator()
    coord.begin_lifecycle()
    coord.mark_shutting_down(reason="sigterm", schedule_drain=False)

    ws = _make_fake_streaming_websocket(app_state=SimpleNamespace())
    try:
        await voice_route.voice_stream_endpoint(ws, db=db_session)
        assert ws.accept.await_count == 0
        assert ws._close_calls == [(status.WS_1001_GOING_AWAY, "Server shutting down")]
    finally:
        coord.end_lifecycle()


# ============================================================================
# 3. Active Session 1001 Close, Unblocked receive(), Shielded Commit & Lease Release
# ============================================================================


@pytest.mark.asyncio
async def test_active_ws_receives_1001_releases_receive_finishes_shielded_commit_and_leases(
    db_session, monkeypatch
):
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    coord = get_shutdown_coordinator()
    coord.register_drain_handler(voice_route.drain_active_voice_sessions)
    coord.begin_lifecycle(loop=asyncio.get_running_loop(), drain_timeout=5.0)

    student = Student(
        id="std_ws_drain",
        nickname="DrainStudent",
        education_level="school",
        grade_or_year=10,
        preferred_language="en-IN",
        recovery_code_hash="hash",
    )
    sess = ConversationSession(
        id="sess_ws_drain",
        student_id=student.id,
        active_subject="Physics",
        active_topic="Gravity",
    )
    db_session.add_all([student, sess])
    await db_session.commit()
    token, _ = create_access_token(student.id)

    real_maker = async_sessionmaker(db_session.bind, class_=AsyncSession, expire_on_commit=False)
    voice_coord = LocalVoiceSessionCoordinator()
    commit_started = asyncio.Event()
    commit_finished = asyncio.Event()
    orig_commit = voice_route.commit_cognitive_turn_atomic

    async def _slow_shielded_commit(*args, **kwargs):
        commit_started.set()
        await asyncio.sleep(0.15)
        res = await orig_commit(*args, **kwargs)
        commit_finished.set()
        return res

    app_state = SimpleNamespace(
        voice_coordinator=voice_coord,
        llm_service=MockStreamingLLMAdapter(chunks=["Gravity pulls masses together."]),
        stt_service=MagicMock(),
        tts_service=MockStreamingTTSAdapter(chunk_duration_ms=5.0),
    )
    ws = _make_fake_streaming_websocket(app_state=app_state)

    try:
        with (
            patch.object(voice_route, "async_session_maker", real_maker),
            patch.object(voice_route, "commit_cognitive_turn_atomic", side_effect=_slow_shielded_commit),
        ):
            endpoint_task = asyncio.create_task(voice_route.voice_stream_endpoint(ws, db=db_session))

            # Authenticate session
            await ws._inbound_queue.put({"type": "websocket.receive", "text": json.dumps({"event_type": "auth", "token": token, "session_id": sess.id})})
            for _ in range(50):
                if any(ev.get("event_type") == "auth_success" for ev in ws._sent_texts):
                    break
                await asyncio.sleep(0.01)
            assert any(ev.get("event_type") == "auth_success" for ev in ws._sent_texts)

            # Confirm lease is actively held before shutdown
            competing_lease = await voice_coord.acquire_lease(student.id, sess.id)
            assert competing_lease is None

            # Start an in-flight cognitive turn whose shielded DB commit takes ~150ms
            turn_task = asyncio.create_task(
                voice_route._execute_cognitive_turn(
                    student_id=student.id,
                    session_id=sess.id,
                    turn_id="turn_drain_1",
                    turn_gen_id=1,
                    user_message="Explain gravity",
                    websocket=ws,
                    tts_adapter=app_state.tts_service,
                    llm_service=app_state.llm_service,
                    get_active_turn_fn=lambda: "turn_drain_1",
                    get_active_gen_fn=lambda: 1,
                    tts_out_queue=asyncio.Queue(maxsize=10),
                    start_tts_sender_fn=lambda: None,
                    coordinator=voice_coord,
                )
            )
            # Wait until cognitive turn actually enters the shielded DB commit boundary
            await asyncio.wait_for(commit_started.wait(), timeout=3.0)

            # endpoint_task is currently blocked inside websocket.receive()
            assert not endpoint_task.done()

            # Trigger server shutdown drain while endpoint_task is blocked on receive()
            closed_count = await coord.initiate_drain(timeout=5.0)
            assert closed_count == 1
            assert (status.WS_1001_GOING_AWAY, "Server shutting down") in ws._close_calls

            # Blocked receive() released and endpoint cleanup completed
            await asyncio.wait_for(endpoint_task, timeout=2.0)

            # Cancelling turn_task during drain MUST still allow the shielded DB commit to finish
            if not turn_task.done():
                turn_task.cancel()
            await asyncio.gather(turn_task, return_exceptions=True)
            assert commit_finished.is_set()

            # Verify ConversationTurn row actually persisted
            async with real_maker() as verify_sess:
                from sqlalchemy import select
                rows = (await verify_sess.execute(select(ConversationTurn).where(ConversationTurn.session_id == sess.id))).scalars().all()
                assert len(rows) == 1

            # Verify coordinator lease was released cleanly during session finally cleanup
            reacquired = await voice_coord.acquire_lease(student.id, sess.id)
            assert reacquired is not None
            await voice_coord.release_lease(reacquired)
    finally:
        coord.end_lifecycle()


# ============================================================================
# 4. Bounded Shutdown Drain Timeout & Clean Repeated Lifecycles
# ============================================================================


@pytest.mark.asyncio
async def test_drain_respects_bounded_timeout_for_stuck_handler():
    coord = ShutdownCoordinator(default_timeout_seconds=0.2)
    coord.begin_lifecycle()

    async def _stuck_drain(_budget: float) -> int:
        await asyncio.sleep(5.0)
        return 0

    coord.register_drain_handler(_stuck_drain)
    t0 = time.monotonic()
    closed = await coord.initiate_drain(timeout=0.2)
    elapsed = time.monotonic() - t0
    assert closed == 0
    assert elapsed < 1.0
    coord.end_lifecycle()


@pytest.mark.asyncio
async def test_fresh_lifespan_resets_stale_shutdown_state_and_preserves_normal_ws(
    monkeypatch, tmp_path, db_session
):
    db_file = tmp_path / "fresh_lifecycle.db"
    db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"

    from sqlalchemy.ext.asyncio import create_async_engine

    eng = create_async_engine(db_url, connect_args={"check_same_thread": False})
    await init_db(target_engine=eng)
    await eng.dispose()

    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy_gemini_non_live")
    monkeypatch.setenv("GNANI_API_KEY", "dummy_gnani_non_live")
    monkeypatch.setenv("AUDIO_STORAGE_DIR", str(tmp_path / "audio"))
    monkeypatch.setenv("TTS_TEMP_STORAGE_DIR", str(tmp_path / "tts_tmp"))
    monkeypatch.delenv("MOCK_AI_SERVICES", raising=False)

    coord = get_shutdown_coordinator()
    # Simulate stale shutdown before lifecycle begins
    coord.mark_shutting_down(reason="stale_test", schedule_drain=False)
    assert coord.is_shutting_down() is True

    async with lifespan(app):
        # Fresh lifecycle clears stale shutdown state immediately
        assert coord.is_shutting_down() is False

    # Normal lifespan exit leaves zero stale shutdown state for subsequent tests
    assert coord.is_shutting_down() is False

    # Repeated lifecycle + normal WebSocket auth & ping/pong work cleanly
    student = Student(
        id="std_ws_normal",
        nickname="NormalWS",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash="hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    async def _override_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    try:
        with TestClient(app) as tc:
            with tc.websocket_connect(
                "/api/v1/voice/stream",
                headers={"Origin": "http://localhost:5173"},
            ) as ws:
                ws.send_json({"event_type": "auth", "token": token})
                auth_ev = ws.receive_json()
                assert auth_ev["event_type"] == "auth_success"

                ws.send_json({"event_type": "ping"})
                pong_ev = ws.receive_json()
                assert pong_ev["event_type"] == "pong"
        assert coord.is_shutting_down() is False
    finally:
        app.dependency_overrides.clear()


# ============================================================================
# 5. Server Entrypoint Config, Worker Selection & Non-Duplicate SIGTERM Hook
# ============================================================================


def test_build_uvicorn_config_honors_container_and_compose_env_vars(monkeypatch):
    for var in (
        "UVICORN_HOST",
        "UVICORN_PORT",
        "UVICORN_WORKERS",
        "FORWARDED_ALLOW_IPS",
        "UVICORN_GRACEFUL_SHUTDOWN_SECONDS",
    ):
        monkeypatch.delenv(var, raising=False)

    default_cfg = build_uvicorn_config()
    assert default_cfg.app == "backend.app.main:app"
    assert default_cfg.host == "0.0.0.0"
    assert default_cfg.port == 8000
    assert default_cfg.workers == 1
    assert default_cfg.proxy_headers is True
    assert default_cfg.forwarded_allow_ips == "127.0.0.1"
    assert default_cfg.timeout_graceful_shutdown == 30

    monkeypatch.setenv("UVICORN_HOST", "127.0.0.1")
    monkeypatch.setenv("UVICORN_PORT", "8088")
    monkeypatch.setenv("UVICORN_WORKERS", "2")
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "172.16.0.0/12,10.0.0.0/8")
    monkeypatch.setenv("UVICORN_GRACEFUL_SHUTDOWN_SECONDS", "45")

    custom_cfg = build_uvicorn_config()
    assert custom_cfg.host == "127.0.0.1"
    assert custom_cfg.port == 8088
    assert custom_cfg.workers == 2
    assert custom_cfg.proxy_headers is True
    assert custom_cfg.forwarded_allow_ips == "172.16.0.0/12,10.0.0.0/8"
    assert custom_cfg.timeout_graceful_shutdown == 45


def test_run_server_uses_graceful_voice_server_and_skips_duplicate_sigterm_hook(monkeypatch):
    import backend.app.server as server_mod

    run_calls = []
    mp_calls = []

    with patch.object(server_mod.GracefulVoiceServer, "run", lambda self: run_calls.append(self)):
        cfg_single = build_uvicorn_config(workers=1)
        server_mod.run_server(cfg_single)
    assert len(run_calls) == 1
    assert isinstance(run_calls[0], GracefulVoiceServer)
    assert run_calls[0].config is cfg_single

    fake_sock = MagicMock()
    with (
        patch.object(uvicorn.Config, "bind_socket", return_value=fake_sock),
        patch.object(server_mod._GracefulMultiprocess, "run", lambda self: mp_calls.append(self)),
    ):
        cfg_multi = build_uvicorn_config(workers=2)
        server_mod.run_server(cfg_multi)
    assert len(mp_calls) == 1
    assert mp_calls[0].sockets == [fake_sock]

    # When GracefulVoiceServer.handle_exit is already installed on SIGTERM,
    # install_sigterm_hook MUST NOT install a duplicate wrapper.
    sigterm = getattr(signal, "SIGTERM", None)
    if sigterm is not None:
        orig_handler = signal.getsignal(sigterm)
        srv = GracefulVoiceServer(config=build_uvicorn_config(workers=1))
        try:
            signal.signal(sigterm, srv.handle_exit)
            installed = install_sigterm_hook()
            assert installed == {}
            assert signal.getsignal(sigterm) == srv.handle_exit
        finally:
            signal.signal(sigterm, orig_handler)


@pytest.mark.asyncio
async def test_cancelled_ws_cleanup_and_stale_entries_do_not_leak_or_double_count(db_session):
    """
    Regression test for CI Batch 1 failure:
    1. Cancelling `voice_stream_endpoint` while `release_lease` awaits inside `finally:`
       must still remove the connection from `_active_voice_connections` and `_active_voice_sessions`.
    2. Stale/disconnected entries in `_active_voice_connections` are pruned and never counted
       by `drain_active_voice_sessions()` or `initiate_drain()`.
    3. Duplicate `register_drain_handler()` calls and repeated `drain_active_voice_sessions()`
       calls never close or count an active connection twice.
    """
    coord = get_shutdown_coordinator()
    coord.register_drain_handler(voice_route.drain_active_voice_sessions)
    coord.register_drain_handler(voice_route.drain_active_voice_sessions)
    coord.begin_lifecycle(loop=asyncio.get_running_loop(), drain_timeout=5.0)

    student = Student(
        id="std_ws_cancel_leak",
        nickname="CancelLeakStudent",
        education_level="school",
        grade_or_year=10,
        preferred_language="en-IN",
        recovery_code_hash="hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    release_blocked = asyncio.Event()

    class _SlowReleaseCoordinator(LocalVoiceSessionCoordinator):
        async def release_lease(self, lease):
            release_blocked.set()
            await asyncio.sleep(5.0)
            return await super().release_lease(lease)

    slow_coord = _SlowReleaseCoordinator()
    ws_cancelled = _make_fake_streaming_websocket(
        app_state=SimpleNamespace(voice_coordinator=slow_coord)
    )
    ws_stale = _make_fake_streaming_websocket(app_state=SimpleNamespace())
    ws_stale.client_state = WebSocketState.DISCONNECTED
    ws_live = _make_fake_streaming_websocket(
        app_state=SimpleNamespace(voice_coordinator=LocalVoiceSessionCoordinator())
    )

    ep_cancelled = None
    ep_live = None
    try:
        # 1. Authenticate ws_cancelled, then cancel endpoint_task while release_lease awaits
        ep_cancelled = asyncio.create_task(voice_route.voice_stream_endpoint(ws_cancelled, db=db_session))
        await ws_cancelled._inbound_queue.put(
            {"type": "websocket.receive", "text": json.dumps({"event_type": "auth", "token": token, "session_id": "sess_cancel_1"})}
        )
        for _ in range(50):
            if any(ev.get("event_type") == "auth_success" for ev in ws_cancelled._sent_texts):
                break
            await asyncio.sleep(0.01)
        assert any(ev.get("event_type") == "auth_success" for ev in ws_cancelled._sent_texts)

        # Trigger disconnect so finally runs slow release_lease, then cancel while awaiting inside finally
        await ws_cancelled._inbound_queue.put({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(release_blocked.wait(), timeout=2.0)
        ep_cancelled.cancel()
        await asyncio.gather(ep_cancelled, return_exceptions=True)

        assert ws_cancelled not in voice_route._active_voice_connections
        assert (student.id, "sess_cancel_1") not in voice_route._active_voice_sessions

        # 2. Inject a stale disconnected entry plus 1 live connected session
        stale_entry = voice_route._ActiveVoiceConnection(
            websocket=ws_stale,
            shutdown_event=asyncio.Event(),
            done_event=asyncio.Event(),
        )
        with voice_route._connections_lock:
            voice_route._active_voice_connections[ws_stale] = stale_entry

        ep_live = asyncio.create_task(voice_route.voice_stream_endpoint(ws_live, db=db_session))
        await ws_live._inbound_queue.put(
            {"type": "websocket.receive", "text": json.dumps({"event_type": "auth", "token": token, "session_id": "sess_live_1"})}
        )
        for _ in range(50):
            if any(ev.get("event_type") == "auth_success" for ev in ws_live._sent_texts):
                break
            await asyncio.sleep(0.01)
        assert any(ev.get("event_type") == "auth_success" for ev in ws_live._sent_texts)

        closed_count = await coord.initiate_drain(timeout=5.0)
        assert closed_count == 1
        assert ws_live._close_calls == [(status.WS_1001_GOING_AWAY, "Server shutting down")]
        assert ws_stale._close_calls == []
        assert ws_stale not in voice_route._active_voice_connections

        await asyncio.wait_for(ep_live, timeout=2.0)
        assert await voice_route.drain_active_voice_sessions(timeout=1.0) == 0
    finally:
        pending_ep = [t for t in (ep_cancelled, ep_live) if t is not None and not t.done()]
        for task in pending_ep:
            task.cancel()
        if pending_ep:
            await asyncio.gather(*pending_ep, return_exceptions=True)
        with voice_route._connections_lock:
            voice_route._active_voice_connections.pop(ws_stale, None)
            voice_route._active_voice_connections.pop(ws_cancelled, None)
            voice_route._active_voice_connections.pop(ws_live, None)
            for sid, sock in (("sess_cancel_1", ws_cancelled), ("sess_live_1", ws_live)):
                if voice_route._active_voice_sessions.get((student.id, sid)) is sock:
                    voice_route._active_voice_sessions.pop((student.id, sid), None)
        coord.end_lifecycle()
