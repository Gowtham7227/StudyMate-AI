"""
Phase 6.5A Step 1: Security & Configuration Remediation Verification Suite.

Deterministic offline tests covering:
- Cryptographic secret fail-fast and single shared key derivation (JWT + AES-GCM)
- JWT algorithm restriction strictly to HS256
- Production & staging configuration validation (ENVIRONMENT, SECRET_KEY, ALLOWED_ORIGINS, DATABASE_URL, selected AI credentials)
- Mock LLM / STT / TTS provider rejection in staging/production & local dev preservation
- WebSocket pre-accept Origin validation & rejection of query-string ?token=
- First-frame JSON authentication & opaque invalid-JWT/frame error responses
- Production CORS wildcard rejection and explicit methods/headers
- Configurable HTTP security headers (HSTS, X-Content-Type-Options, X-Frame-Options, Referrer-Policy, CSP)
- Error sanitization across audio.py and voice.py (zero raw exceptions/paths/tokens exposed)
"""

import base64
import datetime
import hashlib
import hmac
import json
import secrets
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import HTTPException, WebSocketDisconnect
from starlette.testclient import TestClient

from backend.app.api.security import create_access_token, decode_access_token, get_db
from backend.app.config import (
    ConfigurationError,
    get_allowed_origins,
    validate_config,
)
from backend.app.db.models.student import Student
from backend.app.main import app, create_app, lifespan
from backend.app.services.llm_service import get_llm_adapter
from backend.app.services.stt_service import GnaniPrismaAdapter
from backend.app.services.token_service import get_encryption_key
from backend.app.services.tts_service import GnaniTimbreAdapter
from backend.app.services.voice_contracts import (
    BaseSTTAdapter,
    BaseTTSAdapter,
    STTCapabilities,
    STTException,
    TTSCapabilities,
    TTSException,
)
from backend.app.services.voice_factory import get_stt_adapter, get_tts_adapter


def _set_valid_prod_env(monkeypatch, *, secret_key: str | None = None):
    strong_key = secret_key or f"ProdKey_{secrets.token_hex(24)}_Z!"
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("SECRET_KEY", strong_key)
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://tutor.example.com")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://user:pass@db.internal:5432/tutor")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy_gemini_non_live_key")
    monkeypatch.setenv("GNANI_API_KEY", "dummy_gnani_non_live_key")
    monkeypatch.delenv("MOCK_AI_SERVICES", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("STT_PROVIDER", raising=False)
    monkeypatch.delenv("TTS_PROVIDER", raising=False)
    return strong_key


# ============================================================================
# 1-5: Cryptographic Secrets, JWT HS256 Pinning & Production Config Fail-Fast
# ============================================================================


@pytest.mark.asyncio
async def test_missing_production_secret_key_blocks_startup(monkeypatch):
    _set_valid_prod_env(monkeypatch)
    monkeypatch.delenv("SECRET_KEY", raising=False)

    with pytest.raises(ConfigurationError) as exc_info:
        async with lifespan(app):
            pass

    assert "SECRET_KEY" in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_secret",
    [
        "insecure_dev_super_secret_key_change_in_production_32b",
        "insecure_dev_secret_key_32_bytes_len!",
        "short_secret",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "changeme_1234567890_changeme_1234567890",
    ],
)
@pytest.mark.asyncio
async def test_weak_or_default_secret_key_blocks_startup(monkeypatch, bad_secret):
    _set_valid_prod_env(monkeypatch, secret_key=bad_secret)

    with pytest.raises(ConfigurationError) as exc_info:
        async with lifespan(app):
            pass

    err_msg = str(exc_info.value)
    assert "SECRET_KEY" in err_msg
    # Never expose the secret value in exception messages
    assert bad_secret not in err_msg


def test_valid_strong_production_secret_passes_and_shares_key(monkeypatch):
    strong_secret = _set_valid_prod_env(monkeypatch)
    missing = validate_config(raise_error=True)
    assert missing == []

    # Verify JWT signing and refresh AES encryption derive from the exact same secret
    token, _ = create_access_token("std_key_parity")
    payload = decode_access_token(token)
    assert payload["sub"] == "std_key_parity"
    assert get_encryption_key() == hashlib.sha256(strong_secret.encode("utf-8")).digest()


@pytest.mark.parametrize("bad_alg", ["none", "HS384", "HS512", "RS256"])
def test_jwt_algorithm_strictly_restricted_to_hs256(monkeypatch, bad_alg):
    secret = f"AlgTestSecret_{secrets.token_hex(20)}"
    monkeypatch.setenv("SECRET_KEY", secret)

    now = int(datetime.datetime.now(datetime.timezone.utc).timestamp())
    header_b64 = base64.urlsafe_b64encode(
        json.dumps({"alg": bad_alg, "typ": "JWT"}).encode("utf-8")
    ).rstrip(b"=").decode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(
        json.dumps({"sub": "std_attacker", "jti": "j1", "exp": now + 600}).encode("utf-8")
    ).rstrip(b"=").decode("utf-8")

    # Even if signed with HS256 HMAC using the real key, header alg mismatch MUST be rejected
    signing_input = f"{header_b64}.{payload_b64}".encode("utf-8")
    sig_b64 = base64.urlsafe_b64encode(
        hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    ).rstrip(b"=").decode("utf-8")
    forged_token = f"{header_b64}.{payload_b64}.{sig_b64}"

    with pytest.raises(HTTPException) as exc_info:
        decode_access_token(forged_token)
    assert exc_info.value.status_code == 401
    assert "algorithm" in exc_info.value.detail.lower()


@pytest.mark.asyncio
async def test_missing_production_allowed_origins_blocks_startup(monkeypatch):
    _set_valid_prod_env(monkeypatch)
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)

    with pytest.raises(ConfigurationError) as cfg_exc:
        validate_config(raise_error=True)
    assert "ALLOWED_ORIGINS" in str(cfg_exc.value)

    # Empty ALLOWED_ORIGINS also blocks lifespan startup (does not silently inject dev origins)
    monkeypatch.setenv("ALLOWED_ORIGINS", "")
    with pytest.raises(ConfigurationError) as exc_info:
        async with lifespan(app):
            pass

    assert "ALLOWED_ORIGINS" in str(exc_info.value)


# ============================================================================
# 6-9: Mock Provider Guard in Staging/Production & Local Dev Preservation
# ============================================================================


@pytest.mark.parametrize("env_name", ["production", "prod", "staging"])
def test_mock_llm_provider_rejected_in_strict_env(monkeypatch, env_name):
    _set_valid_prod_env(monkeypatch)
    monkeypatch.setenv("ENVIRONMENT", env_name)
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    with pytest.raises(ConfigurationError, match="LLM"):
        validate_config(raise_error=True)

    with pytest.raises(ConfigurationError, match="Mock LLM"):
        get_llm_adapter("mock")


@pytest.mark.parametrize("env_name", ["production", "prod", "staging"])
def test_mock_stt_provider_rejected_in_strict_env(monkeypatch, env_name):
    _set_valid_prod_env(monkeypatch)
    monkeypatch.setenv("ENVIRONMENT", env_name)
    monkeypatch.setenv("STT_PROVIDER", "mock_stream")

    with pytest.raises(ConfigurationError, match="STT"):
        validate_config(raise_error=True)

    with pytest.raises(ConfigurationError, match="Mock STT"):
        get_stt_adapter("mock")


@pytest.mark.parametrize("env_name", ["production", "prod", "staging"])
def test_mock_tts_provider_rejected_in_strict_env(monkeypatch, env_name):
    _set_valid_prod_env(monkeypatch)
    monkeypatch.setenv("ENVIRONMENT", env_name)
    monkeypatch.setenv("TTS_PROVIDER", "mock_custom")

    with pytest.raises(ConfigurationError, match="TTS"):
        validate_config(raise_error=True)

    with pytest.raises(ConfigurationError, match="Mock TTS"):
        get_tts_adapter("mock_stream")


def test_local_development_mocks_still_work(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("STT_PROVIDER", "mock_stream")
    monkeypatch.setenv("TTS_PROVIDER", "mock_stream")

    # Selected providers are mock -> no external provider API keys required in dev
    assert validate_config(raise_error=True) == []
    assert get_llm_adapter("mock").supports_streaming is True
    assert get_stt_adapter("mock_stream").capabilities.supports_streaming is True
    assert get_tts_adapter("mock_stream").capabilities.supports_streaming is True


# ============================================================================
# 10-13: WebSocket Origin Hardening, Query Token Removal & Opaque Auth Errors
# ============================================================================


@pytest.fixture
def ws_test_client(db_session, monkeypatch, tmp_path):
    ws_db = tmp_path / "ws_sec_lifespan.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{ws_db}")

    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_websocket_disallowed_and_missing_origin_rejected_before_accept(db_session, ws_test_client):
    student = Student(
        id="std_ws_origin_sec",
        nickname="OriginStudent",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    # 1. Missing Origin rejected before accept
    with pytest.raises(WebSocketDisconnect) as exc_missing:
        with ws_test_client.websocket_connect("/api/v1/voice/stream") as ws:
            ws.send_json({"event_type": "auth", "token": token})
    assert exc_missing.value.code == 1008

    # 2. Disallowed Origin rejected before accept
    with pytest.raises(WebSocketDisconnect) as exc_evil:
        with ws_test_client.websocket_connect(
            "/api/v1/voice/stream",
            headers={"Origin": "https://evil-attacker.example.com"},
        ) as ws:
            ws.send_json({"event_type": "auth", "token": token})
    assert exc_evil.value.code == 1008


@pytest.mark.asyncio
async def test_websocket_query_string_jwt_rejected(db_session, ws_test_client):
    student = Student(
        id="std_ws_query_reject",
        nickname="QueryRejectStudent",
        education_level="school",
        grade_or_year=10,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with ws_test_client.websocket_connect(
            f"/api/v1/voice/stream?token={token}",
            headers={"Origin": "http://localhost:5173"},
        ) as ws:
            ws.receive_json()
    assert exc_info.value.code == 1008


@pytest.mark.asyncio
async def test_first_frame_auth_works_and_invalid_auth_errors_are_opaque(db_session, ws_test_client):
    student = Student(
        id="std_ws_first_frame_ok",
        nickname="FirstFrameStudent",
        education_level="school",
        grade_or_year=8,
        preferred_language="te-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    # Valid first-frame auth succeeds with explicit allowed Origin
    with ws_test_client.websocket_connect(
        "/api/v1/voice/stream",
        headers={"Origin": "http://localhost:5173"},
    ) as ws:
        ws.send_json({"event_type": "auth", "token": token, "session_id": "sess_hardened_1"})
        resp = ws.receive_json()
        assert resp["event_type"] == "auth_success"
        assert resp["student_id"] == student.id
        assert resp["session_id"] == "sess_hardened_1"

    # Malformed auth payload with secret-like field does not echo raw exception or pydantic internals
    with ws_test_client.websocket_connect(
        "/api/v1/voice/stream",
        headers={"Origin": "http://localhost:5173"},
    ) as ws_bad:
        ws_bad.send_text('{"event_type": "auth", "bad_secret_marker": "SECRET_VAL_XYZ"}')
        err_msg = ws_bad.receive_json()
        assert err_msg["event_type"] == "auth_error"
        assert "SECRET_VAL_XYZ" not in err_msg["message"]
        assert "ValidationError" not in err_msg["message"]
        assert "ref:" in err_msg["message"]


# ============================================================================
# 14-15: Production CORS Wildcard Rejection & Security Headers
# ============================================================================


def test_cors_production_rejects_wildcard_origins(monkeypatch):
    _set_valid_prod_env(monkeypatch)
    monkeypatch.setenv("ALLOWED_ORIGINS", "*")

    with pytest.raises(ConfigurationError, match="Wildcard"):
        get_allowed_origins()

    with pytest.raises(ConfigurationError, match="Wildcard"):
        create_app()


@pytest.mark.asyncio
async def test_security_headers_present_and_hsts_in_production(monkeypatch):
    _set_valid_prod_env(monkeypatch)
    prod_app = create_app()
    transport = httpx.ASGITransport(app=prod_app)

    async with httpx.AsyncClient(transport=transport, base_url="https://tutor.example.com") as ac:
        res = await ac.get("/api/v1/health")

    assert res.status_code == 200
    assert res.headers.get("x-content-type-options") == "nosniff"
    assert res.headers.get("x-frame-options") == "DENY"
    assert res.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    csp = res.headers.get("content-security-policy", "")
    assert "default-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "max-age=31536000" in res.headers.get("strict-transport-security", "")


# ============================================================================
# 16: Error Sanitization Across Audio REST & WebSocket Streaming Routes
# ============================================================================


@pytest.mark.asyncio
async def test_audio_route_raw_provider_exceptions_sanitized(client, db_session):
    student = Student(
        id="std_audio_sanitize",
        nickname="SanitizeStudent",
        education_level="school",
        grade_or_year=10,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    failing_tts = MagicMock()
    failing_tts.synthesize = AsyncMock(
        side_effect=RuntimeError("Internal upstream stack C:\\secrets\\gnani_key_LEAKED at https://10.0.1.9:9443")
    )
    app.state.tts_service = failing_tts

    resp = await client.post(
        "/api/v1/audio/synthesize",
        json={"text": "Hello student"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 502
    detail = resp.json()["detail"]
    assert "TTS synthesis failed" in detail
    assert "ref:" in detail
    assert "gnani_key_LEAKED" not in detail
    assert "10.0.1.9" not in detail
    assert "C:\\" not in detail


@pytest.mark.asyncio
async def test_voice_websocket_stt_and_tts_exceptions_sanitized(db_session, ws_test_client):
    student = Student(
        id="std_ws_err_sanitize",
        nickname="WSSanitizeStudent",
        education_level="school",
        grade_or_year=9,
        preferred_language="en-IN",
        recovery_code_hash="mock_hash",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    class LeakingSTT(BaseSTTAdapter):
        @property
        def provider_name(self) -> str:
            return "leaking_stt"

        @property
        def capabilities(self) -> STTCapabilities:
            return STTCapabilities(provider_name="leaking_stt", supported_languages=["en-IN"], supports_streaming=True)

        async def transcribe(self, audio_data, **kwargs):
            return ""

        async def stream_transcribe(self, audio_stream, **kwargs):
            async for _ in audio_stream:
                raise STTException("Upstream secret host https://internal-stt.corp:8443 token=abc123", provider="leaking_stt")
            if False:
                yield

    class LeakingTTS(BaseTTSAdapter):
        @property
        def provider_name(self) -> str:
            return "leaking_tts"

        @property
        def capabilities(self) -> TTSCapabilities:
            return TTSCapabilities(
                provider_name="leaking_tts",
                supported_languages=["en-IN"],
                supported_voices=["mock-voice"],
                supports_streaming=True,
            )

        async def synthesize(self, text, **kwargs):
            return b""

        async def stream_synthesize(self, text_stream, **kwargs):
            raise TTSException("Internal TTS trace /var/secret/tts.pem leaked_api_key=xyz", provider="leaking_tts")
            if False:
                yield

    app.state.stt_service = LeakingSTT()
    app.state.tts_service = LeakingTTS()

    with ws_test_client.websocket_connect(
        "/api/v1/voice/stream",
        headers={"Origin": "http://localhost:5173"},
    ) as ws:
        ws.send_json({"event_type": "auth", "token": token})
        assert ws.receive_json()["event_type"] == "auth_success"

        # 1. STT provider exception sanitized
        ws.send_json({"event_type": "start_turn", "turn_id": "t_stt_leak", "session_id": "s_leak"})
        ws.send_bytes(b"\x00" * 512)
        stt_err = ws.receive_json()
        assert stt_err["event_type"] == "stt_error"
        assert "internal-stt.corp" not in stt_err["message"]
        assert "abc123" not in stt_err["message"]
        assert "ref:" in stt_err["message"]

        # 2. TTS provider exception sanitized
        ws.send_json({"event_type": "client_synthesize", "turn_id": "t_tts_leak", "session_id": "s_leak", "text": "Test"})
        tts_err = ws.receive_json()
        assert tts_err["event_type"] == "tts_chunk_failed"
        assert "/var/secret" not in tts_err["message"]
        assert "leaked_api_key" not in tts_err["message"]
        assert "ref:" in tts_err["message"]
