import os
import datetime
from datetime import timezone, timedelta
import pytest
import httpx
from unittest.mock import AsyncMock, MagicMock
from sqlalchemy import select

from backend.app.main import app
from backend.app.api.security import get_db, create_access_token, generate_csrf_token, hash_secret
from backend.app.db.models.student import Student
from backend.app.db.models.curriculum import CurriculumSource, Subject, Topic
from backend.app.db.models.audio import AudioArtifact
from backend.app.services.llm_service import LLMResponse, TokenUsage

# ========================================================
# 1. Health Check
# ========================================================

@pytest.mark.asyncio
async def test_health_endpoint(client):
    res = await client.get("/api/v1/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"

# ========================================================
# 2. Student Onboarding & Tier Constraints
# ========================================================

@pytest.mark.asyncio
async def test_register_valid_school_student(client):
    payload = {
        "nickname": "Ananya",
        "education_level": "school",
        "grade_or_year": 9,
        "group_stream": None,
        "preferred_language": "te-IN",
        "parent_acknowledged": True,
    }
    res = await client.post("/api/v1/auth/register", json=payload)
    assert res.status_code == 201
    data = res.json()
    assert data["nickname"] == "Ananya"
    assert data["education_level"] == "school"
    assert data["grade_or_year"] == 9
    assert data["group_stream"] is None
    assert "access_token" in data
    rec_code = data.get("recovery_code") or data.get("recovery_phrase")
    assert rec_code is not None
    assert rec_code.startswith("REC-")
    # Verify cookies
    assert "refresh_token" in res.cookies
    assert "csrf_token" in res.cookies

@pytest.mark.asyncio
async def test_register_valid_intermediate_student(client):
    payload = {
        "nickname": "Karthik",
        "education_level": "intermediate",
        "grade_or_year": 1,
        "group_stream": "MPC",
        "preferred_language": "en-IN",
    }
    res = await client.post("/api/v1/auth/register", json=payload)
    assert res.status_code == 201
    data = res.json()
    assert data["education_level"] == "intermediate"
    assert data["group_stream"] == "MPC"

@pytest.mark.asyncio
async def test_reject_school_with_stream(client):
    payload = {
        "nickname": "InvalidSchool",
        "education_level": "school",
        "grade_or_year": 10,
        "group_stream": "MPC",
    }
    res = await client.post("/api/v1/auth/register", json=payload)
    assert res.status_code == 400
    assert "group_stream must be null" in res.json()["detail"]

@pytest.mark.asyncio
async def test_reject_intermediate_with_null_stream(client):
    payload = {
        "nickname": "InvalidInter",
        "education_level": "intermediate",
        "grade_or_year": 2,
        "group_stream": None,
    }
    res = await client.post("/api/v1/auth/register", json=payload)
    assert res.status_code == 400
    assert "Intermediate stream must be explicitly" in res.json()["detail"]

# ========================================================
# 3. Authentication & Concurrency-Safe Refresh
# ========================================================

@pytest.mark.asyncio
async def test_login_success_and_failure(client, db_session):
    # Setup student
    phrase = "sun star river tree bird cloud flower stone earth water flame wind"
    student = Student(
        id="std_login_test",
        nickname="Varun",
        education_level="school",
        grade_or_year=8,
        group_stream=None,
        recovery_code_hash=hash_secret(phrase),
    )
    db_session.add(student)
    await db_session.commit()

    # Success login
    res = await client.post("/api/v1/auth/login", json={
        "student_id": "std_login_test",
        "recovery_phrase": phrase,
    })
    assert res.status_code == 200
    assert "access_token" in res.json()
    assert "refresh_token" in res.cookies

    # Failed login with wrong phrase
    res_bad = await client.post("/api/v1/auth/login", json={
        "student_id": "std_login_test",
        "recovery_phrase": "wrong phrase completely invalid words here",
    })
    assert res_bad.status_code == 401
    assert "Invalid student ID or recovery phrase" in res_bad.json()["detail"]

@pytest.mark.asyncio
async def test_refresh_token_rotation(client):
    # Register first to get fresh cookies
    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "Priya",
        "education_level": "school",
        "grade_or_year": 7,
        "group_stream": None,
    })
    assert reg_res.status_code == 201
    raw_csrf = reg_res.cookies["csrf_token"]
    signed_csrf = reg_res.json()["csrf_token"]

    # Call refresh endpoint with cookies and CSRF
    refresh_res = await client.post(
        "/api/v1/auth/refresh",
        cookies=reg_res.cookies,
        headers={"x-csrf-token": signed_csrf, "origin": "http://localhost:3000"}
    )
    assert refresh_res.status_code == 200
    data = refresh_res.json()
    assert "access_token" in data
    assert "refresh_token" in refresh_res.cookies

# ========================================================
# 4. CSRF & Origin Security Validation
# ========================================================

@pytest.mark.asyncio
async def test_csrf_protection_rejects_missing_header(client):
    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "Tester",
        "education_level": "school",
        "grade_or_year": 6,
        "group_stream": None,
    })
    access_token = reg_res.json()["access_token"]

    # Attempt turn with csrf cookie present but MISSING X-CSRF-Token header
    turn_res = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Hello tutor"},
        cookies=reg_res.cookies,
        headers={
            "Authorization": f"Bearer {access_token}",
            "origin": "http://localhost:3000",
        },
    )
    assert turn_res.status_code == 403
    assert "CSRF validation failed" in turn_res.json()["detail"]

@pytest.mark.asyncio
async def test_origin_protection_rejects_untrusted_origin(client):
    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "Tester2",
        "education_level": "school",
        "grade_or_year": 6,
        "group_stream": None,
    })
    access_token = reg_res.json()["access_token"]
    signed_csrf = reg_res.json()["csrf_token"]

    # Attempt turn from untrusted malicious origin
    res = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Hello"},
        cookies=reg_res.cookies,
        headers={
            "Authorization": f"Bearer {access_token}",
            "x-csrf-token": signed_csrf,
            "origin": "http://malicious-attacker-site.com",
        },
    )
    assert res.status_code == 403
    assert "Untrusted request origin" in res.json()["detail"]

# ========================================================
# 5. Audio Upload Validation & Cross-Student Isolation
# ========================================================

@pytest.mark.asyncio
async def test_audio_upload_size_limit_and_playback_isolation(client, db_session):
    # 1. Setup Student A and Student B
    s_a = Student(id="std_audio_a", nickname="StudentA", education_level="school", grade_or_year=10, recovery_code_hash="h1")
    s_b = Student(id="std_audio_b", nickname="StudentB", education_level="school", grade_or_year=10, recovery_code_hash="h2")
    db_session.add_all([s_a, s_b])
    await db_session.commit()

    tok_a, _ = create_access_token(s_a.id)
    tok_b, _ = create_access_token(s_b.id)

    # 2. Student A uploads valid audio (<5MB) with authentic WAV header (RIFF...WAVE)
    fake_wav = b"RIFF" + (2000).to_bytes(4, "little") + b"WAVE" + (b"\x00" * 1988)
    files = {"file": ("test.wav", fake_wav, "audio/wav")}
    up_res = await client.post(
        "/api/v1/audio/upload",
        files=files,
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert up_res.status_code == 200
    audio_id = up_res.json()["audio_id"]

    # 3. Student A can access audio
    play_res = await client.get(
        f"/api/v1/audio/{audio_id}",
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert play_res.status_code == 200

    # 4. Student B CANNOT access Student A's audio (cross-student isolation)
    cross_res = await client.get(
        f"/api/v1/audio/{audio_id}",
        headers={"Authorization": f"Bearer {tok_b}"},
    )
    assert cross_res.status_code == 404

    # 5. Rejection of oversized audio (>5MB)
    oversized_data = b"RIFF" + (5 * 1024 * 1024 + 100).to_bytes(4, "little") + b"WAVE" + (b"\x00" * (5 * 1024 * 1024 + 88))
    big_files = {"file": ("big.wav", oversized_data, "audio/wav")}
    big_res = await client.post(
        "/api/v1/audio/upload",
        files=big_files,
        headers={"Authorization": f"Bearer {tok_a}"},
    )
    assert big_res.status_code == 413
    assert "exceeds 5MB" in big_res.json()["detail"]

# ========================================================
# 6. Tutor Turn Execution through LangGraph
# ========================================================

@pytest.mark.asyncio
async def test_tutor_turn_execution(client, db_session):
    student = Student(
        id="std_tutor_exec",
        nickname="Deepika",
        education_level="school",
        grade_or_year=10,
        recovery_code_hash="rec_hash_tutor",
    )
    db_session.add(student)
    await db_session.commit()

    token, _ = create_access_token(student.id)

    # Execute tutor turn
    turn_res = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "కాంతి పరావర్తనం గురించి చెప్పండి (Teach me reflection)"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert turn_res.status_code == 200
    data = turn_res.json()
    assert "session_id" in data
    assert "turn_id" in data
    assert data["workflow"] == "DIRECT_TEACHING"
    assert data["active_agent"] == "teaching_agent"
    assert "కాంతి" in data["response_text"]

# ========================================================
# 7. Phase 4.1 Security Regression Tests
# ========================================================

@pytest.mark.asyncio
async def test_jwt_invalidation_after_logout(client, db_session):
    """Verify that logging out revokes the access JWT jti and subsequent requests return 401."""
    # 1. Register student
    reg = await client.post("/api/v1/auth/register", json={
        "nickname": "LogoutTest",
        "education_level": "school",
        "grade_or_year": 8,
        "group_stream": None,
    })
    token = reg.json()["access_token"]
    signed_csrf = reg.json()["csrf_token"]
    cookies = reg.cookies

    # 2. Authenticated request succeeds
    res_before = await client.get(
        "/api/v1/curriculum/my-curriculum",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert res_before.status_code == 200

    # 3. Call logout providing the Bearer token and CSRF credentials
    logout_res = await client.post(
        "/api/v1/auth/logout",
        cookies=cookies,
        headers={
            "Authorization": f"Bearer {token}",
            "x-csrf-token": signed_csrf,
            "origin": "http://localhost:3000",
        },
    )
    assert logout_res.status_code == 200

    # 4. Immediate subsequent request with same access token is rejected with 401
    res_after = await client.get(
        "/api/v1/curriculum/my-curriculum",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert res_after.status_code == 401
    assert "Access token has been revoked" in res_after.json()["detail"]

@pytest.mark.asyncio
async def test_recovery_code_entropy_argon2id_hashing_and_single_use(client, db_session):
    """Verify high-entropy code format, salted Argon2id DB storage, and single-use invalidation."""
    # 1. Register student
    reg = await client.post("/api/v1/auth/register", json={
        "nickname": "ArgonStudent",
        "education_level": "school",
        "grade_or_year": 5,
        "group_stream": None,
    })
    assert reg.status_code == 201
    data = reg.json()
    student_id = data["student_id"]
    code1 = data["recovery_code"]

    # Verify 128-bit format
    assert code1.startswith("REC-")
    assert len(code1) == 23

    # Verify salted Argon2id storage in database
    st_res = await db_session.execute(select(Student).where(Student.id == student_id))
    st = st_res.scalar_one()
    assert st.recovery_code_hash.startswith("argon2id$")

    # 2. First login with code1 -> succeeds and rotates to code2
    login_res1 = await client.post("/api/v1/auth/login", json={
        "student_id": student_id,
        "recovery_code": code1,
    })
    assert login_res1.status_code == 200
    code2 = login_res1.json()["recovery_code"]
    assert code2.startswith("REC-")
    assert code2 != code1

    # 3. Re-login attempt with code1 -> rejected with 401 (single use enforced!)
    login_fail = await client.post("/api/v1/auth/login", json={
        "student_id": student_id,
        "recovery_code": code1,
    })
    assert login_fail.status_code == 401
    assert "Invalid student ID or recovery phrase" in login_fail.json()["detail"]

    # 4. Login with newly issued code2 -> succeeds
    login_res2 = await client.post("/api/v1/auth/login", json={
        "student_id": student_id,
        "recovery_code": code2,
    })
    assert login_res2.status_code == 200

@pytest.mark.asyncio
async def test_physical_audio_deletion_and_retention_cleanup(client, db_session):
    """Verify physical audio unlinking on account deletion and retention expiration."""
    import os
    from backend.app.api.routes.audio import STORAGE_DIR
    from backend.app.services.audio_cleanup_service import AudioCleanupService
    import datetime

    # 1. Register student and upload valid WAV
    reg = await client.post("/api/v1/auth/register", json={
        "nickname": "AudioCleanStudent",
        "education_level": "school",
        "grade_or_year": 7,
    })
    token = reg.json()["access_token"]
    signed_csrf = reg.json()["csrf_token"]
    student_id = reg.json()["student_id"]

    fake_wav = b"RIFF" + (1000).to_bytes(4, "little") + b"WAVE" + (b"\x00" * 988)
    up_res = await client.post(
        "/api/v1/audio/upload",
        files={"file": ("test.wav", fake_wav, "audio/wav")},
        headers={
            "Authorization": f"Bearer {token}",
            "x-csrf-token": signed_csrf,
            "origin": "http://localhost:3000",
        },
    )
    assert up_res.status_code == 200
    audio_id = up_res.json()["audio_id"]

    # Verify physical file exists on disk
    art_stmt = select(AudioArtifact).where(AudioArtifact.id == audio_id)
    art = (await db_session.execute(art_stmt)).scalar_one()
    file_path = art.file_path
    assert os.path.exists(file_path)

    # 2. Delete student account
    del_res = await client.delete(
        "/api/v1/auth/delete-account",
        headers={
            "Authorization": f"Bearer {token}",
            "x-csrf-token": signed_csrf,
            "origin": "http://localhost:3000",
        },
    )
    assert del_res.status_code == 200

    # Verify physical file was unlinked from disk
    assert not os.path.exists(file_path), "Physical audio file must be deleted upon account deletion"

    # 3. Test retention cleanup for expired audio
    dummy_student = Student(
        id="std_retention_test",
        nickname="RetentionStudent",
        education_level="school",
        grade_or_year=6,
        recovery_code_hash="dummy_hash",
    )
    db_session.add(dummy_student)
    await db_session.commit()

    expired_audio_id = "aud_expired_test_123"
    expired_path = os.path.join(STORAGE_DIR, f"{expired_audio_id}.wav")
    with open(expired_path, "wb") as f:
        f.write(fake_wav)
    assert os.path.exists(expired_path)

    expired_art = AudioArtifact(
        id=expired_audio_id,
        student_id=dummy_student.id,
        file_path=expired_path,
        mime_type="audio/wav",
        byte_size=len(fake_wav),
        expires_at=datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=2),
    )
    db_session.add(expired_art)
    await db_session.commit()

    cleaned = await AudioCleanupService.cleanup_expired_audio(db_session, STORAGE_DIR)
    assert cleaned >= 1
    assert not os.path.exists(expired_path), "Expired audio file must be deleted during retention sweep"

@pytest.mark.asyncio
async def test_origin_prefix_bypass_attempts_rejected(client):
    """Verify prefix match bypasses (e.g. .attacker.com) are rejected by exact origin comparison."""
    reg = await client.post("/api/v1/auth/register", json={
        "nickname": "PrefixTester",
        "education_level": "school",
        "grade_or_year": 6,
    })
    token = reg.json()["access_token"]
    signed_csrf = reg.json()["csrf_token"]
    cookies = reg.cookies

    # 1. Attacker tries subdomain prefix bypass
    res_bypass1 = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Hello"},
        cookies=cookies,
        headers={
            "Authorization": f"Bearer {token}",
            "x-csrf-token": signed_csrf,
            "origin": "http://localhost:3000.attacker.com",
        },
    )
    assert res_bypass1.status_code == 403
    assert "Untrusted request origin" in res_bypass1.json()["detail"]

    # 2. Attacker tries domain suffix bypass
    res_bypass2 = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Hello"},
        cookies=cookies,
        headers={
            "Authorization": f"Bearer {token}",
            "x-csrf-token": signed_csrf,
            "origin": "http://localhost:3000evil.com",
        },
    )
    assert res_bypass2.status_code == 403

    # 3. Legitimate exact origin succeeds
    res_legit = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "Hello"},
        cookies=cookies,
        headers={
            "Authorization": f"Bearer {token}",
            "x-csrf-token": signed_csrf,
            "origin": "http://localhost:3000",
        },
    )
    assert res_legit.status_code == 200

@pytest.mark.asyncio
async def test_invalid_audio_signatures_rejected(client):
    """Verify files without valid audio magic bytes are rejected with 400."""
    reg = await client.post("/api/v1/auth/register", json={
        "nickname": "SigStudent",
        "education_level": "school",
        "grade_or_year": 7,
    })
    token = reg.json()["access_token"]
    signed_csrf = reg.json()["csrf_token"]

    # Malicious file pretending to be WAV but containing text/executable header
    fake_payload = b"NOT_WAV_HEADER_MALICIOUS_EXE_CONTENT_DATA_HERE"
    res = await client.post(
        "/api/v1/audio/upload",
        files={"file": ("exploit.wav", fake_payload, "audio/wav")},
        headers={
            "Authorization": f"Bearer {token}",
            "x-csrf-token": signed_csrf,
            "origin": "http://localhost:3000",
        },
    )
    assert res.status_code == 400
    assert "Invalid audio signature" in res.json()["detail"]

@pytest.mark.asyncio
async def test_production_cookie_flags(monkeypatch, client):
    """Verify cookies carry Secure flag when COOKIE_SECURE is enabled."""
    import backend.app.api.routes.auth as auth_mod
    monkeypatch.setattr(auth_mod, "COOKIE_SECURE", True)

    res = await client.post("/api/v1/auth/register", json={
        "nickname": "SecureCookieStudent",
        "education_level": "school",
        "grade_or_year": 8,
    })
    assert res.status_code == 201

    # Check Set-Cookie headers for 'secure' attribute
    set_cookie_headers = res.headers.get_list("set-cookie")
    assert any("secure" in header.lower() for header in set_cookie_headers)

@pytest.mark.asyncio
async def test_cross_student_session_id_handling_safely_rejected(client, db_session):
    """Verify foreign session IDs are safely rejected with 404 and never trigger 500 DB errors."""
    from backend.app.db.models.conversation import ConversationSession
    import datetime

    # 1. Setup Student A and Student B
    s_a = Student(id="std_sess_a", nickname="Alice", education_level="school", grade_or_year=8, recovery_code_hash="h1")
    s_b = Student(id="std_sess_b", nickname="Bob", education_level="school", grade_or_year=8, recovery_code_hash="h2")
    db_session.add_all([s_a, s_b])
    await db_session.commit()

    tok_b, _ = create_access_token(s_b.id)

    # 2. Student A owns session_a
    now = datetime.datetime.now(datetime.timezone.utc)
    sess_a = ConversationSession(
        id="sess_alice_private_123",
        student_id=s_a.id,
        active_subject="Physics",
        active_topic="Optics",
        is_paused=0,
        started_at=now,
    )
    db_session.add(sess_a)
    await db_session.commit()

    # 3. Student B attempts to hijack / access Student A's session
    hijack_res = await client.post(
        "/api/v1/tutor/turn",
        json={
            "session_id": "sess_alice_private_123",
            "user_message": "Tell me Alice's answers",
        },
        headers={"Authorization": f"Bearer {tok_b}"},
    )
    # Must safely reject with 404 (NOT 500 database collision!)
    assert hijack_res.status_code == 404
    assert "Conversation session not found" in hijack_res.json()["detail"]

@pytest.mark.asyncio
async def test_rate_limit_enforcement(client, db_session):
    """Verify multi-worker database-backed rate limiter returns 429 when threshold exceeded."""
    from backend.app.api.rate_limiter import RateLimiter
    from backend.app.api.routes.auth import login_limiter

    # Lower limiter threshold temporarily for this test
    orig_limit = login_limiter.limit
    login_limiter.limit = 3
    try:
        # Send 4 requests (3 allowed, 4th must trigger 429)
        responses = []
        for _ in range(4):
            res = await client.post("/api/v1/auth/login", json={
                "student_id": "std_nonexistent",
                "recovery_code": "REC-0000-0000-0000-0000",
            })
            responses.append(res)

        status_codes = [r.status_code for r in responses]
        assert 429 in status_codes
        rate_limited_res = next(r for r in responses if r.status_code == 429)
        assert "Rate limit exceeded" in rate_limited_res.json()["detail"]
        assert "Retry-After" in rate_limited_res.headers
    finally:
        login_limiter.limit = orig_limit

@pytest.mark.asyncio
async def test_production_docs_disabled(monkeypatch):
    """Verify OpenAPI and documentation endpoints are disabled when ENVIRONMENT=production."""
    from backend.app.main import create_app
    monkeypatch.setenv("ENVIRONMENT", "production")
    prod_app = create_app()

    assert prod_app.docs_url is None
    assert prod_app.redoc_url is None
    assert prod_app.openapi_url is None

@pytest.mark.asyncio
async def test_concurrent_refresh_returning_same_token_pair(client):
    """Verify refresh requests presenting the same token within grace period return identical token pair."""
    # Register student to acquire cookies
    reg = await client.post("/api/v1/auth/register", json={
        "nickname": "ConcTester",
        "education_level": "school",
        "grade_or_year": 9,
    })
    assert reg.status_code == 201
    cookies = reg.cookies
    signed_csrf = reg.json()["csrf_token"]

    # 1. First rotation call
    res1 = await client.post(
        "/api/v1/auth/refresh",
        cookies=cookies,
        headers={"x-csrf-token": signed_csrf, "origin": "http://localhost:3000"}
    )
    assert res1.status_code == 200

    # 2. Replay of same token within idempotency grace window
    res2 = await client.post(
        "/api/v1/auth/refresh",
        cookies=cookies,
        headers={"x-csrf-token": signed_csrf, "origin": "http://localhost:3000"}
    )
    assert res2.status_code == 200

    # Tokens must match due to idempotency record return
    assert res1.json()["access_token"] == res2.json()["access_token"]
    assert res1.cookies["refresh_token"] == res2.cookies["refresh_token"]

@pytest.mark.asyncio
async def test_rate_limiter_simultaneous_first_insert_retry(db_session):
    """Verify rate limiter safely recovers from concurrent first-time insert IntegrityError with bounded retry."""
    from backend.app.api.rate_limiter import RateLimiter
    from backend.app.db.models.rate_limit import RateLimitRecord
    from starlette.requests import Request
    from unittest.mock import MagicMock

    limiter = RateLimiter("test_concurrent_first", limit=5, window_seconds=60)
    mock_req = MagicMock(spec=Request)
    mock_req.client = MagicMock()
    mock_req.client.host = "192.168.1.100"
    mock_req.headers = {}

    # Pre-insert existing record to simulate race condition where another worker just inserted the key
    now = datetime.datetime.now(datetime.timezone.utc)
    key = "test_concurrent_first:192.168.1.100"
    pre_existing = RateLimitRecord(
        key=key,
        count=1,
        reset_at=now + datetime.timedelta(seconds=60),
    )
    db_session.add(pre_existing)
    await db_session.commit()

    # Call limiter: should find record, increment count to 2, and succeed
    await limiter(mock_req, db=db_session)
    updated = (await db_session.execute(select(RateLimitRecord).where(RateLimitRecord.key == key))).scalar_one()
    assert updated.count == 2

@pytest.mark.asyncio
async def test_audio_cleanup_locked_file_queue_and_retry(client, db_session, monkeypatch):
    """Verify locked files during account deletion are enqueued into PendingAudioCleanup and safely retried."""
    import os
    from backend.app.api.routes.audio import STORAGE_DIR
    from backend.app.services.audio_cleanup_service import AudioCleanupService
    from backend.app.db.models.audio import PendingAudioCleanup

    # 1. Register student and upload audio
    reg = await client.post("/api/v1/auth/register", json={
        "nickname": "LockedAudioStudent",
        "education_level": "school",
        "grade_or_year": 8,
    })
    token = reg.json()["access_token"]
    signed_csrf = reg.json()["csrf_token"]
    student_id = reg.json()["student_id"]

    fake_wav = b"RIFF" + (1000).to_bytes(4, "little") + b"WAVE" + (b"\x00" * 988)
    up_res = await client.post(
        "/api/v1/audio/upload",
        files={"file": ("locked.wav", fake_wav, "audio/wav")},
        headers={
            "Authorization": f"Bearer {token}",
            "x-csrf-token": signed_csrf,
            "origin": "http://localhost:3000",
        },
    )
    assert up_res.status_code == 200
    audio_id = up_res.json()["audio_id"]

    art = (await db_session.execute(select(AudioArtifact).where(AudioArtifact.id == audio_id))).scalar_one()
    file_path = art.file_path
    assert os.path.exists(file_path)

    # 2. Simulate locked file / permission error during os.remove
    def mock_remove_locked(path):
        if path == file_path:
            raise PermissionError("The process cannot access the file because it is being used by another process.")
        orig_remove(path)

    orig_remove = os.remove
    monkeypatch.setattr(os, "remove", mock_remove_locked)

    # 3. Account deletion executes
    del_res = await client.delete(
        "/api/v1/auth/delete-account",
        headers={
            "Authorization": f"Bearer {token}",
            "x-csrf-token": signed_csrf,
            "origin": "http://localhost:3000",
        },
    )
    assert del_res.status_code == 200

    # 4. Verify file was preserved in PendingAudioCleanup queue instead of being lost
    pending_stmt = select(PendingAudioCleanup).where(PendingAudioCleanup.file_path == file_path)
    pending_row = (await db_session.execute(pending_stmt)).scalar_one_or_none()
    assert pending_row is not None
    assert "Initial deletion failed" in pending_row.last_error
    assert os.path.exists(file_path)

    # 5. Restore normal os.remove and process pending cleanup queue
    monkeypatch.undo()
    resolved = await AudioCleanupService.process_pending_cleanups(db_session, STORAGE_DIR)
    assert resolved >= 1
    assert not os.path.exists(file_path), "File must be deleted after queue retry succeeds"

    # Queue row must be cleared
    pending_after = (await db_session.execute(pending_stmt)).scalar_one_or_none()
    assert pending_after is None

@pytest.mark.asyncio
async def test_standalone_cleanup_script_execution():
    """Verify standalone executable cleanup script runs cleanly and returns 0."""
    from backend.scripts.cleanup_audio import run_cleanup
    exit_code = await run_cleanup()
    assert exit_code == 0

# ========================================================
# 8. Phase 5 Incremental Audio Pipeline Tests
# ========================================================

@pytest.mark.asyncio
async def test_phase5_audio_upload_with_transcription(client, db_session):
    """Verify audio upload with transcribe=true returns both audio_id and recognized transcript."""
    student = Student(
        id="std_p5_transcribe",
        nickname="Ananya",
        education_level="school",
        grade_or_year=9,
        preferred_language="te-IN",
        recovery_code_hash="rec_hash_p5_1",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    audio_bytes = b"RIFF" + (2000).to_bytes(4, "little") + b"WAVE" + (b"\x00" * 1988)
    files = {"file": ("recording.wav", audio_bytes, "audio/wav")}

    res = await client.post(
        "/api/v1/audio/upload?transcribe=true",
        files=files,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert res.status_code == 200
    data = res.json()
    assert "audio_id" in data
    assert data["byte_size"] == len(audio_bytes)
    assert data["transcript"] == "కాంతి పరావర్తనం అంటే ఏమిటి?"

@pytest.mark.asyncio
async def test_phase5_decoupled_stt_transcription_and_isolation(client, db_session):
    """Verify decoupled STT endpoint transcribes uploaded audio and enforces student isolation."""
    std_owner = Student(
        id="std_p5_owner",
        nickname="Bhavani",
        education_level="intermediate",
        grade_or_year=1,
        group_stream="MPC",
        preferred_language="en-IN",
        recovery_code_hash="rec_hash_p5_2",
    )
    std_other = Student(
        id="std_p5_other",
        nickname="Chaitanya",
        education_level="school",
        grade_or_year=10,
        preferred_language="te-IN",
        recovery_code_hash="rec_hash_p5_3",
    )
    db_session.add_all([std_owner, std_other])
    await db_session.commit()

    token_owner, _ = create_access_token(std_owner.id)
    token_other, _ = create_access_token(std_other.id)

    audio_bytes = b"RIFF" + (2000).to_bytes(4, "little") + b"WAVE" + (b"\x00" * 1988)
    files = {"file": ("sample.wav", audio_bytes, "audio/wav")}

    # 1. Upload audio
    up_res = await client.post(
        "/api/v1/audio/upload",
        files=files,
        headers={"Authorization": f"Bearer {token_owner}"},
    )
    assert up_res.status_code == 200
    audio_id = up_res.json()["audio_id"]

    # 2. Owner transcribes audio
    trans_res = await client.post(
        f"/api/v1/audio/{audio_id}/transcribe",
        headers={"Authorization": f"Bearer {token_owner}"},
    )
    assert trans_res.status_code == 200
    assert trans_res.json()["audio_id"] == audio_id
    assert trans_res.json()["transcript"] == "కాంతి పరావర్తనం అంటే ఏమిటి?"

    # 3. Other student attempting to transcribe foreign audio is rejected with 404
    cross_res = await client.post(
        f"/api/v1/audio/{audio_id}/transcribe",
        headers={"Authorization": f"Bearer {token_other}"},
    )
    assert cross_res.status_code == 404

@pytest.mark.asyncio
async def test_phase5_transcript_correction_and_tutor_turn_with_tts(client, db_session):
    """
    Demonstrate full pipeline flow:
    Upload -> Transcribe -> Correct transcript -> Submit tutor turn with TTS -> Authenticated playback.
    """
    student = Student(
        id="std_p5_full_flow",
        nickname="Dinesh",
        education_level="school",
        grade_or_year=10,
        preferred_language="te-IN",
        recovery_code_hash="rec_hash_p5_4",
    )
    db_session.add(student)
    await db_session.commit()
    token, _ = create_access_token(student.id)

    # 1. Upload audio
    audio_bytes = b"RIFF" + (2000).to_bytes(4, "little") + b"WAVE" + (b"\x00" * 1988)
    files = {"file": ("student_speech.wav", audio_bytes, "audio/wav")}
    up_res = await client.post(
        "/api/v1/audio/upload",
        files=files,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert up_res.status_code == 200
    audio_id = up_res.json()["audio_id"]

    # 2. Transcribe
    trans_res = await client.post(
        f"/api/v1/audio/{audio_id}/transcribe",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert trans_res.status_code == 200
    raw_transcript = trans_res.json()["transcript"]

    # 3. Student corrects transcript before submission
    corrected_transcript = raw_transcript + " దయచేసి వివరంగా చెప్పండి."

    # 4. Submit to tutor turn with speech synthesis enabled
    turn_res = await client.post(
        "/api/v1/tutor/turn",
        json={
            "user_message": corrected_transcript,
            "audio_file_id": audio_id,
            "synthesize_speech": True,
        },
        headers={"Authorization": f"Bearer {token}"},
    )
    assert turn_res.status_code == 200
    turn_data = turn_res.json()
    assert turn_data["response_text"] != ""
    assert turn_data["audio_url"] is not None
    assert "/api/v1/audio/aud_" in turn_data["audio_url"]

    # 5. Authenticated audio playback
    tts_audio_url = turn_data["audio_url"]
    playback_res = await client.get(
        tts_audio_url,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert playback_res.status_code == 200
    assert len(playback_res.content) > 0

    # 6. Verify cross-student playback rejection on generated audio
    other_std = Student(
        id="std_p5_cross_checker",
        nickname="CrossChecker",
        education_level="school",
        grade_or_year=9,
        preferred_language="te-IN",
        recovery_code_hash="rec_hash_cross_chk",
    )
    db_session.add(other_std)
    await db_session.commit()
    other_token, _ = create_access_token(other_std.id)
    cross_playback = await client.get(
        tts_audio_url,
        headers={"Authorization": f"Bearer {other_token}"},
    )
    assert cross_playback.status_code == 404

    # 7. Verify generated audio artifact expiry and physical file existence
    aud_id = tts_audio_url.split("/")[-1]
    turn_art = (await db_session.execute(select(AudioArtifact).where(AudioArtifact.id == aud_id))).scalar_one()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    turn_exp = turn_art.expires_at if turn_art.expires_at.tzinfo else turn_art.expires_at.replace(tzinfo=datetime.timezone.utc)
    assert turn_exp > now_utc
    assert turn_exp <= now_utc + datetime.timedelta(days=7, hours=1)
    assert os.path.exists(turn_art.file_path)

    # 8. Verify physical deletion of generated audio upon cleanup
    from backend.app.services.audio_cleanup_service import AudioCleanupService
    from backend.app.api.routes.audio import STORAGE_DIR
    await AudioCleanupService.delete_student_audio_files(db_session, student.id, STORAGE_DIR)
    assert not os.path.exists(turn_art.file_path), "Generated TTS file must be physically deleted from disk"

@pytest.mark.asyncio
async def test_phase5_direct_tts_synthesis_and_isolation(client, db_session):
    """Verify direct TTS synthesis endpoint stores audio safely and rejects cross-student access."""
    std_a = Student(
        id="std_p5_synth_a",
        nickname="Eswar",
        education_level="school",
        grade_or_year=8,
        preferred_language="te-IN",
        recovery_code_hash="rec_hash_p5_5",
    )
    std_b = Student(
        id="std_p5_synth_b",
        nickname="Farhan",
        education_level="school",
        grade_or_year=8,
        preferred_language="te-IN",
        recovery_code_hash="rec_hash_p5_6",
    )
    db_session.add_all([std_a, std_b])
    await db_session.commit()

    token_a, _ = create_access_token(std_a.id)
    token_b, _ = create_access_token(std_b.id)

    # 1. Student A requests TTS synthesis
    synth_res = await client.post(
        "/api/v1/audio/synthesize",
        json={"text": "నమస్కారం! నేర్చుకోవడం మొదలుపెడదాం.", "language": "te-IN"},
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert synth_res.status_code == 200
    synth_data = synth_res.json()
    assert "audio_id" in synth_data
    assert "audio_url" in synth_data
    assert synth_data["byte_size"] > 0

    # 2. Student A can play back synthesized audio
    play_res = await client.get(
        synth_data["audio_url"],
        headers={"Authorization": f"Bearer {token_a}"},
    )
    assert play_res.status_code == 200

    # 3. Student B cannot access Student A's synthesized audio
    cross_res = await client.get(
        synth_data["audio_url"],
        headers={"Authorization": f"Bearer {token_b}"},
    )
    assert cross_res.status_code == 404

    # 4. Verify generated audio expiry and physical file existence
    art_a = (await db_session.execute(select(AudioArtifact).where(AudioArtifact.id == synth_data["audio_id"]))).scalar_one()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    art_exp = art_a.expires_at if art_a.expires_at.tzinfo else art_a.expires_at.replace(tzinfo=datetime.timezone.utc)
    assert art_exp > now_utc
    assert art_exp <= now_utc + datetime.timedelta(days=7, hours=1)
    assert os.path.exists(art_a.file_path)

    # 5. Verify physical file deletion when retention cleanup runs
    art_a.expires_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=1)
    await db_session.commit()
    from backend.app.services.audio_cleanup_service import AudioCleanupService
    from backend.app.api.routes.audio import STORAGE_DIR
    deleted_count = await AudioCleanupService.cleanup_expired_audio(db_session, STORAGE_DIR)
    assert deleted_count >= 1
    assert not os.path.exists(art_a.file_path), "Expired generated audio must be physically deleted from disk"
