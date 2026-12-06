import pytest
import datetime
import asyncio
from backend.app.api.security import create_access_token, generate_csrf_token
from backend.app.services.token_service import hash_token
from backend.app.db.models.token import RefreshToken

ALLOWED_EXTENSION_ORIGIN = "chrome-extension://olhdgmjcaephnfphpjdgjanjfmghgnlf"
UNTRUSTED_EXTENSION_ORIGIN = "chrome-extension://untrustedattackerfakeextid12345"

# ==============================================================================
# 1. Standard Web Cookie-Only Flow (Default, Preserved, Zero Token in JSON)
# ==============================================================================

@pytest.mark.asyncio
async def test_web_cookie_only_refresh_never_returns_token_in_json(client):
    """
    Standard web client performs refresh using HttpOnly cookie only.
    Response JSON MUST NEVER contain 'refresh_token'.
    """
    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "WebStudent",
        "education_level": "school",
        "grade_or_year": 7,
        "group_stream": None,
    })
    assert reg_res.status_code == 201
    assert "refresh_token" not in reg_res.json() or reg_res.json()["refresh_token"] is None
    assert "refresh_token" in reg_res.cookies
    assert "csrf_token" in reg_res.cookies
    signed_csrf = reg_res.json()["csrf_token"]

    # Call refresh without body, only cookie and signed CSRF
    ref_res = await client.post(
        "/api/v1/auth/refresh",
        cookies=reg_res.cookies,
        headers={"x-csrf-token": signed_csrf, "origin": "http://localhost:3000"},
    )
    assert ref_res.status_code == 200
    ref_data = ref_res.json()
    assert "access_token" in ref_data
    assert "csrf_token" in ref_data
    assert "token_type" in ref_data

    # CRITICAL: refresh_token must NOT be in JSON for standard web clients
    assert "refresh_token" not in ref_data, "Web response JSON must NEVER include refresh_token"
    # HttpOnly cookie must be present
    assert "refresh_token" in ref_res.cookies

@pytest.mark.asyncio
async def test_web_refresh_with_empty_or_standard_json_body_omits_token(client):
    """
    Calling /refresh with empty JSON {} or missing client_mode still defaults to cookie flow.
    """
    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "WebStudent2",
        "education_level": "school",
        "grade_or_year": 8,
        "group_stream": None,
    })
    assert reg_res.status_code == 201
    signed_csrf = reg_res.json()["csrf_token"]

    ref_res = await client.post(
        "/api/v1/auth/refresh",
        json={},
        cookies=reg_res.cookies,
        headers={"x-csrf-token": signed_csrf, "origin": "http://localhost:3000"},
    )
    assert ref_res.status_code == 200
    assert "refresh_token" not in ref_res.json()

# ==============================================================================
# 2. Extension Fallback Mode (Explicit Validation & JSON Token Delivery)
# ==============================================================================

@pytest.mark.asyncio
async def test_extension_fallback_returns_token_in_json(client):
    """
    When client_mode is 'extension_session_fallback', /register and /refresh return
    the rotated refresh token in JSON for volatile chrome.storage.session storage.
    """
    # 1. Register with extension fallback mode
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "ExtStudent",
            "education_level": "intermediate",
            "grade_or_year": 1,
            "group_stream": "MPC",
            "client_mode": "extension_session_fallback",
        },
        headers={"origin": ALLOWED_EXTENSION_ORIGIN},
    )
    assert reg_res.status_code == 201
    reg_data = reg_res.json()
    initial_rt = reg_data.get("refresh_token")
    signed_csrf = reg_data["csrf_token"]
    assert initial_rt is not None, "Extension fallback register must provide refresh_token in JSON"
    assert initial_rt.startswith("rt_")

    # 2. Refresh with extension fallback mode (passing signed CSRF and body)
    ref_res = await client.post(
        "/api/v1/auth/refresh",
        json={
            "client_mode": "extension_session_fallback",
            "refresh_token": initial_rt,
        },
        cookies=reg_res.cookies,
        headers={"x-csrf-token": signed_csrf, "origin": ALLOWED_EXTENSION_ORIGIN},
    )
    assert ref_res.status_code == 200
    ref_data = ref_res.json()
    assert "access_token" in ref_data
    assert "csrf_token" in ref_data
    assert "refresh_token" in ref_data

    rotated_rt = ref_data["refresh_token"]
    assert rotated_rt != initial_rt, "Refresh token must rotate upon refresh"
    assert rotated_rt.startswith("rt_")

@pytest.mark.asyncio
async def test_extension_fallback_login_provides_token(client):
    """
    Student login with extension fallback mode returns refresh_token in JSON.
    """
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "ExtStudentLogin",
            "education_level": "school",
            "grade_or_year": 9,
            "group_stream": None,
            "client_mode": "extension_session_fallback",
        },
        headers={"origin": ALLOWED_EXTENSION_ORIGIN},
    )
    student_id = reg_res.json()["student_id"]
    rec_code = reg_res.json()["recovery_code"]

    login_res = await client.post(
        "/api/v1/auth/login",
        json={
            "student_id": student_id,
            "recovery_code": rec_code,
            "client_mode": "extension_session_fallback",
        },
        headers={"origin": ALLOWED_EXTENSION_ORIGIN},
    )
    assert login_res.status_code == 200
    login_data = login_res.json()
    assert login_data.get("refresh_token") is not None
    assert login_data["refresh_token"].startswith("rt_")

# ==============================================================================
# 3. Token Rotation and Sequential Extension Refreshes
# ==============================================================================

@pytest.mark.asyncio
async def test_extension_fallback_sequential_rotation(client):
    """
    Sequential refreshes in extension fallback rotate tokens properly: T0 -> T1 -> T2.
    """
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "ExtSeqStudent",
            "education_level": "school",
            "grade_or_year": 10,
            "group_stream": None,
            "client_mode": "extension_session_fallback",
        },
        headers={"origin": ALLOWED_EXTENSION_ORIGIN},
    )
    t0 = reg_res.json()["refresh_token"]
    csrf0 = reg_res.json()["csrf_token"]

    # Step 1: Rotate T0 -> T1
    ref1 = await client.post(
        "/api/v1/auth/refresh",
        json={"client_mode": "extension_session_fallback", "refresh_token": t0},
        cookies=reg_res.cookies,
        headers={"x-csrf-token": csrf0, "origin": ALLOWED_EXTENSION_ORIGIN},
    )
    assert ref1.status_code == 200
    t1 = ref1.json()["refresh_token"]
    csrf1 = ref1.json()["csrf_token"]
    assert t1 != t0

    # Step 2: Rotate T1 -> T2
    ref2 = await client.post(
        "/api/v1/auth/refresh",
        json={"client_mode": "extension_session_fallback", "refresh_token": t1},
        cookies=ref1.cookies,
        headers={"x-csrf-token": csrf1, "origin": ALLOWED_EXTENSION_ORIGIN},
    )
    assert ref2.status_code == 200
    t2 = ref2.json()["refresh_token"]
    assert t2 != t1
    assert t2 != t0

# ==============================================================================
# 4. Concurrency & Idempotency in Extension Fallback
# ==============================================================================

@pytest.mark.asyncio
async def test_extension_fallback_concurrency_returns_cached_token(client):
    """
    Simultaneous or rapid in-flight requests presenting the same token return
    identical rotated tokens via the 10-second encrypted idempotency buffer.
    """
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "ExtConcStudent",
            "education_level": "school",
            "grade_or_year": 5,
            "group_stream": None,
            "client_mode": "extension_session_fallback",
        },
        headers={"origin": ALLOWED_EXTENSION_ORIGIN},
    )
    rt = reg_res.json()["refresh_token"]
    csrf = reg_res.json()["csrf_token"]

    # First request rotates token
    res1 = await client.post(
        "/api/v1/auth/refresh",
        json={"client_mode": "extension_session_fallback", "refresh_token": rt},
        cookies=reg_res.cookies,
        headers={"x-csrf-token": csrf, "origin": ALLOWED_EXTENSION_ORIGIN},
    )
    assert res1.status_code == 200

    # Second in-flight request presenting the same old token within the 10s idempotency window
    res2 = await client.post(
        "/api/v1/auth/refresh",
        json={"client_mode": "extension_session_fallback", "refresh_token": rt},
        cookies=reg_res.cookies,
        headers={"x-csrf-token": csrf, "origin": ALLOWED_EXTENSION_ORIGIN},
    )
    assert res2.status_code == 200

    # Both must match due to encrypted idempotency record
    assert res1.json()["access_token"] == res2.json()["access_token"]
    assert res1.json()["refresh_token"] == res2.json()["refresh_token"]

# ==============================================================================
# 5. Replay Attack Detection & Family Revocation
# ==============================================================================

@pytest.mark.asyncio
async def test_extension_fallback_replay_revokes_entire_family(client, db_session):
    """
    Reusing an old refresh token after the idempotency window revokes the whole family.
    """
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "ExtReplayStudent",
            "education_level": "school",
            "grade_or_year": 6,
            "group_stream": None,
            "client_mode": "extension_session_fallback",
        },
        headers={"origin": ALLOWED_EXTENSION_ORIGIN},
    )
    t0 = reg_res.json()["refresh_token"]
    csrf0 = reg_res.json()["csrf_token"]

    # Rotate T0 -> T1
    ref1 = await client.post(
        "/api/v1/auth/refresh",
        json={"client_mode": "extension_session_fallback", "refresh_token": t0},
        cookies=reg_res.cookies,
        headers={"x-csrf-token": csrf0, "origin": ALLOWED_EXTENSION_ORIGIN},
    )
    assert ref1.status_code == 200
    t1 = ref1.json()["refresh_token"]
    csrf1 = ref1.json()["csrf_token"]

    # Manually expire idempotency records to simulate post-window replay
    from backend.app.db.models import RefreshIdempotencyRecord
    from sqlalchemy import delete
    await db_session.execute(delete(RefreshIdempotencyRecord))
    await db_session.commit()

    # Replay T0 -> Must trigger Security alert 401
    replay_res = await client.post(
        "/api/v1/auth/refresh",
        json={"client_mode": "extension_session_fallback", "refresh_token": t0},
        cookies=ref1.cookies,
        headers={"x-csrf-token": csrf1, "origin": ALLOWED_EXTENSION_ORIGIN},
    )
    assert replay_res.status_code == 401
    assert "Security alert" in replay_res.json()["detail"]

    # Now attempt to use T1 -> Must also be rejected because family was revoked!
    t1_res = await client.post(
        "/api/v1/auth/refresh",
        json={"client_mode": "extension_session_fallback", "refresh_token": t1},
        cookies=ref1.cookies,
        headers={"x-csrf-token": csrf1, "origin": ALLOWED_EXTENSION_ORIGIN},
    )
    assert t1_res.status_code == 401

# ==============================================================================
# 6. Invalid & Untrusted Origin Rejection
# ==============================================================================

@pytest.mark.asyncio
async def test_extension_fallback_with_invalid_token_returns_401(client):
    """
    Submitting an invalid/tampered token string returns 401 Unauthorized
    when accompanied by valid signed CSRF.
    """
    _, valid_signed_csrf = generate_csrf_token()
    res = await client.post(
        "/api/v1/auth/refresh",
        json={
            "client_mode": "extension_session_fallback",
            "refresh_token": "rt_invalid_nonexistent_token_12345",
        },
        headers={
            "origin": ALLOWED_EXTENSION_ORIGIN,
            "x-csrf-token": valid_signed_csrf,
        },
    )
    assert res.status_code == 401
    assert "Invalid refresh token" in res.json()["detail"]

@pytest.mark.asyncio
async def test_extension_fallback_from_untrusted_origin_blocked_with_403(client):
    """
    Even with valid JSON payload and token, requests from untrusted extension origin are blocked.
    """
    res = await client.post(
        "/api/v1/auth/refresh",
        json={
            "client_mode": "extension_session_fallback",
            "refresh_token": "rt_some_token",
        },
        headers={"origin": UNTRUSTED_EXTENSION_ORIGIN},
    )
    assert res.status_code == 403
    assert "Untrusted" in res.json()["detail"]

# ==============================================================================
# 7. Extension Fallback Logout
# ==============================================================================

@pytest.mark.asyncio
async def test_extension_fallback_logout_revokes_token(client):
    """
    Logging out with refresh_token in JSON body revokes the token family.
    """
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "ExtLogoutStudent",
            "education_level": "school",
            "grade_or_year": 8,
            "group_stream": None,
            "client_mode": "extension_session_fallback",
        },
        headers={"origin": ALLOWED_EXTENSION_ORIGIN},
    )
    rt = reg_res.json()["refresh_token"]
    token = reg_res.json()["access_token"]
    csrf = reg_res.json()["csrf_token"]

    # Logout passing refresh_token in body
    logout_res = await client.post(
        "/api/v1/auth/logout",
        json={"refresh_token": rt, "client_mode": "extension_session_fallback"},
        cookies=reg_res.cookies,
        headers={
            "Authorization": f"Bearer {token}",
            "x-csrf-token": csrf,
            "origin": ALLOWED_EXTENSION_ORIGIN,
        },
    )
    assert logout_res.status_code == 200

    # Subsequent refresh attempt with that token must be rejected as invalid/revoked (401)
    ref_res = await client.post(
        "/api/v1/auth/refresh",
        json={"client_mode": "extension_session_fallback", "refresh_token": rt},
        headers={
            "origin": ALLOWED_EXTENSION_ORIGIN,
            "x-csrf-token": csrf,
        },
    )
    assert ref_res.status_code == 401
    assert "Invalid refresh token" in ref_res.json()["detail"] or "Security alert" in ref_res.json()["detail"]

# ==============================================================================
# 8. Security Remediation (Step 2B.1): Standalone Signed CSRF Enforcement
# ==============================================================================

@pytest.mark.asyncio
async def test_extension_fallback_refresh_missing_csrf_returns_403(client):
    """
    Extension fallback refresh without X-CSRF-Token must be rejected with 403 Forbidden.
    """
    res = await client.post(
        "/api/v1/auth/refresh",
        json={
            "client_mode": "extension_session_fallback",
            "refresh_token": "rt_sometoken123",
        },
        headers={"origin": ALLOWED_EXTENSION_ORIGIN},
    )
    assert res.status_code == 403
    assert "CSRF validation failed" in res.json()["detail"]

@pytest.mark.asyncio
async def test_extension_fallback_refresh_invalid_csrf_signature_returns_403(client):
    """
    Extension fallback refresh with forged/tampered X-CSRF-Token signature must return 403 Forbidden.
    """
    res = await client.post(
        "/api/v1/auth/refresh",
        json={
            "client_mode": "extension_session_fallback",
            "refresh_token": "rt_sometoken123",
        },
        headers={
            "origin": ALLOWED_EXTENSION_ORIGIN,
            "x-csrf-token": "badrawtoken.fake_invalid_hmac_signature_value",
        },
    )
    assert res.status_code == 403
    assert "CSRF validation failed" in res.json()["detail"]

@pytest.mark.asyncio
async def test_extension_fallback_refresh_valid_signed_csrf_without_cookies_succeeds(client):
    """
    Extension fallback refresh with valid signed CSRF succeeds even with NO cookies attached.
    """
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "ExtNoCookieStudent",
            "education_level": "school",
            "grade_or_year": 4,
            "group_stream": None,
            "client_mode": "extension_session_fallback",
        },
        headers={"origin": ALLOWED_EXTENSION_ORIGIN},
    )
    assert reg_res.status_code == 201
    rt = reg_res.json()["refresh_token"]
    signed_csrf = reg_res.json()["csrf_token"]

    # Refresh strictly with headers and JSON body, zero cookies
    ref_res = await client.post(
        "/api/v1/auth/refresh",
        json={
            "client_mode": "extension_session_fallback",
            "refresh_token": rt,
        },
        headers={
            "origin": ALLOWED_EXTENSION_ORIGIN,
            "x-csrf-token": signed_csrf,
        },
    )
    assert ref_res.status_code == 200
    ref_data = ref_res.json()
    assert "access_token" in ref_data
    assert "refresh_token" in ref_data
    assert ref_data["refresh_token"] != rt

@pytest.mark.asyncio
async def test_extension_fallback_logout_missing_csrf_returns_403(client):
    """
    Extension fallback logout without X-CSRF-Token must return 403 Forbidden.
    """
    res = await client.post(
        "/api/v1/auth/logout",
        json={
            "client_mode": "extension_session_fallback",
            "refresh_token": "rt_logout_token_test",
        },
        headers={"origin": ALLOWED_EXTENSION_ORIGIN},
    )
    assert res.status_code == 403
    assert "CSRF validation failed" in res.json()["detail"]

@pytest.mark.asyncio
async def test_extension_fallback_logout_invalid_csrf_returns_403(client):
    """
    Extension fallback logout with forged X-CSRF-Token must return 403 Forbidden.
    """
    res = await client.post(
        "/api/v1/auth/logout",
        json={
            "client_mode": "extension_session_fallback",
            "refresh_token": "rt_logout_token_test",
        },
        headers={
            "origin": ALLOWED_EXTENSION_ORIGIN,
            "x-csrf-token": "invalid_forged_csrf_header",
        },
    )
    assert res.status_code == 403
    assert "CSRF validation failed" in res.json()["detail"]

# ==============================================================================
# 9. Security Remediation (Step 2B.1): Mandatory Extension Origin Validation
# ==============================================================================

@pytest.mark.asyncio
async def test_extension_fallback_register_missing_origin_returns_403(client):
    """
    Registering with client_mode='extension_session_fallback' without Origin header must return 403.
    """
    res = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "NoOriginStudent",
            "education_level": "school",
            "grade_or_year": 3,
            "group_stream": None,
            "client_mode": "extension_session_fallback",
        },
    )
    assert res.status_code == 403
    assert "Origin header required for extension fallback" in res.json()["detail"]

@pytest.mark.asyncio
async def test_extension_fallback_register_untrusted_origin_returns_403(client):
    """
    Registering with client_mode='extension_session_fallback' with untrusted Origin header must return 403.
    """
    res = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "UntrustedOriginStudent",
            "education_level": "school",
            "grade_or_year": 3,
            "group_stream": None,
            "client_mode": "extension_session_fallback",
        },
        headers={"origin": UNTRUSTED_EXTENSION_ORIGIN},
    )
    assert res.status_code == 403
    assert "Untrusted" in res.json()["detail"]

@pytest.mark.asyncio
async def test_extension_fallback_login_missing_origin_returns_403(client):
    """
    Login with client_mode='extension_session_fallback' without Origin header must return 403.
    """
    res = await client.post(
        "/api/v1/auth/login",
        json={
            "student_id": "STU12345",
            "recovery_code": "dummy-recovery-code-phrase-1234",
            "client_mode": "extension_session_fallback",
        },
    )
    assert res.status_code == 403
    assert "Origin header required for extension fallback" in res.json()["detail"]

@pytest.mark.asyncio
async def test_extension_fallback_login_untrusted_origin_returns_403(client):
    """
    Login with client_mode='extension_session_fallback' with untrusted Origin header must return 403.
    """
    res = await client.post(
        "/api/v1/auth/login",
        json={
            "student_id": "STU12345",
            "recovery_code": "dummy-recovery-code-phrase-1234",
            "client_mode": "extension_session_fallback",
        },
        headers={"origin": UNTRUSTED_EXTENSION_ORIGIN},
    )
    assert res.status_code == 403
    assert "Untrusted" in res.json()["detail"]

@pytest.mark.asyncio
async def test_extension_fallback_refresh_missing_origin_returns_403(client):
    """
    Refresh with client_mode='extension_session_fallback' without Origin header must return 403.
    """
    _, valid_csrf = generate_csrf_token()
    res = await client.post(
        "/api/v1/auth/refresh",
        json={
            "client_mode": "extension_session_fallback",
            "refresh_token": "rt_some_refresh_token",
        },
        headers={"x-csrf-token": valid_csrf},
    )
    assert res.status_code == 403
    assert "Origin header required for extension fallback" in res.json()["detail"]

@pytest.mark.asyncio
async def test_extension_fallback_logout_missing_origin_returns_403(client):
    """
    Logout with client_mode='extension_session_fallback' without Origin header must return 403.
    """
    _, valid_csrf = generate_csrf_token()
    res = await client.post(
        "/api/v1/auth/logout",
        json={
            "client_mode": "extension_session_fallback",
            "refresh_token": "rt_some_refresh_token",
        },
        headers={"x-csrf-token": valid_csrf},
    )
    assert res.status_code == 403
    assert "Origin header required for extension fallback" in res.json()["detail"]

# ==============================================================================
# 10. Security Remediation (Step 2B.1): Normal Web Response Filtering
# ==============================================================================

@pytest.mark.asyncio
async def test_web_register_and_login_strictly_omits_refresh_token_key_in_json(client):
    """
    Confirm normal web registration and login responses never expose 'refresh_token' key in JSON.
    """
    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "WebStudentStrict",
        "education_level": "school",
        "grade_or_year": 2,
        "group_stream": None,
    })
    assert reg_res.status_code == 201
    reg_json = reg_res.json()
    assert "refresh_token" not in reg_json, "refresh_token key MUST be completely omitted for normal web register"
    assert "refresh_token" in reg_res.cookies

    student_id = reg_json["student_id"]
    rec_code = reg_json["recovery_code"]

    login_res = await client.post("/api/v1/auth/login", json={
        "student_id": student_id,
        "recovery_code": rec_code,
    })
    assert login_res.status_code == 200
    login_json = login_res.json()
    assert "refresh_token" not in login_json, "refresh_token key MUST be completely omitted for normal web login"
    assert "refresh_token" in login_res.cookies
