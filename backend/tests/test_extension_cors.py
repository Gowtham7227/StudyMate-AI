import pytest
import httpx
from backend.app.api.security import create_access_token
from backend.app.db.models.student import Student

ALLOWED_EXTENSION_ORIGIN = "chrome-extension://olhdgmjcaephnfphpjdgjanjfmghgnlf"
UNTRUSTED_EXTENSION_ORIGIN = "chrome-extension://untrustedattackerfakeextid12345"

@pytest.mark.asyncio
async def test_exact_allowed_extension_origin_preflight(client):
    """
    Verify CORS preflight (OPTIONS) succeeds for the exact allowed extension origin
    and returns correct Access-Control headers with credentials enabled.
    """
    res = await client.options(
        "/api/v1/tutor/turn",
        headers={
            "Origin": ALLOWED_EXTENSION_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization, content-type, x-csrf-token",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == ALLOWED_EXTENSION_ORIGIN
    assert res.headers.get("access-control-allow-credentials") == "true"

@pytest.mark.asyncio
async def test_untrusted_extension_origin_preflight_rejected(client):
    """
    Verify CORS preflight (OPTIONS) fails or omits Access-Control-Allow-Origin
    for an unverified/untrusted extension origin.
    """
    res = await client.options(
        "/api/v1/tutor/turn",
        headers={
            "Origin": UNTRUSTED_EXTENSION_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization, content-type, x-csrf-token",
        },
    )
    # CORSMiddleware does not return allow-origin header for disallowed origins
    assert res.headers.get("access-control-allow-origin") is None

@pytest.mark.asyncio
async def test_exact_allowed_extension_origin_post_accepted(client):
    """
    Verify state-changing POST request from exact allowed extension origin
    passes CSRFAndOriginMiddleware and executes normally.
    """
    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "ExtensionStudent",
        "education_level": "school",
        "grade_or_year": 8,
        "group_stream": None,
    })
    assert reg_res.status_code == 201
    access_token = reg_res.json()["access_token"]
    signed_csrf = reg_res.json()["csrf_token"]

    turn_res = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "What is reflection of light?"},
        cookies=reg_res.cookies,
        headers={
            "Authorization": f"Bearer {access_token}",
            "x-csrf-token": signed_csrf,
            "origin": ALLOWED_EXTENSION_ORIGIN,
        },
    )
    assert turn_res.status_code == 200
    assert "response_text" in turn_res.json()

@pytest.mark.asyncio
async def test_untrusted_extension_origin_post_rejected(client):
    """
    Verify state-changing POST request from untrusted extension origin
    is rejected with 403 Forbidden by CSRFAndOriginMiddleware.
    """
    reg_res = await client.post("/api/v1/auth/register", json={
        "nickname": "ExtensionStudent2",
        "education_level": "school",
        "grade_or_year": 8,
        "group_stream": None,
    })
    assert reg_res.status_code == 201
    access_token = reg_res.json()["access_token"]
    signed_csrf = reg_res.json()["csrf_token"]

    turn_res = await client.post(
        "/api/v1/tutor/turn",
        json={"user_message": "What is reflection of light?"},
        cookies=reg_res.cookies,
        headers={
            "Authorization": f"Bearer {access_token}",
            "x-csrf-token": signed_csrf,
            "origin": UNTRUSTED_EXTENSION_ORIGIN,
        },
    )
    assert turn_res.status_code == 403
    assert "Untrusted request origin" in turn_res.json()["detail"]
