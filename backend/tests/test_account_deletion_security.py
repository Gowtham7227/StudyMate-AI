import asyncio
import datetime
import pytest
import httpx
from sqlalchemy import select, func, text, event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from backend.app.db.models import (
    Base,
    Student,
    RefreshToken,
    AudioArtifact,
    ConversationSession,
    ConversationTurn,
)
from backend.app.main import app
from backend.app.api.security import get_db
from backend.app.api.routes.audio import STORAGE_DIR

EXTENSION_ORIGIN = "chrome-extension://olhdgmjcaephnfphpjdgjanjfmghgnlf"
WEB_ORIGIN = "http://localhost:3000"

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

# ==============================================================================
# SEC-02: Account Deletion & JWT Revocation Hardening Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_access_token_rejected_immediately_after_account_deletion(client):
    """
    1. Obtain a valid access token.
    2. Verify protected endpoint works.
    3. Delete student account.
    4. Reuse old access token on protected endpoint.
    5. Assert HTTP 401 Unauthorized with explicit deleted-account detail.
    """
    # 1. Register student
    reg = await client.post("/api/v1/auth/register", json={
        "nickname": "DelAccessStudent",
        "education_level": "school",
        "grade_or_year": 9,
        "group_stream": None,
    })
    assert reg.status_code == 201
    data = reg.json()
    token = data["access_token"]
    signed_csrf = data["csrf_token"]
    headers = {
        "Authorization": f"Bearer {token}",
        "x-csrf-token": signed_csrf,
        "origin": WEB_ORIGIN,
    }

    # 2. Verify protected endpoint works before deletion
    curric_before = await client.get("/api/v1/curriculum/my-curriculum", headers=headers)
    assert curric_before.status_code == 200

    # 3. Delete account
    del_res = await client.delete("/api/v1/auth/delete-account", headers=headers)
    assert del_res.status_code == 200
    assert "permanently deleted" in del_res.json()["detail"]

    # 4. Reuse old access token on protected endpoint
    curric_after = await client.get("/api/v1/curriculum/my-curriculum", headers=headers)
    assert curric_after.status_code == 401
    assert "Student account does not exist or has been deleted." in curric_after.json()["detail"]


@pytest.mark.asyncio
async def test_refresh_token_rejected_immediately_after_account_deletion(client):
    """
    1. Obtain valid access and refresh tokens.
    2. Delete student account.
    3. Attempt refresh using the old refresh token.
    4. Assert HTTP 401 Unauthorized.
    """
    # 1. Register student with extension fallback to capture raw refresh token
    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": "DelRefreshStudent",
            "education_level": "intermediate",
            "grade_or_year": 1,
            "group_stream": "MPC",
            "client_mode": "extension_session_fallback",
        },
        headers={"origin": EXTENSION_ORIGIN},
    )
    assert reg.status_code == 201
    data = reg.json()
    token = data["access_token"]
    raw_refresh = data["refresh_token"]
    signed_csrf = data["csrf_token"]
    assert raw_refresh is not None

    del_headers = {
        "Authorization": f"Bearer {token}",
        "x-csrf-token": signed_csrf,
        "origin": WEB_ORIGIN,
    }

    # 2. Delete student account
    del_res = await client.delete("/api/v1/auth/delete-account", headers=del_headers)
    assert del_res.status_code == 200

    # 3. Attempt refresh using the old refresh token
    ref_res = await client.post(
        "/api/v1/auth/refresh",
        json={
            "client_mode": "extension_session_fallback",
            "refresh_token": raw_refresh,
        },
        headers={
            "origin": EXTENSION_ORIGIN,
            "x-csrf-token": signed_csrf,
        },
    )
    assert ref_res.status_code == 401
    assert "Invalid refresh token" in ref_res.json()["detail"]


@pytest.mark.asyncio
async def test_multi_device_tokens_all_invalidated_on_account_deletion(client):
    """
    1. Create two valid sessions (Device 1 and Device 2) for one student using separate clients.
    2. Verify both sessions can access protected endpoints.
    3. Delete account through Session 1.
    4. Verify access and refresh tokens from BOTH sessions fail immediately with HTTP 401.
    """
    transport = client._transport

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as dev1_client, \
               httpx.AsyncClient(transport=transport, base_url="http://test") as dev2_client:

        # 1. Register student on Device 1
        reg = await dev1_client.post(
            "/api/v1/auth/register",
            json={
                "nickname": "MultiDeviceStudent",
                "education_level": "school",
                "grade_or_year": 10,
                "group_stream": None,
                "client_mode": "extension_session_fallback",
            },
            headers={"origin": EXTENSION_ORIGIN},
        )
        assert reg.status_code == 201
        reg_data = reg.json()
        student_id = reg_data["student_id"]
        recovery_code = reg_data["recovery_code"]
        token_1 = reg_data["access_token"]
        refresh_1 = reg_data["refresh_token"]
        csrf_1 = reg_data["csrf_token"]

        # 2. Login on Device 2 using recovery code
        login_res = await dev2_client.post(
            "/api/v1/auth/login",
            json={
                "student_id": student_id,
                "recovery_code": recovery_code,
                "client_mode": "extension_session_fallback",
            },
            headers={"origin": EXTENSION_ORIGIN},
        )
        assert login_res.status_code == 200
        login_data = login_res.json()
        token_2 = login_data["access_token"]
        refresh_2 = login_data["refresh_token"]
        csrf_2 = login_data["csrf_token"]

        # Verify both sessions work before account deletion
        res_dev1 = await dev1_client.get(
            "/api/v1/curriculum/my-curriculum",
            headers={"Authorization": f"Bearer {token_1}"},
        )
        assert res_dev1.status_code == 200

        res_dev2 = await dev2_client.get(
            "/api/v1/curriculum/my-curriculum",
            headers={"Authorization": f"Bearer {token_2}"},
        )
        assert res_dev2.status_code == 200

        # 3. Delete account using Device 1
        del_res = await dev1_client.delete(
            "/api/v1/auth/delete-account",
            headers={
                "Authorization": f"Bearer {token_1}",
                "x-csrf-token": csrf_1,
                "origin": WEB_ORIGIN,
            },
        )
        assert del_res.status_code == 200

        # 4. Verify Device 1 tokens are invalidated
        after_dev1 = await dev1_client.get(
            "/api/v1/curriculum/my-curriculum",
            headers={"Authorization": f"Bearer {token_1}"},
        )
        assert after_dev1.status_code == 401
        assert "Student account does not exist or has been deleted." in after_dev1.json()["detail"]

        ref_fail_1 = await dev1_client.post(
            "/api/v1/auth/refresh",
            json={"client_mode": "extension_session_fallback", "refresh_token": refresh_1},
            headers={"origin": EXTENSION_ORIGIN, "x-csrf-token": csrf_1},
        )
        assert ref_fail_1.status_code == 401
        assert "Invalid refresh token" in ref_fail_1.json()["detail"]

        # 5. Verify Device 2 tokens are ALSO completely invalidated
        after_dev2 = await dev2_client.get(
            "/api/v1/curriculum/my-curriculum",
            headers={"Authorization": f"Bearer {token_2}"},
        )
        assert after_dev2.status_code == 401
        assert "Student account does not exist or has been deleted." in after_dev2.json()["detail"]

        ref_fail_2 = await dev2_client.post(
            "/api/v1/auth/refresh",
            json={"client_mode": "extension_session_fallback", "refresh_token": refresh_2},
            headers={"origin": EXTENSION_ORIGIN, "x-csrf-token": csrf_2},
        )
        assert ref_fail_2.status_code == 401
        assert "Invalid refresh token" in ref_fail_2.json()["detail"]


@pytest.mark.asyncio
async def test_concurrent_turn_during_account_deletion(tmp_path):
    """
    1. Execute tutor turn and account deletion concurrently.
    2. Verify consistent terminal state across database tables.
    3. Verify no orphaned database records (zero Student, RefreshToken, AudioArtifact, Session rows).
    4. Avoid flaky timing-based assertions; verify database integrity and 401 on subsequent requests.
    """
    db_file = tmp_path / "test_concurrency_deletion.db"
    db_url = f"sqlite+aiosqlite:///{db_file}"
    engine = create_async_engine(
        db_url,
        connect_args={"check_same_thread": False, "timeout": 30},
    )

    @event.listens_for(engine.sync_engine, "connect")
    def _set_fk(dbapi_conn, record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.close()

    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA foreign_keys=ON;"))
        await conn.execute(text("PRAGMA journal_mode=WAL;"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text(CREATE_AUDIO_TRIGGER_SQL))

    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db

    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as conc_client:
            # 1. Register student
            reg = await conc_client.post(
                "/api/v1/auth/register",
                json={
                    "nickname": "ConcDelStudent",
                    "education_level": "school",
                    "grade_or_year": 8,
                    "group_stream": None,
                },
            )
            assert reg.status_code == 201
            reg_data = reg.json()
            student_id = reg_data["student_id"]
            token = reg_data["access_token"]
            signed_csrf = reg_data["csrf_token"]

            headers = {
                "Authorization": f"Bearer {token}",
                "x-csrf-token": signed_csrf,
                "origin": WEB_ORIGIN,
            }

            # 2. Concurrently execute tutor turn and account deletion
            async def run_turn():
                return await conc_client.post(
                    "/api/v1/tutor/turn",
                    json={"user_message": "Explain force and laws of motion."},
                    headers=headers,
                )

            async def run_delete():
                return await conc_client.delete(
                    "/api/v1/auth/delete-account",
                    headers=headers,
                )

            results = await asyncio.gather(run_turn(), run_delete(), return_exceptions=True)
            turn_res, del_res = results[0], results[1]

            # Neither operation should cause unhandled server crashes (500)
            if not isinstance(turn_res, BaseException):
                assert turn_res.status_code in (200, 401), f"Turn returned unexpected status: {turn_res.status_code}"
            if not isinstance(del_res, BaseException):
                assert del_res.status_code == 200, f"Delete returned unexpected status: {del_res.status_code}"

            # 3. Verify terminal database state: Student and all cascade entities must be absent
            async with session_factory() as verify_session:
                st_res = await verify_session.execute(select(Student).where(Student.id == student_id))
                assert st_res.scalar_one_or_none() is None, "Student record must be permanently deleted"

                rt_res = await verify_session.execute(
                    select(func.count(RefreshToken.id)).where(RefreshToken.student_id == student_id)
                )
                assert rt_res.scalar() == 0, "All RefreshToken records must be deleted"

                art_res = await verify_session.execute(
                    select(func.count(AudioArtifact.id)).where(AudioArtifact.student_id == student_id)
                )
                assert art_res.scalar() == 0, "All AudioArtifact records must be deleted"

                sess_res = await verify_session.execute(
                    select(func.count(ConversationSession.id)).where(ConversationSession.student_id == student_id)
                )
                assert sess_res.scalar() == 0, "All ConversationSession records must be deleted"

            # 4. Verify subsequent request with the old access token returns 401
            final_res = await conc_client.get("/api/v1/curriculum/my-curriculum", headers=headers)
            assert final_res.status_code == 401
            assert "Student account does not exist or has been deleted." in final_res.json()["detail"]

    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
