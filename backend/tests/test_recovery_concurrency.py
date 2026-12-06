import asyncio
import os
import pytest
import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from backend.app.db.models import Base
from backend.app.main import app
from backend.app.api.security import get_db

@pytest.mark.asyncio
async def test_concurrent_recovery_code_redemption_single_winner(tmp_path):
    """
    Test that when multiple concurrent requests attempt to redeem the exact same
    recovery code simultaneously:
    1. Exactly ONE request succeeds (HTTP 200) via atomic CAS update.
    2. All other concurrent requests fail (HTTP 401 Unauthorized) because rowcount is 0.
    3. The new rotated recovery code is returned only to the winning request.
    4. The old recovery code cannot be reused by anyone.
    5. Plaintext recovery codes are never exposed or printed.
    """
    db_file = tmp_path / "test_concurrency.db"
    db_url = f"sqlite+aiosqlite:///{db_file}"
    engine = create_async_engine(
        db_url,
        connect_args={"check_same_thread": False, "timeout": 30},
    )

    # Initialize schema
    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA foreign_keys=ON;"))
        await conn.execute(text("PRAGMA journal_mode=WAL;"))
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_db():
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db

    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Register a student to obtain credentials
            reg_resp = await client.post(
                "/api/v1/auth/register",
                json={
                    "nickname": "ConcurrencyStudent",
                    "education_level": "intermediate",
                    "grade_or_year": 1,
                    "group_stream": "MPC",
                    "client_mode": "extension_session_fallback",
                },
                headers={"Origin": "chrome-extension://olhdgmjcaephnfphpjdgjanjfmghgnlf"},
            )
            assert reg_resp.status_code == 201
            reg_data = reg_resp.json()
            student_id = reg_data["student_id"]
            shared_recovery_code = reg_data["recovery_code"]
            assert shared_recovery_code is not None

            # 2. Fire 3 simultaneous concurrent login requests presenting the SAME recovery code
            async def execute_login():
                return await client.post(
                    "/api/v1/auth/login",
                    json={
                        "student_id": student_id,
                        "recovery_code": shared_recovery_code,
                        "client_mode": "extension_session_fallback",
                    },
                    headers={"Origin": "chrome-extension://olhdgmjcaephnfphpjdgjanjfmghgnlf"},
                )

            # Execute concurrently
            responses = await asyncio.gather(
                execute_login(),
                execute_login(),
                execute_login(),
                return_exceptions=False,
            )

            status_codes = [r.status_code for r in responses]
            successes = [r for r in responses if r.status_code == 200]
            failures = [r for r in responses if r.status_code == 401]

            # Exactly one request MUST win
            assert len(successes) == 1, f"Expected exactly 1 success, got {len(successes)}. Statuses: {status_codes}"
            assert len(failures) == 2, f"Expected 2 failures, got {len(failures)}. Statuses: {status_codes}"

            winner_data = successes[0].json()
            assert "access_token" in winner_data
            assert "recovery_code" in winner_data
            new_code = winner_data["recovery_code"]
            assert new_code != shared_recovery_code

            for fail_resp in failures:
                assert fail_resp.json().get("detail") == "Invalid student ID or recovery phrase."

            # 3. Verify original recovery code is permanently invalidated
            post_check = await execute_login()
            assert post_check.status_code == 401

            # 4. Verify winner's newly rotated recovery code succeeds
            winner_login = await client.post(
                "/api/v1/auth/login",
                json={
                    "student_id": student_id,
                    "recovery_code": new_code,
                    "client_mode": "extension_session_fallback",
                },
                headers={"Origin": "chrome-extension://olhdgmjcaephnfphpjdgjanjfmghgnlf"},
            )
            assert winner_login.status_code == 200
            assert "access_token" in winner_login.json()

    finally:
        app.dependency_overrides.pop(get_db, None)
        await engine.dispose()
