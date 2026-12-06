import pytest
import os
from backend.app.main import lifespan, app

@pytest.mark.asyncio
async def test_mock_ai_services_allowed_in_development(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'dev_mock.db'}")
    monkeypatch.setenv("MOCK_AI_SERVICES", "1")
    monkeypatch.setenv("ENVIRONMENT", "development")
    async with lifespan(app):
        assert app.state.llm_service is not None
        assert app.state.stt_service is not None
        assert app.state.tts_service is not None

@pytest.mark.asyncio
async def test_mock_ai_services_allowed_in_test(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'test_mock.db'}")
    monkeypatch.setenv("MOCK_AI_SERVICES", "1")
    monkeypatch.setenv("ENVIRONMENT", "test")
    async with lifespan(app):
        assert app.state.llm_service is not None

@pytest.mark.asyncio
async def test_mock_ai_services_rejected_in_production(monkeypatch):
    monkeypatch.setenv("MOCK_AI_SERVICES", "1")
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(RuntimeError, match="SECURITY VIOLATION: MOCK_AI_SERVICES=1 cannot be enabled in production"):
        async with lifespan(app):
            pass

@pytest.mark.asyncio
async def test_mock_ai_services_rejected_in_prod(monkeypatch):
    monkeypatch.setenv("MOCK_AI_SERVICES", "1")
    monkeypatch.setenv("ENVIRONMENT", "prod")
    with pytest.raises(RuntimeError, match="SECURITY VIOLATION: MOCK_AI_SERVICES=1 cannot be enabled in production"):
        async with lifespan(app):
            pass

@pytest.mark.asyncio
async def test_mock_ai_services_disabled_normal_lifespan(monkeypatch, tmp_path):
    from sqlalchemy.ext.asyncio import create_async_engine
    from backend.app.db.init_db import init_db

    prod_db = tmp_path / "mock_guard_prod.db"
    db_url = f"sqlite+aiosqlite:///{prod_db}"
    mig_eng = create_async_engine(db_url, connect_args={"check_same_thread": False})
    await init_db(target_engine=mig_eng)
    await mig_eng.dispose()

    monkeypatch.delenv("MOCK_AI_SERVICES", raising=False)
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("ALLOW_SQLITE_IN_STRICT_ENV", "true")
    monkeypatch.setenv("SECRET_KEY", "test_strong_prod_secret_key_9f8e7d6c5b4a3210_xyz")
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://tutor.example.com")
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy_gemini_nonmock_key")
    monkeypatch.setenv("GNANI_API_KEY", "dummy_gnani_nonmock_key")
    # Without MOCK_AI_SERVICES and with valid migrated production config, startup succeeds
    async with lifespan(app):
        pass
