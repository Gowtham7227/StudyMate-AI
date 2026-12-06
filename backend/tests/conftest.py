import sqlite3
import pytest
from unittest.mock import AsyncMock, MagicMock
import httpx
from sqlalchemy import event, text
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from backend.app.db.models import Base
from backend.app.main import app
from backend.app.api.security import get_db
from backend.app.services.llm_service import LLMResponse, TokenUsage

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

@event.listens_for(Engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

@pytest.fixture
async def test_engine():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.execute(text("PRAGMA foreign_keys=ON;"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text(CREATE_AUDIO_TRIGGER_SQL))
    yield engine
    await engine.dispose()

@pytest.fixture
async def db_session(test_engine):
    async_session = async_sessionmaker(
        test_engine, class_=AsyncSession, expire_on_commit=False
    )
    async with async_session() as session:
        yield session

@pytest.fixture
def client(db_session):
    """FastAPI TestClient fixture with database dependency override and mocked AI services."""
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    transport = httpx.ASGITransport(app=app)

    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(return_value=LLMResponse(
        content="కాంతి పరావర్తన సూత్రాలు వివరణ.",
        model="gemini-3.5-flash-lite",
        usage=TokenUsage(total_tokens=25),
        latency_ms=80.0,
    ))
    app.state.llm_service = mock_llm

    mock_stt = MagicMock()
    mock_stt.transcribe = AsyncMock(return_value="కాంతి పరావర్తనం అంటే ఏమిటి?")
    app.state.stt_service = mock_stt

    mock_tts = MagicMock()
    mock_tts.synthesize = AsyncMock(return_value=b"RIFF" + (100).to_bytes(4, "little") + b"WAVE" + (b"\x00" * 92))
    app.state.tts_service = mock_tts

    yield httpx.AsyncClient(transport=transport, base_url="http://test")
    app.dependency_overrides.clear()
