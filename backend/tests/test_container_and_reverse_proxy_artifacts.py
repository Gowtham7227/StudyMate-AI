"""
Phase 6.5D — Step 3: Container, Reverse Proxy, Compose & Graceful Shutdown Contract Tests.

Pure static artifact validation + isolated lifecycle shutdown tests (zero Docker builds,
zero container launches, zero live PostgreSQL/Redis/S3/AI calls).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import yaml
import pytest

from backend.app.db.init_db import init_db
from backend.app.db.session import has_initialized_engine, reset_database_engine
from backend.app.main import app, lifespan
from backend.app.services.audio_cleanup_scheduler import start_audio_cleanup_scheduler

ROOT = Path(__file__).resolve().parents[2]


def test_backend_dockerfile_security_and_runtime_contracts():
    content = (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    active = "\n".join(
        line for line in content.splitlines() if line.strip() and not line.strip().startswith("#")
    )
    assert "FROM python:3.14-slim AS builder" in active
    assert "FROM python:3.14-slim AS runtime" in active
    assert "COPY backend/requirements.txt" in active
    assert "USER appuser" in active
    assert "WORKDIR /app" in active
    assert "PYTHONPATH=/app" in active
    assert "STOPSIGNAL SIGTERM" in active
    assert 'CMD ["python", "-m", "backend.app.server"]' in active
    assert "exec uvicorn backend.app.main:app" not in active
    assert "UVICORN_HOST=" in active
    assert "UVICORN_PORT=" in active
    assert "UVICORN_WORKERS=" in active
    assert "UVICORN_GRACEFUL_SHUTDOWN_SECONDS=" in active
    assert "FORWARDED_ALLOW_IPS=" in active
    assert "/api/v1/health/live" in active
    assert "HEALTHCHECK" in active
    assert "COPY .env" not in active
    assert "tutor_app.db" not in active
    assert "migrations.runner" not in active.split("CMD", 1)[1]


def test_frontend_dockerfile_and_spa_nginx_contracts():
    dockerfile = (ROOT / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM node:24-alpine AS builder" in dockerfile
    assert "COPY frontend/package.json frontend/package-lock.json ./" in dockerfile
    assert "RUN npm ci" in dockerfile
    assert "RUN npm run build" in dockerfile
    assert "FROM nginx:alpine AS runtime" in dockerfile

    spa_conf = (ROOT / "frontend" / "nginx.conf").read_text(encoding="utf-8")
    assert "try_files $uri $uri/ /index.html;" in spa_conf
    assert "Cache-Control" in spa_conf


def test_dockerignore_excludes_sensitive_and_ephemeral_artifacts():
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    lines = {line.strip() for line in dockerignore.splitlines() if line.strip() and not line.strip().startswith("#")}
    for required_exclude in (
        ".venv/",
        "node_modules/",
        ".env",
        ".env.*",
        "*.db",
        "*.db-wal",
        "*.db-shm",
        "backend/tutor_app.db*",
        "scratch/",
        "*.log",
        ".pytest_cache/",
        ".git",
    ):
        assert required_exclude in lines


def test_nginx_reverse_proxy_template_structure_and_routing():
    conf = (ROOT / "deploy" / "nginx" / "default.conf.template").read_text(encoding="utf-8")
    # Static structural brace balance check
    assert conf.count("{") == conf.count("}")

    assert "listen 443 ssl;" in conf
    assert "ssl_certificate" in conf
    assert "ssl_certificate_key" in conf
    assert "BEGIN PRIVATE KEY" not in conf
    assert "return 301 https://$host$request_uri;" in conf
    assert "client_max_body_size 10m;" in conf

    # WebSocket upgrade & timeouts on /api/v1/voice/stream
    assert "location = /api/v1/voice/stream" in conf
    assert "proxy_set_header Upgrade $http_upgrade;" in conf
    assert "proxy_set_header Connection $connection_upgrade;" in conf
    assert "proxy_read_timeout 3600s;" in conf
    assert "proxy_send_timeout 3600s;" in conf
    assert "proxy_buffering off;" in conf

    # Health, REST API, SPA, and trusted forwarded headers
    assert "location = /api/v1/health/live" in conf
    assert "location = /api/v1/health/ready" in conf
    assert "location /api/" in conf
    assert "X-Forwarded-For" in conf
    assert "X-Forwarded-Proto" in conf
    assert "Strict-Transport-Security" in conf


def test_compose_staging_yaml_parses_cleanly_and_isolates_unimplemented_adapters():
    raw_yaml = (ROOT / "compose.staging.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(raw_yaml)
    assert isinstance(data, dict)

    services = data["services"]
    for svc in ("postgres", "migrate", "api", "frontend", "proxy", "redis", "minio"):
        assert svc in services

    assert "migrations" in services["migrate"]["profiles"]
    assert "future-distributed" in services["redis"]["profiles"]
    assert "future-distributed" in services["minio"]["profiles"]
    assert "redis" not in services["api"]["depends_on"]
    assert "minio" not in services["api"]["depends_on"]

    api_env = services["api"]["environment"]
    assert api_env["UVICORN_WORKERS"] == "1"
    assert api_env["VOICE_COORDINATOR_MODE"] == "local"
    assert api_env["AUDIO_STORAGE_PROVIDER"] == "local"
    assert api_env["JOB_COORDINATOR_MODE"] == "local"
    assert api_env["PROVIDER_HEALTH_MODE"] == "local"
    assert api_env["TELEMETRY_SINK_MODE"] == "local"
    assert api_env["MOCK_AI_SERVICES"] == "0"

    for vol in ("pg_data", "audio_data", "redis_data", "minio_data"):
        assert vol in data["volumes"]


@pytest.mark.asyncio
async def test_lifespan_graceful_shutdown_stops_scheduler_closes_coordinators_and_engine(monkeypatch, tmp_path):
    await reset_database_engine()
    db_file = tmp_path / "shutdown_check.db"
    db_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"

    from sqlalchemy.ext.asyncio import create_async_engine

    init_eng = create_async_engine(db_url, connect_args={"check_same_thread": False})
    await init_db(target_engine=init_eng)
    await init_eng.dispose()

    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy_gemini_non_live")
    monkeypatch.setenv("GNANI_API_KEY", "dummy_gnani_non_live")
    monkeypatch.setenv("AUDIO_CLEANUP_SCHEDULER_ENABLED", "true")
    monkeypatch.setenv("AUDIO_CLEANUP_STARTUP_JITTER_SECONDS", "0")
    monkeypatch.setenv("AUDIO_STORAGE_DIR", str(tmp_path / "audio"))
    monkeypatch.setenv("TTS_TEMP_STORAGE_DIR", str(tmp_path / "tts_tmp"))
    monkeypatch.delenv("MOCK_AI_SERVICES", raising=False)

    async with lifespan(app):
        assert app.state.shutting_down is False
        assert app.state.audio_cleanup_scheduler is not None
        assert app.state.job_coordinator is not None

    assert app.state.shutting_down is True
    assert app.state.audio_cleanup_scheduler is None
    assert app.state.audio_cleanup_task is None
    assert app.state.job_coordinator is None
    assert app.state.voice_coordinator is None
    assert has_initialized_engine() is False

    # Refuse starting new scheduler tasks once shutdown has begun
    fake_app = SimpleNamespace(state=SimpleNamespace(shutting_down=True))
    assert start_audio_cleanup_scheduler(fake_app, storage_dir=str(tmp_path / "audio")) is None
