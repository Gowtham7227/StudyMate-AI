# ==============================================================================
# AI Student Tutor Backend — Production Container Image
# ==============================================================================
# Multi-stage build using Step 2 pinned manifest (backend/requirements.txt).
# Base Python 3.14-slim matches the verified .venv interpreter (Python 3.14.6)
# where all 68 workspace dependencies and unit/integration suites are validated.
#
# Notes:
# - Never bake .env files, secrets, or SQLite tutor_app.db files into the image.
# - Do NOT auto-run schema migrations per worker on container startup; execute
#   migrations once via an explicit pre-release job:
#     python -m backend.app.db.migrations.runner
# - Optional PostgreSQL/Redis/S3 drivers (backend/requirements-prod.txt) are not
#   installed until explicitly locked in an authorized build step.

# ------------------------------------------------------------------------------
# Stage 1: Dependency Wheel Builder
# ------------------------------------------------------------------------------
FROM python:3.14-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# Build tools needed only if any wheel requires native compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /build/requirements.txt
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r /build/requirements.txt

# ------------------------------------------------------------------------------
# Stage 2: Minimal Non-Root Runtime Image
# ------------------------------------------------------------------------------
FROM python:3.14-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/opt/venv/bin:$PATH" \
    UVICORN_HOST=0.0.0.0 \
    UVICORN_PORT=8000 \
    UVICORN_WORKERS=1 \
    UVICORN_GRACEFUL_SHUTDOWN_SECONDS=30 \
    FORWARDED_ALLOW_IPS=127.0.0.1 \
    AUDIO_STORAGE_DIR=/var/lib/ai-tutor/audio \
    TTS_TEMP_STORAGE_DIR=/var/lib/ai-tutor/tts_tmp

WORKDIR /app

# Install minimal runtime OS binaries:
# - ffmpeg: audio normalization / conversion fallback (audio_converter.py)
# - ca-certificates: outbound HTTPS verification for AI provider APIs
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create dedicated unprivileged system user and durable local audio directories
RUN groupadd --system --gid 10001 appuser \
    && useradd --system --uid 10001 --gid appuser --home-dir /app --shell /usr/sbin/nologin appuser \
    && mkdir -p /var/lib/ai-tutor/audio /var/lib/ai-tutor/tts_tmp \
    && chown -R appuser:appuser /app /var/lib/ai-tutor

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appuser backend/app /app/backend/app
COPY --chown=appuser:appuser backend/scripts /app/backend/scripts
COPY --chown=appuser:appuser backend/requirements.txt /app/backend/requirements.txt

USER appuser

EXPOSE 8000

# Ensure Uvicorn master receives SIGTERM directly for graceful shutdown
STOPSIGNAL SIGTERM

# Pure process liveness probe (zero DB or live AI network calls)
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health/live', timeout=3).status == 200 else 1)"]

# Exec form runs GracefulVoiceServer directly as PID 1 and honors SIGTERM
# while reading UVICORN_* and FORWARDED_ALLOW_IPS from the runtime environment.
CMD ["python", "-m", "backend.app.server"]
