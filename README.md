# AI Student Tutor Multi-Agent

An enterprise voice-first, bilingual (**English**, **Telugu**, and **Tanglish**) conversational AI Student Tutor platform built with a **7-agent LangGraph** orchestration graph, an async **FastAPI** backend with full-duplex WebSocket streaming, a **React 18 + Vite** web interface, and a **Chrome MV3 Side Panel** extension.

- **Curriculum Coverage (`main.py` / `curriculum_resolver`)**:
  - **School (Classes 1–10)**: `school:1-10`
  - **Intermediate (1st & 2nd Year / Classes 11–12)**: `intermediate:1-2:MPC` and `intermediate:1-2:BiPC`

---

## Architecture Overview

### 1. Seven-Agent LangGraph Orchestration (`backend/app/agents/`)
`create_agent_graph()` in `backend/app/agents/graph.py` compiles a bounded `StateGraph(AgentState)` with conditional routing, loop guards (`DEFAULT_MAX_LOOPS`), and a 6-hop circuit breaker (`MAX_GRAPH_HOPS` -> `circuit_breaker_node`) plus `out_of_scope_node`:

1. **`MasterOrchestrator`** (`backend/app/agents/orchestrator.py`) — Entry point classifying intent and routing across `WorkflowType` flows.
2. **`StudyPlanner`** (`backend/app/agents/planner.py`) — Generates structured study plans and collaborative learning sequences.
3. **`TeachingAgent`** (`backend/app/agents/teacher.py`) — Delivers curriculum-grounded explanations and concept remediation.
4. **`QuizAgent`** (`backend/app/agents/quiz.py`) — Generates interactive curriculum quizzes and follow-up challenges.
5. **`EvaluationAgent`** (`backend/app/agents/evaluation.py`) — Evaluates student answers before deterministic handoff to `PerformanceAnalyst`.
6. **`PerformanceAnalyst`** (`backend/app/agents/performance.py`) — Analyzes mastery and routes remediation, mentorship, or follow-up quizzes.
7. **`StudentMentor`** (`backend/app/agents/mentor.py`) — Provides study guidance, encouragement, and progress reviews.

### 2. FastAPI Backend (`backend/app/`)
- **Application Factory & Routes** (`backend/app/main.py`): Mounts routers under `/api/v1`:
  - `/api/v1/auth` (`auth.py`) — Argon2id authentication, JWT access tokens, refresh token rotation & reuse detection (`backend/app/services/token_service.py`)
  - Curriculum, audio, tutor (`/api/v1/tutor`), progress, and voice (`/api/v1/voice/stream`) routers
  - Probe & telemetry routes: `/api/v1/health`, `/api/v1/health/live`, `/api/v1/health/ready`, and authenticated `/api/v1/diagnostics`
- **Graceful Runtime Entrypoint** (`backend/app/server.py`): `GracefulVoiceServer` (and `_GracefulMultiprocess`) subclasses `uvicorn.Server` to drain active voice WebSockets (`WS_1001_GOING_AWAY`) via `ShutdownCoordinator` on `SIGTERM`/`SIGINT` before transport shutdown.
- **Security & Observability**: `CORSMiddleware` (explicit origin allowlist; wildcard `*` rejected), `SecurityHeadersMiddleware`, `CSRFAndOriginMiddleware`, `CorrelationAndObservabilityMiddleware`, rate limiting (`backend/app/api/rate_limiter.py`), provider circuit breakers, and bounded operational telemetry (`backend/app/services/observability.py`).
- **Database & Migrations** (`backend/app/db/`): Async SQLAlchemy 2 ORM supporting local SQLite (`aiosqlite`) and PostgreSQL (`postgresql+asyncpg://...`), version-controlled additive migrations (`backend/app/db/migrations/runner.py`), and ORM schema parity auditing (`verify_schema_parity` in `backend/app/db/migrations/schema_audit.py`).

### 3. React 18 + Vite Frontend (`frontend/`) & Chrome Extension (`extension/`)
- **Web App (`frontend/`)**: React `18.3`, TypeScript `5.7`, Vite `6.0`, KaTeX math rendering, streaming voice recorder/player (`StreamingAudioRecorder.ts`, `StreamingAudioPlayer.ts`), progressive Markdown view, curriculum navigator, learner memory, and student progress dashboards.
- **Chrome Extension (`extension/`)**: Manifest V3 extension (`extension/manifest.json`) with side panel (`frontend/vite.sidepanel.config.ts`), popup, background service worker, and production packager (`scripts/package_extension.py`) enforcing HTTPS-only `host_permissions` and stripping `localhost` / `127.0.0.1` for release packages.

### 4. Voice Pipeline & Integrations
- **Full-Duplex WebSocket Gateway (`WS /api/v1/voice/stream`)**: First-frame JWT authentication, bounded audio buffering with backpressure, turn fencing, and streaming sentence accumulation (`streaming_sentence_accumulator.py`).
- **Provider Adapters (`backend/app/services/voice_factory.py`)**:
  - **LLM**: Google Gemini (`LLM_PROVIDER=gemini`, `backend/app/services/llm_service.py` via `google-genai`)
  - **STT**: Gnani Prisma (`STT_PROVIDER=gnani`, `backend/app/services/stt_service.py` via `gnani-vachana`)
  - **TTS**: Gnani Timbre (`TTS_PROVIDER=gnani`, `backend/app/services/tts_service.py` via `gnani-vachana`)
  - **Audio Conversion & Cleanup**: `imageio-ffmpeg` / system `ffmpeg` (`audio_converter.py`), local artifact storage (`audio_storage.py`), and scheduled cleanup (`audio_cleanup_scheduler.py`).

---

## Project Layout & Dependency Manifests

```text
├── .github/workflows/ci.yml        # Multi-job CI validation & release-gate pipeline
├── backend/
│   ├── app/                        # FastAPI gateway, LangGraph agents, DB models/migrations, services
│   ├── docs/                       # Operations checklist, DB backup/recovery runbook, audits
│   ├── scripts/                    # Maintenance utilities (backup/restore, audio cleanup, FK repair, benchmark)
│   ├── tests/                      # Pytest unit, concurrency, contract, and PostgreSQL CI smoke suites
│   ├── Dockerfile                  # Multi-stage python:3.14-slim non-root container (`python -m backend.app.server`)
│   ├── requirements.txt            # Core FastAPI runtime dependencies (exact pins)
│   ├── requirements-dev.txt        # Includes backend/requirements.txt + pytest, pytest-asyncio, httpx, requests
│   └── requirements-prod.txt       # Guidance & placeholders for optional PG/Redis/S3 production drivers
├── deploy/nginx/
│   └── default.conf.template       # HTTPS + REST + long-lived WSS reverse proxy template
├── extension/                      # Chrome MV3 extension source
├── frontend/                       # React 18 + TypeScript + Vite SPA & extension sidepanel build
├── scripts/package_extension.py    # Reproducible extension packager
├── compose.staging.yaml            # Local/staging Docker Compose stack
├── pytest.ini                      # Pytest config (`testpaths = backend/tests`, `integration` & `postgres_integration` markers)
├── .env.example                    # Local API key & optional VAD tuning template
├── .env.prod.example               # Strict production/staging environment variable template
└── requirements.txt                # Legacy CLI-only manifest (see note below)
```

### Root `requirements.txt` Status (Legacy-Only Artifact)
- **Active backend dependencies** live exclusively in `backend/requirements.txt` (runtime), `backend/requirements-dev.txt` (development/CI testing), and `backend/requirements-prod.txt` (optional production infrastructure drivers).
- **Root `requirements.txt`** contains only the pre-refactor single-script CLI dependencies (`gnani-vachana`, `google-genai`, `sounddevice`, `soundfile`, `numpy`, `python-dotenv`). A repository-wide scan confirms **no application module, test suite, Dockerfile, script, or CI workflow uses root `requirements.txt`**. It is preserved unmodified for backward reference; you may safely exclude or remove it in a future cleanup if legacy desktop CLI support is not needed.

---

## Local Setup (Windows PowerShell)

### Prerequisites
- **Python**: `3.14` recommended (matches `.venv`, `backend/Dockerfile`, and `.github/workflows/ci.yml`)
- **Node.js**: `24` (matches CI `frontend` and `extension-release-validation` jobs)

### 1. Create Python Virtual Environment & Install Backend Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements-dev.txt
```

### 2. Install Frontend Dependencies
```powershell
Push-Location frontend
npm ci
Pop-Location
```

### 3. Configure Environment Variables (Templates Only)
Create your local `.env` from `.env.example` (never commit `.env` or real credentials):
```powershell
Copy-Item .env.example .env
```

Key environment variables defined in `.env.example`, `.env.prod.example`, and `backend/app/config.py`:
- **Required AI Provider Keys**: `GNANI_API_KEY`, `GEMINI_API_KEY` (and optional `LLM_PROVIDER`, `STT_PROVIDER`, `TTS_PROVIDER`; never enable `MOCK_AI_SERVICES=1` in strict `production`/`staging` modes).
- **Runtime & Database**: `ENVIRONMENT` (`development` | `dev` | `local` | `test` | `testing` | `staging` | `stage` | `production` | `prod`), `AI_TUTOR_ENV_FILE`, `DATABASE_URL` (defaults to local SQLite in dev; PostgreSQL `postgresql+asyncpg://...` required in strict modes unless `ALLOW_SQLITE_IN_STRICT_ENV=true`).
- **Security & Proxy Trust (mandatory in strict modes)**: `SECRET_KEY` (>= 32-char high-entropy secret), `ALLOWED_ORIGINS` (comma-separated origins, no wildcards), `TRUSTED_PROXY_IPS`, `FORWARDED_ALLOW_IPS`, `COOKIE_SECURE`, `COOKIE_SAMESITE`.
- **Single-Instance Local Modes**: `VOICE_COORDINATOR_MODE=local`, `AUDIO_STORAGE_PROVIDER=local`, `JOB_COORDINATOR_MODE=local` (`local` or `postgres`), `PROVIDER_HEALTH_MODE=local`, `TELEMETRY_SINK_MODE=local`.

See `.env.prod.example` and `backend/docs/PRODUCTION_RELEASE_CHECKLIST.md` for the full production variable reference and security gates.

---

## Running Locally

### 1. Initialize & Verify Database Migrations
```powershell
python -m backend.app.db.migrations.runner
python -m backend.app.db.migrations.runner --check
```

### 2. Start the FastAPI Backend (`GracefulVoiceServer`)
```powershell
python -m backend.app.server
```
Default bind settings (`build_uvicorn_config` in `backend/app/server.py`): host `0.0.0.0` (`UVICORN_HOST`), port `8000` (`UVICORN_PORT`), single worker (`UVICORN_WORKERS=1`).

### 3. Start the Frontend Dev Server (Separate PowerShell Terminal)
```powershell
Push-Location frontend
npm run dev
Pop-Location
```

### 4. Package Chrome Extension (Production HTTPS Example)
```powershell
python scripts/package_extension.py --env production --api-url https://api.tutor.example.com/api/v1 --out-dir dist_extension
```
*(Or omit `--out-dir` to output into `dist_extension/`, which is excluded by `.gitignore`.)*

---

## Testing Instructions

All commands below match `.github/workflows/ci.yml` and `pytest.ini`:

### Backend Offline Suites (Isolated in 3 Deterministic Batches)
Before running offline backend tests, ensure `ENVIRONMENT=development` and point `DATABASE_URL` to a disposable temporary SQLite database, then run migrations:
```powershell
python -m backend.app.db.migrations.runner
python -m backend.app.db.migrations.runner --check

# Batch 1: WebSocket Gateway, Shutdown & Coordinator
python -m pytest `
  backend/tests/test_voice_websocket_gateway.py `
  backend/tests/test_graceful_websocket_shutdown.py `
  backend/tests/test_voice_session_coordinator.py -v

# Batch 2: Full-Duplex Voice & Streaming Audio Suites
python -m pytest `
  backend/tests/test_full_duplex_voice_session.py `
  backend/tests/test_end_to_end_streaming_voice.py `
  backend/tests/test_streaming_stt_integration.py `
  backend/tests/test_streaming_tts_integration.py `
  backend/tests/test_streaming_voice_contracts.py `
  backend/tests/test_streaming_telemetry.py `
  backend/tests/test_streaming_sentence_accumulator.py `
  backend/tests/test_full_audio_playback.py `
  backend/tests/test_voice_architecture.py -v

# Batch 3: All Remaining Non-Integration Suites
python -m pytest -m "not integration" `
  --ignore=backend/tests/test_live_integrations.py `
  --ignore=backend/tests/test_postgres_ci_integration.py `
  --ignore=backend/tests/test_voice_websocket_gateway.py `
  --ignore=backend/tests/test_graceful_websocket_shutdown.py `
  --ignore=backend/tests/test_voice_session_coordinator.py `
  --ignore=backend/tests/test_full_duplex_voice_session.py `
  --ignore=backend/tests/test_end_to_end_streaming_voice.py `
  --ignore=backend/tests/test_streaming_stt_integration.py `
  --ignore=backend/tests/test_streaming_tts_integration.py `
  --ignore=backend/tests/test_streaming_voice_contracts.py `
  --ignore=backend/tests/test_streaming_telemetry.py `
  --ignore=backend/tests/test_streaming_sentence_accumulator.py `
  --ignore=backend/tests/test_full_audio_playback.py `
  --ignore=backend/tests/test_voice_architecture.py -v
```

### Live PostgreSQL Service Smoke Tests (`postgres_integration`)
Requires a running PostgreSQL instance (`DATABASE_URL=postgresql+asyncpg://...`) and `asyncpg` installed:
```powershell
python -m pytest backend/tests/test_postgres_ci_integration.py -m postgres_integration -v
```

### Frontend Typecheck, Tests & Production Build
```powershell
Push-Location frontend
npx tsc --noEmit
npm test
npm run build
Pop-Location
```

---

## Docker & Staging Compose Architecture

- **`backend/Dockerfile`**: Two-stage `python:3.14-slim` build installing `backend/requirements.txt`, runtime `ffmpeg` + `ca-certificates`, non-root `appuser` (`10001`), `STOPSIGNAL SIGTERM`, `/api/v1/health/live` healthcheck, and entrypoint `python -m backend.app.server`.
- **`frontend/Dockerfile` + `frontend/nginx.conf`**: Builds the Vite SPA and serves static assets with immutable caching on `/assets/` and no-cache fallback on `index.html`.
- **`compose.staging.yaml` + `deploy/nginx/default.conf.template`**:
  - `postgres` (`postgres:16-alpine`) on isolated `backend_net`
  - One-shot `migrate` service (`--profile migrations`) running `python -m backend.app.db.migrations.runner`
  - Single-worker `api` (`UVICORN_WORKERS=1`) with local audio volume (`/var/lib/ai-tutor/audio`)
  - `frontend` SPA container and TLS-terminating `proxy` (`nginx:alpine` on HTTP `:8080`, HTTPS/WSS `:8443`, proxying `/api/v1/voice/stream`, `/api/`, and `/`)
  - Optional `redis` and `minio` services remain gated under `--profile future-distributed`.

---

## CI Workflow Overview (`.github/workflows/ci.yml`)

Configured with least-privilege `permissions: contents: read`, `persist-credentials: false`, immutable 40-character action commit SHAs, and **zero automatic publish/push/deploy steps**:

1. **`backend-offline`** — Temp SQLite migration check + isolated offline pytest Batches 1–3 + pinned `pip-audit==2.10.1`.
2. **`backend-postgres-migrations`** — Ephemeral `postgres:16-alpine` service + pinned `asyncpg==0.31.0` + migrations/`--check` + live `postgres_integration` smoke tests + dialect/concurrency suites.
3. **`frontend`** — `npm ci`, `npx tsc --noEmit`, `npm test`, `npm run build`, and `npm audit --audit-level=high`.
4. **`extension-release-validation`** — Runs `scripts/package_extension.py` and asserts HTTPS-only manifest & zero `localhost` leakage.
5. **`docker-validation`** — `docker compose -f compose.staging.yaml config --quiet` and Buildx build verification (`push: false`, `load: false`).
6. **`release-gate`** — Aggregates all 5 validation jobs and requires manual review/approval before deployment (`backend/docs/PRODUCTION_RELEASE_CHECKLIST.md`).

---

## Known Limitations & Future Work

- **Single-Worker API Constraint**: Redis-backed `VoiceSessionCoordinator`, `ProviderHealthRegistry`, `JobCoordinator`, distributed rate limiting, and S3/MinIO `boto3` audio storage adapters are not yet implemented. Deploy with `UVICORN_WORKERS=1` and `local` modes (`AUDIO_STORAGE_PROVIDER=local`, `VOICE_COORDINATOR_MODE=local`, `PROVIDER_HEALTH_MODE=local`, `TELEMETRY_SINK_MODE=local`).
- **Optional Production Drivers**: `backend/Dockerfile` installs `backend/requirements.txt`; PostgreSQL drivers (`asyncpg` / `psycopg`) and optional Redis/`boto3`/Alembic integrations listed in `backend/requirements-prod.txt` and `backend/app/db/migrations/ALEMBIC_BLOCKER.md` must be locked in an authorized image build before live PostgreSQL/multi-worker rollout.
- **GitHub Runner Verification Pending**: CI workflow changes and live `postgres:16-alpine` smoke tests have been validated offline locally; end-to-end execution on GitHub-hosted Linux runners remains to be triggered on GitHub.
