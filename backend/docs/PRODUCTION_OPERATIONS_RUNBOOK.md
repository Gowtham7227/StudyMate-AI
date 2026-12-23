# StudyMate AI — Production Operations & Incident Runbook (Phase O)

> **Governance & Safety Boundary**
> This document defines operational readiness standards for StudyMate AI (Phases A–O). No secrets, `.env` files, credentials, or production database contents are ever stored in Git. Keep runtime autonomy (agent orchestration, strategy adaptation, task scheduling) strictly isolated from software-change governance (no autonomous weight updates, code rewrites, prompt-policy mutation, or auto-deploys).

---

## 1. Environment Configuration Requirements (Names Only)

Never commit or log values for secret environment variables.

- **Runtime Mode & Security**: `ENVIRONMENT` (`production` / `staging` / `development`), `AI_TUTOR_ENV_FILE`, `SECRET_KEY` (>= 32 chars CSPRNG), `ALLOWED_ORIGINS` (explicit HTTPS / chrome-extension origins; wildcard `*` prohibited), `COOKIE_SECURE`, `COOKIE_SAMESITE`, `ACCESS_TOKEN_EXPIRE_MINUTES`, `TRUSTED_PROXY_IPS`, `FORWARDED_ALLOW_IPS`.
- **Database**: `DATABASE_URL` (`postgresql+asyncpg://...` required in strict environments), `ALLOW_SQLITE_IN_STRICT_ENV` (`false`), `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`, `DB_POOL_TIMEOUT_SECONDS`, `DB_POOL_RECYCLE_SECONDS`.
- **AI Providers & Limits**: `MOCK_AI_SERVICES` (`0`/unset in strict envs; `1` aborts startup), `LLM_PROVIDER`, `STT_PROVIDER`, `TTS_PROVIDER`, `GEMINI_API_KEY`, `GNANI_API_KEY`, `GEMINI_PRIMARY_MODEL`, `GEMINI_FALLBACK_MODELS`, `LLM_DEFAULT_TIMEOUT_SECONDS`, `LLM_DEFAULT_CHUNK_IDLE_TIMEOUT_SECONDS`, `TEACHER_LLM_TIMEOUT_SECONDS`, `TTS_TIMEOUT_SECONDS`, `MAX_TTS_PARALLEL_CONCURRENCY`, `MAX_TTS_SPEECH_CHARS`.
- **Rate Limits & Quotas**: `RATE_LIMIT_PROVIDER_LLM_PER_MIN`, `RATE_LIMIT_PROVIDER_STT_PER_MIN`, `RATE_LIMIT_PROVIDER_TTS_PER_MIN`, `RATE_LIMIT_WS_CONNECT_IP_PER_MIN`, `RATE_LIMIT_WS_CONNECT_STUDENT_PER_MIN`, `RATE_LIMIT_VOICE_TURN_PER_MIN`.
- **Coordinators & Schedulers**: `VOICE_COORDINATOR_MODE`, `JOB_COORDINATOR_MODE`, `AUDIO_CLEANUP_SCHEDULER_ENABLED`, `LEARNING_RUNTIME_SCHEDULER_ENABLED`, `LEARNING_RUNTIME_INTERVAL_SECONDS`, `LEARNING_RUNTIME_BATCH_SIZE`, `UVICORN_GRACEFUL_SHUTDOWN_SECONDS`.
- **Observability & Circuit Breakers**: `PROVIDER_HEALTH_MODE`, `PROVIDER_CB_FAILURE_THRESHOLD`, `PROVIDER_CB_COOLDOWN_SECONDS`, `UNHEALTHY_RETRY_TTL_SECONDS`, `TELEMETRY_SINK_MODE`, `TELEMETRY_MAX_EVENTS`.

---

## 2. Deployment Prerequisites & Architecture Constraints

1. All 6 GitHub Actions CI gates pass cleanly on the target commit (`backend-offline`, `backend-postgres-migrations`, `frontend`, `extension-release-validation`, `docker-validation`, `release-readiness-gate`).
2. **Single-Worker Guard**: Unless distributed Redis coordination (`VOICE_COORDINATOR_MODE=redis`, `JOB_COORDINATOR_MODE=redis`, `PROVIDER_HEALTH_MODE=redis`) and S3 object storage (`AUDIO_STORAGE_PROVIDER=s3`) are explicitly provisioned, run **one API worker (`UVICORN_WORKERS=1`)** backed by durable local/PostgreSQL storage.
3. Containerized deployment builds cleanly via `backend/Dockerfile`, `frontend/Dockerfile`, and `compose.staging.yaml` with no hardcoded credentials.

---

## 3. Database Migration, Backup & Recovery Procedure

See also [DATABASE_BACKUP_AND_RECOVERY_RUNBOOK.md](DATABASE_BACKUP_AND_RECOVERY_RUNBOOK.md) and [PRODUCTION_RELEASE_CHECKLIST.md](PRODUCTION_RELEASE_CHECKLIST.md).

1. Take an isolated PostgreSQL snapshot and confirm WAL archiving health before running migrations.
2. Execute additive migrations once in an isolated pre-deploy step:
   ```bash
   python -m backend.app.db.migrations.runner
   python -m backend.app.db.migrations.runner --check
   ```
3. Verify schema parity (`verify_schema_parity`) exits cleanly with 0 pending revisions.
4. Migrations in `backend/app/db/migrations/revisions/` are strictly additive (`checkfirst=True` / additive columns & indexes) so previous container versions remain schema-safe during rollback.

---

## 4. Health, Readiness & Worker Lifecycle

- **Liveness (`GET /api/v1/health/live`)**: Zero DB or external AI calls; verifies FastAPI event loop responsiveness (`200 {"status":"alive"}`).
- **Readiness (`GET /api/v1/health/ready`)**: Executes a 2s bounded `SELECT 1` DB check, checks adapter initialization, coordinator modes, open circuit count, and `learning_runtime` status (`scheduler_enabled`, `shutting_down`). Returns `503` if DB or required strict adapters are unavailable.
- **Diagnostics (`GET /api/v1/diagnostics`)**: Authenticated endpoint returning `provider_health`, bounded telemetry summary, recent redacted operational events, and runtime scheduler status. Never exposes student names, prompts, raw answers, transcripts, or keys.
- **Worker Shutdown**: On SIGTERM/lifespan shutdown:
  1. `app.state.shutting_down = True`
  2. `ShutdownCoordinator.initiate_drain` drains active voice WebSockets cleanly (`1001`) and awaits shielded DB commits.
  3. `stop_audio_cleanup_scheduler` & `stop_learning_runtime_scheduler` cancel loops cleanly; `LearningRuntimeWorker` catches `CancelledError` and immediately releases claimed `LearningTask` leases back to `scheduled`.
  4. Coordinators close and `reset_database_engine()` disposes pooled DB connections.

---

## 5. Incident Diagnosis & Provider Outage Handling

- **Gemini LLM Outage / Timeout / Open Circuit**:
  - Transient errors/timeouts trip per-model suppression (`mark_model_status(..., False)`) and automatically fail over through configured `GEMINI_FALLBACK_MODELS`.
  - Auth errors (`401`/`403`/`API_KEY_INVALID`) fail fast cleanly with redacted diagnostics.
  - Downstream optional agent failures after verified evaluation/progress trigger `completion_status="degraded_recovered"` to preserve student evaluation & mastery; standalone primary failures return HTTP `502` with bilingual apology and zero TTS waste.
- **Gnani STT / TTS Outage**:
  - If STT or TTS is unavailable, voice endpoints return sanitized `502` warnings without crashing sessions, and the frontend companion preserves user drafts/images and supports immediate fallback to text & visual learning.
- **Database Unavailability**:
  - `/api/v1/health/ready` transitions to `503`; unhandled exceptions trigger the global sanitized HTTP `500` handler returning a `correlation_id` for log lookup without stack trace leakage.

---

## 6. Rollback, Data Retention & Deletion

- **Rollback**: Stop rollout -> route proxy to previous immutable image digest -> verify `/api/v1/health/live`, `/api/v1/health/ready`, auth login, `/tutor/turn`, and `WSS /voice/stream`. Use PostgreSQL PITR in an isolated restore DB if data corruption occurred.
- **Data Retention & Privacy**:
  - Temporary uploaded/synthesized audio artifacts track explicit TTLs and sweep automatically via `audio_cleanup_scheduler`.
  - `image_attachment` raw bytes are cleared in `finally` immediately after turn execution and never stored in logs or telemetry.
  - Student memories (`student_learning_memories`) enforce expiration (`expires_at`) and support deletion/reset per authenticated `student_id`.

---

## 7. Security Review Checklist

- [ ] `ENVIRONMENT=production` enforced; `MOCK_AI_SERVICES` unset/`0`; strong CSPRNG `SECRET_KEY`.
- [ ] Strict HTTPS origins in `ALLOWED_ORIGINS`; TLS 1.2/1.3 & HSTS active at ingress.
- [ ] `SecurityHeadersMiddleware` & `CSRFAndOriginMiddleware` enabled for state-changing requests.
- [ ] WebSocket `/api/v1/voice/stream` rejects URL query tokens and untrusted origins.
- [ ] Rate limits active across auth, tutor turns, audio upload/TTS, and WebSocket connections.
- [ ] All endpoints enforce `current_student.id` ownership scoping and fail closed (`404`/`403`).
- [ ] Error responses and telemetry pass redaction filters (`redact_sensitive_text`, `sanitize_error_for_log`).
