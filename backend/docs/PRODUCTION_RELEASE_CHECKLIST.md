# Production Release Checklist & Operations Runbook

> **Deployment Safety Mandate**
> Never run production deployment without passing every CI validation gate, verifying database backup + restore readiness, and obtaining explicit human sign-off. Never store real credentials, secrets, `.env` files, or TLS private keys in git or container images.

---

## 1. Pre-Release CI & Artifact Gates

- [ ] `backend-offline` passed (`pytest -m "not integration"`, `pip-audit`)
- [ ] `backend-postgres-migrations` passed against isolated PostgreSQL (`runner.py --check` + PostgreSQL migration/concurrency suites)
- [ ] `frontend` passed (`npm ci`, `npx tsc --noEmit`, `npm test`, `npm run build`, `npm audit --audit-level=high`)
- [ ] `extension-release-validation` passed (`package_extension.py --env production --api-url https://...`, verified HTTPS-only `host_permissions`)
- [ ] `docker-validation` passed (`compose.staging.yaml config`, `backend/Dockerfile`, `frontend/Dockerfile` builds without pushing)
- [ ] Single-instance deployment constraint verified: until Redis coordination (`VOICE_COORDINATOR_MODE=redis`, `PROVIDER_HEALTH_MODE=redis`) and S3 storage (`AUDIO_STORAGE_PROVIDER=s3`) are implemented and provisioned, deploy **only 1 API worker (`UVICORN_WORKERS=1`)** with local modes and durable storage volume.

---

## 2. Required Environment Variables (Names Only)

### Environment, Secrets & Security Headers
- `ENVIRONMENT` (`production` or `staging`)
- `AI_TUTOR_ENV_FILE` *(optional if injected directly via secret manager/orchestrator)*
- `SECRET_KEY` *(>= 32-char CSPRNG high-entropy secret; shared consistently across workers/restarts)*
- `ENABLE_HSTS`, `SECURITY_X_CONTENT_TYPE_OPTIONS`, `SECURITY_X_FRAME_OPTIONS`, `SECURITY_REFERRER_POLICY`, `SECURITY_HSTS_HEADER`, `SECURITY_CSP`

### Database & Connection Pool
- `DATABASE_URL` *(PostgreSQL `postgresql+asyncpg://...` required; SQLite is rejected in strict environments unless `ALLOW_SQLITE_IN_STRICT_ENV=true` is explicitly set for single-node evaluation)*
- `ALLOW_SQLITE_IN_STRICT_ENV` *(keep `false`/unset in production)*
- `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`, `DB_POOL_TIMEOUT_SECONDS`, `DB_POOL_RECYCLE_SECONDS`

### CORS Origins, Proxies & Cookies
- `ALLOWED_ORIGINS` *(exact comma-separated HTTPS/extension origins; no wildcards)*
- `TRUSTED_PROXY_IPS` *(exact load-balancer / Nginx proxy CIDRs; `0.0.0.0/0` rejected)*
- `FORWARDED_ALLOW_IPS` *(Uvicorn proxy header trust list aligned with `TRUSTED_PROXY_IPS`)*
- `COOKIE_SECURE` *(enforced `true` across `production`/`prod`/`staging`/`stage`)*
- `COOKIE_SAMESITE` (`lax` | `strict` | `none`)
- `ACCESS_TOKEN_EXPIRE_MINUTES`

### AI Providers & Quotas
- `MOCK_AI_SERVICES` *(must remain `0`/unset; `"1"` aborts strict startup)*
- `LLM_PROVIDER`, `STT_PROVIDER`, `TTS_PROVIDER`
- `GEMINI_API_KEY`, `GNANI_API_KEY`
- `GEMINI_PRIMARY_MODEL`, `GEMINI_FALLBACK_MODELS`
- `LLM_DEFAULT_TIMEOUT_SECONDS`, `LLM_DEFAULT_CHUNK_IDLE_TIMEOUT_SECONDS`, `TEACHER_LLM_TIMEOUT_SECONDS`, `TTS_TIMEOUT_SECONDS`, `MAX_TTS_PARALLEL_CONCURRENCY`, `MAX_TTS_SPEECH_CHARS`
- `RATE_LIMIT_PROVIDER_LLM_PER_MIN`, `RATE_LIMIT_PROVIDER_STT_PER_MIN`, `RATE_LIMIT_PROVIDER_TTS_PER_MIN`
- `RATE_LIMIT_WS_CONNECT_IP_PER_MIN`, `RATE_LIMIT_WS_CONNECT_STUDENT_PER_MIN`, `RATE_LIMIT_VOICE_TURN_PER_MIN`

### Coordinators, Audio Storage, Scheduler & Observability
- `VOICE_COORDINATOR_MODE`, `REQUIRE_DISTRIBUTED_VOICE_COORDINATOR`
- `AUDIO_STORAGE_PROVIDER`, `AUDIO_STORAGE_KEY_FORMAT`, `AUDIO_STORAGE_DIR`, `TTS_TEMP_STORAGE_DIR`, `AUDIO_CONVERSION_TIMEOUT_SECONDS`, `FFMPEG_PATH`
- `AUDIO_S3_BUCKET`, `AUDIO_S3_REGION`, `AUDIO_S3_ENDPOINT_URL`, `AUDIO_S3_PREFIX`, `AUDIO_S3_PATH_STYLE`, `AUDIO_S3_SSE_ALGORITHM`, `AUDIO_S3_PRESIGN_TTL_SECONDS` *(only when S3 adapter is enabled)*
- `JOB_COORDINATOR_MODE`, `AUDIO_CLEANUP_SCHEDULER_ENABLED`, `AUDIO_CLEANUP_INTERVAL_SECONDS`, `AUDIO_CLEANUP_LEASE_TTL_SECONDS`, `AUDIO_CLEANUP_STARTUP_JITTER_SECONDS`, `MAINTENANCE_CLEANUP_BATCH_SIZE`, `CLEANUP_LEGACY_TEMP_FILES`
- `PROVIDER_HEALTH_MODE`, `PROVIDER_CB_FAILURE_THRESHOLD`, `PROVIDER_CB_COOLDOWN_SECONDS`, `UNHEALTHY_RETRY_TTL_SECONDS`
- `TELEMETRY_SINK_MODE`, `TELEMETRY_MAX_EVENTS`

---

## 3. Secret Provisioning Requirements

- Inject `SECRET_KEY`, `GEMINI_API_KEY`, `GNANI_API_KEY`, and PostgreSQL credentials exclusively from an external secrets manager or orchestrator runtime secret injection (never baked into Dockerfiles or checked-in configs).
- Mount TLS certificate (`fullchain.pem`) and private key (`privkey.pem`) read-only into `/etc/nginx/certs` from external host/orchestrator secrets.
- Back up `SECRET_KEY` securely in the secrets manager; losing or rotating `SECRET_KEY` without grace breaks existing JWTs, signed CSRF tokens, and AES-256-GCM `refresh_idempotency_records`.

---

## 4. PostgreSQL Migration Ordering & Backup Verification

Follow [DATABASE_BACKUP_AND_RECOVERY_RUNBOOK.md](DATABASE_BACKUP_AND_RECOVERY_RUNBOOK.md):
1. Trigger a fresh pre-release PostgreSQL base snapshot + verify WAL archiving (`archive-push` / `archive-get`).
2. Test `python -m backend.app.db.migrations.runner` and `runner --check` against an isolated staging database restored from a recent production snapshot.
3. Run additive migrations **once** in a dedicated pre-deploy migration task (`python -m backend.app.db.migrations.runner`) — never inside API worker startup loops.
4. Confirm `python -m backend.app.db.migrations.runner --check` exits `0` before shifting production traffic to the new API container version.
5. Verify quarterly/pre-release isolated restore drill (`SELECT 1`, `verify_schema_parity`, core table row counts).

---

## 5. WebSocket & TLS Routing Verification

- Verify HTTP (`:80`) returns `301` redirect to `https://`.
- Verify TLS handshake uses TLS 1.2/1.3 and serves valid chain (`fullchain.pem`) without exposing server version headers.
- Verify `/api/v1/health/live` returns HTTP `200` `{"status": "alive"}` with zero DB/AI calls.
- Verify `/api/v1/health/ready` returns HTTP `200` `{"status": "ready"}` (or `503` on DB/adapter failure) with zero live AI calls.
- Verify `WSS /api/v1/voice/stream` upgrades with HTTP `101 Switching Protocols`, enforces `Origin` against `ALLOWED_ORIGINS`, rejects `?token=` query-string JWTs, authenticates via first JSON frame, and survives idle > 60s (`proxy_read_timeout 3600s`).
- Verify `X-Forwarded-For` matches real client IP in rate-limit checks (`TRUSTED_PROXY_IPS` aligned with proxy subnet).

---

## 6. Monitoring & Alert Requirements

- **Probe Alerts:**
  - `/api/v1/health/live` non-200 -> immediate container restart / paging alert.
  - `/api/v1/health/ready` HTTP `503` -> remove instance from load balancer; alert on sustained outage.
- **Diagnostics & Provider Health:**
  - Periodically poll authenticated `GET /api/v1/diagnostics` from internal ops tooling (never public/unauthenticated) to alert on `open_circuit_count > 0` or sustained `degraded` provider status (`llm:gemini`, `stt:gnani`, `tts:gnani`).
- **Application & DB Health Alerts:**
  - HTTP 5xx rate spike or unexpected WebSocket abnormal disconnect spike.
  - PostgreSQL active connection count approaching `DB_POOL_SIZE + DB_MAX_OVERFLOW`, lock waits, or failed backups/WAL archiving.
  - Audio cleanup backlog (`pending_audio_cleanups` growth) or local volume disk usage > 80%.

---

## 7. Rollback Procedure

1. Freeze new deployments and halt migration progression immediately.
2. Drain active connections cleanly (`--timeout-graceful-shutdown`) and revert container/proxy routing to the last known-good immutable image digest/tag.
3. Because only additive migrations are permitted in `backend/app/db/migrations/`, prior application versions remain schema-compatible in normal cases; if a bad data/schema change caused corruption, restore PostgreSQL via PITR (`recovery_target_time`) in an isolated target first, reconcile row counts, and cut over per [DATABASE_BACKUP_AND_RECOVERY_RUNBOOK.md](DATABASE_BACKUP_AND_RECOVERY_RUNBOOK.md).
4. Re-verify `/api/v1/health/live`, `/api/v1/health/ready`, auth login/refresh flow, REST `/tutor/turn`, and `WSS /api/v1/voice/stream`.

---

## 8. Explicit Release Approval Gate

Production cutover **MUST NOT** proceed until signed off below:

- Engineering Owner Sign-Off: `PENDING`
- Security / Config Review Sign-Off: `PENDING`
- Database Backup / Migration Sign-Off: `PENDING`
- Deployment Window & Rollback Owner Confirmed: `PENDING`
