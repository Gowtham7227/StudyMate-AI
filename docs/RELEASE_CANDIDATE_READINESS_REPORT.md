# StudyMate AI — Phase V Release Candidate Audit & Evidence Dashboard

> **Overall Release Candidate Status:** `BLOCKED_PENDING_P0_EVIDENCE`
> **Production Auto-Deploy:** **Disabled / Not Activated**

This report records verified engineering, security, configuration, educator, provider, Android, and pilot readiness state across Phases A–V without fabricating human, hardware, live-provider, or cohort outcomes.

---

## 1. 10-Category Release Evidence Dashboard

| # | Category | Status | Concrete Evidence & Scope | Unverified / Remaining Gap |
|---|---|---|---|---|
| 1 | **CI Status** | **Verified** | GitHub Actions 6/6 jobs (`Backend Offline`, `PostgreSQL & Migration Gate`, `Frontend Tests/Build`, `Extension Packaging`, `Docker/Compose Static Validation`, `Release Readiness Gate`) | Staging/prod CD intentionally disabled |
| 2 | **Backend Test Status** | **Verified** | Batches 1–3 offline SQLite CI suites (`32`, `133`, `764+` tests passed) + `test_phase_v_release_candidate.py` | Live integration markers excluded offline |
| 3 | **Frontend Test Status** | **Verified** | Vitest (`19` files, `161+` tests), `tsc --noEmit`, `vite build`, `build:sidepanel`, PWA [manifest.webmanifest](../frontend/public/manifest.webmanifest) | Real mobile browser visual audit pending |
| 4 | **Security Status** | **Verified** | Strict `SECRET_KEY` entropy/length rules, non-wildcard `ALLOWED_ORIGINS`, CSRF + Origin middleware, HSTS/CSP headers, JWT+refresh immediate revocation on `DELETE /delete-account`, IDOR isolation, 4MB magic-byte upload checks, scrubbed logging | Independent external pentest before public launch |
| 5 | **Curriculum Coverage Status** | **Verified** | AP SSC (1–10), CBSE (1–12), CISCE (Pre-School–8, ICSE 9–10, ISC 11–12), AP Intermediate (Year 1–2 MPC & BiPC) | Ongoing official portal ingestion refresh |
| 6 | **Educator Review Status** | **Pending** | Rubric packet, critical-error severity & remediation workflow ready ([EDUCATOR_REVIEW_TEMPLATE.md](./EDUCATOR_REVIEW_TEMPLATE.md)) | **P0:** Signed human educator reviews across 8 scenarios |
| 7 | **Provider Status** | **Partially verified** | Mock defaults (`MOCK_AI_SERVICES`), 12 fault modes, budget/timeout/retry guards & cost estimation ready | **P0:** Authorized live probes (Gemini Text/Vision, Gnani STT/TTS) |
| 8 | **Android Status** | **Partially verified** | jsdom 360x740 responsiveness + PWA manifest & Android case suite (`AND-01`–`AND-14`) verified | **P0:** Physical Android Chrome/PWA execution pending |
| 9 | **Pilot Status** | **Pending** | Consent/supervision protocol & cohort worksheet ready ([SUPERVISED_PILOT_PROTOCOL.md](./SUPERVISED_PILOT_PROTOCOL.md)) | **P1:** Supervised small-cohort real student execution |
| 10 | **Learning Effectiveness Status** | **Partially verified** | Phase J synthetic longitudinal gains, `>=72h` retention & non-identical transfer verified (`causal_claim_prohibited=True`) | **P1:** Real cohort pre/post/delayed empirical data |

---

## 2. Release Candidate Engineering & Security Audit Summary

- **Startup, Shutdown & Health Probes:** FastAPI `lifespan` enforces fail-closed config validation in `staging`/`production`, drains active voice sessions on SIGTERM, and exposes DB-free `/api/v1/health/live`, DB/circuit-checked `/api/v1/health/ready`, and authenticated `/api/v1/diagnostics`.
- **Database Migrations & Rollback Strategy:** Forward-only non-destructive SQLAlchemy revisions (`0001`–`0007`) execute per-revision atomic transactions under PostgreSQL `pg_advisory_xact_lock`, SHA-256 checksum validation, and `verify_schema_parity`. Note: because destructive `downgrade()` DDL is intentionally omitted to protect learner records, operator runbooks restore from pre-upgrade DB snapshots if a rollback is required (**Medium operational procedure note**).
- **Authentication, CSRF, IDOR & Upload Hardening:** State-changing routes enforce normalized `Origin`/`Referer` + double-submit signed `X-CSRF-Token`. Account deletion revokes access & refresh tokens immediately (`401`). Cross-student progress/session queries are strictly scoped by JWT `current_student.id`.
- **Operational Logging & Retention:** All operational exceptions and validation reports pass through `sanitize_error_for_log`, `sanitize_attributes`, and `redact_sensitive_text`; expired `AudioArtifact` rows purge via `AudioCleanupService.cleanup_expired_audio`.

---

## 3. Configuration Readiness (4 Profiles, Secret-Free)

| Profile | `ENVIRONMENT` | `MOCK_AI_SERVICES` | Database Policy | Cookie & Transport Security |
|---|---|---|---|---|
| **Local Development** | `development` | Optional (`true` allowed) | Local SQLite allowed | Ephemeral CSPRNG key if unset; dev origins; CORS/CSRF active |
| **Automated CI** | `development` | Mocked / offline | Temp SQLite + ephemeral `postgres:16-alpine` | Zero live secrets; automated migration parity enforced |
| **Controlled Pilot** | `staging` | **Disallowed (`false`)** | PostgreSQL preferred (`ALLOW_SQLITE_IN_STRICT_ENV=true` only for single-node supervised pilot) | High-entropy `SECRET_KEY >= 32` chars, explicit `ALLOWED_ORIGINS`, `COOKIE_SECURE=true`, HSTS, parent acknowledgement |
| **Production (Docs Only)** | `production` | **Disallowed (`false`)** | Managed PostgreSQL + Redis distributed coordinators required | HSTS, strict TLS, explicit `TRUSTED_PROXY_IPS` (no `0.0.0.0/0`), no auto-deploy active |

---

## 4. Prioritized Release Blockers

1. **[P0] `BLK-EDUCATOR-REVIEW`:** Collect signed human subject-matter educator ratings across all 8 pilot scenarios (`EDUCATOR_REVIEW_TEMPLATE.md`).
2. **[P0] `BLK-LIVE-PROVIDERS`:** Run authorized non-PII live smoke checks for Gemini Text, Gemini Vision, Gnani Prisma STT, and Gnani Timbre TTS (`build_provider_smoke_readiness_report()`).
3. **[P0] `BLK-PHYSICAL-ANDROID`:** Complete `AND-01`–`AND-14` on real Android 11–14 smartphones over 4G/3G networks (`ANDROID_DEVICE_VALIDATION_CHECKLIST.md`).
4. **[P1] `BLK-SUPERVISED-PILOT`:** Execute supervised small-cohort pilot with `parent_acknowledged=1` and adult oversight (`SUPERVISED_PILOT_PROTOCOL.md`).
5. **[P2] `BLK-PROD-CAPACITY`:** Execute multi-worker PostgreSQL + Redis staging load benchmark before general rollout.
