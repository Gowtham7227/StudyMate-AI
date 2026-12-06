# Phase 6.5C — Step 1: Distributed State and Multi-Worker Architecture Audit

**Date:** 2026-12-05  
**Target Scope:** Local development workspace (`backend/app/`, Phase 6.5C audit)  
**Audit Type:** Read-Only Architecture & Code Audit (Zero Application Code Changes)  
**Scope Preserved:** 7-agent LangGraph pipeline (`create_agent_graph`), Phase 6.4E full-duplex streaming voice contracts, Phase 6.5A security/config hardening, and Phase 6.5B PostgreSQL compatibility & migration safety.

---

## 1. Executive Summary

An exhaustive static audit of `backend/app/` shows that Phase 6.5A and Phase 6.5B already eliminated several classic multi-worker hazards:
- **Already Multi-Worker Safe (PostgreSQL-Backed):** Refresh-token rotation with replay-family revocation and 10s encrypted idempotency (`TokenService.rotate_refresh_token`), recovery-code single-use compare-and-swap (`login_student`), HTTP endpoint IP rate limiting (`RateLimiter` via dialect-aware `ON CONFLICT DO UPDATE ... RETURNING`), duplicate quiz answer defense on REST (`is_duplicate_answer_unique_violation` / `uq_answer_question_student`), stateless per-turn LangGraph compilation (no in-memory `MemorySaver`), and PostgreSQL advisory locks in the migration runner.

However, **running multiple FastAPI/Uvicorn workers or multiple container instances (`workers > 1` or `replicas > 1`) will still fail or corrupt coordination** in six concrete areas:
1. **Voice WebSocket Session Registry (`Critical`):** `_active_voice_sessions` and `_sessions_lock` in `backend/app/api/routes/voice.py` are strictly process-local, allowing duplicate `(student_id, session_id)` connections across workers, resetting `turn_gen_id` fencing on reconnect, and preventing cross-worker turn cancellation.
2. **Local Audio Storage & Scheduler Locking (`High`):** `STORAGE_DIR` (`audio.py`) defaults to local `tempfile.gettempdir()`, breaking `GET /audio/{audio_id}` across instances, while `AudioCleanupScheduler` uses host-local OS file locks (`.cleanup.lock`) and runs inside every worker process. Similarly, the 32-slot TTS file-lock pool (`tts_service.py`) coordinates only within one host's filesystem.
3. **Concurrent Learner Memory / Progress & Voice Commit Races (`High`):** `LearnerMemoryService` and `LearningProgress` updates use check-then-act `SELECT -> mutate -> INSERT` without `FOR UPDATE` or `ON CONFLICT DO UPDATE`, and `voice.py` does not catch `uq_answer_question_student` duplicate `IntegrityError` like `tutor.py` does. Concurrent REST/WebSocket requests for the same student can trigger unhandled `IntegrityError` or lost updates (`practice_count`, `occurrence_count`, `remediation_count`).
4. **Rate-Limit & Provider Quota Gaps (`High`):** Expensive endpoints (`/tutor/turn`, `/audio/synthesize`, `/audio/{id}/transcribe`) and WebSocket turns (`StartTurnEvent`, `ClientSynthesizeEvent`) have **no per-student or provider-level rate/concurrency quotas**, while `TRUSTED_PROXY_IPS` misconfiguration collapses all users behind a load balancer into one IP bucket and DB-backed counters cause hot-row contention at scale.
5. **Process-Local Observability, Model Health Cache & DB Pool Sizing (`Medium`–`High`):** `StreamingTelemetryStore` and `session_turn_telemetry` are per-connection in-memory structures lost on disconnect; there is no propagated request/session correlation ID across workers; `GeminiAdapter._health_cache` is process-local; `_EPHEMERAL_DEV_SECRET` in non-strict environments diverges across workers if `SECRET_KEY` is unset; and default `DB_POOL_SIZE=10` + `DB_MAX_OVERFLOW=20` per worker multiplies rapidly (`N workers * 30` DB connections).
6. **Future Personal AI Learning Companion Readiness (`Medium`–`High` Architectural Gaps):** Supporting Android-first cellular reconnects, textbook camera/image uploads, proactive spaced-repetition push reminders, and parent/teacher dashboards requires shared object storage, cross-worker singleton scheduling / job queues, and Redis-backed ephemeral coordination—while **keeping durable learner identity, mastery, misconceptions, quiz results, and refresh-token ledgers strictly in PostgreSQL**.

---

## 2. Exact Source Files & Symbols Inspected

| Domain | Source File | Key Classes / Functions / State Symbols Inspected |
| :--- | :--- | :--- |
| **App Lifecycle & Config** | `backend/app/main.py` | `lifespan`, `create_app`, `app.state.llm_service`, `app.state.stt_service`, `app.state.tts_service`, `start_audio_cleanup_scheduler` |
| **Configuration & Secrets** | `backend/app/config.py` | `_EPHEMERAL_DEV_SECRET`, `validate_secret_key`, `get_allowed_origins`, `get_trusted_proxy_networks`, `get_max_tts_concurrency`, `make_correlation_id`, `sanitize_error_for_log` |
| **WebSocket Voice Gateway** | `backend/app/api/routes/voice.py` | `_active_voice_sessions`, `_sessions_lock`, `_VoiceStreamSink`, `voice_stream_endpoint`, `_execute_cognitive_turn`, `commit_cognitive_turn_atomic`, `commit_evaluation_and_memory_atomic`, `commit_generated_quiz_atomic`, `_stt_worker`, `_tts_worker`, `_tts_sender` |
| **Streaming Telemetry** | `backend/app/services/streaming_telemetry.py` | `StreamingTurnTelemetry`, `StreamingTelemetryStore` (`_records`, `_by_gen`) |
| **Rate Limiting & Proxy Trust** | `backend/app/api/rate_limiter.py` | `RateLimiter`, `resolve_client_ip`, `_is_ip_trusted`, `_strip_port` |
| **Rate Limit Model** | `backend/app/db/models/rate_limit.py` | `RateLimitRecord` |
| **Security & Middleware** | `backend/app/api/middleware.py`, `backend/app/api/security.py` | `SecurityHeadersMiddleware`, `CSRFAndOriginMiddleware`, `get_effective_allowed_origins_set`, `create_access_token`, `decode_access_token`, `get_current_student`, `generate_csrf_token`, `verify_signed_csrf_token` |
| **Auth & Token Rotation** | `backend/app/api/routes/auth.py`, `backend/app/services/token_service.py`, `backend/app/db/models/token.py` | `login_limiter`, `register_limiter`, `refresh_limiter`, `register_student`, `login_student`, `refresh_tokens`, `logout_student`, `delete_student_account`, `TokenService.rotate_refresh_token`, `RefreshToken`, `RevokedToken`, `RefreshIdempotencyRecord` |
| **Tutor REST & Agents** | `backend/app/api/routes/tutor.py`, `backend/app/agents/graph.py` | `execute_tutor_turn`, `is_duplicate_answer_unique_violation`, `create_agent_graph` |
| **Learner Memory & Progress** | `backend/app/services/learner_memory_service.py`, `backend/app/api/routes/progress.py`, `backend/app/db/models/learner_memory.py`, `backend/app/db/models/progress.py`, `backend/app/db/models/conversation.py` | `LearnerMemoryService` (`record_or_update_misconception`, `resolve_misconceptions_for_topic`, `update_learner_preferences`), `get_progress_summary`, `StudentMisconception`, `LearnerPreference`, `LearningProgress`, `ConversationSession`, `ConversationTurn` |
| **Curriculum & Discovery** | `backend/app/services/curriculum_service.py`, `backend/app/services/curriculum_resolver.py`, `backend/app/api/routes/curriculum.py` | `CurriculumService`, `CurriculumTopicResolver` (stateless DB queries; no in-memory syllabus cache) |
| **Audio Storage & Cleanup** | `backend/app/api/routes/audio.py`, `backend/app/services/audio_cleanup_scheduler.py`, `backend/app/services/audio_cleanup_service.py`, `backend/app/db/models/audio.py` | `STORAGE_DIR`, `upload_limiter`, `upload_audio`, `synthesize_audio`, `get_audio_playback`, `AudioCleanupFileLock`, `AudioCleanupScheduler`, `AudioCleanupService`, `safe_commit_audio_artifact`, `AudioArtifact`, `PendingAudioCleanup` |
| **AI Provider Adapters & Pools** | `backend/app/services/llm_service.py`, `backend/app/services/stt_service.py`, `backend/app/services/tts_service.py`, `backend/app/services/voice_factory.py` | `GeminiAdapter._health_cache` & `_health_lock`, `GnaniPrismaAdapter`, `GnaniTimbreAdapter`, `_active_temp_files`, `_orphaned_temp_files`, `_temp_files_lock`, `ensure_tts_slot_pool`, `_STT_REGISTRY`, `_TTS_REGISTRY` |
| **Database Engine & Sessions** | `backend/app/db/session.py` | `DATABASE_URL`, `engine`, `async_session_maker`, `build_engine_kwargs`, `get_pool_settings_from_env` |

---

## 3. Component-by-Component Findings

### 3.1 Voice / WebSocket State
| Sub-Component | Location | Current Mechanism | Classification | Severity |
| :--- | :--- | :--- | :--- | :--- |
| Active session registry (`_active_voice_sessions`, `_sessions_lock`) | `voice.py` L117-118, L1793-1807, L2268-2272 | Module-global Python `dict[(student_id, session_id), WebSocket]` + `asyncio.Lock` | **Process-local** | **Critical** |
| Per-connection turn & fencing state (`active_turn_id`, `current_turn_gen_id`, `active_turn_gen_id`, `last_inbound_seq`) | `voice.py` L1829-1834 | Closure-local variables inside `voice_stream_endpoint` coroutine; `current_turn_gen_id` resets to `0` on every new socket | **Process-local** | **High** |
| Streaming audio & delta queues (`audio_queue`, `tts_out_queue`, `_VoiceStreamSink`) | `voice.py` L637-801, L1835-1836 | Bounded `asyncio.Queue` & `asyncio.Event` per turn/socket | **Process-local** *(appropriate per-socket, needs grace/fencing on reconnect)* | **Medium** |
| Cancellation & barge-in (`ClientBargeInEvent`, task handles) | `voice.py` L2132-2173 | Direct `.cancel()` on local `asyncio.Task` references | **Process-local** | **High** |
| Cognitive commit shielding (`_await_shielded_task`) | `voice.py` L803-825, L1529-1578 | `asyncio.shield` finishes local DB commit when client disconnects or barges in | **Process-local coordination -> DB-persistent output** | **Medium** |
| Session auto-creation (`commit_cognitive_turn_atomic`) | `voice.py` L581-611 | `SELECT ConversationSession` then `INSERT` without `ON CONFLICT DO NOTHING` (also diverges from `tutor.py` L144 which returns `404` on unknown `session_id`) | **Database-persistent (racy)** | **Medium** |

**Key Audit Notes:**
- `voice.py` explicitly documents (L112-116) that `_active_voice_sessions` enforces mutual exclusion **only within one worker**. Across multiple workers, duplicate connections for `(student_id, session_id)` succeed silently.
- Streaming audio chunks (`audio_queue`, `tts_out_queue`, `_VoiceStreamSink`) **should remain local to the WebSocket worker holding the TCP socket** so `<500ms` latency is preserved. Only **session ownership leases, monotonic turn-generation fencing, and remote barge-in/disconnect control signals** need cross-worker coordination.

---

### 3.2 Rate Limiting and Quotas
| Sub-Component | Location | Current Mechanism | Classification | Severity |
| :--- | :--- | :--- | :--- | :--- |
| IP-based auth & upload limiters (`auth_login`, `auth_register`, `auth_refresh`, `audio_upload`) | `rate_limiter.py` L127-204, `auth.py` L91-93, `audio.py` L47 | PostgreSQL/SQLite `ON CONFLICT (key) DO UPDATE ... RETURNING` on `rate_limit_records` | **Database-persistent** | **Medium** |
| Trusted proxy XFF parsing (`resolve_client_ip`) | `rate_limiter.py` L47-108, `config.py` L340-369 | Right-to-left chain walk against `TRUSTED_PROXY_IPS` CIDRs | **Externally configured (env)** | **High** *(misconfig risk)* |
| Unprotected AI/voice endpoints (`/tutor/turn`, `/audio/synthesize`, `/audio/{id}/transcribe`, `/voice/stream`) | `tutor.py`, `audio.py`, `voice.py` | **None** — no per-IP or per-`student_id` limiter exists | **Absent** | **Critical** |
| Per-student / per-provider API quotas (Gemini, Gnani) | `llm_service.py`, `stt_service.py`, `tts_service.py` | **None** (REST `/tutor/turn` creates a *per-request* `asyncio.Semaphore(3)`; host-local 32 TTS slot file pool) | **Absent / Host-local** | **High** |
| Rate-limit table retention (`rate_limit_records`) | `models/rate_limit.py` | Rows updated on conflict; expired keys are **never pruned** | **Database-persistent** | **Low** |

**Key Audit Notes:**
- While `RateLimiter` is already atomically safe across multiple PostgreSQL workers (fixing check-then-act lost updates), using a relational table for every high-frequency request adds synchronous transactional write pressure and row-lock serialization. Moving high-RPS / WebSocket / per-student quotas to **Redis** (`INCR` + `PEXPIRE` / sliding-window Lua) keeps relational I/O dedicated to durable academic state, while PostgreSQL remains a fallback only if Redis is absent in single-node dev.
- Misconfigured `TRUSTED_PROXY_IPS` in front of an AWS ALB / Nginx / Cloudflare ingress causes `resolve_client_ip` to fall back to the proxy's IP, collapsing all student traffic into a single shared bucket.

---

### 3.3 Authentication and Token Management
| Sub-Component | Location | Current Mechanism | Classification | Severity |
| :--- | :--- | :--- | :--- | :--- |
| JWT signing & CSRF/payload encryption key | `config.py` L60, L110-154 (`_EPHEMERAL_DEV_SECRET`), `security.py` L28-30, `token_service.py` L26-29 | `SECRET_KEY` required in `staging`/`prod`; **per-process random CSPRNG fallback in dev/test when unset** | **Process-local (dev fallback) / Env-configured (strict)** | **Medium** *(High if multi-worker run locally without `SECRET_KEY`)* |
| Refresh-token rotation & replay detection | `token_service.py` L95-232 (`rotate_refresh_token`) | PostgreSQL `SELECT ... FOR UPDATE`, atomic CAS `WHERE is_revoked = 0`, 10s encrypted `RefreshIdempotencyRecord`, family-wide revocation | **Database-persistent** | **Low** *(multi-worker safe)* |
| Recovery code single-use login | `auth.py` L304-318 (`login_student`) | Atomic CAS `UPDATE students ... WHERE id = ... AND recovery_code_hash = old_hash` | **Database-persistent** | **Low** *(multi-worker safe)* |
| Access JWT revocation & account deletion | `security.py` L260-309 (`get_current_student`), `auth.py` L475-491 (`logout_student`), L513-540 (`delete_student_account`) | `revoked_tokens` table + `students` existence lookup on every protected HTTP request & WS auth | **Database-persistent** | **Medium** *(concurrent logout PK collision + DB read overhead)* |
| Expired `revoked_tokens` / `refresh_idempotency_records` cleanup | `models/token.py` L39-74 | Indexed by `expires_at`, but **no periodic pruning task deletes expired rows** | **Database-persistent** | **Low** |

**Key Audit Notes:**
- `rotate_refresh_token` is already multi-worker safe under PostgreSQL (`FOR UPDATE` + CAS + DB idempotency buffer) and should **remain PostgreSQL-backed**—moving refresh token families exclusively to Redis would risk silent session/revocation loss on cache eviction or restart.
- Defect found in `logout_student` (`auth.py` L483-490): `db.add(RevokedToken(jti=jti, ...))` raises a primary-key `IntegrityError` (`500`) if two concurrent logout calls with the same JWT hit two workers simultaneously (`ON CONFLICT DO NOTHING` is missing).

---

### 3.4 Learner Memory, Progress, and Agent Orchestration
| Sub-Component | Location | Current Mechanism | Classification | Severity |
| :--- | :--- | :--- | :--- | :--- |
| LangGraph 7-agent graph & history | `graph.py` L46-220, `tutor.py` L170-184, `voice.py` L1220-1232 | Compiled statelessly per turn (no `MemorySaver`); loads last 5 `ConversationTurn`s from DB | **Database-persistent** | **Low** *(stateless workers clean)* |
| Duplicate quiz answer guard | `tutor.py` L542-549 & L737-778 vs `voice.py` L872-879 | `tutor.py` catches `uq_answer_question_student` `IntegrityError` and returns winning evaluation; **`voice.py` does NOT catch `IntegrityError`** | **Database-persistent** | **High** |
| Misconception & preference writes (`LearnerMemoryService`) | `learner_memory_service.py` L53-157, L290-348 | `SELECT ... scalar_one_or_none()` then `occurrence_count += 1` or `db.add(...)` without `FOR UPDATE` or `ON CONFLICT` | **Database-persistent (racy)** | **High** |
| Mastery & spaced-repetition schedule (`LearningProgress`) | `tutor.py` L687-720, `voice.py` L962-999 | `SELECT` then `progress.practice_count += 1` + Python-side overwrite or `db.add(...)` | **Database-persistent (racy)** | **High** |
| Session active quiz / remediation counters | `conversation.py`, `tutor.py` L235-290 & L598-677, `voice.py` L931-939 | Unserialized read-modify-write across turns on `ConversationSession` | **Database-persistent (racy)** | **Medium** |
| Curriculum catalog & resolver | `curriculum_service.py`, `curriculum_resolver.py` | Pure SQL queries per request (no stale process-local cache) | **Database-persistent** | **Low** *(read-cache opportunity later)* |

**Key Audit Notes:**
- Because there is no in-memory cache of student progress, misconceptions, or preferences, there is **zero cross-worker stale cache invalidation risk today**.
- However, concurrent requests for the same student (e.g., mobile voice turn + REST `/progress/preferences` or network retry hitting Worker A and Worker B) race on unique constraints (`uq_student_topic_misconception`, `uq_student_topic_progress`, `learner_preferences.student_id`, `uq_answer_question_student`) and overwrite relative increments (`practice_count`, `remediation_count`, `occurrence_count`).

---

### 3.5 Background Work and Cleanup
| Sub-Component | Location | Current Mechanism | Classification | Severity |
| :--- | :--- | :--- | :--- | :--- |
| Periodic audio retention & retry scheduler | `main.py` L113, `audio_cleanup_scheduler.py` L196-349 | `AudioCleanupScheduler` spawned inside **every FastAPI worker**; coordinated via `AudioCleanupFileLock` (`.cleanup.lock` via `msvcrt`/`fcntl`) | **Host-local file lock + Per-worker task** | **High** *(across multiple hosts/pods)* |
| Physical audio artifact storage (`STORAGE_DIR`) | `audio.py` L46, L133-205, L338-411, `tutor.py` L414-445 | `AUDIO_STORAGE_DIR` defaults to `tempfile.gettempdir()`; files stored on container/host local filesystem and served via `FileResponse` | **Host-local filesystem + DB metadata** | **Critical** *(in multi-instance / horizontally scaled deployments)* |
| TTS temp synthesis tracking & 32-slot pool | `tts_service.py` L43-56 (`_active_temp_files`, `_orphaned_temp_files`, `_temp_files_lock`, `tts_slot_00..31.lock`) | `threading.Lock` + Python `set`s in RAM; OS file locks on `STORAGE_DIR/tmp_synthesis/tts_slot_*.lock` | **Process-local RAM + Host-local disk locks** | **High** |
| Abandoned temp file startup sweep | `main.py` L105-110, `tts_service.py` L437-460 | Every worker runs `cleanup_abandoned_temp_files` at boot under slot locks | **Host-local file lock** | **Medium** |

**Key Audit Notes:**
- In a multi-worker single-VM deployment sharing one local `AUDIO_STORAGE_DIR`, `AudioCleanupFileLock` prevents simultaneous cleanup races on that host.
- As soon as **2+ application instances/containers** run behind a load balancer without shared POSIX-lockable storage, `GET /audio/{audio_id}` fails with HTTP `404` on requests routed to non-originating instances, **and** Instance B running `process_pending_cleanups` (`audio_cleanup_service.py` L681: `if not os.path.exists(item.file_path)`) will erroneously delete `PendingAudioCleanup` DB rows for locked files that live on Instance A's local disk!

---

### 3.6 Telemetry and Observability
| Sub-Component | Location | Current Mechanism | Classification | Severity |
| :--- | :--- | :--- | :--- | :--- |
| Voice turn telemetry (`StreamingTelemetryStore`, `session_turn_telemetry`) | `streaming_telemetry.py` L42-254, `voice.py` L1705, L1842-1843 | Bounded `OrderedDict` (max 100 entries) per WebSocket connection in RAM; logged once on turn completion to `uvicorn.error` | **Process-local (ephemeral)** | **Medium** |
| Persisted turn metrics (`latency_breakdown_json`, `token_usage_json`) | `models/conversation.py` L58-59, `voice.py` L1539 | Columns exist in DB, but `voice.py` writes `None` and neither `tutor.py` nor `voice.py` persists `token_usage_json` | **Database-persistent (unpopulated)** | **Medium** |
| Error correlation IDs (`make_correlation_id`) | `config.py` L283-285, `voice.py`, `audio.py` | Random 10-char UUID prefix created only inside `except` blocks; no cross-service/request trace middleware | **Process-local (ad-hoc)** | **Medium** |
| Audio recovery audit logs (`log_audio_recovery_event`) | `audio_cleanup_service.py` L18-46 | Sanitized SHA-256 path hash logged to local `uvicorn.error` stdout | **Process-local logs** | **Low** |
| TTS metrics collector (`GnaniTimbreAdapter.metrics_collector`) | `tts_service.py` L702-709 | Optional in-memory hook object per adapter instance | **Process-local** | **Low** |

**Key Audit Notes:**
- Privacy discipline in `streaming_telemetry.py` (never storing transcripts, prompts, audio bytes, or PII) is strong and must be preserved in distributed telemetry.
- Lack of propagated `X-Request-ID` / `trace_id` across FastAPI HTTP -> WebSocket -> LangGraph -> AI provider calls -> DB logs hampers cross-worker debugging on restart or failover.

---

### 3.7 Other Shared State, Singletons, Pools, and Registries
| Component | Location | Mechanism & Multi-Worker Impact | Classification | Severity |
| :--- | :--- | :--- | :--- | :--- |
| `GeminiAdapter._health_cache` + `_health_lock` | `llm_service.py` L165-166 | Per-worker dict caching model healthy/unhealthy TTLs (`86400s` / `60s`). Workers independently probe failing primary models. | **Process-local** | **Medium** |
| SQLAlchemy `engine` & `async_session_maker` | `db/session.py` L107-200 | Created at module import time with per-worker pool (`pool_size=10`, `max_overflow=20` = up to **30 PostgreSQL connections/worker**). | **Process-local pool** | **High** |
| `app.state.{llm,stt,tts}_service` & `_STT_REGISTRY`/`_TTS_REGISTRY` | `main.py` L143-203, `voice_factory.py` L29-30 | Per-worker stateless client wrappers (except `_health_cache` and TTS temp tracking). Static built-in registration at import. | **Process-local singletons** | **Low** |
| Extension / CORS origin lists | `middleware.py` L16-45, `auth.py` L41 | `get_effective_allowed_origins_set()` reads env dynamically; `ALLOWED_ORIGINS_SET` module constant is unused legacy artifact. | **Externally configured** | **Low** |

---

## 4. Concrete Multi-Worker Failure Scenarios

1. **Duplicate WebSocket Connections & Ghost Session Corruption (`Critical`):**
   - **Setup:** 4 Uvicorn workers (`W1..W4`) behind a load balancer. Student `std_01` reconnects WebSocket `sess_10` after a brief mobile Wi-Fi drop before `W1`'s socket timeout fires.
   - **Failure:** Load balancer routes the new handshake to `W2`. `W2` checks `W2._active_voice_sessions`, finds no entry for `("std_01", "sess_10")`, and accepts the socket with `current_turn_gen_id = 0`. Both `W1` and `W2` now hold live sessions for `sess_10`. `W1`'s finishing cognitive turn commits `ConversationTurn` and updates `ConversationSession.active_question_id` *after* `W2` already started a newer turn, corrupting active quiz context and resetting generation fencing.

2. **Cross-Instance Audio 404 & Erroneous Cleanup Queue Deletion (`Critical`):**
   - **Setup:** 2 containers (`App-A`, `App-B`) using default local `AUDIO_STORAGE_DIR=/tmp`.
   - **Failure:** Student calls `POST /api/v1/tutor/turn` with `synthesize_speech=true` on `App-A`, which writes `aud_9f12.wav` to `App-A:/tmp` and commits `AudioArtifact` to PostgreSQL. Browser fetches `GET /api/v1/audio/aud_9f12`, routed to `App-B`. `App-B` sees the DB row, runs `os.path.exists("/tmp/aud_9f12.wav") -> False`, and returns `404 Audio file missing from storage`. Worse, if `PendingAudioCleanup` contains a locked path from `App-A`, `App-B`'s `AudioCleanupScheduler` acquires `App-B`'s local `.cleanup.lock`, observes `os.path.exists == False`, and deletes the retry record prematurely.

3. **Concurrent Learner Memory / Mastery Race Across Workers (`High`):**
   - **Setup:** Mobile client triggers a retry or two devices for `std_01` submit answers/updates simultaneously to `W1` and `W2`.
   - **Failure (Case A - Voice Duplicate):** Both workers run `commit_evaluation_and_memory_atomic` on the same `question_id`. Both pass `SELECT StudentAnswer ... -> None`; `W1` commits first and `W2` crashes with an uncaught `IntegrityError` (`uq_answer_question_student`) because `voice.py` lacks `tutor.py`'s `is_duplicate_answer_unique_violation` recovery.
   - **Failure (Case B - Lost Mastery / Misconception Updates):** Two concurrent evaluations on topic `top_5` hit `W1` and `W2`. Both read `practice_count = 3` and commit `3 + 1 = 4` (lost update) or simultaneously attempt `INSERT INTO student_misconceptions` for the same `(student_id, topic_id, concept_key)`, failing on `uq_student_topic_misconception`.

4. **Shared Load Balancer IP Collapse & Unbounded Voice API Abuse (`Critical` / `High`):**
   - **Setup:** Staging deployment behind an AWS ALB (`10.0.1.0/24`) without `TRUSTED_PROXY_IPS` set, plus 4 workers with `/voice/stream` and `/tutor/turn`.
   - **Failure:** Every login request shows `request.client.host = 10.0.1.42` (the ALB). After 10 failed/normal logins globally in 60 seconds, `RateLimiter("auth_login")` returns `429` for **every student in the region**. Meanwhile, one authenticated script opens WebSocket sessions across all 4 workers firing `StartTurnEvent` continuously with zero per-student rate limits, exhausting upstream Gemini/Gnani API quotas globally.

5. **PostgreSQL Connection Exhaustion Under Worker Scaling (`High`):**
   - **Setup:** 4 containers × 4 Uvicorn workers = 16 Python processes with default `DB_POOL_SIZE=10`, `DB_MAX_OVERFLOW=20`.
   - **Failure:** Peak traffic (e.g., `/voice/stream` opening short-lived sessions + concurrent `/progress/summary` + `/auth/refresh`) opens up to `16 * 30 = 480` concurrent PostgreSQL connections, exceeding a typical managed PostgreSQL `max_connections=100..200` and causing cascading `TimeoutError` / `QueuePool limit reached`.

6. **Per-Process Ephemeral Secret & Model Health Drift (`Medium`):**
   - **Setup:** Developer tests `uvicorn backend.app.main:app --workers 2` locally without setting `SECRET_KEY`, OR 4 prod workers experience transient `gemini-3.5-flash` 429s.
   - **Failure:** In dev without `SECRET_KEY`, `W1` signs a JWT with `_EPHEMERAL_DEV_SECRET_1` and `W2` rejects it with `401 Invalid token signature`. In prod, `W1` caches `gemini-3.5-flash` unhealthy for 60s while `W2..W4` each suffer 3× timeout/429 failures on live user turns before populating their own local `_health_cache`.

---

## 5. Recommended Shared-State Architecture

### Design Principle: Right Store for Each State Class
Preserve **PostgreSQL** as the single source of truth for all durable educational, identity, and security audit data. Introduce **Redis** strictly for ephemeral coordination, cross-worker signaling, fast distributed counters, and short-lived caches. Replace local `/tmp` artifact storage with **Shared Object Storage** before multi-host deployment. Keep audio PCM/delta streaming queues **local to the owning WebSocket worker**.

### 5.1 Placement Matrix

| Component | Target Home | Rationale |
| :--- | :--- | :--- |
| **Voice WebSocket Ownership Lease & Turn Fence** (`(student_id, session_id)` owner worker ID, monotonic `turn_gen_id`, cancel channel) | **Redis** (Hash/Key + TTL + Pub/Sub) | Sub-millisecond atomic lease (`SET NX EX`), automatic expiry on worker crash, pub/sub cross-worker barge-in/eviction signal. |
| **Inbound Mic / Outbound TTS Frame Queues** (`audio_queue`, `tts_out_queue`, `_VoiceStreamSink`) | **Process-local (WebSocket worker)** | Must remain in-memory on the socket-pinned worker to sustain low-latency full-duplex audio streaming. |
| **HTTP & WebSocket Rate Limits + User/Provider Quotas** | **Redis** *(DB fallback only in single-node dev)* | Atomic Lua sliding window / token bucket (`INCR` + `EXPIRE`) eliminates PostgreSQL hot-row lock contention and cleanly supports per-`student_id`, per-IP, and global LLM/TTS/STT quotas. |
| **Gemini / Gnani Circuit Breaker & Model Health Cache** | **Redis** (short-TTL keys, fallback to local dict) | Shares upstream 429/outage backoff state across all workers within milliseconds without extra DB writes. |
| **JWT Signing Key & `ALLOWED_ORIGINS` / `TRUSTED_PROXY_IPS`** | **External Secrets Manager / Env Config** | Consistent across every worker/pod (fail closed if multi-worker dev lacks `SECRET_KEY`). |
| **Refresh Token Families, Rotation CAS, Idempotency Buffer, `RevokedToken`** | **PostgreSQL** *(optional Redis read-through cache for `RevokedToken.jti`)* | Durable replay detection and account deletion cascade require ACID persistence; optional short-TTL Redis JTI cache cuts per-request DB lookups. |
| **Student Identity, ConversationHistory, Quiz, Evaluation, `LearningProgress`, `StudentMisconception`, `LearnerPreference`** | **PostgreSQL** (`ON CONFLICT`, `FOR UPDATE`, CAS) | Durable relational integrity, multi-tenant FKs, analytics, and spaced-repetition ground truth must never live only in Redis. |
| **Audio Artifacts (`audio/*.wav`) & Future Textbook/Camera Images** | **S3-Compatible Object Storage** (S3 / GCS / MinIO) | Eliminates `GET /audio/{audio_id}` 404s across instances and enables mobile camera/textbook uploads and parent playback. |
| **Background Schedulers (Audio Cleanup, Token Pruning, Proactive Revision Notifications)** | **Dedicated Worker / Singleton Leader Election** (PostgreSQL advisory lock or Redis lock + Cloud Cron / Celery / ARQ) | Stops N FastAPI workers from competing every interval; ensures single-execution semantics with DB/Redis fencing. |
| **Telemetry & Distributed Tracing** | **Structured JSON Logs + OpenTelemetry / Prometheus Metrics** | Propagate `X-Request-ID` / `traceparent` + `(student_id_pseudonym, session_id, turn_id, turn_gen_id)` without PII. Persist anonymized turn latency/token usage summaries to PostgreSQL `ConversationTurn` columns if needed for SLA reporting. |

### 5.2 Where Distributed Locks vs. Atomic SQL Operations Apply
- **Use Atomic SQL (NOT Redis locks) for relational writes:**
  - `LearnerMemoryService.record_or_update_misconception`: PostgreSQL `INSERT ... ON CONFLICT (student_id, topic_id, concept_key) DO UPDATE SET occurrence_count = student_misconceptions.occurrence_count + 1, ...` (with SQLite upsert parity).
  - `LearnerMemoryService.update_learner_preferences`: `INSERT ... ON CONFLICT (student_id) DO UPDATE`.
  - `LearningProgress` updates: `INSERT ... ON CONFLICT (student_id, topic_id) DO UPDATE` combined with `SELECT ... FOR UPDATE` when recalculating mastery + spaced repetition interval inside a single transaction.
  - `voice.py` `commit_evaluation_and_memory_atomic`: mirror `tutor.py`'s `is_duplicate_answer_unique_violation` idempotent handler and use `INSERT ... ON CONFLICT DO NOTHING` for `ConversationSession` auto-creation and `logout_student` `RevokedToken` insertion.
- **Use Redis Distributed Locks / Atomic Lua Leases for ephemeral coordination:**
  - **Voice Session Lease:** Atomic Lua compare-and-set on `voice:sess:{student_id}:{session_id}` storing `{worker_id, conn_id, last_gen_id}` with TTL (`~60s`, refreshed by WebSocket ping/heartbeat) + Pub/Sub eviction/barge-in channel `voice:ctrl:{worker_id}` to close superseded sockets cleanly.
  - **Per-Student Active Turn Serialization (Optional Guard):** Short-TTL Redis mutex (`lock:turn:{student_id}:{session_id}`) or monotonic DB turn sequencing so simultaneous REST + reconnected WS turns cannot interleave state out of order.
  - **Global Provider Concurrency Semaphore / Token Bucket:** Redis sliding counter / semaphore bounding total concurrent Gnani TTS/STT and Gemini RPM/TPM calls across **all** workers/containers.
  - **Singleton Cleanup / Proactive Revision Leader Lock:** PostgreSQL `pg_try_advisory_lock` (already compatible with `migrations/runner.py` patterns) or external CronJob running `backend/scripts/cleanup_audio.py` once cluster-wide.

### 5.3 Alignment with Long-Term Product Direction (Personal AI Learning Companion)
To support the **Mobile-first, Android-first** roadmap without breaking the 7-agent LangGraph graph or Phase 6.4E voice framing:
1. **Android Flaky Network & Backgrounding Resilience:** Store `last_turn_gen_id` and recent session status metadata in Redis (TTL 15–30 min) keyed by `(student_id, session_id)` so a reconnecting Android client resumes cleanly with strictly higher `turn_gen_id` and receives clean cancellation of orphaned turns on the prior worker.
2. **Camera & Textbook Image Interaction:** Route captured textbook photos directly to **Object Storage** (pre-signed PUT or authenticated upload stream) and store object keys + OCR/vision extraction status in PostgreSQL (`StudyArtifact` / async job status), never in container `/tmp`.
3. **Proactive Revision & Adaptive Mastery:** Drive spaced-repetition push notifications (Android FCM) from a **dedicated singleton scheduler/worker** querying PostgreSQL `LearningProgress.next_review_due_at <= now()` with atomic `last_notified_at` / `pg_try_advisory_lock` claims so multi-worker backends never send duplicate push alerts.
4. **Telugu & English Streaming Latency:** Keep audio chunk queues, `StreamingSentenceAccumulator`, and AITU/AITM binary framing entirely within the WebSocket-owning worker—never round-trip raw PCM frames through Redis or PostgreSQL.
5. **Parent / Teacher Insights Later:** Serve read-only analytics from PostgreSQL (optionally cached briefly per student in Redis and invalidated via publish/delete on `commit_evaluation_and_memory_atomic`), strictly enforcing guardian/teacher authorization in DB queries.

---

## 6. Suggested Implementation Sequence

1. **Step A — Database Write Atomicity & Missing Concurrency Fixes (No New Infra Needed):**
   - Add `is_duplicate_answer_unique_violation` parity to `voice.py` `commit_evaluation_and_memory_atomic`.
   - Convert `LearnerMemoryService` (`StudentMisconception`, `LearnerPreference`), `LearningProgress`, `ConversationSession` auto-create, and `logout_student` `RevokedToken` inserts to dialect-aware `ON CONFLICT` / `FOR UPDATE` atomic operations.
   - Add periodic pruning for expired `RevokedToken`, `RefreshIdempotencyRecord`, and `RateLimitRecord` rows.
   - Tune per-worker `DB_POOL_SIZE` / `DB_MAX_OVERFLOW` guidance and document PgBouncer readiness for multi-worker deployments.
2. **Step B — Redis Ephemeral Coordination Layer (Behind Feature/Config Abstraction with Local Fallback):**
   - Introduce `StateBackend` / `CoordinationService` abstraction (`Redis` in multi-worker/prod, in-memory/SQLite fallback in single-process local dev).
   - Migrate `voice.py` `_active_voice_sessions`, monotonic `turn_gen_id`, and cross-worker barge-in/eviction signals to Redis lease + Pub/Sub.
   - Move `RateLimiter` hot counters to Redis and **enforce per-student & WebSocket turn/synthesis quotas**, plus fail-fast startup validation when running behind reverse proxies without `TRUSTED_PROXY_IPS`.
   - Share `GeminiAdapter._health_cache` and global TTS/STT concurrency budgets via Redis.
3. **Step C — Shared Media Storage & Cluster-Safe Background Execution:**
   - Abstract audio/media persistence (`AudioStorageBackend`: local filesystem for single-node dev, S3/GCS object storage for multi-instance prod) so `GET /audio/{audio_id}` and future camera uploads work across any replica.
   - Replace per-worker `AudioCleanupScheduler` host file locks with cluster-wide leader election (`pg_try_advisory_lock`) or dedicated external worker/cron container.
4. **Step D — Distributed Telemetry & Request/Session Correlation:**
   - Add correlation/trace-ID middleware propagating `X-Request-ID` / `traceparent` across HTTP, WebSocket `AuthSuccessEvent`/`StreamTelemetry`, LangGraph execution, and structured JSON logs (retaining Phase 6.4E zero-PII guarantees).
   - Populate `ConversationTurn.latency_breakdown_json` / `token_usage_json` asynchronously or emit OpenTelemetry/Prometheus metrics per worker.

---

## 7. Multi-Worker & Concurrent Session Test Strategy

- **Multi-Process Worker Harness (Staging/CI):** Launch Uvicorn with `--workers 4` (or `gunicorn -w 4 -k uvicorn.workers.UvicornWorker`) against real PostgreSQL + Redis test containers behind an Nginx/HAProxy test proxy (testing non-sticky round-robin HTTP and WebSocket routing).
- **WebSocket Split-Brain & Reconnect Tests:** Connect `(student_id, session_id)` to Worker 1, then open a second connection or mobile reconnect targeting Worker 2; assert mutual exclusion / controlled eviction, strict monotonicity of `turn_gen_id`, and cross-worker barge-in cancellation.
- **High-Contention Concurrent Update Tests:** Fire `N=20` parallel `asyncio.gather` / multiprocess requests hitting multiple workers for:
  - Identical `StudentAnswer` submission via both `/tutor/turn` and `/voice/stream`.
  - Simultaneous misconception updates (`record_or_update_misconception`) and `LearningProgress` updates for the same `(student_id, topic_id)`.
  - Concurrent `/auth/refresh` and `/auth/logout` calls for the same family/`jti`.
  - Burst rate-limit requests through simulated trusted proxy XFF chains (`TRUSTED_PROXY_IPS`) verifying zero lost increments and exact `429` thresholds.
- **Singleton Scheduler Verification:** Start 4 workers + external CLI sweep simultaneously with `AUDIO_CLEANUP_SCHEDULER_ENABLED=true` and assert only **1** leader executes the cycle per interval without duplicate file deletions or unhandled exceptions.
- **Audio / Media Cross-Instance Playback Test:** Write artifact on Instance A, read `GET /audio/{audio_id}` from Instance B against shared object storage, verifying `200 OK` and byte-for-byte parity.

---

## 8. Security and Privacy Considerations

- **No PII or Academic Content in Redis:** Redis keys must store only opaque identifiers (`std_...`, `sess_...`, hashed JTIs, integer counters, timestamps, worker IDs). Never place transcripts, LLM responses, recovery phrases, raw refresh tokens, or misconception descriptions in Redis.
- **Redis Transport & Access Control:** Require TLS (`rediss://`), ACL/password authentication, dedicated keyspace prefixes, and strict `maxmemory-policy` handling (`noeviction` or non-evicting coordination DB vs LRU cache DB so rate limits/locks are never silently evicted).
- **Consistent Signing Keys:** Never allow `_EPHEMERAL_DEV_SECRET` in multi-worker mode; validate `SECRET_KEY` consistency across all worker processes at startup.
- **Proxy Spoofing Protection:** Keep `resolve_client_ip` strict right-to-left CIDR validation and fail/warn loudly at startup if `X-Forwarded-For` is observed from an untrusted proxy in staging/production without `TRUSTED_PROXY_IPS`.
- **Object Storage Access Control:** Never expose public S3/GCS buckets for student voice or textbook camera uploads. Keep serving behind authenticated `GET /api/v1/audio/{audio_id}` ownership checks or short-lived scoped pre-signed URLs bound to `student_id`.
- **WebSocket Hijack & Replay Safety:** Preserve strict pre-accept `Origin` validation, first-frame JWT authentication (never query params), and per-`(student_id, session_id)` ownership verification against Redis leases.

---

## 9. Dependencies & Infrastructure Requiring Separate Authorization

No new packages, infrastructure, or cloud resources were installed or provisioned during this audit. Future implementation steps will require explicit approval for:
1. **PostgreSQL** (`>= 14`) managed instance + optional **PgBouncer / RDS Proxy** for connection pooling across workers.
2. **Redis** (`>= 7`) managed instance with persistence/replication as appropriate for session leases, rate limits, and pub/sub.
3. **Python Client Libraries:** e.g. `redis` (`redis.asyncio`) for async Redis & Lua execution, `boto3` / `aioboto3` (or GCS SDK) for object storage, and optional `opentelemetry-*` / `prometheus-client` for observability.
4. **S3-Compatible Object Storage** (AWS S3, GCS, Cloudflare R2, or self-hosted MinIO) for shared audio artifacts and future textbook camera uploads.
5. **External Scheduler / Worker Runner:** Managed cron trigger (Kubernetes CronJob / Cloud Scheduler / systemd timer) or dedicated background worker process replacing in-app worker timers.
6. **Load Balancer / Reverse Proxy Configuration:** Exact CIDR configuration for `TRUSTED_PROXY_IPS`, WebSocket idle-timeout tuning (`>= 120s`), and optional sticky affinity as a latency optimization (never relied upon for correctness).

---

## 10. Audit Limitations

- This deliverable is a **static source code and configuration audit only**.
- No live multi-worker Uvicorn cluster, PostgreSQL server, Redis server, object store, or billable AI API calls were executed.
- Local SQLite database files (`backend/tutor_app.db`, WAL/SHM) and the original baseline repository were not modified.
