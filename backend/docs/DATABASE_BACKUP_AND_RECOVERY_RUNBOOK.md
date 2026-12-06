# Database Backup, Restore & Disaster Recovery Runbook

> **Implementation Status Honesty Notice**
> - **SQLite Backup & Restore (`backend/app/db/backup.py`, `backend/scripts/backup_restore_sqlite.py`):** Implemented and verified offline on temporary disposable SQLite databases.
> - **PostgreSQL Backup, WAL Archiving & PITR:** Documented production target architecture and operational runbook **only**. Not implemented or executed against a live PostgreSQL server in Phase 6.5B (`asyncpg`/`psycopg`/`alembic` packages and live PostgreSQL infrastructure are absent in the current environment).

---

## 1. Data & Recovery Scope Inventory

### A. Relational Database Scope
- **Student & Auth State:** `students` (`recovery_code_hash`), `refresh_tokens` (`token_hash`, `family_id`), `revoked_tokens`, `refresh_idempotency_records` (AES-256-GCM encrypted using `SECRET_KEY`).
- **Academic & Conversation State:** `conversation_sessions`, `conversation_turns`, `quizzes`, `quiz_questions`, `student_answers`, `evaluation_results`, `learning_progress`, `study_plans`, `study_milestones`, `student_misconceptions`, `learner_preferences`.
- **Curriculum & System Metadata:** `curriculum_sources`, `subjects`, `topics`, `topic_aliases`, `topic_stream_mappings`, `audio_artifacts`, `pending_audio_cleanups`, `rate_limit_records`, `schema_migrations`.

### B. Audio Object / File Storage Scope
- Audio files referenced by `audio_artifacts.file_path` are stored outside the database (`AUDIO_STORAGE_DIR`, defaulting to `tempfile.gettempdir()` in local dev).
- **Important:** Database backups protect artifact metadata (`audio_artifacts`) and `student_answers` records, **not** audio WAV binaries on disk/object storage. Production deployments must point `AUDIO_STORAGE_DIR` / object storage to durable encrypted storage with versioning matching backup retention (7-day retention default).

### C. Consistency & Security Risks
- **SQLite WAL Tearing Risk:** Copying `.db` via plain file copy (`cp`) while active writers hold `-wal` / `-shm` frames can produce a torn or stale snapshot. Always use `sqlite3.Connection.backup()` (implemented in `backend/app/db/backup.py`).
- **PII & Secret Exposure:** Backups contain student profiles, conversation transcripts, hashed tokens, and encrypted refresh caches. Store backups outside web-served directories, encrypted at rest, with strict filesystem/IAM permissions. Back up `SECRET_KEY` separately in a secrets manager because `RefreshIdempotencyRecord` ciphertext depends on it.

---

## 2. Recovery Objectives (Recommended Production Targets)

| Target Metric | Production PostgreSQL Target (Planned) | Local SQLite Dev Target |
| :--- | :--- | :--- |
| **RPO (Recovery Point Objective)** | **<= 5 minutes** (continuous WAL archiving) | Latest scheduled/manual snapshot (hourly/daily) |
| **RTO (Recovery Time Objective)** | **<= 30–60 minutes** (base snapshot + WAL replay + verification) | **<= 10 minutes** (local isolated restore + verify) |
| **Snapshot Retention** | 14 daily full snapshots + continuous WAL; 4 weekly; 12 monthly encrypted archives (aligned with deletion compliance) | Keep at least last 7–14 timestamped backups in `backups/` |

---

## 3. Local SQLite Backup & Restore Runbook

### Prerequisites
- Virtual environment activated (`.venv`).
- Sufficient free disk space (>= 2x source DB size) in the backup destination.
- Never target `backend/tutor_app.db` directly as a restore destination while testing.

### Step 1 — Create an Online Snapshot Backup
```powershell
# From the repository root:
.\.venv\Scripts\python.exe -m backend.scripts.backup_restore_sqlite backup --source backend/tutor_app.db --backup-dir backend/backups
```
What this does safely:
1. Opens `backend/tutor_app.db` with `PRAGMA query_only = ON` (never mutates the live DB).
2. Streams consistent pages (including committed `-wal` frames) via `sqlite3.Connection.backup()` to an exclusive staging `.tmp` file.
3. Validates `PRAGMA integrity_check == 'ok'` before renaming to a unique `<stem>_backup_<UTC_TS>_<rand>.db` filename.
4. Refuses to overwrite existing backups (`FileExistsError`).

### Step 2 — Verify an Existing Backup
```powershell
.\.venv\Scripts\python.exe -m backend.scripts.backup_restore_sqlite verify --backup backend/backups/<backup_filename>.db
```
Confirm `"integrity_status": "ok"`, inspect `"foreign_key_issues"` (expect `0`), `"sha256"`, and `"table_row_counts"`.

### Step 3 — Non-Destructive Restore to an Isolated Destination
```powershell
.\.venv\Scripts\python.exe -m backend.scripts.backup_restore_sqlite restore --backup backend/backups/<backup_filename>.db --dest backend/recovery_test/restored_tutor.db
```
Safety guarantees:
- **Fails closed** if `--dest` resolves to `backend/tutor_app.db` or any already-existing file.
- Validates `PRAGMA integrity_check` on the backup **before** writing `--dest`.
- Reconciles restored per-table row counts against the backup before publishing `--dest`.

### Step 4 — Verify Restored Database Before Cutover
```powershell
.\.venv\Scripts\python.exe -m backend.app.db.migrations.runner --check
```
*(Set `$env:DATABASE_URL="sqlite+aiosqlite:///.../restored_tutor.db"` to check migration parity against the isolated restored DB first!)*

### Failure Recovery & Warnings
- **Interrupted Backup:** Staging `.tmp` files are unlinked automatically; no half-written `.db` is promoted. Re-run `backup`.
- **Corrupt Backup Alert:** If `verify` fails `PRAGMA integrity_check`, do **not** attempt partial overwrite restore; fall back to the immediately preceding verified timestamped snapshot.
- **Cutover Warning:** Never overwrite `backend/tutor_app.db` directly while the FastAPI server or background cleanup script is running. Stop all server/worker processes, take a safety snapshot of the damaged DB first, verify the isolated restored DB, and then swap filenames atomically.

---

## 4. Production PostgreSQL Backup & PITR Architecture (Target Design)

> **Note:** Not implemented in Phase 6.5B; target operational design for production provisioning.

### A. Full + Continuous WAL / PITR Strategy
1. **Daily Full Base Backups:** Automated `pg_basebackup` / pgBackRest / managed RDS/Cloud SQL snapshots daily (02:00 UTC), encrypted at rest with KMS AES-256.
2. **Continuous WAL Archiving (`archive_mode = on`):** Ship completed/1-minute-archived WAL segments via `pgbackrest archive-push` or WAL-G to a private, KMS-encrypted, object-lock-enabled S3/GCS bucket.
3. **Point-In-Time Recovery (PITR):** Enables restoration to exact timestamp/LSN right before an accidental `DELETE`, bad migration, or incident using `recovery_target_time` / `pgbackrest restore --type=time`.

### B. Encryption & Access Controls
- Enforce TLS (`sslmode=verify-full`) on backup streams and replication connections.
- Encrypt both base snapshots and WAL archives at rest via dedicated KMS CMKs; disable public bucket access and enable object versioning / WORM retention lock.
- Separate PostgreSQL backup credentials (least-privilege replication/backup role) from application runtime credentials.

### C. Pre-Migration Backup Mandate
Before running any production migration (`python -m backend.app.db.migrations.runner` or future Alembic upgrade):
1. Trigger an on-demand base snapshot and confirm WAL shipping is healthy (`archive-get` test).
2. Run `--check` against staging restored from production snapshot.
3. Keep destructive schema changes prohibited; apply additive revisions only.

### D. Quarterly Restore Validation Drill
1. Restore latest base backup + target WAL window into an **isolated staging PostgreSQL instance** (`--target-time`).
2. Run `SELECT 1` connectivity check, `verify_schema_parity`, and migration status verification.
3. Reconcile `students`, `learning_progress`, `quizzes`, `evaluation_results`, and `audio_artifacts` row counts and verify random audio object keys exist in object storage.
4. Record measured RTO/RPO and clean up ephemeral restore artifacts.
