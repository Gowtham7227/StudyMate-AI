#!/usr/bin/env python3
"""
Production Audio Retention Cleanup & Queue Sweeper

Daily scheduled background worker that:
1. Sweeps expired audio recordings (retention period exceeded)
2. Retries pending audio deletions for previously locked files
3. Enforces directory boundary and path containment security

Usage:
    python backend/scripts/cleanup_audio.py

Cron schedule (daily at 02:00 AM UTC):
    0 2 * * * cd /path/to/project && /path/to/.venv/bin/python backend/scripts/cleanup_audio.py >> /var/log/tutor_audio_cleanup.log 2>&1

Systemd Timer unit:
    [Unit]
    Description=Daily Audio Cleanup Service
    After=network.target

    [Service]
    Type=oneshot
    WorkingDirectory=/path/to/project
    ExecStart=/path/to/project/.venv/bin/python backend/scripts/cleanup_audio.py
    StandardOutput=journal
    StandardError=journal
"""

import asyncio
import logging
import os
import sys

# Ensure project root is in Python module path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
WORKSPACE_ROOT = os.path.dirname(PROJECT_ROOT)
for path in (PROJECT_ROOT, WORKSPACE_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from backend.app.db.session import async_session_maker
from backend.app.services.audio_cleanup_service import AudioCleanupService
from backend.app.services.audio_cleanup_scheduler import (
    AudioCleanupFileLock,
    run_coordinated_maintenance_cycle,
)
from backend.app.services.audio_storage import LocalAudioStorageProvider, get_audio_storage_provider
from backend.app.services.job_coordinator import default_worker_owner_id, get_job_coordinator
from backend.app.api.routes.audio import STORAGE_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [AudioCleanup] %(message)s",
)
logger = logging.getLogger("AudioCleanupScheduler")

async def run_cleanup() -> int:
    logger.info("Starting coordinated maintenance cleanup sweep in storage: %s", STORAGE_DIR)
    job_coordinator = get_job_coordinator()
    owner_id = default_worker_owner_id("cli-cleanup")
    lock = AudioCleanupFileLock(STORAGE_DIR) if not job_coordinator.is_distributed else None
    if lock is not None and not lock.acquire():
        logger.warning("Audio cleanup lock is held by another process; skipping CLI cleanup sweep.")
        await job_coordinator.close()
        return 0

    try:
        storage_provider = get_audio_storage_provider(storage_dir=STORAGE_DIR)
        counts = await run_coordinated_maintenance_cycle(
            storage_dir=STORAGE_DIR,
            job_coordinator=job_coordinator,
            owner_id=owner_id,
            storage_provider=storage_provider,
            session_factory=async_session_maker,
        )
        logger.info("Maintenance cleanup sweep finished successfully: %s", counts)
        return 0
    except Exception as exc:
        logger.error("Fatal error during audio cleanup sweep: %s", exc, exc_info=True)
        return 1
    finally:
        if lock is not None:
            lock.release()
        await job_coordinator.close()

if __name__ == "__main__":
    exit_code = asyncio.run(run_cleanup())
    sys.exit(exit_code)
