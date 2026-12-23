"""
FastAPI Lifespan Background Scheduler for the Continuous Autonomous Learning Runtime.

Follows the singleton job-lease coordination contract (`proactive_learning_reminders`)
via `BackgroundJobCoordinator` so multi-worker/distributed deployments never duplicate cycles.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

from fastapi import FastAPI

from backend.app.config import ConfigurationError, sanitize_error_for_log
from backend.app.db.session import async_session_maker
from backend.app.services.job_coordinator import (
    BackgroundJobCoordinator,
    default_worker_owner_id,
    get_job_coordinator,
)
from backend.app.services.learning_runtime_service import (
    DEFAULT_CLAIM_TIMEOUT_SECONDS,
    LearningRuntimeWorker,
)

logger = logging.getLogger("uvicorn.error")

DEFAULT_RUNTIME_INTERVAL_SECONDS = 300.0
DEFAULT_RUNTIME_BATCH_SIZE = 20
DEFAULT_RUNTIME_LEASE_TTL_SECONDS = 120.0
LEARNING_RUNTIME_JOB_NAME = "proactive_learning_reminders"


@dataclass(frozen=True)
class LearningRuntimeSchedulerConfig:
    enabled: bool
    interval_seconds: float = DEFAULT_RUNTIME_INTERVAL_SECONDS
    batch_size: int = DEFAULT_RUNTIME_BATCH_SIZE
    lease_ttl_seconds: float = DEFAULT_RUNTIME_LEASE_TTL_SECONDS
    claim_timeout_seconds: int = DEFAULT_CLAIM_TIMEOUT_SECONDS


def get_learning_runtime_scheduler_config() -> LearningRuntimeSchedulerConfig:
    raw_enabled = os.getenv("LEARNING_RUNTIME_SCHEDULER_ENABLED", "false").strip().lower()
    enabled = raw_enabled in ("true", "1", "yes", "on")

    interval = DEFAULT_RUNTIME_INTERVAL_SECONDS
    raw_interval = os.getenv("LEARNING_RUNTIME_INTERVAL_SECONDS")
    if raw_interval is not None and raw_interval.strip():
        try:
            interval = float(raw_interval.strip())
        except (TypeError, ValueError) as exc:
            raise ConfigurationError("LEARNING_RUNTIME_INTERVAL_SECONDS must be a positive number.") from exc
        if interval <= 0:
            raise ConfigurationError("LEARNING_RUNTIME_INTERVAL_SECONDS must be greater than 0.")

    batch_size = DEFAULT_RUNTIME_BATCH_SIZE
    raw_batch = os.getenv("LEARNING_RUNTIME_BATCH_SIZE")
    if raw_batch is not None and raw_batch.strip():
        try:
            batch_size = int(raw_batch.strip())
        except (TypeError, ValueError) as exc:
            raise ConfigurationError("LEARNING_RUNTIME_BATCH_SIZE must be a positive integer.") from exc
        if batch_size < 1 or batch_size > 100:
            raise ConfigurationError("LEARNING_RUNTIME_BATCH_SIZE must be between 1 and 100.")

    return LearningRuntimeSchedulerConfig(
        enabled=enabled,
        interval_seconds=interval,
        batch_size=batch_size,
    )


async def run_learning_runtime_cycle_once(
    *,
    config: Optional[LearningRuntimeSchedulerConfig] = None,
    job_coordinator: Optional[BackgroundJobCoordinator] = None,
    session_maker: Callable = async_session_maker,
    telemetry_sink: Optional[object] = None,
) -> Optional[dict]:
    """Run one lease-coordinated background learning runtime maintenance cycle."""
    cfg = config or get_learning_runtime_scheduler_config()
    coord = job_coordinator or get_job_coordinator()
    owner_id = default_worker_owner_id("learning-runtime")

    async with coord.hold_job_lease(
        LEARNING_RUNTIME_JOB_NAME,
        owner_id,
        ttl_seconds=cfg.lease_ttl_seconds,
    ) as lease:
        if lease is None:
            return None
        return await LearningRuntimeWorker.process_due_tasks_cycle(
            session_maker,
            owner_id=owner_id,
            max_tasks=cfg.batch_size,
            claim_timeout_seconds=cfg.claim_timeout_seconds,
            telemetry_sink=telemetry_sink,
        )


async def _learning_runtime_loop(
    app: FastAPI,
    cfg: LearningRuntimeSchedulerConfig,
) -> None:
    while not getattr(app.state, "shutting_down", False):
        try:
            coord = getattr(app.state, "job_coordinator", None)
            sink = getattr(app.state, "telemetry_sink", None)
            await run_learning_runtime_cycle_once(
                config=cfg,
                job_coordinator=coord,
                telemetry_sink=sink,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Autonomous learning runtime cycle encountered error: %s",
                sanitize_error_for_log(exc),
            )
        try:
            await asyncio.sleep(cfg.interval_seconds)
        except asyncio.CancelledError:
            raise


def start_learning_runtime_scheduler(app: FastAPI) -> None:
    cfg = get_learning_runtime_scheduler_config()
    app.state.learning_runtime_scheduler_config = cfg
    app.state.learning_runtime_task = None
    if not cfg.enabled:
        return
    task = asyncio.create_task(_learning_runtime_loop(app, cfg), name="learning_runtime_scheduler")
    app.state.learning_runtime_task = task


async def stop_learning_runtime_scheduler(app: FastAPI) -> None:
    task = getattr(app.state, "learning_runtime_task", None)
    if task is not None and not task.done():
        task.cancel()
        try:
            await asyncio.wait_for(task, timeout=5.0)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            pass
        except Exception:
            pass
    app.state.learning_runtime_task = None
