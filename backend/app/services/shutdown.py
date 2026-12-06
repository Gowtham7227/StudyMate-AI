"""
Server-Level Graceful Shutdown Coordinator.

Decouples shutdown lifecycle signaling from FastAPI singleton `app.state` so:
1. SIGTERM handlers mark shutdown immediately (before `lifespan.__aexit__` runs).
2. Active voice WebSocket loops wake up cleanly, receive close code `1001`,
   settle shielded database commits, and release session ownership leases.
3. Fresh application lifecycles and repeated tests start with clean state.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import threading
from typing import Any, Awaitable, Callable, Dict, List, Optional

logger = logging.getLogger("uvicorn.error")

DrainHandler = Callable[[float], Awaitable[int]]


def _read_graceful_shutdown_timeout(default: float = 30.0) -> float:
    raw = (os.getenv("UVICORN_GRACEFUL_SHUTDOWN_SECONDS") or "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return max(1.0, min(300.0, val))
    except ValueError:
        return default


class ShutdownCoordinator:
    """Thread-safe, loop-aware shutdown coordinator independent of `app.state`."""

    def __init__(self, *, default_timeout_seconds: Optional[float] = None) -> None:
        self._lock = threading.Lock()
        self._shutting_down: bool = False
        self._shutdown_reason: Optional[str] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._default_timeout_seconds: float = (
            float(default_timeout_seconds)
            if default_timeout_seconds is not None
            else _read_graceful_shutdown_timeout()
        )
        self._drain_handlers: List[DrainHandler] = []
        self._drain_task: Optional[asyncio.Task[int]] = None
        self._drain_completed: bool = False

    def register_drain_handler(self, handler: DrainHandler) -> None:
        """Register an idempotent async drain handler invoked during graceful shutdown."""
        with self._lock:
            if handler not in self._drain_handlers:
                self._drain_handlers.append(handler)

    def unregister_drain_handler(self, handler: DrainHandler) -> None:
        """Remove a registered drain handler (primarily for isolated test cleanup)."""
        with self._lock:
            if handler in self._drain_handlers:
                self._drain_handlers.remove(handler)

    def begin_lifecycle(
        self,
        loop: Optional[asyncio.AbstractEventLoop] = None,
        *,
        drain_timeout: Optional[float] = None,
    ) -> None:
        """Reset shutdown state at the start of an application/server lifecycle."""
        resolved_loop = loop
        if resolved_loop is None:
            try:
                resolved_loop = asyncio.get_running_loop()
            except RuntimeError:
                resolved_loop = None

        with self._lock:
            self._shutting_down = False
            self._shutdown_reason = None
            self._loop = resolved_loop
            self._drain_task = None
            self._drain_completed = False
            if drain_timeout is not None:
                self._default_timeout_seconds = max(0.5, float(drain_timeout))

    def end_lifecycle(self) -> None:
        """Clear shutdown state cleanly after teardown so repeated tests start fresh."""
        with self._lock:
            self._shutting_down = False
            self._shutdown_reason = None
            self._loop = None
            self._drain_task = None
            self._drain_completed = False

    def is_shutting_down(self) -> bool:
        with self._lock:
            return self._shutting_down

    @property
    def shutdown_reason(self) -> Optional[str]:
        with self._lock:
            return self._shutdown_reason

    def mark_shutting_down(
        self,
        reason: str = "sigterm",
        *,
        schedule_drain: bool = True,
    ) -> None:
        """
        Mark server as shutting down immediately (safe from signal handlers & threads)
        and optionally schedule active connection draining on the bound event loop.
        """
        with self._lock:
            self._shutting_down = True
            if self._shutdown_reason is None:
                self._shutdown_reason = reason
            loop = self._loop

        if schedule_drain and loop is not None and not loop.is_closed():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None

            if running is loop:
                self._schedule_drain_on_loop()
            else:
                try:
                    loop.call_soon_threadsafe(self._schedule_drain_on_loop)
                except RuntimeError:
                    pass

    def _schedule_drain_on_loop(self) -> None:
        with self._lock:
            if self._drain_completed:
                return
            if self._drain_task is not None and not self._drain_task.done():
                return
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            self._drain_task = loop.create_task(self._run_drain_handlers(self._default_timeout_seconds))

    async def initiate_drain(self, timeout: Optional[float] = None) -> int:
        """
        Run or await registered drain handlers bounded by `timeout` (or configured
        graceful-shutdown timeout). Safe to invoke multiple times.
        """
        effective_timeout = self._default_timeout_seconds
        if timeout is not None:
            effective_timeout = max(0.1, min(float(timeout), self._default_timeout_seconds))

        with self._lock:
            self._shutting_down = True
            if self._shutdown_reason is None:
                self._shutdown_reason = "drain"
            if self._drain_completed:
                return 0
            existing_task = self._drain_task

        if existing_task is not None:
            try:
                return await asyncio.wait_for(asyncio.shield(existing_task), timeout=effective_timeout)
            except asyncio.TimeoutError:
                logger.warning("Graceful WebSocket drain timed out after %.2fs.", effective_timeout)
                return 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Graceful WebSocket drain encountered an error: %s", type(exc).__name__)
                return 0

        return await self._run_drain_handlers(effective_timeout)

    async def _run_drain_handlers(self, timeout: float) -> int:
        with self._lock:
            if self._drain_completed:
                return 0
            handlers = list(self._drain_handlers)

        total_closed = 0
        if not handlers:
            with self._lock:
                self._drain_completed = True
            return 0

        try:
            per_budget = max(0.1, float(timeout))
            for handler in handlers:
                closed = await asyncio.wait_for(handler(per_budget), timeout=per_budget)
                total_closed += int(closed or 0)
        except asyncio.TimeoutError:
            logger.warning("Voice WebSocket drain reached bounded timeout (%.2fs).", timeout)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Unexpected error during shutdown drain: %s", type(exc).__name__)
        finally:
            with self._lock:
                self._drain_completed = True
        return total_closed


_DEFAULT_SHUTDOWN_COORDINATOR = ShutdownCoordinator()


def get_shutdown_coordinator() -> ShutdownCoordinator:
    """Return the process-level ShutdownCoordinator instance."""
    return _DEFAULT_SHUTDOWN_COORDINATOR


def install_sigterm_hook(
    coordinator: Optional[ShutdownCoordinator] = None,
) -> Dict[int, Any]:
    """
    Wrap process SIGTERM (on main thread) so `coordinator.mark_shutting_down()` executes
    immediately before delegating to the prior signal handler (e.g. Uvicorn's handle_exit).
    Returns mapping of installed signals -> previous handlers for clean restoration.
    """
    import threading as _threading

    if _threading.current_thread() is not _threading.main_thread():
        return {}

    target_coord = coordinator or get_shutdown_coordinator()
    sigterm = getattr(signal, "SIGTERM", None)
    if sigterm is None:
        return {}

    prev_handler = signal.getsignal(sigterm)
    if getattr(prev_handler, "_ai_tutor_sigterm_wrapper", False) or getattr(
        prev_handler, "_handles_graceful_shutdown", False
    ):
        return {}

    def _sigterm_wrapper(signum: int, frame: Any) -> None:
        target_coord.mark_shutting_down(reason="sigterm", schedule_drain=True)
        if callable(prev_handler):
            prev_handler(signum, frame)
        elif prev_handler == signal.SIG_DFL:
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)

    setattr(_sigterm_wrapper, "_ai_tutor_sigterm_wrapper", True)
    signal.signal(sigterm, _sigterm_wrapper)
    return {sigterm: prev_handler}


def restore_signal_hooks(previous: Dict[int, Any]) -> None:
    """Restore signal handlers saved by `install_sigterm_hook`."""
    import threading as _threading

    if not previous or _threading.current_thread() is not _threading.main_thread():
        return
    for sig, handler in previous.items():
        if handler is not None:
            signal.signal(sig, handler)
