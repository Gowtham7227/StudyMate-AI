"""
Dedicated Uvicorn Server Runner with Graceful WebSocket Pre-Shutdown Drain.

Subclasses `uvicorn.Server` (verified against uvicorn 0.54.0) so `SIGTERM` / `SIGINT`
marks the ShutdownCoordinator immediately in `handle_exit()`, and `shutdown()` drains
active WebSocket connections with `WS_1001_GOING_AWAY` BEFORE Uvicorn closes socket
transports (`WebSocketProtocol.shutdown()` / `transport.close()`).
"""

from __future__ import annotations

import os
import socket
from types import FrameType
from typing import List, Optional

import uvicorn
from uvicorn.supervisors.multiprocess import Multiprocess, Process

from backend.app.services.shutdown import get_shutdown_coordinator


class GracefulVoiceServer(uvicorn.Server):
    """Uvicorn Server subclass draining active WebSockets cleanly before transport close."""

    def handle_exit(self, sig: int, frame: Optional[FrameType]) -> None:
        get_shutdown_coordinator().mark_shutting_down(
            reason=f"signal_{sig}",
            schedule_drain=True,
        )
        super().handle_exit(sig, frame)

    setattr(handle_exit, "_handles_graceful_shutdown", True)

    async def shutdown(self, sockets: Optional[List[socket.socket]] = None) -> None:
        coordinator = get_shutdown_coordinator()
        coordinator.mark_shutting_down(reason="server_shutdown", schedule_drain=False)

        grace_timeout = getattr(self.config, "timeout_graceful_shutdown", None)
        drain_budget = float(grace_timeout) * 0.8 if grace_timeout else None
        await coordinator.initiate_drain(timeout=drain_budget)

        await super().shutdown(sockets=sockets)


class _GracefulWorkerProcess(Process):
    """Uvicorn worker process spawning `GracefulVoiceServer` when workers > 1."""

    @property
    def server(self) -> uvicorn.Server:
        if self._server is None:
            self._server = GracefulVoiceServer(config=self.config)
        return self._server


class _GracefulMultiprocess(Multiprocess):
    """Multiprocess supervisor using `_GracefulWorkerProcess`."""

    def init_processes(self) -> None:
        for _ in range(self.processes_num):
            process = _GracefulWorkerProcess(self.config, self.sockets)
            process.start()
            self.processes.append(process)

    def keep_subprocess_alive(self) -> None:
        if self.should_exit.is_set():
            return
        super().keep_subprocess_alive()


def build_uvicorn_config(
    *,
    app: str = "backend.app.main:app",
    host: Optional[str] = None,
    port: Optional[int] = None,
    workers: Optional[int] = None,
    forwarded_allow_ips: Optional[str] = None,
    timeout_graceful_shutdown: Optional[int] = None,
) -> uvicorn.Config:
    resolved_host = (host if host is not None else (os.getenv("UVICORN_HOST") or "")).strip() or "0.0.0.0"
    resolved_port = port if port is not None else int((os.getenv("UVICORN_PORT") or "").strip() or "8000")
    raw_workers = workers if workers is not None else int((os.getenv("UVICORN_WORKERS") or "").strip() or "1")
    resolved_workers = max(1, raw_workers)
    resolved_forwarded = (
        forwarded_allow_ips if forwarded_allow_ips is not None else (os.getenv("FORWARDED_ALLOW_IPS") or "")
    ).strip() or "127.0.0.1"
    raw_grace = (
        timeout_graceful_shutdown
        if timeout_graceful_shutdown is not None
        else int((os.getenv("UVICORN_GRACEFUL_SHUTDOWN_SECONDS") or "").strip() or "30")
    )
    resolved_grace = max(1, raw_grace)

    return uvicorn.Config(
        app=app,
        host=resolved_host,
        port=resolved_port,
        workers=resolved_workers,
        proxy_headers=True,
        forwarded_allow_ips=resolved_forwarded,
        timeout_graceful_shutdown=resolved_grace,
    )


def run_server(config: Optional[uvicorn.Config] = None) -> None:
    cfg = config or build_uvicorn_config()
    if cfg.workers > 1:
        sock = cfg.bind_socket()
        _GracefulMultiprocess(cfg, sockets=[sock]).run()
    else:
        GracefulVoiceServer(config=cfg).run()


if __name__ == "__main__":
    run_server()
