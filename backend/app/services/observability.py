"""
Distributed Observability, Provider Health Circuit Breaker, and Trace Context Architecture.

Provides:
1. `ProviderHealthRegistry` & `LocalProviderHealthRegistry`:
   - Thread/async-safe circuit breaker (`closed` -> `open` -> `half_open` -> `closed`),
     consecutive failure tracking, cooldown intervals, and sanitized failure codes.
   - Explicitly local (`is_distributed=False`); fail-closed when distributed mode is
     requested without Redis.
   - Zero live provider probing inside registry reads or readiness endpoints.
2. `OperationalTelemetrySink` & `LocalOperationalTelemetrySink`:
   - Strictly bounded in-memory ring buffer (`collections.deque`) and bounded metric
     dictionary preventing unbounded RAM growth.
   - Privacy-safe attribute scrubber blocking prompts, transcripts, audio, tokens, PII.
3. Concurrency-Safe Trace & Correlation Context (`contextvars`):
   - `TraceContext`, `correlation_scope`, `normalize_correlation_id`, and
     structured JSON log formatting with credential/token/path redaction.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime
import json
import logging
import os
import re
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Iterator, List, Literal, Optional, Set

from backend.app.config import ConfigurationError, is_strict_environment

logger = logging.getLogger("uvicorn.error")

CircuitState = Literal["closed", "open", "half_open"]
ProviderHealthStatus = Literal["healthy", "degraded", "unhealthy"]

VALID_HEALTH_MODES: Set[str] = {"local", "redis", "distributed"}
VALID_TELEMETRY_MODES: Set[str] = {"local", "redis", "distributed", "otlp"}

_CORR_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{3,63}$")
_SAFE_CODE_RE = re.compile(r"[^A-Za-z0-9_.:-]+")

_REDACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(bearer\s+[A-Za-z0-9._~+/=-]+)", re.IGNORECASE),
    re.compile(
        r"((?:api[_-]?key|token|secret|password|passwd|refresh_token|csrf_token|authorization|cookie)\s*[=:]\s*\S+)",
        re.IGNORECASE,
    ),
    re.compile(r"\beyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}(?:\.[A-Za-z0-9_-]*)?\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{10,}\b"),
    re.compile(r"://([^:/@\s]+):([^/@\s]+)@"),
    re.compile(r"[A-Za-z]:\\(?:Users|Secrets|secrets|home)\\[^\s,;\"']+"),
    re.compile(r"/(?:Users|home|var/secret|etc/secret)/[^\s,;\"']+"),
)

_SENSITIVE_ATTR_KEYS: Set[str] = {
    "prompt",
    "system_instruction",
    "transcript",
    "user_message",
    "user_query",
    "response",
    "response_text",
    "final_response",
    "speech_text",
    "text",
    "message",
    "audio",
    "audio_bytes",
    "pcm",
    "token",
    "access_token",
    "refresh_token",
    "csrf_token",
    "secret",
    "secret_key",
    "password",
    "recovery_code",
    "api_key",
    "authorization",
    "cookie",
    "cookies",
    "nickname",
    "email",
    "phone",
    "stack_trace",
    "traceback",
}


class ObservabilityConfigurationError(ConfigurationError):
    """Raised when observability, provider-health, or telemetry config is invalid/unready."""


def redact_sensitive_text(raw: Any, max_len: int = 240) -> str:
    """Redact credentials, JWTs, API keys, URL passwords, and sensitive paths from text."""
    if raw is None:
        return ""
    text = str(raw)
    text = _REDACT_PATTERNS[0].sub("Bearer [REDACTED]", text)
    text = _REDACT_PATTERNS[1].sub("[REDACTED_CREDENTIAL]", text)
    text = _REDACT_PATTERNS[2].sub("[REDACTED_JWT]", text)
    text = _REDACT_PATTERNS[3].sub("[REDACTED_API_KEY]", text)
    text = _REDACT_PATTERNS[4].sub("://[REDACTED]@", text)
    text = _REDACT_PATTERNS[5].sub("[REDACTED_PATH]", text)
    text = _REDACT_PATTERNS[6].sub("[REDACTED_PATH]", text)
    if len(text) > max_len:
        text = text[:max_len] + "..."
    return text


def sanitize_code(raw: Optional[str], default: Optional[str] = None, max_len: int = 64) -> Optional[str]:
    if not raw:
        return default
    cleaned = _SAFE_CODE_RE.sub("_", str(raw).strip())[:max_len].strip("_")
    return cleaned or default


def sanitize_attributes(attributes: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Strip disallowed sensitive keys and redact values for telemetry & structured logs."""
    if not attributes:
        return {}
    clean: Dict[str, Any] = {}
    for k, v in attributes.items():
        key_str = str(k).strip()[:64]
        lowered = key_str.lower()
        if not key_str or lowered in _SENSITIVE_ATTR_KEYS or any(
            marker in lowered for marker in ("token", "secret", "password", "api_key", "transcript", "prompt", "audio")
        ):
            clean[key_str] = "[REDACTED]"
            continue
        if v is None or isinstance(v, (bool, int, float)):
            clean[key_str] = v
        elif isinstance(v, (list, tuple)):
            clean[key_str] = [redact_sensitive_text(item, 80) for item in list(v)[:10]]
        else:
            clean[key_str] = redact_sensitive_text(v, 160)
    return clean


# ============================================================================
# Correlation & Trace Context Propagation (contextvars)
# ============================================================================


@dataclass(frozen=True)
class TraceContext:
    """Concurrency-isolated trace & correlation metadata bound via contextvars."""

    correlation_id: str
    trace_id: str
    span_id: str
    request_path: Optional[str] = None
    session_id: Optional[str] = None
    turn_id: Optional[str] = None


_TRACE_CONTEXT_VAR: contextvars.ContextVar[Optional[TraceContext]] = contextvars.ContextVar(
    "ai_tutor_trace_context",
    default=None,
)


def normalize_correlation_id(raw: Optional[str]) -> Optional[str]:
    """Validate incoming correlation ID, rejecting CRLF injection, secrets, or invalid chars."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not _CORR_ID_RE.match(cleaned):
        return None
    lowered = cleaned.lower()
    if lowered.startswith(("bearer", "aiza", "eyj")):
        return None
    return cleaned


def generate_correlation_id() -> str:
    return f"corr_{uuid.uuid4().hex[:12]}"


def generate_trace_id() -> str:
    return uuid.uuid4().hex


def generate_span_id() -> str:
    return uuid.uuid4().hex[:16]


def get_current_trace_context() -> Optional[TraceContext]:
    return _TRACE_CONTEXT_VAR.get()


def get_current_correlation_id() -> Optional[str]:
    ctx = _TRACE_CONTEXT_VAR.get()
    return ctx.correlation_id if ctx is not None else None


def ensure_correlation_id(preferred: Optional[str] = None) -> str:
    norm = normalize_correlation_id(preferred)
    if norm is not None:
        return norm
    current = get_current_correlation_id()
    if current is not None:
        return current
    return generate_correlation_id()


@contextlib.contextmanager
def correlation_scope(
    correlation_id: Optional[str] = None,
    *,
    trace_id: Optional[str] = None,
    request_path: Optional[str] = None,
    session_id: Optional[str] = None,
    turn_id: Optional[str] = None,
) -> Iterator[TraceContext]:
    """
    Bind a `TraceContext` safely into `contextvars` for the current synchronous
    or async execution scope and always reset it on exit.
    """
    parent = _TRACE_CONTEXT_VAR.get()
    resolved_corr = (
        normalize_correlation_id(correlation_id)
        or (parent.correlation_id if parent is not None else None)
        or generate_correlation_id()
    )
    resolved_trace = (
        normalize_correlation_id(trace_id)
        or (parent.trace_id if parent is not None else None)
        or generate_trace_id()
    )
    ctx = TraceContext(
        correlation_id=resolved_corr,
        trace_id=resolved_trace,
        span_id=generate_span_id(),
        request_path=request_path or (parent.request_path if parent is not None else None),
        session_id=session_id or (parent.session_id if parent is not None else None),
        turn_id=turn_id or (parent.turn_id if parent is not None else None),
    )
    token = _TRACE_CONTEXT_VAR.set(ctx)
    try:
        yield ctx
    finally:
        _TRACE_CONTEXT_VAR.reset(token)


def format_structured_log(
    event: str,
    *,
    component: str = "app",
    correlation_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    **fields: Any,
) -> str:
    """Format a compact, privacy-redacted structured JSON operational log line."""
    ctx = get_current_trace_context()
    payload: Dict[str, Any] = {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "event": sanitize_code(event, "operational_event"),
        "component": sanitize_code(component, "app"),
        "correlation_id": normalize_correlation_id(correlation_id)
        or (ctx.correlation_id if ctx is not None else None),
        "trace_id": normalize_correlation_id(trace_id)
        or (ctx.trace_id if ctx is not None else None),
    }
    if ctx is not None and ctx.session_id and "session_id" not in fields:
        payload["session_id"] = sanitize_code(ctx.session_id)
    if ctx is not None and ctx.turn_id and "turn_id" not in fields:
        payload["turn_id"] = sanitize_code(ctx.turn_id)

    sanitized_fields = sanitize_attributes(fields)
    if sanitized_fields:
        payload.update(sanitized_fields)
    return json.dumps(payload, separators=(",", ":"), sort_keys=False)


# ============================================================================
# Provider Health Registry & Circuit Breaker
# ============================================================================


@dataclass(frozen=True)
class ProviderHealthSnapshot:
    """Immutable snapshot of a provider's circuit breaker and failure/recovery metrics."""

    provider_key: str
    provider_type: str
    provider_name: str
    model_or_target: Optional[str]
    status: ProviderHealthStatus
    circuit_state: CircuitState
    consecutive_failures: int
    consecutive_successes: int
    total_failures: int
    total_successes: int
    cooldown_remaining_seconds: float
    last_error_code: Optional[str]
    last_failure_at: Optional[float]
    last_success_at: Optional[float]
    is_distributed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider_key": self.provider_key,
            "provider_type": self.provider_type,
            "provider_name": self.provider_name,
            "model_or_target": self.model_or_target,
            "status": self.status,
            "circuit_state": self.circuit_state,
            "consecutive_failures": self.consecutive_failures,
            "consecutive_successes": self.consecutive_successes,
            "total_failures": self.total_failures,
            "total_successes": self.total_successes,
            "cooldown_remaining_seconds": round(max(0.0, self.cooldown_remaining_seconds), 3),
            "last_error_code": self.last_error_code,
            "is_distributed": self.is_distributed,
        }


@dataclass
class _MutableProviderEntry:
    provider_key: str
    provider_type: str = "other"
    provider_name: str = "unknown"
    model_or_target: Optional[str] = None
    failure_threshold: int = 3
    cooldown_seconds: float = 60.0
    half_open_success_threshold: int = 1
    status: ProviderHealthStatus = "healthy"
    circuit_state: CircuitState = "closed"
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    total_failures: int = 0
    total_successes: int = 0
    cooldown_until: Optional[float] = None
    half_open_probe_in_flight: bool = False
    half_open_probe_started_at: Optional[float] = None
    last_error_code: Optional[str] = None
    last_failure_at: Optional[float] = None
    last_success_at: Optional[float] = None


class ProviderHealthRegistry(ABC):
    """Provider-independent contract tracking AI provider health & circuit breakers."""

    @property
    @abstractmethod
    def is_distributed(self) -> bool:
        """True only if health state is shared across separate worker processes/hosts."""

    @abstractmethod
    def register_provider(
        self,
        provider_key: str,
        *,
        provider_type: str = "other",
        provider_name: str = "unknown",
        model_or_target: Optional[str] = None,
        failure_threshold: Optional[int] = None,
        cooldown_seconds: Optional[float] = None,
        half_open_success_threshold: Optional[int] = None,
    ) -> None:
        """Register or update policy metadata for `provider_key` without resetting active circuit state."""

    @abstractmethod
    def allow_request_sync(self, provider_key: str) -> bool:
        """Return True if a request is permitted under current circuit-breaker state."""

    @abstractmethod
    def record_success_sync(
        self,
        provider_key: str,
        *,
        latency_ms: Optional[float] = None,
    ) -> ProviderHealthSnapshot:
        """Record a successful call, closing open/half-open circuits cleanly."""

    @abstractmethod
    def record_failure_sync(
        self,
        provider_key: str,
        *,
        error_code: Optional[str] = None,
        is_transient: bool = True,
    ) -> ProviderHealthSnapshot:
        """Record a failed call, opening circuit once failure threshold is reached."""

    @abstractmethod
    def mark_status_sync(
        self,
        provider_key: str,
        is_healthy: bool,
        *,
        error_code: Optional[str] = None,
    ) -> ProviderHealthSnapshot:
        """Explicitly mark provider health (e.g., from legacy model cache overrides)."""

    @abstractmethod
    def get_snapshot_sync(self, provider_key: str) -> Optional[ProviderHealthSnapshot]:
        """Return immutable health snapshot for `provider_key` or None if unknown."""

    @abstractmethod
    def snapshot_all_sync(self) -> Dict[str, Dict[str, Any]]:
        """Return redacted dictionary of all registered providers and their circuit states."""

    async def allow_request(self, provider_key: str) -> bool:
        return self.allow_request_sync(provider_key)

    async def record_success(
        self,
        provider_key: str,
        *,
        latency_ms: Optional[float] = None,
    ) -> ProviderHealthSnapshot:
        return self.record_success_sync(provider_key, latency_ms=latency_ms)

    async def record_failure(
        self,
        provider_key: str,
        *,
        error_code: Optional[str] = None,
        is_transient: bool = True,
    ) -> ProviderHealthSnapshot:
        return self.record_failure_sync(provider_key, error_code=error_code, is_transient=is_transient)

    async def snapshot_all(self) -> Dict[str, Dict[str, Any]]:
        return self.snapshot_all_sync()


class LocalProviderHealthRegistry(ProviderHealthRegistry):
    """
    Thread-safe and async-safe process-local `ProviderHealthRegistry`.

    Implements deterministic circuit-breaker state transitions:
    `closed` -> `open` (on reaching `failure_threshold`)
    -> `half_open` (after `cooldown_seconds` elapses, permitting single trial)
    -> `closed` (after `half_open_success_threshold` successes) or back to `open` on failure.

    Single-process only (`is_distributed=False`).
    """

    def __init__(
        self,
        *,
        default_failure_threshold: int = 3,
        default_cooldown_seconds: float = 60.0,
        default_half_open_success_threshold: int = 1,
        half_open_probe_timeout_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock = threading.Lock()
        self._default_failure_threshold = max(1, int(default_failure_threshold))
        self._default_cooldown_seconds = max(0.01, float(default_cooldown_seconds))
        self._default_half_open_success_threshold = max(1, int(default_half_open_success_threshold))
        self._half_open_probe_timeout_seconds = max(1.0, float(half_open_probe_timeout_seconds))
        self._clock = clock
        self._entries: Dict[str, _MutableProviderEntry] = {}

    @property
    def is_distributed(self) -> bool:
        return False

    def _get_or_create_locked(self, provider_key: str) -> _MutableProviderEntry:
        entry = self._entries.get(provider_key)
        if entry is None:
            entry = _MutableProviderEntry(
                provider_key=provider_key,
                failure_threshold=self._default_failure_threshold,
                cooldown_seconds=self._default_cooldown_seconds,
                half_open_success_threshold=self._default_half_open_success_threshold,
            )
            self._entries[provider_key] = entry
        return entry

    def _advance_clock_state_locked(self, entry: _MutableProviderEntry, now: float) -> None:
        if entry.circuit_state == "open" and entry.cooldown_until is not None and now >= entry.cooldown_until:
            entry.circuit_state = "half_open"
            entry.status = "degraded"
            entry.half_open_probe_in_flight = False
            entry.half_open_probe_started_at = None
        elif (
            entry.circuit_state == "half_open"
            and entry.half_open_probe_in_flight
            and entry.half_open_probe_started_at is not None
            and (now - entry.half_open_probe_started_at) >= self._half_open_probe_timeout_seconds
        ):
            entry.half_open_probe_in_flight = False
            entry.half_open_probe_started_at = None

    def _to_snapshot_locked(self, entry: _MutableProviderEntry, now: float) -> ProviderHealthSnapshot:
        self._advance_clock_state_locked(entry, now)
        cooldown_rem = 0.0
        if entry.circuit_state == "open" and entry.cooldown_until is not None:
            cooldown_rem = max(0.0, entry.cooldown_until - now)
        return ProviderHealthSnapshot(
            provider_key=entry.provider_key,
            provider_type=entry.provider_type,
            provider_name=entry.provider_name,
            model_or_target=entry.model_or_target,
            status=entry.status,
            circuit_state=entry.circuit_state,
            consecutive_failures=entry.consecutive_failures,
            consecutive_successes=entry.consecutive_successes,
            total_failures=entry.total_failures,
            total_successes=entry.total_successes,
            cooldown_remaining_seconds=cooldown_rem,
            last_error_code=entry.last_error_code,
            last_failure_at=entry.last_failure_at,
            last_success_at=entry.last_success_at,
            is_distributed=False,
        )

    def register_provider(
        self,
        provider_key: str,
        *,
        provider_type: str = "other",
        provider_name: str = "unknown",
        model_or_target: Optional[str] = None,
        failure_threshold: Optional[int] = None,
        cooldown_seconds: Optional[float] = None,
        half_open_success_threshold: Optional[int] = None,
    ) -> None:
        with self._lock:
            entry = self._get_or_create_locked(provider_key)
            entry.provider_type = provider_type or entry.provider_type
            entry.provider_name = provider_name or entry.provider_name
            if model_or_target is not None:
                entry.model_or_target = model_or_target
            if failure_threshold is not None:
                entry.failure_threshold = max(1, int(failure_threshold))
            if cooldown_seconds is not None:
                entry.cooldown_seconds = max(0.01, float(cooldown_seconds))
            if half_open_success_threshold is not None:
                entry.half_open_success_threshold = max(1, int(half_open_success_threshold))

    def allow_request_sync(self, provider_key: str) -> bool:
        with self._lock:
            now = self._clock()
            entry = self._entries.get(provider_key)
            if entry is None:
                return True
            self._advance_clock_state_locked(entry, now)
            if entry.circuit_state == "closed":
                return True
            if entry.circuit_state == "open":
                return False
            # half_open: allow a single in-flight probe trial cleanly
            if entry.half_open_probe_in_flight:
                return False
            entry.half_open_probe_in_flight = True
            entry.half_open_probe_started_at = now
            return True

    def record_success_sync(
        self,
        provider_key: str,
        *,
        latency_ms: Optional[float] = None,
    ) -> ProviderHealthSnapshot:
        _ = latency_ms
        with self._lock:
            now = self._clock()
            entry = self._get_or_create_locked(provider_key)
            self._advance_clock_state_locked(entry, now)
            entry.total_successes += 1
            entry.consecutive_successes += 1
            entry.last_success_at = now
            entry.half_open_probe_in_flight = False
            entry.half_open_probe_started_at = None

            if entry.circuit_state == "half_open":
                if entry.consecutive_successes >= entry.half_open_success_threshold:
                    entry.circuit_state = "closed"
                    entry.status = "healthy"
                    entry.consecutive_failures = 0
                    entry.cooldown_until = None
                    entry.last_error_code = None
            else:
                entry.circuit_state = "closed"
                entry.status = "healthy"
                entry.consecutive_failures = 0
                entry.cooldown_until = None
                entry.last_error_code = None

            return self._to_snapshot_locked(entry, now)

    def record_failure_sync(
        self,
        provider_key: str,
        *,
        error_code: Optional[str] = None,
        is_transient: bool = True,
    ) -> ProviderHealthSnapshot:
        _ = is_transient
        with self._lock:
            now = self._clock()
            entry = self._get_or_create_locked(provider_key)
            self._advance_clock_state_locked(entry, now)
            entry.total_failures += 1
            entry.consecutive_failures += 1
            entry.consecutive_successes = 0
            entry.last_failure_at = now
            entry.last_error_code = sanitize_code(error_code, "provider_error")
            entry.half_open_probe_in_flight = False
            entry.half_open_probe_started_at = None

            if entry.circuit_state == "half_open" or entry.consecutive_failures >= entry.failure_threshold:
                entry.circuit_state = "open"
                entry.status = "unhealthy"
                entry.cooldown_until = now + entry.cooldown_seconds
            else:
                entry.circuit_state = "closed"
                entry.status = "degraded"

            return self._to_snapshot_locked(entry, now)

    def mark_status_sync(
        self,
        provider_key: str,
        is_healthy: bool,
        *,
        error_code: Optional[str] = None,
    ) -> ProviderHealthSnapshot:
        if is_healthy:
            with self._lock:
                now = self._clock()
                entry = self._get_or_create_locked(provider_key)
                entry.circuit_state = "closed"
                entry.status = "healthy"
                entry.consecutive_failures = 0
                entry.consecutive_successes += 1
                entry.total_successes += 1
                entry.cooldown_until = None
                entry.half_open_probe_in_flight = False
                entry.half_open_probe_started_at = None
                entry.last_error_code = None
                entry.last_success_at = now
                return self._to_snapshot_locked(entry, now)
        return self.record_failure_sync(provider_key, error_code=error_code or "marked_unhealthy")

    def get_snapshot_sync(self, provider_key: str) -> Optional[ProviderHealthSnapshot]:
        with self._lock:
            entry = self._entries.get(provider_key)
            if entry is None:
                return None
            return self._to_snapshot_locked(entry, self._clock())

    def snapshot_all_sync(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            now = self._clock()
            return {
                key: self._to_snapshot_locked(entry, now).to_dict()
                for key, entry in sorted(self._entries.items())
            }


# ============================================================================
# Operational Telemetry Sink
# ============================================================================


@dataclass(frozen=True)
class OperationalEvent:
    """Privacy-safe structured operational telemetry event."""

    timestamp: str
    event_name: str
    component: str
    outcome: str
    correlation_id: Optional[str] = None
    trace_id: Optional[str] = None
    duration_ms: Optional[float] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "event_name": self.event_name,
            "component": self.component,
            "outcome": self.outcome,
            "correlation_id": self.correlation_id,
            "trace_id": self.trace_id,
            "duration_ms": self.duration_ms,
            "attributes": dict(self.attributes),
        }


class OperationalTelemetrySink(ABC):
    """Provider-independent contract for bounded operational events and counters."""

    @property
    @abstractmethod
    def is_distributed(self) -> bool:
        """True only if telemetry is exported to a shared external collector."""

    @abstractmethod
    def record_event(
        self,
        event_name: str,
        *,
        component: str,
        outcome: str = "ok",
        correlation_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        duration_ms: Optional[float] = None,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> OperationalEvent:
        """Record a bounded, scrubbed operational event."""

    @abstractmethod
    def record_metric(
        self,
        metric_name: str,
        value: float = 1.0,
        *,
        component: str = "api",
        unit: str = "count",
        attributes: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a bounded numeric operational metric observation."""

    @abstractmethod
    def get_recent_events(
        self,
        limit: int = 50,
        *,
        component: Optional[str] = None,
        outcome: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve up to `limit` most recent scrubbed events."""

    @abstractmethod
    def get_summary(self) -> Dict[str, Any]:
        """Return bounded aggregate operational summary."""


class LocalOperationalTelemetrySink(OperationalTelemetrySink):
    """
    Bounded in-memory operational telemetry sink.
    Uses fixed-capacity `deque(maxlen=max_events)` and bounded LRU `OrderedDict` metrics
    so memory consumption stays strictly capped regardless of uptime or request volume.
    """

    def __init__(
        self,
        *,
        max_events: int = 500,
        max_metrics: int = 256,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._max_events = max(10, min(10000, int(max_events)))
        self._max_metrics = max(16, min(4096, int(max_metrics)))
        self._clock = clock
        self._lock = threading.Lock()
        self._events: Deque[OperationalEvent] = deque(maxlen=self._max_events)
        self._metrics: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._total_events_recorded: int = 0
        self._dropped_events_count: int = 0

    @property
    def is_distributed(self) -> bool:
        return False

    def record_event(
        self,
        event_name: str,
        *,
        component: str,
        outcome: str = "ok",
        correlation_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        duration_ms: Optional[float] = None,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> OperationalEvent:
        ctx = get_current_trace_context()
        corr = normalize_correlation_id(correlation_id) or (ctx.correlation_id if ctx is not None else None)
        tr = normalize_correlation_id(trace_id) or (ctx.trace_id if ctx is not None else None)
        ts = datetime.datetime.fromtimestamp(self._clock(), tz=datetime.timezone.utc).isoformat()
        clean_duration = round(max(0.0, float(duration_ms)), 2) if duration_ms is not None else None

        ev = OperationalEvent(
            timestamp=ts,
            event_name=sanitize_code(event_name, "event") or "event",
            component=sanitize_code(component, "app") or "app",
            outcome=sanitize_code(outcome, "ok") or "ok",
            correlation_id=corr,
            trace_id=tr,
            duration_ms=clean_duration,
            attributes=sanitize_attributes(attributes),
        )
        with self._lock:
            self._total_events_recorded += 1
            if len(self._events) >= self._max_events:
                self._dropped_events_count += 1
            self._events.append(ev)
        return ev

    def record_metric(
        self,
        metric_name: str,
        value: float = 1.0,
        *,
        component: str = "api",
        unit: str = "count",
        attributes: Optional[Dict[str, Any]] = None,
    ) -> None:
        _ = attributes  # Avoid high-cardinality PII/tag explosion inside metric keys
        clean_name = sanitize_code(metric_name, "metric", max_len=80) or "metric"
        clean_comp = sanitize_code(component, "api", max_len=32) or "api"
        metric_key = f"{clean_comp}.{clean_name}"
        num_val = float(value)

        with self._lock:
            entry = self._metrics.get(metric_key)
            if entry is None:
                while len(self._metrics) >= self._max_metrics:
                    self._metrics.popitem(last=False)
                self._metrics[metric_key] = {
                    "component": clean_comp,
                    "unit": sanitize_code(unit, "count", max_len=16),
                    "count": 1,
                    "sum": round(num_val, 3),
                    "min": round(num_val, 3),
                    "max": round(num_val, 3),
                    "last": round(num_val, 3),
                }
            else:
                self._metrics.move_to_end(metric_key)
                entry["count"] += 1
                entry["sum"] = round(entry["sum"] + num_val, 3)
                entry["min"] = round(min(entry["min"], num_val), 3)
                entry["max"] = round(max(entry["max"], num_val), 3)
                entry["last"] = round(num_val, 3)

    def get_recent_events(
        self,
        limit: int = 50,
        *,
        component: Optional[str] = None,
        outcome: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        clamped = max(1, min(self._max_events, int(limit)))
        comp_filter = sanitize_code(component) if component else None
        out_filter = sanitize_code(outcome) if outcome else None

        with self._lock:
            matched: List[Dict[str, Any]] = []
            for ev in reversed(self._events):
                if comp_filter and ev.component != comp_filter:
                    continue
                if out_filter and ev.outcome != out_filter:
                    continue
                matched.append(ev.to_dict())
                if len(matched) >= clamped:
                    break
            return matched

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "is_distributed": False,
                "retained_events": len(self._events),
                "max_events": self._max_events,
                "total_events_recorded": self._total_events_recorded,
                "dropped_oldest_count": self._dropped_events_count,
                "retained_metrics": len(self._metrics),
                "max_metrics": self._max_metrics,
                "metrics": {k: dict(v) for k, v in self._metrics.items()},
            }


# ============================================================================
# Configuration & Factories (Fail-Closed for Distributed Backends)
# ============================================================================


def validate_observability_config(*, strict: Optional[bool] = None) -> Dict[str, Any]:
    """Validate provider-health & telemetry backend config without exposing credentials."""
    _ = is_strict_environment() if strict is None else strict

    health_mode = (os.getenv("PROVIDER_HEALTH_MODE", "local") or "local").strip().lower()
    if health_mode not in VALID_HEALTH_MODES:
        raise ObservabilityConfigurationError(
            f"Unsupported PROVIDER_HEALTH_MODE='{health_mode}'. Allowed: {sorted(VALID_HEALTH_MODES)}."
        )
    if health_mode != "local":
        raise ObservabilityConfigurationError(
            f"PROVIDER_HEALTH_MODE='{health_mode}' requires an external distributed health store (Redis), "
            "which is not configured in this build. Set PROVIDER_HEALTH_MODE='local'."
        )

    telemetry_mode = (os.getenv("TELEMETRY_SINK_MODE", "local") or "local").strip().lower()
    if telemetry_mode not in VALID_TELEMETRY_MODES:
        raise ObservabilityConfigurationError(
            f"Unsupported TELEMETRY_SINK_MODE='{telemetry_mode}'. Allowed: {sorted(VALID_TELEMETRY_MODES)}."
        )
    if telemetry_mode != "local":
        raise ObservabilityConfigurationError(
            f"TELEMETRY_SINK_MODE='{telemetry_mode}' requires an external telemetry collector, "
            "which is not configured in this build. Set TELEMETRY_SINK_MODE='local'."
        )

    raw_max_events = (os.getenv("TELEMETRY_MAX_EVENTS", "500") or "500").strip()
    try:
        max_events = int(raw_max_events)
    except ValueError as exc:
        raise ObservabilityConfigurationError("TELEMETRY_MAX_EVENTS must be an integer.") from exc
    if max_events < 10 or max_events > 10000:
        raise ObservabilityConfigurationError("TELEMETRY_MAX_EVENTS must be between 10 and 10000.")

    raw_thresh = (os.getenv("PROVIDER_CB_FAILURE_THRESHOLD", "3") or "3").strip()
    try:
        cb_thresh = int(raw_thresh)
    except ValueError as exc:
        raise ObservabilityConfigurationError("PROVIDER_CB_FAILURE_THRESHOLD must be a positive integer.") from exc
    if cb_thresh < 1 or cb_thresh > 100:
        raise ObservabilityConfigurationError("PROVIDER_CB_FAILURE_THRESHOLD must be between 1 and 100.")

    raw_cooldown = (os.getenv("PROVIDER_CB_COOLDOWN_SECONDS", "60.0") or "60.0").strip()
    try:
        cb_cooldown = float(raw_cooldown)
    except (ValueError, TypeError) as exc:
        raise ObservabilityConfigurationError("PROVIDER_CB_COOLDOWN_SECONDS must be a positive number.") from exc
    if cb_cooldown <= 0:
        raise ObservabilityConfigurationError("PROVIDER_CB_COOLDOWN_SECONDS must be greater than 0.")

    return {
        "health_mode": health_mode,
        "telemetry_mode": telemetry_mode,
        "max_events": max_events,
        "cb_failure_threshold": cb_thresh,
        "cb_cooldown_seconds": cb_cooldown,
    }


def get_provider_health_registry(*, strict: Optional[bool] = None) -> ProviderHealthRegistry:
    cfg = validate_observability_config(strict=strict)
    return LocalProviderHealthRegistry(
        default_failure_threshold=cfg["cb_failure_threshold"],
        default_cooldown_seconds=cfg["cb_cooldown_seconds"],
    )


def get_operational_telemetry_sink(*, strict: Optional[bool] = None) -> OperationalTelemetrySink:
    cfg = validate_observability_config(strict=strict)
    return LocalOperationalTelemetrySink(max_events=cfg["max_events"])
