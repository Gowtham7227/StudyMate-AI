import os
import time
import asyncio
import inspect
import logging
import threading
from abc import ABC, abstractmethod
from typing import Optional, List, Type, Any, Dict, AsyncIterator, Literal, Union, Annotated, Callable
from pydantic import BaseModel, Field

from backend.app.config import (
    ConfigurationError,
    get_environment,
    is_mock_provider_name,
    is_strict_environment,
)
from backend.app.services.observability import (
    LocalProviderHealthRegistry,
    ProviderHealthRegistry,
    redact_sensitive_text,
    sanitize_code,
)

def classify_llm_error(exc: Exception) -> str:
    """Classify provider exceptions cleanly without exposing credentials."""
    msg = f"{type(exc).__name__}: {exc}".lower()
    if any(k in msg for k in ("api_key_invalid", "invalid api key", "permission_denied", "401", "403", "unauthorized")):
        return "auth_error"
    if any(k in msg for k in ("429", "quota", "rate limit", "resource_exhausted")):
        return "rate_limited"
    if isinstance(exc, asyncio.TimeoutError) or "timeout" in msg or "timed out" in msg:
        return "timeout"
    if isinstance(exc, ValueError) or "validation" in msg:
        return "validation_error"
    return "transient_provider_error"

logger = logging.getLogger("uvicorn.error")

LLM_DEFAULT_TIMEOUT_SECONDS = float(os.getenv("LLM_DEFAULT_TIMEOUT_SECONDS", "45.0"))
LLM_DEFAULT_CHUNK_IDLE_TIMEOUT_SECONDS = float(
    os.getenv("LLM_DEFAULT_CHUNK_IDLE_TIMEOUT_SECONDS", "10.0")
)

class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    candidate_tokens: int = 0
    total_tokens: int = 0
    usage_available: bool = True
    prompt_tokens_available: Optional[bool] = None
    candidate_tokens_available: Optional[bool] = None
    total_tokens_available: Optional[bool] = None

class LLMResponse(BaseModel):
    content: str
    model: str
    usage: TokenUsage
    latency_ms: float
    parsed_json: Optional[Any] = None

class LLMException(Exception):
    """Custom exception raised when LLM generation fails across all candidate models."""
    pass


# ============================================================================
# Streaming Event Contracts (Phase 6.4E Step 1)
# ============================================================================

class LLMStreamEvent(BaseModel):
    """Base model for incremental LLM token streaming events."""
    event_type: Literal["llm_token_delta", "llm_stream_completed", "llm_stream_error"]
    model: str = ""
    sequence_index: int = Field(default=0, ge=0)


class LLMTokenDelta(LLMStreamEvent):
    """Emitted as each non-empty text chunk arrives from the LLM stream."""
    event_type: Literal["llm_token_delta"] = "llm_token_delta"
    delta_text: str
    accumulated_chars: int = 0


class LLMStreamCompleted(LLMStreamEvent):
    """Terminal event emitted after the LLM stream finishes cleanly."""
    event_type: Literal["llm_stream_completed"] = "llm_stream_completed"
    full_text: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    first_token_ms: Optional[float] = None
    latency_ms: float = 0.0


class LLMStreamError(LLMStreamEvent):
    """Terminal event emitted when streaming fails or times out."""
    event_type: Literal["llm_stream_error"] = "llm_stream_error"
    error_code: str = "LLM_STREAM_ERROR"
    message: str
    is_transient: bool = True
    partial_text_len: int = 0
    usage: Optional[TokenUsage] = None
    latency_ms: float = 0.0


LLMStreamEventUnion = Annotated[
    Union[LLMTokenDelta, LLMStreamCompleted, LLMStreamError],
    Field(discriminator="event_type"),
]


def supports_llm_streaming(llm_service: Optional[object]) -> bool:
    """
    Safely check whether an LLM service supports incremental token streaming.
    Uses `is True` identity (not truthiness) to guard against bare MagicMock
    instances returning truthy child MagicMock attributes under MOCK_AI_SERVICES=1.
    """
    if llm_service is None:
        return False
    return (
        getattr(llm_service, "supports_streaming", False) is True
        and callable(getattr(llm_service, "stream_generate", None))
    )


class LLMService(ABC):
    """Abstract interface for Large Language Model service adapters."""

    @property
    def supports_streaming(self) -> bool:
        """Whether this adapter implements true incremental token streaming."""
        return False

    @property
    def supports_model_routing(self) -> bool:
        """Whether this adapter safely supports per-call allowlisted `preferred_model` selection."""
        return False

    @property
    def supports_multimodal(self) -> bool:
        """Whether this adapter safely accepts image bytes/mime_type alongside text prompts."""
        return False

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        json_schema: Optional[Type[BaseModel]] = None,
        timeout: float = LLM_DEFAULT_TIMEOUT_SECONDS,
        preferred_model: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        image_mime_type: Optional[str] = None,
    ) -> LLMResponse:
        """
        Generate completion from LLM with optional system instruction, JSON schema validation,
        and allowlisted per-call preferred model selection.
        """
        pass

    async def stream_generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        timeout: float = LLM_DEFAULT_TIMEOUT_SECONDS,
        chunk_idle_timeout: float = LLM_DEFAULT_CHUNK_IDLE_TIMEOUT_SECONDS,
        preferred_model: Optional[str] = None,
    ) -> AsyncIterator[LLMStreamEventUnion]:
        """
        Stream incremental text deltas from the LLM for natural-language generation.
        Structured json_schema calls intentionally remain batch-only via `generate()`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement incremental token streaming."
        )
        if False:  # pragma: no cover - preserves async generator typing
            yield LLMTokenDelta(delta_text="")

class GeminiAdapter(LLMService):
    """
    Decoupled adapter wrapping the google-genai SDK.
    Supports candidate fallback models, positive and negative health-check caching,
    token usage profiling, latency tracking, and structured Pydantic schema validation.
    """

    HEALTH_CHECK_TTL_SECONDS = 86400  # 24 hours positive health TTL
    UNHEALTHY_RETRY_TTL_SECONDS = float(os.getenv("UNHEALTHY_RETRY_TTL_SECONDS", "60.0"))  # 60s negative health retry TTL

    def __init__(
        self,
        api_key: Optional[str] = None,
        primary_model: Optional[str] = None,
        fallback_models: Optional[List[str]] = None,
        lightweight_model: Optional[str] = None,
        client: Optional[object] = None,
        health_registry: Optional[ProviderHealthRegistry] = None,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.primary_model = primary_model or os.getenv("GEMINI_PRIMARY_MODEL", "gemini-3.5-flash")

        fallbacks_env = os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-3.6-flash")
        self.fallback_models = fallback_models or [m.strip() for m in fallbacks_env.split(",") if m.strip()]

        # Candidate model list ordered by priority
        self.candidate_models = [self.primary_model] + [m for m in self.fallback_models if m != self.primary_model]

        # Allowlisted lightweight model for low-complexity tasks (never switches to unconfigured model)
        configured_light = lightweight_model if lightweight_model is not None else os.getenv("GEMINI_LIGHTWEIGHT_MODEL")
        if configured_light is not None:
            cleaned_light = configured_light.strip()
            self.lightweight_model: Optional[str] = cleaned_light if cleaned_light in self.candidate_models else None
            if cleaned_light and self.lightweight_model is None:
                logger.warning(
                    "Ignoring unconfigured GEMINI_LIGHTWEIGHT_MODEL '%s'; must be in candidate_models.",
                    sanitize_code(cleaned_light, "unknown", max_len=64),
                )
        else:
            self.lightweight_model = next(
                (m for m in self.candidate_models if "lite" in m.lower()),
                None,
            )

        # Thread-safe health-check cache: model_name -> (is_healthy: bool, timestamp: float)
        self._health_lock = threading.Lock()
        self._health_cache: Dict[str, tuple[bool, float]] = {}
        self._health_registry: ProviderHealthRegistry = (
            health_registry
            if health_registry is not None
            else LocalProviderHealthRegistry(
                default_failure_threshold=1,
                default_cooldown_seconds=self.UNHEALTHY_RETRY_TTL_SECONDS,
            )
        )
        self._register_models_in_registry()

        if client is not None:
            self._client = client
        else:
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY missing. Cannot initialize GeminiAdapter.")
            try:
                from google import genai
                self._client = genai.Client(api_key=self.api_key)
            except ImportError:
                raise RuntimeError("google-genai package is required for GeminiAdapter.")

    def is_model_healthy(self, model_name: str, probe_generation: bool = False) -> bool:
        """
        Check model health using differential TTL caching:
        - 24 hours for healthy models
        - 60 seconds retry TTL for failed/unhealthy models
        Performs a safe, lightweight generateContent probe when probe_generation=True,
        or metadata verification when probe_generation=False.
        Returns cached status if available and fresh.
        """
        now = time.time()
        with self._health_lock:
            if model_name in self._health_cache:
                is_healthy, last_checked = self._health_cache[model_name]
                ttl = self.HEALTH_CHECK_TTL_SECONDS if is_healthy else self.UNHEALTHY_RETRY_TTL_SECONDS
                if now - last_checked < ttl:
                    return is_healthy

        try:
            if probe_generation:
                from google.genai import types
                self._client.models.generate_content(
                    model=model_name,
                    contents="ping",
                    config=types.GenerateContentConfig(max_output_tokens=5, temperature=0.0)
                )
            elif hasattr(self._client, "models") and hasattr(self._client.models, "get"):
                self._client.models.get(model=model_name)
            self.mark_model_status(model_name, True)
            return True
        except Exception:
            self.mark_model_status(model_name, False)
            return False

    def _register_models_in_registry(self) -> None:
        for model_name in self.candidate_models:
            self._health_registry.register_provider(
                f"llm:gemini:{model_name}",
                provider_type="llm",
                provider_name="gemini",
                model_or_target=model_name,
                failure_threshold=1,
                cooldown_seconds=self.UNHEALTHY_RETRY_TTL_SECONDS,
            )

    def bind_health_registry(self, health_registry: ProviderHealthRegistry) -> None:
        """Bind a shared ProviderHealthRegistry (e.g. from app.state.provider_health)."""
        self._health_registry = health_registry
        self._register_models_in_registry()

    def mark_model_status(self, model_name: str, is_healthy: bool, error_code: Optional[str] = None) -> None:
        """Explicitly update model health cache and circuit-breaker registry safely."""
        with self._health_lock:
            self._health_cache[model_name] = (is_healthy, time.time())
        self._health_registry.register_provider(
            f"llm:gemini:{model_name}",
            provider_type="llm",
            provider_name="gemini",
            model_or_target=model_name,
            failure_threshold=1,
            cooldown_seconds=self.UNHEALTHY_RETRY_TTL_SECONDS,
        )
        self._health_registry.mark_status_sync(
            f"llm:gemini:{model_name}",
            is_healthy,
            error_code=sanitize_code(error_code) if error_code else None,
        )

    def _build_generate_config(
        self,
        system_instruction: Optional[str],
        temperature: float,
        json_schema: Optional[Type[BaseModel]] = None,
    ) -> Any:
        """Build a google-genai GenerateContentConfig cleanly."""
        from google.genai import types

        config_kwargs: Dict[str, Any] = {
            "temperature": temperature,
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if json_schema:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = json_schema

        return types.GenerateContentConfig(**config_kwargs)

    @staticmethod
    def _extract_usage(response: Any) -> Optional[TokenUsage]:
        """Extract TokenUsage from a GenerateContentResponse if usage_metadata is populated."""
        meta = getattr(response, "usage_metadata", None) if response else None
        if not meta:
            return None

        def _opt_int(val: Any) -> Optional[int]:
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                return val
            return None

        p_tok = _opt_int(getattr(meta, "prompt_token_count", None))
        c_tok = _opt_int(getattr(meta, "candidates_token_count", None))
        t_tok = _opt_int(getattr(meta, "total_token_count", None))

        if p_tok is None and c_tok is None and t_tok is None:
            return None

        return TokenUsage(
            prompt_tokens=p_tok if p_tok is not None else 0,
            candidate_tokens=c_tok if c_tok is not None else 0,
            total_tokens=t_tok if t_tok is not None else 0,
            usage_available=True,
            prompt_tokens_available=(p_tok is not None),
            candidate_tokens_available=(c_tok is not None),
            total_tokens_available=(t_tok is not None),
        )

    def _is_model_suppressed(self, model_name: str) -> bool:
        """Check differential health cache and circuit-breaker registry during cooldown."""
        now = time.time()
        with self._health_lock:
            entry = self._health_cache.get(model_name)
        if entry:
            is_healthy, last_checked = entry
            ttl = self.HEALTH_CHECK_TTL_SECONDS if is_healthy else self.UNHEALTHY_RETRY_TTL_SECONDS
            if not is_healthy and (now - last_checked < ttl):
                return True
            if not is_healthy and (now - last_checked >= ttl):
                return False
        return not self._health_registry.allow_request_sync(f"llm:gemini:{model_name}")

    def _has_configured_async_stream(self) -> bool:
        """
        Determine whether client.aio.models.generate_content_stream should be used.
        Handles real google.genai.Client, custom async fakes, and unittest.mock objects
        without mistakenly picking an unconfigured MagicMock child over client.models.
        """
        from unittest.mock import NonCallableMock

        aio = getattr(self._client, "aio", None)
        if aio is None:
            return False

        if isinstance(self._client, NonCallableMock):
            mock_children = getattr(self._client, "_mock_children", {})
            if "aio" not in mock_children:
                return False
            aio_models = getattr(aio, "models", None)
            if aio_models is None:
                return False
            if isinstance(aio_models, NonCallableMock) and "generate_content_stream" not in getattr(aio_models, "_mock_children", {}):
                return False
            return hasattr(aio_models, "generate_content_stream")

        aio_models = getattr(aio, "models", None)
        return callable(getattr(aio_models, "generate_content_stream", None))

    @staticmethod
    def _compute_step_timeout(
        deadline: Optional[float],
        chunk_idle_timeout: Optional[float],
    ) -> tuple[Optional[float], str]:
        """Compute next wait timeout and label ('LLM_STREAM_TIMEOUT' vs 'LLM_CHUNK_TIMEOUT')."""
        remaining: Optional[float] = None
        if deadline is not None:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise _StreamStepTimeout("LLM_STREAM_TIMEOUT", "LLM stream overall timeout exceeded.")

        if remaining is not None and chunk_idle_timeout and chunk_idle_timeout > 0:
            if remaining <= chunk_idle_timeout:
                return remaining, "LLM_STREAM_TIMEOUT"
            return chunk_idle_timeout, "LLM_CHUNK_TIMEOUT"
        if remaining is not None:
            return remaining, "LLM_STREAM_TIMEOUT"
        if chunk_idle_timeout and chunk_idle_timeout > 0:
            return chunk_idle_timeout, "LLM_CHUNK_TIMEOUT"
        return None, "LLM_STREAM_TIMEOUT"

    async def _iter_async_model_chunks(
        self,
        model_name: str,
        prompt: str,
        config: Any,
        deadline: Optional[float],
        chunk_idle_timeout: Optional[float],
    ) -> AsyncIterator[Any]:
        """Open and iterate client.aio.models.generate_content_stream with step timeouts."""
        aio_fn = self._client.aio.models.generate_content_stream
        stream_obj: Any = None
        try:
            step_timeout, timeout_code = self._compute_step_timeout(deadline, chunk_idle_timeout)
            raw_stream = aio_fn(model=model_name, contents=prompt, config=config)
            if inspect.isawaitable(raw_stream):
                try:
                    stream_obj = await asyncio.wait_for(raw_stream, timeout=step_timeout)
                except asyncio.TimeoutError as exc:
                    raise _StreamStepTimeout(
                        timeout_code, f"Timed out opening LLM stream for model '{model_name}'."
                    ) from exc
            else:
                stream_obj = raw_stream

            if not hasattr(stream_obj, "__aiter__"):
                raise TypeError(
                    f"Async stream for model '{model_name}' does not implement __aiter__."
                )

            aiter = stream_obj.__aiter__()
            while True:
                step_timeout, timeout_code = self._compute_step_timeout(deadline, chunk_idle_timeout)
                try:
                    chunk = await asyncio.wait_for(aiter.__anext__(), timeout=step_timeout)
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError as exc:
                    raise _StreamStepTimeout(
                        timeout_code, f"Timed out waiting for next LLM stream chunk on model '{model_name}'."
                    ) from exc
                yield chunk
        finally:
            if stream_obj is not None and hasattr(stream_obj, "aclose"):
                try:
                    await stream_obj.aclose()
                except Exception:
                    pass

    async def _iter_sync_model_chunks(
        self,
        model_name: str,
        prompt: str,
        config: Any,
        deadline: Optional[float],
        chunk_idle_timeout: Optional[float],
    ) -> AsyncIterator[Any]:
        """Bridge synchronous models.generate_content_stream over an asyncio.Queue without blocking."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        cancel_event = threading.Event()

        def _put_safe(kind: str, payload: Any) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))
            except RuntimeError:
                pass

        def _worker() -> None:
            sync_iter = None
            try:
                sync_iter = self._client.models.generate_content_stream(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                for chunk in sync_iter:
                    if cancel_event.is_set():
                        break
                    _put_safe("chunk", chunk)
            except Exception as exc:
                if not cancel_event.is_set():
                    _put_safe("error", exc)
            finally:
                if sync_iter is not None and hasattr(sync_iter, "close"):
                    try:
                        sync_iter.close()
                    except Exception:
                        pass
                _put_safe("done", None)

        loop.run_in_executor(None, _worker)
        try:
            while True:
                step_timeout, timeout_code = self._compute_step_timeout(deadline, chunk_idle_timeout)
                try:
                    kind, payload = await asyncio.wait_for(queue.get(), timeout=step_timeout)
                except asyncio.TimeoutError as exc:
                    raise _StreamStepTimeout(
                        timeout_code, f"Timed out waiting for sync LLM stream chunk on model '{model_name}'."
                    ) from exc
                if kind == "chunk":
                    yield payload
                elif kind == "error":
                    raise payload
                elif kind == "done":
                    break
        finally:
            cancel_event.set()

    @property
    def supports_streaming(self) -> bool:
        """GeminiAdapter supports true incremental token streaming."""
        return True

    @property
    def supports_model_routing(self) -> bool:
        """GeminiAdapter supports allowlisted per-call preferred_model routing."""
        return True

    def _resolve_candidate_order(self, preferred_model: Optional[str]) -> List[str]:
        """
        Place `preferred_model` first ONLY when it belongs to configured `candidate_models`;
        otherwise preserve the default ordered candidate list (fail-closed).
        """
        if isinstance(preferred_model, str):
            chosen = preferred_model.strip()
            if chosen and chosen in self.candidate_models:
                return [chosen] + [m for m in self.candidate_models if m != chosen]
        return list(self.candidate_models)

    @property
    def supports_multimodal(self) -> bool:
        return True

    def _build_generate_contents(
        self,
        prompt: str,
        image_bytes: Optional[bytes] = None,
        image_mime_type: Optional[str] = None,
    ) -> Any:
        """Build plain string or multimodal `[image_part, prompt]` payload for google-genai."""
        if image_bytes and image_mime_type:
            from google.genai import types
            image_part = types.Part.from_bytes(data=image_bytes, mime_type=image_mime_type)
            return [image_part, prompt]
        return prompt

    def _sync_generate(
        self,
        model_name: str,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        json_schema: Optional[Type[BaseModel]],
        image_bytes: Optional[bytes] = None,
        image_mime_type: Optional[str] = None,
    ) -> LLMResponse:
        """Synchronous generation execution with timing and token profiling."""
        config = self._build_generate_config(
            system_instruction=system_instruction,
            temperature=temperature,
            json_schema=json_schema,
        )
        contents = self._build_generate_contents(prompt, image_bytes, image_mime_type)

        t0 = time.perf_counter()
        response = self._client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_text = (response.text or "").strip() if response else ""
        usage = self._extract_usage(response) or TokenUsage(
            usage_available=False,
            prompt_tokens_available=False,
            candidate_tokens_available=False,
            total_tokens_available=False,
        )

        parsed_json_obj = None
        if json_schema and raw_text:
            try:
                parsed_json_obj = json_schema.model_validate_json(raw_text)
            except Exception as e:
                raise ValueError(f"Failed to validate response against {json_schema.__name__}: {e}")

        # Mark model as healthy on success
        self.mark_model_status(model_name, True)

        return LLMResponse(
            content=raw_text,
            model=model_name,
            usage=usage,
            latency_ms=round(latency_ms, 2),
            parsed_json=parsed_json_obj,
        )

    async def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        json_schema: Optional[Type[BaseModel]] = None,
        timeout: float = LLM_DEFAULT_TIMEOUT_SECONDS,
        preferred_model: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        image_mime_type: Optional[str] = None,
    ) -> LLMResponse:
        """
        Generate response with automatic fallback through candidate models on failure.
        Fails fast on credential/auth errors and sanitizes error text.
        """
        last_error: Optional[Exception] = None
        last_error_cat = "unavailable"
        attempted = 0

        for model_name in self._resolve_candidate_order(preferred_model):
            if self._is_model_suppressed(model_name):
                continue

            attempted += 1
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(
                        self._sync_generate,
                        model_name,
                        prompt,
                        system_instruction,
                        temperature,
                        json_schema,
                        image_bytes,
                        image_mime_type,
                    ),
                    timeout=timeout,
                )
            except Exception as e:
                last_error = e
                last_error_cat = classify_llm_error(e)
                self.mark_model_status(model_name, False)
                if last_error_cat == "auth_error":
                    break
                continue

        if attempted == 0:
            raise LLMException(
                "All candidate Gemini models are currently suppressed due to open circuit breakers."
            )
        safe_err = redact_sensitive_text(f"{last_error_cat}: {last_error}") if last_error else last_error_cat
        raise LLMException(
            f"All candidate Gemini models failed. Last error ({safe_err})"
        ) from last_error

    async def stream_generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        timeout: float = LLM_DEFAULT_TIMEOUT_SECONDS,
        chunk_idle_timeout: float = LLM_DEFAULT_CHUNK_IDLE_TIMEOUT_SECONDS,
        preferred_model: Optional[str] = None,
    ) -> AsyncIterator[LLMStreamEventUnion]:
        """
        Stream text tokens from Gemini candidate models.
        Retries fallback candidate models only when failures happen BEFORE any token is emitted.
        Mid-stream failures emit LLMStreamError cleanly without replaying duplicate text.
        """
        config = self._build_generate_config(
            system_instruction=system_instruction,
            temperature=temperature,
            json_schema=None,
        )
        use_async = self._has_configured_async_stream()
        last_error: Optional[Exception] = None
        last_error_code = "LLM_STREAM_ERROR"
        candidate_order = self._resolve_candidate_order(preferred_model)
        last_model = candidate_order[0] if candidate_order else self.primary_model

        for model_name in candidate_order:
            if self._is_model_suppressed(model_name):
                continue

            last_model = model_name
            t0 = time.perf_counter()
            deadline = (t0 + timeout) if (timeout is not None and timeout > 0) else None
            accumulated_parts: List[str] = []
            accumulated_chars = 0
            seq_idx = 0
            first_token_ms: Optional[float] = None
            usage = TokenUsage(
                usage_available=False,
                prompt_tokens_available=False,
                candidate_tokens_available=False,
                total_tokens_available=False,
            )
            emitted_any_delta = False

            chunk_iter = (
                self._iter_async_model_chunks(model_name, prompt, config, deadline, chunk_idle_timeout)
                if use_async
                else self._iter_sync_model_chunks(model_name, prompt, config, deadline, chunk_idle_timeout)
            )
            try:
                async for chunk in chunk_iter:
                    chunk_usage = self._extract_usage(chunk)
                    if chunk_usage is not None:
                        usage = chunk_usage

                    delta = getattr(chunk, "text", None)
                    if isinstance(delta, str) and len(delta) > 0:
                        if first_token_ms is None:
                            first_token_ms = (time.perf_counter() - t0) * 1000.0
                        emitted_any_delta = True
                        accumulated_parts.append(delta)
                        accumulated_chars += len(delta)
                        yield LLMTokenDelta(
                            model=model_name,
                            sequence_index=seq_idx,
                            delta_text=delta,
                            accumulated_chars=accumulated_chars,
                        )
                        seq_idx += 1

                self.mark_model_status(model_name, True)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                yield LLMStreamCompleted(
                    model=model_name,
                    sequence_index=seq_idx,
                    full_text="".join(accumulated_parts),
                    usage=usage,
                    first_token_ms=round(first_token_ms, 2) if first_token_ms is not None else None,
                    latency_ms=latency_ms,
                )
                return

            except asyncio.CancelledError:
                raise
            except _StreamStepTimeout as exc:
                self.mark_model_status(model_name, False)
                last_error = exc
                last_error_code = exc.error_code
                if emitted_any_delta:
                    yield LLMStreamError(
                        model=model_name,
                        sequence_index=seq_idx,
                        error_code=exc.error_code,
                        message=str(exc),
                        is_transient=True,
                        partial_text_len=accumulated_chars,
                        usage=usage if usage.usage_available else None,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                    return
                continue
            except Exception as exc:
                self.mark_model_status(model_name, False)
                last_error = exc
                last_error_code = "LLM_STREAM_ERROR"
                if emitted_any_delta:
                    yield LLMStreamError(
                        model=model_name,
                        sequence_index=seq_idx,
                        error_code="LLM_STREAM_ERROR",
                        message=str(exc),
                        is_transient=True,
                        partial_text_len=accumulated_chars,
                        usage=usage if usage.usage_available else None,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                    return
                continue
            finally:
                if hasattr(chunk_iter, "aclose"):
                    try:
                        await chunk_iter.aclose()
                    except Exception:
                        pass

        safe_stream_err = redact_sensitive_text(str(last_error)) if last_error else None
        msg = (
            f"All candidate Gemini models failed during streaming. Last error: {safe_stream_err}"
            if safe_stream_err
            else "All candidate Gemini models are currently suppressed or unavailable."
        )
        yield LLMStreamError(
            model=last_model,
            sequence_index=0,
            error_code=last_error_code,
            message=msg,
            is_transient=classify_llm_error(last_error) != "auth_error" if last_error else True,
            partial_text_len=0,
        )


class _StreamStepTimeout(Exception):
    """Internal helper distinguishing overall stream timeouts from chunk idle timeouts."""
    def __init__(self, error_code: str, message: str):
        super().__init__(message)
        self.error_code = error_code


class MockStreamingLLMAdapter(LLMService):
    """
    Deterministic offline LLM adapter implementing both batch `generate()` and
    incremental `stream_generate()` for zero-network Phase 6.4E testing.
    """

    DEFAULT_CHUNKS = [
        "Newton's second law ",
        "states that Force equals mass times acceleration: ",
        "$F = m \\cdot a$. ",
        "Here, a larger net force produces greater acceleration.",
    ]

    def __init__(
        self,
        chunks: Optional[List[str]] = None,
        chunk_delay_seconds: float = 0.0,
        model_name: str = "mock-streaming-llm",
        lightweight_model: Optional[str] = None,
        candidate_models: Optional[List[str]] = None,
        fail_after_chunk: Optional[int] = None,
        error_code: str = "MOCK_STREAM_ERROR",
        error_message: str = "Simulated mock LLM stream failure.",
        is_transient: bool = True,
        json_response_factory: Optional[Callable[[Type[BaseModel]], BaseModel]] = None,
    ):
        self.chunks = list(chunks) if chunks is not None else list(self.DEFAULT_CHUNKS)
        self.chunk_delay_seconds = chunk_delay_seconds
        self.model_name = model_name
        self.primary_model = model_name
        base_candidates = list(candidate_models) if candidate_models else [model_name]
        if model_name not in base_candidates:
            base_candidates.insert(0, model_name)
        if lightweight_model and lightweight_model in base_candidates:
            self.lightweight_model: Optional[str] = lightweight_model
        else:
            self.lightweight_model = lightweight_model if (lightweight_model and candidate_models is None) else None
            if self.lightweight_model and self.lightweight_model not in base_candidates:
                base_candidates.append(self.lightweight_model)
        self.candidate_models = base_candidates
        self.fail_after_chunk = fail_after_chunk
        self.error_code = error_code
        self.error_message = error_message
        self.is_transient = is_transient
        self.json_response_factory = json_response_factory

        self.generate_calls: int = 0
        self.stream_calls: int = 0
        self.cancelled_count: int = 0
        self.closed_count: int = 0
        self.selected_models: List[str] = []

    @property
    def supports_streaming(self) -> bool:
        return True

    @property
    def supports_model_routing(self) -> bool:
        return True

    def _select_model(self, preferred_model: Optional[str]) -> str:
        if isinstance(preferred_model, str):
            chosen = preferred_model.strip()
            if chosen and chosen in self.candidate_models:
                return chosen
        return self.model_name

    async def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        json_schema: Optional[Type[BaseModel]] = None,
        timeout: float = LLM_DEFAULT_TIMEOUT_SECONDS,
        preferred_model: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        image_mime_type: Optional[str] = None,
    ) -> LLMResponse:
        """Deterministic batch fallback matching existing LLMService contract."""
        self.generate_calls += 1
        active_model = self._select_model(preferred_model)
        self.selected_models.append(active_model)
        t0 = time.perf_counter()
        if self.chunk_delay_seconds > 0:
            await asyncio.wait_for(
                asyncio.sleep(self.chunk_delay_seconds * max(1, len(self.chunks))),
                timeout=timeout,
            )

        full_text = "".join(self.chunks)
        parsed_obj = None
        if json_schema is not None:
            if self.json_response_factory is not None:
                parsed_obj = self.json_response_factory(json_schema)
                full_text = parsed_obj.model_dump_json()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return LLMResponse(
            content=full_text,
            model=active_model,
            usage=TokenUsage(
                prompt_tokens=max(1, len(prompt) // 4),
                candidate_tokens=max(1, len(full_text) // 4),
                total_tokens=max(2, (len(prompt) + len(full_text)) // 4),
            ),
            latency_ms=latency_ms,
            parsed_json=parsed_obj,
        )

    async def stream_generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.7,
        timeout: float = LLM_DEFAULT_TIMEOUT_SECONDS,
        chunk_idle_timeout: float = LLM_DEFAULT_CHUNK_IDLE_TIMEOUT_SECONDS,
        preferred_model: Optional[str] = None,
    ) -> AsyncIterator[LLMStreamEventUnion]:
        """Yield deterministic LLMTokenDelta chunks followed by completion or simulated error."""
        self.stream_calls += 1
        active_model = self._select_model(preferred_model)
        self.selected_models.append(active_model)
        t0 = time.perf_counter()
        deadline = (t0 + timeout) if (timeout is not None and timeout > 0) else None
        accumulated_parts: List[str] = []
        accumulated_chars = 0
        seq_idx = 0
        first_token_ms: Optional[float] = None

        try:
            if self.fail_after_chunk == 0:
                yield LLMStreamError(
                    model=active_model,
                    sequence_index=0,
                    error_code=self.error_code,
                    message=self.error_message,
                    is_transient=self.is_transient,
                    partial_text_len=0,
                )
                return

            for idx, piece in enumerate(self.chunks):
                if self.chunk_delay_seconds > 0:
                    step_timeout, timeout_code = GeminiAdapter._compute_step_timeout(
                        deadline, chunk_idle_timeout
                    )
                    try:
                        await asyncio.wait_for(
                            asyncio.sleep(self.chunk_delay_seconds),
                            timeout=step_timeout,
                        )
                    except asyncio.TimeoutError:
                        yield LLMStreamError(
                            model=active_model,
                            sequence_index=seq_idx,
                            error_code=timeout_code,
                            message=f"Mock stream timed out before chunk {idx}.",
                            is_transient=True,
                            partial_text_len=accumulated_chars,
                        )
                        return

                if piece:
                    if first_token_ms is None:
                        first_token_ms = (time.perf_counter() - t0) * 1000.0
                    accumulated_parts.append(piece)
                    accumulated_chars += len(piece)
                    yield LLMTokenDelta(
                        model=active_model,
                        sequence_index=seq_idx,
                        delta_text=piece,
                        accumulated_chars=accumulated_chars,
                    )
                    seq_idx += 1

                if self.fail_after_chunk is not None and (idx + 1) >= self.fail_after_chunk:
                    yield LLMStreamError(
                        model=active_model,
                        sequence_index=seq_idx,
                        error_code=self.error_code,
                        message=self.error_message,
                        is_transient=self.is_transient,
                        partial_text_len=accumulated_chars,
                    )
                    return

            full_text = "".join(accumulated_parts)
            prompt_tokens = max(1, len(prompt) // 4)
            cand_tokens = max(1, len(full_text) // 4)
            yield LLMStreamCompleted(
                model=active_model,
                sequence_index=seq_idx,
                full_text=full_text,
                usage=TokenUsage(
                    prompt_tokens=prompt_tokens,
                    candidate_tokens=cand_tokens,
                    total_tokens=prompt_tokens + cand_tokens,
                ),
                first_token_ms=round(first_token_ms, 2) if first_token_ms is not None else None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except _StreamStepTimeout as exc:
            yield LLMStreamError(
                model=active_model,
                sequence_index=seq_idx,
                error_code=exc.error_code,
                message=str(exc),
                is_transient=True,
                partial_text_len=accumulated_chars,
            )
            return
        except asyncio.CancelledError:
            self.cancelled_count += 1
            raise
        finally:
            self.closed_count += 1


def is_model_routing_enabled() -> bool:
    """Return True unless task-to-model routing is explicitly disabled via environment."""
    raw = (os.getenv("LLM_MODEL_ROUTING_ENABLED", "true") or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def resolve_task_model_preference(
    llm_service: Optional[object],
    task_role: str,
    *,
    complexity: str = "standard",
) -> Optional[str]:
    """
    Explicit, fail-closed task-to-model routing policy using only allowlisted candidates.

    - Complex teaching (`teaching_agent`), grading/misconception analysis (`evaluation_agent`),
      and high-complexity remediation/challenging quizzes keep the stronger primary model (`None`).
    - Lightweight tasks (`student_mentor`, `study_planner`, standard `quiz_agent`) use the
      adapter's allowlisted `lightweight_model` ONLY if configured in `candidate_models`.
    """
    if llm_service is None or getattr(llm_service, "supports_model_routing", False) is not True:
        return None
    if not is_model_routing_enabled():
        return None

    lightweight_roles = {"student_mentor", "study_planner", "quiz_agent"}
    if task_role not in lightweight_roles or complexity == "high":
        return None

    light_model = getattr(llm_service, "lightweight_model", None)
    candidates = getattr(llm_service, "candidate_models", None)
    if (
        isinstance(light_model, str)
        and light_model.strip()
        and isinstance(candidates, (list, tuple))
        and light_model.strip() in candidates
    ):
        return light_model.strip()
    return None


async def invoke_llm_generate(
    llm_service: Any,
    *,
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.7,
    json_schema: Optional[Type[BaseModel]] = None,
    timeout: Optional[float] = None,
    preferred_model: Optional[str] = None,
    image_bytes: Optional[bytes] = None,
    image_mime_type: Optional[str] = None,
) -> LLMResponse:
    """
    Invoke `llm_service.generate` passing `preferred_model` and multimodal image payload
    only when supported and selected, preserving backward compatibility with mocks.
    """
    kwargs: Dict[str, Any] = {
        "prompt": prompt,
        "system_instruction": system_instruction,
        "temperature": temperature,
    }
    if json_schema is not None:
        kwargs["json_schema"] = json_schema
    if timeout is not None:
        kwargs["timeout"] = timeout
    if preferred_model and getattr(llm_service, "supports_model_routing", False) is True:
        kwargs["preferred_model"] = preferred_model
    if (
        image_bytes
        and image_mime_type
        and getattr(llm_service, "supports_multimodal", False) is True
    ):
        kwargs["image_bytes"] = image_bytes
        kwargs["image_mime_type"] = image_mime_type
    return await llm_service.generate(**kwargs)


_LLM_REGISTRY: Dict[str, Type[LLMService]] = {
    "gemini": GeminiAdapter,
    "mock": MockStreamingLLMAdapter,
    "mock_stream": MockStreamingLLMAdapter,
}


def get_supported_llm_providers() -> List[str]:
    """Return sorted list of registered LLM provider identifiers."""
    return sorted(list(_LLM_REGISTRY.keys()))


def get_llm_adapter(
    provider_name: Optional[str] = None,
    api_key: Optional[str] = None,
    **kwargs: Any,
) -> LLMService:
    """
    Instantiate and return a configured LLM adapter.
    Rejects mock LLM providers when ENVIRONMENT is staging/production.
    """
    raw_provider = provider_name or os.getenv("LLM_PROVIDER", "gemini")
    norm_provider = (raw_provider or "gemini").strip().lower()

    if norm_provider not in _LLM_REGISTRY:
        raise ValueError(
            f"Unsupported LLM provider: '{raw_provider}'. Supported: {get_supported_llm_providers()}"
        )

    adapter_cls = _LLM_REGISTRY[norm_provider]
    if is_strict_environment() and (
        is_mock_provider_name(norm_provider) or adapter_cls.__name__.startswith("Mock")
    ):
        env_name = get_environment()
        raise ConfigurationError(
            f"SECURITY VIOLATION: Mock LLM provider '{norm_provider}' cannot be selected in '{env_name}' environment."
        )

    sig = inspect.signature(adapter_cls.__init__)
    params = sig.parameters
    call_kwargs = dict(kwargs)
    if "api_key" in params and (api_key is not None or "api_key" in params):
        call_kwargs["api_key"] = api_key
    filtered_kwargs = {k: v for k, v in call_kwargs.items() if k in params}
    return adapter_cls(**filtered_kwargs)
