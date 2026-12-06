"""
Voice Service Factory and Provider Registry.
Provides provider-independent instantiation and registration for Speech-to-Text (STT)
and Text-to-Speech (TTS) adapters, strictly enforcing configuration validation,
fail-closed error semantics, and secret protection.
"""

import os
import logging
from typing import Dict, Type, Optional, List, Any

from backend.app.config import (
    ConfigurationError,
    get_environment,
    is_mock_provider_name,
    is_strict_environment,
    sanitize_error_for_log,
)
from backend.app.services.voice_contracts import BaseSTTAdapter, BaseTTSAdapter
from backend.app.services.stt_service import GnaniPrismaAdapter, MockStreamingSTTAdapter
from backend.app.services.tts_service import GnaniTimbreAdapter, MockStreamingTTSAdapter

logger = logging.getLogger("uvicorn.error")

# ============================================================================
# Provider Registries
# ============================================================================

_STT_REGISTRY: Dict[str, Type[BaseSTTAdapter]] = {}
_TTS_REGISTRY: Dict[str, Type[BaseTTSAdapter]] = {}


def register_stt_provider(name: str, adapter_cls: Type[BaseSTTAdapter]) -> None:
    """
    Register a speech-to-text adapter class under a provider identifier.
    Provider identifiers are case-insensitive.
    """
    if not issubclass(adapter_cls, BaseSTTAdapter):
        raise TypeError(f"Adapter class {adapter_cls.__name__} must inherit from BaseSTTAdapter")
    norm_name = name.strip().lower()
    _STT_REGISTRY[norm_name] = adapter_cls
    logger.debug("Registered STT provider: %s (%s)", norm_name, adapter_cls.__name__)


def register_tts_provider(name: str, adapter_cls: Type[BaseTTSAdapter]) -> None:
    """
    Register a text-to-speech adapter class under a provider identifier.
    Provider identifiers are case-insensitive.
    """
    if not issubclass(adapter_cls, BaseTTSAdapter):
        raise TypeError(f"Adapter class {adapter_cls.__name__} must inherit from BaseTTSAdapter")
    norm_name = name.strip().lower()
    _TTS_REGISTRY[norm_name] = adapter_cls
    logger.debug("Registered TTS provider: %s (%s)", norm_name, adapter_cls.__name__)


def get_supported_stt_providers() -> List[str]:
    """Return a sorted list of registered STT provider names."""
    return sorted(list(_STT_REGISTRY.keys()))


def get_supported_tts_providers() -> List[str]:
    """Return a sorted list of registered TTS provider names."""
    return sorted(list(_TTS_REGISTRY.keys()))


# Register default production adapters
register_stt_provider("gnani", GnaniPrismaAdapter)
register_tts_provider("gnani", GnaniTimbreAdapter)

# Register reference mock streaming adapters for local testing / development
register_stt_provider("mock_stream", MockStreamingSTTAdapter)
register_stt_provider("mock", MockStreamingSTTAdapter)
register_tts_provider("mock_stream", MockStreamingTTSAdapter)
register_tts_provider("mock", MockStreamingTTSAdapter)


# ============================================================================
# Factory Functions
# ============================================================================

def get_stt_adapter(
    provider_name: Optional[str] = None,
    api_key: Optional[str] = None,
    **kwargs: Any,
) -> BaseSTTAdapter:
    """
    Instantiate and return a configured STT adapter.

    If provider_name is omitted, resolves from the STT_PROVIDER environment variable,
    defaulting to 'gnani'.

    Raises:
        ValueError: If the requested provider is unknown/unsupported or required credentials are missing.
    """
    raw_provider = provider_name or os.getenv("STT_PROVIDER", "gnani")
    norm_provider = raw_provider.strip().lower()

    if norm_provider not in _STT_REGISTRY:
        supported = get_supported_stt_providers()
        raise ValueError(
            f"Unsupported STT provider: '{raw_provider}'. Supported: {supported}"
        )

    adapter_cls = _STT_REGISTRY[norm_provider]
    if is_strict_environment() and (
        is_mock_provider_name(norm_provider) or adapter_cls.__name__.startswith("Mock")
    ):
        env_name = get_environment()
        raise ConfigurationError(
            f"SECURITY VIOLATION: Mock STT provider '{norm_provider}' cannot be selected in '{env_name}' environment."
        )
    try:
        import inspect
        sig = inspect.signature(adapter_cls.__init__)
        params = sig.parameters
        has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

        call_kwargs = dict(kwargs)
        if "api_key" in params or has_var_keyword:
            if api_key is not None or "api_key" in params:
                call_kwargs["api_key"] = api_key
        if not has_var_keyword:
            call_kwargs = {k: v for k, v in call_kwargs.items() if k in params}

        return adapter_cls(**call_kwargs)
    except Exception as e:
        logger.error(
            "Failed to initialize STT adapter for provider '%s': %s",
            norm_provider,
            sanitize_error_for_log(e),
        )
        raise


def get_tts_adapter(
    provider_name: Optional[str] = None,
    api_key: Optional[str] = None,
    **kwargs: Any,
) -> BaseTTSAdapter:
    """
    Instantiate and return a configured TTS adapter.

    If provider_name is omitted, resolves from the TTS_PROVIDER environment variable,
    defaulting to 'gnani'.

    Raises:
        ValueError: If the requested provider is unknown/unsupported or required credentials are missing.
    """
    raw_provider = provider_name or os.getenv("TTS_PROVIDER", "gnani")
    norm_provider = raw_provider.strip().lower()

    if norm_provider not in _TTS_REGISTRY:
        supported = get_supported_tts_providers()
        raise ValueError(
            f"Unsupported TTS provider: '{raw_provider}'. Supported: {supported}"
        )

    adapter_cls = _TTS_REGISTRY[norm_provider]
    if is_strict_environment() and (
        is_mock_provider_name(norm_provider) or adapter_cls.__name__.startswith("Mock")
    ):
        env_name = get_environment()
        raise ConfigurationError(
            f"SECURITY VIOLATION: Mock TTS provider '{norm_provider}' cannot be selected in '{env_name}' environment."
        )
    try:
        import inspect
        sig = inspect.signature(adapter_cls.__init__)
        params = sig.parameters
        has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

        call_kwargs = dict(kwargs)
        if "api_key" in params or has_var_keyword:
            if api_key is not None or "api_key" in params:
                call_kwargs["api_key"] = api_key
        if not has_var_keyword:
            call_kwargs = {k: v for k, v in call_kwargs.items() if k in params}

        return adapter_cls(**call_kwargs)
    except Exception as e:
        logger.error(
            "Failed to initialize TTS adapter for provider '%s': %s",
            norm_provider,
            sanitize_error_for_log(e),
        )
        raise


# Backward-compatible factory aliases
create_stt_adapter = get_stt_adapter
create_tts_adapter = get_tts_adapter
