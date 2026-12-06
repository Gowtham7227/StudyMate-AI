"""
Application Configuration and Environment Loader.
Supports explicit secure configuration paths via AI_TUTOR_ENV_FILE
without copying, printing, or exposing secrets.
"""

import ipaddress
import logging
import math
import os
import re
import secrets
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Set, Union
from urllib.parse import urlparse
from dotenv import load_dotenv

logger = logging.getLogger("uvicorn.error")

REQUIRED_CREDENTIALS: List[str] = ["GNANI_API_KEY", "GEMINI_API_KEY"]

STRICT_ENVIRONMENTS: Set[str] = {"production", "prod", "staging", "stage"}
VALID_ENVIRONMENTS: Set[str] = STRICT_ENVIRONMENTS | {
    "development",
    "dev",
    "local",
    "test",
    "testing",
}

DEFAULT_DEV_ALLOWED_ORIGINS: List[str] = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "chrome-extension://olhdgmjcaephnfphpjdgjanjfmghgnlf",
]

_KNOWN_INSECURE_SECRETS: Set[str] = {
    "insecure_dev_super_secret_key_change_in_production_32b",
    "insecure_dev_secret_key_32_bytes_len!",
    "changeme",
    "change-me",
    "change_in_production",
    "secret",
    "secret_key",
    "default",
    "default_secret",
    "development",
    "dev_secret",
    "test_secret",
    "password",
    "replace_me",
    "your_secret_key",
}

_INSECURE_SECRET_MARKERS = ("insecure", "changeme", "change-me", "replace_me", "placeholder")

_EPHEMERAL_DEV_SECRET: Optional[str] = None

_CREDENTIAL_LOG_PATTERN = re.compile(
    r"(bearer\s+[A-Za-z0-9._~+/=-]+|(?:api[_-]?key|token|secret|password|passwd|refresh_token|csrf_token|cookie)\s*[=:]\s*\S+)",
    re.IGNORECASE,
)
_JWT_LOG_PATTERN = re.compile(r"\beyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}(?:\.[A-Za-z0-9_-]*)?\b")
_API_KEY_PREFIX_PATTERN = re.compile(r"\bAIza[0-9A-Za-z_-]{10,}\b")
_URL_PASS_PATTERN = re.compile(r"://([^:/@\s]+):([^/@\s]+)@")

TrustedProxyNetwork = Union[ipaddress.IPv4Network, ipaddress.IPv6Network]

class ConfigurationError(RuntimeError):
    """Raised when application configuration or required credentials are missing or invalid."""
    pass


VALID_COOKIE_SAMESITE: Set[str] = {"lax", "strict", "none"}

_FALSY_VALUES: Set[str] = {"0", "false", "no", "off"}


def _is_truthy(raw: Optional[str]) -> bool:
    return (raw or "").strip().lower() in ("1", "true", "yes", "on")

def is_sqlite_allowed_in_strict_env(allow_override: Optional[bool] = None) -> bool:
    """
    Return True only when the explicit single-node SQLite evaluation override
    (`ALLOW_SQLITE_IN_STRICT_ENV`) is enabled. Disabled by default.
    """
    if allow_override is not None:
        return bool(allow_override)
    return _is_truthy(os.getenv("ALLOW_SQLITE_IN_STRICT_ENV"))


def get_cookie_samesite(raw_val: Optional[str] = None) -> str:
    """Validate and return runtime SameSite cookie policy ('lax', 'strict', or 'none')."""
    val = (raw_val if raw_val is not None else os.getenv("COOKIE_SAMESITE", "lax"))
    norm = (val or "lax").strip().lower()
    if norm not in VALID_COOKIE_SAMESITE:
        raise ConfigurationError(
            f"Invalid COOKIE_SAMESITE configuration: '{norm}'. Allowed values: {sorted(VALID_COOKIE_SAMESITE)}."
        )
    return norm


def get_cookie_secure(env: Optional[str] = None, raw_val: Optional[str] = None) -> bool:
    """
    Resolve runtime Secure cookie attribute dynamically.

    - All strict environments (`production`, `prod`, `staging`, `stage`): defaults to True
      and fails closed if COOKIE_SECURE is explicitly disabled (`false`/`0`/`no`/`off`).
    - Non-strict environments: defaults to False unless COOKIE_SECURE is truthy or
      COOKIE_SAMESITE='none' (modern browsers require Secure with SameSite=None).
    """
    strict = is_strict_environment(env)
    candidate = raw_val if raw_val is not None else os.getenv("COOKIE_SECURE")
    cleaned = (candidate or "").strip().lower()

    if strict:
        if cleaned in _FALSY_VALUES:
            raise ConfigurationError(
                f"SECURITY VIOLATION: COOKIE_SECURE cannot be disabled in strict environment ('{get_environment(env)}')."
            )
        return True

    if cleaned:
        if cleaned in _FALSY_VALUES:
            return get_cookie_samesite() == "none"
        if _is_truthy(cleaned):
            return True
        raise ConfigurationError(
            f"Invalid COOKIE_SECURE configuration: '{candidate}'. Expected a boolean value."
        )
    return get_cookie_samesite() == "none"


def get_environment(env: Optional[str] = None) -> str:
    """Return the normalized ENVIRONMENT name (defaulting to 'development')."""
    raw = env if env is not None else os.getenv("ENVIRONMENT", "development")
    return (raw or "development").strip().lower()


def validate_environment(env: Optional[str] = None) -> str:
    """Validate ENVIRONMENT against supported deployment modes."""
    norm = get_environment(env)
    if norm not in VALID_ENVIRONMENTS:
        raise ConfigurationError(
            f"Invalid ENVIRONMENT configuration: '{norm}'. "
            f"Allowed values: {sorted(VALID_ENVIRONMENTS)}."
        )
    return norm


def is_strict_environment(env: Optional[str] = None) -> bool:
    """Return True when running in staging or production modes."""
    return get_environment(env) in STRICT_ENVIRONMENTS


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    length = len(value)
    counts: Dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def validate_secret_key(secret: Optional[str] = None, env: Optional[str] = None) -> str:
    """
    Validate SECRET_KEY without ever exposing its value in logs or exceptions.

    - In staging/production: SECRET_KEY is mandatory, >= 32 chars, high entropy,
      and must not match known weak or default secrets.
    - In development/test: uses explicit SECRET_KEY when provided, or a single
      shared ephemeral CSPRNG key generated for the running process.
    """
    global _EPHEMERAL_DEV_SECRET

    candidate = secret if secret is not None else os.getenv("SECRET_KEY")
    strict = is_strict_environment(env)

    if candidate is None or not candidate.strip():
        if strict:
            raise ConfigurationError(
                "Startup configuration error: Missing required SECRET_KEY for production/staging environment."
            )
        if _EPHEMERAL_DEV_SECRET is None:
            _EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(48)
        return _EPHEMERAL_DEV_SECRET

    cleaned = candidate.strip()
    if strict:
        lowered = cleaned.lower()
        if lowered in _KNOWN_INSECURE_SECRETS or any(marker in lowered for marker in _INSECURE_SECRET_MARKERS):
            raise ConfigurationError(
                "Startup configuration error: SECRET_KEY uses a disallowed default or known insecure value."
            )
        if len(cleaned) < 32:
            raise ConfigurationError(
                "Startup configuration error: SECRET_KEY must be at least 32 characters in production/staging."
            )
        if len(set(cleaned)) < 10 or _shannon_entropy(cleaned) < 2.8:
            raise ConfigurationError(
                "Startup configuration error: SECRET_KEY does not meet minimum entropy requirements for production/staging."
            )

    return cleaned


def get_secret_key(env: Optional[str] = None) -> str:
    """Resolve and validate the shared application cryptographic secret key."""
    return validate_secret_key(secret=os.getenv("SECRET_KEY"), env=env)


def normalize_origin(url_str: str) -> str:
    """Normalize origin string to lowercase scheme://netloc without trailing slashes."""
    if not url_str:
        return ""
    stripped = url_str.strip()
    if stripped == "*":
        return "*"
    parsed = urlparse(stripped)
    if not parsed.scheme or not parsed.netloc:
        return stripped.rstrip("/").lower()
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def get_allowed_origins(
    raw_val: Optional[str] = None,
    env: Optional[str] = None,
    *,
    strict_fail_on_missing: bool = True,
) -> List[str]:
    """
    Parse and validate ALLOWED_ORIGINS dynamically.

    - Production/staging: never falls back to local dev defaults; rejects wildcard '*'.
      Raises ConfigurationError if missing when strict_fail_on_missing=True.
    - Development/test: falls back to DEFAULT_DEV_ALLOWED_ORIGINS if ALLOWED_ORIGINS is unset.
    """
    strict = is_strict_environment(env)
    env_raw = os.getenv("ALLOWED_ORIGINS") if raw_val is None else raw_val

    if env_raw is None or not env_raw.strip():
        if strict:
            if strict_fail_on_missing:
                raise ConfigurationError(
                    "Startup configuration error: Missing required ALLOWED_ORIGINS for production/staging environment."
                )
            return []
        return [normalize_origin(o) for o in DEFAULT_DEV_ALLOWED_ORIGINS]

    origins: List[str] = []
    for item in env_raw.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        if "*" in cleaned:
            raise ConfigurationError(
                "SECURITY VIOLATION: Wildcard origins ('*') are strictly prohibited in ALLOWED_ORIGINS."
            )
        parsed = urlparse(cleaned)
        if not parsed.scheme or not parsed.netloc or (parsed.path not in ("", "/")) or parsed.query or parsed.fragment:
            raise ConfigurationError(
                f"Invalid origin entry in ALLOWED_ORIGINS: '{cleaned}'. Expected '<scheme>://<host>[:port]'."
            )
        norm = normalize_origin(cleaned)
        if norm not in origins:
            origins.append(norm)

    if strict and not origins and strict_fail_on_missing:
        raise ConfigurationError(
            "Startup configuration error: ALLOWED_ORIGINS cannot be empty in production/staging environment."
        )
    return origins


def validate_database_url(
    db_url: Optional[str] = None,
    env: Optional[str] = None,
    *,
    allow_sqlite_override: Optional[bool] = None,
) -> Optional[str]:
    """
    Ensure DATABASE_URL is explicitly configured and uses a supported dialect without silent fallback.
    Rejects SQLite URLs in production/staging by default unless ALLOW_SQLITE_IN_STRICT_ENV is explicitly enabled.
    """
    strict = is_strict_environment(env)
    raw = os.getenv("DATABASE_URL") if db_url is None else db_url
    cleaned = (raw or "").strip()

    if strict and not cleaned:
        raise ConfigurationError(
            "Startup configuration error: Missing required DATABASE_URL for production/staging environment."
        )
    if not cleaned:
        return None

    from backend.app.db.session import get_pool_settings_from_env, is_sqlite_url, normalize_database_url
    normalized = normalize_database_url(cleaned, is_async=True)

    if strict and is_sqlite_url(normalized):
        if not is_sqlite_allowed_in_strict_env(allow_sqlite_override):
            raise ConfigurationError(
                f"Startup configuration error: SQLite DATABASE_URL is disallowed in '{get_environment(env)}' "
                "environment. Configure PostgreSQL (postgresql+asyncpg://...) or set "
                "ALLOW_SQLITE_IN_STRICT_ENV=true solely for single-node evaluation."
            )
        logger.warning(
            "ALLOW_SQLITE_IN_STRICT_ENV=true active in '%s': SQLite is unsuitable for multi-worker or multi-instance production deployments.",
            get_environment(env),
        )

    # Validate pool sizing env vars whenever specified or when PostgreSQL is targeted
    get_pool_settings_from_env()
    return normalized


def get_selected_providers() -> Dict[str, str]:
    """Return normalized provider names currently selected in environment configuration."""
    return {
        "llm": (os.getenv("LLM_PROVIDER", "gemini") or "gemini").strip().lower(),
        "stt": (os.getenv("STT_PROVIDER", "gnani") or "gnani").strip().lower(),
        "tts": (os.getenv("TTS_PROVIDER", "gnani") or "gnani").strip().lower(),
    }


def is_mock_provider_name(provider_name: str) -> bool:
    norm = (provider_name or "").strip().lower()
    return norm == "mock" or norm == "mock_stream" or norm.startswith("mock_")


def validate_ai_providers(env: Optional[str] = None) -> List[str]:
    """
    Enforce mock-provider prohibition in staging/production and determine
    required credential keys only for providers actually selected for use.
    """
    norm_env = get_environment(env)
    strict = norm_env in STRICT_ENVIRONMENTS

    if _is_truthy(os.getenv("MOCK_AI_SERVICES")) and strict:
        raise ConfigurationError(
            f"SECURITY VIOLATION: MOCK_AI_SERVICES=1 cannot be enabled in production environment ('{norm_env}'). Startup aborted."
        )

    providers = get_selected_providers()
    if strict:
        for role, provider_name in providers.items():
            if is_mock_provider_name(provider_name):
                raise ConfigurationError(
                    f"SECURITY VIOLATION: Mock {role.upper()} provider ('{provider_name}') is strictly prohibited in '{norm_env}' environment."
                )

    required_keys: List[str] = []
    if providers["llm"] == "gemini":
        required_keys.append("GEMINI_API_KEY")
    if providers["stt"] == "gnani" or providers["tts"] == "gnani":
        required_keys.append("GNANI_API_KEY")
    return required_keys


def make_correlation_id() -> str:
    """Generate a short opaque correlation ID for sanitized error diagnostics."""
    return uuid.uuid4().hex[:10]


def sanitize_error_for_log(exc: BaseException) -> str:
    """Scrub bearer tokens, JWTs, API keys, URL passwords, secret assignments, and excessive length from logs."""
    raw = str(exc) or type(exc).__name__
    scrubbed = _CREDENTIAL_LOG_PATTERN.sub("[REDACTED]", raw)
    scrubbed = _JWT_LOG_PATTERN.sub("[REDACTED_JWT]", scrubbed)
    scrubbed = _API_KEY_PREFIX_PATTERN.sub("[REDACTED_API_KEY]", scrubbed)
    scrubbed = _URL_PASS_PATTERN.sub("://[REDACTED]@", scrubbed)
    if len(scrubbed) > 300:
        scrubbed = scrubbed[:300] + "..."
    return f"{type(exc).__name__}: {scrubbed}"


def format_client_error(public_message: str, correlation_id: str) -> str:
    """Format a safe client-facing error message with an opaque reference ID."""
    return f"{public_message} (ref: {correlation_id})"

DEFAULT_MAX_TTS_PARALLEL_CONCURRENCY: int = 3
MIN_TTS_PARALLEL_CONCURRENCY: int = 1
MAX_TTS_PARALLEL_CONCURRENCY_LIMIT: int = 3

def get_max_tts_concurrency(raw_val: Optional[str] = None) -> int:
    """
    Validate and return the maximum parallel concurrency for TTS synthesis.

    Rules:
    - Default: 3 when unset or None.
    - Valid range: 1 to 3 inclusive.
    - Rejects empty strings, non-integers, zero, negative numbers, and values > 3
      with ConfigurationError.
    - Guarantees a valid integer for asyncio.Semaphore to prevent request deadlocks.
    """
    val_str = raw_val if raw_val is not None else os.getenv("MAX_TTS_PARALLEL_CONCURRENCY")
    if val_str is None:
        return DEFAULT_MAX_TTS_PARALLEL_CONCURRENCY

    cleaned = val_str.strip()
    if not cleaned:
        raise ConfigurationError(
            "Invalid MAX_TTS_PARALLEL_CONCURRENCY: value cannot be empty. Must be an integer between 1 and 3."
        )

    try:
        val = int(cleaned)
    except ValueError as e:
        raise ConfigurationError(
            f"Invalid MAX_TTS_PARALLEL_CONCURRENCY: '{cleaned}' is not a valid integer. Must be an integer between 1 and 3."
        ) from e

    if val < MIN_TTS_PARALLEL_CONCURRENCY or val > MAX_TTS_PARALLEL_CONCURRENCY_LIMIT:
        raise ConfigurationError(
            f"Invalid MAX_TTS_PARALLEL_CONCURRENCY: value {val} is outside allowed range (1-3)."
        )

    return val

def get_trusted_proxy_networks(raw_val: Optional[str] = None) -> List[TrustedProxyNetwork]:
    """
    Parse a comma-separated list of IP addresses or CIDR ranges into a list of IPv4Network or IPv6Network objects.
    Rejects universal catch-all networks (0.0.0.0/0, ::/0) with ConfigurationError.
    Raises ConfigurationError if an entry is not a valid IP or CIDR network.
    Default is empty list if raw_val is None or empty.
    """
    val = raw_val if raw_val is not None else os.getenv("TRUSTED_PROXY_IPS", "")
    if not val or not val.strip():
        return []

    networks: List[TrustedProxyNetwork] = []
    for item in val.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        try:
            net = ipaddress.ip_network(cleaned, strict=False)
        except ValueError as e:
            raise ConfigurationError(
                f"Invalid IP address or CIDR range in TRUSTED_PROXY_IPS configuration: '{cleaned}'"
            ) from e

        if net.prefixlen == 0:
            raise ConfigurationError(
                f"SECURITY VIOLATION: Universal catch-all network '{cleaned}' is strictly prohibited in TRUSTED_PROXY_IPS."
            )
        networks.append(net)

    return networks

def load_environment(env_file_path: Optional[str] = None) -> Optional[str]:
    """
    Load environment configuration from an explicit file path or AI_TUTOR_ENV_FILE.

    - Preserves already-exported environment variables (override=False).
    - Raises ConfigurationError if an explicit file is specified but does not exist.
    - Falls back to ambient environment / local .env (if present) without overriding existing variables.
    - Never prints secret values or exposes paths in client-facing responses.

    Returns the string path of the loaded file, or None if ambient environment was used.
    """
    target = env_file_path or os.getenv("AI_TUTOR_ENV_FILE")
    if target:
        target_path = Path(target).resolve()
        if not target_path.is_file():
            raise ConfigurationError(
                f"Configured environment file not found at specified path: '{target}'"
            )
        # Load file with override=False to strictly preserve pre-existing environment variables
        load_dotenv(dotenv_path=target_path, override=False)
        return str(target_path)
    else:
        # Load local .env if present in CWD, preserving pre-existing variables
        load_dotenv(override=False)
        return None

def validate_config(
    required_keys: Optional[List[str]] = None,
    raise_error: bool = False,
    env: Optional[str] = None,
) -> List[str]:
    """
    Validate environment, security keys, allowed origins, database config,
    AI provider selections, and credentials for selected providers.

    - Returns a list of missing credential key names (sanitized).
    - If raise_error is True and any configuration check fails or credentials are
      missing, raises ConfigurationError naming the key (never its secret value).
    """
    strict = is_strict_environment(env)

    # 1. Validate ENVIRONMENT, SECRET_KEY, ALLOWED_ORIGINS, and DATABASE_URL
    for validator_name, fn in (
        ("ENVIRONMENT", lambda: validate_environment(env)),
        ("SECRET_KEY", lambda: validate_secret_key(env=env)),
        ("ALLOWED_ORIGINS", lambda: get_allowed_origins(env=env, strict_fail_on_missing=strict)),
        ("DATABASE_URL", lambda: validate_database_url(env=env)),
        ("TRUSTED_PROXY_IPS", get_trusted_proxy_networks),
        ("COOKIE_POLICY", lambda: (get_cookie_samesite(), get_cookie_secure(env=env))),
    ):
        try:
            fn()
        except ConfigurationError as e:
            if raise_error:
                raise
            logger.error("Configuration error in %s: %s", validator_name, str(e))

    # 2. Validate Audio Cleanup Scheduler configuration if set
    try:
        from backend.app.services.audio_cleanup_scheduler import get_scheduler_config
        get_scheduler_config()
    except ConfigurationError as e:
        if raise_error:
            raise
        logger.error("Configuration error in Audio Cleanup Scheduler: %s", str(e))

    # 3. Validate TTS Concurrency configuration if set
    try:
        get_max_tts_concurrency()
    except ConfigurationError as e:
        if raise_error:
            raise
        logger.error("Configuration error in MAX_TTS_PARALLEL_CONCURRENCY: %s", str(e))

    # 3b. Validate Voice Coordinator configuration if explicitly set
    try:
        from backend.app.services.voice_coordinator import get_voice_session_coordinator
        get_voice_session_coordinator(strict=strict)
    except ConfigurationError as e:
        if raise_error:
            raise
        logger.error("Configuration error in VOICE_COORDINATOR_MODE: %s", str(e))

    # 3c. Validate Audio/Media Storage configuration
    try:
        from backend.app.services.audio_storage import validate_audio_storage_config
        validate_audio_storage_config(strict=strict)
    except ConfigurationError as e:
        if raise_error:
            raise
        logger.error("Configuration error in AUDIO_STORAGE_PROVIDER: %s", str(e))

    # 3d. Validate Background Job Coordinator configuration
    try:
        from backend.app.services.job_coordinator import validate_job_coordinator_config
        validate_job_coordinator_config(strict=strict)
    except ConfigurationError as e:
        if raise_error:
            raise
        logger.error("Configuration error in JOB_COORDINATOR_MODE: %s", str(e))

    # 3e. Validate Observability, Provider Health & Telemetry configuration
    try:
        from backend.app.services.observability import validate_observability_config
        validate_observability_config(strict=strict)
    except ConfigurationError as e:
        if raise_error:
            raise
        logger.error("Configuration error in observability config: %s", str(e))

    # 4. Validate AI provider selections (blocks mock providers in staging/production)
    selected_required: List[str] = list(REQUIRED_CREDENTIALS)
    try:
        selected_required = validate_ai_providers(env=env)
    except ConfigurationError as e:
        if raise_error:
            raise
        logger.error("Configuration error in AI providers: %s", str(e))

    # 5. Check credentials for selected providers (or explicit required_keys override)
    if required_keys is not None:
        keys_to_check = required_keys
    elif _is_truthy(os.getenv("MOCK_AI_SERVICES")) and not strict:
        keys_to_check = []
    else:
        keys_to_check = selected_required

    missing = [key for key in keys_to_check if not (os.getenv(key) or "").strip()]

    if missing and raise_error:
        missing_names = ", ".join(missing)
        raise ConfigurationError(
            f"Startup configuration error: Missing required credentials [{missing_names}]. "
            "Please export them in your environment or set AI_TUTOR_ENV_FILE to point to your secure configuration file."
        )
    return missing
