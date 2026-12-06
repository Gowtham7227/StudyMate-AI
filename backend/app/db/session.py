import logging
import os
import sqlite3
import threading
from collections.abc import AsyncGenerator
from typing import Any, Callable, Dict, Optional
from sqlalchemy import event
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from backend.app.config import (
    ConfigurationError,
    get_environment,
    is_sqlite_allowed_in_strict_env,
    is_strict_environment,
)

logger = logging.getLogger("uvicorn.error")

DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "tutor_app.db",
)
DEFAULT_SQLITE_URL = f"sqlite+aiosqlite:///{DEFAULT_DB_PATH}"


def get_database_backend(database_url: str) -> str:
    """Return normalized SQLAlchemy dialect backend name ('sqlite', 'postgresql', etc.)."""
    try:
        parsed = make_url(database_url.strip())
    except (ArgumentError, ValueError) as exc:
        raise ConfigurationError("Invalid DATABASE_URL format.") from exc
    return (parsed.get_backend_name() or "").strip().lower()


def is_sqlite_url(database_url: str) -> bool:
    return get_database_backend(database_url) == "sqlite"


def is_postgresql_url(database_url: str) -> bool:
    return get_database_backend(database_url) in ("postgresql", "postgres")


def redact_database_url(database_url: str) -> str:
    """Render database URL cleanly with credentials masked."""
    try:
        return make_url(database_url.strip()).render_as_string(hide_password=True)
    except Exception:
        return "<invalid-database-url>"


def normalize_database_url(raw_url: str, *, is_async: bool = True) -> str:
    """
    Normalize SQLite and PostgreSQL URLs to explicit sync/async SQLAlchemy drivers.
    Never silently converts a PostgreSQL URL to SQLite.
    """
    cleaned = (raw_url or "").strip()
    if not cleaned:
        raise ConfigurationError("Startup configuration error: DATABASE_URL cannot be empty.")

    # Support postgres:// shorthand while upgrading un-suffixed drivers appropriately
    if cleaned.startswith("postgres://"):
        cleaned = "postgresql://" + cleaned[len("postgres://"):]

    try:
        parsed = make_url(cleaned)
    except (ArgumentError, ValueError) as exc:
        raise ConfigurationError("Invalid DATABASE_URL syntax.") from exc

    drivername = parsed.drivername.lower()
    if drivername in ("postgresql", "postgresql+asyncpg", "postgresql+psycopg", "postgresql+psycopg2"):
        if is_async and drivername == "postgresql":
            parsed = parsed.set(drivername="postgresql+asyncpg")
        elif not is_async and drivername == "postgresql+asyncpg":
            parsed = parsed.set(drivername="postgresql")
    elif drivername in ("sqlite", "sqlite+aiosqlite"):
        if is_async and drivername == "sqlite":
            parsed = parsed.set(drivername="sqlite+aiosqlite")
        elif not is_async and drivername == "sqlite+aiosqlite":
            parsed = parsed.set(drivername="sqlite")
    else:
        backend = parsed.get_backend_name()
        if backend not in ("sqlite", "postgresql"):
            raise ConfigurationError(
                f"Unsupported database dialect '{backend}' in DATABASE_URL. Expected sqlite or postgresql."
            )

    return parsed.render_as_string(hide_password=False)


def resolve_database_url(
    raw_url: Optional[str] = None,
    *,
    strict: Optional[bool] = None,
    is_async: bool = True,
    allow_sqlite_override: Optional[bool] = None,
) -> str:
    """
    Resolve effective DATABASE_URL from explicit override or environment.
    In staging/production (`strict=True`), DATABASE_URL must be explicitly configured
    and never defaults or falls back to SQLite. SQLite URLs are also rejected in
    strict environments unless ALLOW_SQLITE_IN_STRICT_ENV is explicitly enabled.
    """
    use_strict = is_strict_environment() if strict is None else bool(strict)
    candidate = os.getenv("DATABASE_URL") if raw_url is None else raw_url

    if not candidate or not candidate.strip():
        if use_strict:
            raise ConfigurationError(
                "Startup configuration error: Missing required DATABASE_URL for production/staging environment."
            )
        return normalize_database_url(DEFAULT_SQLITE_URL, is_async=is_async)

    normalized = normalize_database_url(candidate, is_async=is_async)
    if use_strict and is_sqlite_url(normalized) and not is_sqlite_allowed_in_strict_env(allow_sqlite_override):
        raise ConfigurationError(
            f"Startup configuration error: SQLite DATABASE_URL is disallowed in '{get_environment()}' "
            "environment. Configure PostgreSQL (postgresql+asyncpg://...) or set "
            "ALLOW_SQLITE_IN_STRICT_ENV=true solely for single-node evaluation."
        )
    return normalized


def get_pool_settings_from_env() -> Dict[str, Any]:
    """Read and validate PostgreSQL connection pool configuration."""
    def _parse_int(name: str, default: int, minimum: int) -> int:
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            return default
        try:
            val = int(raw.strip())
        except ValueError as exc:
            raise ConfigurationError(f"Invalid {name}: must be an integer.") from exc
        if val < minimum:
            raise ConfigurationError(f"Invalid {name}: must be >= {minimum}.")
        return val

    def _parse_float(name: str, default: float, minimum: float) -> float:
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            return default
        try:
            val = float(raw.strip())
        except ValueError as exc:
            raise ConfigurationError(f"Invalid {name}: must be numeric.") from exc
        if val < minimum:
            raise ConfigurationError(f"Invalid {name}: must be >= {minimum}.")
        return val

    return {
        "pool_size": _parse_int("DB_POOL_SIZE", 10, 1),
        "max_overflow": _parse_int("DB_MAX_OVERFLOW", 20, 0),
        "pool_timeout": _parse_float("DB_POOL_TIMEOUT_SECONDS", 30.0, 0.1),
        "pool_recycle": _parse_int("DB_POOL_RECYCLE_SECONDS", 1800, -1),
    }


def build_engine_kwargs(database_url: str) -> Dict[str, Any]:
    """
    Build dialect-appropriate SQLAlchemy async engine kwargs.
    - SQLite: applies check_same_thread=False only for SQLite; preserves StaticPool/NullPool compatibility.
    - PostgreSQL: applies QueuePool sizing, pool_pre_ping=True, and pool_recycle without SQLite args.
    """
    normalized = normalize_database_url(database_url, is_async=True)
    if is_sqlite_url(normalized):
        return {
            "echo": False,
            "pool_pre_ping": True,
            "connect_args": {"check_same_thread": False},
        }

    if is_postgresql_url(normalized):
        pool_cfg = get_pool_settings_from_env()
        return {
            "echo": False,
            "pool_pre_ping": True,
            "pool_size": pool_cfg["pool_size"],
            "max_overflow": pool_cfg["max_overflow"],
            "pool_timeout": pool_cfg["pool_timeout"],
            "pool_recycle": pool_cfg["pool_recycle"],
        }

    raise ConfigurationError("Unsupported DATABASE_URL dialect.")


# Listen to connect event on Engine to enforce SQLite foreign keys across SQLite connections
@event.listens_for(Engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def create_configured_async_engine(
    database_url: Optional[str] = None,
    *,
    strict: Optional[bool] = None,
    engine_factory: Callable[..., AsyncEngine] = create_async_engine,
) -> AsyncEngine:
    """Create a dialect-configured async engine without applying SQLite args to PostgreSQL."""
    resolved_url = resolve_database_url(database_url, strict=strict, is_async=True)
    kwargs = build_engine_kwargs(resolved_url)
    return engine_factory(resolved_url, **kwargs)


_engine_lock = threading.Lock()
_engine: Optional[AsyncEngine] = None
_engine_url: Optional[str] = None
_session_maker_instance: Optional[async_sessionmaker[AsyncSession]] = None


def has_initialized_engine() -> bool:
    """Return True only if an async database engine has already been constructed."""
    return _engine is not None


def _build_session_maker_for_engine(target_engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(
        target_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )


def get_engine(*, strict: Optional[bool] = None, force_reconfigure: bool = False) -> AsyncEngine:
    """
    Lazily initialize (or reconfigure on env change) the runtime AsyncEngine.
    Importing `backend.app.db.session` never constructs a SQLite engine prematurely
    before `load_environment()` / `AI_TUTOR_ENV_FILE` runs.
    """
    global _engine, _engine_url, _session_maker_instance

    resolved_url = resolve_database_url(strict=strict, is_async=True)
    with _engine_lock:
        if _engine is None or _engine_url != resolved_url or force_reconfigure:
            kwargs = build_engine_kwargs(resolved_url)
            new_engine = create_async_engine(resolved_url, **kwargs)
            _engine = new_engine
            _engine_url = resolved_url
            _session_maker_instance = _build_session_maker_for_engine(new_engine)
        return _engine


def get_session_maker(*, strict: Optional[bool] = None) -> async_sessionmaker[AsyncSession]:
    """Return the runtime async_sessionmaker initialized for the active environment."""
    get_engine(strict=strict)
    assert _session_maker_instance is not None
    return _session_maker_instance


async def configure_database_from_env(*, strict: Optional[bool] = None) -> AsyncEngine:
    """
    Explicitly bind or rebind the runtime AsyncEngine from current environment variables
    after `load_environment()` / config validation completes.
    Disposes any prior engine cleanly if its resolved DATABASE_URL changed.
    """
    global _engine, _engine_url, _session_maker_instance

    resolved_url = resolve_database_url(strict=strict, is_async=True)
    old_engine: Optional[AsyncEngine] = None
    with _engine_lock:
        if _engine is None or _engine_url != resolved_url:
            old_engine = _engine
            kwargs = build_engine_kwargs(resolved_url)
            _engine = create_async_engine(resolved_url, **kwargs)
            _engine_url = resolved_url
            _session_maker_instance = _build_session_maker_for_engine(_engine)
        current_engine = _engine

    if old_engine is not None:
        await old_engine.dispose()
    return current_engine


async def reset_database_engine() -> None:
    """Dispose any initialized runtime engine and reset lazy binding state."""
    global _engine, _engine_url, _session_maker_instance

    old_engine: Optional[AsyncEngine] = None
    with _engine_lock:
        old_engine = _engine
        _engine = None
        _engine_url = None
        _session_maker_instance = None

    if old_engine is not None:
        await old_engine.dispose()


class _LazyAsyncEngine:
    """Backward-compatible proxy deferring engine creation until first runtime access."""

    _is_lazy_engine_proxy = True

    @property
    def real_engine(self) -> AsyncEngine:
        return get_engine()

    def __getattr__(self, item: str) -> Any:
        return getattr(get_engine(), item)

    def __repr__(self) -> str:
        if _engine is None:
            return "<LazyAsyncEngine uninitialized>"
        return repr(_engine)


class _LazyAsyncSessionMaker:
    """Backward-compatible proxy resolving the session maker lazily from loaded env."""

    def __call__(self, *args: Any, **kwargs: Any) -> AsyncSession:
        return get_session_maker()(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(get_session_maker(), item)


engine: Any = _LazyAsyncEngine()
async_session_maker: Any = _LazyAsyncSessionMaker()


def __getattr__(name: str) -> Any:
    if name == "DATABASE_URL":
        return resolve_database_url(is_async=True)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


async def get_async_session() -> AsyncGenerator[AsyncSession, None]:
    """Yield an AsyncSession with guaranteed rollback on unhandled errors and clean closure."""
    async with async_session_maker() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


def get_session_dialect_name(session: Any) -> str:
    """Return normalized SQLAlchemy dialect name ('postgresql', 'sqlite', etc.) for a session."""
    bind = getattr(session, "bind", None)
    if bind is None and hasattr(session, "get_bind"):
        try:
            bind = session.get_bind()
        except Exception:
            bind = None
    dialect = getattr(bind, "dialect", None)
    return (getattr(dialect, "name", None) or "sqlite").strip().lower()


def supports_row_locking(session: Any) -> bool:
    """Return True if the active SQLAlchemy dialect supports SELECT ... FOR UPDATE."""
    return get_session_dialect_name(session) in ("postgresql", "postgres", "mysql")
