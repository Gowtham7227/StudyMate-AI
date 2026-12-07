"""
Phase 6.5D — Step 2: Reproducible Backend Packaging & Production Environment Hardening Tests.

Deterministic offline tests using isolated temporary directories and mocked/disposable SQLite DBs:
1. Strict database URL validation & SQLite rejection in production/staging by default.
2. Explicit single-node ALLOW_SQLITE_IN_STRICT_ENV override behavior.
3. Development/test SQLite compatibility preserved.
4. Environment loading (AI_TUTOR_ENV_FILE) & config validation execute before DB engine creation.
5. Runtime Secure & SameSite cookie behavior across production, prod, staging, stage, and dev.
6. Migration runner + get_db dependency injection compatibility with lazy session initialization.
7. Backend dependency manifest separation and direct runtime pin verification.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

from backend.app.api.security import get_db
from backend.app.config import (
    ConfigurationError,
    get_allowed_origins,
    get_cookie_samesite,
    get_cookie_secure,
    load_environment,
    validate_config,
    validate_database_url,
)
from backend.app.db.migrations.runner import run_migrations
from backend.app.db.session import (
    configure_database_from_env,
    get_engine,
    normalize_database_url,
    reset_database_engine,
    resolve_database_url,
)
from backend.app.main import app, lifespan


def _set_valid_strict_env(monkeypatch, *, env_name: str = "production") -> None:
    monkeypatch.setenv("ENVIRONMENT", env_name)
    monkeypatch.setenv("SECRET_KEY", "ProdVerificationSecret_9876543210_AbCdEfGh!")
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://tutor.example.com")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://user:pass@db.internal:5432/tutor_prod")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy_gemini_non_live_key")
    monkeypatch.setenv("GNANI_API_KEY", "dummy_gnani_non_live_key")
    monkeypatch.delenv("MOCK_AI_SERVICES", raising=False)
    monkeypatch.delenv("ALLOW_SQLITE_IN_STRICT_ENV", raising=False)
    monkeypatch.delenv("COOKIE_SECURE", raising=False)
    monkeypatch.delenv("COOKIE_SAMESITE", raising=False)


# ============================================================================
# 1. Strict Production/Staging Database Validation & SQLite Rejection
# ============================================================================


@pytest.mark.parametrize("strict_env_name", ["production", "prod", "staging", "stage"])
def test_sqlite_rejected_by_default_in_all_strict_environments(monkeypatch, tmp_path, strict_env_name):
    _set_valid_strict_env(monkeypatch, env_name=strict_env_name)
    sqlite_url = f"sqlite+aiosqlite:///{tmp_path / 'disallowed.db'}"
    monkeypatch.setenv("DATABASE_URL", sqlite_url)

    with pytest.raises(ConfigurationError, match="SQLite DATABASE_URL is disallowed"):
        validate_database_url()

    with pytest.raises(ConfigurationError, match="SQLite DATABASE_URL is disallowed"):
        resolve_database_url(strict=True)

    with pytest.raises(ConfigurationError, match="SQLite DATABASE_URL is disallowed"):
        validate_config(raise_error=True)


@pytest.mark.asyncio
async def test_lifespan_rejects_sqlite_in_production_before_creating_engine(monkeypatch, tmp_path):
    await reset_database_engine()
    _set_valid_strict_env(monkeypatch, env_name="production")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'should_never_create.db'}")

    with pytest.raises(ConfigurationError, match="SQLite DATABASE_URL is disallowed"):
        async with lifespan(app):
            pass

    assert not (tmp_path / "should_never_create.db").exists()


def test_explicit_single_node_sqlite_override_permits_sqlite_in_strict_env(monkeypatch, tmp_path):
    _set_valid_strict_env(monkeypatch, env_name="staging")
    sqlite_url = f"sqlite+aiosqlite:///{(tmp_path / 'eval_single_node.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", sqlite_url)
    monkeypatch.setenv("ALLOW_SQLITE_IN_STRICT_ENV", "true")

    expected = normalize_database_url(sqlite_url, is_async=True)
    resolved = validate_database_url()
    assert resolved == expected
    assert resolve_database_url(strict=True) == expected
    assert validate_config(raise_error=True) == []


@pytest.mark.parametrize("non_strict_env", ["development", "dev", "local", "test", "testing"])
def test_sqlite_remains_permitted_in_dev_and_test_environments(monkeypatch, tmp_path, non_strict_env):
    monkeypatch.setenv("ENVIRONMENT", non_strict_env)
    monkeypatch.delenv("ALLOW_SQLITE_IN_STRICT_ENV", raising=False)
    sqlite_url = f"sqlite+aiosqlite:///{(tmp_path / 'local_dev.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", sqlite_url)

    expected = normalize_database_url(sqlite_url, is_async=True)
    assert validate_database_url() == expected
    assert resolve_database_url() == expected


@pytest.mark.parametrize(
    "missing_key",
    ["SECRET_KEY", "ALLOWED_ORIGINS", "DATABASE_URL", "GEMINI_API_KEY", "GNANI_API_KEY"],
)
@pytest.mark.asyncio
async def test_missing_production_settings_fail_before_startup(monkeypatch, missing_key):
    await reset_database_engine()
    _set_valid_strict_env(monkeypatch, env_name="production")
    monkeypatch.delenv(missing_key, raising=False)
    with pytest.raises(ConfigurationError, match=missing_key):
        validate_config(raise_error=True)

    # Set empty value so load_environment(override=False) during lifespan does not backfill from CWD .env
    monkeypatch.setenv(missing_key, "")
    with pytest.raises(ConfigurationError, match=missing_key):
        async with lifespan(app):
            pass


# ============================================================================
# 2. Environment Loading Before Lazy Database Engine Initialization
# ============================================================================


def test_importing_session_does_not_eagerly_create_sqlite_engine():
    code = (
        "from backend.app.db import session; "
        "assert session.has_initialized_engine() is False; "
        "print('LAZY_INIT_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_INIT_OK" in res.stdout


_ENV_UNSET = object()


@contextlib.contextmanager
def _preserve_env_keys(*keys: str):
    """Snapshot exact presence/values of environment keys and restore them in finally."""
    saved = {key: os.environ.get(key, _ENV_UNSET) for key in keys}
    try:
        yield
    finally:
        for key, prev in saved.items():
            if prev is _ENV_UNSET:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


@pytest.mark.asyncio
async def test_ai_tutor_env_file_loads_before_database_engine_binding(monkeypatch, tmp_path):
    await reset_database_engine()
    env_db_path = tmp_path / "env_file_target.db"
    env_file = tmp_path / "custom_runtime.env"
    env_file.write_text(
        "\n".join(
            [
                "ENVIRONMENT=staging",
                "ALLOW_SQLITE_IN_STRICT_ENV=true",
                "SECRET_KEY=EnvFileLoadedStrongSecret_0123456789_XYZ!",
                "ALLOWED_ORIGINS=https://staging.example.com",
                f"DATABASE_URL=sqlite+aiosqlite:///{env_db_path.as_posix()}",
                "GEMINI_API_KEY=dummy_gemini_envfile",
                "GNANI_API_KEY=dummy_gnani_envfile",
            ]
        ),
        encoding="utf-8",
    )

    cleared_keys = (
        "ENVIRONMENT",
        "ALLOW_SQLITE_IN_STRICT_ENV",
        "SECRET_KEY",
        "ALLOWED_ORIGINS",
        "DATABASE_URL",
        "GEMINI_API_KEY",
        "GNANI_API_KEY",
    )
    with _preserve_env_keys(*cleared_keys, "AI_TUTOR_ENV_FILE"):
        for key in cleared_keys:
            os.environ.pop(key, None)
        os.environ["AI_TUTOR_ENV_FILE"] = str(env_file)

        loaded_path = load_environment()
        assert loaded_path is not None

        eng = await configure_database_from_env(strict=True)
        try:
            assert eng.url.render_as_string(hide_password=False).endswith("env_file_target.db")
            assert get_engine() is eng

            await run_migrations(target_engine=eng)
            gen = get_db()
            db = await anext(gen)
            try:
                assert str(db.bind.url).endswith("env_file_target.db")
            finally:
                await gen.aclose()
        finally:
            await reset_database_engine()


@pytest.mark.asyncio
async def test_staging_env_file_loading_does_not_leak_absent_allowed_origins(monkeypatch, tmp_path):
    """
    Regression test: loading staging ALLOWED_ORIGINS via AI_TUTOR_ENV_FILE must not
    leave ALLOWED_ORIGINS set in os.environ after the test finishes when it was originally absent.
    """
    tracked = (
        "ENVIRONMENT",
        "ALLOW_SQLITE_IN_STRICT_ENV",
        "SECRET_KEY",
        "ALLOWED_ORIGINS",
        "DATABASE_URL",
        "GEMINI_API_KEY",
        "GNANI_API_KEY",
        "AI_TUTOR_ENV_FILE",
    )
    with _preserve_env_keys(*tracked):
        os.environ.pop("ALLOWED_ORIGINS", None)
        os.environ["ENVIRONMENT"] = "development"
        inner_mp = pytest.MonkeyPatch()
        try:
            await test_ai_tutor_env_file_loads_before_database_engine_binding(inner_mp, tmp_path)
        finally:
            inner_mp.undo()

        assert "ALLOWED_ORIGINS" not in os.environ
        dev_origins = get_allowed_origins(env="development")
        assert "http://localhost:3000" in dev_origins
        assert "chrome-extension://olhdgmjcaephnfphpjdgjanjfmghgnlf" in dev_origins


# ============================================================================
# 3. Runtime Secure Cookie Configuration Across Environments
# ============================================================================


@pytest.mark.parametrize("strict_env_name", ["production", "prod", "staging", "stage"])
@pytest.mark.asyncio
async def test_cookies_carry_secure_flag_dynamically_in_all_strict_envs(
    monkeypatch, client, strict_env_name
):
    _set_valid_strict_env(monkeypatch, env_name=strict_env_name)
    assert get_cookie_secure() is True

    res = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": f"Cookie_{strict_env_name}",
            "education_level": "school",
            "grade_or_year": 8,
        },
        headers={"Origin": "https://tutor.example.com"},
    )
    assert res.status_code == 201
    set_cookie_headers = res.headers.get_list("set-cookie")
    assert len(set_cookie_headers) >= 2
    assert all("secure" in header.lower() for header in set_cookie_headers)


def test_cookie_policy_validation_across_envs(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.delenv("COOKIE_SECURE", raising=False)
    monkeypatch.delenv("COOKIE_SAMESITE", raising=False)
    assert get_cookie_secure() is False
    assert get_cookie_samesite() == "lax"

    monkeypatch.setenv("COOKIE_SAMESITE", "none")
    assert get_cookie_samesite() == "none"
    # SameSite=None requires Secure
    assert get_cookie_secure() is True

    monkeypatch.setenv("COOKIE_SAMESITE", "invalid_policy")
    with pytest.raises(ConfigurationError, match="COOKIE_SAMESITE"):
        get_cookie_samesite()

    monkeypatch.setenv("COOKIE_SAMESITE", "lax")
    monkeypatch.setenv("ENVIRONMENT", "staging")
    monkeypatch.setenv("COOKIE_SECURE", "false")
    with pytest.raises(ConfigurationError, match="COOKIE_SECURE"):
        get_cookie_secure()


# ============================================================================
# 4. Backend Dependency Manifest Integrity
# ============================================================================


def test_backend_dependency_manifests_present_and_cleanly_separated():
    root = Path(__file__).resolve().parents[2]
    req_core = (root / "backend" / "requirements.txt").read_text(encoding="utf-8")
    req_core_active = "\n".join(
        line.strip()
        for line in req_core.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    req_dev = (root / "backend" / "requirements-dev.txt").read_text(encoding="utf-8")
    req_prod = (root / "backend" / "requirements-prod.txt").read_text(encoding="utf-8")

    for pkg in ("fastapi==", "uvicorn==", "SQLAlchemy==", "aiosqlite==", "langgraph==", "cryptography==", "google-genai=="):
        assert pkg in req_core_active

    # CLI-only desktop microphone libs stay outside backend runtime requirements
    for cli_pkg in ("sounddevice", "soundfile", "numpy"):
        assert cli_pkg not in req_core_active

    assert "-r requirements.txt" in req_dev
    assert "pytest==" in req_dev
    assert "-r requirements.txt" in req_prod
    for prod_doc in ("asyncpg", "redis", "boto3"):
        assert prod_doc in req_prod
