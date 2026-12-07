import contextlib
import os
import pytest
from pathlib import Path

from backend.app.config import (
    load_environment,
    validate_config,
    ConfigurationError,
    REQUIRED_CREDENTIALS,
)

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


def test_configured_env_file_loading(monkeypatch, tmp_path):
    """Verify loading from explicit file pointed to by AI_TUTOR_ENV_FILE."""
    env_file = tmp_path / "secure_creds.env"
    env_file.write_text(
        "GNANI_API_KEY=test_gnani_from_file_12345\n"
        "GEMINI_API_KEY=test_gemini_from_file_67890\n",
        encoding="utf-8",
    )

    with _preserve_env_keys("GNANI_API_KEY", "GEMINI_API_KEY", "AI_TUTOR_ENV_FILE"):
        os.environ.pop("GNANI_API_KEY", None)
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ["AI_TUTOR_ENV_FILE"] = str(env_file)

        loaded_path = load_environment()
        assert loaded_path == str(env_file.resolve())
        assert os.getenv("GNANI_API_KEY") == "test_gnani_from_file_12345"
        assert os.getenv("GEMINI_API_KEY") == "test_gemini_from_file_67890"

def test_configured_env_file_missing_raises_configuration_error(monkeypatch, tmp_path):
    """Verify missing file specified in AI_TUTOR_ENV_FILE raises clear sanitized error."""
    missing_file = tmp_path / "does_not_exist.env"
    monkeypatch.setenv("AI_TUTOR_ENV_FILE", str(missing_file))

    with pytest.raises(ConfigurationError) as exc_info:
        load_environment()

    assert "Configured environment file not found at specified path" in str(exc_info.value)
    assert str(missing_file) in str(exc_info.value)

def test_missing_required_variables_validation(monkeypatch):
    """Verify missing required variables are detected and reported in sanitized manner."""
    monkeypatch.delenv("GNANI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    missing = validate_config(raise_error=False)
    assert "GNANI_API_KEY" in missing
    assert "GEMINI_API_KEY" in missing

    with pytest.raises(ConfigurationError) as exc_info:
        validate_config(raise_error=True)

    err_msg = str(exc_info.value)
    assert "Missing required credentials" in err_msg
    assert "GNANI_API_KEY" in err_msg
    assert "GEMINI_API_KEY" in err_msg
    # Ensure no dummy secret values or syntax characters leak
    assert "=" not in err_msg

def test_existing_environment_variable_precedence(monkeypatch, tmp_path):
    """
    Verify already-exported environment variables are preserved (override=False)
    and not overwritten by values in the configured env file.
    """
    env_file = tmp_path / "override_test.env"
    env_file.write_text(
        "GNANI_API_KEY=from_file_key\n"
        "NEW_UNSET_VAR=from_file_new_val\n",
        encoding="utf-8",
    )

    with _preserve_env_keys("GNANI_API_KEY", "NEW_UNSET_VAR", "AI_TUTOR_ENV_FILE"):
        os.environ["GNANI_API_KEY"] = "pre_existing_exported_shell_key"
        os.environ.pop("NEW_UNSET_VAR", None)
        os.environ["AI_TUTOR_ENV_FILE"] = str(env_file)

        load_environment()

        # Pre-existing environment variable MUST retain its original value
        assert os.getenv("GNANI_API_KEY") == "pre_existing_exported_shell_key"
        # Unset variable in environment MUST be loaded from file
        assert os.getenv("NEW_UNSET_VAR") == "from_file_new_val"

def test_explicit_path_argument_loading(monkeypatch, tmp_path):
    """Verify passing an explicit path argument directly to load_environment."""
    env_file = tmp_path / "explicit_direct.env"
    env_file.write_text("EXPLICIT_TEST_VAR=explicit_value\n", encoding="utf-8")

    with _preserve_env_keys("EXPLICIT_TEST_VAR", "AI_TUTOR_ENV_FILE"):
        os.environ.pop("EXPLICIT_TEST_VAR", None)
        os.environ.pop("AI_TUTOR_ENV_FILE", None)

        loaded = load_environment(str(env_file))
        assert loaded == str(env_file.resolve())
        assert os.getenv("EXPLICIT_TEST_VAR") == "explicit_value"

def test_validate_config_passes_when_all_credentials_present(monkeypatch):
    """Verify validation passes cleanly with empty missing list when keys exist."""
    monkeypatch.setenv("GNANI_API_KEY", "mock_gnani_val")
    monkeypatch.setenv("GEMINI_API_KEY", "mock_gemini_val")

    missing = validate_config(raise_error=True)
    assert missing == []
