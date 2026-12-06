import json
import subprocess
import sys
from pathlib import Path
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PACKAGING_SCRIPT = ROOT_DIR / "scripts" / "package_extension.py"
DEV_MANIFEST_PATH = ROOT_DIR / "extension" / "manifest.json"

def test_production_packaging_rejects_missing_api_url(tmp_path):
    out_dir = tmp_path / "pkg_no_url"
    res = subprocess.run(
        [sys.executable, str(PACKAGING_SCRIPT), "--env", "production", "--out-dir", str(out_dir), "--skip-build"],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "--api-url is required" in (res.stdout + res.stderr)
    assert not out_dir.exists()

def test_production_packaging_rejects_http_scheme(tmp_path):
    out_dir = tmp_path / "pkg_http"
    res = subprocess.run(
        [
            sys.executable,
            str(PACKAGING_SCRIPT),
            "--env", "production",
            "--api-url", "http://insecure.api.example.com",
            "--out-dir", str(out_dir),
            "--skip-build",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "must use HTTPS scheme" in (res.stdout + res.stderr)
    assert not out_dir.exists()

def test_production_packaging_rejects_localhost(tmp_path):
    out_dir = tmp_path / "pkg_localhost"
    res = subprocess.run(
        [
            sys.executable,
            str(PACKAGING_SCRIPT),
            "--env", "production",
            "--api-url", "https://localhost:8443/api/v1",
            "--out-dir", str(out_dir),
            "--skip-build",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "cannot target localhost or loopback" in (res.stdout + res.stderr)
    assert not out_dir.exists()

def test_production_packaging_rejects_loopback_ip(tmp_path):
    out_dir = tmp_path / "pkg_loopback"
    res = subprocess.run(
        [
            sys.executable,
            str(PACKAGING_SCRIPT),
            "--env", "production",
            "--api-url", "https://127.0.0.1:8443/api/v1",
            "--out-dir", str(out_dir),
            "--skip-build",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "cannot target localhost or loopback" in (res.stdout + res.stderr)
    assert not out_dir.exists()

def test_production_packaging_succeeds_with_valid_https(tmp_path):
    out_dir = tmp_path / "pkg_valid_prod"
    api_url = "https://api.aitutor.gnani.ai/api/v1"
    res = subprocess.run(
        [
            sys.executable,
            str(PACKAGING_SCRIPT),
            "--env", "production",
            "--api-url", api_url,
            "--out-dir", str(out_dir),
            "--skip-build",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Packaging failed: {res.stdout}\n{res.stderr}"
    assert out_dir.exists()

    # 1. Verify production manifest.json
    prod_manifest_file = out_dir / "manifest.json"
    assert prod_manifest_file.exists()
    with open(prod_manifest_file, "r", encoding="utf-8") as f:
        prod_manifest = json.load(f)

    assert prod_manifest["host_permissions"] == ["https://api.aitutor.gnani.ai/*"]
    assert not any("localhost" in perm for perm in prod_manifest["host_permissions"])
    assert not any("127.0.0.1" in perm for perm in prod_manifest["host_permissions"])

    # 2. Verify production config.js
    prod_config_file = out_dir / "config" / "config.js"
    assert prod_config_file.exists()
    config_text = prod_config_file.read_text(encoding="utf-8")
    assert "https://api.aitutor.gnani.ai/api/v1" in config_text
    assert "localhost" not in config_text.lower()
    assert "127.0.0.1" not in config_text

    # 3. Verify no forbidden file types or private keys in the package
    for f in out_dir.rglob("*"):
        if f.is_file():
            assert f.suffix not in (".pem", ".key", ".env", ".ts", ".tsx", ".map")
            text_content = f.read_text(encoding="utf-8", errors="ignore")
            assert "BEGIN RSA PRIVATE KEY" not in text_content
            assert "BEGIN PRIVATE KEY" not in text_content

    # 4. Verify development manifest was not overwritten
    with open(DEV_MANIFEST_PATH, "r", encoding="utf-8") as f:
        dev_manifest = json.load(f)
    assert any("localhost" in p for p in dev_manifest["host_permissions"])
