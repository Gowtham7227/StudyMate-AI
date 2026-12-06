"""
Phase 6.5D — Step 4: CI/CD Workflow, Release Gates & Extension Packaging Validation Tests.

Offline-only structural & packaging validation:
1. GitHub Actions CI workflow YAML parsing, least-privilege permissions, and job/safety gates.
2. Production release checklist completeness (env var names, migrations, backup, WS/TLS, rollback, approval gate).
3. Extension production packaging CLI validation into isolated temp directory (HTTPS manifest, zero localhost).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_ci_workflow_yaml_permissions_jobs_and_safety_gates():
    ci_path = ROOT / ".github" / "workflows" / "ci.yml"
    raw = ci_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    assert isinstance(data, dict)

    assert data["permissions"] == {"contents": "read"}

    jobs = data["jobs"]
    expected_jobs = {
        "backend-offline",
        "backend-postgres-migrations",
        "frontend",
        "extension-release-validation",
        "docker-validation",
        "release-gate",
    }
    assert expected_jobs.issubset(set(jobs.keys()))

    # Checkout must disable credential persistence & ALL actions must pin immutable 40-char SHAs
    sha_pattern = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    for job_name, job in jobs.items():
        for step in job.get("steps", []):
            uses = step.get("uses", "")
            if uses:
                assert sha_pattern.match(uses), f"{job_name} action '{uses}' must be pinned to an immutable 40-char SHA"
            if uses.startswith("actions/checkout"):
                assert step.get("with", {}).get("persist-credentials") is False, f"{job_name} must set persist-credentials: false"

    # Zero unconstrained pip upgrade floating in CI
    assert "pip install --upgrade pip" not in raw

    # Backend offline uses deterministic batches covering WS suites + catch-all and pinned pip-audit
    offline_text = yaml.safe_dump(jobs["backend-offline"])
    assert "Batch 1" in offline_text
    assert "Batch 2" in offline_text
    assert "Batch 3" in offline_text
    assert "test_voice_websocket_gateway.py" in offline_text
    assert "test_full_duplex_voice_session.py" in offline_text
    assert "not integration" in offline_text
    assert "test_live_integrations.py" in offline_text
    assert "test_postgres_ci_integration.py" in offline_text
    assert "pip-audit==2.10.1" in offline_text
    assert "requirements-dev.txt" in offline_text

    # PostgreSQL service gate uses pinned asyncpg and selects real postgres_integration tests
    pg_job = jobs["backend-postgres-migrations"]
    assert "postgres" in pg_job["services"]
    pg_text = yaml.safe_dump(pg_job)
    assert "asyncpg==0.31.0" in pg_text
    assert "backend.app.db.migrations.runner --check" in pg_text
    assert "test_postgres_ci_integration.py" in pg_text
    assert "-m postgres_integration" in pg_text

    # Frontend gate runs npm ci, tsc --noEmit, vitest, vite build, and npm audit
    fe_text = yaml.safe_dump(jobs["frontend"])
    assert "npm ci" in fe_text
    assert "tsc --noEmit" in fe_text
    assert "npm test" in fe_text
    assert "npm run build" in fe_text
    assert "npm audit" in fe_text

    # Docker validation builds without pushing
    docker_job = jobs["docker-validation"]
    build_steps = [s for s in docker_job["steps"] if s.get("uses", "").startswith("docker/build-push-action")]
    assert len(build_steps) == 2
    for step in build_steps:
        assert step["with"]["push"] is False
        assert step["with"]["load"] is False
    assert "docker push" not in raw.lower()

    # Release gate depends on all validation jobs and performs no deployment
    assert set(jobs["release-gate"]["needs"]) == {
        "backend-offline",
        "backend-postgres-migrations",
        "frontend",
        "extension-release-validation",
        "docker-validation",
    }


def test_production_release_checklist_contains_required_ops_gates():
    checklist = (ROOT / "backend" / "docs" / "PRODUCTION_RELEASE_CHECKLIST.md").read_text(encoding="utf-8")
    for required_section in (
        "Pre-Release CI & Artifact Gates",
        "Required Environment Variables (Names Only)",
        "Secret Provisioning Requirements",
        "PostgreSQL Migration Ordering & Backup Verification",
        "WebSocket & TLS Routing Verification",
        "Monitoring & Alert Requirements",
        "Rollback Procedure",
        "Explicit Release Approval Gate",
    ):
        assert required_section in checklist

    for required_key in ("SECRET_KEY", "DATABASE_URL", "ALLOWED_ORIGINS", "TRUSTED_PROXY_IPS", "COOKIE_SECURE"):
        assert required_key in checklist

    assert "PENDING" in checklist


def test_extension_packaging_production_manifest_into_temp_dir(tmp_path):
    out_dir = tmp_path / "dist_extension_verify"
    script_path = ROOT / "scripts" / "package_extension.py"
    res = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--env",
            "production",
            "--api-url",
            "https://api.tutor.example.com/api/v1",
            "--out-dir",
            str(out_dir),
            "--skip-build",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Extension successfully packaged" in res.stdout

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["host_permissions"] == ["https://api.tutor.example.com/*"]

    cfg_text = (out_dir / "config" / "config.js").read_text(encoding="utf-8")
    assert "https://api.tutor.example.com/api/v1" in cfg_text
    assert "localhost" not in cfg_text.lower()
    assert "127.0.0.1" not in cfg_text


def test_ci_batch_selection_and_postgres_integration_marker_filtering():
    # 1. Verify postgres_integration tests are excluded from `-m "not integration"`
    res_offline = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-m",
            "not integration",
            "--ignore=backend/tests/test_live_integrations.py",
            "--ignore=backend/tests/test_postgres_ci_integration.py",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "test_postgres_ci_integration.py" not in res_offline.stdout
    assert "test_live_integrations.py" not in res_offline.stdout
    assert "test_ci_workflow_and_release_gates.py" in res_offline.stdout

    # 2. Verify postgres_integration marker collects only the 3 PostgreSQL smoke tests
    res_pg = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "backend/tests/test_postgres_ci_integration.py",
            "-m",
            "postgres_integration",
            "--collect-only",
            "-q",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "3 tests collected" in res_pg.stdout
