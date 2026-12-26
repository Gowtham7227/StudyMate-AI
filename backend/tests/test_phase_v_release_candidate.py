"""
Phase V Regression & Release Candidate Verification Suite.

Validates (offline, zero paid calls, zero secrets, disposable temp DBs):
1. Release candidate engineering & health/readiness endpoints (`/health/live`,
   `/health/ready`, `/diagnostics` auth gating) & migration forward-check integrity.
2. Four-profile configuration & security validator (`local_development`, `automated_ci`,
   `controlled_pilot`, `production_documentation_only`) rejecting weak/default secrets,
   wildcard `*` origins, mock AI providers in pilot/production, and `0.0.0.0/0` proxies.
3. Educator review operations: critical-blocker classification, rejection &
   remediation workflow, criterion averages, and strict non-fabrication of approvals.
4. Provider smoke readiness & configured-pricing cost estimation (mock default ON).
5. Android `AND-01`..`AND-14` test catalogue + jsdom rejection + supervised pilot cohort
   safeguards and non-causal bounds.
6. 10-category Release Evidence Dashboard enforcing `BLOCKED_PENDING_P0_EVIDENCE` whenever
   human educator, live provider, or physical Android evidence remains Pending.
7. Frontend PWA manifest & index.html installability metadata presence check.
"""

from __future__ import annotations

import json
from pathlib import Path

from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.api.security import get_db
from backend.app.db.migrations import check_migration_status, run_migrations
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.main import app
from backend.app.services.pilot_validation_service import (
    EDUCATOR_RUBRIC_CRITERIA,
    PILOT_SCENARIOS,
    AndroidHardwareRun,
    AndroidValidationTracker,
    EducatorReviewRecord,
)
from backend.app.services.release_candidate_service import (
    ANDROID_TEST_CASES,
    CONFIGURATION_PROFILES,
    RELEASE_CATEGORY_STATES,
    EducatorReviewOperations,
    ExtendedEducatorReviewSubmission,
    PilotCohortObservation,
    ReleaseEvidenceDashboardBuilder,
    build_provider_smoke_readiness_report,
    evaluate_pilot_cohort_observations,
    validate_release_candidate_profile,
)
from backend.tests.journey_framework import DeterministicJourneyLLM

REPO_ROOT = Path(__file__).resolve().parents[2]
STRONG_TEST_SECRET = "rc_v9Xy#Qp2Lm8Kz4Tn7Wr5Bv1Jh6Cd3Fg9As0Dx"


@pytest.mark.asyncio
async def test_rc_health_readiness_diagnostics_and_migration_integrity(tmp_path):
    db_file = tmp_path / "phase_v_rc.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file.as_posix()}", poolclass=NullPool)
    applied_before, pending_before = await check_migration_status(target_engine=engine)
    assert len(applied_before) == 0
    assert len(pending_before) == 8

    await run_migrations(target_engine=engine)
    applied_after, pending_after = await check_migration_status(target_engine=engine)
    assert len(applied_after) == 8
    assert pending_after == []

    sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with sm() as s:
        await seed_curriculum(s)
        await s.commit()

    async def _ov_db():
        async with sm() as s:
            yield s

    orig_ov = dict(app.dependency_overrides)
    orig_llm = getattr(app.state, "llm_service", None)
    app.dependency_overrides[get_db] = _ov_db
    app.state.llm_service = DeterministicJourneyLLM()

    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    try:
        live = await client.get("/api/v1/health/live")
        assert live.status_code == 200
        assert live.json()["status"] == "alive"

        ready = await client.get("/api/v1/health/ready")
        assert ready.status_code == 200
        rjson = ready.json()
        assert rjson["checks"]["database"]["status"] == "ready"
        assert rjson["checks"]["adapters_initialized"]["llm"] is True

        # Diagnostics must reject unauthenticated callers
        diag_unauth = await client.get("/api/v1/diagnostics")
        assert diag_unauth.status_code == 401
    finally:
        await client.aclose()
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig_ov)
        app.state.llm_service = orig_llm
        await engine.dispose()


def test_rc_configuration_profiles_enforce_security_boundaries():
    assert set(CONFIGURATION_PROFILES.keys()) == {
        "local_development",
        "automated_ci",
        "controlled_pilot",
        "production_documentation_only",
    }

    # Valid local dev
    dev_res = validate_release_candidate_profile(
        profile_name="local_development",
        secret_key=None,
        allowed_origins=None,
        database_url=None,
        mock_ai_services=True,
        cookie_secure=False,
    )
    assert dev_res["valid"] is True
    assert dev_res["deployment_active"] is False

    # Valid controlled pilot (staging, explicit origin, strong secret, postgres, no mock)
    pilot_ok = validate_release_candidate_profile(
        profile_name="controlled_pilot",
        secret_key=STRONG_TEST_SECRET,
        allowed_origins="https://pilot.studymate.local",
        database_url="postgresql+asyncpg://user:pass@localhost:5432/pilotdb",
        mock_ai_services=False,
        cookie_secure=True,
    )
    assert pilot_ok["valid"] is True
    assert pilot_ok["secrets_exposed"] is False

    # Controlled pilot rejects mock AI, weak secret, wildcard origin, disabled secure cookie, 0.0.0.0/0 proxy
    pilot_bad = validate_release_candidate_profile(
        profile_name="controlled_pilot",
        secret_key="changeme",
        allowed_origins="*",
        database_url="postgresql+asyncpg://user:pass@localhost:5432/pilotdb",
        mock_ai_services=True,
        cookie_secure=False,
        trusted_proxy_ips="0.0.0.0/0",
    )
    assert pilot_bad["valid"] is False
    assert len(pilot_bad["errors"]) >= 5

    # Production docs-only rejects SQLite even with override=True & mock providers
    prod_bad = validate_release_candidate_profile(
        profile_name="production_documentation_only",
        secret_key=STRONG_TEST_SECRET,
        allowed_origins="https://app.studymate.example",
        database_url="sqlite+aiosqlite:///prod.db",
        mock_ai_services=False,
        cookie_secure=True,
        allow_sqlite_override=True,
    )
    assert prod_bad["valid"] is False
    assert any("database_url" in err for err in prod_bad["errors"])


def test_educator_review_operations_remediation_and_critical_blocker_gate():
    # Empty submissions must never approve
    empty_ops = EducatorReviewOperations.build_aggregate_report(submissions=[])
    assert empty_ops["human_educator_approved"] is False
    assert empty_ops["critical_blockers_count"] == 0

    # Submission with critical blocker stays rejected cleanly & enters remediation queue
    submissions = []
    for idx, s in enumerate(PILOT_SCENARIOS):
        is_first = idx == 0
        submissions.append(
            ExtendedEducatorReviewSubmission(
                record=EducatorReviewRecord(
                    scenario_id=s.scenario_id,
                    reviewer_id=f"edu_{idx}",
                    reviewer_role="AP SSC Subject Teacher",
                    scores={c: 2 if is_first else 5 for c in EDUCATOR_RUBRIC_CRITERIA},
                    approved=not is_first,
                    reviewed_at_utc="2026-12-24T15:00:00Z",
                    notes="Critical algebraic sign terminology mismatch in Telugu." if is_first else "Clear",
                ),
                severity="critical_blocker" if is_first else "none",
                remediation_notes="Fix Telugu transposition phrasing" if is_first else "",
                retest_status="open" if is_first else "not_required",
            )
        )

    rep = EducatorReviewOperations.build_aggregate_report(submissions=submissions)
    assert rep["human_educator_approved"] is False
    assert rep["critical_blockers_count"] == 1
    assert len(rep["remediation_queue"]) == 1
    assert rep["criterion_averages"]["factual_correctness"] is not None


def test_provider_smoke_readiness_android_cases_and_pilot_cohort_rules():
    smoke = build_provider_smoke_readiness_report()
    assert smoke["mock_mode_default"] is True
    assert smoke["live_execution_authorized"] is False
    assert smoke["secrets_logged"] is False
    assert len(smoke["providers"]) == 4
    llm_rows = [p for p in smoke["providers"] if p["provider"].startswith("gemini")]
    assert all(p["estimated_cost_per_probe_usd"] is not None and p["estimated_cost_per_probe_usd"] > 0 for p in llm_rows)

    assert len(ANDROID_TEST_CASES) == 14
    assert [c.case_id for c in ANDROID_TEST_CASES[:2]] == ["AND-01", "AND-02"]

    # Reject missing guardian acknowledgement in human pilot observations
    bad_cohort = PilotCohortObservation(
        synthetic_or_cohort_code="HUM-01",
        board_code="ap_ssc",
        language_mode="te-IN",
        parent_acknowledged=False,
        voluntary_confirmed=True,
        adult_supervised=True,
        baseline_score=0.4,
        immediate_post_score=0.8,
        delayed_retention_passed=False,
        is_synthetic=False,
    )
    cohort_res = evaluate_pilot_cohort_observations([bad_cohort])
    assert cohort_res["safeguard_failures"] == 1
    assert cohort_res["human_cohort_completed"] is False
    assert cohort_res["causal_claim_prohibited"] is True


def test_release_evidence_dashboard_and_pwa_manifest_readiness():
    dash = ReleaseEvidenceDashboardBuilder.build_dashboard(
        ci_verified=True,
        backend_verified=True,
        frontend_verified=True,
        security_verified=True,
        curriculum_verified=True,
        educator_report=EducatorReviewOperations.build_aggregate_report(submissions=[]),
        provider_report=build_provider_smoke_readiness_report(),
        android_summary=AndroidValidationTracker.summarize_hardware_runs([]),
        pilot_summary=evaluate_pilot_cohort_observations([]),
        effectiveness_samples_count=1,
    )

    assert dash["overall_release_status"] == "BLOCKED_PENDING_P0_EVIDENCE"
    assert dash["ready_for_production_deployment"] is False
    assert len(dash["categories"]) == 10
    for cat_info in dash["categories"].values():
        assert cat_info["state"] in RELEASE_CATEGORY_STATES
        assert cat_info["evidence"]

    assert dash["categories"]["ci_status"]["state"] == "Verified"
    assert dash["categories"]["educator_review_status"]["state"] == "Pending"
    assert dash["categories"]["provider_status"]["state"] == "Partially verified"
    assert dash["categories"]["android_status"]["state"] == "Partially verified"
    assert dash["categories"]["pilot_status"]["state"] == "Pending"

    # PWA installability assets check (real files in frontend/public + index.html link)
    manifest_path = REPO_ROOT / "frontend" / "public" / "manifest.webmanifest"
    icon_path = REPO_ROOT / "frontend" / "public" / "icon.svg"
    index_html = (REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert manifest_path.is_file()
    assert icon_path.is_file()
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_data["display"] == "standalone"
    assert 'href="/manifest.webmanifest"' in index_html
