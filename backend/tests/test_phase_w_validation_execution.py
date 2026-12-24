"""
Phase W Regression & Anti-Spoofing Validation Suite.

Covers all Section 8 Phase W test requirements (disposable DBs, zero paid live
APIs, zero secrets, zero real student data):
1. Missing & invalid evidence rejection (`educator`, `provider`, `android`, `pilot`)
2. Fake/automated (`auto`, `bot`, `synthetic`) or incomplete educator approval attempts
3. Explicit reviewer qualification enforcement & critical-blocker non-approval
4. Authenticated evidence ownership & cross-owner isolation (`403` / isolated dashboards)
5. Provider mock/live separation + paid execution disabled + silent fallback-to-mock rejection
6. Android simulation (`jsdom`, `emulator`, `headless`, `desktop`) rejected as physical QA
7. Pilot consent (`parent_acknowledged`, voluntary opt-in, supervision, privacy notice) + withdrawal
8. Retention eligibility strictly enforced at >= 72.0 hours (same-day checks remain ineligible)
9. Evidence expiry / revalidation downgrade + strict BLOCKED_PENDING_P0_EVIDENCE release calculation
10. Sanitized logging & PII/secret redaction
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json

from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.api.security import get_db
from backend.app.db.migrations import run_migrations
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.main import app
from backend.app.services.pilot_validation_service import EDUCATOR_RUBRIC_CRITERIA, PILOT_SCENARIOS
from backend.app.services.release_candidate_service import ANDROID_TEST_CASES
from backend.app.services.validation_execution_service import (
    UNIFIED_CATEGORIES,
    ValidationExecutionLedger,
)

WEB_ORIGIN = "http://localhost:3000"


async def _open_w_env(tmp_path, name: str = "phase_w.db"):
    db_file = tmp_path / name
    ledger_file = tmp_path / f"{name}_ledger.json"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file.as_posix()}", poolclass=NullPool)
    await run_migrations(target_engine=engine)
    sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with sm() as session:
        await seed_curriculum(session)
        await session.commit()

    async def _ov_db():
        async with sm() as s:
            yield s

    orig_ov = dict(app.dependency_overrides)
    orig_ledger = getattr(app.state, "validation_ledger", None)
    app.dependency_overrides[get_db] = _ov_db
    ledger = ValidationExecutionLedger(store_path=ledger_file)
    app.state.validation_ledger = ledger

    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    return engine, ledger, client, orig_ov, orig_ledger


async def _close_w_env(engine, client: AsyncClient, orig_ov: dict, orig_ledger: object):
    await client.aclose()
    app.dependency_overrides.clear()
    app.dependency_overrides.update(orig_ov)
    app.state.validation_ledger = orig_ledger
    await engine.dispose()


async def _register_user(client: AsyncClient, nickname: str) -> tuple[str, dict]:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "nickname": nickname,
            "education_level": "school",
            "grade_or_year": 10,
            "group_stream": None,
            "preferred_language": "en-IN",
            "parent_acknowledged": True,
        },
        headers={"origin": WEB_ORIGIN},
    )
    assert resp.status_code == 201
    data = resp.json()
    cookie_csrf = resp.cookies.get("csrf_token") or data["csrf_token"]
    client.cookies.clear()
    headers = {
        "Authorization": f"Bearer {data['access_token']}",
        "x-csrf-token": data["csrf_token"],
        "Cookie": f"csrf_token={cookie_csrf}",
        "origin": WEB_ORIGIN,
    }
    return data["student_id"], headers


def test_fake_and_incomplete_educator_reviews_rejected_and_qualification_enforced(tmp_path):
    ledger = ValidationExecutionLedger(store_path=tmp_path / "edu_ledger.json")
    full_scores = {c: 5 for c in EDUCATOR_RUBRIC_CRITERIA}

    # Fake/automated reviewer identities rejected
    for fake_id in ("auto", "bot", "synthetic"):
        with pytest.raises(ValueError):
            ledger.submit_educator_review(
                owner_student_id="std_op_1",
                scenario_id=PILOT_SCENARIOS[0].scenario_id,
                reviewer_id=fake_id,
                reviewer_qualification="M.Sc Mathematics Lecturer",
                scores=full_scores,
                approved=True,
            )

    # Missing qualification rejected
    with pytest.raises(ValueError):
        ledger.submit_educator_review(
            owner_student_id="std_op_1",
            scenario_id=PILOT_SCENARIOS[0].scenario_id,
            reviewer_id="Dr_Ramesh_SSC",
            reviewer_qualification="bot",
            scores=full_scores,
            approved=True,
        )

    # Incomplete rubric criteria rejected
    with pytest.raises(ValueError):
        ledger.submit_educator_review(
            owner_student_id="std_op_1",
            scenario_id=PILOT_SCENARIOS[0].scenario_id,
            reviewer_id="Dr_Ramesh_SSC",
            reviewer_qualification="Senior AP SSC Mathematics Teacher",
            scores={c: 5 for c in EDUCATOR_RUBRIC_CRITERIA[:5]},
            approved=True,
        )

    # Critical blocker cannot be approved without retest
    with pytest.raises(ValueError):
        ledger.submit_educator_review(
            owner_student_id="std_op_1",
            scenario_id=PILOT_SCENARIOS[0].scenario_id,
            reviewer_id="Dr_Ramesh_SSC",
            reviewer_qualification="Senior AP SSC Mathematics Teacher",
            scores=full_scores,
            approved=True,
            severity="critical_blocker",
            retest_status="open",
        )


def test_provider_mock_live_and_android_simulation_anti_spoofing(tmp_path):
    ledger = ValidationExecutionLedger(store_path=tmp_path / "antispf_ledger.json")

    # Live provider without authorization blocked
    with pytest.raises(ValueError):
        ledger.record_provider_probe(
            owner_student_id="std_op_1",
            provider="gemini_text",
            mode="live",
            live_authorized=False,
            model_identifier="gemini-2.5-flash",
            latency_ms=45.0,
            outcome="ok",
        )

    # Silent fallback-to-mock CANNOT verify live test
    with pytest.raises(ValueError):
        ledger.record_provider_probe(
            owner_student_id="std_op_1",
            provider="gemini_text",
            mode="live",
            live_authorized=True,
            model_identifier="gemini-2.5-flash",
            latency_ms=45.0,
            outcome="ok",
            fallback_used=True,
        )

    # Mock run passes only as Partially verified, NEVER full live verified
    mock_rec = ledger.record_provider_probe(
        owner_student_id="std_op_1",
        provider="gemini_text",
        mode="mock",
        live_authorized=False,
        model_identifier="mock_gemini",
        latency_ms=5.0,
        outcome="ok",
    )
    assert mock_rec["live_verified"] is False
    assert mock_rec["status"] == "Partially verified"

    # Simulated / jsdom / emulator Android runs rejected strictly
    for dev, os_ver, br_ver in (
        ("jsdom-mobile", "Android 14", "Chrome Mobile 131"),
        ("Pixel 6a", "Android 14", "Playwright Chromium"),
        ("Android Emulator x86", "Android 13", "Chrome Mobile 130"),
        ("Desktop Browser", "Android 12", "Headless Chrome 129"),
    ):
        with pytest.raises(ValueError):
            ledger.record_android_run(
                owner_student_id="std_op_1",
                case_id="AND-01",
                device_model=dev,
                android_version=os_ver,
                browser_version=br_ver,
                pwa_mode=True,
                expected_result="Login succeeds",
                actual_result="Simulated",
                outcome="pass",
                defect_severity="none",
                evidence_reference="sim_log.png",
                tester_identity="QA_Human_1",
                tester_signoff=True,
            )


def test_pilot_consent_withdrawal_retention_eligibility_and_expiry_revalidation(tmp_path):
    ledger = ValidationExecutionLedger(store_path=tmp_path / "plt_exp_ledger.json")
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

    # Same-day check (<72h) is NOT retention_eligible; PII in pseudonymous ID rejected
    with pytest.raises(ValueError):
        ledger.record_pilot_observation(
            owner_student_id="std_op_1",
            pseudonymous_id="student@example.com",
            board_code="ap_ssc",
            language_mode="te-IN",
            is_minor=True,
            parent_acknowledged=True,
            voluntary_opt_in=True,
            adult_supervision=True,
            privacy_notice_shown=True,
            baseline_score=0.4,
            immediate_post_score=0.8,
            retention_check_score=0.8,
            retention_elapsed_hours=80.0,
        )

    short_obs = ledger.record_pilot_observation(
        owner_student_id="std_op_1",
        pseudonymous_id="cohort_alpha_01",
        board_code="ap_ssc",
        language_mode="te-IN",
        is_minor=True,
        parent_acknowledged=True,
        voluntary_opt_in=True,
        adult_supervision=True,
        privacy_notice_shown=True,
        baseline_score=0.35,
        immediate_post_score=0.75,
        retention_check_score=0.80,
        retention_elapsed_hours=12.0,  # < 72h
        is_synthetic=False,
        now=t0,
    )
    assert short_obs["retention_eligible"] is False
    assert short_obs["causal_claim_prohibited"] is True

    # Submit all 8 educator scenarios cleanly -> Verified at t0, then EXPIRED after 31 days
    full_scores = {c: 5 for c in EDUCATOR_RUBRIC_CRITERIA}
    for s in PILOT_SCENARIOS:
        ledger.submit_educator_review(
            owner_student_id="std_op_1",
            scenario_id=s.scenario_id,
            reviewer_id="Prof_Lakshmi_APSSC",
            reviewer_qualification="Senior Subject Educator (M.Sc, B.Ed)",
            scores=full_scores,
            approved=True,
            validity_days=30,
            now=t0,
        )

    dash_valid = ledger.build_unified_dashboard(owner_student_id="std_op_1", now=t0 + timedelta(days=5))
    edu_item_valid = next(i for i in dash_valid["evidence_items"] if i["category"] == "educator_approvals")
    assert edu_item_valid["status"] == "Verified"
    assert edu_item_valid["revalidation_required"] is False
    # Release MUST still stay blocked because live providers & physical Android remain incomplete
    assert dash_valid["overall_release_status"] == "BLOCKED_PENDING_P0_EVIDENCE"
    assert dash_valid["manual_override_permitted"] is False

    # Past 30-day window: educator evidence automatically downgrades & flags revalidation
    dash_expired = ledger.build_unified_dashboard(owner_student_id="std_op_1", now=t0 + timedelta(days=35))
    edu_item_exp = next(i for i in dash_expired["evidence_items"] if i["category"] == "educator_approvals")
    assert edu_item_exp["status"] == "Pending"
    assert edu_item_exp["revalidation_required"] is True
    assert dash_expired["expired_educator_evidence_count"] == 8


@pytest.mark.asyncio
async def test_api_auth_isolation_withdrawal_sanitization_and_all_p0_gates(tmp_path):
    engine, _, client, orig_ov, orig_ledger = await _open_w_env(tmp_path, "phase_w_api.db")
    try:
        # Unauthenticated dashboard fails closed with 401
        unauth = await client.get("/api/v1/validation/dashboard")
        assert unauth.status_code == 401

        id_a, headers_a = await _register_user(client, "OperatorA")
        id_b, headers_b = await _register_user(client, "OperatorB")

        # User A records valid pilot observation + redacted error text
        obs_resp = await client.post(
            "/api/v1/validation/pilot-observations",
            json={
                "pseudonymous_id": "cohort_bipc_09",
                "board_code": "ap_intermediate",
                "language_mode": "en-IN",
                "is_minor": True,
                "parent_acknowledged": True,
                "voluntary_opt_in": True,
                "adult_supervision": True,
                "privacy_notice_shown": True,
                "baseline_score": 0.4,
                "immediate_post_score": 0.85,
                "retention_check_score": 0.82,
                "retention_elapsed_hours": 76.0,
                "student_confidence_1_to_5": 4,
                "educator_observation": "Clear progress; redaction check AIzaSecretToken123456.",
                "is_synthetic": False,
            },
            headers=headers_a,
        )
        assert obs_resp.status_code == 201
        obs_data = obs_resp.json()
        assert obs_data["retention_eligible"] is True
        assert "AIzaSecretToken" not in obs_data["educator_observation"]

        # Cross-owner withdrawal MUST be rejected with 403
        bad_withdraw = await client.post(
            f"/api/v1/validation/pilot-observations/{obs_data['evidence_id']}/withdraw",
            json={"reason": "cross_owner_attempt"},
            headers=headers_b,
        )
        assert bad_withdraw.status_code == 403

        # User B dashboard MUST NOT reflect User A's supervised pilot record
        dash_b = await client.get("/api/v1/validation/dashboard", headers=headers_b)
        assert dash_b.status_code == 200
        b_json = dash_b.json()
        assert len(b_json["evidence_items"]) == len(UNIFIED_CATEGORIES)
        b_plt = next(i for i in b_json["evidence_items"] if i["category"] == "supervised_pilot_consent_execution")
        assert b_plt["status"] == "Pending"

        # User A withdraws cleanly
        ok_withdraw = await client.post(
            f"/api/v1/validation/pilot-observations/{obs_data['evidence_id']}/withdraw",
            json={"reason": "parent_requested_exit"},
            headers=headers_a,
        )
        assert ok_withdraw.status_code == 200
        assert ok_withdraw.json()["withdrawn"] is True
        assert ok_withdraw.json()["consent_active"] is False

        # After withdrawal, User A dashboard excludes withdrawn participant
        dash_a = await client.get("/api/v1/validation/dashboard", headers=headers_a)
        assert dash_a.status_code == 200
        a_plt = next(i for i in dash_a.json()["evidence_items"] if i["category"] == "supervised_pilot_consent_execution")
        assert a_plt["status"] == "Pending"

        # Verify zero secrets leaked anywhere in dashboard output
        assert "AIzaSecretToken" not in json.dumps(dash_a.json())
        assert dash_a.json()["overall_release_status"] == "BLOCKED_PENDING_P0_EVIDENCE"
    finally:
        await _close_w_env(engine, client, orig_ov, orig_ledger)
