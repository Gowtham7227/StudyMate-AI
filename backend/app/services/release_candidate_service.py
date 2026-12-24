"""
Phase V — Release Candidate & Pilot Execution Readiness Service.

Builds directly on Phases A–U without altering core AI orchestration or database
schemas:
  1. Release Candidate Configuration Profiles & Security Policy Validator
     (local_development, automated_ci, controlled_pilot, production_documentation_only)
  2. Educator Review Operations (critical error classification, rejection/remediation,
     aggregate quality metrics; strictly zero fake human approvals)
  3. Provider Smoke & Cost Estimation Report (mock mode ON by default, presence-only keys)
  4. Structured Android Pilot Cases (AND-01..AND-14 with defect severity & hardware gate)
  5. Supervised Pilot Cohort Evaluation Worksheet & Safety Controls
  6. 10-Category Evidence-Based Release Dashboard (`Verified`, `Partially verified`,
     `Pending`, `Failed`) keeping release status blocked while P0 evidence is absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.app.config import (
    ConfigurationError,
    get_allowed_origins,
    get_cookie_secure,
    get_trusted_proxy_networks,
    validate_database_url,
    validate_secret_key,
)
from backend.app.services.observability import sanitize_attributes
from backend.app.services.pilot_validation_service import (
    DEFAULT_PRIORITIZED_BLOCKERS,
    EDUCATOR_RUBRIC_CRITERIA,
    PILOT_SCENARIOS,
    AndroidHardwareRun,
    AndroidValidationTracker,
    EducatorReviewRecord,
    EducatorReviewWorkflow,
    PilotScenario,
    prepare_live_provider_validation_cases,
    validate_pilot_participant_safeguards,
)
from backend.app.services.token_observability import ModelPricing, estimate_call_cost_usd
from backend.app.services.validation_harness_service import (
    ProviderValidationConfig,
    check_credentials_presence,
)

# ============================================================================
# 1. Release Candidate Configuration Profiles & Policy Validation
# ============================================================================


CONFIGURATION_PROFILES: Dict[str, Dict[str, Any]] = {
    "local_development": {
        "environment": "development",
        "deployment_active": False,
        "mock_ai_services_allowed": True,
        "sqlite_allowed": True,
        "cookie_secure_required": False,
        "csrf_and_origin_enforced": True,
        "rate_limiting_enabled": True,
        "audio_retention_hours": 24,
        "docs_exposed": True,
        "distributed_coordinators_required": False,
    },
    "automated_ci": {
        "environment": "development",
        "deployment_active": False,
        "mock_ai_services_allowed": True,
        "sqlite_allowed": True,
        "postgres_service_tested": True,
        "cookie_secure_required": False,
        "csrf_and_origin_enforced": True,
        "rate_limiting_enabled": True,
        "audio_retention_hours": 24,
        "live_api_calls_blocked": True,
    },
    "controlled_pilot": {
        "environment": "staging",
        "deployment_active": False,
        "mock_ai_services_allowed": False,
        "sqlite_allowed": False,  # requires ALLOW_SQLITE_IN_STRICT_ENV=true if single-node
        "cookie_secure_required": True,
        "csrf_and_origin_enforced": True,
        "rate_limiting_enabled": True,
        "audio_retention_hours": 24,
        "docs_exposed": False,
        "parent_acknowledgement_required_for_minors": True,
    },
    "production_documentation_only": {
        "environment": "production",
        "deployment_active": False,
        "mock_ai_services_allowed": False,
        "sqlite_allowed": False,
        "cookie_secure_required": True,
        "csrf_and_origin_enforced": True,
        "rate_limiting_enabled": True,
        "audio_retention_hours": 24,
        "docs_exposed": False,
        "distributed_coordinators_required": True,
        "hsts_enforced": True,
    },
}


def validate_release_candidate_profile(
    *,
    profile_name: str,
    secret_key: Optional[str],
    allowed_origins: Optional[str],
    database_url: Optional[str],
    mock_ai_services: bool,
    cookie_secure: Optional[bool],
    trusted_proxy_ips: Optional[str] = None,
    allow_sqlite_override: bool = False,
) -> Dict[str, Any]:
    """
    Validate candidate environment variables for one of the four Phase V profiles
    WITHOUT storing or returning secret values.
    """
    if profile_name not in CONFIGURATION_PROFILES:
        raise ValueError(f"Unknown configuration profile '{profile_name}'")

    spec = CONFIGURATION_PROFILES[profile_name]
    env_name = spec["environment"]
    errors: List[str] = []

    try:
        validate_secret_key(secret=secret_key, env=env_name)
    except ConfigurationError as exc:
        errors.append(f"secret_key: {exc}")

    try:
        get_allowed_origins(raw_val=allowed_origins, env=env_name, strict_fail_on_missing=env_name in ("staging", "production"))
    except ConfigurationError as exc:
        errors.append(f"allowed_origins: {exc}")

    try:
        raw_cs = None if cookie_secure is None else ("true" if cookie_secure else "false")
        get_cookie_secure(env=env_name, raw_val=raw_cs)
    except ConfigurationError as exc:
        errors.append(f"cookie_secure: {exc}")

    try:
        validate_database_url(
            db_url=database_url,
            env=env_name,
            allow_sqlite_override=allow_sqlite_override if spec.get("sqlite_allowed") or profile_name == "controlled_pilot" else False,
        )
    except ConfigurationError as exc:
        errors.append(f"database_url: {exc}")

    if mock_ai_services and not spec["mock_ai_services_allowed"]:
        errors.append(f"mock_ai_services: Mock AI services are disallowed in '{profile_name}'.")

    if trusted_proxy_ips is not None:
        try:
            get_trusted_proxy_networks(trusted_proxy_ips)
        except ConfigurationError as exc:
            errors.append(f"trusted_proxy_ips: {exc}")

    return {
        "profile_name": profile_name,
        "environment": env_name,
        "valid": len(errors) == 0,
        "deployment_active": False,
        "errors": errors,
        "secrets_exposed": False,
    }


# ============================================================================
# 2. Educator Review Operations (Critical Classification & Remediation Queue)
# ============================================================================


CRITICAL_ERROR_SEVERITIES: Tuple[str, ...] = ("none", "minor", "major", "critical_blocker")


@dataclass
class ExtendedEducatorReviewSubmission:
    record: EducatorReviewRecord
    severity: str = "none"  # none | minor | major | critical_blocker
    remediation_notes: str = ""
    retest_status: str = "not_required"  # not_required | open | fixed_reverified


class EducatorReviewOperations:
    """
    Operational workflow for subject-matter educators covering critical-error
    classification, rejection -> remediation -> retest tracking, and aggregate scoring.
    Strictly preserves separation from automated tests and never invents signatures.
    """

    @staticmethod
    def build_aggregate_report(
        *,
        scenarios: Sequence[PilotScenario] = PILOT_SCENARIOS,
        submissions: Sequence[ExtendedEducatorReviewSubmission] = (),
        automated_checks_passed: bool = True,
    ) -> Dict[str, Any]:
        base_records = [s.record for s in submissions]
        base_eval = EducatorReviewWorkflow.evaluate_reviews(
            scenarios=scenarios,
            reviews=base_records,
            automated_checks_passed=automated_checks_passed,
        )

        criterion_sums: Dict[str, int] = {c: 0 for c in EDUCATOR_RUBRIC_CRITERIA}
        criterion_counts: Dict[str, int] = {c: 0 for c in EDUCATOR_RUBRIC_CRITERIA}
        critical_blockers: List[Dict[str, str]] = []
        remediation_queue: List[Dict[str, str]] = []

        for sub in submissions:
            sev = sub.severity if sub.severity in CRITICAL_ERROR_SEVERITIES else "minor"
            if sev == "critical_blocker" or (not sub.record.approved):
                remediation_queue.append(
                    {
                        "scenario_id": sub.record.scenario_id,
                        "severity": sev,
                        "retest_status": sub.retest_status,
                        "remediation_notes": sub.remediation_notes or sub.record.notes,
                    }
                )
            if sev == "critical_blocker" and sub.retest_status != "fixed_reverified":
                critical_blockers.append(
                    {
                        "scenario_id": sub.record.scenario_id,
                        "reviewer_role": sub.record.reviewer_role,
                        "notes": sub.remediation_notes or sub.record.notes,
                    }
                )
            for crit in EDUCATOR_RUBRIC_CRITERIA:
                val = sub.record.scores.get(crit)
                if isinstance(val, int) and 1 <= val <= 5:
                    criterion_sums[crit] += val
                    criterion_counts[crit] += 1

        criterion_averages = {
            c: (round(criterion_sums[c] / float(criterion_counts[c]), 2) if criterion_counts[c] else None)
            for c in EDUCATOR_RUBRIC_CRITERIA
        }

        open_blockers_exist = len(critical_blockers) > 0
        final_approved = bool(base_eval["human_educator_approved"]) and not open_blockers_exist
        return {
            **base_eval,
            "human_educator_approved": final_approved,
            "human_educator_status": "APPROVED" if final_approved else "PENDING_HUMAN_EDUCATOR_REVIEW",
            "critical_blockers_count": len(critical_blockers),
            "critical_blockers": critical_blockers,
            "remediation_queue": remediation_queue,
            "criterion_averages": criterion_averages,
        }


# ============================================================================
# 3. Provider Smoke & Cost Estimation Readiness Report
# ============================================================================


DEFAULT_SMOKE_PRICING: Dict[str, ModelPricing] = {
    "gemini-2.5-flash": ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
    "gemini-2.5-pro": ModelPricing(input_per_1m_usd=1.25, output_per_1m_usd=5.00),
}


def build_provider_smoke_readiness_report(
    *,
    config: Optional[ProviderValidationConfig] = None,
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
) -> Dict[str, Any]:
    """
    Generate secret-free configuration & estimated cost readiness across all 4
    providers for controlled smoke execution. Mock mode stays ON by default.
    """
    cfg = config or ProviderValidationConfig()
    cases_bundle = prepare_live_provider_validation_cases(cfg)
    cred_presence = check_credentials_presence()
    pmap = pricing_map or DEFAULT_SMOKE_PRICING
    flash_cost, _ = estimate_call_cost_usd(
        model="gemini-2.5-flash",
        input_tokens=800,
        output_tokens=350,
        pricing_map=pmap,
    )

    provider_readiness: List[Dict[str, Any]] = []
    for case in cases_bundle["cases"]:
        prov = case["provider"]
        is_llm = prov.startswith("gemini")
        est_single = flash_cost if is_llm else None
        max_cap = int(case["budget_limit_requests"])
        provider_readiness.append(
            {
                "provider": prov,
                "case_id": case["case_id"],
                "credential_env_present": cred_presence[prov],
                "mock_mode_default": case["mock_mode_default"],
                "live_execution_authorized": case["live_execution_authorized"],
                "timeout_seconds": case["timeout_seconds"],
                "max_retries": case["max_retries"],
                "max_request_budget": max_cap,
                "expected_output_contract": (
                    "Structured curriculum-aligned explanation & step JSON / safe ocr_uncertain boolean"
                    if is_llm
                    else "Telugu/EN transcript or WAV audio synthesis bytes within byte ceiling"
                ),
                "estimated_cost_per_probe_usd": est_single,
                "estimated_max_budget_cost_usd": round(est_single * max_cap, 6) if est_single is not None else None,
            }
        )

    return {
        "mock_mode_default": cases_bundle["mock_mode_enforced_by_default"],
        "live_execution_authorized": cases_bundle["live_execution_authorized"],
        "cost_basis": "ESTIMATED_CONFIGURED_PRICING_NOT_LIVE_BILLING",
        "secrets_logged": False,
        "providers": provider_readiness,
    }


# ============================================================================
# 4. Android Pilot Case Catalogue & Supervised Pilot Cohort Tracking
# ============================================================================


@dataclass(frozen=True)
class AndroidTestCaseSpec:
    case_id: str
    item_number: int
    area: str
    execution_instructions: str
    expected_result: str


ANDROID_TEST_CASES: Tuple[AndroidTestCaseSpec, ...] = (
    AndroidTestCaseSpec("AND-01", 1, "Login & Onboarding", "Register & log in with recovery code on 360dp Chrome Mobile", "No clipped buttons; recovery code copyable; JWT+CSRF persisted"),
    AndroidTestCaseSpec("AND-02", 2, "Curriculum Selection", "Switch Board/Class across AP SSC, CBSE, ICSE, ISC, BIEAP", "Touch targets >=44px; confirmation modal fits cleanly"),
    AndroidTestCaseSpec("AND-03", 3, "Voice Permissions", "Tap mic for first time; test grant and denial paths", "Clean RECORD_AUDIO prompt; friendly recovery on deny"),
    AndroidTestCaseSpec("AND-04", 4, "Microphone Recording", "Speak EN, TE, and Tanglish utterances", "Audio indicator active; first syllable preserved"),
    AndroidTestCaseSpec("AND-05", 5, "Speech Interruption", "Interrupt mid-TTS playback via barge-in", "client_barge_in halts audio immediately"),
    AndroidTestCaseSpec("AND-06", 6, "Live STT & TTS Playback", "Speak mixed Tanglish prompt and play response on speaker + BT", "Accurate transcript and audible Telugu/EN TTS"),
    AndroidTestCaseSpec("AND-07", 7, "Camera Permission", "Tap textbook/camera upload icon; verify grant & deny", "Native Android picker opens cleanly"),
    AndroidTestCaseSpec("AND-08", 8, "Photo Capture & Upload", "Upload 3MB clear page and >4MB oversized photo", "Clear page previews inside viewport; >4MB rejected cleanly"),
    AndroidTestCaseSpec("AND-09", 9, "Handwriting Recognition", "Upload clear math steps vs intentionally blurry photo", "Blurry image prompts retry (ocr_uncertain=true) with zero penalty"),
    AndroidTestCaseSpec("AND-10", 10, "Network Interruption", "Toggle Airplane Mode mid-turn then restore network", "Error alert shown; typed draft preserved for retry"),
    AndroidTestCaseSpec("AND-11", 11, "Background Transitions", "Switch apps 60s mid-session and return", "Session & token refresh resume seamlessly"),
    AndroidTestCaseSpec("AND-12", 12, "Small-Screen Layouts", "Inspect Composer, KaTeX math, Progress charts, Mock timer on 360dp", "Zero horizontal overflow; math scrolls smoothly"),
    AndroidTestCaseSpec("AND-13", 13, "Telugu Keyboard Input", "Type Telugu Unicode + Tanglish with Gboard", "Clean IME commit preserving Unicode"),
    AndroidTestCaseSpec("AND-14", 14, "Long Learning Sessions", "Complete 15-turn teach->quiz->evaluate->remediate->mock session", "No audio stall or layout freeze; continuity restores cleanly"),
)


@dataclass
class PilotCohortObservation:
    synthetic_or_cohort_code: str
    board_code: str
    language_mode: str
    parent_acknowledged: bool
    voluntary_confirmed: bool
    adult_supervised: bool
    baseline_score: float
    immediate_post_score: float
    delayed_retention_passed: bool
    incident_reported: bool = False
    is_synthetic: bool = True


def evaluate_pilot_cohort_observations(
    observations: Sequence[PilotCohortObservation] = (),
) -> Dict[str, Any]:
    """
    Aggregate controlled pilot worksheet observations while verifying participant
    safeguards and prohibiting causal efficacy claims from small cohorts.
    """
    if not observations:
        return {
            "cohort_runs_recorded": 0,
            "human_cohort_completed": False,
            "status": "PENDING_SUPERVISED_PILOT",
            "mean_immediate_gain": None,
            "delayed_retention_pass_rate": None,
            "causal_claim_prohibited": True,
        }

    real_obs = [o for o in observations if not o.is_synthetic]
    safeguard_failures = 0
    gains: List[float] = []
    ret_passes = 0

    for obs in observations:
        chk = validate_pilot_participant_safeguards(
            is_synthetic=obs.is_synthetic,
            parent_acknowledged=obs.parent_acknowledged,
            voluntary_participation_confirmed=obs.voluntary_confirmed,
            adult_supervision_present=obs.adult_supervised,
        )
        if not chk["eligible"]:
            safeguard_failures += 1
        gains.append(obs.immediate_post_score - obs.baseline_score)
        if obs.delayed_retention_passed:
            ret_passes += 1

    human_completed = len(real_obs) > 0 and safeguard_failures == 0
    return {
        "cohort_runs_recorded": len(observations),
        "human_participants_count": len(real_obs),
        "safeguard_failures": safeguard_failures,
        "human_cohort_completed": human_completed,
        "status": "SUPERVISED_PILOT_RECORDED" if human_completed else "SYNTHETIC_PREPARATION_ONLY",
        "mean_immediate_gain": round(sum(gains) / float(len(gains)), 3),
        "delayed_retention_pass_rate": round(ret_passes / float(len(observations)), 3),
        "incidents_reported": sum(1 for o in observations if o.incident_reported),
        "causal_claim_prohibited": True,
        "limitation": "Descriptive pilot telemetry only; causal conclusions prohibited.",
    }


# ============================================================================
# 5. Release Evidence Dashboard (10 Categories)
# ============================================================================


RELEASE_CATEGORY_STATES = ("Verified", "Partially verified", "Pending", "Failed")


class ReleaseEvidenceDashboardBuilder:
    """
    Constructs the Phase V 10-category Evidence Dashboard where each category uses
    strict states (`Verified`, `Partially verified`, `Pending`, `Failed`) linked
    to real verification evidence, and release remains blocked if P0 items are missing.
    """

    @staticmethod
    def build_dashboard(
        *,
        ci_verified: bool,
        backend_verified: bool,
        frontend_verified: bool,
        security_verified: bool,
        curriculum_verified: bool,
        educator_report: Dict[str, Any],
        provider_report: Dict[str, Any],
        android_summary: Dict[str, Any],
        pilot_summary: Dict[str, Any],
        effectiveness_samples_count: int,
    ) -> Dict[str, Any]:
        educator_state = "Verified" if educator_report.get("human_educator_approved") else "Pending"
        provider_state = (
            "Verified"
            if provider_report.get("live_execution_authorized") and not provider_report.get("mock_mode_default", True)
            else "Partially verified"  # mock + failure harness verified; live awaits authorization
        )
        android_state = (
            "Verified"
            if android_summary.get("physical_android_verified")
            else "Partially verified"  # jsdom verified; physical hardware Pending
        )
        pilot_state = (
            "Verified"
            if pilot_summary.get("human_cohort_completed")
            else "Pending"
        )
        effectiveness_state = (
            "Verified"
            if pilot_summary.get("human_cohort_completed") and effectiveness_samples_count > 0
            else ("Partially verified" if effectiveness_samples_count > 0 else "Pending")
        )

        categories: Dict[str, Dict[str, Any]] = {
            "ci_status": {
                "state": "Verified" if ci_verified else "Pending",
                "evidence": ".github/workflows/ci.yml (6 required CI jobs)",
            },
            "backend_test_status": {
                "state": "Verified" if backend_verified else "Failed",
                "evidence": "backend/tests offline Batches 1-3 + PostgreSQL migration gate",
            },
            "frontend_test_status": {
                "state": "Verified" if frontend_verified else "Failed",
                "evidence": "frontend Vitest + tsc --noEmit + vite build + sidepanel build + PWA manifest",
            },
            "security_status": {
                "state": "Verified" if security_verified else "Failed",
                "evidence": "test_phase_v_release_candidate.py + test_account_deletion_security.py + CSRF/Origin/IDOR/PII checks",
            },
            "curriculum_coverage_status": {
                "state": "Verified" if curriculum_verified else "Partially verified",
                "evidence": "AP SSC 1-10, CBSE 1-12, CISCE Pre-School-8 / ICSE 9-10 / ISC 11-12, AP Inter MPC & BiPC",
            },
            "educator_review_status": {
                "state": educator_state,
                "evidence": "docs/EDUCATOR_REVIEW_TEMPLATE.md (8 scenarios x 10 rubric criteria)",
            },
            "provider_status": {
                "state": provider_state,
                "evidence": "Mock mode & 12 failure modes verified; live Gemini/Gnani awaits authorization",
            },
            "android_status": {
                "state": android_state,
                "evidence": "jsdom + PWA manifest verified; real Android hardware AND-01..AND-14 Pending",
            },
            "pilot_status": {
                "state": pilot_state,
                "evidence": "docs/SUPERVISED_PILOT_PROTOCOL.md (synthetic readiness only until supervised cohort executes)",
            },
            "learning_effectiveness_status": {
                "state": effectiveness_state,
                "evidence": "Phase J longitudinal + non-identical transfer probes (non-causal synthetic trajectories)",
            },
        }

        mandatory_p0_satisfied = (
            educator_state == "Verified"
            and provider_state == "Verified"
            and android_state == "Verified"
            and ci_verified
            and backend_verified
            and frontend_verified
            and security_verified
        )

        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "overall_release_status": (
                "RELEASE_CANDIDATE_APPROVED"
                if mandatory_p0_satisfied
                else "BLOCKED_PENDING_P0_EVIDENCE"
            ),
            "ready_for_production_deployment": False,
            "categories": categories,
            "release_blockers": [dict(b) for b in DEFAULT_PRIORITIZED_BLOCKERS],
        }
