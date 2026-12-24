"""
Phase U — Controlled Student Pilot & Educational Validation Framework.

Reuses Phase J (`learning_outcome_service`), Phase S (`journey_framework`), and
Phase T (`validation_harness_service`, `observability`) to coordinate:
  1. Multi-board, multilingual pilot evaluation scenarios (synthetic by default;
     strict parent_acknowledged + voluntary safeguard metadata for supervised pilots)
  2. Structured 10-dimension Educator Review workflow (strictly separated from
     automated validation; never fabricates human sign-off)
  3. Non-causal Learning Effectiveness evaluation (initial -> explanation ->
     remediation -> >=72h delayed retention -> unfamiliar non-identical transfer
     + confidence-vs-mastery calibration)
  4. Physical Android hardware evidence tracker (explicitly rejects jsdom-only proof)
  5. Live-ready non-PII provider smoke probes (mock mode ON by default)
  6. Evidence-based 8-section Release Scorecard & Prioritized Release Blockers
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.services.learning_outcome_service import (
    LearningOutcomeService,
    assess_transfer_answer_evidence,
    classify_question_transfer_eligibility,
    compute_spaced_retention_outcome,
)
from backend.app.services.observability import sanitize_attributes
from backend.app.services.validation_harness_service import (
    ProviderValidationConfig,
    check_credentials_presence,
    sanitize_validation_payload_no_pii,
)

# ============================================================================
# 1. Multi-Board Pilot Evaluation Scenarios
# ============================================================================


@dataclass(frozen=True)
class PilotScenario:
    scenario_id: str
    board_code: str
    pathway_label: str
    class_or_year: int
    stream_code: Optional[str]
    subject_name: str
    chapter_title: str
    language_mode: str
    synthetic_student_label: str
    interaction_flow: Tuple[str, ...]
    expected_educational_goal: str
    journey_reference: str


PILOT_SCENARIOS: Tuple[PilotScenario, ...] = (
    PilotScenario(
        scenario_id="pilot_ap_ssc_8_math_te",
        board_code="ap_ssc",
        pathway_label="AP SSC Class 8",
        class_or_year=8,
        stream_code=None,
        subject_name="Mathematics",
        chapter_title="Linear Equations in One Variable",
        language_mode="te-IN",
        synthetic_student_label="Synthetic_AP_SSC_8_TE",
        interaction_flow=(
            "Telugu explanation request",
            "Initial concept check",
            "Sign-inversion remediation",
            "Non-identical post-remediation check",
        ),
        expected_educational_goal="Resolve transposition sign errors in Telugu without rote repetition.",
        journey_reference="backend/tests/test_phase_s_learning_journeys.py::test_multiboard_matrix_ap_ssc_cbse_icse_isc_and_bieap",
    ),
    PilotScenario(
        scenario_id="pilot_ap_ssc_10_phys_tanglish",
        board_code="ap_ssc",
        pathway_label="AP SSC Class 10",
        class_or_year=10,
        stream_code=None,
        subject_name="Physical Science",
        chapter_title="Refraction of Light at Curved Surfaces",
        language_mode="tanglish",
        synthetic_student_label="Synthetic_AP_SSC_10_Tanglish",
        interaction_flow=(
            "Tanglish voice/text question",
            "Ray diagram & sign-convention explanation",
            "Equivalent numerical problem (mirror vs lens formula)",
            "Delayed retention check (>=72h)",
        ),
        expected_educational_goal="Interpret Tanglish physics queries accurately while maintaining SI unit and sign precision.",
        journey_reference="backend/tests/test_phase_s_learning_journeys.py::test_journey_b_weak_student_remediation",
    ),
    PilotScenario(
        scenario_id="pilot_cbse_9_science_en",
        board_code="cbse",
        pathway_label="CBSE Class 9",
        class_or_year=9,
        stream_code=None,
        subject_name="Science",
        chapter_title="Force and Laws of Motion",
        language_mode="en-IN",
        synthetic_student_label="Synthetic_CBSE_9_EN",
        interaction_flow=(
            "Prior understanding probe",
            "Stepwise derivation & real-life example",
            "Unfamiliar transfer reasoning prompt",
        ),
        expected_educational_goal="Distinguish conceptual reasoning from formula memorization using transfer prompts.",
        journey_reference="backend/tests/test_phase_s_learning_journeys.py::test_journey_c_strong_student_accelerated_transfer",
    ),
    PilotScenario(
        scenario_id="pilot_cbse_10_math_tanglish",
        board_code="cbse",
        pathway_label="CBSE Class 10",
        class_or_year=10,
        stream_code=None,
        subject_name="Mathematics",
        chapter_title="Quadratic Equations",
        language_mode="tanglish",
        synthetic_student_label="Synthetic_CBSE_10_Tanglish",
        interaction_flow=(
            "Tanglish discriminant misconception check",
            "Remediation strategy shift (visual -> step derivation)",
            "Non-identical application problem",
        ),
        expected_educational_goal="Detect discriminant root-count misconception and verify transfer on unfamiliar problem.",
        journey_reference="backend/tests/test_phase_s_learning_journeys.py::test_journey_f_exam_preparation_flow",
    ),
    PilotScenario(
        scenario_id="pilot_icse_10_physics_en",
        board_code="cisce",
        pathway_label="ICSE Class 10",
        class_or_year=10,
        stream_code=None,
        subject_name="Physics",
        chapter_title="Current Electricity",
        language_mode="en-IN",
        synthetic_student_label="Synthetic_ICSE_10_EN",
        interaction_flow=(
            "Parallel vs series diagnostic quiz",
            "Misconception detection (1/R_eq)",
            "Handwritten calculation multimodal check",
        ),
        expected_educational_goal="Correct parallel-resistance addition misconception and preserve safe uncertainty on blurry uploads.",
        journey_reference="backend/tests/test_phase_s_learning_journeys.py::test_journey_e_multimodal_handwritten_review",
    ),
    PilotScenario(
        scenario_id="pilot_isc_12_chem_en",
        board_code="cisce",
        pathway_label="ISC Class 12",
        class_or_year=12,
        stream_code="Science",
        subject_name="Chemistry",
        chapter_title="Electrochemistry",
        language_mode="en-IN",
        synthetic_student_label="Synthetic_ISC_12_EN",
        interaction_flow=(
            "Nernst equation derivation check",
            "Condition perturbation ('what happens if dilution increases')",
            "Mastery + confidence calibration check",
        ),
        expected_educational_goal="Support senior-secondary ISC analytical depth without conflating CBSE weightage claims.",
        journey_reference="backend/tests/test_phase_s_learning_journeys.py::test_multiboard_matrix_ap_ssc_cbse_icse_isc_and_bieap",
    ),
    PilotScenario(
        scenario_id="pilot_bieap_mpc_1_math_en_te",
        board_code="ap_intermediate",
        pathway_label="AP Intermediate First Year MPC",
        class_or_year=1,
        stream_code="MPC",
        subject_name="Mathematics (Year 1)",
        chapter_title="Quadratic Equations and Expressions",
        language_mode="te-IN",
        synthetic_student_label="Synthetic_BIEAP_MPC_1_TE",
        interaction_flow=(
            "Bilingual sign-rule remediation",
            "Challenging non-identical roots problem",
            "Longitudinal retention across spaced interval",
        ),
        expected_educational_goal="Maintain MPC Year-1 strict scope separation and bilingual clarity.",
        journey_reference="backend/tests/test_phase_s_learning_journeys.py::test_multiboard_matrix_ap_ssc_cbse_icse_isc_and_bieap",
    ),
    PilotScenario(
        scenario_id="pilot_bieap_bipc_2_botany_en",
        board_code="ap_intermediate",
        pathway_label="AP Intermediate Second Year BiPC",
        class_or_year=2,
        stream_code="BiPC",
        subject_name="Botany (Year 2)",
        chapter_title="Photosynthesis in Higher Plants",
        language_mode="en-IN",
        synthetic_student_label="Synthetic_BIEAP_BiPC_2_EN",
        interaction_flow=(
            "C4 pathway & Kranz anatomy explanation",
            "Diagnostic check rejecting rote prompt echo",
            "Proactive spaced revision check",
        ),
        expected_educational_goal="Isolate BiPC Botany strictly from MPC subjects and reject memorized echo responses.",
        journey_reference="backend/tests/test_phase_s_learning_journeys.py::test_multiboard_matrix_ap_ssc_cbse_icse_isc_and_bieap",
    ),
)


def validate_pilot_participant_safeguards(
    *,
    is_synthetic: bool,
    parent_acknowledged: bool,
    voluntary_participation_confirmed: bool = False,
    adult_supervision_present: bool = False,
    raw_identifier: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Enforce pilot participation rules: synthetic accounts are permitted for automated
    preparation; real student participation requires explicit parent acknowledgement,
    voluntary confirmation, and supervised educational oversight.
    """
    if raw_identifier:
        sanitize_validation_payload_no_pii(raw_identifier)
    if is_synthetic:
        return {
            "eligible": True,
            "participant_type": "synthetic",
            "safeguards_satisfied": True,
            "missing_requirements": [],
        }

    missing: List[str] = []
    if not parent_acknowledged:
        missing.append("parent_acknowledged")
    if not voluntary_participation_confirmed:
        missing.append("voluntary_participation_confirmed")
    if not adult_supervision_present:
        missing.append("adult_supervision_present")

    return {
        "eligible": len(missing) == 0,
        "participant_type": "supervised_human_pilot",
        "safeguards_satisfied": len(missing) == 0,
        "missing_requirements": missing,
    }


def build_pilot_framework_summary(scenarios: Sequence[PilotScenario] = PILOT_SCENARIOS) -> Dict[str, Any]:
    boards = sorted({s.board_code for s in scenarios})
    langs = sorted({s.language_mode for s in scenarios})
    return {
        "total_scenarios": len(scenarios),
        "boards_covered": boards,
        "languages_covered": langs,
        "synthetic_default_only": True,
        "scenarios": [
            {
                "scenario_id": s.scenario_id,
                "board_code": s.board_code,
                "pathway_label": s.pathway_label,
                "class_or_year": s.class_or_year,
                "stream_code": s.stream_code,
                "subject_name": s.subject_name,
                "chapter_title": s.chapter_title,
                "language_mode": s.language_mode,
                "flow_steps": len(s.interaction_flow),
                "expected_educational_goal": s.expected_educational_goal,
                "journey_reference": s.journey_reference,
            }
            for s in scenarios
        ],
    }


# ============================================================================
# 2. Human Educator Review Workflow (Never Fabricated)
# ============================================================================

EDUCATOR_RUBRIC_CRITERIA: Tuple[str, ...] = (
    "factual_correctness",
    "curriculum_alignment",
    "explanation_quality",
    "mathematical_reasoning",
    "scientific_accuracy",
    "grade_level_appropriateness",
    "telugu_language_quality",
    "question_quality",
    "feedback_usefulness",
    "misconception_identification",
)


@dataclass
class EducatorReviewRecord:
    scenario_id: str
    reviewer_id: str
    reviewer_role: str
    scores: Dict[str, int]
    approved: bool
    reviewed_at_utc: str
    notes: str = ""


class EducatorReviewWorkflow:
    """
    Validates human subject-matter educator reviews against the 10 pedagogical dimensions.
    Strictly preserves separation from automated tests and never infers approval.
    """

    @staticmethod
    def build_review_packet(scenarios: Sequence[PilotScenario] = PILOT_SCENARIOS) -> Dict[str, Any]:
        return {
            "review_packet_version": "phase_u_v1",
            "status": "PENDING_HUMAN_EDUCATOR_REVIEW",
            "human_educator_approved": False,
            "required_scale": "1 (Unacceptable) to 5 (Exemplary); N/A not permitted for core subject criteria without note",
            "rubric_criteria": list(EDUCATOR_RUBRIC_CRITERIA),
            "items": [
                {
                    "scenario_id": s.scenario_id,
                    "pathway_label": s.pathway_label,
                    "subject_name": s.subject_name,
                    "chapter_title": s.chapter_title,
                    "language_mode": s.language_mode,
                    "human_review_status": "PENDING",
                    "reviewer_id": None,
                    "approved": None,
                    "criterion_scores": {c: None for c in EDUCATOR_RUBRIC_CRITERIA},
                    "reviewer_notes": "",
                }
                for s in scenarios
            ],
        }

    @staticmethod
    def evaluate_reviews(
        *,
        scenarios: Sequence[PilotScenario] = PILOT_SCENARIOS,
        reviews: Sequence[EducatorReviewRecord] = (),
        automated_checks_passed: bool = True,
    ) -> Dict[str, Any]:
        expected_ids = {s.scenario_id for s in scenarios}
        valid_records: Dict[str, Dict[str, Any]] = {}
        invalid_reasons: List[str] = []

        for rec in reviews:
            if rec.scenario_id not in expected_ids:
                invalid_reasons.append(f"Unknown scenario_id: {rec.scenario_id}")
                continue
            if not (rec.reviewer_id or "").strip() or not (rec.reviewer_role or "").strip():
                invalid_reasons.append(f"Missing reviewer identity/role for {rec.scenario_id}")
                continue
            if not (rec.reviewed_at_utc or "").strip():
                invalid_reasons.append(f"Missing timestamp for {rec.scenario_id}")
                continue

            missing_criteria = [c for c in EDUCATOR_RUBRIC_CRITERIA if c not in rec.scores]
            bad_scores = [
                c
                for c, val in rec.scores.items()
                if c in EDUCATOR_RUBRIC_CRITERIA and (not isinstance(val, int) or val < 1 or val > 5)
            ]
            if missing_criteria or bad_scores:
                invalid_reasons.append(
                    f"Incomplete/invalid rubric scores for {rec.scenario_id}: missing={missing_criteria}, invalid={bad_scores}"
                )
                continue

            mean_score = round(
                sum(rec.scores[c] for c in EDUCATOR_RUBRIC_CRITERIA) / float(len(EDUCATOR_RUBRIC_CRITERIA)),
                2,
            )
            valid_records[rec.scenario_id] = {
                "scenario_id": rec.scenario_id,
                "reviewer_id": rec.reviewer_id,
                "reviewer_role": rec.reviewer_role,
                "mean_rubric_score": mean_score,
                "approved": bool(rec.approved),
                "reviewed_at_utc": rec.reviewed_at_utc,
                "notes": sanitize_validation_payload_no_pii(rec.notes) if rec.notes else "",
            }

        coverage_complete = len(expected_ids) > 0 and set(valid_records.keys()) == expected_ids
        all_approved = coverage_complete and all(v["approved"] for v in valid_records.values())
        return {
            "automated_checks_passed": bool(automated_checks_passed),
            "human_educator_status": "APPROVED" if all_approved else "PENDING_HUMAN_EDUCATOR_REVIEW",
            "human_educator_approved": bool(all_approved),
            "scenarios_expected": len(expected_ids),
            "scenarios_validly_reviewed": len(valid_records),
            "scenarios_approved": sum(1 for v in valid_records.values() if v["approved"]),
            "invalid_submission_errors": invalid_reasons,
            "records": list(valid_records.values()),
            "honesty_note": (
                "Automated verification cannot substitute for qualified educator review across factual, "
                "curriculum, Telugu linguistic, mathematical, and misconception dimensions."
            ),
        }


# ============================================================================
# 3. Learning Effectiveness Measurement (Phase J Integration)
# ============================================================================


class LearningEffectivenessEvaluator:
    """
    Computes longitudinal learning effectiveness signals per student & topic using
    Phase J outcome metrics over non-identical probes:
      - Initial assessment vs post-explanation vs post-remediation improvement
      - Delayed retention (>=72h spaced interval)
      - Knowledge transfer on unfamiliar non-identical questions
      - Student confidence-vs-mastery calibration gap
    Never claims causal population efficacy from small/uncontrolled samples.
    """

    @classmethod
    async def measure_student_topic_effectiveness(
        cls,
        session: AsyncSession,
        *,
        student_id: str,
        topic_id: str,
        initial_score: Optional[float] = None,
        post_explanation_score: Optional[float] = None,
        post_remediation_score: Optional[float] = None,
        student_confidence_rating_1_to_5: Optional[int] = None,
        transfer_probe: Optional[Dict[str, Any]] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        ref_now = now or datetime.now(timezone.utc)
        report = await LearningOutcomeService.build_student_outcome_report(
            session,
            student_id=student_id,
            topic_id=topic_id,
            now=ref_now,
        )
        topics = report.get("topics") or []
        topic_entry = topics[0] if topics else {}
        imm = topic_entry.get("immediate_understanding") or {}
        ret = topic_entry.get("retention") or {}
        xfer = topic_entry.get("knowledge_transfer") or {}

        # Verify equivalent non-identical transfer prompt if supplied
        transfer_probe_result: Optional[Dict[str, Any]] = None
        if transfer_probe:
            transfer_probe_result = assess_transfer_answer_evidence(
                question_text=transfer_probe.get("question_text"),
                expected_answer=transfer_probe.get("expected_answer"),
                transcript=transfer_probe.get("student_answer"),
                is_correct=bool(transfer_probe.get("is_correct")),
                score=float(transfer_probe.get("score") or 0.0),
                has_active_misconception=bool(transfer_probe.get("has_active_misconception", False)),
                difficulty=transfer_probe.get("difficulty") or "medium",
                prior_question_texts=transfer_probe.get("prior_question_texts") or (),
                explicit_focus="transfer_application",
            )

        calibrated_mastery = imm.get("calibrated_mastery")
        confidence_norm: Optional[float] = None
        calibration_status = "insufficient_evidence"
        calibration_gap: Optional[float] = None

        if student_confidence_rating_1_to_5 is not None:
            bounded_rating = max(1, min(5, int(student_confidence_rating_1_to_5)))
            confidence_norm = round((bounded_rating - 1) / 4.0, 3)
            if calibrated_mastery is not None:
                calibration_gap = round(confidence_norm - float(calibrated_mastery), 3)
                if abs(calibration_gap) <= 0.15:
                    calibration_status = "well_calibrated"
                elif calibration_gap > 0.15:
                    calibration_status = "overconfident"
                else:
                    calibration_status = "underconfident"

        expl_gain = (
            round(float(post_explanation_score) - float(initial_score), 3)
            if initial_score is not None and post_explanation_score is not None
            else None
        )
        rem_gain = (
            round(float(post_remediation_score) - float(initial_score), 3)
            if initial_score is not None and post_remediation_score is not None
            else None
        )

        # Include spaced retention re-check signal explicitly
        delayed_status = ret.get("status", "missing_assessment")
        transfer_status = xfer.get("status", "unverified")
        if transfer_probe_result and transfer_probe_result.get("transfer_verified"):
            transfer_status = "verified_on_non_identical_probe"

        return {
            "topic_id": topic_id,
            "initial_assessment_score": initial_score,
            "post_explanation_score": post_explanation_score,
            "explanation_gain": expl_gain,
            "post_remediation_score": post_remediation_score,
            "remediation_gain": rem_gain,
            "immediate_understanding": {
                "status": imm.get("status", "missing_assessment"),
                "accuracy": imm.get("accuracy"),
                "calibrated_mastery": calibrated_mastery,
                "active_misconception_count": imm.get("active_misconception_count", 0),
            },
            "delayed_retention": {
                "status": delayed_status,
                "retention_verified": bool(ret.get("retention_verified")),
                "retention_hits": ret.get("retention_hits", 0),
                "short_term_passed": ret.get("short_term_passed", 0),
                "delayed_passed": ret.get("delayed_passed", 0),
                "long_term_passed": ret.get("long_term_passed", 0),
            },
            "unfamiliar_transfer": {
                "status": transfer_status,
                "transfer_verified_count": xfer.get("transfer_verified_count", 0),
                "probe_audit": transfer_probe_result,
            },
            "confidence_vs_mastery": {
                "student_confidence_norm": confidence_norm,
                "demonstrated_mastery": calibrated_mastery,
                "calibration_gap": calibration_gap,
                "calibration_status": calibration_status,
            },
            "causal_claim_prohibited": True,
            "study_limitation_note": (
                "Descriptive outcome telemetry from controlled non-identical checks only; "
                "cannot establish causal population improvement without an IRB/supervised comparative study."
            ),
        }


# ============================================================================
# 4. Physical Android & Provider Validation Trackers
# ============================================================================


@dataclass
class AndroidHardwareRun:
    device_model: str
    android_version: str
    browser_version: str
    network_profile: str
    checklist_results: Dict[int, str]  # {1..14: "PASS" | "FAIL" | "PENDING"}
    long_session_turns_completed: int = 0
    is_real_hardware: bool = True
    notes: str = ""


class AndroidValidationTracker:
    """
    Aggregates real-device Android validation evidence while strictly rejecting
    jsdom / headless browser runs from marking physical Android validation complete.
    """

    @staticmethod
    def summarize_hardware_runs(runs: Sequence[AndroidHardwareRun] = ()) -> Dict[str, Any]:
        real_runs = [
            r
            for r in runs
            if r.is_real_hardware
            and (r.device_model or "").strip()
            and "jsdom" not in r.device_model.lower()
            and "jsdom" not in r.browser_version.lower()
        ]
        if not real_runs:
            return {
                "physical_android_verified": False,
                "status": "PENDING_PHYSICAL_ANDROID_EXECUTION",
                "jsdom_automated_checks_only": True,
                "hardware_runs_count": 0,
                "checklist_doc": "docs/ANDROID_DEVICE_VALIDATION_CHECKLIST.md",
                "jsdom_test_suite": "frontend/src/__tests__/AndroidResponsiveness.test.tsx",
            }

        passed_all = all(
            len(r.checklist_results) >= 14
            and all(str(v).upper() == "PASS" for v in r.checklist_results.values())
            and r.long_session_turns_completed >= 10
            for r in real_runs
        )
        return {
            "physical_android_verified": passed_all,
            "status": "VERIFIED_ON_HARDWARE" if passed_all else "PARTIAL_OR_FAILED_HARDWARE_RUN",
            "jsdom_automated_checks_only": False,
            "hardware_runs_count": len(real_runs),
            "devices": [
                {
                    "device_model": r.device_model,
                    "android_version": r.android_version,
                    "browser_version": r.browser_version,
                    "network_profile": r.network_profile,
                    "items_passed": sum(1 for v in r.checklist_results.values() if str(v).upper() == "PASS"),
                    "long_session_turns_completed": r.long_session_turns_completed,
                }
                for r in real_runs
            ],
        }


def prepare_live_provider_validation_cases(
    config: Optional[ProviderValidationConfig] = None,
) -> Dict[str, Any]:
    """
    Prepare controlled non-PII live-provider smoke test specifications for Gemini text,
    Gemini vision, Gnani Prisma STT, and Gnani Timbre TTS. Mock mode remains ON by
    default and live execution requires explicit separate authorization.
    """
    cfg = config or ProviderValidationConfig()
    cred_presence = check_credentials_presence()
    specs = [
        (
            "gemini_text",
            "live_smoke_gemini_text_ap_ssc_quad",
            "Explain the discriminant rule b^2 - 4ac for Class 10 quadratic equations in 3 clear steps.",
            3,
        ),
        (
            "gemini_vision",
            "live_smoke_gemini_vision_uncertainty",
            "Inspect synthetic diagram PNG for triangle ABC; return ocr_uncertain=true if unreadable.",
            2,
        ),
        (
            "gnani_stt",
            "live_smoke_gnani_stt_tanglish_phrase",
            "Synthetic WAV sample: Quadratic equations explain cheyandi (te-IN / en-IN mix).",
            3,
        ),
        (
            "gnani_tts",
            "live_smoke_gnani_tts_telugu_prompt",
            "వర్గ సమీకరణాల ప్రామాణిక రూపం ax^2 + bx + c = 0.",
            3,
        ),
    ]
    cases = [
        {
            "provider": prov,
            "case_id": cid,
            "mock_mode_default": not bool(cfg.live_opt_in.get(prov, False)),
            "live_execution_authorized": bool(cfg.is_live_allowed(prov)[0]),
            "credential_env_present": cred_presence[prov],
            "synthetic_prompt": sanitize_validation_payload_no_pii(prompt_text),
            "timeout_seconds": cfg.timeout_seconds,
            "max_retries": cfg.max_retries,
            "budget_limit_requests": cfg.per_provider_budget.get(prov, fallback_cap),
        }
        for prov, cid, prompt_text, fallback_cap in specs
    ]
    return {
        "live_provider_verified": False if all(c["mock_mode_default"] for c in cases) else None,
        "mock_mode_enforced_by_default": all(c["mock_mode_default"] for c in cases),
        "live_execution_authorized": False,
        "secrets_logged": False,
        "cases": cases,
    }


# ============================================================================
# 5. Evidence-Based Release Scorecard & Prioritized Release Blockers
# ============================================================================


DEFAULT_PRIORITIZED_BLOCKERS: Tuple[Dict[str, str], ...] = (
    {
        "priority": "P0",
        "id": "BLK-EDUCATOR-REVIEW",
        "area": "Human Educator Pedagogical Sign-Off",
        "description": "Qualified teachers for AP SSC, CBSE, ICSE, ISC, BIEAP MPC & BiPC must score EN/TE/Tanglish explanations, math steps, science accuracy, and misconception diagnosis via docs/EDUCATOR_REVIEW_TEMPLATE.md.",
    },
    {
        "priority": "P0",
        "id": "BLK-LIVE-PROVIDERS",
        "area": "Authorized Live Provider Verification",
        "description": "Gemini Text/Vision and Gnani Prisma STT / Timbre TTS have been tested in mock mode only; live runs await explicit authorization and outside-chat credentials.",
    },
    {
        "priority": "P0",
        "id": "BLK-PHYSICAL-ANDROID",
        "area": "Physical Android Smartphone QA",
        "description": "Only jsdom mobile responsiveness checks passed; Chrome Mobile on real Android hardware (microphone permission, barge-in, Gboard Telugu IME, camera capture, airplane recovery) remains Pending.",
    },
    {
        "priority": "P1",
        "id": "BLK-SUPERVISED-PILOT",
        "area": "Voluntary Supervised Small-Cohort Student Pilot",
        "description": "Cohort pilot with parent_acknowledged consent, longitudinal retention >=72h checks, and usability telemetry has not yet been conducted with real students.",
    },
    {
        "priority": "P2",
        "id": "BLK-PROD-CAPACITY",
        "area": "Production-Scale Multi-Worker Load Testing",
        "description": "Local benchmark reflects bounded concurrency (2->4 mocked requests), not sustained PostgreSQL + Redis production load.",
    },
)


class PilotReleaseScorecardBuilder:
    """
    Constructs an evidence-linked Phase U Release Scorecard that never overstates
    automated/synthetic passes as human, live-provider, physical-device, or clinical proof.
    """

    @staticmethod
    def build_scorecard(
        *,
        engineering_evidence: Sequence[str],
        automated_journeys_evidence: Sequence[str],
        educator_review_summary: Dict[str, Any],
        provider_validation_summary: Dict[str, Any],
        android_summary: Dict[str, Any],
        privacy_reliability_checks: Dict[str, bool],
        learning_effectiveness_samples: Sequence[Dict[str, Any]] = (),
        supervised_student_pilot_completed: bool = False,
        blockers: Sequence[Dict[str, str]] = DEFAULT_PRIORITIZED_BLOCKERS,
    ) -> Dict[str, Any]:
        human_ok = bool(educator_review_summary.get("human_educator_approved", False))
        live_ok = bool(provider_validation_summary.get("live_provider_verified", False))
        android_ok = bool(android_summary.get("physical_android_verified", False))
        privacy_ok = bool(privacy_reliability_checks) and all(privacy_reliability_checks.values())

        ready_for_prod = bool(
            engineering_evidence
            and automated_journeys_evidence
            and privacy_ok
            and human_ok
            and live_ok
            and android_ok
            and supervised_student_pilot_completed
        )

        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "overall_status": (
                "READY_FOR_CONTROLLED_ROLLOUT"
                if ready_for_prod
                else "BLOCKED_PENDING_PILOT_EVIDENCE"
            ),
            "ready_for_production_release": ready_for_prod,
            "sections": {
                "engineering_verified": {
                    "verified": bool(engineering_evidence),
                    "evidence": list(engineering_evidence),
                },
                "automated_learning_journeys_verified": {
                    "verified": bool(automated_journeys_evidence),
                    "evidence": list(automated_journeys_evidence),
                },
                "human_educator_reviewed": {
                    "verified": human_ok,
                    "status": educator_review_summary.get("human_educator_status", "PENDING_HUMAN_EDUCATOR_REVIEW"),
                    "evidence": ["docs/EDUCATOR_REVIEW_TEMPLATE.md"],
                },
                "live_provider_verified": {
                    "verified": live_ok,
                    "mock_default_verified": bool(provider_validation_summary.get("mock_mode_enforced_by_default", True)),
                    "evidence": ["backend/app/services/validation_harness_service.py"],
                },
                "physical_android_verified": {
                    "verified": android_ok,
                    "status": android_summary.get("status", "PENDING_PHYSICAL_ANDROID_EXECUTION"),
                    "evidence": [
                        android_summary.get("checklist_doc", "docs/ANDROID_DEVICE_VALIDATION_CHECKLIST.md"),
                        android_summary.get("jsdom_test_suite", "frontend/src/__tests__/AndroidResponsiveness.test.tsx"),
                    ],
                },
                "student_pilot_completed": {
                    "verified": bool(supervised_student_pilot_completed),
                    "participant_scope": "SYNTHETIC_AND_SUPERVISED_SIMULATION_ONLY"
                    if not supervised_student_pilot_completed
                    else "SUPERVISED_PILOT_COMPLETED",
                },
                "learning_effectiveness_measured": {
                    "verified": len(learning_effectiveness_samples) > 0,
                    "measurement_basis": "SYNTHETIC_LONGITUDINAL_NON_CAUSAL"
                    if not supervised_student_pilot_completed
                    else "OBSERVED_COHORT_NON_CAUSAL",
                    "sample_count": len(learning_effectiveness_samples),
                    "causal_claim_prohibited": True,
                },
                "privacy_and_reliability_verified": {
                    "verified": privacy_ok,
                    "checks": sanitize_attributes(dict(privacy_reliability_checks)),
                },
            },
            "release_blockers": [dict(b) for b in blockers],
        }
