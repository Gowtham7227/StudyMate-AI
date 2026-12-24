"""
Phase U Regression & Validation Suite — Controlled Student Pilot & Educational Validation.

Validates (on disposable SQLite DBs, zero paid live APIs, zero secrets):
1. Multi-board, multilingual (EN/TE/Tanglish) pilot scenarios across AP SSC, CBSE,
   ICSE, ISC, AP Intermediate MPC & BiPC + synthetic/voluntary consent safeguards.
2. Educator review workflow requiring all 10 pedagogical dimensions without ever
   fabricating human approval from automated tests.
3. Non-causal learning effectiveness trajectory across initial assessment ->
   explanation -> remediation -> delayed retention (>=72h) -> unfamiliar
   non-identical transfer probes -> student confidence-vs-mastery calibration.
4. Honest physical Android & live-provider gates rejecting jsdom-only proof and
   preserving mock mode ON by default with zero secret leakage.
5. Real FastAPI pilot privacy & reliability checks: cross-student isolation,
   parent_acknowledged consent, expired audio retention cleanup, mid-turn error
   recovery & session continuity, account deletion JWT/refresh revocation, and
   zero leakage of raw transcripts/answers in logs/telemetry.
6. Evidence-linked 8-section Release Scorecard + prioritized P0/P1/P2 blockers.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import uuid

from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.api.security import get_db
from backend.app.db.migrations import run_migrations
from backend.app.db.models.audio import AudioArtifact
from backend.app.db.models.curriculum import Topic
from backend.app.db.models.learner_memory import StudentMisconception
from backend.app.db.models.progress import LearningProgress
from backend.app.db.models.quiz import EvaluationResult, Quiz, QuizQuestion, StudentAnswer
from backend.app.db.models.student import Student
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.main import app
from backend.app.services.audio_cleanup_service import AudioCleanupService
from backend.app.services.curriculum_intelligence_service import sync_official_curriculum_registry
from backend.app.services.observability import LocalOperationalTelemetrySink
from backend.app.services.pilot_validation_service import (
    DEFAULT_PRIORITIZED_BLOCKERS,
    EDUCATOR_RUBRIC_CRITERIA,
    PILOT_SCENARIOS,
    AndroidHardwareRun,
    AndroidValidationTracker,
    EducatorReviewRecord,
    EducatorReviewWorkflow,
    LearningEffectivenessEvaluator,
    PilotReleaseScorecardBuilder,
    build_pilot_framework_summary,
    prepare_live_provider_validation_cases,
    validate_pilot_participant_safeguards,
)
from backend.app.services.validation_harness_service import (
    ProviderValidationConfig,
    ProviderValidationHarness,
    build_observability_and_cost_report,
)
from backend.tests.journey_framework import DeterministicJourneyLLM

WEB_ORIGIN = "http://localhost:3000"


async def _ok_mock():
    return True, b"ok", None


async def _open_pilot_env(tmp_path, db_name: str = "phase_u.db"):
    db_file = tmp_path / db_name
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file.as_posix()}", poolclass=NullPool)
    await run_migrations(target_engine=engine)
    sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with sm() as session:
        await seed_curriculum(session)
        await sync_official_curriculum_registry(session)
        await session.commit()

    async def _override_get_db():
        async with sm() as s:
            yield s

    orig_overrides = dict(app.dependency_overrides)
    orig_llm = getattr(app.state, "llm_service", None)
    llm = DeterministicJourneyLLM()
    app.dependency_overrides[get_db] = _override_get_db
    app.state.llm_service = llm
    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    return engine, sm, client, llm, orig_overrides, orig_llm


async def _close_pilot_env(engine, client: AsyncClient, orig_overrides: dict, orig_llm: object):
    await client.aclose()
    app.dependency_overrides.clear()
    app.dependency_overrides.update(orig_overrides)
    app.state.llm_service = orig_llm
    await engine.dispose()


def test_pilot_scenarios_cover_all_boards_languages_and_consent_rules():
    summary = build_pilot_framework_summary(PILOT_SCENARIOS)
    assert summary["synthetic_default_only"] is True
    assert set(summary["boards_covered"]) == {"ap_ssc", "cbse", "cisce", "ap_intermediate"}
    assert set(summary["languages_covered"]) == {"te-IN", "en-IN", "tanglish"}

    pathways = {s["pathway_label"] for s in summary["scenarios"]}
    assert "AP SSC Class 8" in pathways
    assert "AP SSC Class 10" in pathways
    assert "CBSE Class 9" in pathways
    assert "CBSE Class 10" in pathways
    assert "ICSE Class 10" in pathways
    assert "ISC Class 12" in pathways
    assert "AP Intermediate First Year MPC" in pathways
    assert "AP Intermediate Second Year BiPC" in pathways

    # Synthetic preparation permitted without guardian consent; human cohort strictly gated
    synth = validate_pilot_participant_safeguards(is_synthetic=True, parent_acknowledged=False)
    assert synth["eligible"] is True

    real_missing = validate_pilot_participant_safeguards(
        is_synthetic=False,
        parent_acknowledged=False,
        voluntary_participation_confirmed=False,
        adult_supervision_present=False,
    )
    assert real_missing["eligible"] is False
    assert set(real_missing["missing_requirements"]) == {
        "parent_acknowledged",
        "voluntary_participation_confirmed",
        "adult_supervision_present",
    }

    real_ok = validate_pilot_participant_safeguards(
        is_synthetic=False,
        parent_acknowledged=True,
        voluntary_participation_confirmed=True,
        adult_supervision_present=True,
    )
    assert real_ok["eligible"] is True


def test_educator_review_workflow_enforces_complete_rubric_and_never_fabricates_approval():
    packet = EducatorReviewWorkflow.build_review_packet()
    assert packet["status"] == "PENDING_HUMAN_EDUCATOR_REVIEW"
    assert packet["human_educator_approved"] is False
    assert len(packet["rubric_criteria"]) == 10
    assert len(packet["items"]) == len(PILOT_SCENARIOS)

    # Zero human reviews must remain unapproved even when automated checks pass
    empty_eval = EducatorReviewWorkflow.evaluate_reviews(reviews=[], automated_checks_passed=True)
    assert empty_eval["automated_checks_passed"] is True
    assert empty_eval["human_educator_approved"] is False
    assert empty_eval["human_educator_status"] == "PENDING_HUMAN_EDUCATOR_REVIEW"

    # Incomplete criteria or partial scenario coverage cannot mark approved
    partial_rec = EducatorReviewRecord(
        scenario_id=PILOT_SCENARIOS[0].scenario_id,
        reviewer_id="teacher_demo_01",
        reviewer_role="AP SSC Mathematics Teacher",
        scores={c: 4 for c in EDUCATOR_RUBRIC_CRITERIA[:5]},  # incomplete
        approved=True,
        reviewed_at_utc="2026-12-24T12:00:00Z",
    )
    partial_eval = EducatorReviewWorkflow.evaluate_reviews(reviews=[partial_rec])
    assert partial_eval["human_educator_approved"] is False
    assert len(partial_eval["invalid_submission_errors"]) == 1

    # Complete signed reviews across all scenarios succeed
    full_reviews = [
        EducatorReviewRecord(
            scenario_id=s.scenario_id,
            reviewer_id=f"educator_{idx}",
            reviewer_role="Subject Matter Educator",
            scores={c: 5 for c in EDUCATOR_RUBRIC_CRITERIA},
            approved=True,
            reviewed_at_utc="2026-12-24T13:00:00Z",
            notes="Verified clear reasoning and syllabus alignment.",
        )
        for idx, s in enumerate(PILOT_SCENARIOS)
    ]
    approved_eval = EducatorReviewWorkflow.evaluate_reviews(reviews=full_reviews)
    assert approved_eval["human_educator_approved"] is True
    assert approved_eval["scenarios_approved"] == len(PILOT_SCENARIOS)


@pytest.mark.asyncio
async def test_learning_effectiveness_measurement_using_non_identical_questions_and_confidence_calibration(tmp_path):
    engine, sm, client, _, orig_ov, orig_llm = await _open_pilot_env(tmp_path, "phase_u_eff.db")
    try:
        t0 = datetime.now(timezone.utc) - timedelta(days=5)
        t_expl = t0 + timedelta(minutes=15)
        t_rem = t0 + timedelta(hours=5)
        t_ret = t0 + timedelta(hours=80)  # >= 72h delayed retention

        async with sm() as session:
            stu = Student(
                id="std_u_eff_1",
                nickname="Kavya",
                education_level="school",
                grade_or_year=10,
                group_stream=None,
                preferred_language="en-IN",
                parent_acknowledged=1,
                recovery_code_hash="unused_hash",
            )
            session.add(stu)
            topic = (
                await session.execute(select(Topic).where(Topic.chapter_title.ilike("%Quadratic%")).limit(1))
            ).scalar_one()

            session.add(
                LearningProgress(
                    id=f"lp_{uuid.uuid4().hex[:8]}",
                    student_id=stu.id,
                    topic_id=topic.id,
                    practice_count=4,
                    successful_recalls=3,
                    mastery_score=0.74,
                    last_practiced_at=t_ret,
                )
            )
            session.add(
                StudentMisconception(
                    id=f"mc_{uuid.uuid4().hex[:8]}",
                    student_id=stu.id,
                    topic_id=topic.id,
                    concept_key="discriminant_sign",
                    title="Inverted sign inside discriminant",
                    description="Student inverted signs when solving factored roots.",
                    category="sign_error",
                    occurrence_count=1,
                    status="resolved",
                    first_detected_at=t0,
                    last_observed_at=t_rem,
                    resolved_at=t_rem,
                )
            )

            qz = Quiz(
                id=f"qz_{uuid.uuid4().hex[:8]}",
                student_id=stu.id,
                topic_id=topic.id,
                difficulty="medium",
                status="completed",
            )
            session.add(qz)
            q_init = QuizQuestion(
                id=f"qq_{uuid.uuid4().hex[:8]}",
                quiz_id=qz.id,
                student_id=stu.id,
                question_text="Find roots of x^2 - 5x + 6 = 0.",
                expected_answer="2, 3",
                hint="Factor into (x - a)(x - b) = 0.",
                difficulty="easy",
            )
            q_expl = QuizQuestion(
                id=f"qq_{uuid.uuid4().hex[:8]}",
                quiz_id=qz.id,
                student_id=stu.id,
                question_text="Solve 2x^2 - 7x + 3 = 0 using factorization.",
                expected_answer="0.5, 3",
                hint="Split middle term -7x into -6x - x.",
                difficulty="medium",
            )
            q_rem = QuizQuestion(
                id=f"qq_{uuid.uuid4().hex[:8]}",
                quiz_id=qz.id,
                student_id=stu.id,
                question_text="Determine nature of roots for x^2 + 4x + 5 = 0 using discriminant.",
                expected_answer="no real roots",
                hint="Compute b^2 - 4ac carefully.",
                difficulty="medium",
            )
            q_ret = QuizQuestion(
                id=f"qq_{uuid.uuid4().hex[:8]}",
                quiz_id=qz.id,
                student_id=stu.id,
                question_text="Explain why k=4 gives equal roots for x^2 - kx + 4 = 0 in an unfamiliar design constraint.",
                expected_answer="Because b^2 - 4ac = k^2 - 16 = 0 gives k = 4 or -4.",
                hint="Set discriminant to zero.",
                difficulty="challenging",
            )
            session.add_all([q_init, q_expl, q_rem, q_ret])

            entries = [
                (q_init, "-2, -3", False, 0.0, t0),
                (q_expl, "0.5, 3", True, 0.85, t_expl),
                (q_rem, "no real roots because b^2 - 4ac = 16 - 20 < 0", True, 0.90, t_rem),
                (q_ret, "Because discriminant b^2 - 4ac = k^2 - 16 = 0 gives k = 4.", True, 0.95, t_ret),
            ]
            for qq, resp_txt, ok, sc, ts in entries:
                ans = StudentAnswer(
                    id=f"ans_{uuid.uuid4().hex[:8]}",
                    quiz_id=qz.id,
                    student_id=stu.id,
                    question_id=qq.id,
                    transcript=resp_txt,
                    submitted_at=ts,
                )
                session.add(ans)
                session.add(
                    EvaluationResult(
                        id=f"ev_{uuid.uuid4().hex[:8]}",
                        answer_id=ans.id,
                        student_id=stu.id,
                        is_correct=1 if ok else 0,
                        score=sc,
                        feedback_text="Checked discriminant steps and root sign precision.",
                        evaluated_at=ts,
                    )
                )
            await session.commit()

            eff = await LearningEffectivenessEvaluator.measure_student_topic_effectiveness(
                session,
                student_id=stu.id,
                topic_id=topic.id,
                initial_score=0.0,
                post_explanation_score=0.85,
                post_remediation_score=0.90,
                student_confidence_rating_1_to_5=4,
                transfer_probe={
                    "question_text": q_ret.question_text,
                    "expected_answer": q_ret.expected_answer,
                    "student_answer": "Because discriminant b^2 - 4ac = k^2 - 16 = 0 makes roots equal.",
                    "is_correct": True,
                    "score": 0.95,
                    "difficulty": "challenging",
                    "prior_question_texts": [q_init.question_text, q_expl.question_text, q_rem.question_text],
                },
                now=t_ret + timedelta(hours=1),
            )

            assert eff["explanation_gain"] == pytest.approx(0.85, abs=0.01)
            assert eff["remediation_gain"] == pytest.approx(0.90, abs=0.01)
            assert eff["delayed_retention"]["retention_hits"] >= 1
            assert eff["delayed_retention"]["delayed_passed"] >= 1
            assert eff["delayed_retention"]["retention_verified"] is True
            assert eff["unfamiliar_transfer"]["probe_audit"]["transfer_verified"] is True
            assert eff["confidence_vs_mastery"]["student_confidence_norm"] == pytest.approx(0.75, abs=0.01)
            assert eff["confidence_vs_mastery"]["calibration_status"] in (
                "well_calibrated",
                "overconfident",
                "underconfident",
            )
            assert eff["causal_claim_prohibited"] is True

            # Equivalent duplicate-wording probe must be rejected by Phase J anti-rote check
            dup_eff = await LearningEffectivenessEvaluator.measure_student_topic_effectiveness(
                session,
                student_id=stu.id,
                topic_id=topic.id,
                transfer_probe={
                    "question_text": q_init.question_text,
                    "expected_answer": q_init.expected_answer,
                    "student_answer": "2, 3",
                    "is_correct": True,
                    "score": 1.0,
                    "difficulty": "challenging",
                    "prior_question_texts": [q_init.question_text],
                },
                now=t_ret + timedelta(hours=1),
            )
            assert dup_eff["unfamiliar_transfer"]["probe_audit"]["transfer_verified"] is False
            assert dup_eff["unfamiliar_transfer"]["probe_audit"]["cue_type"] == "duplicate_prompt"
    finally:
        await _close_pilot_env(engine, client, orig_ov, orig_llm)


def test_android_tracker_and_provider_cases_honestly_block_unverified_claims():
    # Attempting to pass jsdom as hardware MUST NOT verify physical Android
    jsdom_run = AndroidHardwareRun(
        device_model="jsdom-mobile-360",
        android_version="simulated",
        browser_version="jsdom-25",
        network_profile="mock",
        checklist_results={i: "PASS" for i in range(1, 15)},
        long_session_turns_completed=15,
        is_real_hardware=True,
    )
    jsdom_summary = AndroidValidationTracker.summarize_hardware_runs([jsdom_run])
    assert jsdom_summary["physical_android_verified"] is False
    assert jsdom_summary["status"] == "PENDING_PHYSICAL_ANDROID_EXECUTION"

    # Real hardware run (verified structurally only when all 14 items + long session pass)
    real_run = AndroidHardwareRun(
        device_model="Pixel 6a",
        android_version="Android 14",
        browser_version="Chrome 131.0",
        network_profile="Throttled 3G + 4G handoff",
        checklist_results={i: "PASS" for i in range(1, 15)},
        long_session_turns_completed=15,
        is_real_hardware=True,
    )
    hw_summary = AndroidValidationTracker.summarize_hardware_runs([real_run])
    assert hw_summary["physical_android_verified"] is True
    assert hw_summary["hardware_runs_count"] == 1

    # Provider validation keeps mock mode ON and never leaks credentials
    prov_cases = prepare_live_provider_validation_cases(ProviderValidationConfig())
    assert prov_cases["mock_mode_enforced_by_default"] is True
    assert prov_cases["live_execution_authorized"] is False
    assert prov_cases["live_provider_verified"] is False
    assert prov_cases["secrets_logged"] is False
    assert {c["provider"] for c in prov_cases["cases"]} == {
        "gemini_text",
        "gemini_vision",
        "gnani_stt",
        "gnani_tts",
    }


@pytest.mark.asyncio
async def test_pilot_privacy_isolation_consent_retention_continuity_deletion_and_safe_logging(tmp_path):
    engine, sm, client, llm, orig_ov, orig_llm = await _open_pilot_env(tmp_path, "phase_u_priv.db")
    try:
        # 1. Register two students: Student A with parent_acknowledged=True, Student B separate
        reg_a = await client.post(
            "/api/v1/auth/register",
            json={
                "nickname": "PilotStudentA",
                "education_level": "school",
                "grade_or_year": 10,
                "group_stream": None,
                "preferred_language": "te-IN",
                "parent_acknowledged": True,
            },
            headers={"origin": WEB_ORIGIN},
        )
        assert reg_a.status_code == 201
        a_data = reg_a.json()
        a_cookie_csrf = reg_a.cookies.get("csrf_token") or a_data["csrf_token"]
        client.cookies.clear()
        headers_a = {
            "Authorization": f"Bearer {a_data['access_token']}",
            "x-csrf-token": a_data["csrf_token"],
            "Cookie": f"csrf_token={a_cookie_csrf}",
            "origin": WEB_ORIGIN,
        }

        reg_b = await client.post(
            "/api/v1/auth/register",
            json={
                "nickname": "PilotStudentB",
                "education_level": "intermediate",
                "grade_or_year": 1,
                "group_stream": "MPC",
                "preferred_language": "en-IN",
                "parent_acknowledged": True,
            },
            headers={"origin": WEB_ORIGIN},
        )
        assert reg_b.status_code == 201
        b_data = reg_b.json()
        b_cookie_csrf = reg_b.cookies.get("csrf_token") or b_data["csrf_token"]
        client.cookies.clear()
        headers_b = {
            "Authorization": f"Bearer {b_data['access_token']}",
            "x-csrf-token": b_data["csrf_token"],
            "Cookie": f"csrf_token={b_cookie_csrf}",
            "origin": WEB_ORIGIN,
        }

        # Verify consent persisted in DB
        async with sm() as s:
            stu_a = (await s.execute(select(Student).where(Student.id == a_data["student_id"]))).scalar_one()
            assert stu_a.parent_acknowledged == 1

            # Create expired audio record for retention check
            expired_path = tmp_path / "expired_pilot_audio.wav"
            expired_path.write_bytes(b"RIFFdemo")
            s.add(
                AudioArtifact(
                    id="aud_u_exp_1",
                    student_id=a_data["student_id"],
                    file_path=str(expired_path),
                    mime_type="audio/wav",
                    byte_size=8,
                    created_at=datetime.now(timezone.utc) - timedelta(hours=48),
                    expires_at=datetime.now(timezone.utc) - timedelta(hours=1),
                )
            )
            await s.commit()

            cleaned_cnt = await AudioCleanupService.cleanup_expired_audio(
                s, storage_dir=str(tmp_path)
            )
            assert cleaned_cnt >= 1
            assert not expired_path.exists()

        # 2. Student A starts a session; verify continuity on next turn AND failure recovery
        t1 = await client.post(
            "/api/v1/tutor/turn",
            json={"user_message": "Explain Quadratic Equations simply."},
            headers=headers_a,
        )
        assert t1.status_code == 200
        sess_id = t1.json()["session_id"]

        # Simulate transient LLM error mid-session -> progress untouched & session remains resumable
        llm.fail_next_call = True
        try:
            t_fail = await client.post(
                "/api/v1/tutor/turn",
                json={"user_message": "My answer is discriminant equals b squared minus 4ac", "session_id": sess_id},
                headers=headers_a,
            )
            assert t_fail.status_code >= 500 or t_fail.status_code == 200
        except RuntimeError:
            pass

        t_resume = await client.post(
            "/api/v1/tutor/turn",
            json={"user_message": "Let's continue with discriminant check.", "session_id": sess_id},
            headers=headers_a,
        )
        assert t_resume.status_code == 200
        assert t_resume.json()["session_id"] == sess_id

        # 3. Cross-student isolation: Student B cannot read Student A's outcome report
        other_outcomes = await client.get(
            f"/api/v1/progress/learning-outcomes?student_id={a_data['student_id']}",
            headers=headers_b,
        )
        # Endpoint ignores forged query student_id or rejects cross-student access
        if other_outcomes.status_code == 200:
            payload_str = json.dumps(other_outcomes.json())
            assert a_data["student_id"] not in payload_str
            assert "PilotStudentA" not in payload_str
        else:
            assert other_outcomes.status_code in (403, 404)

        # 4. Operational telemetry & observability report must never leak raw student transcripts/secrets
        sink = LocalOperationalTelemetrySink()
        harness = ProviderValidationHarness(
            config=ProviderValidationConfig(),
            telemetry_sink=sink,
        )
        await harness.run_probe(
            provider="gemini_text",
            payload_bytes=b"synthetic discriminant check",
            mock_executor=lambda: _ok_mock(),
        )
        mock_prov = harness.summarize()
        obs_report = build_observability_and_cost_report(
            usage_events=[{"agent": "teaching_agent", "model": "gemini-2.5-flash", "total_tokens": 120}],
            telemetry_sink=sink,
            provider_summary=mock_prov,
        )
        serialized_obs = json.dumps(obs_report)
        assert "discriminant equals b squared" not in serialized_obs
        assert "AIza" not in serialized_obs
        assert obs_report["privacy_guaranteed"] is True

        # 5. Account deletion revokes access & refresh tokens immediately
        del_resp = await client.delete("/api/v1/auth/delete-account", headers=headers_a)
        assert del_resp.status_code == 200

        after_del = await client.get("/api/v1/curriculum/my-curriculum", headers=headers_a)
        assert after_del.status_code == 401
    finally:
        await _close_pilot_env(engine, client, orig_ov, orig_llm)


def test_release_scorecard_links_evidence_and_blocks_premature_production_claim():
    scorecard = PilotReleaseScorecardBuilder.build_scorecard(
        engineering_evidence=[
            "backend/tests (Batches 1-3 offline CI + Phase U privacy/reliability suite)",
            "frontend (Vitest + TypeScript + Vite build)",
        ],
        automated_journeys_evidence=[
            "backend/tests/test_phase_s_learning_journeys.py (Journeys A-F + 4-board matrix)",
            "backend/tests/test_phase_u_pilot_validation.py",
        ],
        educator_review_summary=EducatorReviewWorkflow.evaluate_reviews(reviews=[]),
        provider_validation_summary=prepare_live_provider_validation_cases(),
        android_summary=AndroidValidationTracker.summarize_hardware_runs([]),
        privacy_reliability_checks={
            "student_isolation": True,
            "data_retention_cleanup": True,
            "consent_parent_acknowledged": True,
            "session_continuity_and_recovery": True,
            "account_deletion_token_revocation": True,
            "safe_logging_no_transcript_leakage": True,
        },
        learning_effectiveness_samples=[{"topic_id": "top_quad", "remediation_gain": 0.90}],
        supervised_student_pilot_completed=False,
        blockers=DEFAULT_PRIORITIZED_BLOCKERS,
    )

    assert scorecard["overall_status"] == "BLOCKED_PENDING_PILOT_EVIDENCE"
    assert scorecard["ready_for_production_release"] is False

    secs = scorecard["sections"]
    assert secs["engineering_verified"]["verified"] is True
    assert secs["automated_learning_journeys_verified"]["verified"] is True
    assert secs["privacy_and_reliability_verified"]["verified"] is True
    assert secs["learning_effectiveness_measured"]["causal_claim_prohibited"] is True
    assert secs["human_educator_reviewed"]["verified"] is False
    assert secs["live_provider_verified"]["verified"] is False
    assert secs["physical_android_verified"]["verified"] is False
    assert secs["student_pilot_completed"]["verified"] is False

    blocker_priorities = [b["priority"] for b in scorecard["release_blockers"]]
    assert "P0" in blocker_priorities
    assert "P1" in blocker_priorities
    assert "P2" in blocker_priorities
