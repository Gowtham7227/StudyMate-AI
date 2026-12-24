"""
Phase T Regression Tests — Provider Validation Harness, Educational Quality Benchmark,
12 Network/Provider Failure Modes, Controlled Concurrency, Observability/Cost & Release Readiness.
"""

from __future__ import annotations

import asyncio
import json
import uuid

from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.api.security import get_db
from backend.app.db.migrations import run_migrations
from backend.app.db.models.progress import LearningProgress
from backend.app.db.seed_curriculum import seed_curriculum
from backend.app.main import app
from backend.app.services.curriculum_intelligence_service import sync_official_curriculum_registry
from backend.app.services.llm_service import TokenUsage
from backend.app.services.observability import LocalOperationalTelemetrySink, LocalProviderHealthRegistry
from backend.app.services.validation_harness_service import (
    BENCHMARK_SUITE,
    EducationalQualityBenchmark,
    FAILURE_MODES,
    PROVIDER_KEYS,
    ProviderValidationConfig,
    ProviderValidationHarness,
    ReleaseReadinessAssessor,
    build_observability_and_cost_report,
    check_credentials_presence,
    run_controlled_concurrency_benchmark,
)
from backend.tests.journey_framework import DeterministicJourneyLLM, JourneyContext


def test_provider_harness_defaults_security_budgets_and_no_secret_leak(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaDummySecretValueShouldNeverAppear")
    monkeypatch.setenv("GNANI_API_KEY", "gnani_super_secret_should_never_appear")

    creds = check_credentials_presence()
    assert creds == {k: True for k in PROVIDER_KEYS}
    # Assert no secret characters appear anywhere in presence output
    serialized_creds = json.dumps(creds)
    assert "DummySecret" not in serialized_creds
    assert "gnani_super_secret" not in serialized_creds

    cfg = ProviderValidationConfig(max_request_bytes=64, max_response_bytes=128, per_provider_budget={k: 1 for k in PROVIDER_KEYS})
    for p in PROVIDER_KEYS:
        allowed, reason = cfg.is_live_allowed(p)
        assert allowed is False
        assert reason == "mock_mode_default_live_disabled"

    # Even if live_opt_in[gemini_text] is True, without explicit authorized_for_live_spend live stays disabled
    cfg_partial = ProviderValidationConfig(live_opt_in={"gemini_text": True}, authorized_for_live_spend=False)
    allowed_p, reason_p = cfg_partial.is_live_allowed("gemini_text")
    assert allowed_p is False
    assert reason_p == "live_spend_not_explicitly_authorized"


@pytest.mark.asyncio
async def test_provider_harness_pii_size_timeout_retry_budget_and_all_failure_modes():
    sink = LocalOperationalTelemetrySink()
    health = LocalProviderHealthRegistry(default_failure_threshold=5)
    cfg = ProviderValidationConfig(
        timeout_seconds=0.15,
        max_retries=1,
        max_request_bytes=128,
        max_response_bytes=128,
        per_provider_budget={k: 20 for k in PROVIDER_KEYS},
    )
    harness = ProviderValidationHarness(config=cfg, health_registry=health, telemetry_sink=sink)

    # 1. Rejects PII inside probe payload
    with pytest.raises(ValueError, match="PII|student IDs|emails|phone"):
        await harness.run_probe(
            provider="gemini_text",
            payload_bytes=b"Check student std_12345 email student@example.com",
            mock_executor=lambda: asyncio.sleep(0, result=(True, b"ok", None)),
        )

    # 2. Enforces request & response size caps
    big_req = await harness.run_probe(
        provider="gemini_text",
        payload_bytes=b"x" * 256,
        mock_executor=lambda: asyncio.sleep(0, result=(True, b"ok", None)),
    )
    assert big_req.ok is False and big_req.error_code == "request_size_limit_exceeded"

    big_resp = await harness.run_probe(
        provider="gemini_vision",
        payload_bytes=b"vision sample",
        mock_executor=lambda: asyncio.sleep(0, result=(True, b"y" * 256, None)),
    )
    assert big_resp.ok is False and big_resp.error_code == "response_size_limit_exceeded"

    # 3. Exercise every required failure mode cleanly
    async def _make_failure_exec(mode: str):
        if mode == "slow_response":
            await asyncio.sleep(0.02)
            return True, b"slow_ok", None
        if mode == "timeout":
            await asyncio.sleep(0.5)
            return True, b"late", None
        if mode == "network_disconnect":
            raise ConnectionError("network_disconnect")
        if mode == "invalid_provider_response":
            return False, b"bad_json", "invalid_provider_response"
        return False, b"", mode

    for mode in FAILURE_MODES:
        res = await harness.run_probe(
            provider="gnani_stt" if "stt" in mode or "audio" in mode else ("gnani_tts" if "tts" in mode else ("gemini_vision" if "vision" in mode else "gemini_text")),
            payload_bytes=f"synthetic check {mode}".encode("utf-8"),
            mock_executor=(lambda m=mode: _make_failure_exec(m)),
            failure_mode=mode,
        )
        assert res.failure_mode_tested == mode
        if mode == "slow_response":
            assert res.ok is True
        else:
            assert res.ok is False
            assert res.fallback_used is True

    # 4. Enforce budget exhaustion cap strictly
    tight_harness = ProviderValidationHarness(
        config=ProviderValidationConfig(per_provider_budget={"gemini_text": 1, "gemini_vision": 1, "gnani_stt": 1, "gnani_tts": 1})
    )
    r1 = await tight_harness.run_probe(
        provider="gemini_text",
        payload_bytes=b"ok1",
        mock_executor=lambda: asyncio.sleep(0, result=(True, b"resp1", None)),
    )
    r2 = await tight_harness.run_probe(
        provider="gemini_text",
        payload_bytes=b"ok2",
        mock_executor=lambda: asyncio.sleep(0, result=(True, b"resp2", None)),
    )
    assert r1.ok is True and r2.ok is False and r2.error_code == "provider_budget_exhausted"


@pytest.mark.asyncio
async def test_network_and_provider_failures_preserve_completed_student_progress(tmp_path):
    db_file = tmp_path / "phase_t_resilience.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file.as_posix()}", poolclass=NullPool)
    await run_migrations(target_engine=engine)
    sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with sm() as s:
        await seed_curriculum(s)
        await sync_official_curriculum_registry(s)
        await s.commit()

    async def _override_get_db():
        async with sm() as s:
            yield s

    orig_overrides = dict(app.dependency_overrides)
    orig_llm = getattr(app.state, "llm_service", None)
    llm = DeterministicJourneyLLM()
    app.dependency_overrides[get_db] = _override_get_db
    app.state.llm_service = llm

    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    ctx = JourneyContext(engine=engine, session_maker=sm, client=client, llm=llm)
    try:
        stu = await ctx.register_student(nickname="Resilience", education_level="school", grade_or_year=10, preferred_language="en-IN")
        await ctx.select_curriculum(stu, board_code="ap_ssc", class_or_year=10, subjects=["Mathematics", "Physical Science"])

        # Seed prior verified mastery record + complete one turn first
        async with sm() as s:
            s.add(
                LearningProgress(
                    id=f"lp_{uuid.uuid4().hex[:8]}",
                    student_id=stu.student_id,
                    topic_id="top_math_10_quad",
                    mastery_score=0.82,
                    practice_count=4,
                    successful_recalls=2,
                )
            )
            await s.commit()

        ok_turn = await ctx.turn(stu, message="Explain Quadratic Equations for AP SSC Class 10.")
        sess_id = ok_turn["session_id"]

        # Simulate transient HTTP 503 / provider failure mid-journey
        llm.fail_next_call = True
        fail_resp = await ctx.client.post(
            "/api/v1/tutor/turn",
            headers=stu.headers,
            json={"user_message": "Explain discriminant formula in Quadratic Equations.", "session_id": sess_id},
        )
        assert fail_resp.status_code in (200, 502)

        # Verify completed mastery progress & prior session remain 100% preserved
        async with sm() as s:
            prog = (
                await s.execute(
                    select(LearningProgress).where(
                        LearningProgress.student_id == stu.student_id,
                        LearningProgress.topic_id == "top_math_10_quad",
                    )
                )
            ).scalar_one()
            assert prog.mastery_score == 0.82
            assert prog.practice_count == 4

        # Next recovery request succeeds cleanly on same session
        rec_turn = await ctx.turn(stu, message="Quiz me on Quadratic Equations.", session_id=sess_id)
        assert rec_turn["session_id"] == sess_id
        assert rec_turn["quiz_question"] is not None
    finally:
        await client.aclose()
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig_overrides)
        app.state.llm_service = orig_llm
        await engine.dispose()


def test_educational_quality_benchmark_honest_human_review_gate():
    report = EducationalQualityBenchmark.evaluate_suite(cases=BENCHMARK_SUITE)
    assert report["total_cases"] == len(BENCHMARK_SUITE)
    assert report["automated_checks_passed"] == len(BENCHMARK_SUITE)
    # Without human review inputs, must remain honestly marked incomplete
    assert report["human_review_completed"] is False
    assert report["requires_human_educator_signoff"] is True
    assert all(c["human_review_status"] == "pending_human_educator_review" for c in report["cases"])
    assert "NOT proof of real-world teaching accuracy" in report["honesty_disclaimer"]

    # Confirm partial human review still blocks full human sign-off
    partial = EducationalQualityBenchmark.evaluate_suite(
        cases=BENCHMARK_SUITE,
        human_reviews={BENCHMARK_SUITE[0].case_id: {"approved": True, "clarity": 5}},
    )
    assert partial["human_reviewed_cases"] == 1
    assert partial["human_review_completed"] is False
    assert partial["requires_human_educator_signoff"] is True


@pytest.mark.asyncio
async def test_controlled_concurrency_load_observability_cost_and_release_readiness(tmp_path):
    db_file = tmp_path / "phase_t_conc.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file.as_posix()}", poolclass=NullPool)
    await run_migrations(target_engine=engine)
    sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with sm() as s:
        await seed_curriculum(s)
        await sync_official_curriculum_registry(s)
        await s.commit()

    async def _override_get_db():
        async with sm() as s:
            yield s

    orig_overrides = dict(app.dependency_overrides)
    orig_llm = getattr(app.state, "llm_service", None)
    llm = DeterministicJourneyLLM()
    app.dependency_overrides[get_db] = _override_get_db
    app.state.llm_service = llm

    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://test")
    ctx = JourneyContext(engine=engine, session_maker=sm, client=client, llm=llm)
    sink = LocalOperationalTelemetrySink()
    harness = ProviderValidationHarness(telemetry_sink=sink)

    try:
        # Register 4 isolated synthetic students sequentially, then run escalated concurrent turns
        students = []
        for idx in range(4):
            st = await ctx.register_student(nickname=f"Load{idx}", education_level="school", grade_or_year=10, preferred_language="en-IN")
            await ctx.select_curriculum(st, board_code="ap_ssc", class_or_year=10, subjects=["Mathematics"])
            students.append(st)

        async def _worker(stage_idx: int, worker_idx: int):
            st = students[worker_idx % len(students)]
            resp = await ctx.turn(st, message="Quiz me on Quadratic Equations.")
            await harness.run_probe(
                provider="gemini_text",
                payload_bytes=b"synthetic concurrency check",
                mock_executor=lambda: asyncio.sleep(0, result=(True, b"ok_mock", None)),
            )
            return {
                "ok": bool(resp.get("response_text")),
                "fallback": False,
                "db_conflict": False,
                "usage_events": [
                    {
                        "agent": "quiz_agent",
                        "model": "gemini-2.5-flash",
                        "_usage_obj": TokenUsage(prompt_tokens=120, candidate_tokens=60, total_tokens=180),
                        "latency_ms": 14.0,
                    }
                ],
            }

        conc_report = await run_controlled_concurrency_benchmark(
            concurrency_levels=(2, 4),
            task_factory=_worker,
        )
        assert conc_report["benchmark_scope"] == "LOCAL_MOCKED_SMALL_LOAD_NOT_PRODUCTION_SCALE"
        assert conc_report["stages"][0]["succeeded"] == 2
        assert conc_report["stages"][1]["succeeded"] == 4
        assert all(st["errors"] == 0 and st["db_contention_errors"] == 0 for st in conc_report["stages"])

        obs_report = build_observability_and_cost_report(
            usage_events=conc_report["collected_usage_events"],
            telemetry_sink=sink,
            provider_summary=harness.summarize(),
            voice_metrics={"mock_tts_checks": 2, "stt_empty_handled": 1},
            journey_completion_stats={"completed_mock_journeys": 6},
        )
        assert obs_report["cost_basis_warning"] == "ESTIMATED_LOCAL_NOT_PROVIDER_BILLING"
        assert obs_report["token_and_model_summary"]["totals"]["total_tokens"] == 6 * 180
        assert obs_report["token_and_model_summary"]["estimated_total_cost_usd"] > 0.0
        obs_str = json.dumps(obs_report)
        assert "AIza" not in obs_str
        assert "Quiz me on Quadratic Equations" not in obs_str  # Zero raw student prompts in telemetry!

        # Honest release readiness gate MUST block unattended production without live + Android + human review
        readiness = ReleaseReadinessAssessor.build_report(
            automated_suites_passed=["Phase A-S offline CI", "Phase T validation harness"],
            mock_provider_verified=["gemini_text_mock", "gemini_vision_mock", "gnani_stt_mock", "gnani_tts_mock"],
            live_provider_verified=[],
            browser_verified=["Vitest jsdom 360px viewport layout & Telugu input checks"],
            physical_android_verified=[],
            human_educational_review_completed=False,
        )
        assert readiness["release_gate_status"] == "BLOCKED_PENDING_LIVE_DEVICE_AND_HUMAN_VALIDATION"
        assert readiness["ready_for_unattended_production"] is False
        assert readiness["live_provider_verified"] == []
        assert readiness["physical_android_verified"] == []
        assert len(readiness["not_yet_verified"]) >= 4
    finally:
        await client.aclose()
        app.dependency_overrides.clear()
        app.dependency_overrides.update(orig_overrides)
        app.state.llm_service = orig_llm
        await engine.dispose()
