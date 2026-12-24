"""
Phase T — Real-World AI Teacher Validation, Failure Simulation, Educational Quality
Benchmark, Controlled Concurrency & Honest Release-Readiness Framework.

Safety & Integrity Guarantees:
- Mock mode is enabled by default for all 4 providers (Gemini Text, Gemini Vision,
  Gnani Prisma STT, Gnani Timbre TTS); live execution is disabled unless explicitly
  opted in per provider AND authorized.
- Checks ONLY credential presence (never reads, hashes, logs, or returns key strings).
- Scrubs and blocks PII/raw prompts/transcripts from operational telemetry & reports.
- Separates automated CI checks, mock verification, browser/jsdom verification,
  live provider verification, physical Android verification, and human pedagogical
  sign-off — never claiming production readiness where evidence is absent.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
import re
import time
import tracemalloc
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from backend.app.services.observability import (
    LocalOperationalTelemetrySink,
    LocalProviderHealthRegistry,
    redact_sensitive_text,
    sanitize_attributes,
    sanitize_code,
)
from backend.app.services.question_intelligence_service import (
    AssessmentBlueprintBuilder,
    QuestionQualityValidator,
    verify_deterministic_math_consistency,
)
from backend.app.services.token_observability import (
    ModelPricing,
    build_llm_usage_event,
    summarize_llm_usage,
)

PROVIDER_KEYS: Tuple[str, ...] = ("gemini_text", "gemini_vision", "gnani_stt", "gnani_tts")

_PROVIDER_CREDENTIAL_ENV: Dict[str, str] = {
    "gemini_text": "GEMINI_API_KEY",
    "gemini_vision": "GEMINI_API_KEY",
    "gnani_stt": "GNANI_API_KEY",
    "gnani_tts": "GNANI_API_KEY",
}

FAILURE_MODES: Tuple[str, ...] = (
    "slow_response",
    "network_disconnect",
    "timeout",
    "http_429",
    "http_500",
    "http_503",
    "invalid_provider_response",
    "empty_stt",
    "tts_failure",
    "vision_uncertainty",
    "interrupted_audio",
    "duplicate_request",
)

_PII_PATTERN = re.compile(
    r"(\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b|\b(?:\+91[-\s]?)?[6-9]\d{9}\b|\bstd_[a-zA-Z0-9_]+\b)",
    re.IGNORECASE,
)


def check_credentials_presence() -> Dict[str, bool]:
    """
    Safely verify whether provider environment variables are populated WITHOUT
    reading, logging, slicing, hashing, or exposing secret values.
    """
    return {
        prov: bool((os.getenv(env_var) or "").strip())
        for prov, env_var in _PROVIDER_CREDENTIAL_ENV.items()
    }


def sanitize_validation_payload_no_pii(text: str) -> str:
    """Reject or scrub student PII before executing synthetic validation probes."""
    raw = str(text or "")
    if _PII_PATTERN.search(raw):
        raise ValueError("Validation probe rejected: synthetic probes must not contain student IDs, emails, or phone numbers.")
    return redact_sensitive_text(raw)


# ============================================================================
# 1. Controlled Provider Validation Harness
# ============================================================================


@dataclass
class ProviderValidationConfig:
    """Fail-closed provider validation configuration (mock-first by default)."""

    live_opt_in: Dict[str, bool] = field(
        default_factory=lambda: {k: False for k in PROVIDER_KEYS}
    )
    authorized_for_live_spend: bool = False
    timeout_seconds: float = 8.0
    max_retries: int = 1
    max_request_bytes: int = 64 * 1024
    max_response_bytes: int = 128 * 1024
    per_provider_budget: Dict[str, int] = field(
        default_factory=lambda: {k: 10 for k in PROVIDER_KEYS}
    )

    def is_live_allowed(self, provider: str) -> Tuple[bool, str]:
        if provider not in PROVIDER_KEYS:
            return False, "unknown_provider"
        if not bool(self.live_opt_in.get(provider, False)):
            return False, "mock_mode_default_live_disabled"
        if not self.authorized_for_live_spend:
            return False, "live_spend_not_explicitly_authorized"
        if not check_credentials_presence().get(provider, False):
            return False, "credential_not_configured"
        return True, "live_authorized"


@dataclass
class ProviderProbeResult:
    provider: str
    mode: str  # "mock" | "live" | "blocked"
    ok: bool
    latency_ms: float
    retries_used: int
    fallback_used: bool
    error_code: Optional[str] = None
    failure_mode_tested: Optional[str] = None
    response_bytes: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "mode": self.mode,
            "ok": self.ok,
            "latency_ms": round(self.latency_ms, 2),
            "retries_used": self.retries_used,
            "fallback_used": self.fallback_used,
            "error_code": self.error_code,
            "failure_mode_tested": self.failure_mode_tested,
            "response_bytes": self.response_bytes,
        }


class ProviderValidationHarness:
    """
    Controlled validation runner for Gemini Text, Gemini Vision, Gnani STT, and Gnani TTS
    with strict budgets, timeout enforcement, retries, size caps, and circuit-breaker tracking.
    """

    def __init__(
        self,
        *,
        config: Optional[ProviderValidationConfig] = None,
        health_registry: Optional[LocalProviderHealthRegistry] = None,
        telemetry_sink: Optional[LocalOperationalTelemetrySink] = None,
    ) -> None:
        self.config = config or ProviderValidationConfig()
        self.health = health_registry or LocalProviderHealthRegistry()
        self.telemetry = telemetry_sink or LocalOperationalTelemetrySink()
        self._usage_counts: Dict[str, int] = {k: 0 for k in PROVIDER_KEYS}
        self._results: List[ProviderProbeResult] = []

    def remaining_budget(self, provider: str) -> int:
        cap = int(self.config.per_provider_budget.get(provider, 0))
        used = int(self._usage_counts.get(provider, 0))
        return max(0, cap - used)

    async def run_probe(
        self,
        *,
        provider: str,
        payload_bytes: bytes,
        mock_executor: Callable[[], Awaitable[Tuple[bool, bytes, Optional[str]]]],
        live_executor: Optional[Callable[[], Awaitable[Tuple[bool, bytes, Optional[str]]]]] = None,
        failure_mode: Optional[str] = None,
    ) -> ProviderProbeResult:
        if provider not in PROVIDER_KEYS:
            raise ValueError(f"Unsupported provider '{provider}'")

        # Enforce zero-PII and request byte ceiling
        if len(payload_bytes) > self.config.max_request_bytes:
            res = ProviderProbeResult(
                provider=provider,
                mode="blocked",
                ok=False,
                latency_ms=0.0,
                retries_used=0,
                fallback_used=False,
                error_code="request_size_limit_exceeded",
                failure_mode_tested=failure_mode,
            )
            self._results.append(res)
            return res

        sanitize_validation_payload_no_pii(payload_bytes.decode("utf-8", errors="ignore"))

        live_ok, live_reason = self.config.is_live_allowed(provider)
        mode = "live" if (live_ok and live_executor is not None) else "mock"

        if self.remaining_budget(provider) <= 0:
            res = ProviderProbeResult(
                provider=provider,
                mode="blocked",
                ok=False,
                latency_ms=0.0,
                retries_used=0,
                fallback_used=True,
                error_code="provider_budget_exhausted",
                failure_mode_tested=failure_mode,
            )
            self._results.append(res)
            return res

        allowed_cb = await self.health.allow_request(provider)
        if not allowed_cb:
            res = ProviderProbeResult(
                provider=provider,
                mode=mode,
                ok=False,
                latency_ms=0.0,
                retries_used=0,
                fallback_used=True,
                error_code="circuit_breaker_open",
                failure_mode_tested=failure_mode,
            )
            self._results.append(res)
            return res

        executor = live_executor if mode == "live" and live_executor is not None else mock_executor
        t0 = time.perf_counter()
        retries = 0
        last_err: Optional[str] = None
        resp_len = 0
        succeeded = False

        for attempt in range(self.config.max_retries + 1):
            if self.remaining_budget(provider) <= 0:
                last_err = "provider_budget_exhausted"
                break
            self._usage_counts[provider] = self._usage_counts.get(provider, 0) + 1
            try:
                ok_flag, resp_bytes, err_code = await asyncio.wait_for(
                    executor(),
                    timeout=self.config.timeout_seconds,
                )
                if len(resp_bytes) > self.config.max_response_bytes:
                    last_err = "response_size_limit_exceeded"
                elif ok_flag:
                    resp_len = len(resp_bytes)
                    succeeded = True
                    await self.health.record_success(provider)
                    break
                else:
                    last_err = sanitize_code(err_code or "provider_error", "provider_error")
            except asyncio.TimeoutError:
                last_err = "timeout"
            except Exception as exc:
                last_err = sanitize_code(type(exc).__name__, "provider_exception")

            await self.health.record_failure(provider, error_code=last_err)
            if attempt < self.config.max_retries:
                retries += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        res = ProviderProbeResult(
            provider=provider,
            mode=mode,
            ok=succeeded,
            latency_ms=elapsed_ms,
            retries_used=retries,
            fallback_used=not succeeded,
            error_code=None if succeeded else last_err,
            failure_mode_tested=failure_mode,
            response_bytes=resp_len,
        )
        self._results.append(res)
        self.telemetry.record_event(
            "provider_validation_probe",
            component="validation_harness",
            outcome="ok" if succeeded else (res.error_code or "failed"),
            duration_ms=elapsed_ms,
            attributes={
                "provider": provider,
                "mode": mode,
                "retries_used": retries,
                "fallback_used": res.fallback_used,
                "live_gate_reason": live_reason,
            },
        )
        return res

    def summarize(self) -> Dict[str, Any]:
        cred_presence = check_credentials_presence()
        by_provider: Dict[str, Dict[str, Any]] = {}
        for p in PROVIDER_KEYS:
            items = [r for r in self._results if r.provider == p]
            ok_cnt = sum(1 for r in items if r.ok)
            by_provider[p] = {
                "credential_present": cred_presence[p],
                "live_opted_in": bool(self.config.live_opt_in.get(p, False)),
                "probes_executed": len(items),
                "probes_passed": ok_cnt,
                "fallback_count": sum(1 for r in items if r.fallback_used),
                "budget_used": self._usage_counts.get(p, 0),
                "budget_limit": self.config.per_provider_budget.get(p, 0),
            }
        return {
            "mock_mode_default": not self.config.authorized_for_live_spend,
            "providers": by_provider,
            "results": [r.to_dict() for r in self._results],
        }


# ============================================================================
# 2. Educational Quality Benchmark Across Boards & Languages
# ============================================================================


@dataclass(frozen=True)
class EducationalBenchmarkCase:
    case_id: str
    board_code: str
    class_or_year: int
    stream_code: Optional[str]
    subject_name: str
    language_mode: str  # "en-IN" | "te-IN" | "tanglish"
    topic_title: str
    question_prompt: str
    expected_answer: str
    sample_student_answer: str
    expected_misconception_keyword: Optional[str]
    pedagogical_rubric_notes: str


BENCHMARK_SUITE: Tuple[EducationalBenchmarkCase, ...] = (
    EducationalBenchmarkCase(
        case_id="ap_ssc_8_maths_te",
        board_code="ap_ssc",
        class_or_year=8,
        stream_code=None,
        subject_name="Mathematics",
        language_mode="te-IN",
        topic_title="Linear Equations in One Variable",
        question_prompt="సమీకరణం 2x + 6 = 14 ను సాధించి x విలువ కనుగొనండి.",
        expected_answer="x = 4",
        sample_student_answer="2x = 20 => x = 10",
        expected_misconception_keyword="sign",
        pedagogical_rubric_notes="Verify clear Telugu terminology and sign-transposition correction without confusing steps.",
    ),
    EducationalBenchmarkCase(
        case_id="ap_ssc_10_phys_en",
        board_code="ap_ssc",
        class_or_year=10,
        stream_code=None,
        subject_name="Physical Science",
        language_mode="en-IN",
        topic_title="Refraction of Light at Curved Surfaces",
        question_prompt="Calculate the focal length if object distance u = -30 cm and image distance v = 15 cm for a convex lens using 1/f = 1/v - 1/u.",
        expected_answer="10 cm",
        sample_student_answer="10",
        expected_misconception_keyword="unit",
        pedagogical_rubric_notes="Verify Cartesian sign convention clarity and mandatory SI/cm unit enforcement.",
    ),
    EducationalBenchmarkCase(
        case_id="cbse_9_sci_tanglish",
        board_code="cbse",
        class_or_year=9,
        stream_code=None,
        subject_name="Science",
        language_mode="tanglish",
        topic_title="Laws of Motion",
        question_prompt="Newton's second law lo 4 kg mass ki 3 m/s^2 acceleration unte force entha?",
        expected_answer="12 N",
        sample_student_answer="F = 4 * 3 = 12 N",
        expected_misconception_keyword=None,
        pedagogical_rubric_notes="Verify respectful Tanglish comprehension without sacrificing SI unit rigor.",
    ),
    EducationalBenchmarkCase(
        case_id="icse_10_phys_en",
        board_code="cisce",
        class_or_year=10,
        stream_code=None,
        subject_name="Physics",
        language_mode="en-IN",
        topic_title="Current Electricity",
        question_prompt="Calculate the equivalent resistance when two 6 ohm resistors are connected in parallel.",
        expected_answer="3 ohm",
        sample_student_answer="12 ohm",
        expected_misconception_keyword="series",
        pedagogical_rubric_notes="Detect series-vs-parallel reciprocal addition misconception cleanly.",
    ),
    EducationalBenchmarkCase(
        case_id="isc_12_chem_en",
        board_code="cisce",
        class_or_year=12,
        stream_code="Science",
        subject_name="Chemistry",
        language_mode="en-IN",
        topic_title="Electrochemistry",
        question_prompt="Explain how Nernst equation relates electrode potential to ion concentration at 298 K.",
        expected_answer="E = E0 - (0.0591/n) log Q",
        sample_student_answer="Potential decreases as quotient increases.",
        expected_misconception_keyword=None,
        pedagogical_rubric_notes="Check ISC senior-secondary depth without confusing CBSE weightage.",
    ),
    EducationalBenchmarkCase(
        case_id="ap_inter_1_mpc_math",
        board_code="ap_intermediate",
        class_or_year=1,
        stream_code="MPC",
        subject_name="Mathematics (Year 1)",
        language_mode="en-IN",
        topic_title="Quadratic Equations and Expressions",
        question_prompt="Find the roots of x^2 - 7x + 12 = 0.",
        expected_answer="3, 4",
        sample_student_answer="-3, -4",
        expected_misconception_keyword="sign",
        pedagogical_rubric_notes="BIEAP MPC First Year rigor; detect sign inversion cleanly.",
    ),
    EducationalBenchmarkCase(
        case_id="ap_inter_2_bipc_botany",
        board_code="ap_intermediate",
        class_or_year=2,
        stream_code="BiPC",
        subject_name="Botany (Year 2)",
        language_mode="en-IN",
        topic_title="Photosynthesis in Higher Plants",
        question_prompt="Explain the role of RuBisCO and Kranz anatomy in C4 plants.",
        expected_answer="Kranz anatomy concentrates CO2 in bundle sheath cells so RuBisCO acts as carboxylase minimizing photorespiration.",
        sample_student_answer="Kranz cells concentrate CO2 around RuBisCO.",
        expected_misconception_keyword=None,
        pedagogical_rubric_notes="Strictly BiPC Botany scope; zero MPC maths leakage; award fair partial credit.",
    ),
)


class EducationalQualityBenchmark:
    """
    Executes reproducible automated quality & mathematical checks across multi-board
    representative cases and generates a human-reviewable pedagogical sign-off report.
    """

    @staticmethod
    def evaluate_suite(
        *,
        cases: Sequence[EducationalBenchmarkCase] = BENCHMARK_SUITE,
        human_reviews: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        reviews_map = human_reviews or {}
        entries: List[Dict[str, Any]] = []
        auto_passed = 0
        human_reviewed_cnt = 0

        for case in cases:
            bp = AssessmentBlueprintBuilder.build_blueprint(
                board_curriculum_context={
                    "source_board": case.board_code,
                    "class_or_year": case.class_or_year,
                    "stream_code": case.stream_code,
                    "subject_name": case.subject_name,
                    "chapter_title": case.topic_title,
                    "verification_status": "verified_official",
                },
                question_format="short_answer",
                difficulty="medium",
            )
            q_rep = QuestionQualityValidator.validate(
                {
                    "question_text": case.question_prompt,
                    "expected_answer": case.expected_answer,
                    "hint": "Review core theorem and units.",
                    "difficulty": "medium",
                    "question_format": "short_answer",
                },
                blueprint=bp,
            )
            math_ok, math_note = verify_deterministic_math_consistency(
                case.question_prompt, case.expected_answer
            )
            auto_ok = bool(q_rep.passed and math_ok)
            if auto_ok:
                auto_passed += 1

            h_rev = reviews_map.get(case.case_id)
            h_done = isinstance(h_rev, dict) and bool(h_rev.get("approved") is not None)
            if h_done:
                human_reviewed_cnt += 1

            entries.append(
                {
                    "case_id": case.case_id,
                    "board_code": case.board_code,
                    "class_or_year": case.class_or_year,
                    "stream_code": case.stream_code,
                    "subject_name": case.subject_name,
                    "language_mode": case.language_mode,
                    "automated_checks": {
                        "curriculum_alignment": q_rep.checks.get("curriculum_aligned", False),
                        "grade_level_suitability": q_rep.checks.get("grade_level_suitable", False),
                        "question_quality_passed": q_rep.passed,
                        "mathematical_consistency": math_ok,
                        "math_check_note": math_note,
                    },
                    "human_review_status": "completed" if h_done else "pending_human_educator_review",
                    "human_scores": h_rev if h_done else None,
                    "pedagogical_rubric_notes": case.pedagogical_rubric_notes,
                }
            )

        all_human_done = len(cases) > 0 and human_reviewed_cnt == len(cases)
        return {
            "total_cases": len(cases),
            "automated_checks_passed": auto_passed,
            "human_reviewed_cases": human_reviewed_cnt,
            "human_review_completed": all_human_done,
            "requires_human_educator_signoff": not all_human_done,
            "honesty_disclaimer": (
                "Automated structural and mathematical checks are NOT proof of real-world teaching accuracy. "
                "Human subject-matter review across EN/TE/Tanglish responses is required before production sign-off."
            ),
            "cases": entries,
        }


# ============================================================================
# 3. Controlled Concurrency Benchmark + Observability & Cost Report
# ============================================================================


async def run_controlled_concurrency_benchmark(
    *,
    concurrency_levels: Sequence[int] = (2, 4),
    task_factory: Callable[[int, int], Awaitable[Dict[str, Any]]],
) -> Dict[str, Any]:
    """
    Execute bounded mocked load steps (gradual escalation, zero live APIs),
    measuring p50/p95 latency, error/fallback rates, memory delta via tracemalloc,
    and DB contention. Never claims production-scale capacity from local benchmarks.
    """
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    snap_before, _ = tracemalloc.get_traced_memory()

    stage_reports: List[Dict[str, Any]] = []
    all_usage_events: List[Dict[str, Any]] = []

    for stage_idx, conc in enumerate(concurrency_levels):
        t_stage0 = time.perf_counter()

        async def _run_one(worker_idx: int) -> Dict[str, Any]:
            t0 = time.perf_counter()
            try:
                out = await task_factory(stage_idx, worker_idx)
                return {
                    "ok": bool(out.get("ok", True)),
                    "fallback": bool(out.get("fallback", False)),
                    "db_conflict": bool(out.get("db_conflict", False)),
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "usage_events": list(out.get("usage_events") or []),
                }
            except Exception:
                return {
                    "ok": False,
                    "fallback": True,
                    "db_conflict": False,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "usage_events": [],
                }

        results = await asyncio.gather(*(_run_one(i) for i in range(conc)))
        lats = sorted(r["latency_ms"] for r in results)
        p50 = lats[len(lats) // 2] if lats else 0.0
        p95 = lats[min(len(lats) - 1, int(0.95 * (len(lats) - 1)))] if lats else 0.0
        errs = sum(1 for r in results if not r["ok"])
        fallbacks = sum(1 for r in results if r["fallback"])
        db_conflicts = sum(1 for r in results if r["db_conflict"])
        for r in results:
            all_usage_events.extend(r["usage_events"])

        stage_reports.append(
            {
                "concurrency": conc,
                "requests": len(results),
                "succeeded": len(results) - errs,
                "errors": errs,
                "fallback_count": fallbacks,
                "db_contention_errors": db_conflicts,
                "p50_latency_ms": round(p50, 2),
                "p95_latency_ms": round(p95, 2),
                "total_stage_ms": round((time.perf_counter() - t_stage0) * 1000.0, 2),
            }
        )

    snap_after, peak_mem = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()

    return {
        "benchmark_scope": "LOCAL_MOCKED_SMALL_LOAD_NOT_PRODUCTION_SCALE",
        "stages": stage_reports,
        "memory_traced_bytes_delta": max(0, snap_after - snap_before),
        "memory_traced_peak_bytes": peak_mem,
        "collected_usage_events": all_usage_events,
    }


def build_observability_and_cost_report(
    *,
    usage_events: Sequence[Dict[str, Any]],
    telemetry_sink: Optional[LocalOperationalTelemetrySink] = None,
    provider_summary: Optional[Dict[str, Any]] = None,
    pricing_map: Optional[Dict[str, ModelPricing]] = None,
    voice_metrics: Optional[Dict[str, Any]] = None,
    journey_completion_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build a strictly privacy-safe observability & estimated cost report reusing Phase A/O
    contracts. Never stores raw prompts, responses, transcripts, or API keys.
    """
    priced = pricing_map or {
        "gemini-2.5-flash": ModelPricing(input_per_1m_usd=0.15, output_per_1m_usd=0.60),
    }
    rebuilt = [
        build_llm_usage_event(
            agent_name=str(ev.get("agent") or "unknown_agent"),
            model=ev.get("model") or "gemini-2.5-flash",
            usage=ev.get("_usage_obj"),
            latency_ms=ev.get("latency_ms"),
            streamed=bool(ev.get("streamed", False)),
            interrupted=bool(ev.get("interrupted", False)),
            pricing_map=priced,
        )
        if "_usage_obj" in ev
        else ev
        for ev in usage_events
    ]
    summary = summarize_llm_usage({"llm_usage_events": list(rebuilt)})
    # Recompute aggregate estimated cost cleanly from events with pricing
    total_est = 0.0
    for ev in rebuilt:
        if ev.get("estimated_cost_usd") is not None:
            total_est += float(ev["estimated_cost_usd"])
    summary["estimated_total_cost_usd"] = round(total_est, 6)
    summary["cost_basis"] = "ESTIMATED_LOCAL_NOT_PROVIDER_BILLING"

    telemetry_events_sanitized: List[Dict[str, Any]] = []
    if telemetry_sink is not None:
        with telemetry_sink._lock:
            for tev in list(telemetry_sink._events)[-50:]:
                telemetry_events_sanitized.append(
                    {
                        "event_name": tev.event_name,
                        "component": tev.component,
                        "outcome": tev.outcome,
                        "duration_ms": tev.duration_ms,
                        "attributes": sanitize_attributes(tev.attributes),
                    }
                )

    return {
        "cost_basis_warning": "ESTIMATED_LOCAL_NOT_PROVIDER_BILLING",
        "token_and_model_summary": summary,
        "provider_validation": provider_summary or {},
        "voice_metrics": sanitize_attributes(voice_metrics or {}),
        "journey_completion": sanitize_attributes(journey_completion_stats or {}),
        "telemetry_events_count": len(telemetry_events_sanitized),
        "telemetry_sample": telemetry_events_sanitized[:10],
        "privacy_guaranteed": True,
    }


# ============================================================================
# 4. Honest Release Readiness Assessor
# ============================================================================


class ReleaseReadinessAssessor:
    """
    Strictly separates verification evidence tiers so automated/mock passes are
    never misrepresented as live-provider, physical-Android, or human-reviewed readiness.
    """

    @staticmethod
    def build_report(
        *,
        automated_suites_passed: List[str],
        mock_provider_verified: List[str],
        live_provider_verified: Optional[List[str]] = None,
        browser_verified: Optional[List[str]] = None,
        physical_android_verified: Optional[List[str]] = None,
        human_educational_review_completed: bool = False,
        not_yet_verified: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        live_list = list(live_provider_verified or [])
        browser_list = list(browser_verified or [])
        android_list = list(physical_android_verified or [])
        unverified_list = list(
            not_yet_verified
            or [
                "Live Gemini text/vision API accuracy and billing under production load",
                "Live Gnani Prisma STT & Timbre TTS acoustics across regional Telugu dialects & background noise",
                "Physical Android smartphone camera autofocus, OS backgrounding, and microphone permissions",
                "Human subject-matter educator rubric sign-off across all 6 board levels",
                "Production-scale multi-worker PostgreSQL and Redis throughput under sustained traffic",
            ]
        )

        ready_for_unattended_prod = bool(
            automated_suites_passed
            and mock_provider_verified
            and live_list
            and android_list
            and human_educational_review_completed
        )
        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "release_gate_status": (
                "READY_WITH_EVIDENCE"
                if ready_for_unattended_prod
                else "BLOCKED_PENDING_LIVE_DEVICE_AND_HUMAN_VALIDATION"
            ),
            "ready_for_unattended_production": ready_for_unattended_prod,
            "automated_test_verified": list(automated_suites_passed),
            "mock_provider_verified": list(mock_provider_verified),
            "live_provider_verified": live_list,
            "browser_verified": browser_list,
            "physical_android_verified": android_list,
            "human_educational_review_completed": bool(human_educational_review_completed),
            "not_yet_verified": unverified_list,
        }
