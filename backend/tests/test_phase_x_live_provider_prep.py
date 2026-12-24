"""
Phase X Regression & Authorization-Gate Suite — Live Provider Validation Preparation.

Covers (strictly offline, ZERO paid live API calls, zero .env reading):
1. Complete 19-case provider test plans across Gemini Text, Gemini Vision,
   Gnani Prisma STT, and Gnani Timbre TTS referencing real adapters & models.
2. Cost & request budget estimation using configured ModelPricing.
3. Fail-closed authorization gate: disabled by default, requires per-provider
   opt-in + global live spend authorization + positive USD budget + credential presence.
4. Rejects execution cleanly (`BLOCKED`) when budget exceeded, credentials absent, or
   fallback-to-mock occurs — and NEVER counts mock execution as live verification.
5. Honest report generation (`live_calls_executed == 0`, `actual_cost_usd is None`,
   zero secrets exposed) and Phase W ledger non-leakage integration.
"""

from __future__ import annotations

import json
import pytest

from backend.app.services.provider_validation_plan_service import (
    PROVIDER_TEST_PLANS,
    LiveProviderExecutionAuthorizationGate,
    build_provider_validation_report_bundle,
)
from backend.app.services.validation_execution_service import ValidationExecutionLedger
from backend.app.services.validation_harness_service import ProviderValidationConfig


def test_four_provider_plans_complete_and_adapter_aligned():
    by_prov = {}
    for tc in PROVIDER_TEST_PLANS:
        by_prov.setdefault(tc.provider, []).append(tc)
        est, basis = tc.estimate_probe_cost_usd()
        assert est is not None and est > 0.0
        assert basis
        assert tc.timeout_seconds > 0
        assert tc.max_requests >= 1
        assert tc.expected_output_criteria
        assert tc.failure_criteria

    assert len(by_prov["gemini_text"]) == 5
    assert len(by_prov["gemini_vision"]) == 5
    assert len(by_prov["gnani_stt"]) == 5
    assert len(by_prov["gnani_tts"]) == 4
    assert len(PROVIDER_TEST_PLANS) == 19

    assert {c.adapter_class for c in by_prov["gemini_text"]} == {"GeminiAdapter"}
    assert {c.adapter_class for c in by_prov["gemini_vision"]} == {"GeminiAdapter"}
    assert {c.adapter_class for c in by_prov["gnani_stt"]} == {"GnaniPrismaAdapter"}
    assert {c.adapter_class for c in by_prov["gnani_tts"]} == {"GnaniTimbreAdapter"}


@pytest.mark.asyncio
async def test_authorization_gate_blocks_unpaid_unbudgeted_missing_creds_and_mock_spoofing(monkeypatch):
    # Ensure credentials are absent cleanly in isolated test env
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GNANI_API_KEY", raising=False)

    tc_text = PROVIDER_TEST_PLANS[0]

    # 1. Default gate: disabled, mock default, live blocked
    default_gate = LiveProviderExecutionAuthorizationGate()
    allowed, reason, _ = default_gate.check_live_authorization(test_case=tc_text)
    assert allowed is False
    assert reason == "mock_mode_default_live_disabled"

    # Attempt dry execution without live authorization -> NEVER live_verified
    dry_res = await default_gate.execute_dry_run_or_authorized(
        test_case=tc_text,
        mock_callable=lambda: _ok_mock(),
    )
    assert dry_res["live_verified"] is False
    assert dry_res["actual_cost_usd"] is None
    assert dry_res["result"] == "MOCK_ONLY_LIVE_NOT_EXECUTED"

    # 2. Global + per-provider opt-in without credentials -> blocked safely
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    optin_no_cred = LiveProviderExecutionAuthorizationGate(
        config=ProviderValidationConfig(
            live_opt_in={"gemini_text": True, "gemini_vision": False, "gnani_stt": False, "gnani_tts": False},
            authorized_for_live_spend=True,
        ),
        max_cost_budget_usd=1.0,
    )
    allowed2, reason2, _ = optin_no_cred.check_live_authorization(test_case=tc_text)
    assert allowed2 is False
    assert reason2 == "credential_not_configured"

    # 3. With dummy test credential string + zero budget -> blocked cleanly; no secret leaked
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaDummyTestKeyNeverPrinted12345")
    zero_budget_gate = LiveProviderExecutionAuthorizationGate(
        config=ProviderValidationConfig(
            live_opt_in={"gemini_text": True, "gemini_vision": False, "gnani_stt": False, "gnani_tts": False},
            authorized_for_live_spend=True,
        ),
        max_cost_budget_usd=0.0,
    )
    allowed3, reason3, meta3 = zero_budget_gate.check_live_authorization(test_case=tc_text)
    assert allowed3 is False
    assert reason3 == "cost_budget_not_configured"
    assert "AIzaDummy" not in json.dumps(meta3)

    # 4. Tiny exceeded budget -> blocked cleanly
    tiny_budget_gate = LiveProviderExecutionAuthorizationGate(
        config=ProviderValidationConfig(
            live_opt_in={"gemini_text": True, "gemini_vision": False, "gnani_stt": False, "gnani_tts": False},
            authorized_for_live_spend=True,
        ),
        max_cost_budget_usd=0.00001,
    )
    allowed4, reason4, _ = tiny_budget_gate.check_live_authorization(test_case=tc_text)
    assert allowed4 is False
    assert reason4 == "cost_budget_exceeded"

    # 5. Even when authorized in-memory, silent fallback_used=True MUST fail closed (never PASS live!)
    auth_gate = LiveProviderExecutionAuthorizationGate(
        config=ProviderValidationConfig(
            live_opt_in={"gemini_text": True, "gemini_vision": False, "gnani_stt": False, "gnani_tts": False},
            authorized_for_live_spend=True,
        ),
        max_cost_budget_usd=1.0,
        authorization_reference="TEST_ONLY_IN_MEMORY",
    )
    fb_res = await auth_gate.execute_dry_run_or_authorized(
        test_case=tc_text,
        live_callable=lambda: _fallback_mock_response(),
    )
    assert fb_res["live_verified"] is False
    assert fb_res["result"] == "FAIL"
    assert fb_res["sanitized_error_category"] == "fallback_used_not_valid_live_pass"


def test_preparation_report_zero_live_calls_and_ledger_stays_blocked(tmp_path):
    bundle = build_provider_validation_report_bundle()
    assert bundle["live_calls_executed"] == 0
    assert bundle["live_execution_authorized"] is False
    assert bundle["mock_mode_default"] is True
    assert bundle["secrets_exposed"] is False
    assert bundle["actual_cost_usd"] is None
    assert bundle["total_planned_cases"] == 19
    assert bundle["estimated_full_suite_cost_usd"] > 0.0
    assert all(tc["result"] == "PENDING_LIVE_AUTHORIZATION" for tc in bundle["test_cases"])
    assert all(tc["actual_cost_usd"] is None for tc in bundle["test_cases"])

    # Phase W ledger remains BLOCKED_PENDING_P0_EVIDENCE even with mock checks recorded
    ledger = ValidationExecutionLedger(store_path=tmp_path / "x_ledger.json")
    for prov in ("gemini_text", "gemini_vision", "gnani_stt", "gnani_tts"):
        ledger.record_provider_probe(
            owner_student_id="std_op_x",
            provider=prov,
            mode="mock",
            live_authorized=False,
            model_identifier="mock_default",
            latency_ms=4.0,
            outcome="ok",
        )
    dash = ledger.build_unified_dashboard(owner_student_id="std_op_x")
    prv_item = next(i for i in dash["evidence_items"] if i["category"] == "live_provider_verification")
    assert prv_item["status"] == "Partially verified"
    assert dash["overall_release_status"] == "BLOCKED_PENDING_P0_EVIDENCE"


async def _ok_mock():
    return {"ok": True, "latency_ms": 3.5}


async def _fallback_mock_response():
    return {"ok": True, "fallback_used": True, "latency_ms": 12.0}
