"""
Phase W — Access-Controlled Validation Operations API Router.

Provides authenticated, student-scoped endpoints for recording and inspecting
Phase W Educator Review submissions, Provider Validation records, Android Hardware
QA runs, Pilot Observations & Withdrawals, and the 10-Category Release Evidence
Dashboard without exposing secrets, internal credentials, or student PII.
"""

from __future__ import annotations

from typing import Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from backend.app.api.security import get_current_student
from backend.app.db.models.student import Student
from backend.app.services.validation_execution_service import ValidationExecutionLedger

router = APIRouter(prefix="/validation", tags=["Validation Operations"])


def get_validation_ledger(request: Request) -> ValidationExecutionLedger:
    ledger = getattr(request.app.state, "validation_ledger", None)
    if ledger is None:
        ledger = ValidationExecutionLedger()
        request.app.state.validation_ledger = ledger
    return ledger


class EducatorReviewSubmitRequest(BaseModel):
    scenario_id: str = Field(min_length=3, max_length=80)
    reviewer_id: str = Field(min_length=3, max_length=80)
    reviewer_qualification: str = Field(min_length=5, max_length=200)
    scores: Dict[str, int]
    approved: bool
    severity: str = Field(default="none")
    remediation_notes: str = Field(default="", max_length=1000)
    retest_status: str = Field(default="not_required")
    evidence_reference: str = Field(default="docs/EDUCATOR_REVIEW_TEMPLATE.md", max_length=255)


class ProviderProbeRecordRequest(BaseModel):
    provider: str = Field(min_length=3, max_length=40)
    mode: str = Field(default="mock")
    live_authorized: bool = Field(default=False)
    model_identifier: str = Field(default="mock_default", max_length=80)
    latency_ms: float = Field(default=10.0, ge=0.0)
    outcome: str = Field(default="ok")
    fallback_used: bool = Field(default=False)
    sanitized_error_category: Optional[str] = Field(default=None, max_length=120)
    evidence_reference: str = Field(default="docs/LIVE_PROVIDER_VALIDATION_RUNBOOK.md", max_length=255)


class AndroidRunRecordRequest(BaseModel):
    case_id: str = Field(min_length=5, max_length=16)
    device_model: str = Field(min_length=2, max_length=80)
    android_version: str = Field(min_length=2, max_length=40)
    browser_version: str = Field(min_length=2, max_length=80)
    pwa_mode: bool = Field(default=False)
    expected_result: str = Field(min_length=3, max_length=500)
    actual_result: str = Field(min_length=3, max_length=500)
    outcome: str = Field(default="pass")
    defect_severity: str = Field(default="none")
    evidence_reference: str = Field(min_length=3, max_length=255)
    tester_identity: str = Field(min_length=3, max_length=80)
    tester_signoff: bool = Field(default=False)


class PilotObservationRecordRequest(BaseModel):
    pseudonymous_id: str = Field(min_length=3, max_length=60)
    board_code: str = Field(min_length=2, max_length=40)
    language_mode: str = Field(default="en-IN", max_length=20)
    is_minor: bool = Field(default=True)
    parent_acknowledged: bool = Field(default=False)
    voluntary_opt_in: bool = Field(default=False)
    adult_supervision: bool = Field(default=False)
    privacy_notice_shown: bool = Field(default=False)
    baseline_score: float = Field(ge=0.0, le=1.0)
    immediate_post_score: float = Field(ge=0.0, le=1.0)
    retention_check_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    retention_elapsed_hours: float = Field(default=0.0, ge=0.0)
    student_confidence_1_to_5: int = Field(default=3, ge=1, le=5)
    educator_observation: str = Field(default="", max_length=500)
    technical_incident: bool = Field(default=False)
    is_synthetic: bool = Field(default=True)


class PilotWithdrawalRequest(BaseModel):
    reason: str = Field(default="voluntary_withdrawal", max_length=250)


@router.get("/dashboard")
async def get_validation_dashboard(
    current_student: Student = Depends(get_current_student),
    ledger: ValidationExecutionLedger = Depends(get_validation_ledger),
):
    """Return owner-scoped 10-category Phase W validation execution dashboard."""
    return ledger.build_unified_dashboard(owner_student_id=current_student.id)


@router.post("/educator-reviews", status_code=status.HTTP_201_CREATED)
async def submit_educator_review(
    req: EducatorReviewSubmitRequest,
    current_student: Student = Depends(get_current_student),
    ledger: ValidationExecutionLedger = Depends(get_validation_ledger),
):
    try:
        return ledger.submit_educator_review(
            owner_student_id=current_student.id,
            scenario_id=req.scenario_id,
            reviewer_id=req.reviewer_id,
            reviewer_qualification=req.reviewer_qualification,
            scores=req.scores,
            approved=req.approved,
            severity=req.severity,
            remediation_notes=req.remediation_notes,
            retest_status=req.retest_status,
            evidence_reference=req.evidence_reference,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))


@router.post("/provider-probes", status_code=status.HTTP_201_CREATED)
async def record_provider_probe(
    req: ProviderProbeRecordRequest,
    current_student: Student = Depends(get_current_student),
    ledger: ValidationExecutionLedger = Depends(get_validation_ledger),
):
    try:
        return ledger.record_provider_probe(
            owner_student_id=current_student.id,
            provider=req.provider,
            mode=req.mode,
            live_authorized=req.live_authorized,
            model_identifier=req.model_identifier,
            latency_ms=req.latency_ms,
            outcome=req.outcome,
            fallback_used=req.fallback_used,
            sanitized_error_category=req.sanitized_error_category,
            evidence_reference=req.evidence_reference,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))


@router.post("/android-runs", status_code=status.HTTP_201_CREATED)
async def record_android_run(
    req: AndroidRunRecordRequest,
    current_student: Student = Depends(get_current_student),
    ledger: ValidationExecutionLedger = Depends(get_validation_ledger),
):
    try:
        return ledger.record_android_run(
            owner_student_id=current_student.id,
            case_id=req.case_id,
            device_model=req.device_model,
            android_version=req.android_version,
            browser_version=req.browser_version,
            pwa_mode=req.pwa_mode,
            expected_result=req.expected_result,
            actual_result=req.actual_result,
            outcome=req.outcome,
            defect_severity=req.defect_severity,
            evidence_reference=req.evidence_reference,
            tester_identity=req.tester_identity,
            tester_signoff=req.tester_signoff,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))


@router.post("/pilot-observations", status_code=status.HTTP_201_CREATED)
async def record_pilot_observation(
    req: PilotObservationRecordRequest,
    current_student: Student = Depends(get_current_student),
    ledger: ValidationExecutionLedger = Depends(get_validation_ledger),
):
    try:
        return ledger.record_pilot_observation(
            owner_student_id=current_student.id,
            pseudonymous_id=req.pseudonymous_id,
            board_code=req.board_code,
            language_mode=req.language_mode,
            is_minor=req.is_minor,
            parent_acknowledged=req.parent_acknowledged,
            voluntary_opt_in=req.voluntary_opt_in,
            adult_supervision=req.adult_supervision,
            privacy_notice_shown=req.privacy_notice_shown,
            baseline_score=req.baseline_score,
            immediate_post_score=req.immediate_post_score,
            retention_check_score=req.retention_check_score,
            retention_elapsed_hours=req.retention_elapsed_hours,
            student_confidence_1_to_5=req.student_confidence_1_to_5,
            educator_observation=req.educator_observation,
            technical_incident=req.technical_incident,
            is_synthetic=req.is_synthetic,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))


@router.post("/pilot-observations/{evidence_id}/withdraw")
async def withdraw_pilot_observation(
    evidence_id: str,
    req: PilotWithdrawalRequest,
    current_student: Student = Depends(get_current_student),
    ledger: ValidationExecutionLedger = Depends(get_validation_ledger),
):
    rec, wrong_owner = ledger.withdraw_pilot_observation(
        evidence_id=evidence_id,
        owner_student_id=current_student.id,
        reason=req.reason,
    )
    if wrong_owner:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: Validation evidence belongs to another account.",
        )
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Validation evidence record not found.",
        )
    return rec
