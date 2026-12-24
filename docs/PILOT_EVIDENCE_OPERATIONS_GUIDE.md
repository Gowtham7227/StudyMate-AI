# StudyMate AI — Pilot Evidence & Supervised Operations Guide

> **Participant Protection Boundary:** Do **not** recruit minors, collect real student data, or launch a live cohort until all P0 release blockers (`educator_approvals`, `live_provider_verification`, `physical_android_validation`) are closed.

## 1. Consent, Withdrawal & Retention Rules
1. Every supervised pilot participant record (`POST /api/v1/validation/pilot-observations`) requires:
   - `voluntary_opt_in = true`
   - `parent_acknowledged = true` (mandatory when `is_minor = true`)
   - `adult_supervision = true`
   - `privacy_notice_shown = true`
   - Strict `pseudonymous_id` only (emails, phone numbers, or real `std_` IDs rejected).
2. Immediate withdrawal via `POST /api/v1/validation/pilot-observations/{evidence_id}/withdraw` sets `consent_active=false`, `withdrawn=true`, and excludes the record from cohort aggregation.
3. Delayed retention eligibility strictly enforces the Phase J threshold (`retention_elapsed_hours >= 72.0`). Same-session checks report `retention_eligible=false`.
4. All cohort telemetry carries `causal_claim_prohibited=true`: observed pre/post gains are descriptive only and never claim causal population efficacy.

## 2. Current Execution Status
- **Status:** `Pending` (`0` real human participants; automated preparation uses synthetic/disposable records only).
