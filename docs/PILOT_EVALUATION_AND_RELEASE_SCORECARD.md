# StudyMate AI — Phase U Pilot Evaluation & Release Scorecard

> **Integrity Statement:** This document separates automated engineering and synthetic learning-journey verification from human educator review, live provider verification, physical Android QA, and supervised student pilot evidence. **No gate is marked complete without concrete execution evidence.**

- **Overall Release Status:** `BLOCKED_PENDING_PILOT_EVIDENCE`
- **Controlled Synthetic Preparation Status:** Ready for supervised pilot setup (pending P0 human/device/live checks below)

---

## 1. Evidence-Based Release Scorecard

| Dimension | Status | Evidence / Verification Scope | Unverified Gap |
|---|---|---|---|
| **Engineering Verified** | `VERIFIED (Automated)` | `backend/tests/` offline CI batches (`Batch 1: 32`, `Batch 2: 133`, `Batch 3: 758 passed`), `frontend` Vitest (`19 files / 161 tests`), TypeScript, Vite & Sidepanel builds, GitHub Actions 6/6 jobs (`65c1be0`). | Real production traffic at multi-worker PostgreSQL + Redis scale. |
| **Automated Learning Journeys Verified** | `VERIFIED (Mocked LLM/Voice)` | `backend/tests/test_phase_s_learning_journeys.py` (Journeys A–F & AP SSC / CBSE / ICSE / ISC / BIEAP MPC & BiPC matrix) + `backend/tests/test_phase_u_pilot_validation.py`. | Unscripted student phrasing with live Gemini / Gnani models. |
| **Human Educator Reviewed** | `PENDING_HUMAN_EDUCATOR_REVIEW` | Structured 10-dimension rubric packet ready in [EDUCATOR_REVIEW_TEMPLATE.md](./EDUCATOR_REVIEW_TEMPLATE.md) & `EducatorReviewWorkflow`. | Signed ratings from subject-matter educators across all 8 pilot scenarios. |
| **Live Provider Verified** | `PENDING_LIVE_AUTHORIZATION` | Mock-mode provider validation + failure-mode resilience (`12` fault modes) verified in `validation_harness_service.py` & `prepare_live_provider_validation_cases()`. Mock ON by default; secrets zero-logged. | Explicit live authorization + outside-chat keys for Gemini Text, Gemini Vision, Gnani Prisma STT, Gnani Timbre TTS. |
| **Physical Android Verified** | `PENDING_PHYSICAL_ANDROID_EXECUTION` | Mobile DOM/ARIA/Telugu IME/4MB upload checks passed in `frontend/src/__tests__/AndroidResponsiveness.test.tsx` (`jsdom` only). 14-point hardware sheet prepared in [ANDROID_DEVICE_VALIDATION_CHECKLIST.md](./ANDROID_DEVICE_VALIDATION_CHECKLIST.md). | Real Android phone Chrome testing (mic hardware, barge-in latency, camera autofocus, airplane-mode reconnect, Gboard Telugu). |
| **Student Pilot Completed** | `PENDING_SUPERVISED_PILOT` | `validate_pilot_participant_safeguards()` enforces `parent_acknowledged`, voluntary opt-in, and adult supervision before any real human cohort participates. | Supervised cohort execution with real AP SSC / CBSE / CISCE / BIEAP students. |
| **Learning Effectiveness Measured** | `VERIFIED (Synthetic Longitudinal, Non-Causal)` | `LearningEffectivenessEvaluator` (Phase J `LearningOutcomeService`) tracks initial -> post-explanation -> remediation -> `>=72h` delayed retention -> non-identical transfer probes -> student confidence calibration. | Real cohort longitudinal outcomes; causal claims strictly prohibited without a controlled comparative study. |
| **Privacy & Reliability Verified** | `VERIFIED (Automated Integration)` | Verified in `test_phase_u_pilot_validation.py`, `test_account_deletion_security.py`, `test_audio_lifecycle_hardening.py`: strict `student_id` isolation (`403`/`404`), `parent_acknowledged`, expired audio cleanup, session continuity, immediate access & refresh revocation on `DELETE /api/v1/auth/delete-account`, and PII/transcript redaction from operational logs. | Third-party external privacy/penetration review before public launch. |

---

## 2. Prioritized Release Blockers

1. **[P0] `BLK-EDUCATOR-REVIEW` — Complete Human Educator Pedagogical Sign-Off**
   - *Action:* Have subject teachers complete all 8 board/language scenarios in [EDUCATOR_REVIEW_TEMPLATE.md](./EDUCATOR_REVIEW_TEMPLATE.md) and ingest scores through `EducatorReviewWorkflow.evaluate_reviews()`.
2. **[P0] `BLK-LIVE-PROVIDERS` — Execute Authorized Live Provider Validation**
   - *Action:* Configure API credentials outside chat and run the 4 budget-capped probes in `prepare_live_provider_validation_cases()` (Gemini Text, Gemini Vision, Gnani STT, Gnani TTS) to inspect actual Telugu speech acoustics, handwriting OCR, and billing.
3. **[P0] `BLK-PHYSICAL-ANDROID` — Complete 14-Point Physical Android Hardware QA**
   - *Action:* Execute [ANDROID_DEVICE_VALIDATION_CHECKLIST.md](./ANDROID_DEVICE_VALIDATION_CHECKLIST.md) on real Android 11–14 smartphones over 4G and throttled 3G, recording device model, OS, Chrome version, and pass/fail per item.
4. **[P1] `BLK-SUPERVISED-PILOT` — Run Small Voluntary Supervised Student Pilot**
   - *Action:* Enroll consenting students (`parent_acknowledged=1`, adult supervision) on non-production staging and measure real confidence-vs-mastery calibration and `>=72h` delayed retention.
5. **[P2] `BLK-PROD-CAPACITY` — Production Load Validation**
   - *Action:* Benchmark staging PostgreSQL + Redis under concurrent student traffic (not extrapolated from local `2->4` mocked benchmarks).
