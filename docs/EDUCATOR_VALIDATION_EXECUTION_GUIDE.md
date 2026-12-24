# StudyMate AI — Educator Validation Execution Guide

> **Integrity Rule:** Automated checks never substitute for human pedagogical sign-off. Do not submit synthetic, bot, or placeholder signatures; all eight scenarios remain `Pending` until signed educator evidence is submitted.

## 1. Execution Workflow
1. Authenticate reviewer/operator session and assign each scenario ID from [EDUCATOR_REVIEW_TEMPLATE.md](./EDUCATOR_REVIEW_TEMPLATE.md):
   - `pilot_ap_ssc_8_math_te` (AP SSC Class 8 Math, Telugu)
   - `pilot_ap_ssc_10_phys_tanglish` (AP SSC Class 10 Physical Science, Tanglish)
   - `pilot_cbse_9_science_en` (CBSE Class 9 Science, English)
   - `pilot_cbse_10_math_tanglish` (CBSE Class 10 Math, Tanglish)
   - `pilot_icse_10_physics_en` (ICSE Class 10 Physics, English)
   - `pilot_isc_12_chem_en` (ISC Class 12 Chemistry, English)
   - `pilot_bieap_mpc_1_math_en_te` (AP Intermediate Year 1 MPC Math, Telugu/English)
   - `pilot_bieap_bipc_2_botany_en` (AP Intermediate Year 2 BiPC Botany, English)
2. Score all **10 rubric criteria** (`1`–`5`) and declare qualification (`reviewer_id` + `reviewer_qualification`).
3. Classify defects using `none`, `minor`, `major`, or `critical_blocker`.
4. Any `critical_blocker` blocks `educator_approvals` until remediated (`retest_status = fixed_reverified`).
5. Submit via `POST /api/v1/validation/educator-reviews` (expires after `30` days requiring revalidation).

## 2. Current Execution Status
- **Status:** `Pending` (`0/8` signed scenarios completed; no fake reviews generated).
