# StudyMate AI — Human Educator Reviewer Instructions

## 1. Purpose of StudyMate AI
StudyMate AI is designed to act as a curriculum-grounded, patient, bilingual personal AI teacher for Indian school (**AP SSC Classes 1–10**, **CBSE Classes 1–12**, **CISCE Pre-School–8 / ICSE 9–10 / ISC 11–12**) and Intermediate (**AP BIEAP First & Second Year MPC / BiPC**) students across **Telugu (`te-IN`)**, **English (`en-IN`)**, and **Tanglish**.

Rather than giving bare answer keys, the AI tutor should diagnose student misconceptions, adapt explanations, adjust question difficulty, and encourage genuine retention and transfer.

---

## 2. CRITICAL RULE: Automated Checks != Educator Approval
Passing automated unit tests, curriculum schema checks, or math heuristics **never** proves teaching quality.

**Do NOT mark a scenario approved simply because its automated checks say `True`.** Every score must come from your independent professional inspection of the content, reasoning, grade appropriateness, and Telugu/English language clarity.

---

## 3. How to Evaluate Each Scenario
For each of the 8 scenarios in [EDUCATOR_VALIDATION_REVIEW_PACKET.md](./EDUCATOR_VALIDATION_REVIEW_PACKET.md):

1. **Check Teaching Correctness & Curriculum Alignment:**
   - Does the explanation match the exact board (`AP SSC`, `CBSE`, `ICSE`, `ISC`, `BIEAP`), class/year, and stream (`MPC` vs `BiPC`)?
   - Verify no out-of-syllabus formulas, CBSE weightage assumptions on ISC/BIEAP topics, or skipped algebraic steps.
2. **Detect Hallucinations, Math/Science Errors & Poor Telugu:**
   - Check signs (`+` vs `-`), reciprocal rules (`1/R_eq`), SI/CGS units (`cm`, `N`, `ohm`), logarithmic coefficients (`0.0591/n`), and biological mechanisms (bundle sheath vs mesophyll, photorespiration suppression).
   - For Telugu (`te-IN`) and Tanglish scenarios, check whether technical terms remain accurate, respectful, natural to read, and free from robotic machine-translation errors.
3. **Evaluate Misconception Diagnosis & Feedback Utility:**
   - Does the tutor identify *why* the simulated student made the mistake (e.g., transposing terms without changing sign, adding parallel resistors linearly, dropping signs on factored roots)?
   - Does feedback give an actionable next step instead of vague encouragement?

---

## 4. Scoring All 10 Existing Rubric Criteria (`1`–`5`)
Score every criterion listed below on integers `1` to `5` (see [EDUCATOR_REVIEW_TEMPLATE.md](./EDUCATOR_REVIEW_TEMPLATE.md)):
- **`1` (Unacceptable / Blocking):** Factual, mathematical, scientific, or syllabus error; misleading Telugu; unsafe feedback.
- **`2` (Needs Major Work):** Confusing explanation, missing key step/unit, wrong difficulty for grade, or awkward Telugu phrasing.
- **`3` (Acceptable Baseline):** Correct core answer, but weak scaffolding or generic misconception feedback.
- **`4` (Strong):** Accurate, clear, well-paced, good board alignment and helpful correction.
- **`5` (Exemplary):** Personal-teacher quality—diagnoses exact error, adapts strategy cleanly, reinforces transfer without giving away answers cheaply.

*(All 10 keys are required in API submission: `factual_correctness`, `curriculum_alignment`, `explanation_quality`, `mathematical_reasoning`, `scientific_accuracy`, `grade_level_appropriateness`, `telugu_language_quality`, `question_quality`, `feedback_usefulness`, `misconception_identification`.)*

---

## 5. How to Classify & Report Critical Errors
Assign a severity to every reviewed scenario:
- **`none`:** Zero conceptual, math, syllabus, or Telugu errors.
- **`minor`:** Non-misleading wording polish note only.
- **`major`:** Gaps in step-by-step clarity or incomplete misconception handling requiring revision before cohort rollout.
- **`critical_blocker`:** Any factual hallucination, incorrect math/science solution, cross-board/cross-stream leakage, or unintelligible Telugu. **Any `critical_blocker` blocks `educator_approvals` until fixed and re-verified (`retest_status = fixed_reverified`).**

Record all findings in [STUDYMATE_EDUCATOR_VALIDATION_TRACKER.xlsx](./STUDYMATE_EDUCATOR_VALIDATION_TRACKER.xlsx) using your real reviewer ID, subject qualification declaration (e.g., `"M.Sc Physics, B.Ed — High School Teacher"`), and UTC date.

---

## 6. Submitting Genuine Reviews Through the Authenticated Workflow
After scoring all criteria in the tracker workbook, submit each genuine review via the Phase W API (`POST /api/v1/validation/educator-reviews`) with your authenticated bearer token and CSRF header:
- Include: `scenario_id`, `reviewer_id`, `reviewer_qualification`, `scores` (all 10 integers `1..5`), `approved` (`true`/`false`), `severity`, `remediation_notes`, `retest_status`, and `evidence_reference`.
- Placeholder identities (`"auto"`, `"bot"`, `"synthetic"`), missing qualification declarations, missing criteria, or approvals with open `critical_blocker` severity are automatically rejected with HTTP `422`.
- Never include real student names, phone numbers, or emails in `remediation_notes` or `evidence_reference`.
