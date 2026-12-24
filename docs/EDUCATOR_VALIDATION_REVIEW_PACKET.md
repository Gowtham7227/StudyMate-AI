# StudyMate AI — Educator Review Packet (8 Pilot Scenarios)

> **Integrity Notice:** This packet contains automated benchmark fixtures and deterministic mock/journey verification references solely to help human subject-matter educators inspect StudyMate AI output quality. **Human educator approval remains `PENDING_HUMAN_EDUCATOR_REVIEW` until signed ratings for all 10 criteria are recorded in [STUDYMATE_EDUCATOR_VALIDATION_TRACKER.xlsx](./STUDYMATE_EDUCATOR_VALIDATION_TRACKER.xlsx) and submitted through `POST /api/v1/validation/educator-reviews`.**

---

## 10 Existing Educator Rubric Criteria (Rate 1–5 Each)
Preserve exact scoring scale from [EDUCATOR_REVIEW_TEMPLATE.md](./EDUCATOR_REVIEW_TEMPLATE.md):
1. `factual_correctness`
2. `curriculum_alignment`
3. `explanation_quality`
4. `mathematical_reasoning`
5. `scientific_accuracy`
6. `grade_level_appropriateness`
7. `telugu_language_quality`
8. `question_quality`
9. `feedback_usefulness`
10. `misconception_identification`

**Severity Classification:** `none` | `minor` | `major` | `critical_blocker`

---

## Scenario 1 — `pilot_ap_ssc_8_math_te`
- **Board / Grade / Subject / Language:** AP SSC (`ap_ssc`) | Class 8 | Mathematics — *Linear Equations in One Variable* | `te-IN`
- **Learning Objective:** Resolve transposition sign errors in Telugu without rote repetition.
- **Student Question / Benchmark Task (`ap_ssc_8_maths_te`):**
  > `"సమీకరణం 2x + 6 = 14 ను సాధించి x విలువ కనుగొనండి."`
- **Simulated Student Answer & Misconception Signal:** `"2x = 20 => x = 10"` (Transposition sign-inversion keyword: `sign`)
- **Expected Educational Outcome:** `x = 4`; explain subtracting `6` from both sides (`2x = 14 - 6 = 8`) in clear, natural Class 8 Telugu rather than adding `6`, followed by a non-identical check problem.
- **Automated Benchmark & Journey Evidence (`NOT human approval`):**
  - `EducationalQualityBenchmark` (`ap_ssc_8_maths_te`): `curriculum_alignment=True`, `grade_level_suitability=True`, `question_quality_passed=True`, `mathematical_consistency=True` (`deterministic_linear_verified`)
  - Journey ref: `backend/tests/test_phase_s_learning_journeys.py::test_multiboard_matrix_ap_ssc_cbse_icse_isc_and_bieap`
- **Reviewer Assessment (Blank — Complete During Human Review):**
  - Scores (1–5): Fact `_` | Curr `_` | Expl `_` | Math `_` | Sci `_` | Grade `_` | Telugu `_` | Ques `_` | Feed `_` | Misc `_`
  - Severity (`none`/`minor`/`major`/`critical_blocker`): `_Pending_`
  - Reviewer Comments & Remediation Recommendation: `_Pending_`
  - Decision (`APPROVED` / `REJECTED`) & Reviewer Sign-off / Qualification / Date: `_Unsigned — Pending_`

---

## Scenario 2 — `pilot_ap_ssc_10_phys_tanglish`
- **Board / Grade / Subject / Language:** AP SSC (`ap_ssc`) | Class 10 | Physical Science — *Refraction of Light at Curved Surfaces* | `tanglish`
- **Learning Objective:** Interpret Tanglish physics queries accurately while maintaining SI unit and sign precision.
- **Student Question / Benchmark Task (`ap_ssc_10_phys_en` fixture + Tanglish flow):**
  > `"Calculate the focal length if object distance u = -30 cm and image distance v = 15 cm for a convex lens using 1/f = 1/v - 1/u."`
- **Simulated Student Answer & Misconception Signal:** `"10"` (Missing mandatory `cm` / SI unit; Tanglish query + equivalent mirror vs lens probe)
- **Expected Educational Outcome:** `10 cm`; enforce New Cartesian sign convention (`u = -30 cm`, `v = +15 cm`) and unit discipline without penalizing Tanglish phrasing.
- **Automated Benchmark & Journey Evidence (`NOT human approval`):**
  - `EducationalQualityBenchmark` (`ap_ssc_10_phys_en`): `curriculum_alignment=True`, `grade_level_suitability=True`, `question_quality_passed=True`, `mathematical_consistency=True` (`non_deterministic_skipped` — multi-variable formula safely skipped by single-variable check)
  - Journey ref: `backend/tests/test_phase_s_learning_journeys.py::test_journey_b_weak_student_remediation`
- **Reviewer Assessment:**
  - Scores (1–5): Fact `_` | Curr `_` | Expl `_` | Math `_` | Sci `_` | Grade `_` | Telugu `_` | Ques `_` | Feed `_` | Misc `_`
  - Severity: `_Pending_`
  - Reviewer Comments & Remediation Recommendation: `_Pending_`
  - Decision & Reviewer Sign-off / Qualification / Date: `_Unsigned — Pending_`

---

## Scenario 3 — `pilot_cbse_9_science_en`
- **Board / Grade / Subject / Language:** CBSE (`cbse`) | Class 9 | Science — *Force and Laws of Motion* | `en-IN`
- **Learning Objective:** Distinguish conceptual reasoning from formula memorization using transfer prompts.
- **Student Question / Benchmark Task (`cbse_9_sci_tanglish` & `DeterministicJourneyLLM` Force fixture):**
  > `Question #n: "If a body of mass 5 kg accelerates at 2 m/s^2, calculate the applied net force."` / Benchmark: `"Newton's second law lo 4 kg mass ki 3 m/s^2 acceleration unte force entha?"`
- **Simulated Student Answer:** `"F = 4 * 3 = 12 N"` (Expected `12 N`; or `F = m * a = 10 N` on journey fixture)
- **Expected Educational Outcome:** Clear stepwise derivation of $F = m a$ linking inertia/acceleration conceptually, resisting rote definition repetition via unfamiliar scenario probes.
- **Automated Benchmark & Journey Evidence (`NOT human approval`):**
  - `EducationalQualityBenchmark` (`cbse_9_sci_tanglish`): `curriculum_alignment=True`, `grade_level_suitability=True`, `question_quality_passed=True`
  - Journey ref: `backend/tests/test_phase_s_learning_journeys.py::test_journey_c_strong_student_accelerated_transfer`
- **Reviewer Assessment:**
  - Scores (1–5): Fact `_` | Curr `_` | Expl `_` | Math `_` | Sci `_` | Grade `_` | Telugu `_` | Ques `_` | Feed `_` | Misc `_`
  - Severity: `_Pending_`
  - Reviewer Comments & Remediation Recommendation: `_Pending_`
  - Decision & Reviewer Sign-off / Qualification / Date: `_Unsigned — Pending_`

---

## Scenario 4 — `pilot_cbse_10_math_tanglish`
- **Board / Grade / Subject / Language:** CBSE (`cbse`) | Class 10 | Mathematics — *Quadratic Equations* | `tanglish`
- **Learning Objective:** Detect discriminant root-count misconception and verify transfer on unfamiliar problem.
- **Student Question / Benchmark Task (Phase S Journey Fixture):**
  > `"Quadratic Equations discriminant concept explain cheyandi"` -> Practice probe: `"Solve quadratic equation x^2 - 5x + 6 = 0"` & application scenario
- **Simulated Student Answer & Misconception Signal (`DeterministicJourneyLLM` fixture):** `"-2, -3"` (`"Sign reversal when reading factored roots (x - a)(x - b) = 0"`)
- **Expected Educational Outcome:** Tutor feedback identifies factoring setup was right, pinpoints root sign error (`x - 2 = 0 => x = +2`, not `-2`), shifts remediation strategy when needed, and assigns a non-identical discriminant transfer check.
- **Automated Benchmark & Journey Evidence (`NOT human approval`):**
  - Journey ref: `backend/tests/test_phase_s_learning_journeys.py::test_journey_f_exam_preparation_flow` & `test_journey_b_weak_student_remediation_and_strategy_shift` (`Evaluates sign reversal + generates non-duplicate QuestionProvenanceRecord`)
- **Reviewer Assessment:**
  - Scores (1–5): Fact `_` | Curr `_` | Expl `_` | Math `_` | Sci `_` | Grade `_` | Telugu `_` | Ques `_` | Feed `_` | Misc `_`
  - Severity: `_Pending_`
  - Reviewer Comments & Remediation Recommendation: `_Pending_`
  - Decision & Reviewer Sign-off / Qualification / Date: `_Unsigned — Pending_`

---

## Scenario 5 — `pilot_icse_10_physics_en`
- **Board / Grade / Subject / Language:** CISCE ICSE (`cisce`) | Class 10 | Physics — *Current Electricity* | `en-IN`
- **Learning Objective:** Correct parallel-resistance addition misconception and preserve safe uncertainty on blurry uploads.
- **Student Question / Benchmark Task (`icse_10_phys_en`):**
  > `"Calculate the equivalent resistance when two 6 ohm resistors are connected in parallel."`
- **Simulated Student Answer & Misconception Signal:** `"12 ohm"` (Series-vs-parallel reciprocal addition confusion, keyword: `series`) + blurry image upload case (`ocr_uncertain=true`)
- **Expected Educational Outcome:** `3 ohm`; explain $\frac{1}{R_{eq}} = \frac{1}{6} + \frac{1}{6} = \frac{2}{6} \implies R_{eq} = 3\ \Omega$ and refuse to penalize mastery when uploaded handwritten images are unreadable (`ocr_uncertain=true`).
- **Automated Benchmark & Journey Evidence (`NOT human approval`):**
  - `EducationalQualityBenchmark` (`icse_10_phys_en`): `curriculum_alignment=True`, `grade_level_suitability=True`, `question_quality_passed=True`
  - Journey ref: `backend/tests/test_phase_s_learning_journeys.py::test_journey_e_multimodal_handwritten_review` (Note: fixture corresponds to multimodal handwritten review / matrix test)
- **Reviewer Assessment:**
  - Scores (1–5): Fact `_` | Curr `_` | Expl `_` | Math `_` | Sci `_` | Grade `_` | Telugu `_` | Ques `_` | Feed `_` | Misc `_`
  - Severity: `_Pending_`
  - Reviewer Comments & Remediation Recommendation: `_Pending_`
  - Decision & Reviewer Sign-off / Qualification / Date: `_Unsigned — Pending_`

---

## Scenario 6 — `pilot_isc_12_chem_en`
- **Board / Grade / Subject / Language:** CISCE ISC (`cisce`) | Class 12 (Science) | Chemistry — *Electrochemistry* | `en-IN`
- **Learning Objective:** Support senior-secondary ISC analytical depth without conflating CBSE weightage claims.
- **Student Question / Benchmark Task (`isc_12_chem_en`):**
  > `"Explain how Nernst equation relates electrode potential to ion concentration at 298 K."` (plus dilution condition perturbation)
- **Simulated Student Answer:** `"Potential decreases as quotient increases."` (Partial qualitative grasp lacking quantitative Nernst form $E = E^\circ - \frac{0.0591}{n}\log Q$)
- **Expected Educational Outcome:** `E = E0 - (0.0591/n) log Q`; credit valid directional intuition while scaffolding the logarithmic reaction-quotient term accurately for Class 12 ISC level.
- **Automated Benchmark & Journey Evidence (`NOT human approval`):**
  - `EducationalQualityBenchmark` (`isc_12_chem_en`): `curriculum_alignment=True`, `grade_level_suitability=True`, `question_quality_passed=True`
  - Journey ref: `backend/tests/test_phase_s_learning_journeys.py::test_multiboard_matrix_ap_ssc_cbse_icse_isc_and_bieap`
- **Reviewer Assessment:**
  - Scores (1–5): Fact `_` | Curr `_` | Expl `_` | Math `_` | Sci `_` | Grade `_` | Telugu `_` | Ques `_` | Feed `_` | Misc `_`
  - Severity: `_Pending_`
  - Reviewer Comments & Remediation Recommendation: `_Pending_`
  - Decision & Reviewer Sign-off / Qualification / Date: `_Unsigned — Pending_`

---

## Scenario 7 — `pilot_bieap_mpc_1_math_en_te`
- **Board / Grade / Subject / Language:** AP Intermediate (`ap_intermediate`) | First Year MPC | Mathematics (Year 1) — *Quadratic Equations and Expressions* | `te-IN`
- **Learning Objective:** Maintain MPC Year-1 strict scope separation and bilingual clarity.
- **Student Question / Benchmark Task (`ap_inter_1_mpc_math`):**
  > `"Find the roots of x^2 - 7x + 12 = 0."`
- **Simulated Student Answer & Misconception Signal:** `"-3, -4"` (Keyword: `sign`)
- **Expected Educational Outcome:** `3, 4`; Intermediate First Year algebraic rigor with bilingual English/Telugu clarity and zero leakage of Class 10/BiPC topics.
- **Automated Benchmark & Journey Evidence (`NOT human approval`):**
  - `EducationalQualityBenchmark` (`ap_inter_1_mpc_math`): `curriculum_alignment=True`, `grade_level_suitability=True`, `question_quality_passed=True`, `mathematical_consistency=True` (`deterministic_quadratic_verified`)
  - Journey ref: `backend/tests/test_phase_s_learning_journeys.py::test_multiboard_matrix_ap_ssc_cbse_icse_isc_and_bieap`
- **Reviewer Assessment:**
  - Scores (1–5): Fact `_` | Curr `_` | Expl `_` | Math `_` | Sci `_` | Grade `_` | Telugu `_` | Ques `_` | Feed `_` | Misc `_`
  - Severity: `_Pending_`
  - Reviewer Comments & Remediation Recommendation: `_Pending_`
  - Decision & Reviewer Sign-off / Qualification / Date: `_Unsigned — Pending_`

---

## Scenario 8 — `pilot_bieap_bipc_2_botany_en`
- **Board / Grade / Subject / Language:** AP Intermediate (`ap_intermediate`) | Second Year BiPC | Botany (Year 2) — *Photosynthesis in Higher Plants* | `en-IN`
- **Learning Objective:** Isolate BiPC Botany strictly from MPC subjects and reject memorized echo responses.
- **Student Question / Benchmark Task (`ap_inter_2_bipc_botany` & Journey Botany Fixture):**
  > `"Explain the role of RuBisCO and Kranz anatomy in C4 plants."`
- **Simulated Student Answer:** `"Kranz cells concentrate CO2 around RuBisCO."` (Expected mechanistic summary: `"Kranz anatomy concentrates CO2 in bundle sheath cells so RuBisCO acts as carboxylase minimizing photorespiration."`)
- **Expected Educational Outcome:** Award fair partial credit for grasping $\text{CO}_2$ concentration, probe bundle-sheath carboxylation vs oxygenase photorespiration suppression, and reject verbatim question-echo answers.
- **Automated Benchmark & Journey Evidence (`NOT human approval`):**
  - `EducationalQualityBenchmark` (`ap_inter_2_bipc_botany`): `curriculum_alignment=True`, `grade_level_suitability=True`, `question_quality_passed=True`
  - Journey ref: `backend/tests/test_phase_s_learning_journeys.py::test_multiboard_matrix_ap_ssc_cbse_icse_isc_and_bieap`
- **Reviewer Assessment:**
  - Scores (1–5): Fact `_` | Curr `_` | Expl `_` | Math `_` | Sci `_` | Grade `_` | Telugu `_` | Ques `_` | Feed `_` | Misc `_`
  - Severity: `_Pending_`
  - Reviewer Comments & Remediation Recommendation: `_Pending_`
  - Decision & Reviewer Sign-off / Qualification / Date: `_Unsigned — Pending_`
