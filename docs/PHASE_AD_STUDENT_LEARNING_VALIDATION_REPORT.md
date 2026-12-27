# StudyMate AI — Phase AD: Real Textbook Teaching & Student Learning Validation Report

- **Date:** 2026-12-27
- **Base Commit:** `9b3a8bd9c17178e21bb078ed29effade3588308e`
- **Certification Status:** `NOT_EDUCATIONALLY_CERTIFIED` (`PENDING_HUMAN_REVIEW`)
- **Execution Mode:** Offline automated validation using disposable SQLite databases, cached official AP/TS SCERT PDFs (`verified_only` isolation preserved), deterministic Python `Fraction`/`math` verification, and offline mock AI providers (`DeterministicJourneyLLM`, `CallableOCRAdapter`). No live paid Gemini/Gnani calls, no `.env` access, no production DB access, and **no fabricated human educator approval**.

---

## 1. Executive Summary

Phase AD evaluated StudyMate AI as an autonomous personal teacher rather than merely a web backend. Across independently derived AP SSC and Telangana SSC Class 9–10 benchmarks (`AD1`–`AD9`), empirical real-PDF ingestion/retrieval audits, and 7-agent end-to-end conversations:

1. **Mastery & Pedagogical Integrity (`AD4`, `AD9`)**: Verified that a single correct answer never establishes `Mastered` or unlocks `challenging` difficulty (`PerformanceAnalyst` defect closed in `backend/app/agents/performance.py`). Confirmed `LearningOutcomeService` cleanly isolates activity completion, immediate understanding, unfamiliar problem transfer (rejecting memorized echo prompts), and delayed retention (`< 12 h` vs `>= 72 h`).
2. **Real Official PDF Retrieval & Noise Fix (`AD6`)**: Empirical testing against cached AP Class 9 Maths Sem 2 (`811` passages), AP Class 9 Physical Science Sem 1 (`775` passages), and TS Class 9 Physical Science EM (`2,081` passages) exposed a critical `.limit(400)` truncation defect in `TextbookRetrievalService.retrieve_passages` that dropped Chapters 4+ in TS Physics and Chapters 11+ in AP Maths, letting TOC/`INDEX` pages outrank real lessons. Raised the scoped candidate ceiling to `5000` and downweighted `INDEX`/`CONTENTS` rows (`score *= 0.25`); re-testing hit exact target chapters across all 5 probes while keeping unpromoted official documents blocked (`verified_only=True -> 0 hits`).
3. **Educational Quality Gates (`AD5`)**: Closed an ambiguity-detection gap in `QuestionQualityValidator` (`backend/app/services/question_intelligence_service.py`) so phrasing like `"as shown in the figure below"` without an attached diagram is now blocked.
4. **Honest Limitations Still Requiring Human Review / OCR**: Official PDF text layers in AP Class 9 Maths Sem 1 (`21.31 MB`, custom CID/Type3 bytes on PDF pg 13) and Sem 2 (`20.73 MB`, legacy fonts `PallaviBold`, `Priyaanka`, `Natyamayuri`, `BapuBold` across `308` pages, inline formula RHS omissions on PDF pg 115) cannot be auto-promoted to `verified_official` without validated OCR and qualified teacher sign-off.

---

## 2. Independent Benchmark & Subject Accuracy (`AD1`, `AD3`)

11 core deterministic benchmark items were constructed independently using exact `Fraction` / `math` calculations (never derived from StudyMate AI outputs) spanning AP SSC Class 9 Mathematics Sem 1 & 2, AP SSC Class 9 Physical Science Sem 1, AP SSC Class 10 Mathematics, and Telangana SSC Class 9 Physical Science EM (see `docs/PHASE_AD_TEACHING_CONVERSATION_BENCHMARK.md` and `backend/tests/test_phase_ad_student_learning.py`).

### Observed Fast-Path & Evaluation Behavior
- **Exact Algebraic & Arithmetic Equivalence**: Exact numeric values (`2`, `25`, `1.5`), fractions (`3/2`), and symbol-matched SI quantities (`10 N` vs `10 n` / `10N`, `298 K` vs `298 k` / `298K`, `18 g/mol`, `6 cm^2`) pass `_is_math_equivalent()` and deterministic evaluation.
- **Sign Error & Unit Enforcement**: Opposite signs (`-2, -3` vs `2, 3`) and wrong/missing SI units (`10 kg` vs `10 N`) are rejected (`is_correct=False`), with `EvaluationIntelligenceService.evaluate_deterministic_nuanced` awarding `0.7` partial credit for correct magnitude + unit mismatch and `0.4`–`0.6` for sign inversion.
- **Intentional Fast-Path Boundaries (Observed)**:
  - Unordered comma tuples (`"3, 2"` vs `"2, 3"`) intentionally do **not** auto-pass `_is_math_equivalent()` so ordered Cartesian coordinates `(x, y)` are never falsely marked equivalent; they route safely to semantic LLM grading.
  - Multi-word prefixes (`"remainder = 2"`), exponent shorthands (`"6 cm2"`), and spelled-out units (`"298 kelvin"`, `"10 newtons"`) also fall back to LLM semantic evaluation rather than deterministic regex matching.

---

## 3. Defects Uncovered & Closed in Phase AD

| ID | Area | Observed Root Cause | Fix Applied | Verification Result |
| :--- | :--- | :--- | :--- | :--- |
| `AD-DEF-01` | Mastery Evidence (`AD4`) | `PerformanceAnalyst.execute()` allowed `status = "Mastered"` and `recommended_difficulty = "challenging"` when a prior `mastery_score` was `>= 0.80` despite `evidence_level` being `"none"` or `"insufficient"`. | Added explicit guard in `backend/app/agents/performance.py` capping `status` to `"Practicing"` and `recommended_difficulty` to `"medium"` whenever `evidence_level in ("none", "insufficient")`. | Verified via `test_ad4_performance_analyst_never_claims_mastered_on_insufficient_evidence` & full multi-turn E2E test. |
| `AD-DEF-02` | Textbook Retrieval (`AD6`) | `TextbookRetrievalService.retrieve_passages` queried `.limit(400)` unordered rows, omitting passages >400 (`9_maths_sem2.pdf` has `811` passages; `ts9_phy.pdf` has `2,081`). `"Curved surface area of cone sphere"` hit Ch 10 Heron's Formula and `"Refraction of light plane surfaces"` hit Ch 1 `INDEX`. | Raised candidate ceiling to `stmt.limit(5000)` and applied `score *= 0.25` penalty to `INDEX`/`CONTENTS` table passages in `backend/app/services/textbook_knowledge_service.py`. | Re-tested both on real PDFs (audit `task-23786`: Ch 11 pg 135 & Ch 4 pg 74 ranked #1) and unit regression `test_ad6_ad7_retrieval_depth_toc_downweight_and_state_isolation`. |
| `AD-DEF-03` | Question Ambiguity (`AD5`) | `_DIAGRAM_CONTEXT_REQUIRED_RE` checked `"from the figure shown"` but missed `"as shown in the figure below"` when no diagram attachment existed. | Expanded `_DIAGRAM_CONTEXT_REQUIRED_RE` in `backend/app/services/question_intelligence_service.py` while keeping spatial-reference scoping. | Verified via `test_ad5_quiz_quality_gates_and_evaluation_safeguards`. |

---

## 4. Real Official Textbook Empirical Audit (`AD6`, `AD7`)

Executed against cached official PDFs in disposable `$TEMP/phase_ad_pdf_audit.db` without calling `verify_and_promote_document` (all documents remained `pending_verification` / `awaiting_verification`):

| Textbook Document | Board | Passages Extracted | Verified-Only Student Hits | Audit Probe Chapter Rank #1 (After Fix) | Legacy Fonts / Extraction Finding |
| :--- | :--- | :---: | :---: | :--- | :--- |
| AP SCERT Cl 9 Maths Sem 2 (`9_maths_sem2.pdf`, 20.73 MB) | `ap_ssc` | `811` (`6` entries) | `0` (blocked safely) | Ch 10 *Heron's Formula* (pg 115) & Ch 11 *Surface Areas and Volumes* (pg 135) | Legacy fonts (`PallaviBold`, `Priyaanka`, `Natyamayuri`, `BapuBold`) on `308` pages; pg 115 drops inline RHS math expressions (`Area of triangle =`). |
| AP SCERT Cl 9 Maths Sem 1 (`9_maths_sem1.pdf`, 21.31 MB) | `ap_ssc` | *(Audited via PyMuPDF)* | `—` | Ch 1 detected on PDF pg 13 | Custom glyph/CID control bytes (`\x02\x03...`) present on Ch 1 title page; rejected by `_is_clean_textbook_text()` rather than trusted blindly. |
| AP SCERT Cl 9 Phy Sci Sem 1 (`9_physics_sem1.pdf`, 14.13 MB) | `ap_ssc` | `775` (`5` entries) | `0` (blocked safely) | Ch 1 *Matter in Our Surroundings* (pg 18) | English prose extracts cleanly; bilingual Telugu index lines contain legacy bytes caught by cleanliness filter. |
| SCERT TS Cl 9 Phy Sci EM (`ts9_phy.pdf`, 7.39 MB) | `ts_ssc` | `2,081` (`12` entries) | `0` (blocked safely) | Ch 3 *Laws of Motion* (pg 55) & Ch 4 *Refraction of Light at Plane Surfaces* (pg 74) | Clean English extraction (`3.0x10^8` / superscript spacing minor variance in `pypdf` vs `pymupdf`); `ts_ssc` vs `ap_ssc` cross-state isolation verified (`0` leakage). |

### OCR Uncertainty & Bilingual Speech Verification (`AD7`)
- **`CallableOCRAdapter` Low Confidence (`0.45 < 0.75`) on `9_maths_sem2.pdf`**: Preserved `ocr_uncertain=True` and blocked corrupted synthetic OCR strings from replacing text (`low_conf_blocks_corrupt_telugu=True`). High-confidence OCR (`0.88`) recorded `ocr_used=True, ocr_uncertain=False`.
- **English / Telugu / Tanglish Speech (`speech_cleaner.py`)**: `$$a^2 + b^2 = c^2$$` normalized without leading-period artifact; mixed Telugu-LaTeX (`**త్రిభుజం** వైశాల్యం $$A = \frac{1}{2} b h$$`) retained Telugu Unicode cleanly (`test_ad7_telugu_english_tanglish_tts_and_legacy_ocr_uncertainty`).

---

## 5. Multi-Agent Coordination & Outcome Assurance (`AD2`, `AD8`, `AD9`)

Verified via `test_ad2_ad4_ad8_ad9_full_teaching_conversation_and_outcomes` using FastAPI routes (`/api/v1/auth/register`, `/api/v1/curriculum/profile`, `/api/v1/tutor/turn`, `/api/v1/progress/knowledge-profile`), `create_agent_graph()`, and `LearningOutcomeService`:
- **All 7 Agents Coordinated Seamlessly**:
  - `MasterOrchestrator` -> `TeachingAgent` (concept explanation + follow-up)
  - `QuizAgent` (foundational `easy` question when evidence is insufficient)
  - `EvaluationAgent` + `PerformanceAnalyst` + remedial `TeachingAgent` (detected `-2, -3` sign error, kept mastery/evidence insufficient, taught correction step-by-step)
  - `StudyPlanner` (generated revision plan prioritizing weak topic)
  - `StudentMentor` (responded appropriately to exam stress/discouragement)
- **Strict Separation of Learning Claims (`AD9`)**:
  - Completing lessons/quizzes (`activity`) and passing 1 check (`immediate_understanding`) kept `topics_strong == 0` and `retention_verified == False`.
  - Same-session follow-ups (`2 h` apart `< 12 h`) stayed `retention_verified=False`.
  - Delayed checks (`96 h`, `74 h` ago `>= 72 h`) transitioned retention to verified (`True`) only when spaced evidence existed in disposable DB.
  - **Simulated vs Real Boundary**: Automated conversations measure **workflow and deterministic logic behavior under mocked LLM responses**, not empirical human student learning gains.

---

## 6. Governance Notice & Sign-Off Gates

- **`EDUCATIONAL_CERTIFICATION_STATUS`**: `NOT_EDUCATIONALLY_CERTIFIED`
- **`HUMAN_EDUCATOR_REVIEW`**: `PENDING_HUMAN_REVIEW`
- **Remaining Prerequisites Before Controlled Pilot**:
  1. Qualified AP/TS Mathematics and Physical Science educators must grade the 8 pilot scenarios and Phase AD textbook benchmarks using `EDUCATOR_REVIEW_TEMPLATE.md`.
  2. Validated OCR pass required for AP SCERT legacy Telugu/math equation PDFs before any official document may be promoted to `verified_official`.
  3. Live Gemini Text, Gemini Vision, Gnani Prisma STT, and Gnani Timbre TTS verification under `LIVE_PROVIDER_VALIDATION_RUNBOOK.md` authorization.
