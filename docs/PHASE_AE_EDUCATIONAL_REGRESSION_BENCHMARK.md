# StudyMate AI — Phase AE: Continuous Educational Regression Benchmark

- **Date:** 2026-12-27
- **Suite File:** `backend/tests/test_phase_ae_reliability_benchmark.py`
- **Human Certification:** `PENDING_HUMAN_REVIEW` (`NOT_EDUCATIONALLY_CERTIFIED`)
- **Comparison Baseline:** Phase AD (`255219a719c03522994f955023607141cc166945`) -> Backend Offline CI count increased from **`969` passed** (`32 + 133 + 804`) to **`977` passed, `2` skipped, `0` failed** (+`7` Phase AE test functions + multi-category governance checks).

---

## 1. Benchmark Summary & Category-Wise Results

Executed across `test_ae1_*` through `test_ae8_ae9_*` (`12` named continuous regression categories in `test_ae8_ae9_continuous_benchmark_and_seven_agent_governance` plus unit matrix in [PHASE_AE_ANSWER_VERIFICATION_MATRIX.xlsx](file:///C:/Users/gowth/AI-Student-Tutor-Publish/docs/PHASE_AE_ANSWER_VERIFICATION_MATRIX.xlsx)):

| Category | Case IDs | Total Offline Cases | Passed | Failed | Human Review | Verified Behavior & Evidence |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| Maths Equivalence & Multi-Step Reasoning | `AE-M-01..05` | 5 | 5 | 0 | `PENDING_HUMAN_REVIEW` | Fractions/decimals, `cm2 <-> cm^2`, lucky final answer on invalid Step 1 capped (`0.5, is_correct=False`), prior valid step + slip (`0.60`), valid multi-step (`1.0`). |
| Physical Science Units & Laws | `AE-PS-01..04` | 4 | 4 | 0 | `PENDING_HUMAN_REVIEW` | `10 newtons == 10 N`, `298 kelvin == 298 K`, `1 km == 1000 m`, dimensional error `10 kg` vs `10 N` yields `0.70` (`is_correct=False`). |
| Biological Science Grounding | `AE-BIO-01..02` | 2 | 2 | 0 | `PENDING_HUMAN_REVIEW` | Cross-subject guard blocks Ohm's law / refraction; pending Bio doc returns `[]` under `verified_only=True`. |
| Telugu & Speech / OCR | `AE-TE-01..03` | 3 | 3 | 0 | `PENDING_HUMAN_REVIEW` | Clean Telugu Unicode vs OCR provenance (`source_kind`), garbled `\ufffd` / orphan vowel signs blocked, `$$...$$` no leading-period speech check. |
| English & Tanglish Handling | `AE-EN-01` | 1 | 1 | 0 | `PENDING_HUMAN_REVIEW` | Spoken mode detection on Tanglish prompt + partial conceptual prose score (`0.50`). |
| AP/TS State Separation & Retrieval | `AE-PR-01` | 1 | 1 | 0 | `PENDING_HUMAN_REVIEW` | `validate_state_board_pair("telangana", "ap_ssc")` raises `ValueError`; pending documents never leak into student prompts. |
| Strategy Calibration & Governance | `AE-ST-01..03` | 3 | 3 | 0 | `PENDING_HUMAN_REVIEW` | Anti-overreaction retained (`n=4, rate=0.85`), overconfident miss routes to Socratic check, autonomous code/prompt edits rejected. |
| Longitudinal Mastery (`12h/72h/168h`) | `AE-LT-01..03` | 3 | 3 | 0 | `PENDING_HUMAN_REVIEW` | Repeat `<12h` stays unverified; spaced `75h+180h` -> `long_term_retained`; later failures trigger `retention_lapsed`. |
| 7-Agent Coordination & Error Recovery | `AE-AG-01..04` | 4 | 4 | 0 | `PENDING_HUMAN_REVIEW` | Direct Teach -> Quiz -> Eval -> PerformanceAnalyst -> StudyPlan -> StudentMentor + fail-closed `502` on transient LLM error with clean recovery on retry. |

- **Total Benchmark Matrix Cases**: **`26`** (`26` passed offline, `0` failed, **`0` newly introduced regressions**, **`26` `PENDING_HUMAN_REVIEW`**).

---

## 2. Phase AD -> Phase AE Benchmark Comparison

| Metric | Phase AD (`255219a`) | Phase AE | Delta / Notes |
| :--- | :---: | :---: | :--- |
| Backend Offline Tests Passed | 969 (`32+133+804`) | **977 (`32+133+812`)** | `+8` net offline passes (`+7` Phase AE suites + clean run of `test_tutor_audio_parallel`) |
| Focused Educational Regression Suite | 74 -> 7 passed | **79 passed** | Covers Phases B1, H, J, Q, R, S, AB, AC, AD, AE + `test_agents` |
| Frontend Typecheck / Vitest / Build | 164 tests passed | **164 tests passed** | Zero frontend regressions |
| Multi-Step Invalid Intermediate Step Guard | Not enforced on fast-path | **Enforced deterministically** | Invalid step with matching final value now fails (`0.50`, `first_error_step` populated) |
| SI Unit Canonicalization & Conversions | Symbol-only | **Canonical aliases + SI scaling** | `cm2`, `newtons`, `kelvin`, `km<->m`, `kg<->g` handled without accepting wrong dimensions |
| Telugu Garbled Text Provenance | Confidence check only | **Explicit `source_kind` + garbled check** | Blocks high-conf garbled OCR (`\ufffd`, orphan vowel signs) |
| Human Certification Status | `PENDING_HUMAN_REVIEW` | **`PENDING_HUMAN_REVIEW`** | External teacher & live API verification still required |
