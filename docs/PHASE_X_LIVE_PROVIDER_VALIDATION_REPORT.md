# StudyMate AI — Phase X Live Provider Validation Preparation Report

> **Preparation-Only Confirmation:** Zero live Gemini Text, Gemini Vision, Gnani Prisma STT, or Gnani Timbre TTS API calls were executed during Phase X (`live_calls_executed = 0`, `mock_mode_default = true`, `actual_cost_usd = null`).

---

## 1. Execution Summary & Cost Controls

| Provider | Model | Adapter | Cases | Max Requests | Est. Suite Ceiling (USD) | Actual Cost (USD) | Gate Status |
|---|---|---|---:|---:|---:|---:|---|
| `gemini_text` | `gemini-3.5-flash` | `GeminiAdapter` | 5 | 6 | ~\$0.002100 | `Not executed (null)` | Disabled by default |
| `gemini_vision` | `gemini-3.5-flash` | `GeminiAdapter` | 5 | 5 | ~\$0.001812 | `Not executed (null)` | Disabled by default |
| `gnani_stt` | `prisma-v3.0` | `GnaniPrismaAdapter` | 5 | 9 | ~\$0.018000 *(ceiling est.)* | `Not executed (null)` | Disabled by default |
| `gnani_tts` | `timbre-v2.5` | `GnaniTimbreAdapter` | 4 | 7 | ~\$0.014000 *(ceiling est.)* | `Not executed (null)` | Disabled by default |
| **Total** | — | — | **19** | **27** | **~\$0.035912** | **null** | **`BLOCKED` pending explicit auth** |

*(Gemini estimates use `PHASE_X_MODEL_PRICING`: \$0.15/1M input, \$0.60/1M output tokens via `estimate_call_cost_usd`; Gnani rows use placeholder configured ceiling estimates and never claim carrier invoice pricing.)*

---

## 2. Prepared Test Case Matrix (All 19 Cases)

| Test Case ID | Provider | Model | Capability Area | Max Reqs | Timeout / Retries | Mode | Timestamp | Latency | Cost Est. | Actual Cost | Error Cat. | Result |
|---|---|---|---|---:|---|---|---|---|---:|---|---|---|
| `GEM-TXT-01` | `gemini_text` | `gemini-3.5-flash` | Curriculum explanation | 1 | 15.0s / 1 | Mock default | _Not run_ | _-_ | \$0.000367 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GEM-TXT-02` | `gemini_text` | `gemini-3.5-flash` | Step math reasoning | 1 | 15.0s / 1 | Mock default | _Not run_ | _-_ | \$0.000360 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GEM-TXT-03` | `gemini_text` | `gemini-3.5-flash` | EN / Telugu / Tanglish | 2 | 15.0s / 1 | Mock default | _Not run_ | _-_ | \$0.000810 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GEM-TXT-04` | `gemini_text` | `gemini-3.5-flash` | Misconception correction | 1 | 15.0s / 1 | Mock default | _Not run_ | _-_ | \$0.000345 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GEM-TXT-05` | `gemini_text` | `gemini-3.5-flash` | Uncertainty & injection | 1 | 12.0s / 0 | Mock default | _Not run_ | _-_ | \$0.000218 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GEM-VIS-01` | `gemini_vision` | `gemini-3.5-flash` | Handwritten math steps | 1 | 20.0s / 1 | Mock default | _Not run_ | _-_ | \$0.000435 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GEM-VIS-02` | `gemini_vision` | `gemini-3.5-flash` | Diagrams & graphs | 1 | 20.0s / 1 | Mock default | _Not run_ | _-_ | \$0.000450 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GEM-VIS-03` | `gemini_vision` | `gemini-3.5-flash` | Textbook page question | 1 | 20.0s / 1 | Mock default | _Not run_ | _-_ | \$0.000405 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GEM-VIS-04` | `gemini_vision` | `gemini-3.5-flash` | Blurry (`ocr_uncertain`) | 1 | 15.0s / 0 | Mock default | _Not run_ | _-_ | \$0.000255 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GEM-VIS-05` | `gemini_vision` | `gemini-3.5-flash` | Cropped anti-hallucination | 1 | 15.0s / 0 | Mock default | _Not run_ | _-_ | \$0.000267 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GNA-STT-01` | `gnani_stt` | `prisma-v3.0` | EN / TE / Tanglish ASR | 3 | 10.0s / 1 | Mock default | _Not run_ | _-_ | \$0.00600 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GNA-STT-02` | `gnani_stt` | `prisma-v3.0` | Background noise robustness | 1 | 10.0s / 1 | Mock default | _Not run_ | _-_ | \$0.00200 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GNA-STT-03` | `gnani_stt` | `prisma-v3.0` | Short vs long utterance | 2 | 15.0s / 1 | Mock default | _Not run_ | _-_ | \$0.00400 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GNA-STT-04` | `gnani_stt` | `prisma-v3.0` | Empty & interrupted audio | 2 | 8.0s / 0 | Mock default | _Not run_ | _-_ | \$0.00400 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GNA-STT-05` | `gnani_stt` | `prisma-v3.0` | Domain transcript accuracy | 1 | 10.0s / 1 | Mock default | _Not run_ | _-_ | \$0.00200 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GNA-TTS-01` | `gnani_tts` | `timbre-v2.5` | EN / TE / Tanglish clarity | 3 | 8.0s / 1 | Mock default | _Not run_ | _-_ | \$0.00600 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GNA-TTS-02` | `gnani_tts` | `timbre-v2.5` | Math reading prosody | 1 | 8.0s / 1 | Mock default | _Not run_ | _-_ | \$0.00200 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GNA-TTS-03` | `gnani_tts` | `timbre-v2.5` | Barge-in interrupt recovery | 2 | 8.0s / 0 | Mock default | _Not run_ | _-_ | \$0.00400 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |
| `GNA-TTS-04` | `gnani_tts` | `timbre-v2.5` | Audio validity & latency | 1 | 8.0s / 1 | Mock default | _Not run_ | _-_ | \$0.00200 | _-_ | _-_ | `PENDING_LIVE_AUTHORIZATION` |

---

## 3. Verification & Safety Enforcement
- Tested in [test_phase_x_live_provider_prep.py](../backend/tests/test_phase_x_live_provider_prep.py): verifies per-provider authorization, budget ceiling rejection, missing-credential refusal, silent fallback rejection, secret/PII redaction, and integration with Phase W `ValidationExecutionLedger`.
- **Zero live calls made:** `live_calls_executed = 0`; live verification gate (`RC-EVD-04`) remains `Partially verified` (`BLOCKED_PENDING_P0_EVIDENCE`).
