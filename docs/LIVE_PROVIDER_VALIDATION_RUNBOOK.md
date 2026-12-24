# StudyMate AI — Live AI Provider Validation Runbook

> **Mock-Default & Authorization Boundary:** Mock mode is enabled by default (`mock_mode=true`). **Paid live provider calls are strictly disabled unless explicit external authorization and outside-chat credentials are configured.** Never fall back silently to mocks and claim a live test succeeded.

## 1. Covered Providers & Guardrails
| Provider Key | Purpose | Default Mode | Timeout / Retries | Request / Resp Cap |
|---|---|---|---|---|
| `gemini_text` | Multi-agent reasoning, quizzes, evaluation | Mock (`live_authorized=false`) | `8.0s` / max `1` retry | `64 KB` / `128 KB` |
| `gemini_vision` | Handwriting & diagram analysis + `ocr_uncertain` | Mock (`live_authorized=false`) | `8.0s` / max `1` retry | `64 KB` / `128 KB` |
| `gnani_stt` | Telugu / English / Tanglish speech recognition | Mock (`live_authorized=false`) | `8.0s` / max `1` retry | `64 KB` / `128 KB` |
| `gnani_tts` | Multilingual lesson audio synthesis | Mock (`live_authorized=false`) | `8.0s` / max `1` retry | `64 KB` / `128 KB` |

## 2. Live Execution Preconditions
1. Verify `check_credentials_presence()` booleans cleanly (`true` without logging or exposing keys).
2. Review configured `ModelPricing` estimates (`build_provider_smoke_readiness_report()`).
3. Only after written external spend authorization, run one synthetic zero-PII probe per provider recording exact `model_identifier`, latency, outcome, and sanitized error category via `POST /api/v1/validation/provider-probes`.

## 3. Current Execution Status
- **Status:** `Partially verified` (mock mode & 12 simulated fault modes verified; `0/4` live authorized checks run in Phase W).
