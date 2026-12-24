# StudyMate AI — Live AI Provider Validation Runbook

> **Mock-Default & Authorization Boundary:** Mock mode is enabled by default (`mock_mode=true`). **Paid live provider calls are strictly disabled (`live_calls_executed = 0` in Phase X preparation) unless explicit external spend authorization, positive USD budget cap, per-provider opt-in, and outside-chat credentials are configured.** Never fall back silently to mocks and claim a live test succeeded.

## 1. Covered Providers & Controls ([provider_validation_plan_service.py](../backend/app/services/provider_validation_plan_service.py))
| Provider Key | Adapter Class | Target Model | Planned Cases | Default Mode | Configured Timeout / Retry Cap | Request / Resp Byte Cap |
|---|---|---|---|---|---|---|
| `gemini_text` | `GeminiAdapter` | `gemini-3.5-flash` | `5` (`GEM-TXT-01`..`05`) | Mock (`live_authorized=false`) | `12.0s–15.0s` / max `1` retry | `16–32 KB` / `32–64 KB` |
| `gemini_vision` | `GeminiAdapter` | `gemini-3.5-flash` | `5` (`GEM-VIS-01`..`05`) | Mock (`live_authorized=false`) | `15.0s–20.0s` / max `1` retry | `1–2 MB` / `32–64 KB` |
| `gnani_stt` | `GnaniPrismaAdapter` | `prisma-v3.0` | `5` (`GNA-STT-01`..`05`) | Mock (`live_authorized=false`) | `8.0s–15.0s` / max `1` retry | `256 KB–2 MB` / `16–64 KB` |
| `gnani_tts` | `GnaniTimbreAdapter` | `timbre-v2.5` (`Pranav`) | `4` (`GNA-TTS-01`..`04`) | Mock (`live_authorized=false`) | `8.0s` / max `1` retry | `16 KB` / `512 KB` |

## 2. Explicit Execution Authorization Gate (`LiveProviderExecutionAuthorizationGate`)
Before executing ANY live probe after Phase X:
1. Confirm `check_credentials_presence()` booleans cleanly (`GEMINI_API_KEY` / `GNANI_API_KEY` configured outside chat without ever printing or hashing secret values).
2. Enable per-provider `live_opt_in[provider] = True` ONLY for authorized providers AND set `authorized_for_live_spend = True`.
3. Configure a strict positive USD ceiling (`max_cost_budget_usd > 0`) validated against `build_provider_validation_report_bundle()["estimated_full_suite_cost_usd"]`.
4. Reject or fail closed (`BLOCKED` / `FAIL`) if budget is exceeded, credentials are absent, or fallback-to-mock was triggered (`fallback_used=true`).
5. Submit verified results to Phase W ledger (`POST /api/v1/validation/provider-probes`).

## 3. Current Execution Status
- **Status:** `Partially verified` (mock harness & 12 simulated fault modes verified; **0 live provider calls executed in Phase X**).
