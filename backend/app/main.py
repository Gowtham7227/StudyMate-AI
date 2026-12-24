import asyncio
import os
import logging
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from backend.app.config import (
    ConfigurationError,
    get_allowed_origins,
    get_environment,
    get_max_tts_concurrency,
    get_selected_providers,
    is_strict_environment,
    load_environment,
    sanitize_error_for_log,
    validate_config,
)

# Load environment configuration without copying or exposing secrets
try:
    load_environment()
except ConfigurationError as e:
    logging.getLogger("uvicorn.error").error("Configuration loading error: %s", str(e))

logger = logging.getLogger("uvicorn.error")

from backend.app.api.middleware import (
    CSRFAndOriginMiddleware,
    CorrelationAndObservabilityMiddleware,
    SecurityHeadersMiddleware,
)
from backend.app.api.security import get_current_student, get_db
from backend.app.api.routes import (
    auth_router,
    curriculum_router,
    audio_router,
    tutor_router,
    progress_router,
    voice_router,
    validation_router,
)
from backend.app.services.llm_service import GeminiAdapter, get_llm_adapter
from backend.app.services.tts_service import GnaniTimbreAdapter
from backend.app.services.stt_service import GnaniPrismaAdapter
from backend.app.services.voice_factory import get_stt_adapter, get_tts_adapter
from backend.app.services.voice_contracts import TranscriptionResponse, SynthesisResponse
from backend.app.services.audio_cleanup_scheduler import (
    start_audio_cleanup_scheduler,
    stop_audio_cleanup_scheduler,
)
from backend.app.services.learning_runtime_scheduler import (
    start_learning_runtime_scheduler,
    stop_learning_runtime_scheduler,
)
from backend.app.services.voice_coordinator import get_voice_session_coordinator
from backend.app.services.audio_storage import get_audio_storage_provider
from backend.app.services.job_coordinator import get_job_coordinator
from backend.app.services.observability import (
    get_current_correlation_id,
    get_operational_telemetry_sink,
    get_provider_health_registry,
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    from backend.app.services.shutdown import (
        get_shutdown_coordinator,
        install_sigterm_hook,
        restore_signal_hooks,
    )
    from backend.app.api.routes.voice import drain_active_voice_sessions

    shutdown_coord = get_shutdown_coordinator()
    shutdown_coord.register_drain_handler(drain_active_voice_sessions)
    shutdown_coord.begin_lifecycle(loop=asyncio.get_running_loop())
    _saved_sig_handlers: dict = {}

    # Ensure environment is loaded from AI_TUTOR_ENV_FILE if specified
    strict_env = is_strict_environment()
    try:
        load_environment()
    except ConfigurationError as e:
        logger.error("Configuration error during startup: %s", str(e))
        if strict_env:
            raise

    strict_env = is_strict_environment()
    env_mode = get_environment()

    # 1. Fail-fast mock check and full configuration validation
    mock_flag = (os.getenv("MOCK_AI_SERVICES") or "").strip().lower() in ("1", "true", "yes", "on")
    if mock_flag and strict_env:
        logger.critical(
            "SECURITY VIOLATION: MOCK_AI_SERVICES=1 is strictly prohibited in production/staging environment ('%s'). Startup aborted.",
            env_mode,
        )
        raise ConfigurationError(
            f"SECURITY VIOLATION: MOCK_AI_SERVICES=1 cannot be enabled in production environment ('{env_mode}'). Startup aborted."
        )

    get_max_tts_concurrency()

    # In production/staging, missing secrets, weak SECRET_KEY, missing/wildcard ALLOWED_ORIGINS,
    # missing DATABASE_URL, mock providers, or missing selected provider keys halt startup immediately.
    missing_creds = validate_config(raise_error=strict_env)
    if missing_creds:
        logger.error(
            "Startup configuration error: Missing required credentials [%s]. "
            "Please provide them in your environment or set AI_TUTOR_ENV_FILE to point to your secure configuration file.",
            ", ".join(missing_creds),
        )

    # 2. Initialize and verify persistent bounded TTS slot pool (halt startup on failure)
    from backend.app.services.tts_service import ensure_tts_slot_pool, cleanup_abandoned_temp_files
    ensure_tts_slot_pool()

    # 2b. Bind database engine strictly after environment loading & config validation,
    # then verify readiness (strict env) or initialize local dev database (non-strict env)
    from backend.app.db.init_db import init_db, verify_database_ready
    from backend.app.db.session import configure_database_from_env
    try:
        await configure_database_from_env(strict=strict_env)
        if strict_env:
            await verify_database_ready()
        else:
            await init_db()
    except Exception as db_init_err:
        if strict_env:
            logger.critical(
                "Database readiness verification failed in strict environment: %s",
                sanitize_error_for_log(db_init_err),
            )
            raise
        logger.error("Local database initialization failed: %s", sanitize_error_for_log(db_init_err))
        raise

    # 3. Startup cleanup: Sweep abandoned application-owned temporary synthesis files from prior runs
    try:
        purged = cleanup_abandoned_temp_files(max_age_seconds=300.0)
        if purged > 0:
            logger.info("Startup temporary file sweep: removed %d abandoned synthesis files.", purged)
    except Exception as sweep_err:
        logger.warning("Startup temporary file sweep encountered an error: %s", sanitize_error_for_log(sweep_err))

    # 4. Initialize coordinators, storage, observability, and cleanup scheduler
    app.state.shutting_down = False
    _saved_sig_handlers = install_sigterm_hook(shutdown_coord)
    app.state.voice_coordinator = get_voice_session_coordinator()
    app.state.audio_storage = get_audio_storage_provider()
    app.state.job_coordinator = get_job_coordinator()
    app.state.provider_health = get_provider_health_registry()
    app.state.telemetry_sink = get_operational_telemetry_sink()
    start_audio_cleanup_scheduler(app)
    start_learning_runtime_scheduler(app)

    try:
        # Check for test mock AI services override (strict environments already blocked above)
        if mock_flag:
            from unittest.mock import AsyncMock, MagicMock
            from backend.app.services.llm_service import LLMResponse, TokenUsage
            mock_llm = MagicMock()
            mock_llm.generate = AsyncMock(return_value=LLMResponse(
                content="Newton’s second law states that Force is equal to mass times acceleration: $F = m \\cdot a$.",
                model="gemini-mock-tutor",
                usage=TokenUsage(total_tokens=42),
                latency_ms=10.0,
                parsed_json={
                    "title": "Newton's Second Law of Motion",
                    "learning_objective": "Understand F = ma and its mathematical formulation in Telugu and English.",
                    "speech_text": "Newton's second law states that Force is equal to mass times acceleration.",
                    "blocks": [
                        {
                            "type": "paragraph",
                            "content": "The acceleration of an object is directly proportional to net force: $F = m \\cdot a$."
                        },
                        {
                            "type": "equation",
                            "latex": "F = m \\cdot a",
                            "label": "Eq 2.1"
                        }
                    ]
                }
            ))
            app.state.llm_service = mock_llm

            mock_stt = MagicMock()
            mock_stt.transcribe = AsyncMock(return_value=TranscriptionResponse(
                "Explain Newton's second law of motion in Telugu and English.",
                provider="mock",
                detected_language="en-IN",
            ))
            app.state.stt_service = mock_stt

            mock_tts = MagicMock()
            fake_wav = b"RIFF" + (1000).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + (1).to_bytes(2, "little") + (16000).to_bytes(4, "little") + (32000).to_bytes(4, "little") + (2).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + (964).to_bytes(4, "little") + (b"\x00" * 964)
            mock_tts.synthesize = AsyncMock(return_value=SynthesisResponse(
                fake_wav,
                mime_type="audio/wav",
                provider="mock",
                voice="mock_voice",
            ))
            app.state.tts_service = mock_tts
            logger.info("MOCK_AI_SERVICES=1: Test mock AI adapters loaded successfully.")
            yield
            return

        # Initialize service adapters via provider-independent factories
        selected = get_selected_providers()
        llm_provider = selected["llm"]
        stt_provider = selected["stt"]
        tts_provider = selected["tts"]

        try:
            app.state.llm_service = get_llm_adapter(provider_name=llm_provider)
            if hasattr(app.state.llm_service, "bind_health_registry"):
                app.state.llm_service.bind_health_registry(app.state.provider_health)
            logger.info("LLM adapter (%s) initialized successfully.", llm_provider)
        except ConfigurationError:
            raise
        except Exception as e:
            logger.error("Failed to initialize LLM adapter (%s): %s", llm_provider, sanitize_error_for_log(e))
            if strict_env:
                raise
            app.state.llm_service = None

        try:
            app.state.stt_service = get_stt_adapter(provider_name=stt_provider)
            if hasattr(app.state.stt_service, "_health_registry"):
                app.state.stt_service._health_registry = app.state.provider_health
                app.state.provider_health.register_provider(
                    f"stt:{stt_provider}",
                    provider_type="stt",
                    provider_name=stt_provider,
                    model_or_target=getattr(app.state.stt_service, "model", None),
                )
            logger.info("STT adapter (%s) initialized successfully.", stt_provider)
        except ConfigurationError:
            raise
        except Exception as e:
            logger.error("Failed to initialize STT adapter (%s): %s", stt_provider, sanitize_error_for_log(e))
            if strict_env:
                raise
            app.state.stt_service = None

        try:
            app.state.tts_service = get_tts_adapter(provider_name=tts_provider)
            if hasattr(app.state.tts_service, "__dict__"):
                setattr(app.state.tts_service, "_health_registry", app.state.provider_health)
                app.state.provider_health.register_provider(
                    f"tts:{tts_provider}",
                    provider_type="tts",
                    provider_name=tts_provider,
                    model_or_target=getattr(app.state.tts_service, "model", None),
                )
            logger.info("TTS adapter (%s) initialized successfully.", tts_provider)
        except ConfigurationError:
            raise
        except Exception as e:
            logger.error("Failed to initialize TTS adapter (%s): %s", tts_provider, sanitize_error_for_log(e))
            if strict_env:
                raise
            app.state.tts_service = None

        yield
    finally:
        app.state.shutting_down = True
        try:
            try:
                await shutdown_coord.initiate_drain(timeout=5.0)
            except Exception as ws_drain_err:
                logger.warning("Error draining voice WebSockets: %s", sanitize_error_for_log(ws_drain_err))

            try:
                await stop_audio_cleanup_scheduler(app)
            except Exception as sched_err:
                logger.warning("Error stopping audio cleanup scheduler: %s", sanitize_error_for_log(sched_err))

            try:
                await stop_learning_runtime_scheduler(app)
            except Exception as rt_err:
                logger.warning("Error stopping learning runtime scheduler: %s", sanitize_error_for_log(rt_err))

            job_coord = getattr(app.state, "job_coordinator", None)
            if job_coord is not None:
                try:
                    await job_coord.close()
                except Exception as jc_err:
                    logger.warning("Error closing job coordinator: %s", sanitize_error_for_log(jc_err))
                finally:
                    app.state.job_coordinator = None

            voice_coord = getattr(app.state, "voice_coordinator", None)
            if voice_coord is not None:
                try:
                    if hasattr(voice_coord, "close"):
                        await voice_coord.close()
                except Exception as vc_err:
                    logger.warning("Error closing voice coordinator: %s", sanitize_error_for_log(vc_err))
                finally:
                    app.state.voice_coordinator = None

            try:
                from backend.app.db.session import reset_database_engine
                await reset_database_engine()
            except Exception as db_close_err:
                logger.warning("Error disposing runtime database engine: %s", sanitize_error_for_log(db_close_err))
        finally:
            restore_signal_hooks(_saved_sig_handlers)
            shutdown_coord.end_lifecycle()

def create_app() -> FastAPI:
    strict_env = is_strict_environment()
    allowed_origins = get_allowed_origins(strict_fail_on_missing=False)
    if "*" in allowed_origins:
        raise ConfigurationError("SECURITY VIOLATION: Wildcard CORS origin '*' is strictly prohibited with credentials.")

    app = FastAPI(
        title="AI Student Tutor API",
        description="Enterprise Multi-Agent Conversational AI Tutor for School (Classes 1-10) and Intermediate (MPC & BiPC)",
        version="2.0.0",
        lifespan=lifespan,
        docs_url=None if strict_env else "/docs",
        redoc_url=None if strict_env else "/redoc",
        openapi_url=None if strict_env else "/openapi.json",
    )

    # 1. CORS Middleware (explicit methods and headers; never wildcard with credentials)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-CSRF-Token",
            "Accept",
            "Origin",
            "X-Requested-With",
        ],
    )

    # 2. HTTP Security Headers, CSRF/Origin, & Correlation Middleware (outermost before CORS)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(CSRFAndOriginMiddleware)
    app.add_middleware(CorrelationAndObservabilityMiddleware)

    # Ensure state defaults exist even when running without lifespan in tests
    if not hasattr(app.state, "provider_health"):
        app.state.provider_health = get_provider_health_registry()
    if not hasattr(app.state, "telemetry_sink"):
        app.state.telemetry_sink = get_operational_telemetry_sink()

    # 3. Include Routers
    api_prefix = "/api/v1"
    app.include_router(auth_router, prefix=api_prefix)
    app.include_router(curriculum_router, prefix=api_prefix)
    app.include_router(audio_router, prefix=api_prefix)
    app.include_router(voice_router, prefix=api_prefix)
    app.include_router(tutor_router, prefix=api_prefix)
    app.include_router(progress_router, prefix=api_prefix)
    app.include_router(validation_router, prefix=api_prefix)

    @app.get(f"{api_prefix}/health", tags=["Health"])
    async def health_check():
        """Backward-compatible liveness endpoint (never calls DB or live AI providers)."""
        return {
            "status": "healthy",
            "service": "AI Student Tutor Multi-Agent Gateway",
            "tier_support": ["school:1-10", "intermediate:1-2:MPC", "intermediate:1-2:BiPC"],
            "correlation_id": get_current_correlation_id(),
        }

    @app.get(f"{api_prefix}/health/live", tags=["Health"])
    async def liveness_check():
        """
        Pure process liveness probe.
        Never touches database connectivity or external AI providers.
        """
        return {
            "status": "alive",
            "service": "AI Student Tutor Multi-Agent Gateway",
            "correlation_id": get_current_correlation_id(),
        }

    @app.get(f"{api_prefix}/health/ready", tags=["Health"])
    async def readiness_check(request: Request):
        """
        Readiness probe checking configured database connectivity and subsystem state
        WITHOUT executing any live Gemini, STT, or TTS network calls.
        """
        db_ready = False
        db_dialect = "unknown"
        try:
            override_get_db = request.app.dependency_overrides.get(get_db)
            if override_get_db is not None:
                gen = override_get_db()
                session = await anext(gen)
                try:
                    await asyncio.wait_for(session.execute(text("SELECT 1")), timeout=2.0)
                    bind = getattr(session, "bind", None)
                    db_dialect = str(getattr(getattr(bind, "dialect", None), "name", "unknown"))
                    db_ready = True
                finally:
                    await gen.aclose()
            else:
                from backend.app.db.session import async_session_maker, get_session_dialect_name
                async with async_session_maker() as session:
                    await asyncio.wait_for(session.execute(text("SELECT 1")), timeout=2.0)
                    db_dialect = get_session_dialect_name(session)
                    db_ready = True
        except Exception:
            db_ready = False

        health_reg = getattr(request.app.state, "provider_health", None)
        provider_snapshot = health_reg.snapshot_all_sync() if health_reg is not None else {}
        open_circuits = [
            key for key, info in provider_snapshot.items()
            if info.get("circuit_state") == "open"
        ]

        llm_configured = getattr(request.app.state, "llm_service", None) is not None
        stt_configured = getattr(request.app.state, "stt_service", None) is not None
        tts_configured = getattr(request.app.state, "tts_service", None) is not None
        strict_now = is_strict_environment()

        missing_strict_adapters = strict_now and not (llm_configured and stt_configured and tts_configured)
        is_ready = db_ready and not missing_strict_adapters

        overall_status = "not_ready" if not is_ready else ("degraded" if open_circuits else "ready")
        payload = {
            "status": overall_status,
            "correlation_id": get_current_correlation_id(),
            "checks": {
                "database": {"status": "ready" if db_ready else "unavailable", "dialect": db_dialect},
                "adapters_initialized": {
                    "llm": llm_configured,
                    "stt": stt_configured,
                    "tts": tts_configured,
                },
                "coordinators": {
                    "voice_distributed": bool(
                        getattr(getattr(request.app.state, "voice_coordinator", None), "is_distributed", False)
                    ),
                    "jobs_distributed": bool(
                        getattr(getattr(request.app.state, "job_coordinator", None), "is_distributed", False)
                    ),
                    "audio_storage_distributed": bool(
                        getattr(getattr(request.app.state, "audio_storage", None), "is_distributed", False)
                    ),
                },
                "learning_runtime": {
                    "scheduler_enabled": bool(
                        getattr(
                            getattr(request.app.state, "learning_runtime_scheduler_config", None),
                            "enabled",
                            False,
                        )
                    ),
                    "shutting_down": bool(getattr(request.app.state, "shutting_down", False)),
                },
                "open_circuit_count": len(open_circuits),
            },
        }
        return JSONResponse(
            status_code=status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload,
        )

    @app.get(f"{api_prefix}/diagnostics", tags=["Health"])
    async def operational_diagnostics(
        request: Request,
        _current_student=Depends(get_current_student),
    ):
        """
        Authenticated, strictly redacted provider-health and bounded telemetry diagnostics.
        Never probes live providers or exposes secrets, tokens, prompts, audio, or PII.
        """
        health_reg = getattr(request.app.state, "provider_health", None)
        tel_sink = getattr(request.app.state, "telemetry_sink", None)
        rt_cfg = getattr(request.app.state, "learning_runtime_scheduler_config", None)
        return {
            "correlation_id": get_current_correlation_id(),
            "runtime": {
                "learning_scheduler_enabled": bool(getattr(rt_cfg, "enabled", False)),
                "shutting_down": bool(getattr(request.app.state, "shutting_down", False)),
            },
            "provider_health": {
                "is_distributed": bool(getattr(health_reg, "is_distributed", False)),
                "providers": health_reg.snapshot_all_sync() if health_reg is not None else {},
            },
            "telemetry": tel_sink.get_summary() if tel_sink is not None else {},
            "recent_events": tel_sink.get_recent_events(limit=25) if tel_sink is not None else [],
        }

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        """
        Fail-closed global exception handler guaranteeing sanitized error responses
        with correlation tracking and zero secret/stack-trace leakage.
        """
        corr_id = getattr(getattr(request, "state", None), "correlation_id", None) or get_current_correlation_id()
        safe_msg = sanitize_error_for_log(exc)
        logger.error("Unhandled API exception [corr=%s]: %s", corr_id, safe_msg)
        tel_sink = getattr(getattr(request.app, "state", None), "telemetry_sink", None)
        if tel_sink is not None:
            try:
                tel_sink.record_event(
                    "unhandled_exception",
                    component="http",
                    outcome="server_error",
                    correlation_id=corr_id,
                    attributes={"exception_type": type(exc).__name__},
                )
            except Exception:
                pass
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "An unexpected internal error occurred. Please retry.",
                "correlation_id": corr_id,
            },
        )

    return app

app = create_app()
