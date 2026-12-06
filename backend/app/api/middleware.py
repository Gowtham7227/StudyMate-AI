import logging
import os
import time
from typing import Set
from urllib.parse import urlparse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.app.api.security import verify_csrf_token, verify_signed_csrf_token
from backend.app.config import (
    DEFAULT_DEV_ALLOWED_ORIGINS,
    get_allowed_origins,
    is_strict_environment,
    normalize_origin,
)
from backend.app.services.observability import (
    correlation_scope,
    normalize_correlation_id,
    sanitize_code,
)

logger = logging.getLogger("uvicorn.error")

VERIFIED_EXTENSION_ORIGIN = "chrome-extension://olhdgmjcaephnfphpjdgjanjfmghgnlf"

ALLOWED_ORIGINS = list(DEFAULT_DEV_ALLOWED_ORIGINS)
ALLOWED_ORIGINS_SET = set(ALLOWED_ORIGINS)

DEFAULT_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self' blob:; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "connect-src 'self' ws: wss:; "
    "worker-src 'self' blob:; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "object-src 'none'"
)

_SWAGGER_DOC_PATHS = {"/docs", "/redoc"}


def _is_truthy(raw: str | None) -> bool:
    return (raw or "").strip().lower() in ("1", "true", "yes", "on")


def get_effective_allowed_origins_set() -> Set[str]:
    """Resolve currently permitted exact normalized origins dynamically from configuration."""
    return set(get_allowed_origins(strict_fail_on_missing=False))


def is_origin_allowed(origin: str) -> bool:
    """Validate an Origin header against the currently configured allowed origins."""
    if not origin:
        return False
    norm = normalize_origin(origin)
    if not norm or norm == "*":
        return False
    return norm in get_effective_allowed_origins_set()


CSRF_EXEMPT_PATHS = {
    "/docs",
    "/openapi.json",
    "/redoc",
    "/api/v1/auth/register",
    "/api/v1/auth/login",
    "/api/v1/health",
}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """
    Middleware attaching configurable HTTP security headers and HTTPS HSTS.
    """

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)

        x_content_type = os.getenv("SECURITY_X_CONTENT_TYPE_OPTIONS", "nosniff")
        x_frame = os.getenv("SECURITY_X_FRAME_OPTIONS", "DENY")
        referrer_policy = os.getenv("SECURITY_REFERRER_POLICY", "strict-origin-when-cross-origin")
        csp = os.getenv("SECURITY_CSP", DEFAULT_CONTENT_SECURITY_POLICY)

        if x_content_type:
            response.headers.setdefault("X-Content-Type-Options", x_content_type)
        if x_frame:
            response.headers.setdefault("X-Frame-Options", x_frame)
        if referrer_policy:
            response.headers.setdefault("Referrer-Policy", referrer_policy)

        strict = is_strict_environment()
        if csp and (strict or request.url.path not in _SWAGGER_DOC_PATHS):
            response.headers.setdefault("Content-Security-Policy", csp)

        forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        is_https = request.url.scheme == "https" or forwarded_proto == "https"
        if strict or is_https or _is_truthy(os.getenv("ENABLE_HSTS")):
            hsts = os.getenv("SECURITY_HSTS_HEADER", "max-age=31536000; includeSubDomains")
            if hsts:
                response.headers.setdefault("Strict-Transport-Security", hsts)

        return response


class CSRFAndOriginMiddleware(BaseHTTPMiddleware):
    """
    Middleware validating Origin/Referer headers and double-submit signed CSRF tokens
    for state-changing HTTP requests. Uses exact normalized origin comparison.
    """

    async def dispatch(self, request: Request, call_next):
        method = request.method.upper()

        # Only protect state-changing methods
        if method in ("POST", "PUT", "DELETE", "PATCH"):
            path = request.url.path
            allowed_origins_set = get_effective_allowed_origins_set()

            # 1. Validate Origin / Referer using exact normalized comparison if present
            origin = request.headers.get("origin")
            referer = request.headers.get("referer")

            if origin:
                norm_origin = normalize_origin(origin)
                if norm_origin not in allowed_origins_set:
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "Untrusted request origin."},
                    )
            elif referer:
                parsed_ref = urlparse(referer)
                ref_origin = f"{parsed_ref.scheme}://{parsed_ref.netloc}"
                norm_ref = normalize_origin(ref_origin)
                if norm_ref not in allowed_origins_set:
                    return JSONResponse(
                        status_code=403,
                        content={"detail": "Untrusted request referer."},
                    )

            if path not in CSRF_EXEMPT_PATHS:
                cookie_csrf = request.cookies.get("csrf_token")
                header_csrf = request.headers.get("x-csrf-token")

                if cookie_csrf:
                    # Standard web double-submit CSRF token validation
                    if not header_csrf or not verify_csrf_token(cookie_csrf, header_csrf):
                        return JSONResponse(
                            status_code=403,
                            content={"detail": "CSRF validation failed: missing or invalid X-CSRF-Token."},
                        )
                elif origin and normalize_origin(origin) == VERIFIED_EXTENSION_ORIGIN:
                    # Extension standalone signed CSRF token validation when cookies are absent
                    if not header_csrf or not verify_signed_csrf_token(header_csrf):
                        return JSONResponse(
                            status_code=403,
                            content={"detail": "CSRF validation failed: missing or invalid signed X-CSRF-Token."},
                        )

        response = await call_next(request)
        return response


class CorrelationAndObservabilityMiddleware(BaseHTTPMiddleware):
    """
    Propagate concurrency-safe correlation/trace context (`contextvars`),
    return `X-Correlation-ID` / `X-Request-ID` headers, and record bounded
    redacted request telemetry without logging prompts, tokens, or PII.
    """

    async def dispatch(self, request: Request, call_next):
        incoming_corr = request.headers.get("x-correlation-id") or request.headers.get("x-request-id")
        incoming_trace = request.headers.get("x-trace-id")
        t0 = time.perf_counter()

        with correlation_scope(
            correlation_id=incoming_corr,
            trace_id=incoming_trace,
            request_path=request.url.path,
        ) as ctx:
            request.state.correlation_id = ctx.correlation_id
            request.state.trace_id = ctx.trace_id
            status_code = 500
            outcome = "error"
            try:
                response = await call_next(request)
                status_code = int(getattr(response, "status_code", 200))
                outcome = "ok" if status_code < 400 else "client_error" if status_code < 500 else "server_error"
                response.headers.setdefault("X-Correlation-ID", ctx.correlation_id)
                response.headers.setdefault("X-Request-ID", ctx.correlation_id)
                return response
            finally:
                duration_ms = round(max(0.0, (time.perf_counter() - t0) * 1000.0), 2)
                sink = getattr(getattr(request.app, "state", None), "telemetry_sink", None)
                if sink is not None:
                    route_obj = request.scope.get("route")
                    route_template = getattr(route_obj, "path", None) or request.url.path
                    sink.record_event(
                        "http_request",
                        component="http",
                        outcome=outcome,
                        correlation_id=ctx.correlation_id,
                        trace_id=ctx.trace_id,
                        duration_ms=duration_ms,
                        attributes={
                            "method": request.method.upper(),
                            "route": sanitize_code(str(route_template).replace("/", "_"), "root"),
                            "status_code": status_code,
                        },
                    )
                    sink.record_metric("request_duration_ms", duration_ms, component="http", unit="ms")
