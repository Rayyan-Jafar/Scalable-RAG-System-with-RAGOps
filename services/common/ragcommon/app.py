"""FastAPI app factory: every service gets the same observability and health endpoints.

* ``GET /health/live``  — process is up (used by Docker restart policy / K8s liveness).
* ``GET /health/ready`` — dependencies are usable (model loaded, Qdrant reachable, ...).
  Returns 503 until ready, so load balancers and Compose ``depends_on: service_healthy``
  only send traffic to replicas that can serve it.
* ``GET /metrics``      — Prometheus exposition format.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .http_client import UpstreamError
from .logging import get_logger, request_id_var
from .middleware import ObservabilityMiddleware
from .tracing import setup_tracing

ReadyCheck = Callable[[], Awaitable[dict[str, Any]]]
log = get_logger("ragcommon.app")


def create_app(service_name: str, *, title: str, ready_check: ReadyCheck | None = None, **fastapi_kwargs) -> FastAPI:
    app = FastAPI(title=title, **fastapi_kwargs)
    app.add_middleware(ObservabilityMiddleware, service_name=service_name)

    @app.get("/health/live", tags=["ops"])
    async def live() -> dict:
        return {"status": "ok", "service": service_name}

    @app.get("/health/ready", tags=["ops"])
    async def ready():
        if ready_check is None:
            return {"status": "ready", "service": service_name}
        try:
            details = await ready_check()
        except Exception as exc:  # readiness must never crash the probe
            return JSONResponse({"status": "not_ready", "service": service_name, "error": str(exc)}, status_code=503)
        ok = details.pop("ok", True)
        body = {"status": "ready" if ok else "not_ready", "service": service_name, **details}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.exception_handler(UpstreamError)
    async def upstream_error(_: Request, exc: UpstreamError):
        log.error("upstream_unavailable", extra={"target": exc.target, "error": str(exc), "status": exc.status_code})
        return JSONResponse(
            {"error": "upstream_unavailable", "target": exc.target, "detail": str(exc), "request_id": request_id_var.get()},
            status_code=503,
            headers={"Retry-After": "2"},
        )

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        log.exception("unhandled_error", extra={"error": str(exc)})
        return JSONResponse({"error": "internal_error", "request_id": request_id_var.get()}, status_code=500)

    setup_tracing(app, service_name)  # bonus B5; no-op unless OTEL_EXPORTER_OTLP_ENDPOINT is set
    return app
