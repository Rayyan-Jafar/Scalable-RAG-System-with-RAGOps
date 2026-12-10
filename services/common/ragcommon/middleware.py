"""ASGI middleware: request IDs, access logging and HTTP metrics in one pass.

Written as raw ASGI (not ``BaseHTTPMiddleware``) so it adds almost no overhead and so the
``request_id`` context variable is visible to every coroutine handling the request.
"""

from __future__ import annotations

import time
import uuid

from .logging import get_logger, request_id_var
from .metrics import HTTP_IN_FLIGHT, HTTP_LATENCY, HTTP_REQUESTS
from .tracing import set_attributes

REQUEST_ID_HEADER = b"x-request-id"
_SKIP_LOG = {"/metrics", "/health/live", "/health/ready", "/health"}

log = get_logger("ragcommon.access")


def _route_template(scope) -> str:
    route = scope.get("route")
    if route is not None and getattr(route, "path", None):
        return route.path
    return "unmatched"


class ObservabilityMiddleware:
    def __init__(self, app, service_name: str):
        self.app = app
        self.service = service_name

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = dict(scope.get("headers") or []).get(REQUEST_ID_HEADER)
        request_id = incoming.decode("latin-1")[:64] if incoming else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        set_attributes(**{"rag.request_id": request_id})  # search Tempo by request_id (B5)
        status_holder = {"status": 500}
        start = time.perf_counter()
        HTTP_IN_FLIGHT.labels(self.service).inc()

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                headers = list(message.get("headers", []))
                headers.append((REQUEST_ID_HEADER, request_id.encode("latin-1")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            elapsed = time.perf_counter() - start
            HTTP_IN_FLIGHT.labels(self.service).dec()
            route = _route_template(scope)
            method = scope.get("method", "GET")
            status = status_holder["status"]
            HTTP_REQUESTS.labels(self.service, method, route, str(status)).inc()
            HTTP_LATENCY.labels(self.service, method, route).observe(elapsed)
            if scope.get("path") not in _SKIP_LOG:
                log.info(
                    "request_completed",
                    extra={
                        "method": method,
                        "route": route,
                        "status": status,
                        "duration_ms": round(elapsed * 1000, 2),
                    },
                )
            request_id_var.reset(token)
