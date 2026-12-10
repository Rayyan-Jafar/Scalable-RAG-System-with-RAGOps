"""Distributed tracing with OpenTelemetry (bonus B5).

Off unless ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set (e.g. ``http://tempo:4318``). When on:

* every FastAPI app gets a server span per request (``FastAPIInstrumentor``);
* every outgoing httpx call gets a client span and a W3C ``traceparent`` header
  (``HTTPXClientInstrumentor``). Calls between our services, to Qdrant's REST API and to the
  LLM provider all use httpx, so one query becomes one trace across query-api → embedding →
  retrieval → Qdrant → generation → LLM;
* ``span("rag.retrieve", top_k=5)`` adds named spans for pipeline stages;
* the JSON log formatter adds ``trace_id`` to every line logged inside a span, and Grafana's
  Loki datasource links that field to the trace in Tempo.

Spans go to the collector over OTLP/HTTP (protobuf) in batches, off the request path. If the
collector is down, the exporter drops spans after a timeout; requests are never affected.
Sampling: ``OTEL_TRACES_SAMPLER_RATIO`` (default 1.0) with parent-based sampling, so a trace is
either recorded in every service or in none.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator

_log = logging.getLogger("ragcommon.tracing")
_enabled = False


def tracing_enabled() -> bool:
    return _enabled


def setup_tracing(app, service_name: str) -> bool:
    """Instrument ``app`` (and, once per process, httpx). Returns True if tracing is on."""
    global _enabled
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if not endpoint:
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
    except ImportError as exc:
        _log.warning("tracing_disabled_missing_packages: %s", exc)
        return False

    if not _enabled:
        ratio = float(os.getenv("OTEL_TRACES_SAMPLER_RATIO", "1.0"))
        resource = Resource.create({"service.name": service_name,
                                    "deployment.environment": os.getenv("ENVIRONMENT", "dev")})
        provider = TracerProvider(resource=resource, sampler=ParentBased(TraceIdRatioBased(ratio)))
        exporter = OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces", timeout=5)
        provider.add_span_processor(BatchSpanProcessor(exporter))  # flushed at exit by the provider
        trace.set_tracer_provider(provider)
        HTTPXClientInstrumentor().instrument()
        _enabled = True
        _log.info("tracing_enabled endpoint=%s ratio=%s", endpoint, ratio)
    # Probes and scrapes would be most of the spans and carry no information.
    FastAPIInstrumentor.instrument_app(app, excluded_urls="health/live,health/ready,metrics")
    return True


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[Any]:
    """A named child span; a no-op context manager when tracing is off."""
    if not _enabled:
        yield None
        return
    from opentelemetry import trace

    with trace.get_tracer("ragops").start_as_current_span(name) as s:
        for key, value in attributes.items():
            if value is not None:
                s.set_attribute(key, value)
        yield s


def set_attributes(**attributes: Any) -> None:
    """Annotate the current span (e.g. cache hit, abstained, token counts)."""
    if not _enabled:
        return
    from opentelemetry import trace

    s = trace.get_current_span()
    for key, value in attributes.items():
        if value is not None:
            s.set_attribute(key, value)


def current_trace_id() -> str | None:
    if not _enabled:
        return None
    from opentelemetry import trace

    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None
