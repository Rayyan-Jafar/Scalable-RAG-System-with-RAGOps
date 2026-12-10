"""Tracing (bonus B5): spans per request, trace_id in logs, W3C context on outgoing httpx calls.

Runs in a subprocess because the OpenTelemetry tracer provider is process-global: enabling it
here would change the log format seen by the other tests.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

from conftest import ROOT

SCRIPT = textwrap.dedent(r"""
    import asyncio, io, json, logging, re
    import httpx
    from fastapi.testclient import TestClient
    from ragcommon import tracing
    from ragcommon.app import create_app
    from ragcommon.logging import configure_logging, get_logger

    configure_logging("trace-test")
    buf = io.StringIO()
    logging.getLogger().handlers[0].stream = buf
    app = create_app("trace-test", title="t")
    assert tracing.tracing_enabled()
    seen = {}

    @app.get("/probe")
    async def probe():
        seen["trace_id"] = tracing.current_trace_id()
        get_logger("probe").info("inside_request")
        with tracing.span("rag.child", **{"rag.k": 3}):
            req = httpx.Request("GET", "http://127.0.0.1:9/")   # closed port: fails fast
            try:
                await httpx.AsyncHTTPTransport(retries=0).handle_async_request(req)
            except httpx.ConnectError:
                pass
        seen["traceparent"] = req.headers.get("traceparent")
        return {}

    with TestClient(app) as client:
        assert client.get("/probe").status_code == 200
    line = next(json.loads(l) for l in buf.getvalue().splitlines() if '"inside_request"' in l)
    print(json.dumps({"trace_id": seen["trace_id"], "traceparent": seen["traceparent"],
                      "log_trace_id": line.get("trace_id")}))
""")


def test_tracing_end_to_end_in_subprocess():
    env = {**os.environ, "OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:9",
           "PYTHONPATH": str(ROOT / "services" / "common")}
    out = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    import json
    import re

    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert re.fullmatch(r"[0-9a-f]{32}", res["trace_id"])
    assert res["log_trace_id"] == res["trace_id"]
    # traceparent = version-traceid-spanid-flags; same trace as the server span
    assert res["traceparent"] and res["traceparent"].split("-")[1] == res["trace_id"]


def test_tracing_is_a_noop_without_endpoint():
    from ragcommon import tracing

    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return
    assert not tracing.tracing_enabled()
    with tracing.span("x") as s:
        assert s is None
    assert tracing.current_trace_id() is None
