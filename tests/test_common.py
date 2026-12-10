import asyncio
import json
import logging

import httpx
import pytest

from ragcommon.http_client import ServiceClient, UpstreamError
from ragcommon.logging import JsonFormatter, redact, request_id_var


def test_redaction_masks_keys_and_secret_fields():
    out = redact({"api_key": "abc", "msg": "calling with gsk_abcdefghijklmnopqrstu and Bearer xyz.123",
                  "nested": [{"Authorization": "Bearer t"}]})
    assert out["api_key"] == "***REDACTED***"
    assert "gsk_" not in out["msg"] and "xyz.123" not in out["msg"]
    assert out["nested"][0]["Authorization"] == "***REDACTED***"


def test_json_formatter_includes_request_id_and_extras():
    token = request_id_var.set("req-42")
    rec = logging.LogRecord("t", logging.INFO, __file__, 1, "query_completed", None, None)
    rec.duration_ms = 12.5
    line = json.loads(JsonFormatter().format(rec))
    request_id_var.reset(token)
    assert line["request_id"] == "req-42" and line["duration_ms"] == 12.5 and line["msg"] == "query_completed"
    assert {"ts", "level", "service", "logger"} <= set(line)


def _client(handler, **kw):
    # An IP host skips DNS so requests go straight to the mock transport.
    return ServiceClient("http://127.0.0.1:9", "svc", "test", backoff_s=0.001,
                         transport=httpx.MockTransport(handler), **kw)


def test_service_client_retries_5xx_then_succeeds():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] == 1 else httpx.Response(200, json={"ok": True})

    assert asyncio.run(_client(handler, retries=2).post_json("/x", {})) == {"ok": True}
    assert calls["n"] == 2


def test_service_client_gives_up_after_bounded_retries():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        raise httpx.ConnectError("refused")

    with pytest.raises(UpstreamError):
        asyncio.run(_client(handler, retries=2).post_json("/x", {}))
    assert calls["n"] == 3


def test_service_client_does_not_retry_timeouts_when_unsafe():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        raise httpx.ReadTimeout("slow")

    with pytest.raises(UpstreamError):
        asyncio.run(_client(handler, retries=2).post_json("/x", {}, retry_on_timeout=False))
    assert calls["n"] == 1


def test_service_client_does_not_retry_4xx():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(422, json={"detail": "bad"})

    with pytest.raises(UpstreamError) as err:
        asyncio.run(_client(handler, retries=2).post_json("/x", {}))
    assert calls["n"] == 1 and err.value.status_code == 422


def test_failover_skips_ejected_replica():
    """Two replicas; the first refuses connections. All requests must still succeed."""
    seen = []

    def handler(req):
        seen.append(req.url.host)
        if req.url.host == "10.0.0.1":
            raise httpx.ConnectError("dead replica")
        return httpx.Response(200, json={"ok": True})

    client = ServiceClient("http://embedding:8000", "embedding", "test", backoff_s=0.001, retries=2,
                           transport=httpx.MockTransport(handler))

    async def run():
        # pretend DNS returned two replicas
        from ragcommon.http_client import _Endpoint
        import time
        client._endpoints = {"10.0.0.1": _Endpoint("10.0.0.1"), "10.0.0.2": _Endpoint("10.0.0.2")}
        client._resolved_at = time.monotonic() + 3600
        return [await client.post_json("/embed", {}) for _ in range(10)]

    results = asyncio.run(run())
    assert all(r == {"ok": True} for r in results)
    assert seen.count("10.0.0.1") == 1  # tried once, then ejected


def test_redaction_keeps_token_counters_but_masks_credential_fields():
    out = redact({"prompt_tokens": 120, "completion_tokens": 30, "token_count": 512,
                  "llm_api_key": "x", "auth_token": "y", "Authorization": "z", "client_secret": "w"})
    assert out["prompt_tokens"] == 120 and out["completion_tokens"] == 30 and out["token_count"] == 512
    assert {out[k] for k in ("llm_api_key", "auth_token", "Authorization", "client_secret")} == {"***REDACTED***"}
