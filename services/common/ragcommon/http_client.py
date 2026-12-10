"""Resilient HTTP client for service-to-service calls.

What it does, and why:

* **Replica discovery via DNS.** With ``docker compose up --scale embedding=3`` Docker's
  embedded DNS returns one A record per replica for the name ``embedding``. We resolve the
  name ourselves (cached for ``dns_ttl_s``) and spread requests round-robin across the
  addresses. A plain ``httpx`` client would keep re-using one pooled connection and pin all
  traffic to a single replica. The Kubernetes manifests (k8s/) use headless Services for the
  same reason: DNS returns the pod IPs, so balancing and ejection work as under Compose.
* **Outlier ejection.** A replica that refuses connections, times out or answers 502/503/504
  is removed from rotation for ``eject_s`` seconds, so a dead replica stops receiving
  traffic after its first failure instead of failing a share of requests forever.
* **Bounded retries with exponential backoff and jitter.** At most ``retries`` extra
  attempts, each on the *next* replica. Read timeouts are only retried when the caller says
  the call is safe to repeat (``retry_on_timeout``), so we never pay twice for a slow LLM call.
* **Deadlines.** Every attempt has a timeout; the total time is bounded by
  ``(retries + 1) * timeout + backoff``.
"""

from __future__ import annotations

import asyncio
import itertools
import random
import socket
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from .logging import get_logger, request_id_var
from .metrics import UPSTREAM_EJECTED, UPSTREAM_LATENCY, UPSTREAM_REQUESTS, UPSTREAM_RETRIES

log = get_logger("ragcommon.http")

RETRYABLE_STATUS = {502, 503, 504}


class UpstreamError(Exception):
    """Raised when an upstream call fails after all retries."""

    def __init__(self, target: str, message: str, status_code: int | None = None, body: str | None = None):
        super().__init__(f"{target}: {message}")
        self.target = target
        self.status_code = status_code
        self.body = body


@dataclass
class _Endpoint:
    host: str
    ejected_until: float = 0.0


class ServiceClient:
    def __init__(
        self,
        base_url: str,
        target: str,
        caller: str,
        timeout_s: float = 10.0,
        connect_timeout_s: float = 2.0,
        retries: int = 2,
        backoff_s: float = 0.1,
        dns_ttl_s: float = 5.0,
        eject_s: float = 10.0,
        max_connections: int = 100,
        transport: httpx.AsyncBaseTransport | None = None,  # injectable for tests
    ):
        parts = urlsplit(base_url)
        self.scheme = parts.scheme or "http"
        self.hostname = parts.hostname or "localhost"
        self.port = parts.port or (443 if self.scheme == "https" else 80)
        self.target = target
        self.caller = caller
        self.timeout = httpx.Timeout(timeout_s, connect=connect_timeout_s)
        self.retries = retries
        self.backoff_s = backoff_s
        self.dns_ttl_s = dns_ttl_s
        self.eject_s = eject_s
        self._endpoints: dict[str, _Endpoint] = {}
        self._resolved_at = 0.0
        self._rr = itertools.count()
        self._lock = asyncio.Lock()
        # TLS hosts must be addressed by name (certificate check), so no per-IP routing there.
        self._resolve_enabled = self.scheme == "http" and not _is_ip(self.hostname)
        self._client = httpx.AsyncClient(
            timeout=self.timeout,
            limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections // 2),
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    # ---- discovery ------------------------------------------------------------------
    async def _refresh(self) -> None:
        now = time.monotonic()
        if self._endpoints and now - self._resolved_at < self.dns_ttl_s:
            return
        async with self._lock:
            if self._endpoints and time.monotonic() - self._resolved_at < self.dns_ttl_s:
                return
            hosts = [self.hostname]
            if self._resolve_enabled:
                try:
                    infos = await asyncio.get_running_loop().getaddrinfo(
                        self.hostname, self.port, family=socket.AF_INET, type=socket.SOCK_STREAM
                    )
                    hosts = sorted({info[4][0] for info in infos}) or hosts
                except OSError as exc:
                    log.warning("dns_resolution_failed", extra={"target": self.target, "error": str(exc)})
                    if self._endpoints:
                        hosts = list(self._endpoints)
            # Keep ejection state for addresses that are still present.
            self._endpoints = {h: self._endpoints.get(h, _Endpoint(h)) for h in hosts}
            self._resolved_at = time.monotonic()

    def _candidates(self) -> list[_Endpoint]:
        eps = list(self._endpoints.values())
        if not eps:
            return [_Endpoint(self.hostname)]
        start = next(self._rr) % len(eps)
        ordered = eps[start:] + eps[:start]
        now = time.monotonic()
        healthy = [e for e in ordered if e.ejected_until <= now]
        # If every replica is ejected, try them anyway rather than failing fast.
        return healthy or ordered

    def _eject(self, ep: _Endpoint) -> None:
        if len(self._endpoints) > 1:
            ep.ejected_until = time.monotonic() + self.eject_s
            UPSTREAM_EJECTED.labels(self.caller, self.target).inc()
            log.warning("replica_ejected", extra={"target": self.target, "replica": ep.host, "eject_s": self.eject_s})

    def endpoints(self) -> list[str]:
        return list(self._endpoints)

    # ---- requests -------------------------------------------------------------------
    async def request(
        self,
        method: str,
        path: str,
        *,
        json: object | None = None,
        timeout_s: float | None = None,
        retry_on_timeout: bool = True,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        await self._refresh()
        attempts = self.retries + 1
        candidates = self._candidates()
        last_error: str = "no attempt made"
        last_status: int | None = None
        last_body: str | None = None
        hdrs = {"x-request-id": request_id_var.get()}
        if headers:
            hdrs.update(headers)
        if self._resolve_enabled:
            hdrs["host"] = f"{self.hostname}:{self.port}"
        timeout = httpx.Timeout(timeout_s, connect=self.timeout.connect) if timeout_s else self.timeout

        for attempt in range(attempts):
            ep = candidates[attempt % len(candidates)]
            url = f"{self.scheme}://{ep.host}:{self.port}{path}"
            started = time.perf_counter()
            reason: str | None = None
            try:
                resp = await self._client.request(method, url, json=json, headers=hdrs, timeout=timeout)
                UPSTREAM_LATENCY.labels(self.caller, self.target).observe(time.perf_counter() - started)
                if resp.status_code in RETRYABLE_STATUS:
                    reason = f"http_{resp.status_code}"
                    last_status, last_body = resp.status_code, resp.text[:500]
                    self._eject(ep)
                else:
                    outcome = "success" if resp.status_code < 400 else f"http_{resp.status_code}"
                    UPSTREAM_REQUESTS.labels(self.caller, self.target, outcome).inc()
                    return resp
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.PoolTimeout) as exc:
                reason = type(exc).__name__
                self._eject(ep)
            except httpx.ReadTimeout as exc:
                reason = type(exc).__name__
                self._eject(ep)
                if not retry_on_timeout:
                    last_error = reason
                    break
            except httpx.HTTPError as exc:  # anything else from httpx: do not retry blindly
                reason = type(exc).__name__
                last_error = f"{reason}: {exc}"
                break

            last_error = reason or last_error
            if attempt < attempts - 1:
                UPSTREAM_RETRIES.labels(self.caller, self.target, reason or "unknown").inc()
                delay = self.backoff_s * (2**attempt) * (0.5 + random.random())
                log.warning(
                    "upstream_retry",
                    extra={"target": self.target, "replica": ep.host, "attempt": attempt + 1, "reason": reason,
                           "backoff_ms": round(delay * 1000, 1)},
                )
                await asyncio.sleep(delay)

        UPSTREAM_REQUESTS.labels(self.caller, self.target, "failed").inc()
        raise UpstreamError(self.target, f"failed after {attempts} attempt(s): {last_error}", last_status, last_body)

    async def post_json(self, path: str, payload: object, **kw) -> dict:
        resp = await self.request("POST", path, json=payload, **kw)
        if resp.status_code >= 400:
            raise UpstreamError(self.target, f"HTTP {resp.status_code}", resp.status_code, resp.text[:500])
        return resp.json()

    async def get_json(self, path: str, **kw) -> dict:
        resp = await self.request("GET", path, **kw)
        if resp.status_code >= 400:
            raise UpstreamError(self.target, f"HTTP {resp.status_code}", resp.status_code, resp.text[:500])
        return resp.json()


def _is_ip(host: str) -> bool:
    try:
        socket.inet_aton(host)
        return True
    except OSError:
        return False
