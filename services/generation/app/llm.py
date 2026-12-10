"""OpenAI-compatible chat-completions client with production safeguards.

Works with any provider exposing ``POST {base_url}/chat/completions`` — Groq, OpenAI,
Google Gemini (OpenAI-compatible endpoint), Together, a local vLLM/Ollama, and our mock LLM.

Failure handling (brief §5.1, §9 "LLM API unavailable")
-------------------------------------------------------
* **Timeouts**: connect timeout + per-attempt read timeout + an overall deadline.
* **Bounded retries**: at most ``max_retries`` retries, only for retryable failures
  (429, 5xx, timeouts, connection errors). 4xx such as 401/400 fail immediately: retrying
  a bad key just burns quota and time.
* **Backoff**: exponential with full jitter; a provider's ``Retry-After`` header (rate limits)
  is honoured, capped so we never exceed the deadline.
* **Circuit breaker**: after ``breaker_threshold`` consecutive failures the breaker opens
  for ``breaker_cooldown_s``; calls fail fast instead of piling up behind a dead provider.
  After the cooldown one trial call is let through (half-open).
* **Accounting**: prompt/completion tokens and estimated USD cost per call (Prometheus).
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass

import httpx

from ragcommon.logging import get_logger
from ragcommon.tracing import span
from ragcommon.metrics import (
    LLM_COST,
    LLM_ERRORS,
    LLM_LATENCY,
    LLM_RATELIMIT_LIMIT,
    LLM_RATELIMIT_REMAINING,
    LLM_RETRIES,
    LLM_TOKENS,
)

log = get_logger("generation.llm")

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class LLMError(Exception):
    def __init__(self, reason: str, message: str, status_code: int | None = None, attempts: int = 1):
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code
        self.attempts = attempts


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_s: float
    attempts: int
    model: str


class CircuitBreaker:
    def __init__(self, threshold: int, cooldown_s: float):
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.failures = 0
        self.opened_at: float | None = None

    def allow(self) -> bool:
        if self.opened_at is None:
            return True
        if time.monotonic() - self.opened_at >= self.cooldown_s:
            return True  # half-open: let a trial request through
        return False

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            if self.opened_at is None:
                log.error("llm_circuit_opened", extra={"consecutive_failures": self.failures,
                                                       "cooldown_s": self.cooldown_s})
            self.opened_at = time.monotonic()

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.allow() else "open"


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        provider: str,
        price_in_per_mtok: float,
        price_out_per_mtok: float,
        timeout_s: float = 30.0,
        connect_timeout_s: float = 3.0,
        total_deadline_s: float = 45.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.5,
        max_retry_after_s: float = 10.0,
        breaker_threshold: int = 5,
        breaker_cooldown_s: float = 20.0,
        extra_body: dict | None = None,  # provider-specific fields, e.g. {"reasoning_effort": "low"}
        transport: httpx.AsyncBaseTransport | None = None,  # injectable for tests
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.provider = provider
        self.price_in = price_in_per_mtok
        self.price_out = price_out_per_mtok
        self.total_deadline_s = total_deadline_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.max_retry_after_s = max_retry_after_s
        self.breaker = CircuitBreaker(breaker_threshold, breaker_cooldown_s)
        self.extra_body = dict(extra_body or {})
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(
            headers=headers,
            timeout=httpx.Timeout(timeout_s, connect=connect_timeout_s),
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1_000_000

    async def chat(self, messages: list[dict], max_tokens: int = 512, temperature: float = 0.0,
                   model: str | None = None) -> LLMResult:
        model = model or self.model
        if not self.breaker.allow():
            LLM_ERRORS.labels(model, "circuit_open").inc()
            raise LLMError("circuit_open", "LLM circuit breaker is open; failing fast", attempts=0)

        payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                   **self.extra_body}
        deadline = time.monotonic() + self.total_deadline_s
        attempt = 0
        while True:
            attempt += 1
            started = time.perf_counter()
            retry_after: float | None = None
            try:
                # Manual span (B5): the httpx auto-span is disabled for https:// so no trace header
                # is sent to the external provider (OTEL_PYTHON_HTTPX_EXCLUDED_URLS).
                with span("llm.chat", **{"llm.model": model, "llm.attempt": attempt}) as sp:
                    resp = await self._client.post(self.url, json=payload)
                    if sp is not None:
                        sp.set_attribute("http.response.status_code", resp.status_code)
                _record_rate_limits(resp.headers, model)
                if resp.status_code == 200:
                    return self._success(resp.json(), model, time.perf_counter() - started, attempt, messages)
                reason = _status_reason(resp.status_code)
                detail = _safe_error_detail(resp)
                if resp.status_code not in RETRYABLE_STATUS:
                    self.breaker.record_failure()
                    LLM_ERRORS.labels(model, reason).inc()
                    log.error("llm_request_rejected", extra={"status": resp.status_code, "reason": reason,
                                                             "detail": detail, "model": model})
                    raise LLMError(reason, f"LLM API returned {resp.status_code}: {detail}", resp.status_code, attempt)
                retry_after = _parse_retry_after(resp.headers.get("retry-after"))
                err = LLMError(reason, f"LLM API returned {resp.status_code}: {detail}", resp.status_code, attempt)
            except httpx.TimeoutException as exc:
                reason, err = "timeout", LLMError("timeout", f"LLM API timeout: {type(exc).__name__}", attempts=attempt)
            except httpx.TransportError as exc:
                reason, err = "connection", LLMError("connection", f"LLM API unreachable: {type(exc).__name__}",
                                                     attempts=attempt)

            remaining = deadline - time.monotonic()
            if attempt > self.max_retries or remaining <= 0:
                self.breaker.record_failure()
                LLM_ERRORS.labels(model, reason).inc()
                log.error("llm_request_failed", extra={"reason": reason, "attempts": attempt, "model": model,
                                                       "error": str(err)})
                raise err
            delay = self.backoff_base_s * (2 ** (attempt - 1)) * random.uniform(0.5, 1.5)
            if retry_after is not None:
                delay = max(delay, min(retry_after, self.max_retry_after_s))
            delay = min(delay, max(0.0, remaining - 0.5))
            LLM_RETRIES.labels(model, reason).inc()
            log.warning("llm_retry", extra={"reason": reason, "attempt": attempt, "delay_s": round(delay, 2),
                                            "model": model})
            await asyncio.sleep(delay)

    def _success(self, data: dict, model: str, latency: float, attempts: int, messages: list[dict]) -> LLMResult:
        self.breaker.record_success()
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            LLM_ERRORS.labels(model, "bad_response").inc()
            raise LLMError("bad_response", f"unexpected LLM response shape: {exc}", attempts=attempts) from exc
        usage = data.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or _estimate_tokens(" ".join(m["content"] for m in messages)))
        ct = int(usage.get("completion_tokens") or _estimate_tokens(text))
        cost = self.cost(pt, ct)
        LLM_LATENCY.labels(self.provider, model).observe(latency)
        LLM_TOKENS.labels(model, "prompt").inc(pt)
        LLM_TOKENS.labels(model, "completion").inc(ct)
        LLM_COST.labels(model).inc(cost)
        return LLMResult(text=text, prompt_tokens=pt, completion_tokens=ct, cost_usd=cost, latency_s=latency,
                         attempts=attempts, model=data.get("model", model))


def _record_rate_limits(headers: httpx.Headers, model: str) -> None:
    """Export x-ratelimit-{limit,remaining}-{requests,tokens} when the provider sends them.

    On Groq, "requests" refers to the daily request quota (RPD) and "tokens" to tokens per minute.
    """
    for kind in ("requests", "tokens"):
        for header, gauge in ((f"x-ratelimit-remaining-{kind}", LLM_RATELIMIT_REMAINING),
                              (f"x-ratelimit-limit-{kind}", LLM_RATELIMIT_LIMIT)):
            value = headers.get(header)
            if value:
                try:
                    gauge.labels(model, kind).set(float(value))
                except ValueError:
                    pass


def _status_reason(status: int) -> str:
    if status == 429:
        return "rate_limited"
    if status in (401, 403):
        return "auth"
    if status in (400, 404, 422):
        return "bad_request"
    if status >= 500:
        return "server_error"
    return f"http_{status}"


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _safe_error_detail(resp: httpx.Response) -> str:
    # Provider error bodies are short and never contain our key, but cap and redact anyway
    # (the log formatter also redacts anything key-shaped).
    try:
        body = resp.json()
        msg = body.get("error", body)
        if isinstance(msg, dict):
            msg = msg.get("message", str(msg))
        return str(msg)[:300]
    except Exception:
        return resp.text[:300]


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)
