"""Simulated OpenAI-compatible LLM endpoint for infrastructure testing.

Why it exists (brief §8): load tests against a real provider measure the provider's rate
limiter, not our system, and cost money. The mock lets us push 100 concurrent users
through the full pipeline (embedding, Qdrant, orchestration, gateway) with realistic LLM
latency. Results from the mock are always reported separately from real end-to-end runs.

Behaviour
---------
* ``POST /v1/chat/completions`` — returns a short extractive answer built from passage [1]
  with a ``[1]`` citation, or ``INSUFFICIENT_CONTEXT`` when the prompt has no passages.
  Latency = ``MOCK_LATENCY_MEAN_S`` ± ``MOCK_LATENCY_JITTER_S`` + ``completion_tokens / MOCK_TOKENS_PER_S``.
* Optional rate limit (``MOCK_RPM``) with ``429`` + ``Retry-After``, like real providers.
* **Fault injection** at runtime, for the reliability tests:
  ``POST /admin/fault {"mode": "error"|"timeout"|"rate_limit"|"none", "rate": 0.0-1.0}``.
"""

from __future__ import annotations

import asyncio
import os
import random
import re
import time

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ragcommon.app import create_app
from ragcommon.logging import configure_logging, get_logger

configure_logging("mock-llm", os.environ.get("LOG_LEVEL", "INFO"))
log = get_logger("mock_llm")

LATENCY_MEAN = float(os.environ.get("MOCK_LATENCY_MEAN_S", "0.8"))
LATENCY_JITTER = float(os.environ.get("MOCK_LATENCY_JITTER_S", "0.3"))
TOKENS_PER_S = float(os.environ.get("MOCK_TOKENS_PER_S", "400"))
RPM = int(os.environ.get("MOCK_RPM", "0"))


class Fault(BaseModel):
    mode: str = Field("none", pattern="^(none|error|timeout|rate_limit)$")
    rate: float = Field(1.0, ge=0.0, le=1.0)
    timeout_s: float = 120.0


fault = Fault(mode=os.environ.get("MOCK_FAULT_MODE", "none"), rate=float(os.environ.get("MOCK_FAULT_RATE", "1.0")))
_window: list[float] = []

app = create_app("mock-llm", title="Mock LLM (OpenAI-compatible)")


@app.post("/admin/fault", tags=["admin"])
async def set_fault(f: Fault):
    global fault
    fault = f
    log.warning("fault_injection_changed", extra=f.model_dump())
    return f


@app.get("/admin/fault", tags=["admin"])
async def get_fault():
    return fault


_PASSAGE = re.compile(r"<passage>\s*(.*?)\s*</passage>", re.S)


def _answer(prompt: str) -> str:
    passages = _PASSAGE.findall(prompt)
    if not passages:
        return "INSUFFICIENT_CONTEXT"
    first = re.split(r"(?<=[.!?])\s+", passages[0].strip())
    text = " ".join(first[:2])[:400]
    return f"According to the policy wording, {text} [1]"


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    now = time.monotonic()

    if RPM > 0:
        while _window and now - _window[0] > 60:
            _window.pop(0)
        if len(_window) >= RPM:
            return JSONResponse({"error": {"message": "Rate limit reached (mock)", "type": "rate_limit"}},
                                status_code=429, headers={"Retry-After": "2"})
        _window.append(now)

    if fault.mode != "none" and random.random() < fault.rate:
        if fault.mode == "error":
            return JSONResponse({"error": {"message": "Service unavailable (injected fault)"}}, status_code=503)
        if fault.mode == "rate_limit":
            return JSONResponse({"error": {"message": "Rate limit (injected fault)"}}, status_code=429,
                                headers={"Retry-After": "1"})
        if fault.mode == "timeout":
            await asyncio.sleep(fault.timeout_s)

    messages = body.get("messages", [])
    prompt = "\n".join(str(m.get("content", "")) for m in messages)
    text = _answer(prompt)
    prompt_tokens = max(1, len(prompt) // 4)
    completion_tokens = max(1, len(text) // 4)
    delay = max(0.05, random.gauss(LATENCY_MEAN, LATENCY_JITTER / 2)) + completion_tokens / TOKENS_PER_S
    await asyncio.sleep(delay)
    return {
        "id": f"mock-{int(now * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", "mock-llm"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
    }
