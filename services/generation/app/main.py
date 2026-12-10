"""Generation service: prompt construction + LLM call + answer post-processing.

``POST /generate`` takes the question and the retrieved chunks, builds a grounded prompt,
calls the configured LLM API and returns the answer, the passages it cited, whether it
abstained, token usage and estimated cost.

Stateless; scale with replicas. Note that replicas do NOT raise the external provider's
rate limit, which is per API key — see docs/07-load-testing.md.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from fastapi.responses import JSONResponse
from pydantic import SecretStr

from ragcommon.app import create_app
from ragcommon.config import BaseServiceSettings, read_secret
from ragcommon.logging import configure_logging, get_logger, request_id_var
from ragcommon.schemas import GenerateRequest, GenerateResponse, Usage

from .llm import LLMError, OpenAICompatibleLLM
from .prompts import build_messages, parse_answer


class GenerationSettings(BaseServiceSettings):
    service_name: str = "generation"
    llm_provider: str = "groq"
    llm_base_url: str = "https://api.groq.com/openai/v1"
    # Groq shut down llama-3.1-8b-instant for free/developer tiers on 2026-08-16 and recommends
    # openai/gpt-oss-20b as the replacement (console.groq.com/docs/deprecations).
    llm_model: str = "openai/gpt-oss-20b"
    # gpt-oss models are reasoning models; "low" keeps latency and hidden reasoning tokens down.
    # Sent only when set, because other OpenAI-compatible providers may reject unknown fields.
    llm_reasoning_effort: str | None = "low"
    llm_api_key: SecretStr | None = None
    llm_api_key_file: str | None = "/run/secrets/llm_api_key"
    llm_timeout_s: float = 30.0
    llm_total_deadline_s: float = 45.0
    llm_max_retries: int = 2
    llm_max_tokens: int = 1024  # headroom for hidden reasoning tokens; billed only for tokens used
    llm_temperature: float = 0.0
    # USD per 1M tokens, used for the cost estimate only (check your provider's current pricing).
    # USD per million tokens, used for the cost estimate only. Check the provider's price page;
    # these defaults were not verified against live pricing.
    llm_price_input_per_mtok: float = 0.075
    llm_price_output_per_mtok: float = 0.30
    llm_breaker_threshold: int = 5
    llm_breaker_cooldown_s: float = 20.0


settings = GenerationSettings()
configure_logging(settings.service_name, settings.log_level)
log = get_logger("generation")


class State:
    llm: OpenAICompatibleLLM


state = State()


@asynccontextmanager
async def lifespan(app):
    api_key = read_secret(settings.llm_api_key, settings.llm_api_key_file)
    if not api_key and settings.llm_provider != "mock":
        log.warning("llm_api_key_missing", extra={"provider": settings.llm_provider})
    state.llm = OpenAICompatibleLLM(
        base_url=settings.llm_base_url, api_key=api_key, model=settings.llm_model, provider=settings.llm_provider,
        price_in_per_mtok=settings.llm_price_input_per_mtok, price_out_per_mtok=settings.llm_price_output_per_mtok,
        timeout_s=settings.llm_timeout_s, total_deadline_s=settings.llm_total_deadline_s,
        max_retries=settings.llm_max_retries, breaker_threshold=settings.llm_breaker_threshold,
        breaker_cooldown_s=settings.llm_breaker_cooldown_s,
        extra_body={"reasoning_effort": settings.llm_reasoning_effort} if settings.llm_reasoning_effort else None,
    )
    log.info("llm_configured", extra={"provider": settings.llm_provider, "model": settings.llm_model,
                                      "base_url": settings.llm_base_url, "key_present": bool(api_key)})
    yield
    await state.llm.close()


async def ready_check() -> dict:
    # Readiness must not call the paid API on every probe; report config + breaker state instead.
    return {"ok": True, "provider": settings.llm_provider, "model": settings.llm_model,
            "circuit": state.llm.breaker.state, "replica": os.environ.get("HOSTNAME", "local")}


app = create_app(settings.service_name, title="Generation service", ready_check=ready_check, lifespan=lifespan)


@app.post("/generate", response_model=GenerateResponse, tags=["generation"])
async def generate(req: GenerateRequest):
    messages = build_messages(req.question, req.contexts)
    t = time.perf_counter()
    try:
        res = await state.llm.chat(messages, max_tokens=req.max_tokens or settings.llm_max_tokens,
                                   temperature=req.temperature, model=req.model)
    except LLMError as exc:
        status = 503 if exc.reason in {"rate_limited", "timeout", "connection", "server_error", "circuit_open"} else 502
        return JSONResponse(
            {"error": "llm_unavailable", "reason": exc.reason, "detail": str(exc), "attempts": exc.attempts,
             "request_id": request_id_var.get()},
            status_code=status, headers={"Retry-After": "5"},
        )
    answer, abstained, cited = parse_answer(res.text, len(req.contexts))
    log.info("generated", extra={"model": res.model, "prompt_tokens": res.prompt_tokens,
                                 "completion_tokens": res.completion_tokens, "cost_usd": round(res.cost_usd, 6),
                                 "llm_ms": round(res.latency_s * 1000, 1), "attempts": res.attempts,
                                 "abstained": abstained, "cited": cited})
    return GenerateResponse(
        answer=answer, abstained=abstained, cited=cited, model=res.model, provider=settings.llm_provider,
        usage=Usage(prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
                    total_tokens=res.prompt_tokens + res.completion_tokens, cost_usd=round(res.cost_usd, 8)),
        llm_ms=round((time.perf_counter() - t) * 1000, 2), attempts=res.attempts,
    )
