"""Query API — the online pipeline orchestrator behind the Nginx gateway.

``POST /v1/query``:

    question ─► embed (embedding svc) ─► retrieve (retrieval svc) ─► relevance gate
             ─► generate (generation svc) ─► answer + citations

Engineering features
--------------------
* **Admission control / backpressure**: at most ``MAX_INFLIGHT`` queries are processed per
  replica; a request waits at most ``ADMISSION_TIMEOUT_S`` for a slot and is otherwise
  rejected with ``503 + Retry-After``. Under overload the service sheds load quickly
  instead of letting latency grow without bound and timing everything out.
* **Two-layer abstention**:
  1. *Retrieval gate* — if nothing is retrieved, or the best cosine similarity is below
     ``MIN_RELEVANCE_SCORE``, the question is out of scope: abstain **without calling the
     LLM** (no cost, ~20 ms). Catches "What is the price of Bitcoin today?".
  2. *Generation gate* — the LLM is instructed to output ``INSUFFICIENT_CONTEXT`` when the
     retrieved passages don't answer the question. Catches in-domain but unanswerable
     questions ("Does travel insurance cover a spacecraft?").
* **Graceful degradation**: if the LLM is unavailable after bounded retries, the API answers
  ``503`` with a clear error *and* the most relevant policy passages, so the caller still
  gets something useful.
* **Per-stage timings** are returned in the response and exported as Prometheus histograms.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
from contextlib import asynccontextmanager

from fastapi.responses import JSONResponse

from ragcommon.app import create_app
from ragcommon.config import BaseServiceSettings
from ragcommon.http_client import ServiceClient, UpstreamError
from ragcommon.logging import configure_logging, get_logger, request_id_var
from ragcommon.metrics import (
    ABSTENTIONS,
    QUERIES,
    QUERY_LATENCY,
    RETRIEVAL_RESULTS,
    RETRIEVAL_TOP_SCORE,
    STAGE_LATENCY,
)
from ragcommon.schemas import ABSTAIN_MESSAGE, Citation, QueryRequest, QueryResponse, RetrievedChunk, Usage
from ragcommon.tracing import set_attributes, span


class QuerySettings(BaseServiceSettings):
    service_name: str = "query-api"
    embedding_url: str = "http://embedding:8000"
    retrieval_url: str = "http://retrieval:8000"
    generation_url: str = "http://generation:8000"
    redis_url: str = "redis://redis:6379/1"

    default_top_k: int = 5
    default_mode: str = "hybrid"         # hybrid | dense (hybrid measured better: docs/06-evaluation.md)
    default_rerank: bool = False
    rerank_candidates: int = 20
    min_relevance_score: float = 0.65    # calibrated on the evaluation set, see docs/06-evaluation.md
    max_context_chunks: int = 10

    max_inflight: int = 32
    admission_timeout_s: float = 2.0
    embed_timeout_s: float = 5.0
    retrieve_timeout_s: float = 10.0
    generate_timeout_s: float = 60.0
    upstream_retries: int = 2

    cache_enabled: bool = False          # bonus B1
    cache_ttl_s: int = 3600
    semantic_cache_threshold: float = 0.97


settings = QuerySettings()
configure_logging(settings.service_name, settings.log_level)
log = get_logger("query")


class State:
    embed: ServiceClient
    retrieve: ServiceClient
    generate: ServiceClient
    sem: asyncio.Semaphore
    cache = None


state = State()


@asynccontextmanager
async def lifespan(app):
    name = settings.service_name
    state.embed = ServiceClient(settings.embedding_url, "embedding", name, timeout_s=settings.embed_timeout_s,
                                retries=settings.upstream_retries)
    state.retrieve = ServiceClient(settings.retrieval_url, "retrieval", name, timeout_s=settings.retrieve_timeout_s,
                                   retries=settings.upstream_retries)
    # Generation is retried on connection failures only (retry_on_timeout=False at call site):
    # a timed-out LLM call may still be billed, and the generation service retries the LLM itself.
    state.generate = ServiceClient(settings.generation_url, "generation", name,
                                   timeout_s=settings.generate_timeout_s, retries=1)
    state.sem = asyncio.Semaphore(settings.max_inflight)
    if settings.cache_enabled:
        from .cache import QueryCache  # bonus B1

        state.cache = QueryCache(settings.redis_url, settings.cache_ttl_s, settings.semantic_cache_threshold,
                                 embedding_model=settings.embedding_model)
    yield
    for c in (state.embed, state.retrieve, state.generate):
        await c.close()
    if state.cache:
        await state.cache.close()


async def ready_check() -> dict:
    return {"ok": True, "inflight_limit": settings.max_inflight, "cache": settings.cache_enabled,
            "replica": os.environ.get("HOSTNAME", "local"),
            "upstreams": {"embedding": state.embed.endpoints(), "retrieval": state.retrieve.endpoints(),
                          "generation": state.generate.endpoints()}}


app = create_app(
    settings.service_name, title="Insurance Policy RAG — Query API", ready_check=ready_check, lifespan=lifespan,
    description="Online pipeline: ask questions about UBL Insurers policy wordings and get cited answers.",
)


def _citations(chunks: list[RetrievedChunk], refs: list[int]) -> list[Citation]:
    out = []
    for ref in refs:
        c = chunks[ref - 1]
        out.append(Citation(ref=ref, doc_id=c.doc_id, source=c.source, title=c.title, page=c.page,
                            page_end=c.page_end, section=c.section, score=round(c.score, 4),
                            snippet=c.text[:300]))
    return out


def _resolved_config(req: QueryRequest) -> dict:
    return {
        "top_k": min(req.top_k or settings.default_top_k, settings.max_context_chunks),
        "mode": req.mode or settings.default_mode,
        "rerank": settings.default_rerank if req.rerank is None else req.rerank,
        "min_relevance_score": settings.min_relevance_score,
        "collection": req.collection,
    }


@app.get("/v1/config", tags=["query"])
async def config() -> dict:
    return {"top_k": settings.default_top_k, "mode": settings.default_mode, "rerank": settings.default_rerank,
            "min_relevance_score": settings.min_relevance_score, "embedding_model": settings.embedding_model,
            "cache_enabled": settings.cache_enabled, "max_inflight": settings.max_inflight}


@app.post("/v1/query", response_model=QueryResponse, tags=["query"])
async def query(req: QueryRequest, include_contexts: bool = False):
    # ---- admission control -----------------------------------------------------------
    try:
        await asyncio.wait_for(state.sem.acquire(), timeout=settings.admission_timeout_s)
    except asyncio.TimeoutError:
        QUERIES.labels("rejected").inc()
        log.warning("query_rejected_overloaded", extra={"inflight_limit": settings.max_inflight})
        return JSONResponse({"error": "overloaded", "detail": "too many concurrent queries, retry shortly",
                             "request_id": request_id_var.get()}, status_code=503, headers={"Retry-After": "1"})
    try:
        return await _answer(req, include_contexts)
    finally:
        state.sem.release()


async def _answer(req: QueryRequest, include_contexts: bool):
    t0 = time.perf_counter()
    rid = request_id_var.get()
    cfg = _resolved_config(req)
    timings: dict[str, float] = {}
    question = req.question.strip()
    # Logs identify a question by length + hash, never by its text (questions may contain
    # personal details); the hash still lets repeated questions be correlated.
    qmeta = {"question_chars": len(question), "question_hash": hashlib.sha256(question.encode()).hexdigest()[:12]}

    top_score_holder: list[float | None] = [None]

    def finish(outcome: str) -> float:
        total = time.perf_counter() - t0
        timings["total"] = round(total * 1000, 2)
        QUERY_LATENCY.labels(outcome).observe(total)
        QUERIES.labels(outcome).inc()
        set_attributes(**{"rag.outcome": outcome, "rag.top_score": top_score_holder[0]})  # bonus B5
        return total

    # ---- cache (bonus B1) ------------------------------------------------------------
    if state.cache and req.use_cache:
        cached = await state.cache.get_response(question, cfg)
        if cached:
            cached.update(request_id=rid, cache="hit")
            cached["timings_ms"] = {"total": round((time.perf_counter() - t0) * 1000, 2)}
            finish("cache_hit")
            return cached

    try:
        # ---- 1. query embedding ------------------------------------------------------
        t = time.perf_counter()
        vec = await state.cache.get_embedding(question) if state.cache else None
        want_sparse = cfg["mode"] == "hybrid"
        sparse = None
        if vec is None or want_sparse:
            with span("rag.embed", **{"rag.sparse": want_sparse}):
                emb = await state.embed.post_json("/embed", {"texts": [question], "kind": "query", "dense": True,
                                                             "sparse": want_sparse})
            vec = emb["dense"][0]
            sparse = emb["sparse"][0] if want_sparse and emb.get("sparse") else None
            if state.cache:
                await state.cache.put_embedding(question, vec)
        timings["embedding"] = _since(t)
        STAGE_LATENCY.labels("embedding").observe(timings["embedding"] / 1000)

        # semantic cache needs the vector, so it is checked after embedding
        if state.cache and req.use_cache:
            sem_hit = await state.cache.get_semantic(vec, cfg, question)
            if sem_hit:
                sem_hit.update(request_id=rid, question=question, cache="semantic_hit")
                sem_hit["timings_ms"] = {**timings, "total": round((time.perf_counter() - t0) * 1000, 2)}
                finish("cache_hit")
                return sem_hit

        # ---- 2. retrieval ------------------------------------------------------------
        t = time.perf_counter()
        with span("rag.retrieve", **{"rag.mode": cfg["mode"], "rag.top_k": cfg["top_k"], "rag.rerank": cfg["rerank"]}):
            ret = await state.retrieve.post_json("/retrieve", {
                "query": question, "dense_vector": vec, "sparse_vector": sparse, "top_k": cfg["top_k"],
                "mode": cfg["mode"], "rerank": cfg["rerank"], "rerank_candidates": settings.rerank_candidates,
                "collection": cfg["collection"],
            })
        timings["retrieval"] = _since(t)
        STAGE_LATENCY.labels("retrieval").observe(timings["retrieval"] / 1000)
        if ret.get("rerank_ms") is not None:
            timings["rerank"] = ret["rerank_ms"]
        chunks = [RetrievedChunk(**c) for c in ret["chunks"]]
        top_score = ret.get("max_dense_score")
        if top_score is None and chunks:
            top_score = max(c.dense_score if c.dense_score is not None else c.score for c in chunks)
        RETRIEVAL_RESULTS.observe(len(chunks))
        if top_score is not None:
            RETRIEVAL_TOP_SCORE.observe(top_score)
            top_score_holder[0] = round(top_score, 4)
        retrieval_info = {"mode": ret["mode"], "reranked": ret["reranked"], "returned": len(chunks),
                          "top_score": round(top_score, 4) if top_score is not None else None,
                          "doc_ids": sorted({c.doc_id for c in chunks})}

        # ---- 3. relevance gate -------------------------------------------------------
        if not chunks or top_score is None or top_score < settings.min_relevance_score:
            reason = "no_results" if not chunks else "low_relevance"
            ABSTENTIONS.labels(reason).inc()
            finish("abstained")
            log.info("query_completed", extra={"outcome": "abstained", "abstain_reason": reason, **qmeta,
                                               "top_score": retrieval_info["top_score"], "timings_ms": timings})
            return _response(rid, question, None, chunks, retrieval_info, timings, cfg, include_contexts,
                             abstain_reason=reason)

        # ---- 4. generation -----------------------------------------------------------
        t = time.perf_counter()
        try:
            with span("rag.generate", **{"rag.contexts": len(chunks)}):
                gen = await state.generate.post_json(
                    "/generate", {"question": question, "contexts": [c.model_dump() for c in chunks]},
                    retry_on_timeout=False,
                )
        except UpstreamError as exc:
            timings["generation"] = _since(t)
            finish("error")
            log.error("llm_unavailable_degraded_response", extra={"error": str(exc), "status": exc.status_code,
                                                                  "doc_ids": retrieval_info["doc_ids"]})
            return JSONResponse(status_code=503, headers={"Retry-After": "5"}, content={
                "error": "generation_unavailable", "request_id": rid,
                "detail": "The answer generator is temporarily unavailable. The most relevant policy passages "
                          "are included below.",
                "sources": [c.model_dump(include={"doc_id", "source", "page", "section", "score"}) for c in chunks],
                "timings_ms": timings,
            })
        timings["generation"] = _since(t)
        STAGE_LATENCY.labels("generation").observe(timings["generation"] / 1000)

        outcome = "abstained" if gen["abstained"] else "answered"
        if gen["abstained"]:
            ABSTENTIONS.labels("llm_insufficient_context").inc()
        finish(outcome)
        resp = _response(rid, question, gen, chunks, retrieval_info, timings, cfg, include_contexts,
                         abstain_reason="llm_insufficient_context" if gen["abstained"] else None)
        log.info("query_completed", extra={
            "outcome": outcome, **qmeta, "top_score": retrieval_info["top_score"], "doc_ids": retrieval_info["doc_ids"],
            "cited": gen["cited"], "prompt_tokens": gen["usage"]["prompt_tokens"],
            "completion_tokens": gen["usage"]["completion_tokens"], "cost_usd": gen["usage"]["cost_usd"],
            "timings_ms": timings,
        })
        if state.cache and req.use_cache:
            await state.cache.put_response(question, vec, cfg, resp)
        return resp
    except UpstreamError as exc:
        finish("error")
        log.error("query_failed", extra={"target": exc.target, "error": str(exc), **qmeta, "timings_ms": timings})
        return JSONResponse({"error": "upstream_unavailable", "target": exc.target, "detail": str(exc),
                             "request_id": rid}, status_code=503, headers={"Retry-After": "2"})


def _response(rid, question, gen, chunks, retrieval_info, timings, cfg, include_contexts, abstain_reason=None):
    """Assemble the public response. ``gen`` is None when the retrieval gate abstained."""
    if gen is None:
        answer, abstained, cited, usage = ABSTAIN_MESSAGE, True, [], Usage()
    else:
        answer, abstained, cited, usage = gen["answer"], gen["abstained"], gen["cited"], Usage(**gen["usage"])
    body = QueryResponse(
        request_id=rid, question=question, answer=answer, abstained=abstained,
        abstain_reason=abstain_reason if abstained else None,
        citations=[] if abstained else _citations(chunks, cited),
        contexts=chunks if include_contexts else [],
        retrieval=retrieval_info, usage=usage, timings_ms=timings, cache="miss", config=cfg,
    )
    return body.model_dump()


def _since(t: float) -> float:
    return round((time.perf_counter() - t) * 1000, 2)
