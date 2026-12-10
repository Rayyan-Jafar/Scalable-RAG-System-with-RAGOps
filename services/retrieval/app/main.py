"""Retrieval service: vector search in Qdrant (+ optional hybrid fusion and reranking).

``POST /retrieve`` takes the query text plus the query vector(s) produced by the embedding
service and returns the top-k chunks with their metadata (document, page, section) and
scores. The search itself lives in ``ragcommon.search`` so the offline experiments run the
identical code path.

Modes
-----
* ``dense``  — cosine similarity on the ``dense`` vector (default).
* ``hybrid`` — dense + BM25 sparse candidates fused with Reciprocal Rank Fusion inside
  Qdrant (bonus B2). Helps with exact terms ("Section 3(b)", "act of God").
* ``rerank`` — fetch ``rerank_candidates`` candidates, rescore them with a cross-encoder
  (embedding service ``/rerank``), keep the best ``top_k`` (bonus B2). If the reranker is
  down, the first-stage ranking is returned instead of an error.

Only chunks with ``is_latest = true`` are searched, so superseded document versions never
reach the LLM (bonus B7).

Qdrant node failure: the ``QdrantPool`` client retries a failed call on the next cluster
node; with replication_factor 2, every shard is still readable when one node is down.

A background task polls collection statistics (points, segments, status) into Prometheus
gauges every ``STATS_INTERVAL_S`` seconds for the Qdrant dashboard.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from contextlib import asynccontextmanager

from fastapi import HTTPException

from ragcommon.app import create_app
from ragcommon.config import BaseServiceSettings, read_secret
from ragcommon.http_client import ServiceClient
from ragcommon.logging import configure_logging, get_logger
from ragcommon.metrics import QDRANT_LATENCY, QDRANT_POINTS, QDRANT_SEGMENTS, QDRANT_STATUS
from ragcommon.qdrant_pool import QdrantPool
from ragcommon.schemas import RetrieveRequest, RetrieveResponse
from ragcommon.search import search


class RetrievalSettings(BaseServiceSettings):
    service_name: str = "retrieval"
    qdrant_urls: str = ""  # comma-separated node URLs for failover; falls back to QDRANT_URL
    embedding_url: str = "http://embedding:8000"
    rerank_timeout_s: float = 15.0
    stats_interval_s: float = 15.0
    hnsw_ef: int = 128
    search_timeout_s: int = 5


settings = RetrievalSettings()
configure_logging(settings.service_name, settings.log_level)
log = get_logger("retrieval")


class State:
    qdrant: QdrantPool
    embed: ServiceClient
    stats_task: asyncio.Task | None = None


state = State()


async def poll_stats() -> None:
    while True:
        try:
            info = await state.qdrant.get_collection(settings.qdrant_collection)
            QDRANT_POINTS.labels(settings.qdrant_collection).set(info.points_count or 0)
            QDRANT_SEGMENTS.labels(settings.qdrant_collection).set(info.segments_count or 0)
            QDRANT_STATUS.labels(settings.qdrant_collection).set(1 if str(info.status).lower().endswith("green") else 0)
        except Exception as exc:
            QDRANT_STATUS.labels(settings.qdrant_collection).set(0)
            log.debug("stats_poll_failed", extra={"error": str(exc)})
        await asyncio.sleep(settings.stats_interval_s)


@asynccontextmanager
async def lifespan(app):
    state.qdrant = QdrantPool(settings.qdrant_urls or settings.qdrant_url, read_secret(settings.qdrant_api_key),
                              settings.qdrant_timeout_s)
    state.embed = ServiceClient(settings.embedding_url, "embedding", settings.service_name,
                                timeout_s=settings.rerank_timeout_s, retries=1)
    state.stats_task = asyncio.create_task(poll_stats())
    yield
    state.stats_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await state.stats_task
    await state.embed.close()
    await state.qdrant.close()


async def ready_check() -> dict:
    exists = await state.qdrant.collection_exists(settings.qdrant_collection)
    return {"ok": True, "collection": settings.qdrant_collection, "collection_exists": exists,
            "nodes": state.qdrant.urls}


app = create_app(settings.service_name, title="Retrieval service", ready_check=ready_check, lifespan=lifespan)


async def remote_rerank(query: str, documents: list[str]) -> list[float]:
    data = await state.embed.post_json("/rerank", {"query": query, "documents": documents})
    return data["scores"]


@app.post("/retrieve", response_model=RetrieveResponse, tags=["retrieval"])
async def retrieve(req: RetrieveRequest) -> RetrieveResponse:
    if req.dense_vector is None:
        raise HTTPException(422, "dense_vector is required")
    t0 = time.perf_counter()
    chunks, info = await search(
        state.qdrant,
        req.collection or settings.qdrant_collection,
        req.query,
        req.dense_vector,
        req.sparse_vector.model_dump() if req.sparse_vector else None,
        top_k=req.top_k,
        mode=req.mode,
        rerank_fn=remote_rerank if req.rerank else None,
        rerank_candidates=req.rerank_candidates,
        doc_types=req.doc_types,
        hnsw_ef=settings.hnsw_ef,
        timeout=settings.search_timeout_s,
    )
    QDRANT_LATENCY.labels(info.mode).observe(info.qdrant_s)
    if info.rerank_s is not None:
        QDRANT_LATENCY.labels("rerank").observe(info.rerank_s)
    if info.rerank_error:
        log.warning("rerank_failed_fallback_to_first_stage", extra={"error": info.rerank_error})
    log.info("retrieved", extra={"mode": info.mode, "reranked": info.reranked, "top_k": req.top_k,
                                 "returned": len(chunks), "max_dense_score": info.max_dense_score,
                                 "doc_ids": sorted({c.doc_id for c in chunks}),
                                 "qdrant_ms": round(info.qdrant_s * 1000, 2)})
    return RetrieveResponse(
        chunks=chunks, mode=info.mode, reranked=info.reranked, took_ms=round((time.perf_counter() - t0) * 1000, 2),
        qdrant_ms=round(info.qdrant_s * 1000, 2),
        rerank_ms=round(info.rerank_s * 1000, 2) if info.rerank_s is not None else None,
        max_dense_score=info.max_dense_score,
    )
