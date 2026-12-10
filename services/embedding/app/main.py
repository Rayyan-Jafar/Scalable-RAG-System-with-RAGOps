"""Embedding (model) service.

Hosts the open-source models behind a small REST API:

* ``POST /embed``  — dense (bge-small-en-v1.5) and/or sparse (BM25) vectors for a batch
* ``POST /rerank`` — cross-encoder relevance scores (bonus B2)

Design notes
------------
* **Stateless**, so it scales horizontally: ``docker compose up --scale embedding=4``.
* Models are **baked into the image** at build time; a new replica starts serving in
  seconds without downloading anything, and a model update is an image rollout.
* ONNX inference is CPU-bound and releases the GIL, so it runs in a thread pool sized to
  ``INFERENCE_CONCURRENCY``. A semaphore bounds concurrent batches per replica; excess
  requests wait (and their latency shows the saturation) instead of thrashing the CPU.
* The *same* code path embeds passages (ingestion) and queries (online), only differing in
  the query instruction prefix the model was trained with.
"""

from __future__ import annotations

import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import HTTPException

from ragcommon.app import create_app
from ragcommon.config import BaseServiceSettings
from ragcommon.logging import configure_logging, get_logger
from ragcommon.metrics import EMBED_BATCH, EMBED_LATENCY, EMBED_TEXTS
from ragcommon.schemas import EmbedRequest, EmbedResponse, RerankRequest, RerankResponse, SparseVector


class EmbeddingSettings(BaseServiceSettings):
    service_name: str = "embedding"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    enable_sparse: bool = True
    enable_reranker: bool = True
    inference_concurrency: int = 2
    onnx_threads: int | None = None
    max_text_chars: int = 8000


settings = EmbeddingSettings()
configure_logging(settings.service_name, settings.log_level)
log = get_logger("embedding")


class State:
    models = None
    executor: ThreadPoolExecutor
    sem: asyncio.Semaphore
    ready = False


state = State()


@asynccontextmanager
async def lifespan(app):
    from ragcommon.embedder import FastEmbedModels

    state.executor = ThreadPoolExecutor(max_workers=settings.inference_concurrency, thread_name_prefix="onnx")
    state.sem = asyncio.Semaphore(settings.inference_concurrency)
    t = time.perf_counter()
    state.models = await asyncio.get_running_loop().run_in_executor(
        state.executor,
        lambda: FastEmbedModels(
            settings.embedding_model,
            sparse_model=settings.sparse_model if settings.enable_sparse else None,
            reranker_model=settings.reranker_model if settings.enable_reranker else None,
            threads=settings.onnx_threads,
        ),
    )
    if state.models.dim != settings.embedding_dim:
        # Refuse to serve vectors the collection cannot store.
        raise RuntimeError(f"model dim {state.models.dim} != EMBEDDING_DIM {settings.embedding_dim}")
    state.ready = True
    log.info("models_loaded", extra={"dense": settings.embedding_model, "sparse": state.models.sparse_name,
                                      "dim": state.models.dim, "load_ms": round((time.perf_counter() - t) * 1000)})
    yield
    state.executor.shutdown(wait=False)


async def ready_check() -> dict:
    return {"ok": state.ready, "model": settings.embedding_model, "dim": settings.embedding_dim,
            "replica": os.environ.get("HOSTNAME", "local")}


app = create_app(settings.service_name, title="Embedding service", ready_check=ready_check, lifespan=lifespan)


async def _run(fn, *args):
    async with state.sem:
        return await asyncio.get_running_loop().run_in_executor(state.executor, fn, *args)


@app.post("/embed", response_model=EmbedResponse, tags=["models"])
async def embed(req: EmbedRequest) -> EmbedResponse:
    if not state.ready:
        raise HTTPException(503, "model not loaded")
    texts = [t[: settings.max_text_chars] for t in req.texts]
    EMBED_BATCH.observe(len(texts))
    t0 = time.perf_counter()
    dense = sparse = None
    if req.dense:
        t = time.perf_counter()
        dense = await _run(state.models.embed_dense, texts, req.kind)
        EMBED_LATENCY.labels(settings.embedding_model, req.kind).observe(time.perf_counter() - t)
        EMBED_TEXTS.labels(settings.embedding_model, req.kind).inc(len(texts))
    if req.sparse:
        if state.models.sparse is None:
            raise HTTPException(400, "sparse model disabled")
        t = time.perf_counter()
        sparse = [SparseVector(**s) for s in await _run(state.models.embed_sparse, texts, req.kind)]
        EMBED_LATENCY.labels(settings.sparse_model, req.kind).observe(time.perf_counter() - t)
        EMBED_TEXTS.labels(settings.sparse_model, req.kind).inc(len(texts))
    return EmbedResponse(model=settings.embedding_model, dim=state.models.dim, dense=dense, sparse=sparse,
                         took_ms=round((time.perf_counter() - t0) * 1000, 2))


@app.post("/rerank", response_model=RerankResponse, tags=["models"])
async def rerank(req: RerankRequest) -> RerankResponse:
    if not settings.enable_reranker:
        raise HTTPException(400, "reranker disabled")
    t = time.perf_counter()
    docs = [d[: settings.max_text_chars] for d in req.documents]
    scores = await _run(state.models.rerank, req.query, docs)
    EMBED_LATENCY.labels(settings.reranker_model, "rerank").observe(time.perf_counter() - t)
    EMBED_TEXTS.labels(settings.reranker_model, "rerank").inc(len(docs))
    return RerankResponse(model=settings.reranker_model, scores=scores, took_ms=round((time.perf_counter() - t) * 1000, 2))
