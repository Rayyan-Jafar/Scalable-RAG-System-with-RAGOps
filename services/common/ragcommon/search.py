"""Search logic shared by the retrieval service and the offline experiment runner.

Keeping it in one function guarantees that the experiments in docs/06-evaluation.md
measure exactly the code path production uses (same filters, same fusion, same rerank).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from qdrant_client import models

from .qdrant_schema import DENSE, SPARSE, latest_only_filter
from .schemas import RetrievedChunk

RerankFn = Callable[[str, list[str]], Awaitable[list[float]]]


@dataclass
class SearchInfo:
    mode: str
    reranked: bool
    qdrant_s: float
    rerank_s: float | None
    max_dense_score: float | None
    rerank_error: str | None = None


def to_chunk(point) -> RetrievedChunk:
    p = point.payload or {}
    return RetrievedChunk(
        id=str(point.id), score=float(point.score), doc_id=p.get("doc_id", ""), source=p.get("source", ""),
        title=p.get("title"), doc_type=p.get("doc_type"), page=p.get("page"), page_end=p.get("page_end"),
        section=p.get("section"), chunk_index=p.get("chunk_index"), text=p.get("text", ""),
    )


async def search(
    client,
    collection: str,
    query: str,
    dense: list[float],
    sparse: dict | None = None,
    top_k: int = 5,
    mode: str = "dense",
    rerank_fn: RerankFn | None = None,
    rerank_candidates: int = 20,
    doc_types: list[str] | None = None,
    hnsw_ef: int = 128,
    timeout: int = 5,
) -> tuple[list[RetrievedChunk], SearchInfo]:
    extra = []
    if doc_types:
        extra.append(models.FieldCondition(key="doc_type", match=models.MatchAny(any=doc_types)))
    flt = latest_only_filter(extra)
    limit = max(top_k, rerank_candidates) if rerank_fn else top_k
    params = models.SearchParams(hnsw_ef=hnsw_ef)

    def dense_query(n: int):
        return client.query_points(collection_name=collection, query=dense, using=DENSE, query_filter=flt, limit=n,
                                   with_payload=True, search_params=params, timeout=timeout)

    t = time.perf_counter()
    if mode == "hybrid" and sparse is not None:
        fused = client.query_points(
            collection_name=collection,
            prefetch=[
                models.Prefetch(query=dense, using=DENSE, limit=limit * 2, filter=flt, params=params),
                models.Prefetch(query=models.SparseVector(indices=sparse["indices"], values=sparse["values"]),
                                using=SPARSE, limit=limit * 2, filter=flt),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF), limit=limit, with_payload=True, timeout=timeout,
        )
        # RRF scores (~1/(60+rank)) are not similarities; run the dense query alongside so the
        # caller still gets cosine scores for its abstention threshold.
        resp, dense_resp = await asyncio.gather(fused, dense_query(limit * 2))
        dense_scores = {str(p.id): float(p.score) for p in dense_resp.points}
        chunks = [to_chunk(p) for p in resp.points]
        for c in chunks:
            c.dense_score = dense_scores.get(c.id)
        max_dense = max(dense_scores.values(), default=None)
        used_mode = "hybrid"
    else:
        resp = await dense_query(limit)
        chunks = [to_chunk(p) for p in resp.points]
        for c in chunks:
            c.dense_score = c.score
        max_dense = chunks[0].score if chunks else None
        used_mode = "dense"
    qdrant_s = time.perf_counter() - t

    info = SearchInfo(mode=used_mode, reranked=False, qdrant_s=qdrant_s, rerank_s=None, max_dense_score=max_dense)
    if rerank_fn and chunks:
        t = time.perf_counter()
        try:
            scores = await rerank_fn(query, [c.text for c in chunks])
            for c, s in zip(chunks, scores):
                c.rerank_score = float(s)
            chunks.sort(key=lambda c: c.rerank_score if c.rerank_score is not None else float("-inf"), reverse=True)
            info.reranked = True
        except Exception as exc:  # degrade to first-stage ranking
            info.rerank_error = str(exc)
        info.rerank_s = time.perf_counter() - t
    return chunks[:top_k], info
