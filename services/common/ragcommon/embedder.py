"""In-process model wrapper around FastEmbed (ONNX Runtime).

Used by the embedding service (the production path) and by the offline experiment runner
(so experiments use byte-for-byte the same preprocessing as production).

Why FastEmbed instead of sentence-transformers: it runs the same open-source models through
ONNX Runtime, needs no PyTorch (container image ~600 MB instead of ~3 GB), and is faster on
CPU, which is what the replicas run on.
"""

from __future__ import annotations

import os
import threading

QUERY_INSTRUCTIONS = {
    # bge v1.5 models were trained with this instruction for short-query -> passage retrieval.
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


class FastEmbedModels:
    def __init__(
        self,
        dense_model: str,
        sparse_model: str | None = None,
        reranker_model: str | None = None,
        cache_dir: str | None = None,
        threads: int | None = None,
    ):
        from fastembed import SparseTextEmbedding, TextEmbedding

        self.cache_dir = cache_dir or os.environ.get("FASTEMBED_CACHE_PATH")
        self.threads = threads
        self.dense_name = dense_model
        self.dense = TextEmbedding(dense_model, cache_dir=self.cache_dir, threads=threads)
        self.dim = len(next(iter(self.dense.embed(["dimension probe"]))))
        self.sparse_name = sparse_model
        self.sparse = SparseTextEmbedding(sparse_model, cache_dir=self.cache_dir) if sparse_model else None
        self.reranker_name = reranker_model
        self._reranker = None
        self._reranker_lock = threading.Lock()
        self.query_instruction = os.environ.get("QUERY_INSTRUCTION", QUERY_INSTRUCTIONS.get(dense_model, ""))

    def embed_dense(self, texts: list[str], kind: str = "passage", batch_size: int = 32) -> list[list[float]]:
        if kind == "query" and self.query_instruction:
            texts = [self.query_instruction + t for t in texts]
        return [v.tolist() for v in self.dense.embed(texts, batch_size=batch_size)]

    def embed_sparse(self, texts: list[str], kind: str = "passage") -> list[dict]:
        if self.sparse is None:
            raise RuntimeError("sparse model not configured")
        gen = self.sparse.query_embed(texts) if kind == "query" else self.sparse.embed(texts)
        return [{"indices": e.indices.tolist(), "values": e.values.tolist()} for e in gen]

    @property
    def reranker(self):
        # Loaded lazily: only replicas that actually rerank pay the memory cost.
        if self._reranker is None and self.reranker_name:
            with self._reranker_lock:
                if self._reranker is None:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder

                    self._reranker = TextCrossEncoder(self.reranker_name, cache_dir=self.cache_dir, threads=self.threads)
        return self._reranker

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        if self.reranker is None:
            raise RuntimeError("reranker not configured")
        return [float(s) for s in self.reranker.rerank(query, documents)]
