"""Embedder adapters used by the pipeline.

* ``RemoteEmbedder`` calls the embedding service (production): models live in one
  independently scaled service, so ingestion workers stay small and cheap.
* ``LocalEmbedder`` runs the same FastEmbed models in-process (experiments / tests).
"""

from __future__ import annotations

import asyncio

from ragcommon.http_client import ServiceClient


class RemoteEmbedder:
    def __init__(self, client: ServiceClient, sparse: bool = True):
        self.client = client
        self.sparse = sparse

    async def embed_passages(self, texts: list[str]):
        data = await self.client.post_json(
            "/embed", {"texts": texts, "kind": "passage", "dense": True, "sparse": self.sparse}
        )
        return data["dense"], data.get("sparse")


class LocalEmbedder:
    def __init__(self, models, sparse: bool = True):
        self.models = models
        self.sparse = sparse and models.sparse is not None

    async def embed_passages(self, texts: list[str]):
        dense = await asyncio.to_thread(self.models.embed_dense, texts, "passage")
        sparse = await asyncio.to_thread(self.models.embed_sparse, texts, "passage") if self.sparse else None
        return dense, sparse
