"""Single source of truth for the Qdrant collection layout.

Both the offline (ingestion) and online (retrieval) pipelines import this module, which is
how we guarantee the "same embedding model and compatible preprocessing" requirement at the
storage level: the vector names, dimension and distance are defined exactly once.

Collection layout
-----------------
* named dense vector ``dense``  — 384-d cosine (bge-small-en-v1.5)
* named sparse vector ``bm25``  — BM25 term weights, IDF applied by Qdrant (hybrid search)
* payload: ``doc_id, doc_hash, source, title, doc_type, page, page_end, section,
  chunk_index, text, token_count, version, is_latest, ingested_at, chunk_config``
* payload indexes on the fields we filter on

Distribution: ``shard_number`` shards spread over the cluster nodes, each shard stored on
``replication_factor`` nodes. With 3 nodes / 3 shards / RF 2, any single node can fail and
every shard still has a live replica.
"""

from __future__ import annotations

import uuid

from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from .logging import get_logger

log = get_logger("ragcommon.qdrant")

DENSE = "dense"
SPARSE = "bm25"

# Fixed namespace so the same (doc_hash, chunk_index, config) always maps to the same point id.
_POINT_NS = uuid.UUID("8f5b2c4e-3b1a-4f0e-9d2a-6c7e1b9a0d11")

KEYWORD_INDEXES = ("doc_id", "doc_hash", "source", "doc_type", "section")
BOOL_INDEXES = ("is_latest",)
INT_INDEXES = ("page", "version", "chunk_index")


def point_id(doc_hash: str, chunk_index: int, chunk_config: str) -> str:
    """Deterministic point id: re-indexing the same content overwrites instead of duplicating."""
    return str(uuid.uuid5(_POINT_NS, f"{doc_hash}:{chunk_config}:{chunk_index}"))


async def ensure_collection(
    client: AsyncQdrantClient,
    name: str,
    dim: int,
    shard_number: int = 1,
    replication_factor: int = 1,
    write_consistency_factor: int = 1,
) -> bool:
    """Create the collection and payload indexes if missing. Safe to call concurrently.

    Returns True if this call created the collection.
    """
    if await client.collection_exists(name):
        return False
    try:
        await client.create_collection(
            collection_name=name,
            vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE, on_disk=False)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            shard_number=shard_number,
            replication_factor=replication_factor,
            write_consistency_factor=write_consistency_factor,
            on_disk_payload=True,
        )
    except UnexpectedResponse as exc:
        # Another worker created it between our check and our create call.
        if exc.status_code in (400, 409) and await client.collection_exists(name):
            return False
        raise
    for field in KEYWORD_INDEXES:
        await client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
    for field in BOOL_INDEXES:
        await client.create_payload_index(name, field, models.PayloadSchemaType.BOOL)
    for field in INT_INDEXES:
        await client.create_payload_index(name, field, models.PayloadSchemaType.INTEGER)
    log.info(
        "collection_created",
        extra={"collection": name, "dim": dim, "shards": shard_number, "replication_factor": replication_factor},
    )
    return True


def latest_only_filter(extra: list[models.FieldCondition] | None = None) -> models.Filter:
    """Filter that hides superseded document versions (bonus B7)."""
    must: list = [models.FieldCondition(key="is_latest", match=models.MatchValue(value=True))]
    if extra:
        must.extend(extra)
    return models.Filter(must=must)
