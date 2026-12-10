"""Document versioning (bonus B7) against qdrant-client's in-process local mode."""

from __future__ import annotations

import asyncio
import warnings

from qdrant_client import AsyncQdrantClient, models

from conftest import service_module

chunking = service_module("ingestion", "chunking")
versioning = service_module("ingestion", "versioning")

COLLECTION = "versions_test"
DIM = 8


class FakeEmbedder:
    async def embed_passages(self, texts):
        return [[float((hash(t) >> i) & 1) + 0.1 for i in range(DIM)] for t in texts], None


def _pipeline(client, keep_versions=2):
    chunker = chunking.Chunker(chunking.WhitespaceTokenCounter(), chunk_size=64, overlap_ratio=0.0, min_chunk_tokens=1)
    return versioning.VersionedIngestionPipeline(
        qdrant=client, embedder=FakeEmbedder(), chunker=chunker, collection=COLLECTION, dim=DIM,
        keep_versions=keep_versions)


def _text(tag: str) -> str:
    body = " ".join(f"clause {tag} {i} covers flood and fire damage to the insured vehicle." for i in range(40))
    return f"Motor Policy Wording\n\nCOVERAGE\n\n{body}\n"


async def _latest_hashes(client) -> set[str]:
    flt = models.Filter(must=[models.FieldCondition(key="is_latest", match=models.MatchValue(value=True))])
    points, _ = await client.scroll(COLLECTION, scroll_filter=flt, limit=10_000, with_payload=["doc_hash"])
    return {p.payload["doc_hash"] for p in points}


def test_new_version_swaps_rollback_and_prune(tmp_path):
    warnings.simplefilter("ignore")  # local mode warns that payload indexes are no-ops

    async def run():
        client = AsyncQdrantClient(location=":memory:")
        pipe = _pipeline(client, keep_versions=2)
        doc = tmp_path / "motor-policy.txt"

        doc.write_text(_text("v1"), encoding="utf-8")
        r1 = await pipe.ingest_file(doc)
        assert (r1.status, r1.version) == ("indexed", 1)
        assert await _latest_hashes(client) == {r1.doc_hash}

        # Same content again: a plain duplicate, nothing changes.
        assert (await pipe.ingest_file(doc)).status == "duplicate"

        doc.write_text(_text("v2"), encoding="utf-8")
        r2 = await pipe.ingest_file(doc)
        assert (r2.status, r2.version) == ("indexed", 2)
        assert await _latest_hashes(client) == {r2.doc_hash}  # v1 hidden, not deleted
        versions = await versioning.list_versions(client, COLLECTION, r1.doc_id)
        assert [(v["version"], v["is_latest"]) for v in versions] == [(2, True), (1, False)]

        # Re-uploading v1's content is a rollback: promoted again without re-embedding.
        doc.write_text(_text("v1"), encoding="utf-8")
        rb = await pipe.ingest_file(doc)
        assert (rb.status, rb.version, rb.reason) == ("indexed", 1, "restored_previous_version")
        assert await _latest_hashes(client) == {r1.doc_hash}

        # A third distinct version with keep_versions=2 prunes the oldest non-latest version.
        doc.write_text(_text("v3"), encoding="utf-8")
        r3 = await pipe.ingest_file(doc)
        assert r3.version == 3
        versions = await versioning.list_versions(client, COLLECTION, r1.doc_id)
        assert [v["version"] for v in versions] == [3, 1]  # v2 pruned; v1 (most recently live) kept
        assert await _latest_hashes(client) == {r3.doc_hash}
        await client.close()

    asyncio.run(run())


def test_interrupted_swap_is_completed_on_retry(tmp_path):
    warnings.simplefilter("ignore")

    async def run():
        client = AsyncQdrantClient(location=":memory:")
        pipe = _pipeline(client)
        doc = tmp_path / "travel.txt"
        doc.write_text(_text("a"), encoding="utf-8")
        r1 = await pipe.ingest_file(doc)
        doc.write_text(_text("b"), encoding="utf-8")
        r2 = await pipe.ingest_file(doc)
        # Simulate a crash after "promote" but before "demote": both versions visible.
        await client.set_payload(COLLECTION, payload={"is_latest": True}, points=models.Filter(must=[
            models.FieldCondition(key="doc_hash", match=models.MatchValue(value=r1.doc_hash))]), wait=True)
        assert await _latest_hashes(client) == {r1.doc_hash, r2.doc_hash}

        retry = await pipe.ingest_file(doc)
        assert (retry.status, retry.reason) == ("indexed", "completed_interrupted_swap")
        assert await _latest_hashes(client) == {r2.doc_hash}
        await client.close()

    asyncio.run(run())
