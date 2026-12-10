"""Document versioning and incremental re-indexing (bonus B7).

A *document* is identified by its ``doc_id`` (derived from the file name). Each distinct content
hash uploaded under that name is a *version*. Point IDs include the content hash, so versions
never overwrite each other: the new version is written next to the old one.

Lifecycle of a new version::

    upload v2 ──► parse/chunk/embed ──► upsert with is_latest=false   (invisible to queries)
                                     ──► promote v2 (is_latest=true)  ─┐  the "swap"
                                     ──► demote  v1 (is_latest=false) ─┘
                                     ──► prune versions older than keep_versions

Retrieval filters on ``is_latest=true`` (``ragcommon.qdrant_schema.latest_only_filter``), so a
half-written version is never searched. The swap is two payload updates, not a transaction:
Qdrant has no multi-shard transactions. Promote runs before demote, so for a few milliseconds
both versions are visible (a duplicate context at worst) rather than neither (a gap in answers).

Re-uploading the content of an older, still-retained version is a **rollback**: its points are
promoted again without re-embedding. If a swap fails half-way (e.g. Qdrant node restart after
promote), the job is retried; the retry finds the complete version and finishes the swap.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from pathlib import Path

from qdrant_client import AsyncQdrantClient, models

from ragcommon.logging import get_logger

from .pipeline import IngestionPipeline, IngestResult, TransientError, doc_id_from_name, sha256_file

log = get_logger(__name__)

_HEAD_FIELDS = ["doc_hash", "version", "is_latest", "ingested_at", "activated_at", "chunk_total", "source",
                "chunk_config"]


def _match(key: str, value) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


async def list_versions(qdrant: AsyncQdrantClient, collection: str, doc_id: str) -> list[dict]:
    """One entry per stored version of ``doc_id``, newest first.

    Reads only the first chunk (``chunk_index=0``) of each version, so the cost is one point per
    version and per chunking config, not one per chunk.
    """
    flt = models.Filter(must=[_match("doc_id", doc_id), _match("chunk_index", 0)])
    points, _ = await qdrant.scroll(collection, scroll_filter=flt, limit=1000, with_payload=_HEAD_FIELDS)
    by_hash: dict[str, dict] = {}
    for p in points:
        pl = p.payload or {}
        h = pl.get("doc_hash")
        if not h:
            continue
        prev = by_hash.get(h)
        # Same content indexed under two chunking configs: report it once, latest flag wins.
        if prev is None or (pl.get("is_latest") and not prev.get("is_latest")):
            by_hash[h] = {k: pl.get(k) for k in _HEAD_FIELDS}
    return sorted(by_hash.values(), key=lambda v: v.get("version") or 0, reverse=True)


class VersionedIngestionPipeline(IngestionPipeline):
    def __init__(self, *args, keep_versions: int = 2, **kwargs):
        kwargs["versioning"] = True
        super().__init__(*args, **kwargs)
        # Versions kept in Qdrant, the latest included. 2 = latest + one version to roll back to.
        self.keep_versions = max(1, keep_versions)

    # ------------------------------------------------------------------ entry point
    async def ingest_file(self, path: str | Path, source_name: str | None = None) -> IngestResult:
        path = Path(path)
        source = source_name or path.name
        if path.is_file():
            try:
                reconciled = await self._reconcile_existing(path, source)
            except Exception as exc:  # fall through: the base pipeline reports the real error
                log.warning("version_reconcile_failed", extra={"source": source, "error": str(exc)})
                reconciled = None
            if reconciled is not None:
                return reconciled
        return await super().ingest_file(path, source_name)

    async def _reconcile_existing(self, path: Path, source: str) -> IngestResult | None:
        """Handle content that is already fully indexed under this doc_id.

        * already the only latest version → None (the base pipeline reports a duplicate);
        * retained older version → promote it again (rollback, no re-embedding);
        * latest but another version is also latest (an earlier swap failed half-way) → finish it.
        """
        await self.ensure_collection()
        doc_hash = await asyncio.to_thread(sha256_file, path)
        doc_id = doc_id_from_name(source)
        versions = await list_versions(self.qdrant, self.collection, doc_id)
        head = next((v for v in versions if v["doc_hash"] == doc_hash), None)
        if head is None:
            return None
        stored, expected = await self.indexed_state(doc_hash)
        if not expected or stored < expected:
            return None  # partially written: let the base pipeline resume it
        others_latest = any(v["is_latest"] for v in versions if v["doc_hash"] != doc_hash)
        if head["is_latest"] and not others_latest:
            return None
        await self._activate(doc_id, doc_hash)
        reason = "restored_previous_version" if not head["is_latest"] else "completed_interrupted_swap"
        log.info("document_version_activated",
                 extra={"source": source, "doc_id": doc_id, "version": head["version"], "reason": reason})
        return IngestResult(source=source, status="indexed", doc_id=doc_id, doc_hash=doc_hash,
                            chunks=stored, version=head["version"] or 1, reason=reason)

    # ------------------------------------------------------------------ hooks used by the base pipeline
    async def _next_version(self, source: str, doc_hash: str) -> int:
        versions = await list_versions(self.qdrant, self.collection, doc_id_from_name(source))
        for v in versions:
            if v["doc_hash"] == doc_hash:  # resuming a partially written version keeps its number
                return v["version"] or 1
        return max((v["version"] or 0 for v in versions), default=0) + 1

    async def _retire_old_versions(self, source: str, doc_hash: str) -> None:
        """Called after the new version is fully upserted (hidden). Swap, then prune."""
        await self._activate(doc_id_from_name(source), doc_hash)

    # ------------------------------------------------------------------ swap and prune
    async def _activate(self, doc_id: str, doc_hash: str) -> None:
        try:
            # 1) promote the new version, 2) demote every other version of this doc_id.
            await self.qdrant.set_payload(
                self.collection,
                payload={"is_latest": True, "activated_at": dt.datetime.now(dt.timezone.utc).isoformat()},
                points=models.Filter(must=[_match("doc_id", doc_id), _match("doc_hash", doc_hash)]), wait=True)
            await self.qdrant.set_payload(
                self.collection, payload={"is_latest": False},
                points=models.Filter(must=[_match("doc_id", doc_id)], must_not=[_match("doc_hash", doc_hash)]),
                wait=True)
        except Exception as exc:
            raise TransientError(f"version swap failed: {exc}") from exc
        try:
            await self._prune(doc_id, doc_hash)
        except Exception as exc:  # pruning is housekeeping: never fail the job for it
            log.warning("version_prune_failed", extra={"doc_id": doc_id, "error": str(exc)})

    async def _prune(self, doc_id: str, keep_hash: str) -> None:
        versions = await list_versions(self.qdrant, self.collection, doc_id)
        # Keep the versions that were live most recently (after a rollback that is not the highest number).
        older = sorted((v for v in versions if v["doc_hash"] != keep_hash),
                       key=lambda v: v.get("activated_at") or v.get("ingested_at") or "", reverse=True)
        for v in older[self.keep_versions - 1:]:
            flt = models.Filter(must=[_match("doc_id", doc_id), _match("doc_hash", v["doc_hash"])])
            await self.qdrant.delete(self.collection, points_selector=models.FilterSelector(filter=flt), wait=True)
            log.info("document_version_pruned", extra={"doc_id": doc_id, "version": v["version"]})
