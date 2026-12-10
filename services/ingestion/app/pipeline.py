"""Offline indexing pipeline: file -> parse -> chunk -> embed -> upsert into Qdrant.

Duplicate prevention (brief §3.1, §9 "Duplicate document uploaded")
------------------------------------------------------------------
* A document's identity is the **SHA-256 of its bytes** (``doc_hash``), not its file name,
  so a renamed copy is still recognised as a duplicate.
* Point ids are **deterministic**: ``uuid5(doc_hash, chunk_config, chunk_index)``. Even if two
  workers race on the same file, they write the same ids and Qdrant's upsert simply
  overwrites; no duplicate vectors can appear.
* Every point stores ``chunk_total``. A document counts as indexed only when the number of
  stored points equals ``chunk_total``; a half-indexed document (worker crashed mid-way) is
  therefore re-processed and completed instead of being skipped forever.

The pipeline is transport-agnostic: the embedder can be the remote embedding service
(production) or an in-process model (experiments, tests).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from qdrant_client import AsyncQdrantClient, models

from ragcommon.logging import get_logger
from ragcommon.metrics import INGEST_CHUNKS, INGEST_DOCS, INGEST_FAILURES, INGEST_LATENCY
from ragcommon.qdrant_schema import DENSE, SPARSE, ensure_collection, point_id

from .chunking import Chunk, Chunker
from .parsing import DocumentParseError, ParsedDocument, parse_document

log = get_logger("ingestion.pipeline")


class Embedder(Protocol):
    async def embed_passages(self, texts: list[str]) -> tuple[list[list[float]], list[dict] | None]: ...


@dataclass
class IngestResult:
    source: str
    status: str  # indexed | duplicate | failed
    doc_id: str | None = None
    doc_hash: str | None = None
    chunks: int = 0
    pages: int = 0
    version: int = 1
    reason: str | None = None
    error: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class TransientError(Exception):
    """Failure that may succeed on retry (embedding service or Qdrant temporarily down)."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def doc_id_from_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-")


class IngestionPipeline:
    def __init__(
        self,
        qdrant: AsyncQdrantClient,
        embedder: Embedder,
        chunker: Chunker,
        collection: str,
        dim: int,
        embed_batch: int = 32,
        upsert_batch: int = 64,
        embed_with_header: bool = True,
        shard_number: int = 1,
        replication_factor: int = 1,
        write_consistency_factor: int = 1,
        versioning: bool = False,
    ):
        self.qdrant = qdrant
        self.embedder = embedder
        self.chunker = chunker
        self.collection = collection
        self.dim = dim
        self.embed_batch = embed_batch
        self.upsert_batch = upsert_batch
        self.embed_with_header = embed_with_header
        self.dist = (shard_number, replication_factor, write_consistency_factor)
        self.versioning = versioning
        self._collection_ready = False

    async def ensure_collection(self) -> None:
        if not self._collection_ready:
            await ensure_collection(self.qdrant, self.collection, self.dim, *self.dist)
            self._collection_ready = True

    # ------------------------------------------------------------------ dedup
    async def indexed_state(self, doc_hash: str) -> tuple[int, int | None]:
        """Return (points stored, expected chunk_total) for a document hash."""
        flt = models.Filter(must=[models.FieldCondition(key="doc_hash", match=models.MatchValue(value=doc_hash))])
        count = (await self.qdrant.count(self.collection, count_filter=flt, exact=True)).count
        if count == 0:
            return 0, None
        points, _ = await self.qdrant.scroll(self.collection, scroll_filter=flt, limit=1, with_payload=["chunk_total"])
        total = points[0].payload.get("chunk_total") if points else None
        return count, total

    # ------------------------------------------------------------------ main entry
    async def ingest_file(self, path: str | Path, source_name: str | None = None) -> IngestResult:
        path = Path(path)
        source = source_name or path.name
        result = IngestResult(source=source, status="failed")
        t0 = time.perf_counter()
        try:
            await self.ensure_collection()
            if not path.is_file():
                raise DocumentParseError("not_found", f"file not found: {path}")
            doc_hash = await asyncio.to_thread(sha256_file, path)
            result.doc_hash = doc_hash
            result.doc_id = doc_id_from_name(source)

            stored, expected = await self.indexed_state(doc_hash)
            if stored and expected and stored >= expected:
                result.status, result.chunks, result.reason = "duplicate", stored, "content_hash_already_indexed"
                INGEST_DOCS.labels("duplicate").inc()
                log.info("document_duplicate_skipped", extra={"source": source, "doc_hash": doc_hash[:16], "chunks": stored})
                return result
            if stored:
                log.warning("document_partially_indexed_resuming",
                            extra={"source": source, "stored": stored, "expected": expected})

            # Parsing is CPU-bound: run it in a thread so the event loop keeps serving /health and /metrics.
            t = time.perf_counter()
            parsed: ParsedDocument = await asyncio.to_thread(parse_document, path)
            result.timings_ms["parse"] = _ms(t)
            INGEST_LATENCY.labels("parse").observe(time.perf_counter() - t)

            t = time.perf_counter()
            chunks = await asyncio.to_thread(self.chunker.chunk, parsed.blocks)
            result.timings_ms["chunk"] = _ms(t)
            if not chunks:
                raise DocumentParseError("no_chunks", "document produced no chunks")

            version = await self._next_version(source, doc_hash) if self.versioning else 1
            result.version = version

            t = time.perf_counter()
            dense, sparse = await self._embed(parsed, chunks)
            result.timings_ms["embed"] = _ms(t)
            INGEST_LATENCY.labels("embed").observe(time.perf_counter() - t)

            t = time.perf_counter()
            await self._upsert(parsed, chunks, dense, sparse, doc_hash, result.doc_id, version)
            result.timings_ms["upsert"] = _ms(t)
            INGEST_LATENCY.labels("upsert").observe(time.perf_counter() - t)

            if self.versioning:
                await self._retire_old_versions(source, doc_hash)

            result.status, result.chunks, result.pages = "indexed", len(chunks), parsed.pages
            INGEST_DOCS.labels("indexed").inc()
            INGEST_CHUNKS.inc(len(chunks))
            log.info(
                "document_indexed",
                extra={"source": source, "doc_id": result.doc_id, "doc_hash": doc_hash[:16], "chunks": len(chunks),
                       "pages": parsed.pages, "empty_pages": parsed.empty_pages, "ocr_pages": parsed.ocr_pages,
                       "version": version, "chunk_config": self.chunker.config_id, "timings_ms": result.timings_ms},
            )
            return result
        except DocumentParseError as exc:
            result.reason, result.error = exc.reason, str(exc)
            INGEST_DOCS.labels("failed").inc()
            INGEST_FAILURES.labels(exc.reason).inc()
            log.error("document_rejected", extra={"source": source, "reason": exc.reason, "error": str(exc)})
            return result
        except TransientError:
            INGEST_FAILURES.labels("transient").inc()
            raise
        except Exception as exc:  # unknown error: count it, never crash the worker
            result.reason, result.error = "internal_error", f"{type(exc).__name__}: {exc}"
            INGEST_DOCS.labels("failed").inc()
            INGEST_FAILURES.labels("internal_error").inc()
            log.exception("document_failed", extra={"source": source, "error": result.error})
            return result
        finally:
            result.timings_ms["total"] = _ms(t0)
            INGEST_LATENCY.labels("total").observe(time.perf_counter() - t0)

    # ------------------------------------------------------------------ steps
    def _embedding_text(self, parsed: ParsedDocument, chunk: Chunk) -> str:
        # Contextual header: the title and section give short chunks the context they lack
        # on their own ("...is excluded" -> excluded from *which* policy?).
        if not self.embed_with_header:
            return chunk.text
        header = parsed.title + (f" | {chunk.section}" if chunk.section else "")
        return f"{header}\n{chunk.text}"

    async def _embed(self, parsed: ParsedDocument, chunks: list[Chunk]):
        texts = [self._embedding_text(parsed, c) for c in chunks]
        dense: list[list[float]] = []
        sparse: list[dict] | None = []
        for i in range(0, len(texts), self.embed_batch):
            try:
                d, s = await self.embedder.embed_passages(texts[i : i + self.embed_batch])
            except Exception as exc:
                raise TransientError(f"embedding failed: {exc}") from exc
            dense.extend(d)
            if s is None:
                sparse = None
            elif sparse is not None:
                sparse.extend(s)
        if len(dense) != len(chunks):
            raise TransientError("embedding count mismatch")
        return dense, sparse

    async def _upsert(self, parsed, chunks, dense, sparse, doc_hash, doc_id, version) -> None:
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        points = []
        for i, chunk in enumerate(chunks):
            vector: dict = {DENSE: dense[i]}
            if sparse is not None:
                vector[SPARSE] = models.SparseVector(indices=sparse[i]["indices"], values=sparse[i]["values"])
            points.append(
                models.PointStruct(
                    id=point_id(doc_hash, chunk.chunk_index, self.chunker.config_id),
                    vector=vector,
                    payload={
                        "doc_id": doc_id,
                        "doc_hash": doc_hash,
                        "source": parsed.source,
                        "title": parsed.title,
                        "doc_type": parsed.doc_type,
                        "page": chunk.page,
                        "page_end": chunk.page_end,
                        "section": chunk.section,
                        "chunk_index": chunk.chunk_index,
                        "chunk_total": len(chunks),
                        "token_count": chunk.token_count,
                        "text": chunk.text,
                        "version": version,
                        # Versioned mode writes the new version hidden; _retire_old_versions swaps it in.
                        "is_latest": not self.versioning,
                        "ingested_at": now,
                        "chunk_config": self.chunker.config_id,
                    },
                )
            )
        for i in range(0, len(points), self.upsert_batch):
            try:
                await self.qdrant.upsert(self.collection, points=points[i : i + self.upsert_batch], wait=True)
            except Exception as exc:
                raise TransientError(f"qdrant upsert failed: {exc}") from exc

    # ------------------------------------------------------------------ versioning (bonus B7)
    # No-op defaults; VersionedIngestionPipeline (app/versioning.py) overrides both.
    async def _next_version(self, source: str, doc_hash: str) -> int:
        return 1

    async def _retire_old_versions(self, source: str, doc_hash: str) -> None:
        return None


def _ms(t: float) -> float:
    return round((time.perf_counter() - t) * 1000, 2)
