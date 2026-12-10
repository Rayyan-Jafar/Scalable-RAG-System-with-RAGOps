"""Command-line indexing, bypassing the queue.

Used for experiments (index the dataset into a separate collection per chunking config)
and for local development without Redis.

    python -m app.cli index --dir data/raw --collection exp_c256_o10 \
        --chunk-size 256 --overlap 0.1 --local
    python -m app.cli inspect data/raw/Motor-Insurance-Policy-Wording.pdf --chunk-size 512
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from qdrant_client import AsyncQdrantClient

from ragcommon.logging import configure_logging

from .chunking import Chunker, get_token_counter
from .parsing import SUPPORTED_SUFFIXES, parse_document
from .pipeline import IngestionPipeline


async def index(args) -> int:
    from ragcommon.embedder import FastEmbedModels

    from .embedders import LocalEmbedder, RemoteEmbedder

    qdrant = AsyncQdrantClient(url=args.qdrant_url, timeout=60)
    if args.local:
        models = FastEmbedModels(args.model, sparse_model=None if args.no_sparse else "Qdrant/bm25")
        embedder, dim = LocalEmbedder(models, sparse=not args.no_sparse), models.dim
    else:
        from ragcommon.http_client import ServiceClient

        embedder, dim = RemoteEmbedder(ServiceClient(args.embedding_url, "embedding", "cli", timeout_s=120)), args.dim
    chunker = Chunker(get_token_counter(args.model), args.chunk_size, args.overlap)
    pipe = IngestionPipeline(qdrant, embedder, chunker, args.collection, dim,
                             embed_with_header=not args.no_header)
    files = [p for d in args.dir.split(",") for p in sorted(Path(d.strip()).glob("*"))
             if p.suffix.lower() in SUPPORTED_SUFFIXES]
    results = [await pipe.ingest_file(p) for p in files]
    for r in results:
        print(json.dumps({k: r.to_dict()[k] for k in ("source", "status", "chunks", "pages", "reason", "timings_ms")}))
    await qdrant.close()
    return 0 if all(r.status != "failed" for r in results) else 1


def inspect(args) -> int:
    doc = parse_document(args.file)
    chunker = Chunker(get_token_counter(args.model), args.chunk_size, args.overlap)
    chunks = chunker.chunk(doc.blocks)
    print(f"{doc.source}: {doc.pages} pages, {len(doc.blocks)} blocks, {len(chunks)} chunks, "
          f"empty pages={doc.empty_pages}, ocr pages={doc.ocr_pages}, type={doc.doc_type}")
    sections = sorted({c.section for c in chunks if c.section})
    print(f"sections detected ({len(sections)}):", *sections[:60], sep="\n  ")
    for c in chunks[: args.show]:
        print(f"\n--- chunk {c.chunk_index} p{c.page}-{c.page_end} [{c.section}] {c.token_count} tok\n{c.text[:600]}")
    return 0


def main() -> int:
    configure_logging("ingestion-cli", os.environ.get("LOG_LEVEL", "WARNING"))
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("index")
    pi.add_argument("--dir", default="data/raw,data/supplementary", help="comma-separated directories")
    pi.add_argument("--collection", default="insurance_policies")
    pi.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL", "http://localhost:6333"))
    pi.add_argument("--embedding-url", default=os.environ.get("EMBEDDING_URL", "http://localhost:8001"))
    pi.add_argument("--local", action="store_true", help="embed in-process instead of calling the embedding service")
    pi.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    pi.add_argument("--dim", type=int, default=384)
    pi.add_argument("--chunk-size", type=int, default=512)
    pi.add_argument("--overlap", type=float, default=0.1)
    pi.add_argument("--no-sparse", action="store_true")
    pi.add_argument("--no-header", action="store_true")
    pc = sub.add_parser("inspect")
    pc.add_argument("file")
    pc.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    pc.add_argument("--chunk-size", type=int, default=512)
    pc.add_argument("--overlap", type=float, default=0.1)
    pc.add_argument("--show", type=int, default=3)
    args = p.parse_args()
    if args.cmd == "index":
        return asyncio.run(index(args))
    return inspect(args)


if __name__ == "__main__":
    sys.exit(main())
