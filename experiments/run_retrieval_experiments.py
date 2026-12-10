"""Retrieval experiments (brief §7.2) — no LLM and no Docker required.

Parameters investigated
-----------------------
* chunk size: 256 / 512 / 1024 tokens
* overlap:    0% / 10% / 20%
* top-k:      3 / 5 / 10
* retrieval:  dense vs. hybrid (dense + BM25, RRF), with and without cross-encoder reranking

For every chunking configuration the corpus is indexed once into an embedded (in-process)
Qdrant using the *production* ingestion pipeline (same parser, OCR, chunker, embedder and
payload), then every evaluation question is run through the *production* search function
(`ragcommon.search.search`). Metrics come from `evaluation/metrics.py` (hit rate, MRR,
source recall, doc recall, context tokens) plus measured latency per stage.

It also records the best dense similarity per question so the abstention threshold can be
calibrated (answerable vs. irrelevant/unanswerable score distributions).

    python experiments/run_retrieval_experiments.py              # full grid
    python experiments/run_retrieval_experiments.py --quick      # 512/10% only

Outputs: experiments/results/retrieval_grid.csv, retrieval_grid.md, threshold_sweep.csv,
score_distribution.png
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "services" / "common"), str(ROOT / "services" / "ingestion"), str(ROOT / "evaluation")]
os.environ.setdefault("OCR_CACHE_DIR", str(ROOT / ".ocr-cache"))

from qdrant_client import AsyncQdrantClient  # noqa: E402

from app.chunking import Chunker, get_token_counter  # noqa: E402
from app.embedders import LocalEmbedder  # noqa: E402
from app.pipeline import IngestionPipeline  # noqa: E402
from metrics import ABSTAIN_CATEGORIES, retrieval_metrics, threshold_sweep  # noqa: E402
from ragcommon.embedder import FastEmbedModels  # noqa: E402
from ragcommon.logging import configure_logging  # noqa: E402
from ragcommon.search import search  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
DATASET = ROOT / "evaluation" / "dataset" / "eval_questions.jsonl"
MODEL = "BAAI/bge-small-en-v1.5"


def load_questions() -> list[dict]:
    return [json.loads(l) for l in DATASET.read_text(encoding="utf-8").splitlines() if l.strip()]


async def build_index(client, models, chunk_size: int, overlap: float, data_dirs: list[Path]) -> tuple[str, dict]:
    name = f"exp_c{chunk_size}_o{int(overlap * 100)}"
    if await client.collection_exists(name):
        await client.delete_collection(name)
    chunker = Chunker(get_token_counter(MODEL), chunk_size, overlap)
    pipe = IngestionPipeline(client, LocalEmbedder(models, sparse=True), chunker, name, models.dim)
    t = time.perf_counter()
    results = [await pipe.ingest_file(p) for d in data_dirs for p in sorted(d.glob("*.pdf"))]
    took = time.perf_counter() - t
    chunks = sum(r.chunks for r in results)
    failed = [r.source for r in results if r.status == "failed"]
    if failed:
        print("WARNING failed:", failed, [r.error for r in results if r.status == "failed"])
    info = {"collection": name, "chunks": chunks, "index_s": round(took, 1),
            "chunks_per_s": round(chunks / took, 1) if took else None}
    print(f"indexed {name}: {info}", flush=True)
    return name, info


async def run_queries(client, models, collection: str, questions: list[dict], top_k: int, mode: str,
                      rerank: bool, cache: dict) -> tuple[list[dict], dict]:
    rows, emb_ms, srch_ms, rr_ms = [], [], [], []

    async def rerank_fn(q, docs):
        return await asyncio.to_thread(models.rerank, q, docs)

    for item in questions:
        q = item["question"]
        t = time.perf_counter()
        if q not in cache:  # query embeddings don't depend on the index: compute once
            dense = (await asyncio.to_thread(models.embed_dense, [q], "query"))[0]
            sparse = (await asyncio.to_thread(models.embed_sparse, [q], "query"))[0]
            cache[q] = (dense, sparse, (time.perf_counter() - t) * 1000)
        dense, sparse, e_ms = cache[q]
        emb_ms.append(e_ms)
        chunks, info = await search(client, collection, q, dense, sparse, top_k=top_k, mode=mode,
                                    rerank_fn=rerank_fn if rerank else None, rerank_candidates=20)
        srch_ms.append(info.qdrant_s * 1000)
        if info.rerank_s is not None:
            rr_ms.append(info.rerank_s * 1000)
        rows.append({**item, "contexts": [c.model_dump() for c in chunks], "top_score": info.max_dense_score})
    lat = {"embed_ms": round(statistics.mean(emb_ms), 1), "search_ms": round(statistics.mean(srch_ms), 1),
           "rerank_ms": round(statistics.mean(rr_ms), 1) if rr_ms else 0.0}
    lat["retrieval_total_ms"] = round(lat["embed_ms"] + lat["search_ms"] + lat["rerank_ms"], 1)
    return rows, lat


def write_outputs(grid: list[dict], sweep: list[dict], scores: list[dict]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    keys = list(grid[0].keys())
    with (RESULTS / "retrieval_grid.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(grid)
    cols = ["chunk_size", "overlap", "top_k", "mode", "rerank", "hit_rate", "mrr", "source_recall", "doc_recall",
            "avg_context_tokens", "retrieval_total_ms", "chunks"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in grid:
        md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    (RESULTS / "retrieval_grid.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if sweep:
        with (RESULTS / "threshold_sweep.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sweep[0].keys()))
            w.writeheader()
            w.writerows(sweep)
    (RESULTS / "top_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        for cat_group, color in (("answerable", "tab:green"), ("unanswerable", "tab:orange"), ("irrelevant", "tab:red")):
            vals = [s["top_score"] for s in scores if s["group"] == cat_group and s["top_score"] is not None]
            if vals:
                ax.hist(vals, bins=20, range=(0.3, 1.0), alpha=0.55, label=f"{cat_group} (n={len(vals)})", color=color)
        ax.set_xlabel("best dense cosine similarity")
        ax.set_ylabel("questions")
        ax.set_title("Top retrieval score by question type (abstention threshold calibration)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / "score_distribution.png", dpi=130)
    except Exception as exc:  # plotting is optional
        print("plot skipped:", exc)


async def main_async(args) -> None:
    configure_logging("experiments", "WARNING")
    questions = load_questions()
    models = FastEmbedModels(MODEL, sparse_model="Qdrant/bm25", reranker_model="Xenova/ms-marco-MiniLM-L-6-v2")
    client = AsyncQdrantClient(path=str(ROOT / ".qdrant-local"))
    chunk_sizes = [512] if args.quick else args.chunk_sizes
    overlaps = [0.1] if args.quick else args.overlaps
    grid, cache = [], {}
    sweep, scores = [], []
    for cs in chunk_sizes:
        for ov in overlaps:
            collection, idx = await build_index(client, models, cs, ov, [Path(d) for d in args.data_dir.split(",")])
            # Full retrieval-mode sweep only on the default chunking; top-k sweep on all.
            modes = [("dense", False), ("hybrid", False), ("dense", True), ("hybrid", True)] \
                if (cs == 512 and ov == 0.1) or args.all_modes else [("dense", False)]
            for mode, rerank in modes:
                for k in args.top_ks:
                    rows, lat = await run_queries(client, models, collection, questions, k, mode, rerank, cache)
                    m = retrieval_metrics(rows)
                    grid.append({"chunk_size": cs, "overlap": ov, "top_k": k, "mode": mode, "rerank": rerank,
                                 **{key: m[key] for key in ("hit_rate", "mrr", "source_recall", "doc_recall",
                                                            "avg_context_tokens")},
                                 **lat, "chunks": idx["chunks"], "index_s": idx["index_s"]})
                    print(json.dumps(grid[-1]), flush=True)
                    if cs == 512 and ov == 0.1 and mode == "dense" and not rerank and k == 5:
                        sweep = threshold_sweep(rows, [round(0.40 + 0.025 * i, 3) for i in range(17)])
                        for r in rows:
                            group = r["category"] if r["category"] in ABSTAIN_CATEGORIES else "answerable"
                            scores.append({"id": r["id"], "group": group, "top_score": r["top_score"]})
    write_outputs(grid, sweep, scores)
    await client.close()
    print("results in", RESULTS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=f"{ROOT / 'data' / 'raw'},{ROOT / 'data' / 'supplementary'}",
                    help="comma-separated corpus directories")
    ap.add_argument("--chunk-sizes", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--overlaps", type=float, nargs="+", default=[0.0, 0.1, 0.2])
    ap.add_argument("--top-ks", type=int, nargs="+", default=[3, 5, 10])
    ap.add_argument("--all-modes", action="store_true", help="hybrid/rerank on every chunking config")
    ap.add_argument("--quick", action="store_true")
    asyncio.run(main_async(ap.parse_args()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
