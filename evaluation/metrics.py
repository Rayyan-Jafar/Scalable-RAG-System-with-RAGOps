"""Deterministic evaluation metrics (no LLM judge needed).

Retrieval metrics compare retrieved chunks against the *reference sources* in the dataset
(document + page numbers verified by hand). A chunk "hits" a reference if it comes from the
same document and its page span overlaps the reference pages.

* ``hit_rate@k``      — share of questions with at least one relevant chunk in the top-k.
* ``mrr@k``           — mean reciprocal rank of the first relevant chunk (rewards ranking it first).
* ``source_recall@k`` — share of the reference (document, page) items that are covered.
* ``doc_recall@k``    — share of reference documents represented (key for cross-document questions).
* ``context_tokens``  — tokens sent to the LLM as context (a direct cost/latency driver).

Abstention metrics are computed separately for the question categories where the right
behaviour is to refuse (``unanswerable``, ``irrelevant``) and for the answerable ones (where
refusing is a false abstention).
"""

from __future__ import annotations

import statistics
from collections import defaultdict

ABSTAIN_CATEGORIES = {"unanswerable", "irrelevant"}


def _chunk_pages(chunk: dict) -> set[int]:
    start = chunk.get("page") or 0
    end = chunk.get("page_end") or start
    return set(range(start, end + 1))


def chunk_is_relevant(chunk: dict, refs: list[dict]) -> bool:
    pages = _chunk_pages(chunk)
    for ref in refs:
        if chunk.get("doc_id") == ref["doc_id"] and (not ref.get("pages") or pages & set(ref["pages"])):
            return True
    return False


def retrieval_metrics(rows: list[dict], k: int | None = None) -> dict:
    """rows: [{"category", "reference_sources", "contexts": [chunk dicts in rank order]}]"""
    answerable = [r for r in rows if r["category"] not in ABSTAIN_CATEGORIES and r.get("reference_sources")]
    if not answerable:
        return {}
    hits, rr, src_rec, doc_rec, toks = [], [], [], [], []
    for r in answerable:
        ctx = r.get("contexts") or []
        if k:
            ctx = ctx[:k]
        refs = r["reference_sources"]
        first = next((i for i, c in enumerate(ctx) if chunk_is_relevant(c, refs)), None)
        hits.append(1.0 if first is not None else 0.0)
        rr.append(1.0 / (first + 1) if first is not None else 0.0)
        items = [(ref["doc_id"], p) for ref in refs for p in (ref.get("pages") or [None])]
        covered = 0
        for doc_id, page in items:
            if any(c.get("doc_id") == doc_id and (page is None or page in _chunk_pages(c)) for c in ctx):
                covered += 1
        src_rec.append(covered / len(items))
        ref_docs = {ref["doc_id"] for ref in refs}
        doc_rec.append(len(ref_docs & {c.get("doc_id") for c in ctx}) / len(ref_docs))
        toks.append(sum(c.get("token_count") or max(1, len(c.get("text", "")) // 4) for c in ctx))
    n = len(answerable)
    return {
        "n": n,
        "hit_rate": round(sum(hits) / n, 4),
        "mrr": round(sum(rr) / n, 4),
        "source_recall": round(sum(src_rec) / n, 4),
        "doc_recall": round(sum(doc_rec) / n, 4),
        "avg_context_tokens": round(statistics.mean(toks), 1),
    }


def retrieval_metrics_by_category(rows: list[dict], k: int | None = None) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["category"]].append(r)
    return {cat: retrieval_metrics(rs, k) for cat, rs in sorted(groups.items()) if cat not in ABSTAIN_CATEGORIES}


def abstention_metrics(rows: list[dict]) -> dict:
    """rows: [{"category", "abstained": bool}]"""
    out: dict = {}
    for cat in sorted({r["category"] for r in rows}):
        rs = [r for r in rows if r["category"] == cat]
        rate = sum(1 for r in rs if r.get("abstained")) / len(rs)
        key = "correct_abstention_rate" if cat in ABSTAIN_CATEGORIES else "false_abstention_rate"
        out[cat] = {"n": len(rs), key: round(rate, 4)}
    should = [r for r in rows if r["category"] in ABSTAIN_CATEGORIES]
    should_not = [r for r in rows if r["category"] not in ABSTAIN_CATEGORIES]
    tp = sum(1 for r in should if r.get("abstained"))
    fp = sum(1 for r in should_not if r.get("abstained"))
    fn = len(should) - tp
    out["overall"] = {
        "abstain_precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "abstain_recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "correct_abstention_rate": round(tp / len(should), 4) if should else None,
        "false_abstention_rate": round(fp / len(should_not), 4) if should_not else None,
    }
    return out


def threshold_sweep(rows: list[dict], thresholds: list[float]) -> list[dict]:
    """Retrieval-gate abstention trade-off: rows need "category" and "top_score"."""
    out = []
    for t in thresholds:
        sim = [{"category": r["category"], "abstained": (r.get("top_score") or 0.0) < t} for r in rows]
        m = abstention_metrics(sim)["overall"]
        irr = [r for r in sim if r["category"] == "irrelevant"]
        out.append({"threshold": t, **m,
                    "irrelevant_abstained": round(sum(r["abstained"] for r in irr) / len(irr), 4) if irr else None})
    return out


def latency_stats(values_ms: list[float]) -> dict:
    if not values_ms:
        return {}
    v = sorted(values_ms)

    def pct(p: float) -> float:
        idx = min(len(v) - 1, max(0, int(round(p / 100 * (len(v) - 1)))))
        return round(v[idx], 1)

    return {"n": len(v), "mean_ms": round(statistics.mean(v), 1), "p50_ms": pct(50), "p95_ms": pct(95),
            "p99_ms": pct(99), "max_ms": round(v[-1], 1)}
