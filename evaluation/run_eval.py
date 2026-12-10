"""Automated end-to-end RAG evaluation against the running system.

    python evaluation/run_eval.py --api http://localhost:8080 --name baseline --ragas

1. Sends every dataset question to ``POST /v1/query`` (through the gateway, so it measures
   the real deployed path) with ``--workers`` parallel workers. 429/503 responses are
   retried with backoff, honouring ``Retry-After`` (LLM rate limits).
2. Stores every raw response (answer, contexts, citations, timings) in
   ``evaluation/results/<name>/responses.jsonl``.
3. Computes deterministic metrics: retrieval hit-rate / MRR / recall against the reference
   pages, abstention accuracy (unanswerable + irrelevant evaluated separately), latency.
4. With ``--ragas``: LLM-judge metrics (faithfulness, answer relevancy, context precision,
   context recall, answer correctness) on the answerable questions.
5. Writes ``summary.json`` and a human-readable ``report.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from metrics import (  # noqa: E402
    ABSTAIN_CATEGORIES,
    abstention_metrics,
    latency_stats,
    retrieval_metrics,
    retrieval_metrics_by_category,
)

ROOT = Path(__file__).parent
DEFAULT_DATASET = ROOT / "dataset" / "eval_questions.jsonl"


def select(rows: list[dict], limit: int | None = None, categories: list[str] | None = None,
           offset: int = 0) -> list[dict]:
    """Pick questions: optional category filter, then a slice of the round-robin order.

    Round-robin over categories, so a small subset (e.g. a CI run) still covers every
    category, including the ones where the right answer is to abstain. ``offset`` takes the
    *next* slice of the same order, so ``--limit 18 --offset 0``, ``--offset 18``, ... give
    disjoint, category-balanced batches (e.g. one Ragas batch per day of LLM quota).
    """
    if categories:
        rows = [r for r in rows if r["category"] in categories]
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    order: list[dict] = []
    queues = [list(g) for g in by_cat.values()]
    while any(queues):
        for q in queues:
            if q:
                order.append(q.pop(0))
    end = offset + limit if limit else None
    return order[offset:end]


def load_dataset(path: Path, limit: int | None = None, categories: list[str] | None = None,
                 offset: int = 0) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not limit and not offset:
        return [r for r in rows if not categories or r["category"] in categories]
    return select(rows, limit, categories, offset)


async def ask(client: httpx.AsyncClient, api: str, item: dict, params: dict, max_tries: int = 6) -> dict:
    body = {"question": item["question"], "use_cache": False, **{k: v for k, v in params.items() if v is not None}}
    last_err = None
    for attempt in range(1, max_tries + 1):
        t = time.perf_counter()
        try:
            r = await client.post(f"{api}/v1/query", params={"include_contexts": "true"}, json=body)
            latency = (time.perf_counter() - t) * 1000
            if r.status_code == 200:
                return {"ok": True, "latency_ms": latency, "attempts": attempt, **r.json()}
            last_err = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code in (429, 503):
                wait = float(r.headers.get("retry-after", 2)) * attempt
                await asyncio.sleep(min(wait, 30))
                continue
            break
        except httpx.HTTPError as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            await asyncio.sleep(2 * attempt)
    return {"ok": False, "error": last_err, "attempts": max_tries}


async def collect(api: str, items: list[dict], params: dict, workers: int) -> list[dict]:
    sem = asyncio.Semaphore(workers)
    done = 0

    async with httpx.AsyncClient(timeout=120) as client:
        async def one(item):
            nonlocal done
            async with sem:
                res = await ask(client, api, item, params)
            done += 1
            status = "ok" if res.get("ok") else "ERR"
            print(f"[{done}/{len(items)}] {status} {item['id']} {item['question'][:60]}", flush=True)
            return {**item, "response": res}

        return await asyncio.gather(*(one(i) for i in items))


def to_metric_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        resp = r["response"]
        rows.append({
            "id": r["id"], "category": r["category"], "question": r["question"],
            "reference_answer": r.get("reference_answer", ""), "reference_sources": r.get("reference_sources", []),
            "ok": resp.get("ok", False), "answer": resp.get("answer", ""), "abstained": resp.get("abstained", False),
            "abstain_reason": resp.get("abstain_reason"), "contexts": resp.get("contexts", []),
            "citations": resp.get("citations", []), "top_score": (resp.get("retrieval") or {}).get("top_score"),
            "server_ms": (resp.get("timings_ms") or {}).get("total"), "client_ms": resp.get("latency_ms"),
            "timings_ms": resp.get("timings_ms", {}), "usage": resp.get("usage", {}),
        })
    return rows


def citation_accuracy(rows: list[dict]) -> dict:
    """Share of answered questions whose citations point to at least one reference document."""
    answered = [r for r in rows if r["ok"] and not r["abstained"] and r["category"] not in ABSTAIN_CATEGORIES]
    if not answered:
        return {}
    good = 0
    for r in answered:
        ref_docs = {s["doc_id"] for s in r["reference_sources"]}
        if any(c["doc_id"] in ref_docs for c in r["citations"]):
            good += 1
    no_cite = sum(1 for r in answered if not r["citations"])
    return {"n": len(answered), "cites_reference_doc": round(good / len(answered), 4),
            "answers_without_citation": no_cite}


def render_report(name: str, params: dict, s: dict) -> str:
    lines = [f"# Evaluation run: `{name}`", "", f"Parameters: `{json.dumps(params)}`", "",
             f"Questions: {s['n_questions']} · failed requests: {s['n_failed']}", ""]
    if s.get("ragas"):
        lines += ["## Ragas (answerable questions)", "", "| Metric | Score | n |", "|---|---|---|"]
        for k, v in s["ragas"]["summary"].items():
            if not k.endswith("_n"):
                lines.append(f"| {k} | {v} | {s['ragas']['summary'].get(k + '_n')} |")
        lines += ["", f"Judge model: `{s['ragas']['judge_model']}`", ""]
    r = s["retrieval"]
    lines += ["## Retrieval (vs. reference pages)", "", "| hit_rate | MRR | source_recall | doc_recall | avg context tokens |",
              "|---|---|---|---|---|", f"| {r.get('hit_rate')} | {r.get('mrr')} | {r.get('source_recall')} | "
              f"{r.get('doc_recall')} | {r.get('avg_context_tokens')} |", ""]
    lines += ["### By category", "", "| category | n | hit_rate | MRR | doc_recall |", "|---|---|---|---|---|"]
    for cat, m in s["retrieval_by_category"].items():
        lines.append(f"| {cat} | {m.get('n')} | {m.get('hit_rate')} | {m.get('mrr')} | {m.get('doc_recall')} |")
    lines += ["", "## Abstention", "", "| category | n | rate |", "|---|---|---|"]
    for cat, m in s["abstention"].items():
        if cat == "overall":
            continue
        key = next(k for k in m if k != "n")
        lines.append(f"| {cat} | {m['n']} | {key} = {m[key]} |")
    lines += ["", f"Overall: `{json.dumps(s['abstention']['overall'])}`", "",
              "## Latency", "", f"Server-side (application instrumentation): `{json.dumps(s['latency_server'])}`", "",
              f"Client-side (incl. gateway): `{json.dumps(s['latency_client'])}`", "",
              f"Per stage (mean ms): `{json.dumps(s['stage_means_ms'])}`", "",
              "## Cost", "", f"`{json.dumps(s['usage'])}`", "", "## Citations", "", f"`{json.dumps(s['citations'])}`", ""]
    return "\n".join(lines)


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["ok"]]
    stage_keys = sorted({k for r in ok for k in r["timings_ms"] if k != "total"})
    stage_means = {k: round(sum(r["timings_ms"].get(k, 0) for r in ok if k in r["timings_ms"]) /
                            max(1, sum(1 for r in ok if k in r["timings_ms"])), 1) for k in stage_keys}
    pt = sum(r["usage"].get("prompt_tokens", 0) for r in ok)
    ct = sum(r["usage"].get("completion_tokens", 0) for r in ok)
    cost = sum(r["usage"].get("cost_usd", 0) for r in ok)
    return {
        "n_questions": len(rows), "n_failed": len(rows) - len(ok),
        "retrieval": retrieval_metrics(ok), "retrieval_by_category": retrieval_metrics_by_category(ok),
        "abstention": abstention_metrics(ok),
        "latency_server": latency_stats([r["server_ms"] for r in ok if r["server_ms"] is not None]),
        "latency_server_answered": latency_stats([r["server_ms"] for r in ok if not r["abstained"] and r["server_ms"]]),
        "latency_client": latency_stats([r["client_ms"] for r in ok if r["client_ms"] is not None]),
        "stage_means_ms": stage_means,
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "cost_usd": round(cost, 6),
                  "cost_per_query_usd": round(cost / max(1, len(ok)), 8)},
        "citations": citation_accuracy(ok),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8080")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--name", default=time.strftime("run-%Y%m%d-%H%M%S"))
    ap.add_argument("--workers", type=int, default=4, help="parallel evaluation workers")
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--mode", choices=["dense", "hybrid"])
    ap.add_argument("--rerank", action="store_true", default=None)
    ap.add_argument("--collection")
    ap.add_argument("--limit", type=int, help="category-balanced subset of this size")
    ap.add_argument("--offset", type=int, default=0, help="skip this many questions of the balanced order")
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--ragas", action="store_true", help="also compute Ragas LLM-judge metrics")
    ap.add_argument("--ragas-workers", type=int, default=2)
    ap.add_argument("--from-responses", type=Path, help="skip querying; re-score a saved responses.jsonl")
    args = ap.parse_args()

    params = {"top_k": args.top_k, "mode": args.mode, "rerank": args.rerank, "collection": args.collection}
    out = ROOT / "results" / args.name
    out.mkdir(parents=True, exist_ok=True)

    if args.from_responses:
        results = [json.loads(l) for l in args.from_responses.read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.limit or args.offset or args.categories:  # e.g. judge one batch per day
            results = select(results, args.limit, args.categories, args.offset)
    else:
        items = load_dataset(args.dataset, args.limit, args.categories, args.offset)
        t = time.perf_counter()
        results = asyncio.run(collect(args.api, items, params, args.workers))
        print(f"collected {len(results)} responses in {time.perf_counter() - t:.1f}s")
        with (out / "responses.jsonl").open("w", encoding="utf-8") as fh:
            for r in results:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    rows = to_metric_rows(results)
    summary = summarize(rows)
    summary["params"] = params

    if args.ragas:
        from ragas_eval import run_ragas

        answerable = [r for r in rows if r["ok"] and r["category"] not in ABSTAIN_CATEGORIES]
        ragas_rows = [{"id": r["id"], "question": r["question"], "answer": r["answer"],
                       "contexts": [c["text"] for c in r["contexts"]], "reference_answer": r["reference_answer"]}
                      for r in answerable]
        summary["ragas"] = run_ragas(ragas_rows, max_workers=args.ragas_workers)
        (out / "ragas_per_question.json").write_text(json.dumps(summary["ragas"]["per_question"], indent=2))

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render_report(args.name, params, summary), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("retrieval", "abstention", "latency_server")}, indent=2))
    if summary.get("ragas"):
        print(json.dumps(summary["ragas"]["summary"], indent=2))
    print(f"report: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
