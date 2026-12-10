"""Evaluation gate for CI (bonus B6): fail the build when RAG quality regresses.

Two profiles, thresholds in ``evaluation/gate_thresholds.json``:

``offline`` (every push and pull request; no LLM, no Docker, ~10 min on a CI runner)
    Indexes the corpus with the *production* ingestion pipeline (parser, OCR, chunker,
    embedder, payload) at the *production* chunking into an in-process Qdrant, runs every
    evaluation question through the *production* search function, then checks
    retrieval quality (hit rate, MRR, source/doc recall on answerable questions) and the
    retrieval relevance gate (correct abstentions on unanswerable/irrelevant questions,
    false abstentions on answerable ones) at the deployed ``MIN_RELEVANCE_SCORE``.

        python evaluation/gate.py offline

``e2e`` / ``ragas`` (manual workflow run against a deployed stack)
    Checks a ``summary.json`` written by ``evaluation/run_eval.py`` (end-to-end abstention,
    citations, failures; with ``--ragas`` also faithfulness, relevancy, correctness ...).

        python evaluation/gate.py check evaluation/results/<run>/summary.json --profile e2e

Exit code 0 = pass, 1 = a metric is below/above its threshold, 2 = setup error. A Markdown
table is printed and, on GitHub Actions, appended to the job summary.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = Path(__file__).resolve().parent / "gate_thresholds.json"


def _get(d: dict, path: str):
    for part in path.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def check(summary: dict, rules: dict) -> tuple[bool, list[dict]]:
    rows, ok = [], True
    for path, rule in rules.items():
        value = _get(summary, path)
        if value is None:
            passed = False
        else:
            passed = ("min" not in rule or value >= rule["min"]) and ("max" not in rule or value <= rule["max"])
        ok &= passed
        bound = f">= {rule['min']}" if "min" in rule else f"<= {rule['max']}"
        rows.append({"metric": path, "value": value, "threshold": bound, "pass": passed, "why": rule.get("why", "")})
    return ok, rows


def report(title: str, ok: bool, rows: list[dict], context: str = "") -> str:
    lines = [f"### {title}: {'PASS' if ok else 'FAIL'}", ""]
    if context:
        lines += [context, ""]
    lines += ["| metric | value | threshold | result |", "|---|---|---|---|"]
    for r in rows:
        value = "missing" if r["value"] is None else r["value"]
        lines.append(f"| `{r['metric']}` | {value} | {r['threshold']} | {'✅' if r['pass'] else '❌'} |")
    text = "\n".join(lines) + "\n"
    step_summary = os.getenv("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return text


def deployed_min_relevance() -> float | None:
    """The MIN_RELEVANCE_SCORE default in docker-compose.yml (what `docker compose up` runs)."""
    m = re.search(r"MIN_RELEVANCE_SCORE:\s*\$\{MIN_RELEVANCE_SCORE:-([0-9.]+)\}",
                  (ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    return float(m.group(1)) if m else None


async def offline_summary(cfg: dict) -> dict:
    sys.path.insert(0, str(ROOT / "experiments"))
    from qdrant_client import AsyncQdrantClient
    from run_retrieval_experiments import MODEL, build_index, load_questions, run_queries

    from metrics import retrieval_metrics, retrieval_metrics_by_category, threshold_sweep
    from ragcommon.embedder import FastEmbedModels
    from ragcommon.logging import configure_logging

    configure_logging("eval-gate", "WARNING")
    models = FastEmbedModels(MODEL, sparse_model="Qdrant/bm25",
                             reranker_model="Xenova/ms-marco-MiniLM-L-6-v2" if cfg["rerank"] else None)
    client = AsyncQdrantClient(location=":memory:")
    dirs = [ROOT / "data" / "raw", ROOT / "data" / "supplementary"]
    collection, idx = await build_index(client, models, cfg["chunk_size"], cfg["overlap"], dirs)
    questions = load_questions()
    rows, latency = await run_queries(client, models, collection, questions, cfg["top_k"], cfg["mode"],
                                      cfg["rerank"], {})
    await client.close()
    gate = threshold_sweep(rows, [cfg["min_relevance_score"]])[0]
    return {"config": cfg, "index": idx, "retrieval": retrieval_metrics(rows),
            "retrieval_by_category": retrieval_metrics_by_category(rows),
            "relevance_gate": gate, "latency_ms": latency}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("offline", help="index + retrieve in-process, then check the 'offline' thresholds")
    pc = sub.add_parser("check", help="check an existing summary.json")
    pc.add_argument("summary", type=Path)
    pc.add_argument("--profile", default="e2e", help="threshold profile: e2e | ragas | offline")
    args = ap.parse_args()

    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    if args.cmd == "check":
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
        ok, rows = check(summary, thresholds[args.profile]["rules"])
        print(report(f"Evaluation gate ({args.profile})", ok, rows, f"summary: `{args.summary}`"))
        return 0 if ok else 1

    cfg = thresholds["offline"]["config"]
    deployed = deployed_min_relevance()
    if deployed is None or abs(deployed - cfg["min_relevance_score"]) > 1e-9:
        print(f"gate config min_relevance_score={cfg['min_relevance_score']} does not match the "
              f"docker-compose.yml default ({deployed}); update one of them", file=sys.stderr)
        return 2
    sys.path[:0] = [str(ROOT / "services" / "common"), str(ROOT / "services" / "ingestion"),
                    str(ROOT / "evaluation")]
    os.environ.setdefault("OCR_CACHE_DIR", str(ROOT / ".ocr-cache"))
    summary = asyncio.run(offline_summary(cfg))
    out = ROOT / "evaluation" / "results" / "ci-gate"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ok, rows = check(summary, thresholds["offline"]["rules"])
    ctx = (f"chunk {cfg['chunk_size']} / overlap {cfg['overlap']} / {cfg['mode']} / top-k {cfg['top_k']} / "
           f"rerank {cfg['rerank']} / MIN_RELEVANCE_SCORE {cfg['min_relevance_score']} · "
           f"{summary['index']['chunks']} chunks · {summary['retrieval'].get('n')} answerable questions")
    print(report("Evaluation gate (offline retrieval)", ok, rows, ctx))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
