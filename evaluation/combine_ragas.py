"""Combine Ragas results judged in several batches (e.g. one batch per day of LLM quota).

    python evaluation/combine_ragas.py evaluation/results/A-ragas-b1 evaluation/results/A-ragas-b2 ... \
        --out evaluation/results/A-ragas-combined

Reads each run's ``ragas_per_question.json`` (written by ``run_eval.py --ragas``), drops
duplicate question IDs (first one wins), and recomputes the per-metric means over all judged
questions. Questions where the judge failed (``null``) are excluded per metric, exactly as in a
single run. Writes ``summary.json`` and ``report.md`` to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]


def combine(per_question_lists: list[list[dict]]) -> dict:
    seen: dict[str, dict] = {}
    for rows in per_question_lists:
        for row in rows:
            seen.setdefault(str(row.get("id")), row)
    rows = list(seen.values())
    summary = {}
    for m in METRICS:
        vals = [r[m] for r in rows if r.get(m) is not None]
        summary[m] = round(statistics.mean(vals), 4) if vals else None
        summary[f"{m}_n"] = len(vals)
    return {"questions": len(rows), "summary": summary, "per_question": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run folders containing ragas_per_question.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lists, judges = [], set()
    for run in args.runs:
        pq = run / "ragas_per_question.json"
        if not pq.exists():
            print(f"missing {pq}", file=sys.stderr)
            return 2
        lists.append(json.loads(pq.read_text(encoding="utf-8")))
        s = run / "summary.json"
        if s.exists():
            judges.add((json.loads(s.read_text(encoding="utf-8")).get("ragas") or {}).get("judge_model"))
    result = combine(lists)
    result["runs"] = [str(r) for r in args.runs]
    result["judge_models"] = sorted(j for j in judges if j)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [f"# Combined Ragas results ({result['questions']} questions, {len(args.runs)} batches)", "",
             "| Metric | Score | n |", "|---|---|---|"]
    lines += [f"| {m} | {result['summary'][m]} | {result['summary'][m + '_n']} |" for m in METRICS]
    lines += ["", f"Judge model(s): {', '.join(result['judge_models']) or 'unknown'}", ""]
    if len(result["judge_models"]) > 1:
        lines.append("**Warning:** batches were judged by different models; the means are not comparable.")
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
