"""Render eval_questions.jsonl as Markdown: docs/eval-questions.md, and the same tables inside
README.md between the QUESTIONS:START / QUESTIONS:END markers (the brief asks for the
evaluation questions with reference answers in the README).

    python evaluation/dataset/render_questions.py

The JSONL file is the source of truth; re-run this after editing it.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORDER = ["simple", "complex", "cross_document", "exclusions", "unanswerable", "irrelevant"]
MINIMUM = {"simple": 15, "complex": 10, "cross_document": 10, "exclusions": 5, "unanswerable": 5, "irrelevant": 5}


def sources(refs: list[dict]) -> str:
    return "<br>".join(f"`{r['doc_id']}` p.{','.join(map(str, r.get('pages') or []))}" for r in refs) or "—"


def main() -> None:
    rows = [json.loads(line) for line in (HERE / "eval_questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = Counter(r["category"] for r in rows)
    out = [
        "# Evaluation questions and reference answers",
        "",
        "Generated from `evaluation/dataset/eval_questions.jsonl` by `evaluation/dataset/render_questions.py` — "
        "edit the JSONL, not this file. Questions marked ★ are the ten sample queries from the assignment brief.",
        "",
        "| category | questions | required |",
        "|---|---|---|",
        *[f"| {c} | {counts.get(c, 0)} | ≥ {MINIMUM[c]} |" for c in ORDER],
        f"| **total** | **{len(rows)}** | ≥ 50 |",
        "",
    ]
    for cat in ORDER:
        out += [f"## {cat.replace('_', ' ').title()}", "", "| id | question | reference answer | sources |", "|---|---|---|---|"]
        for r in (r for r in rows if r["category"] == cat):
            star = " ★" if r.get("assignment_sample") else ""
            answer = r["reference_answer"] or ("*Should abstain.* " + r.get("note", ""))
            cell = lambda s: s.replace("|", "\\|").replace("\n", " ")  # noqa: E731
            out.append(f"| {r['id']}{star} | {cell(r['question'])} | {cell(answer)} | {sources(r['reference_sources'])} |")
        out.append("")
    target = ROOT / "docs" / "eval-questions.md"
    target.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {target} ({len(rows)} questions)")

    readme = ROOT / "README.md"
    start, end = "<!-- QUESTIONS:START -->", "<!-- QUESTIONS:END -->"
    text = readme.read_text(encoding="utf-8")
    if start in text and end in text:
        body = out[out.index("| category | questions | required |"):]  # tables only, no page title
        block = "\n".join([start, "<details>",
                           f"<summary><b>All {len(rows)} questions with reference answers</b> (click to expand)</summary>",
                           "", *body, "</details>", end])
        text = text[: text.index(start)] + block + text[text.index(end) + len(end):]
        readme.write_text(text, encoding="utf-8")
        print(f"updated {readme}")


if __name__ == "__main__":
    main()
