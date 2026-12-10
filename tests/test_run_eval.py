"""Question selection for evaluation runs (category-balanced subsets and batches)."""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))

from run_eval import DEFAULT_DATASET, load_dataset, select  # noqa: E402

ROWS = [json.loads(l) for l in DEFAULT_DATASET.read_text(encoding="utf-8").splitlines() if l.strip()]
CATEGORIES = {r["category"] for r in ROWS}


def test_full_dataset_by_default():
    assert len(load_dataset(DEFAULT_DATASET)) == len(ROWS)


def test_small_subset_covers_every_category():
    picked = load_dataset(DEFAULT_DATASET, limit=len(CATEGORIES))
    assert {r["category"] for r in picked} == CATEGORIES


def test_offset_batches_are_disjoint_and_cover_everything():
    batches = [select(ROWS, 18, None, off) for off in range(0, len(ROWS), 18)]
    ids = [r["id"] for b in batches for r in b]
    assert len(ids) == len(set(ids)) == len(ROWS)
    # each full batch is balanced: no category takes more than its fair share + 1
    first = Counter(r["category"] for r in batches[0])
    assert set(first) == CATEGORIES
    assert max(first.values()) - min(first.values()) <= 1


def test_category_filter():
    picked = select(ROWS, None, ["irrelevant"], 0)
    assert picked and all(r["category"] == "irrelevant" for r in picked)


def test_combine_ragas_batches_weights_by_question_and_dedups():
    from combine_ragas import combine

    b1 = [{"id": "s01", "faithfulness": 1.0, "answer_correctness": 0.5},
          {"id": "s02", "faithfulness": 0.0, "answer_correctness": None}]
    b2 = [{"id": "s03", "faithfulness": 0.5, "answer_correctness": 1.0},
          {"id": "s01", "faithfulness": 0.0, "answer_correctness": 0.0}]  # duplicate id: ignored
    out = combine([b1, b2])
    assert out["questions"] == 3
    assert out["summary"]["faithfulness"] == 0.5          # (1.0 + 0.0 + 0.5) / 3
    assert out["summary"]["answer_correctness"] == 0.75   # judge failure (None) excluded
    assert out["summary"]["answer_correctness_n"] == 2
    assert out["summary"]["context_recall"] is None
