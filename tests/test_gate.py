"""CI evaluation gate (bonus B6): threshold checks and the compose/threshold consistency guard."""

from __future__ import annotations

import json
from pathlib import Path

import gate  # evaluation/ is on sys.path (conftest)


def test_check_min_max_and_missing_metrics():
    summary = {"retrieval": {"hit_rate": 0.95, "mrr": 0.70}, "relevance_gate": {"false_abstention_rate": 0.2}}
    rules = {
        "retrieval.hit_rate": {"min": 0.9},
        "retrieval.mrr": {"min": 0.75},                     # below
        "relevance_gate.false_abstention_rate": {"max": 0.1},  # above
        "retrieval.doc_recall": {"min": 0.5},               # missing -> fail, never a silent pass
    }
    ok, rows = gate.check(summary, rules)
    assert not ok
    assert [r["pass"] for r in rows] == [True, False, False, False]
    assert rows[3]["value"] is None


def test_all_pass():
    ok, _ = gate.check({"a": {"b": 1.0}}, {"a.b": {"min": 0.5, "max": 1.0}})
    assert ok


def test_thresholds_file_is_valid_and_matches_compose():
    t = json.loads((Path(gate.__file__).parent / "gate_thresholds.json").read_text(encoding="utf-8"))
    for profile in ("offline", "e2e", "ragas"):
        for rule in t[profile]["rules"].values():
            assert "min" in rule or "max" in rule
    assert gate.deployed_min_relevance() == t["offline"]["config"]["min_relevance_score"]
