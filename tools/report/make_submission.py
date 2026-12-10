"""Make the submission version of the technical report.

Reads docs/technical-report.md (the working copy with [[FILL ...]] markers) and writes
docs/technical-report-submission.md, in which every result that was not measured is stated
as not measured, with the run-guide step that would measure it. No numbers are invented.
Only the author's own details stay as highlighted [[FILL ...]] markers.

    python tools/report/make_submission.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "technical-report.md"
DST = ROOT / "docs" / "technical-report-submission.md"

ALLOWED_MARKERS = {
    "[[FILL: names and roll numbers]]",
    "[[FILL: submission date]]",
    "[[FILL: GitHub URL]]",
    "[[FILL: demo date]]",
}


def replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        sys.exit(f"expected exactly one match, found {count}: {old[:70]!r}")
    return text.replace(old, new)


def replace_block(text: str, start: str, end: str, new: str) -> str:
    """Replace text from `start` (inclusive) up to `end` (exclusive)."""
    i = text.find(start)
    if i < 0 or text.find(start, i + 1) >= 0:
        sys.exit(f"block start not unique: {start[:70]!r}")
    j = text.find(end, i)
    if j < 0:
        sys.exit(f"block end not found: {end[:70]!r}")
    return text[:i] + new + text[j:]


STATUS_NOTE = """> **Status of the results.** This report contains measured results only. The retrieval
> experiment grid, abstention-threshold calibration, CI-gate baseline, OCR measurements and
> unit tests (89 passing) were run during development; each table cites its source file.
> The measurements that need the full Docker stack running with an LLM API key (end-to-end
> Ragas scores, load tests, fault-injection tests and live dashboards) were **not run for this
> submission**. Those sections describe the method and the implemented tooling and name the
> step in [run-guide.md](run-guide.md) (R1–R12) that produces the results.
"""

E2E_STATUS = """**Status: not run for this submission.** The evaluation harness (`evaluation/run_eval.py`,
`evaluation/ragas_eval.py`, `evaluation/combine_ragas.py`) is implemented and unit-tested.
The end-to-end runs need the deployed stack and an LLM API key, and were not performed. They
produce the tables the brief asks for in `evaluation/results/<run>/` (`summary.json`,
`report.md`):

* Ragas faithfulness, answer relevancy, context precision, context recall and answer
  correctness per configuration (run guide R5, R6);
* correct abstention for unanswerable and irrelevant questions, false abstention, citation
  rate, P50/P95 latency, per-stage latency, tokens and estimated cost per query (R4, R6).

The runs are designed to answer four questions:

1. Does hybrid search's retrieval gain (§6.3) carry through to faithfulness and correctness
   (A vs B)?
2. Do 256-token chunks keep answer quality while using 44 % fewer context tokens (A vs C)? If
   so, the default should change.
3. How many of the four in-domain unanswerable questions that pass the retrieval gate does the
   LLM refuse (gate 2)?
4. Where does the latency go? Generation is expected to dominate.

Cost estimates use the list prices in `LLM_PRICE_*` (`.env`), which have not been verified for
the account.

"""


def main() -> None:
    t = SRC.read_text(encoding="utf-8")

    # Header
    t = replace_once(
        t,
        "| Live Grafana URL | [[FILL R3: trycloudflare URL, captured on the demo day]] |",
        "| Live Grafana URL | created at the live demonstration (temporary tunnel) |",
    )
    t = replace_block(t, "> **How to read the blanks.**", "\n---", STATUS_NOTE)

    # 1. Summary
    t = replace_once(
        t,
        "Replicas are discovered by DNS and ejected on failure, and Qdrant survives a node\n  loss.",
        "Replicas are discovered by DNS and ejected on failure, and Qdrant is replicated to\n"
        "  survive a node loss.",
    )
    t = replace_once(
        t,
        "Capacity is therefore measured with a simulated LLM and reported separately from\n"
        "  real end-to-end runs, as the brief requires.",
        "The load-test design therefore measures capacity with a simulated LLM, reported\n"
        "  separately from real end-to-end runs, as the brief requires.",
    )
    t = replace_block(
        t,
        "End-to-end headline results (default configuration):",
        "\n---",
        "End-to-end results (Ragas scores, end-to-end latency, load-test throughput and\n"
        "fault-test outcomes) were not measured for this submission; see the status note above.\n",
    )

    # 4. Offline pipeline
    t = replace_block(
        t,
        "* **Measured ingestion throughput on the Docker stack:**",
        "\n\nDetails: [02-offline-pipeline.md]",
        "* **Ingestion throughput on the Docker stack:** not measured for this submission (run\n"
        "  guide R2).",
    )

    # 6.5 End-to-end and Ragas
    t = replace_once(
        t,
        "### 6.5 End-to-end and Ragas results (to be measured)",
        "### 6.5 End-to-end and Ragas evaluation (not run)",
    )
    t = replace_once(
        t,
        "**Ragas** (brief §7.2 table). Each configuration is judged",
        "**Planned Ragas protocol** (brief §7.2 table). Each configuration is judged",
    )
    t = replace_block(
        t,
        "| Config | Faithfulness | Answer relevancy |",
        "### 6.6 CI regression gate",
        E2E_STATUS,
    )

    # 7. Observability
    t = replace_block(
        t,
        "[[FILL R3: insert screenshots",
        "Details: [05-observability.md]",
        "Dashboard screenshots and the live URL were not captured for this submission; the\n"
        "dashboards are provisioned from code and are shown at the live demonstration (run guide\n"
        "R3). ",
    )

    # 8. Load testing
    t = replace_block(
        t,
        "**Test host:** [[FILL R7:",
        "\n\n**External LLM limits**",
        "**Status: not run for this submission.** The Locust scenario, the matrix runner\n"
        "(`loadtest/run_matrix.py`) and the plotting script are implemented; the runs are steps R7\n"
        "(mock LLM) and R8 (real LLM) of the run guide. All replicas share one machine, so scaling\n"
        "gains will be bounded by its cores.",
    )
    t = replace_block(
        t,
        " Observed quota headers:\n[[FILL R8:",
        "\n\n### 8.1",
        "",
    )
    t = replace_block(
        t,
        "| Replicas | Users | Throughput (req/s) | Avg latency (ms) | P95 latency (ms) | Error rate | Busiest service (CPU) |",
        "### 8.2",
        "Not run for this submission. The run (R7) writes throughput, average and P95 latency,\n"
        "error rate and per-service CPU and memory for each of the 15 points (1, 2, 4 replicas ×\n"
        "1, 10, 25, 50, 100 users), plus the graphs `throughput.png`, `latency_p95.png`,\n"
        "`error_rate.png` and `cpu_by_service.png`.\n\n",
    )
    t = replace_block(
        t,
        "| Replicas | Users | Throughput (req/s) | Avg latency (ms) | P95 latency (ms) | Error rate | 429/503 seen |",
        "### 8.3",
        "Not run for this submission (R8: 1 and 2 replicas × 1, 5, 10 users).\n\n",
    )
    t = replace_block(
        t,
        "**Observed under load:** [[FILL after R7:",
        "**Expected behaviour, to check against the results.**",
        "",
    )
    t = replace_once(
        t,
        "**Expected behaviour, to check against the results.**",
        "**Expected behaviour (not yet verified by measurement).**",
    )

    # 9. Reliability: drop the Observed and Result columns
    t = replace_once(
        t,
        "*Source: `reliability/results/<timestamp>.md` (Run 9). The script injects each failure, measures\n"
        "the system, restores it and records PASS or FAIL.*",
        "**Status: the fault-injection run was not performed for this submission.** The script\n"
        "`reliability/run_fault_tests.py` (run guide R9) injects each failure, measures the system,\n"
        "restores it and records PASS or FAIL in `reliability/results/<timestamp>.md`. The table\n"
        "lists the designed behaviour.",
    )
    t = replace_once(
        t,
        "| Scenario (brief §9) | Expected behaviour | Mechanism | Observed | Result |\n|---|---|---|---|---|",
        "| Scenario (brief §9) | Expected behaviour | Mechanism |\n|---|---|---|",
    )
    t, rows = re.subn(r" \[\[FILL R9\]\] \| \[\[FILL\]\] \|\n", "\n", t)
    if rows != 8:
        sys.exit(f"expected 8 fault-scenario rows, found {rows}")

    # 10. Bonus
    t = replace_once(t, " Hit-rate effect under load: [[FILL optional R7 with `--use-cache`]]",
                     " Hit-rate effect under load not measured")
    t = replace_once(t, "unit-tested; [[FILL optional R10: run with `--profile rabbitmq`]]",
                     "unit-tested; not run on the Docker stack for this submission")
    t = replace_once(t, "manifests validated in CI (kubeconform); [[FILL optional R10: kind/minikube run]]",
                     "manifests validated with kubeconform in the CI workflow; not deployed to a cluster")
    t = replace_once(t, "unit-tested; [[FILL optional R10: Tempo screenshot of one query]]",
                     "unit-tested")
    t = replace_once(t, "§6.6; [[FILL R11: link to a green workflow run]]",
                     "§6.6 (gate run locally); workflow in `.github/workflows/`")

    # 11. Limitations
    t = replace_once(
        t,
        "* [[FILL after the runs: any integration issue or unexpected result found during R2–R9]]",
        "* **End-to-end runs pending.** Ragas, load-test and fault-injection results were not\n"
        "  measured for this submission (status note at the top); the design claims in §8 and §9\n"
        "  are untested until they are.",
    )

    # 13. Demo
    t = replace_once(t, "Demo date and recording: [[FILL]].", "Demo date: [[FILL: demo date]].")

    # Appendix A
    t = replace_once(t, "| §3; [[FILL R2/R7]] |", "| §3; load runs pending (R2, R7) |")
    t = replace_once(t, "| §6; [[FILL R4/R5]] |", "| §6.3–6.4 measured; end-to-end runs pending (R4, R5) |")
    t = replace_once(t, "| §8; [[FILL R7/R8]] |", "| §8 method and tooling; runs pending (R7, R8) |")
    t = replace_once(t, "| §9; [[FILL R9]] |", "| §9 design and unit tests; run pending (R9) |")
    t = replace_once(t, "| this report; [[FILL R3]] |", "| this report; live URL at the demo |")

    left = set(re.findall(r"\[\[FILL[^\]]*\]\]", t))
    unexpected = left - ALLOWED_MARKERS
    if unexpected:
        sys.exit("unconverted markers: " + ", ".join(sorted(unexpected)))

    DST.write_text(t, encoding="utf-8", newline="\n")
    print(f"wrote {DST.relative_to(ROOT)}; author fields left: {len(left)}")


if __name__ == "__main__":
    main()
