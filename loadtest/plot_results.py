"""Comparative graphs from a load-test matrix run.

    python loadtest/plot_results.py loadtest/results/mock-llm

Produces throughput, average latency, P95 latency, error rate and CPU-by-service plots
(one line per replica count) next to summary.csv.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def line_plot(rows, metric, ylabel, title, out, scale=1.0):
    by_rep = defaultdict(list)
    for r in rows:
        v = _f(r[metric])
        if v is not None:
            by_rep[int(r["replicas"])].append((int(r["users"]), v * scale))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for rep in sorted(by_rep):
        pts = sorted(by_rep[rep])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", linewidth=2, label=f"{rep} replica(s)")
    ax.set_xlabel("concurrent users")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def cpu_plot(rows, out):
    peak = max(int(r["users"]) for r in rows)
    reps = sorted({int(r["replicas"]) for r in rows})
    services = ["embedding", "query-api", "retrieval", "generation", "qdrant-node1", "gateway"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.8 / max(1, len(reps))
    for i, rep in enumerate(reps):
        row = next((r for r in rows if int(r["replicas"]) == rep and int(r["users"]) == peak), None)
        if not row:
            continue
        cpu = json.loads(row["cpu_cores_by_service"] or "{}")
        ax.bar([j + i * width for j in range(len(services))], [cpu.get(s, 0) for s in services], width,
               label=f"{rep} replica(s)")
    ax.set_xticks([j + width * (len(reps) - 1) / 2 for j in range(len(services))], services, rotation=20)
    ax.set_ylabel("CPU cores (sum over replicas)")
    ax.set_title(f"CPU by service at {peak} users")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> int:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "loadtest/results/mock-llm")
    rows = load(folder / "summary.csv")
    label = folder.name
    line_plot(rows, "throughput_rps", "requests / s", f"Throughput ({label})", folder / "throughput.png")
    line_plot(rows, "avg_ms", "ms", f"Average latency ({label})", folder / "latency_avg.png")
    line_plot(rows, "p95_ms", "ms", f"P95 latency ({label})", folder / "latency_p95.png")
    line_plot(rows, "error_rate", "% failed", f"Error rate ({label})", folder / "error_rate.png", scale=100)
    cpu_plot(rows, folder / "cpu_by_service.png")
    print("plots written to", folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
