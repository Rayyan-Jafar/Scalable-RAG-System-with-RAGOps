"""Block until the ingestion pipeline has finished indexing the corpus (used by CI and scripts).

Done = the queue is empty, no job is queued/processing/retrying, and every corpus file in
data/manifest.json is in the collection. Exit 0 when done, 1 on timeout.

    python evaluation/wait_for_index.py --api http://localhost:8080 --timeout 1800
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
ACTIVE = {"queued", "processing", "retrying"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8080")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--interval", type=float, default=10)
    args = ap.parse_args()

    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    expected = {Path(d["path"]).name for d in manifest.get("files", manifest.get("documents", []))}
    deadline = time.monotonic() + args.timeout
    last = None
    while time.monotonic() < deadline:
        try:
            stats = httpx.get(f"{args.api}/ingest/stats", timeout=10).json()
            jobs = httpx.get(f"{args.api}/ingest/jobs", params={"limit": 200}, timeout=10).json()
            jobs = jobs.get("jobs", jobs) if isinstance(jobs, dict) else jobs
            active = sum(1 for j in jobs if j.get("status") in ACTIVE)
            indexed = set((stats.get("documents") or {}).keys())
            missing = sorted(expected - indexed)
            state = (stats.get("queue_depth"), active, stats.get("points"), len(missing))
            if state != last:
                print(f"queue={state[0]} active_jobs={active} points={state[2]} missing={missing}", flush=True)
                last = state
            if not stats.get("queue_depth") and not active and not missing and stats.get("points"):
                failed = [j for j in jobs if j.get("status") == "failed"]
                for j in failed:
                    print(f"note: job failed: {j.get('source')} ({j.get('reason')})")
                print("index ready")
                return 0
        except (httpx.HTTPError, ValueError) as exc:
            print(f"waiting for the API: {type(exc).__name__}", flush=True)
        time.sleep(args.interval)
    print("timed out waiting for the index", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
