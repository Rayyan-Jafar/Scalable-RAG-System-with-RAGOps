"""Scalability matrix: {1, 2, 4} replicas x {1, 10, 25, 50, 100} concurrent users.

For every replica count the stateless online services are scaled with Docker Compose,
the script waits until Prometheus sees every replica, warms up, then runs Locust headless
for each user level while sampling:

* client-side metrics from Locust (throughput, avg/P95 latency, error rate),
* server-side P95 and stage latencies from Prometheus,
* CPU and memory per service from cAdvisor (via Prometheus) and `docker stats`.

Results go to loadtest/results/<label>/summary.csv (+ raw Locust CSVs); plot them with
loadtest/plot_results.py. Run once with the mock LLM (infrastructure capacity) and, if your
provider's rate limit allows, once with the real LLM — they are reported separately.

    # infrastructure test (mock LLM, no cost):
    python loadtest/run_matrix.py --label mock-llm --llm mock
    # real end-to-end (small user levels: provider rate limits apply):
    python loadtest/run_matrix.py --label real-llm --llm real --users 1 5 10 --replicas 1 2
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / "results"
ONLINE_SERVICES = ["query-api", "embedding", "retrieval", "generation"]


def sh(cmd: list[str], env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})}, check=check, text=True,
                          capture_output=True)


def prom(query: str, prom_url: str) -> float | None:
    url = f"{prom_url}/api/v1/query?" + urllib.parse.urlencode({"query": query})
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            data = json.load(r)["data"]["result"]
        return float(data[0]["value"][1]) if data else None
    except Exception:
        return None


def prom_vector(query: str, prom_url: str) -> dict[str, float]:
    url = f"{prom_url}/api/v1/query?" + urllib.parse.urlencode({"query": query})
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            data = json.load(r)["data"]["result"]
        return {"/".join(f"{v}" for v in row["metric"].values()) or "value": float(row["value"][1]) for row in data}
    except Exception:
        return {}


def scale(replicas: int, services: list[str], llm_env: dict) -> None:
    args = ["docker", "compose", "up", "-d", "--no-build"]
    for s in services:
        args += ["--scale", f"{s}={replicas}"]
    sh(args, env=llm_env)


def wait_ready(replicas: int, services: list[str], prom_url: str, gateway: str, timeout_s: int = 240) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        ups = {s: prom(f'sum(up{{job="{s}"}})', prom_url) or 0 for s in services}
        try:
            urllib.request.urlopen(f"{gateway}/health", timeout=3)
            gw = True
        except Exception:
            gw = False
        if gw and all(int(v) >= replicas for v in ups.values()):
            print(f"ready: {ups}", flush=True)
            return
        print(f"waiting for replicas: {ups} gateway={gw}", flush=True)
        time.sleep(5)
    raise RuntimeError("services did not become ready in time")


class DockerStatsSampler(threading.Thread):
    """Samples `docker stats` every few seconds during a run (independent of Prometheus)."""

    def __init__(self, interval: float = 5.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list[dict] = []
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{json .}}"], text=True,
                                     capture_output=True, timeout=30).stdout
                ts = time.time()
                for line in out.splitlines():
                    row = json.loads(line)
                    if row.get("Name", "").startswith("ragops-"):
                        self.samples.append({"ts": ts, "name": row["Name"], "cpu": row["CPUPerc"].rstrip("%"),
                                             "mem": row["MemUsage"].split("/")[0].strip()})
            except Exception:
                pass
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()

    def per_service(self) -> dict[str, float]:
        """Average CPU% per service, summed over its replicas (100% = one core)."""
        per_tick: dict[tuple[float, str], float] = {}
        for s in self.samples:
            svc = s["name"].removeprefix("ragops-").rsplit("-", 1)[0]  # ragops-embedding-3 -> embedding
            try:
                per_tick[(s["ts"], svc)] = per_tick.get((s["ts"], svc), 0.0) + float(s["cpu"])
            except ValueError:
                continue
        by_svc: dict[str, list[float]] = {}
        for (_, svc), cpu in per_tick.items():
            by_svc.setdefault(svc, []).append(cpu)
        return {svc: round(sum(v) / len(v), 1) for svc, v in sorted(by_svc.items())}


def run_locust(users: int, duration: str, host: str, csv_prefix: Path, use_cache: bool) -> dict:
    spawn = max(1, min(users, 10))
    cmd = [sys.executable, "-m", "locust", "-f", str(ROOT / "loadtest" / "locustfile.py"), "--headless",
           "-u", str(users), "-r", str(spawn), "-t", duration, "--host", host, "--csv", str(csv_prefix),
           "--only-summary", "--stop-timeout", "30"]
    subprocess.run(cmd, cwd=ROOT, env={**os.environ, "LOCUST_USE_CACHE": "1" if use_cache else "0"}, check=False)
    stats_file = Path(f"{csv_prefix}_stats.csv")
    with stats_file.open(encoding="utf-8") as fh:
        rows = {r["Name"]: r for r in csv.DictReader(fh)}
    r = rows.get("/v1/query") or rows.get("Aggregated")
    reqs, fails = int(r["Request Count"]), int(r["Failure Count"])
    return {
        "requests": reqs, "failures": fails, "error_rate": round(fails / reqs, 4) if reqs else None,
        "throughput_rps": round(float(r["Requests/s"]), 3), "avg_ms": round(float(r["Average Response Time"]), 1),
        "p50_ms": float(r["50%"]), "p95_ms": float(r["95%"]), "p99_ms": float(r["99%"]),
        "max_ms": round(float(r["Max Response Time"]), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--llm", choices=["mock", "real"], default="mock")
    ap.add_argument("--replicas", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--users", type=int, nargs="+", default=[1, 10, 25, 50, 100])
    ap.add_argument("--duration", default="60s")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--services", nargs="+", default=ONLINE_SERVICES)
    ap.add_argument("--gateway", default="http://localhost:8080")
    ap.add_argument("--prometheus", default="http://localhost:9090")
    ap.add_argument("--use-cache", action="store_true")
    args = ap.parse_args()

    llm_env = {} if args.llm == "real" else {"LLM_PROVIDER": "mock", "LLM_BASE_URL": "http://mock-llm:8000/v1",
                                              "LLM_MODEL": "mock-llm", "LLM_REASONING_EFFORT": ""}
    out = RESULTS / args.label
    (out / "raw").mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.csv"
    fields = ["llm", "replicas", "users", "requests", "failures", "error_rate", "throughput_rps", "avg_ms", "p50_ms",
              "p95_ms", "p99_ms", "max_ms", "server_p95_s", "embed_p95_s", "retrieval_p95_s", "generation_p95_s",
              "cpu_cores_by_service", "mem_mb_by_service", "docker_stats"]
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=fields).writeheader()

    for replicas in args.replicas:
        scale(replicas, args.services, llm_env)
        wait_ready(replicas, args.services, args.prometheus, args.gateway)
        print(f"warm-up {args.warmup}s", flush=True)
        run_locust(min(5, max(args.users)), f"{args.warmup}s", args.gateway, out / "raw" / f"warmup_r{replicas}",
                   args.use_cache)
        for users in args.users:
            sampler = DockerStatsSampler()
            sampler.start()
            res = run_locust(users, args.duration, args.gateway, out / "raw" / f"r{replicas}_u{users}", args.use_cache)
            sampler.stop()
            win = args.duration if args.duration.endswith("s") else "60s"
            cpu = prom_vector('sum by (container_label_com_docker_compose_service) '
                              f'(rate(container_cpu_usage_seconds_total{{container_label_com_docker_compose_project="ragops"}}[{win}]))',
                              args.prometheus)
            mem = prom_vector('sum by (container_label_com_docker_compose_service) '
                              '(container_memory_working_set_bytes{container_label_com_docker_compose_project="ragops"})',
                              args.prometheus)

            def q(expr):
                v = prom(expr, args.prometheus)
                return round(v, 4) if v is not None else None

            row = {
                "llm": args.llm, "replicas": replicas, "users": users, **res,
                "server_p95_s": q(f'histogram_quantile(0.95, sum by (le) (rate(rag_query_duration_seconds_bucket[{win}])))'),
                "embed_p95_s": q(f'histogram_quantile(0.95, sum by (le) (rate(rag_stage_duration_seconds_bucket{{stage="embedding"}}[{win}])))'),
                "retrieval_p95_s": q(f'histogram_quantile(0.95, sum by (le) (rate(rag_stage_duration_seconds_bucket{{stage="retrieval"}}[{win}])))'),
                "generation_p95_s": q(f'histogram_quantile(0.95, sum by (le) (rate(rag_stage_duration_seconds_bucket{{stage="generation"}}[{win}])))'),
                "cpu_cores_by_service": json.dumps({k: round(v, 3) for k, v in cpu.items()}),
                "mem_mb_by_service": json.dumps({k: round(v / 2**20, 1) for k, v in mem.items()}),
                "docker_stats": json.dumps(sampler.per_service()),
            }
            print(json.dumps(row), flush=True)
            with summary_path.open("a", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=fields).writerow(row)
            time.sleep(5)  # let queues drain between levels
    print(f"done: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
