"""Reliability & fault-tolerance tests (brief §9) against the running Compose stack.

    python reliability/run_fault_tests.py                 # all scenarios
    python reliability/run_fault_tests.py --only llm_unavailable duplicate_document

Each scenario injects a failure, measures what the system does, restores the system, and
records PASS/FAIL against the expected behaviour. Results are written to
reliability/results/<timestamp>.json and .md.

The LLM-unavailable scenario uses the mock LLM's fault injection, so it switches the
generation service to the mock for its duration and back afterwards.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "results"
GW = os.environ.get("GATEWAY_URL", "http://localhost:8080")
MOCK = os.environ.get("MOCK_LLM_URL", "http://localhost:8090")
QDRANT = os.environ.get("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "insurance_policies")

ANSWERABLE = [
    "What risks are covered under the motor insurance policy?",
    "What are the major exclusions under the home insurance policy?",
    "Does home insurance cover theft? What conditions apply?",
    "What is covered under the personal accident policy?",
]


def compose(*args: str, env: dict | None = None, check: bool = True) -> str:
    cmd = ["docker", "compose", *args]
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})}, text=True, capture_output=True)
    if check and r.returncode != 0:
        raise RuntimeError(r.stderr)
    return r.stdout.strip()


def docker(*args: str) -> str:
    r = subprocess.run(["docker", *args], text=True, capture_output=True)
    return r.stdout.strip()


async def query(client: httpx.AsyncClient, q: str, timeout: float = 90) -> dict:
    t = time.perf_counter()
    try:
        r = await client.post(f"{GW}/v1/query", json={"question": q, "use_cache": False}, timeout=timeout)
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        return {"status": r.status_code, "ms": round((time.perf_counter() - t) * 1000), "body": body}
    except httpx.HTTPError as exc:
        return {"status": 0, "ms": round((time.perf_counter() - t) * 1000), "error": type(exc).__name__}


async def burst(n: int, concurrency: int = 5) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient() as client:
        async def one(i):
            async with sem:
                return await query(client, ANSWERABLE[i % len(ANSWERABLE)])
        return await asyncio.gather(*(one(i) for i in range(n)))


def summarize(results: list[dict]) -> dict:
    codes: dict[str, int] = {}
    for r in results:
        codes[str(r["status"])] = codes.get(str(r["status"]), 0) + 1
    ms = sorted(r["ms"] for r in results)
    return {"n": len(results), "status_codes": codes,
            "success_rate": round(sum(1 for r in results if r["status"] == 200) / len(results), 3),
            "p50_ms": ms[len(ms) // 2], "max_ms": ms[-1]}


def points_count() -> int:
    r = httpx.get(f"{QDRANT}/collections/{COLLECTION}", timeout=10)
    return r.json()["result"]["points_count"]


async def wait_job(job_id: str, timeout_s: int = 300) -> dict:
    async with httpx.AsyncClient() as c:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            r = await c.get(f"{GW}/ingest/jobs/{job_id}")
            if r.status_code == 200 and r.json().get("status") in ("indexed", "duplicate", "failed"):
                return r.json()
            await asyncio.sleep(2)
    return {"status": "timeout"}


async def upload(path: Path, name: str | None = None) -> httpx.Response:
    async with httpx.AsyncClient(timeout=120) as c:
        with path.open("rb") as fh:
            return await c.post(f"{GW}/ingest/upload", files={"file": (name or path.name, fh, "application/pdf")})


# ───────────────────────────── scenarios ─────────────────────────────
async def embedding_replica_fails() -> dict:
    compose("up", "-d", "--no-build", "--scale", "embedding=2")
    await asyncio.sleep(10)
    ids = compose("ps", "-q", "embedding").split()
    before = summarize(await burst(10))
    victim = ids[0]
    docker("kill", victim)
    during = summarize(await burst(30))
    compose("up", "-d", "--no-build", "--scale", "embedding=2")
    passed = during["success_rate"] >= 0.95
    return {"expected": "Requests are routed to the surviving replica", "killed": victim[:12],
            "before": before, "during": during, "passed": passed}


async def qdrant_node_fails(node: str = "qdrant-node2") -> dict:
    before = summarize(await burst(10))
    compose("stop", node)
    await asyncio.sleep(3)
    during = summarize(await burst(30))
    cluster = {}
    try:
        cluster = httpx.get(f"{QDRANT}/collections/{COLLECTION}/cluster", timeout=10).json()["result"]
        cluster = {"local_shards": len(cluster.get("local_shards", [])),
                   "remote_shards_states": [s.get("state") for s in cluster.get("remote_shards", [])]}
    except Exception as exc:
        cluster = {"error": str(exc)}
    compose("start", node)
    return {"expected": "Retrieval continues from replica shards (replication_factor=2)", "stopped": node,
            "before": before, "during": during, "cluster_view_during_failure": cluster,
            "passed": during["success_rate"] >= 0.95}


async def llm_unavailable() -> dict:
    mock_env = {"LLM_PROVIDER": "mock", "LLM_BASE_URL": "http://mock-llm:8000/v1", "LLM_MODEL": "mock-llm",
                "LLM_REASONING_EFFORT": ""}
    compose("up", "-d", "--no-build", "generation", env=mock_env)
    await asyncio.sleep(10)
    try:
        httpx.post(f"{MOCK}/admin/fault", json={"mode": "error", "rate": 1.0}, timeout=5)
        async with httpx.AsyncClient() as c:
            first = await query(c, ANSWERABLE[0])
            rest = [await query(c, ANSWERABLE[i % 4]) for i in range(8)]
        httpx.post(f"{MOCK}/admin/fault", json={"mode": "none"}, timeout=5)
        await asyncio.sleep(25)  # circuit breaker cooldown
        async with httpx.AsyncClient() as c:
            recovered = await query(c, ANSWERABLE[0])
    finally:
        httpx.post(f"{MOCK}/admin/fault", json={"mode": "none"}, timeout=5)
        compose("up", "-d", "--no-build", "generation")
    body = first.get("body", {})
    passed = (first["status"] == 503 and body.get("error") == "generation_unavailable" and bool(body.get("sources"))
              and first["ms"] < 60000 and recovered["status"] == 200)
    return {"expected": "Bounded retries, then a graceful 503 with sources; fast-fail while circuit open; recovery",
            "first_failure": {"status": first["status"], "ms": first["ms"], "error": body.get("error"),
                              "sources_returned": len(body.get("sources", []))},
            "subsequent_failures_ms": [r["ms"] for r in rest], "after_recovery_status": recovered["status"],
            "passed": passed}


async def invalid_document() -> dict:
    with tempfile.TemporaryDirectory() as d:
        bad_pdf = Path(d) / "corrupt-policy.pdf"
        bad_pdf.write_bytes(b"%PDF-1.4\n" + os.urandom(4096))
        not_pdf = Path(d) / "malware.exe"
        not_pdf.write_bytes(b"MZ" + os.urandom(1024))
        r1 = await upload(bad_pdf)
        job = await wait_job(r1.json()["job_id"]) if r1.status_code == 202 else {}
        async with httpx.AsyncClient() as c:
            with not_pdf.open("rb") as fh:
                r2 = await c.post(f"{GW}/ingest/upload", files={"file": ("malware.exe", fh)})
            stats = (await c.get(f"{GW}/ingest/stats")).json()
    workers_up = "Up" in compose("ps", "ingestion-worker")
    passed = job.get("status") == "failed" and r2.status_code == 415 and workers_up
    return {"expected": "Failure logged and recorded; workers keep running", "corrupt_pdf_job": job,
            "unsupported_type_http": r2.status_code, "workers_running": workers_up,
            "queue": {k: stats.get(k) for k in ("queue_depth", "dead_letters")}, "passed": passed}


async def duplicate_document() -> dict:
    src = ROOT / "data" / "raw" / "Motor-Insurance-Policy-Wording.pdf"
    before = points_count()
    r = await upload(src, "motor-policy-renamed-copy.pdf")
    job = await wait_job(r.json()["job_id"])
    after = points_count()
    return {"expected": "Duplicate detected by content hash; no new vectors", "job": job,
            "points_before": before, "points_after": after,
            "passed": job.get("status") == "duplicate" and before == after}


async def high_concurrent_load(n: int = 300) -> dict:
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=n)) as c:
        results = await asyncio.gather(*(query(c, ANSWERABLE[i % 4], timeout=120) for i in range(n)))
    s = summarize(results)
    other = {k: v for k, v in s["status_codes"].items() if k not in ("200", "503", "429")}
    healthy = httpx.get(f"{GW}/health", timeout=5).status_code == 200
    return {"expected": "Load balanced; excess load shed with 503/429 + Retry-After instead of timeouts/crashes",
            "concurrent_requests": n, **s, "unexpected_statuses": other, "gateway_healthy_after": healthy,
            "passed": not other and healthy}


async def context_unavailable() -> dict:
    qs = ["What is the price of Bitcoin today?", "Does travel insurance cover damage to a spacecraft?",
          "Who won the FIFA World Cup in 2018?", "What is the premium for a 2024 Toyota Corolla in Lahore?"]
    async with httpx.AsyncClient() as c:
        res = [await query(c, q) for q in qs]
    rows = [{"q": q, "status": r["status"], "abstained": r.get("body", {}).get("abstained"),
             "reason": r.get("body", {}).get("abstain_reason"), "ms": r["ms"]} for q, r in zip(qs, res)]
    return {"expected": "Abstain instead of generating unsupported answers", "results": rows,
            "passed": all(r["abstained"] for r in rows)}


async def online_during_ingestion() -> dict:
    # The corpus is already indexed, so re-uploading it would only produce duplicates. Upload
    # copies whose bytes differ (a PDF comment after %%EOF changes the SHA-256; PDFium ignores
    # it) under new names: real parse + embed + upsert work. They are deleted afterwards so the
    # evaluation index stays clean.
    tag = time.strftime("%H%M%S")
    stop = asyncio.Event()
    results: list[dict] = []
    tmp = tempfile.TemporaryDirectory()
    supp = []
    for src in sorted((ROOT / "data" / "raw").glob("*.pdf")):
        if src.stat().st_size and src.name.startswith(("Domestic", "Policy-Wording")):  # text-layer docs
            copy = Path(tmp.name) / f"faulttest-{tag}-{src.name}"
            copy.write_bytes(src.read_bytes() + f"\n% fault-test copy {tag}\n".encode())
            supp.append(copy)

    async def query_loop():
        async with httpx.AsyncClient() as c:
            i = 0
            while not stop.is_set():
                results.append(await query(c, ANSWERABLE[i % 4]))
                i += 1

    baseline = summarize(await burst(10, concurrency=2))
    task = asyncio.create_task(query_loop())
    jobs = [(await upload(p)).json().get("job_id") for p in supp]
    states = [await wait_job(j) for j in jobs if j]
    stop.set()
    await task
    during = summarize(results) if results else {}
    cleanup = {}
    async with httpx.AsyncClient(timeout=60) as c:
        for p in supp:
            doc_id = "".join(ch if ch.isalnum() else "-" for ch in p.stem.lower())
            doc_id = "-".join(part for part in doc_id.split("-") if part)  # same rule as doc_id_from_name
            r = await c.delete(f"{GW}/ingest/documents/{doc_id}")
            cleanup[doc_id] = r.json().get("deleted") if r.status_code in (200, 404) else r.status_code
    tmp.cleanup()
    indexed = [s for s in states if s.get("status") == "indexed"]
    return {"expected": "Queries keep succeeding while new documents are indexed", "baseline": baseline,
            "during_ingestion": during, "ingested": [{"source": s.get("source"), "status": s.get("status"),
                                                      "chunks": s.get("chunks")} for s in states],
            "cleanup_deleted_points": cleanup,
            "passed": bool(during) and during["success_rate"] >= 0.98 and len(indexed) == len(supp)}


SCENARIOS = {
    "embedding_replica_fails": embedding_replica_fails,
    "qdrant_node_fails": qdrant_node_fails,
    "llm_unavailable": llm_unavailable,
    "invalid_document": invalid_document,
    "duplicate_document": duplicate_document,
    "high_concurrent_load": high_concurrent_load,
    "context_unavailable": context_unavailable,
    "online_during_ingestion": online_during_ingestion,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(SCENARIOS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in args.only or SCENARIOS:
        print(f"\n=== {name} ===", flush=True)
        try:
            report[name] = asyncio.run(SCENARIOS[name]())
        except Exception as exc:
            report[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(report[name], indent=2), flush=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (OUT / f"{stamp}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = ["| Scenario | Expected | Result |", "|---|---|---|"]
    for name, r in report.items():
        md.append(f"| {name} | {r.get('expected', '')} | {'PASS' if r.get('passed') else 'FAIL'} |")
    (OUT / f"{stamp}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    return 0 if all(r.get("passed") for r in report.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
