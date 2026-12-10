"""Locust workload for the RAG query API.

Closed workload: each simulated user sends a question, waits for the answer, thinks for
0.5-1.5 s and asks again — so "N concurrent users" means at most N requests in flight.

Questions are drawn from the evaluation set (80% answerable, 20% unanswerable/irrelevant,
roughly a realistic mix). The cache is bypassed so every request exercises the whole
pipeline; set ``LOCUST_USE_CACHE=1`` to measure the cache (bonus B1).

    locust -f loadtest/locustfile.py --host http://localhost:8080 --headless -u 25 -r 5 -t 60s
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from locust import FastHttpUser, between, events, task

DATASET = Path(__file__).resolve().parent.parent / "evaluation" / "dataset" / "eval_questions.jsonl"
USE_CACHE = os.environ.get("LOCUST_USE_CACHE", "0") == "1"


def _load_questions() -> tuple[list[str], list[str]]:
    answerable, other = [], []
    if DATASET.exists():
        for line in DATASET.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            (other if row["category"] in ("unanswerable", "irrelevant") else answerable).append(row["question"])
    if not answerable:
        answerable = ["What risks are covered under the motor insurance policy?",
                      "What are the major exclusions under the home insurance policy?"]
        other = ["What is the price of Bitcoin today?"]
    return answerable, other


ANSWERABLE, OTHER = _load_questions()


class RagUser(FastHttpUser):
    wait_time = between(0.5, 1.5)
    connection_timeout = 5.0
    network_timeout = 120.0

    @task
    def ask(self) -> None:
        q = random.choice(OTHER) if (OTHER and random.random() < 0.2) else random.choice(ANSWERABLE)
        with self.client.post("/v1/query", json={"question": q, "use_cache": USE_CACHE}, name="/v1/query",
                              catch_response=True) as resp:
            if resp.status_code == 200:
                body = resp.json()
                # Server-side latency is also exported to Prometheus; keep the client view honest.
                resp.success()
                if body.get("abstained"):
                    events.request.fire(request_type="META", name="abstained", response_time=0,
                                        response_length=0, exception=None, context={})
            elif resp.status_code in (429, 503):
                resp.failure(f"backpressure/unavailable {resp.status_code}")
            else:
                resp.failure(f"HTTP {resp.status_code}")
