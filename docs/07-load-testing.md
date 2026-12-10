# 7. Load testing and scalability evaluation

The brief (§8) asks for a comparison of **1, 2 and 4 replicas** under **1, 10, 25, 50 and 100
concurrent users**. It requires throughput, average and P95 latency, error rate, CPU and
memory, bottlenecks and scaling gains, plus graphs from real measurements. It also requires
the external LLM rate limits to be documented, and simulated-LLM results to be reported
separately from real end-to-end results.

> **Status:** the workload, matrix runner and plotting scripts are complete. The matrix has
> **not been run yet**: the development machine has no Docker. No numbers are reported here
> until they are measured. Tables and graphs will be filled in from `loadtest/results/` after
> a run on a Docker host.

## 7.1 Tools and workload

* **Locust** (`loadtest/locustfile.py`, `FastHttpUser`).
* **Closed workload:** each simulated user asks a question, waits for the answer, thinks
  0.5–1.5 s and asks again. "N users" therefore means at most N requests in flight, which
  matches the brief's "concurrent users".
* **Question mix:** drawn from the evaluation set, 80 % answerable and 20 %
  unanswerable or irrelevant. The second group is cheaper (the retrieval gate abstains
  without calling the LLM), so a realistic mix matters for both capacity and cost.
* **Cache bypassed** (`use_cache=false`), so every request runs the full pipeline. A
  separate run with `--use-cache` measures the bonus cache.
* **Through the gateway**, so measurements include Nginx and load balancing, as a user
  would experience them.

## 7.2 The matrix runner

```bash
pip install -r evaluation/requirements.txt -e services/common

# 1) infrastructure capacity, simulated LLM (no cost, no provider limit):
python loadtest/run_matrix.py --label mock-llm --llm mock

# 2) real end-to-end, small levels only (provider limits, see §7.4):
python loadtest/run_matrix.py --label real-llm --llm real --users 1 2 4 --replicas 1 2 --duration 120s

python loadtest/plot_results.py loadtest/results/mock-llm   # graphs next to summary.csv
```

```mermaid
flowchart TD
    A["for replicas in 1, 2, 4"] --> B["docker compose up --scale query-api=r,<br/>embedding=r, retrieval=r, generation=r"]
    B --> C["wait until Prometheus sees r healthy targets per service<br/>and the gateway answers"]
    C --> D["warm-up 20 s at 5 users (JIT, connection pools, OS caches)"]
    D --> E["for users in 1, 10, 25, 50, 100"]
    E --> F["Locust headless 60 s"]
    F --> G["collect: Locust stats (client view)<br/>Prometheus: server P95, stage P95, CPU and memory per service (cAdvisor)<br/>docker stats sampler (independent check)"]
    G --> H["append row to summary.csv; pause 5 s to drain"]
    H --> E
```

`--llm mock` points the generation service at the `mock-llm` container. The mock speaks the
OpenAI chat-completions protocol, answers extractively from passage [1], and simulates
latency (mean 0.8 s ± 0.3 s by default, close to a fast hosted model). It can also enforce
an RPM limit (`MOCK_RPM`) to reproduce provider throttling on purpose.

**Recorded per (replicas, users):** requests, failures, error rate, throughput (req/s),
average, P50, P95, P99 and max latency (client side); server-side P95 and P95 per stage
(embedding, retrieval, generation); CPU cores and memory per service from cAdvisor; mean
CPU % per service from `docker stats`.

**Graphs** (`plot_results.py`): throughput vs users, P95 latency vs users, and error rate vs
users, average latency vs users, one line per replica count; plus CPU per service at peak load.

## 7.3 What to expect, and how to read the results

These are predictions to check against the measurements, not results.

* **With the mock LLM**, the per-request cost on our side is small: one query embedding
  (~10–40 ms CPU), one Qdrant search (a few ms), and orchestration. Generation waits ~0.8 s
  on the mock, but that wait is async I/O and uses no CPU. So:
  * at 1–10 users, latency ≈ the mock's latency plus ~50–100 ms, for any replica count;
  * throughput should grow roughly linearly with users until a resource saturates;
  * the first resource expected to saturate is **embedding CPU** (ONNX inference, 1 CPU per
    replica). That is where 2 and 4 replicas should show the biggest gain, until the host
    runs out of physical cores;
  * next is **query-api's `MAX_INFLIGHT`** (32 per replica): with 1 replica and 50–100
    users, requests queue at the semaphore and some get `503 overloaded`. With 2 or 4
    replicas the total slots double or quadruple.
* **Compose runs on one host**, so 4 replicas of everything share the same cores. Gains flatten
  once the sum of CPU limits exceeds the cores. Showing exactly where that happens is the
  point of the CPU-per-service graph.
* **Bottleneck reading guide:**

| Symptom in the results | Likely bottleneck | Fix |
|---|---|---|
| embedding stage P95 rising, embedding CPU at its limit, CPU throttling | embedding replicas | more `embedding` replicas or `ONNX_THREADS` tuning |
| 503 `overloaded` at high users, low CPU everywhere | query-api concurrency limit | more `query-api` replicas or a higher `MAX_INFLIGHT` |
| generation stage P95 ≫ mock latency | event-loop or connection-pool limits in generation | check the `httpx` pool size; more generation replicas |
| retrieval stage rising, Qdrant CPU high | Qdrant | more replicas of the shards or nodes; lower `hnsw_ef` |
| 429 from the gateway | the per-client rate limit (load generator on one IP) | expected at 200 r/s; raise it for the test |

## 7.4 External LLM rate limits (real end-to-end runs)

With a real provider, throughput is set by **its** limit, not by our replica count. Limits
apply per API key or organisation, so adding generation replicas does not raise them.

**Groq, the default provider.** These are the base limits Groq publishes for its
**Developer plan** on `console.groq.com/docs/rate-limits`, read on 2026-12-09. The page does
not list free-tier numbers and says an organisation's actual limits are on its account
Limits page, which may differ:

| Model | RPM | RPD | TPM | TPD |
|---|---|---|---|---|
| `openai/gpt-oss-20b` (default) | 30 | 1K | 8K | 200K |
| `openai/gpt-oss-120b` | 30 | 1K | 8K | 200K |

Two consequences for this project:

1. **The model had to change.** Groq's deprecations page lists `llama-3.1-8b-instant` (the
   original default) as shut down for free and developer tiers on 2026-08-16, with
   `openai/gpt-oss-20b` as the recommended replacement. The default is now `gpt-oss-20b`
   with `reasoning_effort=low`.
2. **The token limit dominates.** With the default configuration (512-token chunks, top-k 5,
   hybrid) the 5 retrieved passages average **2,069 tokens** (2,007 in dense mode; measured over the 55 answerable
   evaluation questions, counted with the embedding model's tokenizer; the LLM's tokenizer
   differs by a few percent). With the system prompt, passage headers and the answer, a
   query costs roughly 2.5–3K tokens. At **8K TPM**, that is only about
   **3 real queries per minute**, and at **1K RPD**, 1,000 queries per day. A 60 s test at
   10 users would be throttled almost at once. That is why:
   * the infrastructure matrix uses the **mock LLM** (allowed by the brief and reported
     separately);
   * the real-LLM run uses 1, 2 and 4 users with longer durations. It is expected to show
     `429`s turning into retries, then `503`s once retries are exhausted, with flat
     throughput across replica counts. Those results document the external limit; they do
     not measure our system;
   * the system records the **measured** remaining quota from Groq's
     `x-ratelimit-remaining-requests` (the daily request quota) and
     `x-ratelimit-remaining-tokens` (tokens per minute) headers as
     `rag_llm_ratelimit_remaining`, shown on the Overview dashboard. The real-run report
     uses the observed values rather than the documentation;
   * the retrieval gate matters for capacity: about 20 % of the mix abstains without using
     any quota.

**How the system reacts to the limit** (from [08-reliability.md](08-reliability.md)): on 429
the client waits `Retry-After` (capped at 10 s), retries at most twice within a 45 s
deadline, then returns `503` with the relevant passages. Persistent failure opens the circuit
breaker so users are not kept waiting.

**Ways to raise real capacity,** discussed in the technical report:

* fewer prompt tokens: smaller chunks or lower top-k, with the quality trade-off measured
  in [06-evaluation.md](06-evaluation.md);
* response caching (bonus B1): repeated questions cost nothing;
* a paid tier, or a provider with higher limits. The client works with any
  OpenAI-compatible endpoint, configured through environment variables.

## 7.5 Results

*To be filled from `loadtest/results/mock-llm/summary.csv` and `loadtest/results/real-llm/summary.csv`
after the matrix runs on a Docker host. Every number in this section must come from those
files.*
