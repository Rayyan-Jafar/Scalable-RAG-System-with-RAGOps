# 8. Reliability and fault tolerance

The brief's §9 lists seven failure scenarios with an expected behaviour each. For every one,
this document describes the mechanism that produces that behaviour, the automated test that
injects the failure, and the pass criterion.

```bash
docker compose up --build -d                       # system up and indexed
python reliability/run_fault_tests.py              # all scenarios
python reliability/run_fault_tests.py --only qdrant_node_fails llm_unavailable
```

Each scenario injects a failure, measures the system from the outside (through the gateway,
like a client would), restores the system, and records the result. Output goes to
`reliability/results/<timestamp>.json` (measurements) and `.md` (pass/fail table).

> **Status:** the test runner is complete. It was not executed on the development machine
> because Docker is not available there. Results will be added to
> [technical-report.md](technical-report.md) after a run on a Docker host. The unit-level
> mechanisms (retries, circuit breaker, typed parse errors, dedup, chunking) are covered by
> `pytest` and pass.

## 8.1 Scenario overview

| # | Brief scenario | Expected (brief) | Mechanism | Test | Pass criterion |
|---|---|---|---|---|---|
| 1 | Embedding replica fails | route to available replicas | client-side LB: DNS re-resolve, eject on connection error, retry next replica | `embedding_replica_fails` | ≥ 95 % of 30 queries succeed after `docker kill` of one of 2 replicas |
| 2 | Qdrant node fails | continue retrieval where replication permits | 3 shards × RF 2; `QdrantPool` node failover | `qdrant_node_fails` | ≥ 95 % of 30 queries succeed with `qdrant-node2` stopped |
| 3 | LLM API unavailable | bounded retries, graceful error | ≤ 2 retries within a 45 s deadline; circuit breaker; 503 with sources | `llm_unavailable` | first failure is a `503 generation_unavailable` **with passages**, in < 60 s; later failures are fast; recovery to 200 |
| 4 | Invalid document uploaded | log failure, ingestion keeps running | upload validation (415/413), typed `DocumentParseError`, no retry for permanent errors | `invalid_document` | corrupt PDF job ends `failed` with a reason; `.exe` gets 415; workers still up |
| 5 | Duplicate document uploaded | no duplicate indexing | SHA-256 `doc_hash` + `chunk_total` completeness check; deterministic point ids | `duplicate_document` | renamed copy ends `duplicate`; Qdrant point count unchanged |
| 6 | High concurrent load | load balancing or backpressure | gateway `least_conn` + rate limit; admission control (`MAX_INFLIGHT`) | `high_concurrent_load` | 300 simultaneous queries return only 200/429/503, no other errors; gateway healthy afterwards |
| 7 | Relevant context unavailable | abstain | retrieval-score gate + `INSUFFICIENT_CONTEXT` sentinel | `context_unavailable` | all 4 out-of-scope questions abstain |
| + | (extra) Queries during indexing | no interruption | incremental upserts, separate worker containers | `online_during_ingestion` | ≥ 98 % query success while 2 new documents are indexed |

## 8.2 Embedding replica fails

```mermaid
sequenceDiagram
    participant Q as query-api (ServiceClient)
    participant E1 as embedding-1
    participant E2 as embedding-2 (killed)
    Q->>E2: POST /embed
    E2--xQ: connection refused
    Q->>Q: eject embedding-2 for 10 s, count rag_upstream_ejections_total
    Q->>E1: retry on next replica (backoff 50-150 ms)
    E1-->>Q: vector
    Note over Q: DNS refresh (5 s) drops the dead IP once Docker removes it
```

* Connection errors and 502/503/504 are retried on a *different* replica (round-robin skips
  ejected ones). Read timeouts on embedding are retried too, because embedding is idempotent
  and cheap.
* Nginx does the same at the edge for query-api replicas (`max_fails=2 fail_timeout=10s`,
  `proxy_next_upstream error`).
* What a client sees: at most one slower request (one retry). No error.
* Signals: `ServiceDown` alert, a lower "Healthy replicas" count, a spike in
  `rag_upstream_ejections_total`.

## 8.3 Qdrant node fails

* With `replication_factor=2`, every shard has a copy on another node. When `qdrant-node2`
  stops, Qdrant marks its replicas dead and serves reads from the remaining copies.
* The retrieval service's `QdrantPool` holds a client per node. Requests go to node 1 by
  default; on `ResponseHandlingException` (connection) or 5xx it tries the next node. That
  covers the case where the stopped node is the one being talked to.
* Writes keep working (`write_consistency_factor=1`). When the node comes back, Qdrant syncs
  its shards before marking them active.
* **Where it stops:** losing two of three nodes leaves some shards with no live copy, so
  searches over those shards fail; RF=2 tolerates exactly one node down. The Raft
  consensus also needs a majority (2 of 3) for metadata changes such as creating
  collections. The test records `cluster_view_during_failure` (shard states from the cluster
  API) to show which replicas went dead.

## 8.4 LLM API unavailable

```mermaid
stateDiagram-v2
    [*] --> Closed
    Closed --> Closed: success / failure count < 5
    Closed --> Open: 5 consecutive failures
    Open --> HalfOpen: after 20 s
    HalfOpen --> Closed: trial request succeeds
    HalfOpen --> Open: trial request fails
    note right of Open: requests fail immediately (reason=circuit_open)\nquery-api returns 503 + passages at once
```

* **Retries:** at most 2 per call, only for retryable failures (429, 408, 409, 425, 5xx,
  529, timeouts, connection errors), with exponential backoff and jitter, honouring
  `Retry-After` up to 10 s. They stop at a 45 s total deadline. Authentication or bad-request
  errors are not retried, because retrying cannot fix them.
* **Circuit breaker:** after 5 consecutive failures, calls fail fast for 20 s. Without it,
  every user would wait the full retry budget while the provider is down, and the retries
  would add load to a provider that is already struggling.
* **Graceful degradation:** query-api answers `503` with `error="generation_unavailable"`,
  `Retry-After: 5` and the **most relevant policy passages** (doc, page, section, score). A
  user still gets the source to read even when no generated answer is possible.
* The test uses the mock LLM's fault injection (`POST /admin/fault {"mode":"error"}`): no
  real provider has to fail and nothing is spent. Modes `timeout` and `rate_limit` (with a
  `rate` between 0 and 1 for partial failure) exist for manual experiments.

## 8.5 Invalid document

Validation happens in layers, so a bad file is rejected as early (and cheaply) as possible:

| Where | Check | Result |
|---|---|---|
| upload API | extension in `{.pdf, .txt, .md}` | `415` immediately, nothing stored |
| upload API | size ≤ `MAX_UPLOAD_MB` (streamed, aborted when exceeded) | `413`, partial file deleted |
| worker / parser | `%PDF-` magic bytes, PDFium can open it, not encrypted, has pages, has text (after OCR) | job `failed` with reason `corrupt_pdf` / `encrypted_pdf` / `empty_pdf` / `no_text` |

* Parse errors are **permanent**. The job is marked failed at once and is not retried.
  Transient errors (embedding or Qdrant unreachable) are retried up to 3 times with backoff,
  then moved to the dead-letter list.
* Every failure increments `rag_ingestion_failures_total{reason}`, logs `ingest_failed` with
  the source and reason, and triggers the `IngestionFailures` alert.
* Each job runs inside its own `try` in the worker loop, so one bad file cannot stop the loop.
  The worker acknowledges the message and takes the next job.
* A real-world example is in the repository: a truncated download
  (`tests/fixtures/truncated.pdf`, valid header, no trailer) is rejected as `corrupt_pdf`
  by a unit test.

## 8.6 Duplicate document

* `doc_hash` = SHA-256 of the file bytes, so a renamed copy is still a duplicate. Before
  parsing, the worker counts points with that `doc_hash`. If the count equals the stored
  `chunk_total`, the job ends `duplicate` without OCR, embedding or writes.
* If the count is lower (a crash mid-document), the document is re-indexed. Point ids are
  `uuid5(doc_hash, chunk_config, chunk_index)`, so the rewrite overwrites the same points
  instead of adding new ones.
* A per-document Redis lock (`SET lock:<hash> NX EX`) keeps two workers that receive the same
  file at the same moment from both doing the work. Even if they did, the deterministic ids
  would leave a single copy.
* The test uploads the motor wording under a new name and checks that the Qdrant point count
  is unchanged.

## 8.7 High concurrent load

* The gateway spreads requests with `least_conn` and limits each client IP to 200 r/s
  (burst 400). Beyond that it returns `429`.
* Each query-api replica processes at most `MAX_INFLIGHT=32` queries. A request that cannot
  get a slot within 2 s gets `503 overloaded` with `Retry-After: 1`.
* Downstream, timeouts and bounded retries stop slow dependencies from piling up requests.
* The test fires 300 simultaneous queries. The requirement is not that all succeed, which is
  impossible beyond capacity, but that excess load is **refused cleanly**: no 500s, no
  connection resets, no hung requests, and a healthy system afterwards.

## 8.8 Relevant context unavailable

Two independent gates (details in [03-online-pipeline.md §3.4](03-online-pipeline.md)):

1. **Retrieval gate:** if the best dense cosine similarity is below `MIN_RELEVANCE_SCORE`,
   query-api abstains without calling the LLM, at zero cost and with lower latency. The
   threshold is calibrated on the evaluation set (see [06-evaluation.md](06-evaluation.md)).
2. **LLM gate:** the system prompt requires the answer to be based only on the numbered
   passages, and the model must return `INSUFFICIENT_CONTEXT` when they do not contain the
   answer. The generation service turns that into `abstained=true`.

The test uses four out-of-scope questions (crypto price, spacecraft cover, football,
car premium). The evaluation measures abstention more thoroughly, with 11 questions,
reported separately for unanswerable and irrelevant as the brief requires.

## 8.9 Recovery without manual steps

| Component | After a crash it… |
|---|---|
| any stateless service | is restarted by Docker (`restart: unless-stopped`), rejoins through DNS; callers re-include it after the ejection window |
| ingestion worker | loses nothing: in-flight jobs stay in its Redis processing list and are moved back to the queue on start-up (`recover()`) |
| Qdrant node | restarts from its volume and syncs missed writes from the other replica |
| Redis | reloads its append-only file; queue and job status survive |
| LLM provider outage | the circuit breaker half-opens every 20 s and closes on the first success |
