# 09 — Bonus features (§11)

All seven bonus items are implemented. Each one is **off by default** or isolated behind a
Compose profile, so the core deployment (`docker compose up --build -d`) stays the one the
brief asks for, and each feature can be judged on its own.

| # | Feature | Turn it on | How it was verified here |
|---|---|---|---|
| B1 | Redis query cache (exact, embedding, semantic) | `CACHE_ENABLED=true` | unit tests; semantic threshold measured on the real embedding model |
| B2 | Hybrid search (dense + BM25, RRF) and cross-encoder reranking | hybrid is the **default** (`DEFAULT_MODE`); rerank via `DEFAULT_RERANK=true` or per request | measured in the retrieval experiments (table below) |
| B3 | Ingestion queue on RabbitMQ | `QUEUE_BACKEND=rabbitmq` + `--profile rabbitmq` | unit tests of message settlement; aio-pika API checked against the installed package |
| B4 | Kubernetes with HPA | `kubectl apply -k k8s/` | YAML parsed locally; schema-checked by kubeconform in CI; **not run on a cluster** |
| B5 | Distributed tracing (OpenTelemetry → Tempo) | `--profile tracing` + `OTEL_EXPORTER_OTLP_ENDPOINT=http://tempo:4318` | subprocess test: server span, `trace_id` in logs, `traceparent` on outgoing calls |
| B6 | CI/CD with an evaluation gate | push / PR on GitHub | gate run locally; workflow not yet run on GitHub |
| B7 | Document versioning and incremental re-indexing | `DOCUMENT_VERSIONING=true` | tests against qdrant-client's local mode (new version, rollback, interrupted swap, pruning) |

Docker is not available on the machine this was built on, so anything that needs running
containers (RabbitMQ, Tempo, the Kubernetes cluster, the GitHub runner) is written and
statically checked but not executed. Every such step has a single command for a machine that
has Docker.

---

## B1 — Redis query cache

**Problem.** Every question costs an embedding call, a Qdrant search and an LLM call. The LLM
call dominates both latency (seconds) and cost (tokens), and repeated questions are common in
customer-facing QA ("Is flood covered?").

**Design.** Three layers, checked from cheapest to most expensive
(`services/query_api/app/cache.py`):

```mermaid
flowchart LR
    Q[question] --> N["normalise<br/>(case, spaces, ? ! .)"]
    N --> R{"response cache<br/>exact key"}
    R -- hit --> A1["answer<br/>~ms, 0 tokens"]
    R -- miss --> E{"embedding cache"}
    E -- miss --> EMB[embedding service] --> E2[store vector]
    E -- hit --> S
    E2 --> S{"semantic cache<br/>cosine ≥ 0.97<br/>and same numbers"}
    S -- hit --> A2["answer<br/>~10 ms, 0 tokens"]
    S -- miss --> RET[retrieval → gate → LLM] --> W[store answer + vector]
```

| layer | key | TTL | saves |
|---|---|---|---|
| response (exact) | hash(index epoch, retrieval config, normalised question) | 1 h | everything |
| embedding | hash(model, normalised question) | 7 days | the embedding call (vectors depend only on text + model) |
| semantic | list of recent answer vectors per (epoch, config) | 1 h | retrieval + LLM for near-paraphrases |

**Invalidation: the index epoch.** A cached answer is only right for the index it came from.
The ingestion worker (after a document is indexed) and the DELETE endpoint run
`INCR rag:index_epoch`, and the epoch is part of every answer key. One increment makes every
old answer unreachable at once. Nothing has to be scanned or deleted; old keys expire through
their TTL. Embeddings don't depend on the index, so their keys skip the epoch and survive
re-indexing.

**Choosing the semantic threshold (measured, not guessed).** A semantic hit returns someone
else's answer, so a false hit is worse than a miss. Cosine similarities from the production
embedding model (`bge-small-en-v1.5`, query mode):

| pair | cosine | must hit? |
|---|---|---|
| "Is flood damage covered by motor insurance?" / "Does motor insurance cover flood damage?" | 0.988 | yes |
| "How do I file a travel insurance claim?" / "What is the procedure to claim travel insurance?" | 0.891 | would be nice (miss is safe) |
| "…covered by motor insurance?" / "…**excluded from** motor insurance?" | 0.940 | **no** |
| "earthquake … **home** insurance?" / "earthquake … **motor** insurance?" | 0.906 | **no** |
| "baggage loss limit for **domestic** travel?" / "…**international** travel?" | 0.907 | **no** |
| "repairs costing **Rs. 500**?" / "…**Rs. 5000**?" | 0.956 | **no** |

A threshold of **0.97** passes the true paraphrase and rejects every trap. The tightest trap is
a number-only difference (0.956), only 0.014 below the threshold. So the cache adds a
**number guard**: a candidate is eligible only if it contains exactly the same numbers as the
new question ("5,000" and "5000" count as equal). The numbers are part of the semantic list's
key, so questions with different numbers are never compared at all. Loose paraphrases (0.89) miss; that costs
one LLM call and never gives a wrong answer.

**Safety.** Only successful answers are stored; 503s and degraded responses are not. Retrieved
contexts and per-request fields are stripped. On a hit, `usage` is zeroed, because no tokens
were spent. Any Redis error turns into a miss (`rag_cache_events_total{result="error"}`) and
never fails the query; the client timeout is 0.5 s.

**Trade-offs.**
* Cached answers live in Redis DB 1 for an hour, including the question text in the response
  body. Logs never contain question text (only length and hash). The cache does.
* The semantic search is a linear scan over at most 500 vectors per list: **≈4 ms**,
  measured. Entries are fixed-size binary records (16-byte key hash + float16 vector,
  784 bytes), so a list decodes with one `np.frombuffer`. Most of the 4 ms is the
  float16→float32 conversion; float32 storage would halve it but double the bytes read from
  Redis. The first version stored JSON float lists and took **≈180 ms** (1.8 MB per lookup),
  slower than the embedding call it was meant to save. A benchmark caught it before release.
  A much larger cache would need a vector index (for example a small Qdrant collection).
* Off by default, so load tests measure the pipeline and not the cache. Turn it on for
  production, and report cache-on results separately.

**Metrics.** `rag_cache_events_total{cache, result}` (hit/miss/error per layer).
`rag_queries_total{outcome="cache_hit"}` counts queries answered from cache.

---

## B2 — Hybrid search and cross-encoder reranking

**Why.** Dense embeddings match meaning ("car" ≈ "motor vehicle") but are weak on exact tokens
such as clause numbers, "CNIC", "PKR 10,000" or rare terms. BM25 is the opposite. Insurance
questions mix both.

**How** (`services/common/ragcommon/search.py`, used by both the retrieval service and the
experiments, so measured and deployed code are the same):

* **hybrid**: one Qdrant `query_points` call with two `prefetch` branches (dense HNSW, and
  sparse BM25 with IDF computed by Qdrant), fused server-side with **Reciprocal Rank Fusion**
  (`score = Σ 1/(k + rank)`). RRF uses ranks, not raw scores, so the two incomparable score
  scales never have to be normalised.
* **rerank**: fetch 20 candidates, rescore each (question, chunk) pair with the cross-encoder
  `ms-marco-MiniLM-L-6-v2` (it reads both texts together, which a bi-encoder cannot), keep the
  best `top_k`. If the reranker fails, the first-stage order is used and the response says
  `reranked: false`.
* The abstention gate always uses the **dense** cosine score (`max_dense_score`), never the
  RRF or reranker score. RRF scores aren't similarities, so the calibrated threshold would
  mean nothing on them.

**Results**: see [06-evaluation.md](06-evaluation.md#retrieval-experiments) for the full grid.
Summary (512-token chunks, 10 % overlap, top-k 5, 55 answerable questions):

| mode | hit rate | MRR | source recall | doc recall | context tokens | retrieval ms (laptop) |
|---|---|---|---|---|---|---|
| dense | 0.945 | 0.751 | 0.853 | 0.945 | 2,007 | 57 |
| **hybrid** | **0.964** | **0.826** | **0.882** | **0.970** | 2,069 | 81 |
| dense + rerank | 0.927 | 0.719 | 0.831 | 0.952 | 2,141 | 5,168 |
| hybrid + rerank | 0.927 | 0.710 | 0.837 | 0.952 | 2,195 | 5,429 |

* **Hybrid won and is now the default** (`DEFAULT_MODE=hybrid`): it ranks the answering
  passage higher at every k (MRR +0.076 at k = 5) for about 3 % more tokens.
* **Reranking lost.** It lowered ranking quality in every configuration and added about 5 s
  per query on CPU. A follow-up on 256-token chunks, which fit the cross-encoder's 512-token
  window, lost too, which rules out truncation as the main cause. The likely remaining cause,
  a domain mismatch (the model is trained on web search, not policy wording), is untested.
  Reranking stays available per request and off by default. The feature is implemented and
  measured; it just did not pay off on this corpus with this model.

---

## B3 — Ingestion queue on RabbitMQ

```bash
# .env: QUEUE_BACKEND=rabbitmq and RABBITMQ_PASSWORD=<your own>
docker compose --profile rabbitmq up --build -d
# management UI (localhost only): http://localhost:15672
```

Same contract as the Redis reliable queue, built on broker features instead of hand-made
lists (`services/ingestion/app/rabbit.py`):

| concern | Redis backend (core) | RabbitMQ backend |
|---|---|---|
| durability | AOF-persisted list | durable queue + persistent messages + publisher confirms |
| in-flight safety | `BLMOVE` to a per-worker processing list | manual ack; unacked messages are redelivered when the channel closes |
| dead worker | own list recovered at restart; **orphan sweep** after its heartbeat expires | broker redelivers automatically |
| back-pressure | one `BLMOVE` per free slot | `prefetch_count = WORKER_CONCURRENCY` |
| retry | `LPUSH` with `attempt + 1` | publish with `attempt + 1` (confirmed), then ack the original |
| poison / dead letters | `<queue>:dead` list | `nack(requeue=False)` → dead-letter exchange → `<queue>.dead` |

**Delivery semantics: at-least-once.** A worker can crash after indexing but before acking,
and then the job runs twice. That is safe because ingestion is idempotent: point IDs are
derived from (content hash, chunk index, chunking config), so a re-run overwrites the same
points, and a finished document is skipped as a `duplicate`. The retry path publishes the new
message *before* acking the old one for the same reason: a crash in between duplicates the job
instead of losing it.

**Long jobs.** RabbitMQ closes a channel whose message stays unacked longer than
`consumer_timeout` (default 30 min) and redelivers it. A large scanned PDF with OCR can take
minutes, so `monitoring/rabbitmq/rabbitmq.conf` raises it to 2 h.

**No default password.** The AMQP URL is built from `RABBITMQ_USER` and `RABBITMQ_PASSWORD`
(or `RABBITMQ_PASSWORD_FILE`, a Docker secret). With the rabbitmq backend selected and no
password set, the service refuses to start with a clear error, instead of running with a
password that sits in the repository.

**Why it is optional.** For this workload (tens of documents, one consumer group) the Redis
queue gives the same guarantees with one less stateful service. RabbitMQ pays off with many
producers and consumers, routing (e.g. a separate OCR queue on bigger machines), per-queue
TTLs and priorities, or when the team already runs it.

The broker exposes Prometheus metrics on `:15692` (already a scrape target). The startup
corpus scan retries in the background, so the API starts even while the broker is still
booting.

---

## B4 — Kubernetes with autoscaling

```
k8s/
├── kustomization.yaml       kubectl apply -k k8s/
├── namespace.yaml, config.yaml (ConfigMap; secrets are created by hand, never committed)
├── qdrant.yaml              StatefulSet ×3 + headless Service (Raft cluster bootstrap)
├── redis.yaml               StatefulSet ×1 (queue + cache)
├── embedding.yaml, retrieval.yaml, generation.yaml, query-api.yaml   Deployment + headless Service
├── ingestion.yaml           ingestion-api + ingestion-worker + shared volume
├── hpa.yaml                 HorizontalPodAutoscaler (autoscaling/v2) per scalable service
├── pdb.yaml                 PodDisruptionBudgets
├── ingress.yaml             public entry (ingress-nginx), per-client rate limit
└── optional/
    ├── keda-worker.yaml     scale workers on queue depth (instead of CPU)
    └── mock-llm.yaml        load tests without an API key
```

**Try it locally** (kind, minikube or Docker Desktop, with metrics-server and ingress-nginx):

```bash
docker compose build                                   # builds ragops/* images
kind load docker-image ragops/embedding:latest ragops/retrieval:latest ragops/generation:latest \
     ragops/query-api:latest ragops/ingestion:latest   # kind only
kubectl apply -k k8s/
kubectl -n ragops create secret generic rag-secrets --from-literal=llm-api-key=<your key>
# corpus: copy it onto the shared volume once, then trigger a scan
POD=$(kubectl -n ragops get pod -l app=ingestion-api -o name | head -1)
kubectl -n ragops cp data/raw "${POD#pod/}:/data/raw"
kubectl -n ragops cp data/supplementary "${POD#pod/}:/data/supplementary"
kubectl -n ragops exec "$POD" -- python -c "import urllib.request as u; u.urlopen(u.Request('http://127.0.0.1:8000/ingest/scan', method='POST'))"
kubectl -n ragops get hpa -w                           # watch autoscaling under load
```

**Design decisions.**

* **Headless Services for internal calls.** A normal ClusterIP Service balances per TCP
  connection. Our clients keep connections alive, so all traffic from one query-api pod would
  stick to one embedding pod. With `clusterIP: None`, DNS returns every pod IP, and
  ragcommon's client balances per request and ejects failing pods, as it does under Compose.
* **Qdrant as a StatefulSet.** Stable names (`qdrant-0`, `qdrant-1`, …) and one volume per
  pod. Pod 0 starts the Raft cluster and the others `--bootstrap` from it.
  `publishNotReadyAddresses` lets peers resolve each other before they are ready.
  `OrderedReady` starts them one by one, like the Compose `depends_on` chain. A PDB with
  `maxUnavailable: 1` matches replication factor 2: a node drain never takes both copies of
  a shard offline.
* **HPA targets.** Utilisation is relative to the CPU *request*, so every container has
  requests. Embedding (CPU-bound ONNX inference, the first bottleneck in the load tests)
  scales 2→8 at 70 %. Scale-up reacts immediately (doubling per 30 s); scale-down waits
  5 minutes and removes one pod per minute to avoid flapping.
* **Generation is I/O-bound.** It spends its time waiting on the LLM, so CPU barely moves.
  Its HPA is a safety net. The right signal is in-flight requests (`rag_http_in_flight`
  through prometheus-adapter). More generation pods never raise the provider's rate limit.
* **Workers on queue depth.** CPU is a lagging signal for a queue. `optional/keda-worker.yaml`
  scales workers on the Redis list length (target 3 jobs per worker, scale to zero when
  idle). Don't apply it together with the CPU HPA, or two controllers fight over the replica
  count.
* **Worker recovery on Kubernetes.** Pod names change on every restart, so a dead pod never
  comes back to recover its own in-flight jobs. Workers refresh a heartbeat key every 10 s
  (TTL 30 s), and every minute any live worker requeues the processing lists of workers whose
  heartbeat has expired. This **orphan sweep** was added because of the Kubernetes design and
  also helps Compose when workers are scaled down.
* **Probes.** Startup probe (gives embedding time to load models), readiness on
  `/health/ready` (dependencies usable; traffic is withheld until then), and liveness on
  `/health/live` (process responsive). Rolling updates use `maxUnavailable: 0`.

**Limits (honest list).**
* Not run on a real cluster here: no kubectl or Docker on this machine. CI renders the
  kustomization and validates every object against the Kubernetes schemas (kubeconform).
* The shared `/data` volume needs ReadWriteMany storage on a multi-node cluster (NFS,
  CephFS, EFS, Azure Files). On single-node clusters ReadWriteOnce works.
* The monitoring stack isn't included; use kube-prometheus-stack. Pods carry
  `prometheus.io/*` annotations, and the Grafana dashboards are plain JSON that can be
  imported.

---

## B5 — Distributed tracing (OpenTelemetry → Tempo)

```bash
# .env: OTEL_EXPORTER_OTLP_ENDPOINT=http://tempo:4318
docker compose --profile tracing up -d
# Grafana → Explore → Tempo; or click the trace_id field of any log line in Loki
```

**What a trace shows.** One `POST /v1/query` becomes one trace across services:

```mermaid
gantt
    dateFormat x
    axisFormat %L ms
    section query-api
    POST /v1/query            :0, 1450
    rag.embed                 :5, 60
    rag.retrieve              :60, 95
    rag.generate              :95, 1440
    section embedding
    POST /embed               :8, 55
    section retrieval
    POST /retrieve            :63, 92
    qdrant query_points       :66, 88
    section generation
    POST /generate            :98, 1435
    llm.chat                  :105, 1430
```

(Illustrative layout. The real numbers come from Tempo, and the per-stage averages are in
`timings_ms` of every response.)

**Design.**
* `ragcommon/tracing.py` does nothing unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set. Core
  deployments carry no tracing overhead and need no collector.
* **Auto-instrumentation where it is reliable**: FastAPI (a server span per request; health
  and metrics endpoints excluded) and httpx (a client span per call, plus the W3C `traceparent`
  header). Service-to-service calls, Qdrant's REST API and the LLM client all use httpx, so
  context propagates across every hop with no per-call code.
* **Named spans for pipeline stages**: `rag.embed`, `rag.retrieve`, `rag.generate` (with
  mode / top-k / rerank / number of contexts as attributes), `llm.chat` (model, attempt,
  status), and `ingest.job` (a root span per worker job, since jobs have no incoming request).
  The outcome (answered / abstained / error) and top score are set on the server span.
* **Logs ↔ traces.** Every JSON log line written inside a span carries `trace_id`. The Loki
  datasource turns it into a link to Tempo, and `rag.request_id` on the span links back.
* **Privacy: no trace header to third parties.** Auto-spans are disabled for `https://` URLs
  (`OTEL_PYTHON_HTTPX_EXCLUDED_URLS=^https://`). Internal calls are plain HTTP inside the
  Docker network, and the LLM provider is HTTPS. Without this, every LLM request would carry
  our trace IDs to the provider. The manual `llm.chat` span still records the call's latency.
* **Export off the request path.** Batched OTLP/HTTP (protobuf, no gRPC dependency) with a 5 s
  export timeout. If Tempo is down, spans are dropped and requests are unaffected.
* **Sampling.** `OTEL_TRACES_SAMPLER_RATIO` (default 1.0), parent-based, so a trace is
  recorded in all services or in none. Lower it under heavy load tests.
* **Tempo 2.10.10**, single binary, local storage in `/tmp`: traces are demo data and are lost
  on restart, and the non-root Tempo user needs no root-owned volume. The 3.x series was not
  used: its architecture changed and the single-binary config couldn't be verified offline.

---

## B6 — CI/CD with an evaluation gate

`.github/workflows/ci.yml`:

```mermaid
flowchart LR
    P[push / PR] --> T["tests<br/>pytest · compileall"]
    P --> C["config<br/>compose config · promtool · kustomize + kubeconform"]
    T --> G["eval-gate<br/>index corpus in-process → retrieve 66 questions<br/>→ check thresholds"]
    T & C --> B["build-images<br/>(main only)"]
    M["manual run<br/>(e2e = true)"] --> E["e2e-eval<br/>compose up → wait for index → run_eval<br/>(+ Ragas) → gate"]
    G --> E
```

**The gate** (`evaluation/gate.py`, thresholds in `evaluation/gate_thresholds.json`):

* **offline**, on every push and PR, with no LLM, no Docker and no secrets. It indexes the
  corpus with the *production* ingestion pipeline (parser, OCR, chunker, embedder) at the
  *production* chunking into an in-process Qdrant. It then runs all evaluation questions
  through the *production* search function and checks:
  * retrieval quality on answerable questions: hit rate, MRR, source recall, doc recall;
  * the relevance gate at the deployed `MIN_RELEVANCE_SCORE`: correct-abstention rate on
    unanswerable + irrelevant questions, and false-abstention rate on answerable ones.

  It also fails if the gate's threshold and the `docker-compose.yml` default disagree, so the
  gate always tests what is actually deployed.
* **e2e / ragas**, manual (`workflow_dispatch`), needs the `LLM_API_KEY` repository secret.
  Brings the stack up, waits until the corpus is indexed (`evaluation/wait_for_index.py`),
  runs `run_eval.py` on a category-balanced subset (`--limit` samples round-robin across
  categories), and gates on end-to-end abstention, citation accuracy and failures. Optionally
  it adds Ragas faithfulness / relevancy / correctness.

**What it catches.** A parser change that loses OCR text, a chunking change that splits
answers, an embedding-model swap, or a threshold edit that starts refusing answerable
questions. Each of these moves a gated metric. The embedding models are cached between runs,
and page OCR results are cached under a key derived from the corpus manifest, so OCR re-runs
only when a document changes.

**Thresholds** are the measured baseline minus a small margin, so normal noise doesn't fail
builds but a real regression does. The values and their baseline are in
`evaluation/gate_thresholds.json` and [06-evaluation.md](06-evaluation.md#65-ci-gate). To raise
the bar after an improvement: run `python evaluation/gate.py offline`, then update the file
in the same PR.

Current offline gate (deployed config: 512 / 10 % / hybrid / top-k 5 / threshold 0.65;
baseline measured 2026-12-09):

| metric | baseline | gate |
|---|---|---|
| hit rate | 0.9636 | ≥ 0.92 |
| MRR | 0.8264 | ≥ 0.79 |
| source recall | 0.8817 | ≥ 0.84 |
| doc recall | 0.9697 | ≥ 0.93 |
| correct abstention (retrieval gate) | 0.6364 | ≥ 0.54 |
| false abstention | 0.0 | ≤ 0.04 |

The `e2e` and `ragas` profiles still hold initial targets, not baselines, until the first run
with an LLM key.

**Deployment.** The `build-images` job proves every Dockerfile builds on `main`. Publishing
(registry login + push) is left out on purpose until a registry and its credentials exist.

---

## B7 — Document versioning and incremental re-indexing

```bash
# .env: DOCUMENT_VERSIONING=true   (KEEP_VERSIONS=2 by default)
curl -F file=@Motor-Insurance-Policy-Wording.pdf http://localhost:8080/ingest/upload   # new version
curl http://localhost:8080/ingest/documents/motor-insurance-policy-wording/versions
```

**Identity.** A *document* is its `doc_id` (derived from the file name). Each distinct content
hash uploaded under that name is a *version*. Point IDs include the content hash, so a new
version is written **next to** the old one, never over it.

```mermaid
sequenceDiagram
    participant W as ingestion worker
    participant Q as Qdrant
    participant R as retrieval (filter is_latest=true)
    Note over Q: v1 live (is_latest=true)
    W->>Q: upsert v2 chunks with is_latest=false
    Note over R: still sees only v1. A half-written v2 is invisible
    W->>Q: set_payload is_latest=true  where doc_id=X and hash=v2   (promote)
    Note over R: v1 + v2 visible for a few ms
    W->>Q: set_payload is_latest=false where doc_id=X and hash≠v2   (demote)
    Note over R: only v2
    W->>Q: delete versions beyond KEEP_VERSIONS (prune)
    W->>W: INCR rag:index_epoch (cache invalidation, B1)
```

**Behaviour.**
* **New version**: embedded and written hidden, then swapped in. Queries never see a
  partially indexed version.
* **Same content again**: a `duplicate`; nothing changes.
* **Rollback**: re-uploading the content of a retained older version promotes its existing
  points again, **without re-embedding**. The response says `restored_previous_version`.
* **Interrupted swap**: if the worker dies between promote and demote, both versions are
  visible. The job is retried (reliable queue), the retry finds the complete version, and it
  finishes the swap (`completed_interrupted_swap`).
* **Pruning** keeps `KEEP_VERSIONS` versions (latest included), choosing the most recently
  *live* ones. After a rollback from v2 to v1 and then a new v3, v1 is kept and v2 is pruned,
  because v1 is what was live before v3. A first draft that kept the highest version numbers
  deleted the rollback target; a test caught it.
* **Failure isolation**: if the new version fails to parse, the old version stays live.

**Why promote before demote.** Qdrant has no multi-shard transactions, so the swap is two
payload updates. Promote-first means the brief in-between state is "both versions visible":
at worst a duplicate context, which the LLM handles. Demote-first would mean "neither visible",
a short window where questions about that policy get no answer.

**Incremental re-indexing.** Only the changed document is parsed, OCR'd and embedded (OCR
results are cached by file hash and page). Every other document is untouched. The cache epoch
is bumped so no cached answer from the old wording is served.

**Trade-offs.** Versions are keyed by file name, so renaming a file creates a new document
rather than a new version. Old versions cost storage until pruned. With versioning off (the
default), a modified file uploaded under the same name is indexed next to the old one and
both stay searchable. Versioning exists for exactly that case.

## Human review

Any customer-facing wording these features produce, cached answers included, comes from the
same RAG pipeline and needs the same human review before it is used with customers.
