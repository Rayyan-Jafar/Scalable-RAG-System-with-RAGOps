# Technical Report — Building a Scalable RAG System with RAGOps

**Insurance Policy Question Answering over UBL Insurers policy wordings and claim procedures**

| | |
|---|---|
| Course | Machine Learning Operations (MLOps) — Assignment 03 |
| Author(s) / group | [[FILL: names and roll numbers]] |
| Date | [[FILL: submission date]] |
| Repository | [[FILL: GitHub URL]] |
| Live Grafana URL | created at the live demonstration (temporary tunnel) |
| Deployment | `docker compose up --build -d` (after copying `.env.example` to `.env`) |

> **Status of the results.** This report contains measured results only. The retrieval
> experiment grid, abstention-threshold calibration, CI-gate baseline, OCR measurements and
> unit tests (89 passing) were run during development; each table cites its source file.
> The measurements that need the full Docker stack running with an LLM API key (end-to-end
> Ragas scores, load tests, fault-injection tests and live dashboards) were **not run for this
> submission**. Those sections describe the method and the implemented tooling and name the
> step in [run-guide.md](run-guide.md) (R1–R12) that produces the results.

---

## 1. Summary

The system answers natural-language questions about insurance policies, cites the document,
page and section it used, and declines when the documents don't contain the answer. It is
built as independently scalable services around a three-node Qdrant cluster (3 shards ×
replication factor 2), with a reliable ingestion queue and a full observability stack
(Prometheus, Alertmanager, Loki, Grafana; Tempo as a bonus).

Main engineering results:

* **Quality is measured, not assumed.** 66 hand-verified questions in the six required
  categories. A retrieval experiment grid over chunk size, overlap, top-k, hybrid search and
  reranking. An abstention threshold calibrated on measured score distributions. A CI gate
  fails any change that regresses retrieval quality.
* **The experiments changed the system.** Hybrid (dense + BM25) retrieval beat dense-only at
  every top-k (MRR 0.751 → 0.826 at k = 5) and became the default. Cross-encoder reranking made
  ranking worse and cost about 5 s per query on CPU, so it is off by default. The abstention
  threshold moved from 0.60 to 0.65 (7 of 11 refusals instead of 5, still 0 of 55 answerable
  questions refused).
* **Two-layer abstention.** A retrieval-score gate stops off-topic questions before the LLM
  is called (0 tokens). For in-domain questions the documents don't answer, the LLM must reply
  with a fixed refusal token.
* **Failure is designed for.** Every hop has a timeout, bounded retries and a defined failure
  response. Replicas are discovered by DNS and ejected on failure, and Qdrant is replicated to
  survive a node loss. The LLM client has a circuit breaker and degrades to returning the relevant passages.
  Ingestion is idempotent (content-hash point IDs), with a reliable queue, an orphan sweep for
  dead workers, and dead letters.
* **The external LLM is the binding limit.** The provider's documented developer-tier limit
  (8K tokens per minute) allows roughly 3 real queries per minute, whatever our replica
  count. The load-test design therefore measures capacity with a simulated LLM, reported
  separately from real end-to-end runs, as the brief requires.

End-to-end results (Ragas scores, end-to-end latency, load-test throughput and
fault-test outcomes) were not measured for this submission; see the status note above.

---

## 2. Problem, data and technology

**Task.** An insurance policy question-answering system covering coverage, exclusions,
eligibility and claim procedures (brief §4).

**Corpus.** UBL Insurers policy wordings and claim procedures: **9 PDFs, 71 pages**. Five
policy wordings (home, motor, personal accident, domestic air travel, international travel),
three of them scanned images with no text layer, plus four claim procedures. The snapshot and
its SHA-256 hashes are pinned in `data/manifest.json`; see [dataset.md](dataset.md).

**Technology** (brief §2):

| Component | Required | Used |
|---|---|---|
| Vector database | Qdrant | Qdrant 3-node cluster, 3 shards × RF 2 |
| Embedding model | open-source | `BAAI/bge-small-en-v1.5` (384-d) via FastEmbed/ONNX; `Qdrant/bm25` sparse; `ms-marco-MiniLM-L-6-v2` cross-encoder (optional) |
| LLM | any LLM API | Groq `openai/gpt-oss-20b` (`reasoning_effort=low`); any OpenAI-compatible endpoint; mock LLM for load tests |
| REST API | FastAPI | FastAPI services behind an Nginx gateway |
| Containers | Docker Compose | Docker Compose (Kubernetes manifests as a bonus) |
| Monitoring | Prometheus + Grafana | Prometheus, Alertmanager, Grafana, cAdvisor |
| Logging | Loki | Loki + Grafana Alloy (Docker log discovery) |
| Load testing | Locust / k6 | Locust, with a matrix runner and resource sampling |
| RAG evaluation | Ragas | Ragas 0.2.x plus deterministic retrieval and abstention metrics |
| Caching | Redis (optional) | Redis: exact, embedding and semantic cache (bonus) |

**Model choice note.** The original generation model, `llama-3.1-8b-instant`, was shut down
for free and developer tiers on 2026-08-16 according to Groq's deprecations page, which names
`openai/gpt-oss-20b` as the replacement. Limits and deprecations were read on 2026-12-09
(console.groq.com/docs/rate-limits, console.groq.com/docs/deprecations) and can change.

---

## 3. Architecture

*Figure 1 — System architecture (detailed diagrams in 01-architecture.md)*

```mermaid
flowchart LR
    C["Clients<br/>users · Locust · evaluation"] --> GW["Nginx gateway<br/>LB · rate limit · request IDs"]
    GW -->|/v1| QA["query-api ×N<br/>admission · gate · citations"]
    GW -->|/ingest| IA["ingestion-api"]
    QA --> EMB["embedding ×N<br/>bge-small · BM25"]
    QA --> RET["retrieval ×N<br/>hybrid RRF"]
    QA --> GEN["generation ×N<br/>LLM client · breaker"]
    GEN --> LLM["LLM API<br/>Groq / mock"]
    RET --> QD[("Qdrant ×3<br/>3 shards × RF 2")]
    IA --> RQ[("Redis<br/>queue · cache")]
    RQ --> W["ingestion-worker ×N<br/>parse · OCR · chunk"]
    W --> EMB
    W --> QD
    OBS["Prometheus · Alertmanager<br/>Loki · Grafana"] -.->|scrape / logs| QA
```

**Two pipelines, one vector store** (brief §3). The offline pipeline (ingestion API, queue,
workers) and the online pipeline (query API, embedding, retrieval, generation) are separate
deployments. They share Qdrant and the embedding service, so indexing and querying use the
same model and the same preprocessing.

**Why these service boundaries.** The stages have different resource profiles:

* embedding is CPU-bound: about 49 ms per query for dense + BM25 on the development laptop,
  and about 5 s for reranking 20 candidates;
* retrieval is I/O-bound on Qdrant;
* generation mostly waits on an external API whose rate limit doesn't grow with our replicas.

One process would force all three to scale together. Separate services let each scale on its
own signal and keep failures contained.

**Key decisions and the alternatives considered**

| Decision | Alternative | Why this one |
|---|---|---|
| bge-small-en-v1.5 (384-d) via FastEmbed/ONNX, baked into the image | larger models; an embedding API | CPU-only and fast; no network at runtime; identical model in experiments and production |
| Qdrant cluster, 3 shards × RF 2 | single node; pgvector | the brief's sharding/replication requirement; survives one node loss. At 114 points sharding is overhead; it demonstrates the mechanism and pays off at millions of vectors |
| Client-side load balancing with DNS discovery and ejection | Docker DNS round-robin only; a service mesh | keep-alive pools pin traffic to one replica without it; a dead replica is ejected after one failure; no extra infrastructure |
| Retrieval-score gate before the LLM | always call the LLM and let it refuse | off-topic questions cost 0 tokens and tens of milliseconds; saves quota under rate limits |
| Reliable Redis queue (BLMOVE, processing lists, heartbeat sweep) | RabbitMQ (implemented as bonus B3) | the same delivery guarantees with one less stateful service at this scale |
| Content-hash point IDs | random IDs + delete-then-insert | re-ingestion and retries are idempotent; duplicates are detected without a separate registry |
| RapidOCR (ONNX) for scanned pages, cached per page | Tesseract; cloud OCR | pip-installable, so the same engine runs in experiments, Docker and CI |
| Hybrid retrieval by default | dense only | measured better ranking at the same token budget (§6.3) |

**Deployment and scaling** (brief §5). Every component has its own image and Compose service.
Stateless services scale with `docker compose up -d --scale <service>=N`; ingestion scales by
workers; Qdrant scales by shards and replicas. Health checks gate start-up order. Secrets come
from `.env`, are held as `SecretStr` and redacted from logs. Details:
[04-scalability-and-deployment.md](04-scalability-and-deployment.md).

*Figure 2 — Qdrant shard and replica layout (collection insurance_policies, 3 shards × replication factor 2)*

```mermaid
flowchart TB
    RET["retrieval: node1 → node2 → node3 failover"]
    subgraph N1["qdrant-node1"]
        S0a["shard 0"]
        S2b["shard 2 (replica)"]
    end
    subgraph N2["qdrant-node2"]
        S1a["shard 1"]
        S0b["shard 0 (replica)"]
    end
    subgraph N3["qdrant-node3"]
        S2a["shard 2"]
        S1b["shard 1 (replica)"]
    end
    RET --> N1 & N2 & N3
```

Every shard lives on two nodes, so any single node can fail without losing data or read
availability.

---

## 4. Offline pipeline (ingestion)

*Figure 3 — Ingestion of one document*

```mermaid
flowchart LR
    subgraph V["1 · validate and deduplicate"]
        direction TB
        A["PDF / TXT / MD"] --> B{"valid?<br/>type, size, header"}
        B -- no --> X1["failed: logged,<br/>worker keeps running"]
        B -- yes --> H["SHA-256 = doc_hash"]
        H --> D{"already indexed?"}
        D -- yes --> DUP["duplicate: skipped"]
    end
    subgraph X["2 · extract and clean"]
        direction TB
        P["pypdfium2 text per page"] --> T{"text layer?"}
        T -- "no (scanned)" --> O["OCR 300 dpi, RapidOCR<br/>cached per page"]
        T -- yes --> C["clean: unicode, hyphenation,<br/>headers, page numbers"]
        O --> C
    end
    subgraph I["3 · chunk and index"]
        direction TB
        S["detect section headings"] --> K["chunks: 512 tokens,<br/>10% overlap"]
        K --> EM["embed title + section + text<br/>dense + BM25"]
        EM --> U["upsert, deterministic IDs"]
    end
    V -- "new document" --> X
    X --> I
```

* **Parsing and cleaning.** pypdfium2 text with layout repair (kerning joins, two-column
  detection, tables kept in row order). Running headers, page numbers and watermarks are
  removed.
* **OCR.** Pages without a text layer are rendered at 300 dpi and read with RapidOCR.
  Measured on this corpus:

  | Document | Pages OCR'd | Characters | OCR time (laptop CPU) |
  |---|---|---|---|
  | Home insurance wording | 14 | 32,875 | 182 s |
  | Motor insurance wording | 3 | 17,296 | 71 s |
  | Personal accident wording | 3 | 9,335 | 50 s |
  | Text-layer documents (6) | 0 of 51 | 105,623 | < 1 s each |

  OCR dominates ingestion time (13–24 s per scanned page), so results are cached per
  (file hash, page, engine, dpi) and ingestion scales with workers.
* **Metadata.** Every chunk stores document ID, title, source file, page span, section,
  chunk index, token count and content hash (brief §3.1).
* **Incremental and safe.** New documents are indexed by workers while the online pipeline
  keeps serving. Duplicates are detected by content hash. Failures are typed and logged:
  permanent ones (corrupt or unsupported files) fail immediately, transient ones retry with
  back-off, and exhausted jobs go to a dead-letter list.
* **Ingestion throughput on the Docker stack:** not measured for this submission (run
  guide R2).

Details: [02-offline-pipeline.md](02-offline-pipeline.md).

---

## 5. Online pipeline (query processing)

*Figure 4 — One query through the system*

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant G as Gateway
    participant Q as query-api
    participant E as embedding
    participant S as retrieval → Qdrant
    participant L as generation → LLM
    C->>G: POST /v1/query
    G->>Q: least_conn upstream
    Q->>Q: admission control (else 503 overloaded)
    Q->>E: POST /embed (dense + BM25)
    Q->>S: POST /retrieve (top_k=5, hybrid)
    S-->>Q: chunks + best dense cosine
    alt best cosine < 0.65
        Q-->>C: abstained (low_relevance), LLM not called
    else relevant
        Q->>L: POST /generate (numbered passages)
        L-->>Q: answer with [n] markers, tokens, cost
        Q-->>C: answer + citations + per-stage timings
    end
```

1. **Admission control.** Each query-api replica accepts at most `MAX_INFLIGHT` (32)
   concurrent queries. Beyond that it returns `503 overloaded` with `Retry-After` instead of
   letting queues and timeouts grow.
2. **Embedding.** The query gets bge-v1.5's query instruction prefix, the same model as
   indexing, plus the BM25 sparse vector.
3. **Retrieval.** Hybrid search: dense and BM25 candidates fused inside Qdrant with Reciprocal
   Rank Fusion, filtered to the latest document versions.
4. **Gate 1, retrieval relevance.** If the best dense cosine is below 0.65, the system
   abstains without calling the LLM.
5. **Generation.** Passages are numbered and labelled with document, page and section. The
   LLM runs at temperature 0 and must answer only from the passages, cite them as `[n]`, or
   return the exact token `INSUFFICIENT_CONTEXT` (**gate 2**).
6. **Response.** The answer, the citations actually used (document, page, section, snippet),
   tokens, estimated cost, and per-stage timings (brief §3.2).

API reference: [api.md](api.md). Details: [03-online-pipeline.md](03-online-pipeline.md).

---

## 6. Evaluation and experiments

### 6.1 Evaluation set and metrics

66 questions with reference answers and reference pages, checked against the source PDFs
(`evaluation/dataset/eval_questions.jsonl`; all questions and answers are listed in the
README):

| Category | Required | Ours |
|---|---|---|
| Simple factual | ≥ 15 | 22 |
| Complex and conditional | ≥ 10 | 14 |
| Cross-document reasoning | ≥ 10 | 12 |
| Exclusions and limitations | ≥ 5 | 7 |
| Unanswerable | ≥ 5 | 6 |
| Irrelevant | ≥ 5 | 5 |
| **Total** | ≥ 50 | **66** |

All ten sample queries from the brief are included.

**Metrics.**

* **Ragas** (brief §7): faithfulness, answer relevancy, context precision, context recall
  and answer correctness. The judge is `openai/gpt-oss-120b`, a different and larger model
  than the generator, which reduces self-preference bias.
* **Deterministic retrieval metrics** against the reference pages: hit rate, MRR, source
  recall, doc recall and context tokens. These need no LLM, so they also run in CI.
* **Abstention**, scored separately for unanswerable and irrelevant questions (brief §7.1).
* **Citation accuracy.**
* **Latency**, from application instrumentation.

### 6.2 Method

The retrieval experiments index the corpus with the **production** ingestion pipeline into an
in-process Qdrant and run every question through the **production** search function. The
code paths are therefore the same as in the deployed system. Two caveats:

* exact search replaces HNSW, which makes no difference at 64–212 chunks;
* latency columns are laptop timings, useful only as relative comparisons.

There are 55 answerable questions, so **one question = 1.8 points** of hit rate; differences
under about two questions are within noise.

### 6.3 Retrieval experiments (measured)

**Chunk size × overlap** (dense, top-k 5):

| Chunk | Overlap | Chunks | Hit rate | MRR | Source recall | Doc recall | Context tokens |
|---|---|---|---|---|---|---|---|
| 256 | 0 % | 198 | 0.909 | 0.765 | 0.796 | 0.938 | 1,092 |
| 256 | 10 % | 205 | 0.945 | **0.851** | 0.841 | 0.949 | 1,153 |
| 256 | 20 % | 212 | 0.909 | 0.803 | 0.791 | 0.947 | 1,160 |
| 512 | 0 % | 111 | **0.964** | 0.750 | 0.859 | 0.945 | 1,992 |
| 512 | 10 % | 114 | 0.945 | 0.751 | 0.853 | 0.945 | 2,007 |
| 512 | 20 % | 115 | 0.927 | 0.746 | 0.824 | 0.935 | 2,061 |
| 1024 | 0 % | 64 | **0.964** | 0.741 | **0.861** | **0.962** | 3,409 |
| 1024 | 10 % | 65 | **0.964** | 0.744 | **0.861** | 0.958 | 3,436 |
| 1024 | 20 % | 66 | **0.964** | 0.733 | **0.861** | **0.962** | 3,421 |

* Hit rate barely moves with chunk size (three questions of spread).
* Small chunks rank much better: MRR 0.851 against about 0.75. A 256-token chunk is usually
  one clause, so its embedding is about one thing.
* 1024-token chunks cost 70 % more tokens than 512 for no measurable gain.
* 10 % overlap matters only for 256-token chunks (MRR 0.765 → 0.851).
* At an equal token budget, 256-token chunks at k = 10 (2,295 tokens) beat 512 at k = 5
  (2,007 tokens) on every metric.

**Top-k** (512 / 10 %, dense):

| k | Hit rate | MRR | Source recall | Doc recall | Context tokens |
|---|---|---|---|---|---|
| 3 | 0.836 | 0.727 | 0.708 | 0.932 | 1,202 |
| 5 | 0.945 | 0.751 | 0.853 | 0.945 | 2,007 |
| 10 | 0.982 | 0.756 | 0.907 | 0.973 | 4,103 |

k = 5 is the knee. Going from 3 to 5 gains 6 questions; going from 5 to 10 gains 2 questions
for twice the tokens, and every query pays for those tokens.

**Retrieval mode** (512 / 10 %, top-k 5):

| Mode | Hit rate | MRR | Source recall | Doc recall | Tokens | Retrieval time (laptop) |
|---|---|---|---|---|---|---|
| dense | 0.945 | 0.751 | 0.853 | 0.945 | 2,007 | 57 ms |
| **hybrid (dense + BM25, RRF)** | **0.964** | **0.826** | **0.882** | **0.970** | 2,069 | 81 ms |
| dense + rerank | 0.927 | 0.719 | 0.831 | 0.952 | 2,141 | 5,168 ms |
| hybrid + rerank | 0.927 | 0.710 | 0.837 | 0.952 | 2,195 | 5,429 ms |

* **Hybrid wins at every k** (MRR +0.08 at k = 3, 5 and 10) for about 3 % more tokens. Policy
  questions contain exact tokens ("CNIC", "Rs. 500", clause names) that BM25 matches and
  dense embeddings blur. **Adopted as the default.**
* **Reranking is a measured negative result.** The MS MARCO cross-encoder lowered MRR in every
  configuration and added about 5 s per query on CPU. Passage truncation was tested as the
  cause and ruled out: on 256-token chunks, which fit the model's 512-token window, MRR still
  fell (0.851 → 0.764 dense). A domain mismatch (web search vs. policy wording) is the likely,
  untested cause. Reranking stays available per request and off by default.

**Per category** (deployed config, hybrid, k 5): simple hit 0.955 / MRR 0.845; complex
1.000 / 0.964; cross-document 1.000 / 0.767 (doc recall 0.861); exclusions 0.857 / 0.595.
Exclusions are the weakest category: exclusion lists are long, span several pages and are
phrased as negations.

### 6.4 Abstention threshold (measured)

Best dense cosine per question:

| Group | Range of best scores |
|---|---|
| answerable (55) | 0.681 – 0.865 |
| irrelevant (5) | 0.463 – 0.544 |
| unanswerable (6) | 0.617, 0.621 · 0.702, 0.712, 0.782, 0.785 |

**Threshold 0.65** is the midpoint between the highest score the gate can catch (0.621) and
the lowest answerable score (0.681). It refuses 5/5 off-topic and 2/6 unanswerable questions,
with **0/55 false refusals**. The old 0.60 caught 5/11. The other four unanswerable questions
retrieve genuinely related passages and score inside the answerable range, so no threshold can
catch them; they depend on gate 2, the LLM refusal. The threshold was tuned on the evaluation
set itself, so these rates are optimistic.

### 6.5 End-to-end and Ragas evaluation (not run)

Configurations, chosen from the experiments above:

| Config | Chunking | Retrieval | Why it is compared |
|---|---|---|---|
| **A (default)** | 512 / 10 % | hybrid, k 5 | deployed configuration |
| B | 512 / 10 % | dense, k 5 | the effect of hybrid search on answers |
| C | 256 / 10 % | hybrid, k 5 | 44 % fewer context tokens: does answer quality hold? |
| D (optional) | 512 / 10 % | hybrid, k 5, rerank | the reranking cost and benefit end to end |

**Planned Ragas protocol** (brief §7.2 table). Each configuration is judged on the same 12 answerable questions,
3 per answerable category (`--categories simple complex cross_document exclusions --limit 12
--offset 0`), so the configurations are compared on identical questions. Config A is also
judged on all 55 answerable questions, in daily batches (run guide R5).

**Status: not run for this submission.** The evaluation harness (`evaluation/run_eval.py`,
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

### 6.6 CI regression gate (bonus B6, measured)

`python evaluation/gate.py offline` runs on every push. It rebuilds the index at the deployed
configuration, with no LLM and no Docker, and fails the build if retrieval drops below the
baseline minus about two questions:

| Metric | Baseline (2026-12-09) | Gate |
|---|---|---|
| Hit rate | 0.964 | ≥ 0.92 |
| MRR | 0.826 | ≥ 0.79 |
| Source recall | 0.882 | ≥ 0.84 |
| Doc recall | 0.970 | ≥ 0.93 |
| Correct abstention (retrieval gate) | 0.636 | ≥ 0.54 |
| False abstention | 0.000 | ≤ 0.04 |

Full method, tables and caveats: [06-evaluation.md](06-evaluation.md).

---

## 7. Observability

All ingestion, embedding, retrieval and generation services are instrumented (brief §6):

| Brief metric | Implementation |
|---|---|
| Throughput | `rag_http_requests_total` by service, route and status |
| End-to-end latency, P50/P95/P99 | `rag_query_duration_seconds{outcome}` histograms |
| Stage latency | `rag_stage_duration_seconds{stage=embedding\|retrieval\|generation}` plus in-service timers |
| Error rate | 5xx share of requests; `rag_llm_errors_total{reason}` |
| CPU and memory | cAdvisor per container; process metrics per replica |
| Tokens | `rag_llm_tokens_total{type=prompt\|completion}` |
| Ingestion throughput | `rag_ingestion_chunks_total`, documents by status, per-stage durations |
| Qdrant statistics | collection points, segments and status; each node's own `/metrics` |
| LLM cost | `rag_llm_cost_usd_total` (estimated) |

**Logs.** JSON lines with timestamp, service, request ID, trace ID, processing time, errors,
retrieved document IDs and LLM failures. Keys, tokens and passwords are redacted at the
logger. Alloy ships container logs to Loki, so one request ID finds a request across all
services.

**Alerts** (10 rules; the brief requires at least 3): `ServiceDown`,
`ServiceHasNoHealthyReplicas`, `QdrantNodeDown`, `HighQueryLatencyP95`,
`HighEmbeddingLatency`, `HighErrorRate`, `LLMApiFailures`, `IngestionFailures`,
`IngestionBacklog`, `HighAbstentionRate`.

**Dashboards** (provisioned from code): Overview, Ingestion, Qdrant, Resources, Logs.

Dashboard screenshots and the live URL were not captured for this submission; the
dashboards are provisioned from code and are shown at the live demonstration (run guide
R3). Details: [05-observability.md](05-observability.md).

---

## 8. Load testing and scalability

**Method** (brief §8). Locust runs a closed workload: each user asks, waits for the answer, and
thinks for 0.5–1.5 s. The question mix is 80 % answerable and 20 % unanswerable or irrelevant,
with the cache bypassed. The matrix covers 1, 2 and 4 replicas of the stateless online
services × 1, 10, 25, 50 and 100 users, 60 s per point after a warm-up. CPU and memory per
service come from cAdvisor and `docker stats`. Runs with the **mock LLM** (fixed simulated
latency) measure our infrastructure. Runs with the **real LLM** document the provider limit.
They are reported separately.

**Status: not run for this submission.** The Locust scenario, the matrix runner
(`loadtest/run_matrix.py`) and the plotting script are implemented; the runs are steps R7
(mock LLM) and R8 (real LLM) of the run guide. All replicas share one machine, so scaling
gains will be bounded by its cores.

**External LLM limits** (documented; Groq developer plan, read 2026-12-09):

| Model | Requests/min | Requests/day | Tokens/min | Tokens/day |
|---|---|---|---|---|
| `openai/gpt-oss-20b` (generator) | 30 | 1K | 8K | 200K |
| `openai/gpt-oss-120b` (Ragas judge) | 30 | 1K | 8K | 200K |

With about 2.5–3K tokens per answered query, 8K tokens/min allows **about 3 real queries per
minute per API key, whatever the replica count**.

### 8.1 Infrastructure capacity (mock LLM)

*Source: `loadtest/results/mock-llm/summary.csv` (Run 7).*

Not run for this submission. The run (R7) writes throughput, average and P95 latency,
error rate and per-service CPU and memory for each of the 15 points (1, 2, 4 replicas ×
1, 10, 25, 50, 100 users), plus the graphs `throughput.png`, `latency_p95.png`,
`error_rate.png` and `cpu_by_service.png`.

### 8.2 Real end-to-end (real LLM)

*Source: `loadtest/results/real-llm/summary.csv` (Run 8). Low user counts on purpose: the
provider limit applies.*

Not run for this submission (R8: 1 and 2 replicas × 1, 5, 10 users).

### 8.3 Bottlenecks

**Measured component costs** (development laptop):

| Stage | Measured cost | Implication |
|---|---|---|
| LLM provider | 8K tokens/min documented; ≈2.5–3K tokens per query | about 3 real queries per minute per key; the binding limit for real traffic |
| Cross-encoder rerank | ≈5 s per query (20 × 512-token pairs) | not viable on CPU at this size; off by default |
| Query embedding | ≈49 ms dense + BM25 per query | expected first CPU bottleneck with a fast LLM; scales with embedding replicas |
| OCR (offline) | 13–24 s per scanned page | ingestion throughput; cached; scales with workers |
| Qdrant search | 8–10 ms (exact search, 114 points) | negligible at this corpus size |

**Expected behaviour (not yet verified by measurement).** With the mock LLM, throughput should
grow with replicas until the host CPU saturates; beyond that, admission control should turn
excess load into fast 503s rather than timeouts. With the real LLM, throughput should stay
flat across replica counts at the provider limit.

Details: [07-load-testing.md](07-load-testing.md).

---

## 9. Reliability and fault tolerance

**Status: the fault-injection run was not performed for this submission.** The script
`reliability/run_fault_tests.py` (run guide R9) injects each failure, measures the system,
restores it and records PASS or FAIL in `reliability/results/<timestamp>.md`. The table
lists the designed behaviour.

| Scenario (brief §9) | Expected behaviour | Mechanism |
|---|---|---|
| Embedding replica fails | route to available replicas | DNS discovery, ejection after a failure, retry on the next replica |
| Qdrant node fails | retrieval continues | RF 2; node failover in the retrieval client |
| LLM API unavailable | bounded retries, graceful error | ≤ 2 retries in 45 s, circuit breaker, 503 **with the relevant passages** |
| Invalid document uploaded | log failure, ingestion keeps running | validation, typed parse errors, no retry for permanent errors |
| Duplicate document uploaded | no duplicate indexing | content-hash detection |
| High concurrent load | load balancing or backpressure | least-conn gateway, admission control, rate limit |
| Relevant context unavailable | abstain | retrieval gate + LLM refusal token |
| Online queries during ingestion | no interruption | separate services; idempotent upserts |

The invalid-document, duplicate-document, LLM-failure and abstention paths are also covered by
unit tests (89 tests passing). Details: [08-reliability.md](08-reliability.md).

---

## 10. Bonus features

| Bonus (brief §11) | Implementation | Evidence |
|---|---|---|
| Redis caching | exact response cache, embedding cache, semantic cache (cosine ≥ 0.97 with a number guard), invalidated by an index epoch | thresholds measured on the real model: paraphrase 0.988; traps such as "covered" vs "excluded" (0.940) and "Rs. 500" vs "Rs. 5000" (0.956) stay below; lookup ≈ 4 ms. Hit-rate effect under load not measured |
| Hybrid search, reranking | Qdrant prefetch + RRF fusion; cross-encoder rerank | §6.3: hybrid adopted; rerank measured negative |
| Async ingestion with RabbitMQ | durable queue, publisher confirms, manual ack, dead-letter exchange | unit-tested; not run on the Docker stack for this submission |
| Kubernetes + HPA | kustomize manifests, Qdrant StatefulSet, HPA on CPU, PDBs, Ingress, optional KEDA | manifests validated with kubeconform in the CI workflow; not deployed to a cluster |
| Tracing (OpenTelemetry + Tempo) | spans per stage, trace ID in every log line | unit-tested |
| CI/CD with RAG evaluation | GitHub Actions: tests, config checks, offline evaluation gate, image builds, manual e2e/Ragas job | §6.6 (gate run locally); workflow in `.github/workflows/` |
| Document versioning, incremental indexing | new versions written hidden, then promoted; rollback without re-embedding; pruning | unit-tested; `GET /ingest/documents/{id}/versions` |

Details: [09-bonus-features.md](09-bonus-features.md).

---

## 11. Limitations

* **Evaluation size.** 55 answerable questions, so one question is 1.8 points; differences of
  1–2 questions are noise.
* **Single annotator.** Reference answers and pages were checked once against the PDFs. A
  second reviewer would catch disagreements.
* **Same-set threshold tuning.** The abstention threshold was tuned on the evaluation set
  itself, with a gap of only 0.06 between the classes.
* **Page-level relevance.** Retrieval metrics count a chunk as relevant if it overlaps a
  reference page, which flatters large chunks.
* **LLM-judge noise.** Ragas scores depend on the judge model and are not deterministic.
* **Source quality.** The policy documents contain inconsistencies (e.g. PKR 10,000 vs 2,000
  for the same benefit) and typos; answers can only be as consistent as the source. OCR
  artifacts slightly degrade some section labels; clause text is intact.
* **Single points of failure in Compose:** one gateway, one Redis, one host. The Kubernetes
  manifests address scheduling across nodes, but not Redis high availability.
* **Laptop-scale capacity.** All replicas share one machine, so the load tests measure
  scaling up to that machine's cores, not cluster scaling.
* **End-to-end runs pending.** Ragas, load-test and fault-injection results were not
  measured for this submission (status note at the top); the design claims in §8 and §9
  are untested until they are.

## 12. Improvements

* **Smaller chunks:** 256-token chunks matched 512 on hit rate with better ranking and 44 %
  fewer tokens. Adopt them if config C holds answer quality (§6.5).
* **A reranker that fits the domain:** a broader-trained (e.g. `bge-reranker-base`) or
  in-domain fine-tuned cross-encoder, on fewer candidates or a GPU.
* **Section-aware retrieval** for broad "what is covered" questions, which currently rank
  exclusions above the coverage section.
* **Cross-document questions:** retrieve per matched policy and merge, or decompose
  comparison questions into sub-queries.
* **Clause-aware chunking** to keep conditions and exclusions together.
* **A better unanswerable detector** than one similarity threshold: a small classifier on
  retrieval features.
* **Streaming responses** for perceived latency.
* **Operations:** managed or replicated Redis, queue-depth autoscaling (KEDA manifest
  included), image publishing in CI.

## 13. Live demonstration

The demonstration follows [demo.md](demo.md), about 10–12 minutes:

1. deploy and show health;
2. answered questions with citations;
3. abstention, both gates;
4. a Grafana dashboard under load;
5. scaling a service;
6. killing an embedding replica and a Qdrant node while queries continue;
7. uploading a duplicate and an invalid document;
8. one request traced through the logs.

Demo date: [[FILL: demo date]].

---

## Appendix A — Requirements traceability

| Brief | Requirement | Where | Evidence |
|---|---|---|---|
| §3.1 | Offline pipeline: parse, clean, chunk, embed, index, dedup, failures | `services/ingestion/` | §4; unit tests; corpus OCR run |
| §3.2 | Online pipeline: embed, retrieve, prompt, generate, cite, abstain, timings | `services/query_api`, `retrieval`, `generation` | §5; unit tests |
| §4 | Insurance QA dataset | `data/`, `evaluation/dataset/` | 9 PDFs; 66 questions |
| §5, §5.1 | Independent scaling; Qdrant sharding + replication; health checks; secrets | `docker-compose.yml` | §3; load runs pending (R2, R7) |
| §6, §6.1 | Metrics, structured logs, ≥ 3 alerts, dashboards | `monitoring/`, `ragcommon/` | §7; 10 alerts; 5 dashboards |
| §7, §7.1 | Ragas metrics, latency, abstention by category, ≥ 50 questions | `evaluation/` | §6.3–6.4 measured; end-to-end runs pending (R4, R5) |
| §7.2 | ≥ 3 parameters investigated | `experiments/` | §6.3: chunk size, overlap, top-k, hybrid, rerank |
| §8 | 1/2/4 replicas × 1–100 users; rate limits; mock reported separately | `loadtest/` | §8 method and tooling; runs pending (R7, R8) |
| §9 | Fault scenarios | `reliability/` | §9 design and unit tests; run pending (R9) |
| §10 | README, API docs, dataset, live URL, scripts and results, report, demo | `README.md`, `docs/` | this report; live URL at the demo |
| §11 | Bonus features | see §10 | 7 of 7 implemented |

## Appendix B — Reproducing the results

| What | Command | Output |
|---|---|---|
| Deploy | `docker compose up --build -d` | running stack |
| Retrieval experiments | `python experiments/run_retrieval_experiments.py` | `experiments/results/` |
| Offline CI gate | `python evaluation/gate.py offline` | pass/fail table |
| End-to-end evaluation | `python evaluation/run_eval.py --name A-baseline` | `evaluation/results/A-baseline/` |
| Load tests | `python loadtest/run_matrix.py --label mock-llm --llm mock` | `loadtest/results/mock-llm/` |
| Fault tests | `python reliability/run_fault_tests.py` | `reliability/results/` |

Step-by-step instructions: [run-guide.md](run-guide.md).

---

*Human review: the reference answers, the generated answers and any statement in this report
about what a policy covers are not authoritative. They need human review before use in
customer communication or as legal, contract or compliance material.*
