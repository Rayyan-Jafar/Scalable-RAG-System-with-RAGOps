# 1. Architecture

This document explains how the system is put together and why. Every diagram is Mermaid,
so it renders on GitHub and stays in version control with the code it describes.

## 1.1 The big picture

Two independently deployable pipelines share one Qdrant cluster and one embedding model:

* the **offline pipeline** turns policy PDFs into vectors (parse → OCR → clean → chunk → embed → index);
* the **online pipeline** turns a question into a cited answer (embed → retrieve → gate → generate).

They never call each other. They agree through two shared contracts in `services/common`:
the Qdrant collection layout (`qdrant_schema.py`) and the embedding model + preprocessing
(`embedder.py`, same model name and dimension in every service, enforced at startup).

```mermaid
flowchart LR
    subgraph Clients
        U["User / API client"]
        L["Locust load test"]
        E["Evaluation runner"]
    end

    subgraph Edge
        GW["Nginx gateway :8080<br/>least_conn LB · rate limit · request IDs"]
    end

    subgraph Online["Online pipeline (stateless, scaled by replicas)"]
        QA["query-api ×N<br/>orchestration · admission control · abstention"]
        EMB["embedding ×N<br/>bge-small-en-v1.5 · BM25 · cross-encoder"]
        RET["retrieval ×N<br/>Qdrant search · hybrid RRF · rerank"]
        GEN["generation ×N<br/>prompt · LLM client · retries · cost"]
    end

    subgraph Offline["Offline pipeline"]
        IAPI["ingestion-api<br/>upload · scan · job status"]
        Q[("Redis<br/>job queue + status")]
        W["ingestion-worker ×N<br/>parse · OCR · chunk · embed · upsert"]
    end

    subgraph Data["Data layer"]
        QD1[("qdrant-node1")]
        QD2[("qdrant-node2")]
        QD3[("qdrant-node3")]
    end

    LLM["External LLM API<br/>(Groq / Gemini / OpenAI)<br/>or mock-llm"]

    U & L & E --> GW
    GW -->|/v1/*| QA
    GW -->|/ingest/*| IAPI
    QA -->|POST /embed| EMB
    QA -->|POST /retrieve| RET
    QA -->|POST /generate| GEN
    RET -->|query_points| QD1 & QD2 & QD3
    RET -.->|POST /rerank| EMB
    GEN -->|chat/completions| LLM
    IAPI -->|LPUSH job| Q
    W -->|BLMOVE job| Q
    W -->|POST /embed| EMB
    W -->|upsert| QD1
    QD1 <-->|Raft + shard replication| QD2
    QD2 <--> QD3
    QD1 <--> QD3
```

### Monitoring plane (deployed independently)

```mermaid
flowchart LR
    subgraph Services
        S1["every service<br/>/metrics + JSON logs on stdout"]
        QDm["Qdrant /metrics"]
        CAD["cAdvisor<br/>container CPU / memory"]
    end
    PROM["Prometheus<br/>DNS service discovery<br/>alert rules"]
    AM["Alertmanager"]
    ALLOY["Grafana Alloy<br/>Docker log discovery"]
    LOKI["Loki"]
    TEMPO["Tempo (bonus)"]
    GRAF["Grafana<br/>5 dashboards"]

    S1 -->|scrape 5s| PROM
    QDm -->|scrape| PROM
    CAD -->|scrape| PROM
    PROM -->|firing alerts| AM
    S1 -->|stdout via docker.sock| ALLOY --> LOKI
    S1 -.->|OTLP spans| TEMPO
    PROM & LOKI & AM & TEMPO --> GRAF
```

## 1.2 Services and responsibilities

| Service | Role | State | Scales by | Key files |
|---|---|---|---|---|
| `gateway` | Single public entry, load balancing, rate limiting, request IDs | none | 1 (can be duplicated behind a cloud LB) | `gateway/nginx.conf` |
| `query-api` | Orchestrates the online pipeline, admission control, abstention, citations | none | replicas | `services/query_api/app/main.py` |
| `embedding` | Hosts the models: dense, sparse (BM25), cross-encoder | none (models baked in image) | replicas | `services/embedding/app/main.py` |
| `retrieval` | Qdrant search, hybrid fusion, reranking, collection stats | none | replicas | `services/retrieval/app/main.py` |
| `generation` | Prompt construction, LLM call, retries, circuit breaker, tokens/cost | none | replicas (LLM rate limit is per key!) | `services/generation/app/*.py` |
| `ingestion-api` | Accepts uploads, enqueues jobs, reports status | none | replicas | `services/ingestion/app/api.py` |
| `ingestion-worker` | Runs the indexing pipeline | none (jobs in Redis) | workers | `services/ingestion/app/worker.py`, `pipeline.py` |
| `qdrant-node1..3` | Vector store, 3 shards × replication factor 2 | **persistent volumes** | nodes, shards, replicas | `docker-compose.yml` |
| `redis` | Ingestion queue + job status (+ caches, bonus) | AOF persisted | 1 | `docker-compose.yml` |
| `mock-llm` | OpenAI-compatible simulated LLM for load and fault tests | none | 1 | `services/mock_llm/app/main.py` |
| monitoring | Prometheus, Alertmanager, Loki, Alloy, cAdvisor, Grafana | volumes | independent | `monitoring/` |

**Why split embedding, retrieval and generation into separate services** (instead of one
"RAG API")? They have completely different resource profiles, and the brief asks for each
to scale on its own:

* embedding is **CPU-bound** (ONNX inference): about 49 ms per query for dense + BM25 on the
  development laptop (measured in the retrieval experiments), memory ~1 GB for three models.
  The cross-encoder is far heavier: about 5 s to rerank 20 candidates of ~512 tokens on the
  same CPU;
* retrieval is **I/O-bound** on Qdrant, tiny CPU and memory;
* generation is **waiting on an external API** for ~0.5–5 s, nearly zero CPU, limited by the
  provider's rate limit, not by our hardware.

Putting them in one process would force us to scale the expensive CPU part just to get more
concurrent LLM waits, or vice versa.

## 1.3 Online request lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant G as Nginx gateway
    participant Q as query-api
    participant E as embedding
    participant R as retrieval
    participant D as Qdrant
    participant Gen as generation
    participant L as LLM API

    C->>G: POST /v1/query {question}
    G->>G: assign X-Request-ID, rate limit, pick least-busy replica
    G->>Q: forward (X-Request-ID)
    Q->>Q: admission control (semaphore, ≤2 s wait, else 503)
    Q->>E: POST /embed kind=query
    E-->>Q: 384-d vector (+ sparse if hybrid)
    Q->>R: POST /retrieve {vector, top_k, mode, rerank}
    R->>D: query_points (filter is_latest=true)
    D-->>R: top-k chunks + payload (doc, page, section)
    opt rerank (bonus)
        R->>E: POST /rerank (cross-encoder)
        E-->>R: scores
    end
    R-->>Q: chunks + max_dense_score
    alt no results, or best score below MIN_RELEVANCE_SCORE
        Q-->>C: abstained=true, reason=low_relevance (no LLM call, no cost)
    else relevant context found
        Q->>Gen: POST /generate {question, chunks}
        Gen->>Gen: build grounded prompt with numbered passages
        Gen->>L: chat/completions (timeout, ≤2 retries, Retry-After)
        alt LLM OK
            L-->>Gen: answer with [n] citations or INSUFFICIENT_CONTEXT
            Gen-->>Q: answer, cited ids, tokens, cost
            Q-->>C: answer + citations (doc, page, section) + timings
        else LLM unavailable after retries / circuit open
            Gen-->>Q: 503 llm_unavailable
            Q-->>C: 503 + most relevant passages (graceful degradation)
        end
    end
```

## 1.4 Offline ingestion lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant U as Uploader / startup scan
    participant A as ingestion-api
    participant RQ as Redis queue
    participant W as ingestion-worker
    participant E as embedding
    participant D as Qdrant

    U->>A: POST /ingest/upload (PDF)
    A->>A: validate type + size, save to shared volume
    A->>RQ: LPUSH job, status=queued
    A-->>U: 202 {job_id}
    W->>RQ: BLMOVE queue → processing:<worker>
    W->>RQ: SET lock:<sha256> NX (one worker per document)
    W->>D: count(doc_hash) == chunk_total ?
    alt already fully indexed
        W->>RQ: status=duplicate, ack
    else new or partially indexed
        W->>W: parse PDF, OCR scanned pages, clean, detect sections
        W->>W: token-aware chunking with overlap
        W->>E: POST /embed (batches of 32, dense + sparse)
        W->>D: upsert points (deterministic ids, wait=true)
        W->>RQ: status=indexed, ack
    end
    Note over W,RQ: transient error → retry with backoff (≤3 attempts) → dead-letter list<br/>invalid file → status=failed with reason, worker keeps running
```

## 1.5 Data model in Qdrant

| Field | Example | Used for |
|---|---|---|
| vector `dense` (384, cosine) | — | semantic search |
| sparse vector `bm25` (IDF modifier) | — | hybrid search (bonus) |
| `doc_id` | `motor-insurance-policy-wording` | citations, filters, evaluation |
| `doc_hash` | sha256 of the file bytes | duplicate detection |
| `source`, `title`, `doc_type` | `Motor-Insurance-Policy-Wording.pdf`, `motor` | citations, filtering |
| `page`, `page_end`, `section` | `2`, `2`, `Exclusions` | citations ("p. 2, Exclusions") |
| `chunk_index`, `chunk_total` | `7`, `19` | completeness check (resume half-indexed docs) |
| `text`, `token_count` | — | prompt context, cost accounting |
| `version`, `is_latest` | `1`, `true` | document versioning (bonus) |
| `chunk_config` | `c512-o51` | provenance of experiments |

Point ids are `uuid5(doc_hash, chunk_config, chunk_index)`: indexing the same content twice
writes the same ids, so duplicates are impossible even when two workers race.

## 1.6 Qdrant cluster: sharding and replication

```mermaid
flowchart TB
    subgraph Collection["collection insurance_policies: shard_number=3, replication_factor=2"]
        direction LR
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
    end
    RET["retrieval (QdrantPool: node1 → node2 → node3 failover)"] --> N1 & N2 & N3
```

(Placement is decided by Qdrant; the picture shows a typical layout.) Each shard lives on two
nodes, so any **one** node can fail and every shard is still readable. Writes use
`write_consistency_factor=1`, so ingestion keeps working too, and Qdrant re-syncs the
returning node. The retrieval service holds a client per node and moves to the next one on a
connection error or 5xx. Persistent named volumes (`qdrant1..3`) keep data across restarts.

## 1.7 Load balancing across replicas

```mermaid
flowchart LR
    subgraph Caller["caller (e.g. query-api)"]
        SC["ServiceClient<br/>resolve 'embedding' every 5 s<br/>round-robin, eject failing replica 10 s<br/>≤2 retries on the next replica"]
    end
    DNS["Docker DNS 127.0.0.11<br/>embedding → 172.18.0.11, .12, .13"]
    E1["embedding-1"]
    E2["embedding-2"]
    E3["embedding-3 ✗ (killed)"]
    SC -- lookup --> DNS
    SC --> E1
    SC --> E2
    SC -. connection refused → ejected .-> E3
```

* **Edge**: Nginx `upstream` with `resolve` re-reads the DNS records, `least_conn` balancing,
  passive health checks (`max_fails=2 fail_timeout=10s`), retry on another replica only when
  the connection failed (never after the request was processed, to avoid paying twice for an
  LLM call).
* **Inside**: client-side load balancing in `ragcommon/http_client.py`. A plain HTTP client
  keeps one pooled keep-alive connection and pins all traffic to one replica; resolving the
  name ourselves spreads load and lets us eject dead replicas immediately. The Kubernetes
  manifests (bonus B4) use headless Services for the same reason, so the same code balances
  across pod IPs there too.

## 1.8 Timeouts, retries and failure handling (summary)

| Hop | Timeout | Retries | On final failure |
|---|---|---|---|
| client → gateway | 90 s read | — | 502/504 |
| gateway → query-api | 2 s connect, 90 s read | 1 other replica if connect fails | 502 |
| query-api admission | 2 s wait for a slot | — | 503 `overloaded` + `Retry-After: 1` |
| query-api → embedding | 5 s | 2 (next replica, backoff + jitter) | 503 `upstream_unavailable` |
| query-api → retrieval | 10 s | 2 | 503 |
| query-api → generation | 60 s | 1, connect errors only | 503 + passages |
| generation → LLM | 3 s connect, 30 s read, 45 s total deadline | 2 for 429/5xx/timeouts, honours `Retry-After` | 503 `llm_unavailable`; circuit opens after 5 consecutive failures for 20 s |
| retrieval → Qdrant | 5 s search | next node (pool) | 503 |
| worker → embedding / Qdrant | 60 s / 10 s | job retried ≤3 times with backoff | dead-letter list |

Details and the reasoning behind each number: [04-scalability-and-deployment.md](04-scalability-and-deployment.md)
and [08-reliability.md](08-reliability.md).
