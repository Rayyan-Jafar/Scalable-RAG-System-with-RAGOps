# 4. Scalability and deployment

How the system is deployed with Docker Compose, how each component scales on its own, and
the reasoning behind resource limits, health checks, timeouts and backpressure. The
Kubernetes variant (bonus) is described in [09-bonus-features.md](09-bonus-features.md).

## 4.1 Deploying

**Prerequisites:** Docker Engine 24+ with the Compose v2 plugin; about 6 GB of free RAM for
the default replica counts; outbound internet for the first build (models are baked into the
images at build time, so containers need no network afterwards except to reach the LLM API).

```bash
cp .env.example .env            # set LLM_API_KEY, or point LLM_BASE_URL at the mock LLM
docker compose up --build -d    # the single deployment command required by the brief
docker compose ps               # every service should become "healthy"
```

What happens on first start:

```mermaid
sequenceDiagram
    autonumber
    participant Q1 as qdrant-node1
    participant Q23 as qdrant-node2/3
    participant R as redis
    participant IA as ingestion-api
    participant W as ingestion-workers
    participant E as embedding
    Q1->>Q1: start as cluster seed (--uri)
    Q23->>Q1: --bootstrap → join Raft consensus
    R->>R: start (AOF persistence)
    IA->>Q1: ensure_collection(shards=3, replication=2)
    IA->>R: startup scan: enqueue every PDF in /data/raw and /data/supplementary
    E->>E: load ONNX models from the image (no download)
    W->>R: BLMOVE jobs → parse, OCR, chunk
    W->>E: embed
    W->>Q1: upsert (Qdrant routes points to shards)
    Note over W: re-running the scan is harmless: already indexed documents are skipped (doc_hash)
```

Check that it works:

```bash
curl -s localhost:8080/health                     # gateway
curl -s localhost:8080/ingest/stats | jq          # chunks per document once indexing finishes
curl -s localhost:8080/v1/query -H 'content-type: application/json' \
     -d '{"question":"Does motor insurance cover flood damage?"}' | jq
```

| URL | What |
|---|---|
| `http://localhost:8080` | public API (gateway); OpenAPI docs at `/docs` |
| `http://localhost:3000` | Grafana (anonymous read-only viewer; admin password from `.env`) |
| `http://localhost:9090` | Prometheus (bound to 127.0.0.1) |
| `http://localhost:9093` | Alertmanager (127.0.0.1) |
| `http://localhost:6333/dashboard` | Qdrant node 1 UI (127.0.0.1) |
| `http://localhost:8090` | mock LLM, fault injection (127.0.0.1) |

Only the gateway and Grafana listen on all interfaces. Everything else is bound to localhost
or is internal to the `ragops-net` network.

## 4.2 Scaling strategy per component

The brief's §5 table maps onto the services like this:

| Brief component | Service(s) | How it scales | Command |
|---|---|---|---|
| Ingestion: multiple workers | `ingestion-worker` (+ `ingestion-api`) | competing consumers on one Redis queue; a per-document lock stops two workers indexing the same file | `--scale ingestion-worker=4` |
| Embedding: model-serving replicas | `embedding` | stateless; the models are in the image; callers balance across replicas | `--scale embedding=4` |
| Vector DB: sharding + replication | `qdrant-node1..3` | 3 shards × replication factor 2; reads served by any replica | add a node and move shards (§4.7) |
| Query API: multiple instances | `query-api` | stateless; Nginx `least_conn` over all replicas | `--scale query-api=4` |
| LLM inference: async processing | `generation` | async I/O (one process holds hundreds of waits); replicas for redundancy | `--scale generation=2` |
| Monitoring: independent deployment | Prometheus, Grafana, Loki, Alloy, Alertmanager | separate containers and volumes; no app service depends on them | — |

```bash
# example: 4 query-api, 4 embedding, 3 workers, without touching anything else
docker compose up -d --scale query-api=4 --scale embedding=4 --scale ingestion-worker=3
```

Default replica counts come from `.env` (`EMBEDDING_REPLICAS`, `QUERY_API_REPLICAS`, …) via
`deploy.replicas`, so `docker compose up` alone starts a redundant system (2 of each by default).

**What limits each tier.** Scaling only helps if it targets the actual bottleneck:

| Tier | Bound by | Adding replicas helps when… | …and stops helping when |
|---|---|---|---|
| embedding | CPU (ONNX) | the host has idle cores | replicas × `ONNX_THREADS` exceeds the physical cores |
| retrieval | Qdrant latency | rarely needed for throughput (thin I/O proxy) | — |
| generation | **LLM provider rate limit** | never for throughput: the limit is per API key, not per replica | at once; you need a higher tier or more keys |
| query-api | concurrency slots (`MAX_INFLIGHT`) | in-flight requests queue at the semaphore | the downstream tiers are saturated |
| Qdrant | CPU and RAM per node | read load is high, since more replicas mean more readers | writes: each write goes to every replica |

The load tests ([07-load-testing.md](07-load-testing.md)) use the mock LLM to measure our own
tiers separately from the provider's rate limit, as the brief requires.

## 4.3 Why replicas need no configuration

Every application service is **stateless**:

* models are baked into the embedding image;
* jobs and job status live in Redis;
* vectors live in Qdrant;
* uploads and the OCR cache are on shared volumes.

A new replica can therefore start, register and take traffic without any configuration.
Three mechanisms make it visible:

1. **Docker DNS.** A service name resolves to the IPs of all its replicas.
2. **Callers.**
   * The Nginx gateway re-resolves `query-api` and `ingestion-api` every 5 s (`resolve`,
     open-source nginx ≥ 1.27.3).
   * Internal callers use `ragcommon.http_client.ServiceClient`. It re-resolves every 5 s,
     round-robins, ejects a failing replica for 10 s and retries on the next one.
3. **Prometheus.** `dns_sd_configs` discover every replica as its own scrape target, so
   per-replica panels and the "replicas up" count update by themselves.

## 4.4 Resource budget

Limits are set in `docker-compose.yml` so that one noisy service cannot starve the rest, and
so that load-test results reflect a known budget:

| Service | CPU limit | Memory limit | Default replicas | Notes |
|---|---|---|---|---|
| embedding | 1.0 | 1500 MB | 2 | three ONNX models (~1 GB resident) |
| retrieval | 0.5 | 512 MB | 2 | |
| generation | 0.5 | 384 MB | 2 | mostly waiting on network |
| query-api | 0.5 | 384 MB | 2 | |
| ingestion-worker | 0.5 | 512 MB | 2 | OCR model + PDF rendering spikes during scans |
| qdrant-node × 3 | 1.0 | 1 GB | 1 each | ~2 MB of vectors for this corpus; headroom for experiments |
| redis | — | `maxmemory 512mb`, `noeviction` | 1 | queue data must never be evicted |

`noeviction` is deliberate. A cache could tolerate eviction, but a job queue cannot: under
memory pressure Redis rejects writes (visible as an error) instead of silently dropping jobs.

## 4.5 Configuration and secrets

* All configuration is environment variables, read by `pydantic-settings` classes (one per
  service, sharing `ragcommon.config.BaseServiceSettings`). `.env.example` documents every
  variable. `.env` is git-ignored and docker-ignored, so secrets never reach an image layer.
* Secrets are `SecretStr` fields and print as `**********` if a settings object is logged.
  `read_secret()` also accepts a Docker/Kubernetes secret file
  (e.g. `/run/secrets/llm_api_key`), so a key can be mounted instead of passed as a variable.
* The JSON log formatter runs `redact()` on every record. It masks API-key patterns
  (`sk-…`, `gsk_…`, `AIza…`, `Bearer …`) and any field whose name looks secret. This guards
  against the classic leak of an upstream error message that echoes the request headers.
* Images run as a non-root user and contain no credentials.

## 4.6 Health checks and start order

Every service exposes two endpoints (from `ragcommon.app.create_app`):

* `GET /health/live`: the process is up. A failure means restart it.
* `GET /health/ready`: the service can do useful work. A failure means don't send it traffic.
  The response body says why.

| Service | Ready when |
|---|---|
| embedding | the models are loaded and the output dimension matches `EMBEDDING_DIM` (a mismatch fails at startup, so a wrong model never serves vectors that don't fit the collection) |
| retrieval | it can talk to the Qdrant pool; reports whether the collection exists |
| generation | settings loaded; reports circuit-breaker state. It deliberately does **not** call the paid LLM on every probe |
| query-api | settings loaded; reports which upstream replicas it currently sees |
| ingestion-api / worker | Redis ping and Qdrant reachable |

The Docker `HEALTHCHECK` in each image probes `/health/ready`. `depends_on: condition:
service_healthy` orders start-up where order matters: Qdrant node 1 before nodes 2 and 3,
Redis before the APIs, embedding before the workers. The services also tolerate a dependency
that is not ready yet: clients retry, and the ingestion API defers collection creation and
logs `collection_init_deferred`. So a restart in any order converges.

## 4.7 Qdrant cluster operations

* **Bootstrap.** Node 1 starts with `--uri` (seed), and nodes 2 and 3 with
  `--bootstrap http://qdrant-node1:6335`. They form a Raft consensus group for cluster
  metadata. Data is not replicated by Raft; shard replicas are.
* **Collection layout.** `shard_number=3, replication_factor=2, write_consistency_factor=1`.
  These values are set once at creation (`ragcommon.qdrant_schema.ensure_collection`, which is
  race-safe if two services start together). Payload indexes are created on `doc_id`,
  `doc_hash`, `source`, `doc_type`, `section` (keyword), `is_latest` (bool), and `page` and
  `version` (integer). They are used for filtering, dedup checks and per-document stats.
* **Node failure.** Every shard has a second copy, so search continues with one node down.
  The retrieval service's `QdrantPool` moves to the next node on connection errors or 5xx.
  With `write_consistency_factor=1`, writes succeed as long as one replica of the target
  shard is alive. When the node returns, Qdrant brings its replicas back up to date.
  Tested in [08-reliability.md](08-reliability.md).
* **Growing the cluster.** Add `qdrant-node4` with `--bootstrap`, then move or replicate
  shards to it through the cluster API (`POST /collections/{name}/cluster` with
  `move_shard` / `replicate_shard`). Read capacity grows with replicas. Write capacity grows
  with shards, but the shard count is fixed at creation, which is why 3 shards were created
  up front rather than 1.
* **Why replication factor 2 and not 3.** Two copies survive any single node failure. That
  is what the brief asks for, and it costs half the extra storage and write traffic of RF=3.

## 4.8 Why these timeouts and retries

The timeout table is in [01-architecture.md §1.8](01-architecture.md#18-timeouts-retries-and-failure-handling-summary).
These rules produced the numbers:

1. **Deadlines shrink inward.** The client waits 90 s, query-api gives generation 60 s, and
   generation gives the LLM 45 s in total including retries. An inner call should never
   outlive the caller waiting for it, or the result is thrown away after it has been paid for.
2. **Fast hops get tight timeouts.** An embedding call takes 10–40 ms, so a 5 s timeout
   only ever fires on a dead or stuck replica, and the retry goes to another one.
3. **Retries are bounded and jittered.** At most 2 retries, with exponential backoff and
   full jitter, so many clients do not retry in lockstep and stampede a recovering service.
4. **Never retry what may already have been paid for.** Generation calls are not retried on
   read timeouts (`retry_on_timeout=False`): the LLM may have processed the request. The
   gateway retries only connection failures (`proxy_next_upstream error`), never a request
   that reached the application.
5. **Respect the provider.** The LLM client honours `Retry-After` on 429. A circuit breaker
   (5 consecutive failures, open for 20 s) stops hammering a provider that is down, and lets
   query-api degrade gracefully at once instead of waiting 45 s per request.

## 4.9 Backpressure

Overload is pushed back to the caller explicitly, rather than turned into unbounded queues
and timeouts:

| Layer | Mechanism | Response |
|---|---|---|
| gateway | `limit_req` 200 r/s per client IP, burst 400 | `429` |
| query-api | semaphore of `MAX_INFLIGHT=32` per replica, waiting at most 2 s for a slot | `503 overloaded`, `Retry-After: 1` |
| embedding | `INFERENCE_CONCURRENCY` per replica (thread pool) | requests wait briefly; the caller's 5 s timeout bounds it |
| ingestion | the Redis queue absorbs bursts; workers pull at their own pace | `202 Accepted`; the backlog shows as `rag_ingestion_queue_depth` with an alert |

A fast `503` with `Retry-After` is better than a slow timeout. The client learns at once,
and the server stops spending resources on requests it cannot finish.

## 4.10 Indexing while serving

Ingestion and querying share only Qdrant:

* Upserts are incremental. New points become searchable when their batch is acknowledged, and
  existing points are never removed during an index run.
* Workers run in their own containers with their own CPU limits, so OCR spikes do not take
  CPU from query handling. The embedding service is shared, but query embeddings are single
  texts and interleave with ingestion batches.
* With document versioning (bonus B7), a new version is written next to the old one and the
  `is_latest` flag is switched only after the new version is complete. Queries filter on
  `is_latest=true`, so they never see a half-indexed version.

The fault test `online_during_ingestion` measures query latency while documents are being
indexed.

## 4.11 Limits of the Compose deployment

* **Single host.** Replicas share one machine's CPU, so scaling beyond the core count only adds
  contention. The load-test results show where that happens.
* **Single Redis and single gateway.** Both are simple and fast, but each is a single point
  of failure. Production would use Redis Sentinel or a managed Redis, and run two gateways
  behind a cloud load balancer. The Kubernetes manifests (bonus) show the multi-node layout.
* **No rolling updates.** `docker compose up -d --build` recreates a service's replicas
  together. Kubernetes Deployments (bonus B4) give rolling updates with readiness gates.
