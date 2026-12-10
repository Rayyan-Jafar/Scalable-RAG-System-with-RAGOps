# 5. Observability: metrics, logs, alerts, dashboards

The brief (§6) asks for request throughput, latency percentiles, per-stage latency, error
rate, CPU/memory, token usage, ingestion throughput, vector-DB stats and cost; centralised
structured logs with request IDs; and at least three alerts. This document shows where each
one comes from.

## 5.1 The monitoring plane

```mermaid
flowchart LR
    subgraph Apps["application services (every replica)"]
        A1["/metrics<br/>prometheus_client"]
        A2["stdout<br/>one JSON object per line"]
    end
    subgraph Infra
        QD["Qdrant /metrics<br/>(each node)"]
        CA["cAdvisor<br/>container CPU/mem/net"]
        RE["redis_exporter"]
    end
    P["Prometheus<br/>DNS service discovery<br/>scrape every 10 s"]
    AM["Alertmanager"]
    AL["Grafana Alloy<br/>Docker log discovery"]
    L["Loki"]
    G["Grafana<br/>5 provisioned dashboards"]

    A1 --> P
    QD --> P
    CA --> P
    RE --> P
    P -- "alert rules" --> AM
    A2 --> AL --> L
    P --> G
    L --> G
    AM --> G
```

The monitoring stack is deployed separately from the application (its own containers and
volumes). No application service depends on it, so if Prometheus or Loki goes down, queries
still work.

## 5.2 Metrics

All application metrics are defined once in `services/common/ragcommon/metrics.py`, so every
service uses the same names and labels. A raw ASGI middleware (`ragcommon/middleware.py`)
records the HTTP metrics. It labels requests by **route template** (`/ingest/jobs/{job_id}`),
never the raw path, so label cardinality stays bounded.

| Brief requirement | Metric(s) | Where measured |
|---|---|---|
| Request throughput | `rag_http_requests_total{service,route,method,status}` | middleware, every service |
| P50 / P95 / P99 latency | `rag_query_duration_seconds{outcome}` (end to end, by outcome) and `rag_http_request_duration_seconds` | query-api, middleware |
| Embedding / retrieval / generation latency | `rag_stage_duration_seconds{stage}` with stage = `embedding`, `retrieval`, `generation`, `total` | query-api (as experienced by the user) |
| …and inside each service | `rag_embedding_inference_seconds`, `rag_qdrant_query_seconds`, `rag_llm_request_seconds` | embedding, retrieval, generation |
| Error rate | `status=~"5.."` share of `rag_http_requests_total`; `rag_queries_total{outcome="error"}`; `rag_llm_errors_total{reason}` | |
| CPU and memory | cAdvisor `container_cpu_usage_seconds_total`, `container_memory_working_set_bytes`; plus `process_cpu_seconds_total`, `process_resident_memory_bytes` per replica | cAdvisor, prometheus_client |
| Token usage | `rag_llm_tokens_total{model,type=prompt|completion}` | generation |
| Ingestion throughput | `rag_ingestion_chunks_total`, `rag_ingestion_documents_total{status}`, `rag_ingestion_document_seconds{stage}` | workers |
| Vector DB statistics | `rag_qdrant_collection_points`, `…_segments`, `…_green` (polled by retrieval), plus Qdrant's own `/metrics` per node | retrieval, Qdrant |
| Cost per request | `rag_llm_cost_usd_total{model}` ÷ answered queries | generation (prices from env) |

Signals added beyond the brief, because they explain *why* something is slow or wrong:

* `rag_retrieval_top_score`: distribution of the best similarity score per query. A shift
  means the index or the query mix changed. It is also the signal behind the abstention
  threshold.
* `rag_abstentions_total{reason}`: `low_relevance`, `no_results` or `llm_insufficient_context`.
* `rag_upstream_requests_total` / `…_retries_total` / `…_ejections_total`: client-side load
  balancing at work, showing which replica got ejected and how often calls were retried.
* `rag_http_requests_in_flight`, and admission-control rejections (`status="503"` on
  `/v1/query`), for backpressure.
* `rag_cache_events_total{cache,result}`: hit ratio of the bonus Redis cache.
* `rag_llm_ratelimit_remaining{model,kind}` / `rag_llm_ratelimit_limit`: taken from the
  provider's `x-ratelimit-*` response headers, so the external rate limit is *measured* during
  load tests rather than copied from documentation (on Groq, `requests` is the daily quota and
  `tokens` is tokens per minute).
* `rag_ingestion_queue_depth`, `rag_ingestion_jobs_in_progress`, and
  `rag_ingestion_failures_total{reason}` (`corrupt_pdf`, `no_text`, `embedding_unavailable`, …).

**Histogram buckets** are chosen per signal rather than left at defaults. Embedding needs
millisecond resolution; end-to-end queries need buckets up to 30–60 s. A bad bucket layout
makes P99 meaningless.

**Cost** is an estimate: tokens reported by the provider (or estimated at 4 characters per
token if the provider omits usage) × `LLM_PRICE_INPUT_PER_MTOK` / `LLM_PRICE_OUTPUT_PER_MTOK`.
Abstained queries cost 0 because the retrieval gate stops them before the LLM.

### Prometheus scraping

`monitoring/prometheus/prometheus.yml`:

* `dns_sd_configs` (A records) for every application service, refreshed every 10 s. Each
  replica is a separate target (`instance` = container IP), so scaling needs no Prometheus
  change, and `up` counts healthy replicas per service.
* Static targets for the three Qdrant nodes, cAdvisor and redis_exporter.
* `--web.enable-lifecycle` allows reloading rules without a restart (`POST /-/reload`).

## 5.3 Structured logs

Every service logs **one JSON object per line** to stdout (`ragcommon/logging.py`):

```json
{"ts": "2026-12-09T10:41:07.512Z", "level": "INFO", "service": "query-api",
 "logger": "query_api", "msg": "query_completed", "request_id": "6f1c0b9e4d2a4c55",
 "outcome": "answered", "question_chars": 44, "question_hash": "3b1f0c9a27de",
 "top_score": 0.781, "doc_ids": ["motor-insurance-policy-wording"], "cited": [1, 3],
 "prompt_tokens": 1630, "completion_tokens": 142, "cost_usd": 0.000093,
 "timings_ms": {"embedding": 21.4, "retrieval": 38.9, "generation": 1771.0, "total": 1843.2}}
```

(An illustrative record: the field names are the real ones, the values are an example.)

* **Request IDs.** The gateway assigns `X-Request-ID`, or keeps a valid one sent by the
  client. The middleware puts it into a `ContextVar`, and the shared HTTP client forwards it
  on every internal call. So one ID ties together the gateway access log and the query-api,
  embedding, retrieval and generation logs for that request. It is also returned to the
  client in the response header and body.
* **Questions are not logged verbatim** at INFO. Logs record the question length and a hash,
  and the answer is not logged. Policy questions can contain personal details, and the logs
  do not need them to debug the pipeline.
* **No credentials.** `redact()` masks key-shaped strings (`sk-…`, `gsk_…`, `AIza…`,
  `Bearer …`) anywhere in a record, and any field *named* like a credential (`api_key`,
  `authorization`, `password`, `secret`, `…_token`). Counters such as `prompt_tokens` are
  deliberately kept: an earlier pattern also masked them, which a unit test now prevents.
* **Access logs** are emitted by the middleware (method, route, status, duration), not by
  Uvicorn, so they are JSON and carry the request ID.

### Shipping to Loki

Grafana Alloy (the replacement for the end-of-life Promtail) discovers containers of the
`ragops` Compose project through the Docker socket. It labels each stream with `service` and
`container`, parses the JSON, and promotes **only `level`** to a label. `request_id` is
attached as structured metadata. A label per request ID would create one Loki stream per
request and blow up the index.

Useful LogQL:

```logql
{stack="ragops"} | json | request_id="6f1c0b9e4d2a4c55"          # one request across all services
{service="generation"} | json | level="ERROR"                     # LLM failures
{service="ingestion-worker"} | json | msg="ingest_failed"         # why a document failed
sum by (service) (count_over_time({stack="ragops", level="ERROR"}[5m]))
```

Grafana's Loki datasource has a derived field on `request_id`, so a click in a log line
opens all logs for that request.

## 5.4 Alerts

Rules are in `monitoring/prometheus/alerts.yml` and routed by Alertmanager. The brief asks
for three (latency, error rate, unavailability). There are ten, because each one maps to a
distinct operator action:

| Alert | Expression (simplified) | For | Severity | Action it prompts |
|---|---|---|---|---|
| **ServiceDown** | `up{job=~"query-api|embedding|…"} == 0` | 30 s | critical | a replica died; others carry the traffic; check the container |
| **ServiceHasNoHealthyReplicas** | `sum by (job)(up) == 0` | 15 s | critical | the online pipeline is unavailable |
| **QdrantNodeDown** | `up{job="qdrant"} == 0` | 30 s | critical | still serving from replicas, but no redundancy left |
| **HighQueryLatencyP95** | P95 of `rag_query_duration_seconds{outcome="answered"}` > 8 s | 2 m | warning | check the stage breakdown: LLM, embedding saturation, Qdrant |
| **HighEmbeddingLatency** | P95 embedding stage > 1 s | 2 m | warning | scale `embedding` |
| **HighErrorRate** | 5xx share of `/v1/query` > 5 % | 2 m | critical | look at logs by `request_id` |
| **LLMApiFailures** | `rate(rag_llm_errors_total) > 0.05/s` by reason | 1 m | warning | `rate_limited` means quota; `auth` means a bad key |
| **IngestionFailures** | `increase(rag_ingestion_failures_total[10m]) > 0` | — | warning | inspect the failed document |
| **IngestionBacklog** | queue depth > 50 | 5 m | warning | scale `ingestion-worker` |
| **HighAbstentionRate** | > 50 % of queries abstain | 15 m | warning | empty index, wrong collection, or threshold too strict |

**Why the thresholds.**

* *8 s latency:* a real LLM answer takes about 1–4 s end to end, so a P95 above 8 s means
  requests are queueing or the provider is degraded. A tighter limit would fire on normal
  provider variance.
* *5 % errors:* well above the background rate (a single replica restart produces a few
  retried calls, not user-visible errors) and low enough to catch a broken dependency.
* *Windows (`for:`):* the windows stop one slow scrape or one restart from paging anyone.

`ServiceDown` uses DNS-discovered targets, so scaling a service down removes its targets
rather than firing alerts.

Alertmanager groups by `alertname` and `job`, and sends critical alerts on a shorter repeat
interval. The receiver in the repository is a placeholder. A real webhook, Slack or e-mail
receiver needs a URL or password, which belongs in a secret file, not in the committed
config.

## 5.5 Dashboards

Dashboards are generated by `monitoring/grafana/build_dashboards.py`, so panels stay
consistent and reviewable, and are provisioned read-only from
`monitoring/grafana/dashboards/`. Regenerate them with `python monitoring/grafana/build_dashboards.py`.

| Dashboard | Panels | Answers the question |
|---|---|---|
| **RAG Overview** (home) | 28 | Is the online pipeline healthy? Throughput, error rate, P50/P95/P99, abstention rate, stage latency, outcomes, status codes, tokens, cost (per hour and per answered query), provider quota remaining, cache hit ratio, top-score distribution, abstentions by reason, healthy replicas, requests per replica (load balancing), in-flight requests, retries/ejections, admission-control rejections |
| **Ingestion** | 13 | Is indexing keeping up? Documents indexed / duplicates / failures, chunks, queue depth, active workers, chunks/s and documents/s, per-stage document latency, failures by reason, jobs per worker, embedding load during ingestion, ingestion logs |
| **Qdrant** | 12 | Is the vector store healthy? Points, vectors, nodes up, collection status, segments, estimated storage × RF, search latency seen by retrieval, REST latency/requests/memory per node, peers per node, failed responses |
| **Resources** | 6 | Where are CPU and memory going? Per-service CPU (cores), memory working set, network, CPU throttling (limit reached), per-replica process CPU/RSS |
| **Logs** | 4 | What happened? Log volume by level, searchable log stream (service, request_id, text), errors and warnings, LLM failures |

**CPU throttling** is on the Resources dashboard because a throttled container looks like a
slow service. If latency rises while CPU is flat at the limit, the limit is the bottleneck,
not the code.

## 5.6 Live URL

Grafana runs with read-only anonymous access (`Viewer`) so the dashboards can be shared as
a link. A public URL without a cloud account:

```bash
docker compose --profile tunnel up -d tunnel
docker compose logs tunnel | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'
```

The quick-tunnel URL changes on every start and exposes only Grafana. Admin access still
needs the password from `.env`. Turn anonymous access off with `GRAFANA_ANONYMOUS=false`.
