"""Prometheus metric definitions shared by all services.

Naming follows Prometheus conventions (``_total`` for counters, ``_seconds`` for
durations). Labels are kept low-cardinality: route templates, never raw paths or IDs.

Latency histograms use explicit buckets that cover both the fast in-cluster calls
(milliseconds) and LLM calls (seconds), so P50/P95/P99 can be computed with
``histogram_quantile`` in Grafana.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 60.0)

# --- HTTP server side (every service, via middleware) ---------------------------------
HTTP_REQUESTS = Counter(
    "rag_http_requests_total", "HTTP requests handled", ["service", "method", "route", "status"]
)
HTTP_LATENCY = Histogram(
    "rag_http_request_duration_seconds", "HTTP request latency", ["service", "method", "route"],
    buckets=LATENCY_BUCKETS,
)
HTTP_IN_FLIGHT = Gauge("rag_http_requests_in_flight", "Requests currently being processed", ["service"])

# --- HTTP client side (service-to-service calls) --------------------------------------
UPSTREAM_REQUESTS = Counter(
    "rag_upstream_requests_total", "Calls to other services", ["service", "target", "outcome"]
)
UPSTREAM_RETRIES = Counter("rag_upstream_retries_total", "Retried upstream calls", ["service", "target", "reason"])
UPSTREAM_LATENCY = Histogram(
    "rag_upstream_request_duration_seconds", "Upstream call latency (single attempt)", ["service", "target"],
    buckets=LATENCY_BUCKETS,
)
UPSTREAM_EJECTED = Counter(
    "rag_upstream_ejections_total", "Replica temporarily removed from rotation after a failure", ["service", "target"]
)

# --- Online pipeline stages (query-api) -----------------------------------------------
STAGE_LATENCY = Histogram(
    "rag_stage_duration_seconds", "Latency of each RAG stage", ["stage"], buckets=LATENCY_BUCKETS
)
QUERY_LATENCY = Histogram(
    "rag_query_duration_seconds", "End-to-end query latency", ["outcome"], buckets=LATENCY_BUCKETS
)
QUERIES = Counter("rag_queries_total", "Queries processed", ["outcome"])  # answered|abstained|error|rejected
ABSTENTIONS = Counter("rag_abstentions_total", "Abstained answers", ["reason"])
RETRIEVAL_TOP_SCORE = Histogram(
    "rag_retrieval_top_score", "Similarity score of the best retrieved chunk",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0),
)
RETRIEVAL_RESULTS = Histogram(
    "rag_retrieval_results", "Chunks returned per retrieval", buckets=(0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 50)
)
CACHE_EVENTS = Counter("rag_cache_events_total", "Cache lookups", ["cache", "result"])  # hit|miss|error

# --- Embedding service ----------------------------------------------------------------
EMBED_LATENCY = Histogram(
    "rag_embedding_inference_seconds", "Model inference time per batch", ["model", "kind"], buckets=LATENCY_BUCKETS
)
EMBED_TEXTS = Counter("rag_embedding_texts_total", "Texts embedded", ["model", "kind"])
EMBED_BATCH = Histogram("rag_embedding_batch_size", "Texts per embedding request", buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256))

# --- Retrieval service ----------------------------------------------------------------
QDRANT_LATENCY = Histogram(
    "rag_qdrant_query_seconds", "Qdrant query latency as seen by the retrieval service", ["mode"],
    buckets=LATENCY_BUCKETS,
)
QDRANT_POINTS = Gauge("rag_qdrant_collection_points", "Points in the collection", ["collection"])
QDRANT_SEGMENTS = Gauge("rag_qdrant_collection_segments", "Segments in the collection", ["collection"])
QDRANT_STATUS = Gauge("rag_qdrant_collection_green", "1 if collection status is green", ["collection"])

# --- Generation service ---------------------------------------------------------------
LLM_LATENCY = Histogram(
    "rag_llm_request_seconds", "LLM API latency (successful attempt)", ["provider", "model"], buckets=LATENCY_BUCKETS
)
LLM_TOKENS = Counter("rag_llm_tokens_total", "LLM tokens consumed", ["model", "type"])  # prompt|completion
LLM_COST = Counter("rag_llm_cost_usd_total", "Estimated LLM spend in USD", ["model"])
LLM_ERRORS = Counter("rag_llm_errors_total", "LLM API failures", ["model", "reason"])
LLM_RETRIES = Counter("rag_llm_retries_total", "LLM API retries", ["model", "reason"])
# From the provider's x-ratelimit-* response headers (Groq/OpenAI): the *measured* quota left,
# so load tests can show the external limit instead of guessing it from documentation.
LLM_RATELIMIT_REMAINING = Gauge("rag_llm_ratelimit_remaining", "Provider rate-limit quota remaining",
                                ["model", "kind"])
LLM_RATELIMIT_LIMIT = Gauge("rag_llm_ratelimit_limit", "Provider rate-limit quota", ["model", "kind"])

# --- Ingestion ------------------------------------------------------------------------
INGEST_DOCS = Counter("rag_ingestion_documents_total", "Documents processed", ["status"])  # indexed|duplicate|failed
INGEST_CHUNKS = Counter("rag_ingestion_chunks_total", "Chunks indexed")
INGEST_FAILURES = Counter("rag_ingestion_failures_total", "Ingestion failures", ["reason"])
INGEST_LATENCY = Histogram(
    "rag_ingestion_document_seconds", "Time to fully index one document", ["stage"], buckets=LATENCY_BUCKETS
)
INGEST_QUEUE_DEPTH = Gauge("rag_ingestion_queue_depth", "Jobs waiting in the ingestion queue")
INGEST_IN_PROGRESS = Gauge("rag_ingestion_jobs_in_progress", "Jobs being processed by this worker")
