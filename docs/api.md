# API reference

Everything public goes through the Nginx gateway at **`http://localhost:8080`**
(`GATEWAY_PORT`). Interactive OpenAPI docs for the query service are at
<http://localhost:8080/docs>.

| Method | Path | Service | Purpose |
|---|---|---|---|
| `POST` | `/v1/query` | query-api | Ask a question, get a cited answer or an abstention |
| `GET` | `/v1/config` | query-api | Active retrieval defaults (top-k, mode, rerank, threshold, cache) |
| `POST` | `/ingest/upload` | ingestion-api | Upload a document (PDF / TXT / MD) for indexing |
| `POST` | `/ingest/scan` | ingestion-api | Enqueue every file in a dataset directory |
| `GET` | `/ingest/jobs` | ingestion-api | Recent ingestion jobs and their status |
| `GET` | `/ingest/jobs/{job_id}` | ingestion-api | One job's status and result |
| `GET` | `/ingest/stats` | ingestion-api | Queue depth, dead letters, points and chunks per document |
| `GET` | `/ingest/documents/{doc_id}/versions` | ingestion-api | Stored versions of a document (bonus B7) |
| `DELETE` | `/ingest/documents/{doc_id}` | ingestion-api | Remove a document (all versions) from the index |
| `GET` | `/health` | gateway | Gateway liveness |

Every service also exposes `GET /health/live`, `GET /health/ready` and `GET /metrics` on its
internal port (8000). These are not routed through the gateway.

**Request IDs.** Send `X-Request-ID` to set your own correlation ID; otherwise one is
generated. It comes back in the `X-Request-ID` response header and the `request_id` field, it
is in every log line of every service that handled the request, and it is searchable in
Grafana (Loki) and, with tracing on, in Tempo.

---

## `POST /v1/query`

```bash
curl -s http://localhost:8080/v1/query -H 'Content-Type: application/json' \
  -d '{"question": "Is flood damage covered under the motor policy?"}'
```

**Body**

| field | type | default | notes |
|---|---|---|---|
| `question` | string, 3–2000 chars | required | |
| `top_k` | int 1–20 | `DEFAULT_TOP_K` (5) | passages sent to the LLM |
| `mode` | `"dense"` \| `"hybrid"` | `DEFAULT_MODE` (hybrid) | hybrid = dense + BM25 fused with RRF (B2) |
| `rerank` | bool | `DEFAULT_RERANK` (false) | cross-encoder rerank of 20 candidates (B2) |
| `use_cache` | bool | true | only matters when `CACHE_ENABLED=true` (B1) |
| `collection` | string | configured | override, used by experiments |

**What happens inside one request** (the cache steps apply only with `CACHE_ENABLED=true`):

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant G as Gateway (Nginx)
    participant Q as query-api
    participant R as Redis cache
    participant E as embedding
    participant S as retrieval → Qdrant
    participant L as generation → LLM
    C->>G: POST /v1/query
    G->>Q: least_conn upstream
    Q->>Q: admission control (MAX_INFLIGHT, wait ≤ 2 s, else 503 overloaded)
    Q->>R: exact response cache?
    R-->>Q: hit → return (cache="hit", 0 tokens)
    Q->>R: cached query embedding?
    Q->>E: POST /embed (on miss)
    Q->>R: semantic cache (cosine ≥ 0.97, same numbers)?
    R-->>Q: hit → return (cache="semantic_hit")
    Q->>S: POST /retrieve (top_k, mode, rerank)
    S-->>Q: chunks + max dense cosine
    alt top score < MIN_RELEVANCE_SCORE
        Q-->>C: abstained (low_relevance), LLM not called
    else relevant
        Q->>L: POST /generate (numbered passages)
        L-->>Q: answer with [n] markers, usage, cost
        Q->>R: store response + semantic entry
        Q-->>C: 200 answer + citations + timings
    end
```

**Query parameter** `include_contexts=true` adds the full retrieved passages (`contexts`) to
the response. The evaluation runner uses it; normal clients don't need it.

**200 response**

```json
{
  "request_id": "…",
  "question": "…",
  "answer": "… [1]",
  "abstained": false,
  "abstain_reason": null,
  "citations": [
    {"ref": 1, "doc_id": "motor-insurance-policy-wording", "source": "Motor-Insurance-Policy-Wording.pdf",
     "title": "Motor Insurance Policy Wording", "page": 1, "page_end": 1,
     "section": "Section 1 - Loss Or Damage", "score": 0.0, "snippet": "…"}
  ],
  "contexts": [],
  "retrieval": {"mode": "hybrid", "reranked": false, "returned": 5, "top_score": 0.0, "doc_ids": ["…"]},
  "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0},
  "timings_ms": {"embedding": 0.0, "retrieval": 0.0, "generation": 0.0, "total": 0.0},
  "cache": "miss",
  "config": {"top_k": 5, "mode": "hybrid", "rerank": false, "min_relevance_score": 0.65, "collection": null}
}
```

(Shape only; the numbers are placeholders.)

* `answer` contains `[n]` markers; `citations` lists only the passages the model actually cited.
* `abstained: true` means the system declined to answer. `answer` then holds the standard
  refusal text, and `abstain_reason` says why:
  * `no_results` / `low_relevance`: the best passage scored below `MIN_RELEVANCE_SCORE`.
    The LLM was **not called**, so it costs 0 tokens.
  * `llm_insufficient_context`: passages were retrieved, but the model found no answer in them.
* `cache`: `miss`, `hit` (exact) or `semantic_hit` (B1). On hits `usage` is zero, and a
  semantic hit also carries `cache_similarity`.
* `timings_ms`: per-stage server time (`embedding`, `retrieval`, `rerank`, `generation`,
  `total`).

**Errors**

| status | `error` | meaning | client action |
|---|---|---|---|
| 422 | (FastAPI validation) | bad body (question too short or long, top_k out of range) | fix the request |
| 429 | (from the gateway) | per-client rate limit (200 r/s, burst 400) | back off |
| 503 | `overloaded` | admission control: more than `MAX_INFLIGHT` concurrent queries in this replica | retry after `Retry-After` (1 s) |
| 503 | `generation_unavailable` | the LLM is down or its circuit is open. **Includes `sources`**: the most relevant passages, so the caller still gets something useful | retry after `Retry-After` (5 s) |
| 503 | `upstream_unavailable` | embedding or retrieval unavailable after retries and failover; `target` names the service | retry after `Retry-After` (2 s) |
| 500 | `internal_error` | bug; the `request_id` finds the stack trace in the logs | report it |

---

## `GET /v1/config`

```json
{"top_k": 5, "mode": "hybrid", "rerank": false, "min_relevance_score": 0.65,
 "embedding_model": "BAAI/bge-small-en-v1.5", "cache_enabled": false, "max_inflight": 32}
```

---

## Ingestion

### `POST /ingest/upload` → 202

```bash
curl -s -F file=@Motor-Insurance-Policy-Wording.pdf http://localhost:8080/ingest/upload
# {"job_id": "9f…", "source": "Motor-Insurance-Policy-Wording.pdf", "bytes": 1234567, "status": "queued"}
```

The file is stored on the shared upload volume and a job is queued; a worker indexes it
asynchronously. Errors: `415` unsupported type, `413` larger than `MAX_UPLOAD_MB` (50).

### `POST /ingest/scan` → 202

Body (optional): `{"directory": "/data/raw"}`. Only the configured dataset directories and the
upload directory are allowed (`400` otherwise, `404` if missing). With no body, every
dataset directory is scanned (`/data/raw` and `/data/supplementary`). Returns `{"enqueued": n, "jobs": [...]}`. Already indexed files
finish as `duplicate` (content-hash dedup), so a re-scan is cheap.

### `GET /ingest/jobs/{job_id}`

```json
{"job_id": "9f…", "status": "indexed", "source": "Motor-Insurance-Policy-Wording.pdf",
 "doc_id": "motor-insurance-policy-wording", "chunks": 0, "pages": 3, "version": 1,
 "timings_ms": "{…}", "worker": "…", "attempt": "1"}
```

`status` moves through `queued` → `processing` → one of:

| status | meaning |
|---|---|
| `indexed` | chunks written; `reason` may say `restored_previous_version` / `completed_interrupted_swap` (B7) |
| `duplicate` | identical content already indexed (`content_hash_already_indexed`) |
| `failed` | permanent: `reason` = `corrupt_pdf`, `encrypted_pdf`, `empty_pdf`, `empty_file`, `too_large`, `unsupported_type`, `no_text`, `no_chunks`, `not_found`, `max_attempts_exceeded`, `internal_error` |
| `retrying` | transient failure (embedding or Qdrant down); retried with backoff, then dead-lettered |

Job records are kept for 7 days. Values come from a Redis hash, so numbers are returned as
strings and `timings_ms` as a JSON string.

### `GET /ingest/stats`

```json
{"collection": "insurance_policies", "queue_depth": 0, "dead_letters": 0, "points": 0,
 "status": "green", "documents": {"Motor-Insurance-Policy-Wording.pdf": 0}}
```

`documents` maps each source file to its number of chunks. (`queue_depth` and `dead_letters`
are reported for the Redis backend.)

### `GET /ingest/documents/{doc_id}/versions` (B7)

Newest first: `version`, `doc_hash`, `is_latest`, `ingested_at`, `activated_at`,
`chunk_total`. Returns `404` if the document is unknown.

### `DELETE /ingest/documents/{doc_id}`

Deletes every chunk (all versions) of the document and invalidates the query cache.
Returns `{"deleted": <points>, "doc_id": …}`, or `404` if nothing matched.

---

## Internal service APIs (not exposed by the gateway)

| service | endpoint | used by |
|---|---|---|
| embedding | `POST /embed` `{"texts": [...], "kind": "query"\|"passage", "dense": true, "sparse": false}` | query-api, ingestion-worker |
| embedding | `POST /rerank` `{"query": "...", "documents": [...]}` | retrieval |
| retrieval | `POST /retrieve` `{query, dense_vector, sparse_vector, top_k, mode, rerank, rerank_candidates, collection}` | query-api |
| generation | `POST /generate` `{question, contexts}` | query-api |
| mock-llm | `POST /v1/chat/completions` (OpenAI-compatible); `POST/GET /admin/fault` (fault injection) | generation, reliability tests |

The mock LLM's admin port is published on `127.0.0.1:8090` only, for the fault-injection
scripts.
