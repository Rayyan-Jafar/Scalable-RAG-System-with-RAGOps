# Live demonstration runbook

A 15-minute script for the live demonstration the brief asks for. Each step shows one
engineering property (scaling, failover, observability, quality controls) with commands that
can be pasted as they are. Keep Grafana (<http://localhost:3000>, **RAG Overview** dashboard)
open on a second screen; most steps have a visible effect there.

**Before the demo:** `docker compose up --build -d`, wait until `docker compose ps` shows
every service healthy and `curl -s localhost:8080/ingest/stats` lists all 9 documents. Set
`LLM_API_KEY` in `.env` for real answers. With the mock LLM, answers are canned sentences
taken from the top passage, which is fine for the infrastructure steps.

A helper for the steps below:

```bash
ask() { curl -s localhost:8080/v1/query -H 'Content-Type: application/json' \
          -d "{\"question\": \"$1\"}" | jq '{answer, abstained, abstain_reason, citations: [.citations[] | {source, page, section}], usage, timings_ms}'; }
```

## 1. Answers with citations (≈2 min)

```bash
ask "Does international travel insurance cover medical emergencies?"           # simple, cited
ask "Which documents are needed for a domestic air travel claim for lost baggage?"
ask "Compare the claim procedures for motor and travel insurance."             # cross-document
ask "What is excluded under the personal accident policy?"                     # exclusions
```

Point out: `[n]` markers map to `citations` (document, page, section); the per-stage
`timings_ms`; the tokens and cost in `usage`.

## 2. It knows when not to answer (≈1 min)

```bash
ask "What is the capital of France?"                                           # irrelevant
ask "What is the premium for a 2024 Honda Civic comprehensive cover?"          # unanswerable
```

Both abstain. An off-topic question is stopped by the retrieval gate
(`abstain_reason: low_relevance`, **0 tokens**, the LLM is never called). An insurance
question the documents don't answer can score above the gate, because it shares vocabulary
with the policies. It then reaches the LLM, which declines (`llm_insufficient_context`).
Which path each evaluation question takes is measured in doc 06. Grafana: *Abstentions by
reason*.

## 3. Independent scaling (≈2 min)

```bash
docker compose up -d --scale embedding=4 --scale query-api=3
for i in $(seq 40); do ask "Is flood damage covered under the motor policy?" >/dev/null & done; wait
```

Grafana: *Requests per replica — embedding*. The new replicas take traffic within seconds, with
no config change and no restart of the callers (DNS-based discovery, see doc 04 §4.3).

## 4. Failure of a model replica (≈2 min)

```bash
docker kill $(docker ps -qf name=ragops-embedding | head -1)
for i in $(seq 20); do ask "What is the geographical coverage of the domestic air travel policy?" | jq -c .abstained; done
```

Every query still succeeds. Grafana: *Upstream retries / replica ejections* shows the dead replica ejected
after its first failure. `docker compose up -d` brings the replica back (Compose
`restart: unless-stopped` also restarts it).

## 5. Failure of a Qdrant node (≈2 min)

```bash
docker stop ragops-qdrant-node2-1
ask "How long does a travel insurance reimbursement claim take?"
docker start ragops-qdrant-node2-1
```

Answers keep coming: every shard has a replica on another node (3 shards × RF 2).
Prometheus/Alertmanager: **QdrantNodeDown** fires after 30 s and resolves on restart.
Grafana (**Qdrant** dashboard): *Nodes up* drops to 2.

## 6. LLM provider down: graceful degradation (≈2 min)

Works with the mock LLM (`LLM_BASE_URL=http://mock-llm:8000/v1`):

```bash
curl -s -X POST localhost:8090/admin/fault -H 'Content-Type: application/json' -d '{"mode": "error", "rate": 1.0}'
curl -s localhost:8080/v1/query -H 'Content-Type: application/json' -d '{"question":"Is theft covered under home insurance?"}' | jq '{error, detail, sources}'
curl -s -X POST localhost:8090/admin/fault -H 'Content-Type: application/json' -d '{"mode": "none"}'
```

The API returns `503 generation_unavailable` **with the relevant passages** (`sources`) and
`Retry-After`. After 5 consecutive failures the circuit breaker opens and requests fail fast
instead of waiting. Grafana: *LLM failures & retries*. Alert: **LLMApiFailures**.

## 7. Ingestion: duplicates and bad files (≈2 min)

```bash
curl -s -F file=@data/raw/Motor-Insurance-Policy-Wording.pdf localhost:8080/ingest/upload | jq -r .job_id   # → duplicate
printf 'not a pdf' > /tmp/broken.pdf && curl -s -F file=@/tmp/broken.pdf localhost:8080/ingest/upload | jq -r .job_id
curl -s localhost:8080/ingest/jobs | jq '.jobs[:2][] | {source, status, reason}'
```

The first finishes as `duplicate` (content hash); nothing is re-embedded. The second fails as
`corrupt_pdf`, is not retried, and is counted in *Failures by reason* (**Ingestion**
dashboard). Queries are
unaffected the whole time.

## 8. Logs and traceability (≈1 min)

Copy a `request_id` from any response. Grafana → **Logs** dashboard → paste it into the
`request_id` filter of *Logs (filter by service, request_id, text)*: the same request appears in the gateway, query-api, embedding, retrieval and
generation logs. With tracing on (bonus B5), `trace_id` links to the full trace in Tempo.

## 9. Load test (optional, ≈2 min)

```bash
locust -f loadtest/locustfile.py --headless -u 25 -r 5 -t 60s --host http://localhost:8080
```

Watch throughput, P95 and in-flight requests on the Overview dashboard. The full
1/2/4-replica matrix is `python loadtest/run_matrix.py --label demo --llm mock` (doc 07).

## Reset

```bash
docker compose up -d --scale embedding=2 --scale query-api=2
curl -s -X POST localhost:8090/admin/fault -H 'Content-Type: application/json' -d '{"mode": "none"}'
```
