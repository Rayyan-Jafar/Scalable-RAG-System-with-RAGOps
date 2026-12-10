# Execution Plan — Scalable RAG System with RAGOps

This is the working plan for Assignment 03. Each phase lists what it delivers, which part of
the assignment brief it covers (§ = section of the PDF), and the files it produces. The
**Status** column is updated as work progresses; see [progress-log.md](progress-log.md) for
the dated record of what was actually done and verified.

## Guiding decisions (summary)

| Decision | Choice | Why (short) |
|---|---|---|
| Language / API | Python 3.13, FastAPI, one Uvicorn process per container | Scale by replicas, not in-process workers: metrics stay per-process and simple |
| Embedding model | `BAAI/bge-small-en-v1.5` (384-d) via **FastEmbed** (ONNX) | Open-source, strong retrieval quality for its size, CPU-friendly, no PyTorch (images ~5x smaller) |
| Sparse model (hybrid) | `Qdrant/bm25` via FastEmbed | Same library; Qdrant applies IDF server-side |
| Reranker (bonus) | `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder via FastEmbed | Small, CPU-friendly |
| LLM | Any **OpenAI-compatible** endpoint (Groq default; Gemini/OpenAI work by env change) | No vendor lock-in; mock LLM speaks the same protocol |
| Vector DB | Qdrant **3-node cluster**, 3 shards × replication factor 2 | Brief §5.1 asks for sharding + replication + node-failure tolerance |
| Internal load balancing | Client-side, DNS-based round-robin with failover (shared lib) + Nginx at the edge | Works with `docker compose --scale` and with Kubernetes Services; no extra hop/SPOF internally |
| Job queue (core) | Redis list (BRPOPLPUSH-style reliable queue) | Redis is in the brief's tech table; RabbitMQ is kept for the bonus phase |
| Logs | JSON to stdout → Grafana Alloy → Loki | Promtail is end-of-life; Alloy is its replacement |
| Metrics | prometheus_client in every service, Prometheus DNS service discovery for replicas, cAdvisor | Replicas are discovered automatically when scaled |
| Evaluation | Ragas (LLM-judge metrics) + our own retrieval metrics (hit-rate@k, MRR) and abstention accuracy | Retrieval metrics are cheap, deterministic and need no LLM |
| Diagrams | Mermaid in Markdown | Renders natively on GitHub, versioned with the code |

## Phases

| # | Phase | Brief § | Key outputs | Status |
|---|---|---|---|---|
| 0 | **Plan, repo skeleton, dataset acquisition** | §4, §10 | this plan, folder layout, `data/raw/*.pdf`, dataset manifest with SHA-256 | Done |
| 1 | **Shared library** (`services/common`) | §5.1, §6.1 | config, JSON logging with request IDs + secret redaction, Prometheus middleware, resilient HTTP client (timeouts, bounded retries, replica failover), health endpoints | Done |
| 2 | **Offline pipeline** — ingestion service + workers | §3.1, §9 | PDF parsing & cleaning, section detection, token-based chunking with overlap, content-hash dedup, Redis job queue, failure handling, metrics | Done (code + unit tests) |
| 3 | **Model service** — embedding | §3, §5 | `/embed` (dense + sparse), batch limits, metrics; model baked into the image | Code done |
| 4 | **Online pipeline** — retrieval, generation, query API | §3.2 | Qdrant search service, prompt construction + LLM client with retries/cost/tokens, orchestrator with abstention gate and citations, backpressure | Code done |
| 5 | **Mock LLM** | §8, §9 | OpenAI-compatible simulated endpoint with latency + failure injection | Code done |
| 6 | **Containerization & orchestration** | §5, §5.1, §10 | Dockerfiles, `docker-compose.yml`, Qdrant cluster, Nginx gateway, secrets via `.env`, health checks, replicas | Written (not run: no Docker here) |
| 7 | **Observability** | §6, §6.1 | Prometheus config + alert rules (≥3), Alertmanager, Loki + Alloy, Grafana datasources + dashboards (RAG overview, ingestion, Qdrant, resources, logs) | Written (not run: no Docker here) |
| 8 | **Evaluation dataset** | §4.1, §7.1 | ≥50 questions in the six required categories, reference answers, source references (doc/page) | Done (66 questions) |
| 9 | **Automated RAG evaluation + experiments** | §7, §7.2 | parallel evaluation runner, Ragas metrics, abstention scoring, experiment runner (chunk size, overlap, top-k, reranking), result tables | Retrieval experiments, threshold calibration and CI baseline **run** (hybrid adopted, threshold 0.65); Ragas pending an LLM key |
| 10 | **Load testing** | §8 | Locust scenarios (1/10/25/50/100 users), replica matrix (1/2/4) runner, resource sampling, comparative graphs; mock vs real LLM reported separately | Code done; runs need Docker |
| 11 | **Reliability & fault-tolerance tests** | §9 | scripted scenarios for every row of the §9 table with expected vs observed behaviour | Code done; runs need Docker |
| 12 | **Core documentation** | §10 | README (install, deploy, API), architecture + workflow diagrams, engineering explainers, technical report | Done (README, docs 00–09, API, report, demo runbook) |
| B1 | Bonus: Redis caching | §11 | embedding cache, response cache, semantic cache, index-epoch invalidation | Done (code + unit tests) |
| B2 | Bonus: Hybrid search + reranking | §11 | dense + BM25 with RRF fusion, cross-encoder rerank | Code done; measured in the retrieval experiments |
| B3 | Bonus: Async ingestion with RabbitMQ | §11 | queue backend switch, durable queue, ack/nack, DLQ | Done (code + unit tests; broker run needs Docker) |
| B4 | Bonus: Kubernetes + HPA | §11 | manifests (kustomize), HPA on CPU, StatefulSet for Qdrant, PDBs, KEDA option | Written (YAML-parsed; schema check in CI; not run on a cluster) |
| B5 | Bonus: OpenTelemetry + Tempo | §11 | traces across services, Tempo datasource, logs↔traces link | Done (code + test; Tempo run needs Docker) |
| B6 | Bonus: CI/CD with RAG regression gate | §11 | GitHub Actions: lint, tests, image build, evaluation gate vs baseline | Written (workflow not run on GitHub yet) |
| B7 | Bonus: Document versioning + incremental indexing | §11 | per-source versions, `is_latest` flag, atomic swap, stale-version cleanup | Done (code + tests on local-mode Qdrant) |

## Environment constraints discovered at start (2026-12-09)

- **Docker is not installed on the development machine.** All Docker/Compose artifacts are
  written and statically checked, and the Python services are run and tested natively, but
  `docker compose up --build -d`, the replica-scaling load tests and the container
  fault-injection tests have to be executed on a machine with Docker. Each such step has a
  one-command script so the results can be reproduced and dropped into the report.
- **No LLM API key is configured.** Anything that needs a real LLM (end-to-end answers,
  Ragas LLM-judge metrics) is scripted and documented but must be run once a key is put in
  `.env`. Retrieval-quality experiments (hit-rate@k, MRR) need no LLM and are run locally.
- No numbers in the report are invented. Where a measurement has not been run yet, the
  report says so and names the script that produces it.

## Definition of done (per brief §10)

- [ ] `docker compose up --build -d` brings up the full stack after copying `.env.example` to `.env`
- [ ] Source, architecture diagram, Dockerfiles, Compose file in the repository
- [ ] README: installation, deployment, API documentation, dataset, evaluation questions with reference answers
- [ ] Grafana dashboards + Loki logs, with an optional public tunnel for a live URL
- [ ] Load-test scripts + results; evaluation scripts + results
- [ ] Technical report: architecture, experiments, bottlenecks, limitations, improvements
