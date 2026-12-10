# Progress log

Dated record of what was done, what was verified and what was found along the way.
"Verified" means actually executed on the development machine, not just written.

## 2026-12-09

### Phase 0 — plan, skeleton, dataset
- Execution plan written ([00-execution-plan.md](00-execution-plan.md)).
- Downloaded the 5 policy wordings from `ublinsurers.com/media/policy-wordings` into `data/raw/`
  (the page lists exactly five PDFs). Also downloaded the claim-procedure PDFs from
  `/media/claim-procedures` into `data/supplementary/` — **not** part of the core snapshot, used to
  demonstrate indexing new documents while the system is online.
- **Finding:** Home (14 pp), Motor (3 pp) and Personal Accident (3 pp) wordings are *scanned images
  with no text layer*. OCR therefore became a required pipeline stage (RapidOCR/ONNX, cached per page).
- **Finding:** the Domestic Air Travel PDF carries a PDF-editor trial watermark line on 4 of 19 pages and
  two Urdu complaint-procedure pages whose text extracts as scrambled RTL glyphs. The parser now strips
  the watermark and drops non-Latin paragraphs.
- **Finding:** two of the supplementary downloads (Health, Travel claim procedures) were truncated by the
  slow connection; to be re-fetched.

### Phases 1–7 — code written
- Shared library `ragcommon`: JSON logging with request IDs and secret redaction, Prometheus metrics,
  observability middleware, resilient HTTP client (DNS replica discovery, outlier ejection, bounded
  retries), Qdrant schema, Qdrant node-failover pool, shared search function, FastEmbed wrapper.
- Services: ingestion API + workers (Redis reliable queue), embedding, retrieval, generation (LLM client
  with retries/Retry-After/circuit breaker/cost), query API (admission control, two-layer abstention,
  graceful degradation), mock LLM (latency + fault injection).
- Dockerfiles, `docker-compose.yml` (3-node Qdrant cluster, replicas, health checks, monitoring stack),
  Nginx gateway, Prometheus + alert rules, Alertmanager, Loki, Alloy, Grafana provisioning and 5
  generated dashboards (70 panels).
- Evaluation runner + metrics, Ragas adapter, Locust workload + replica-matrix runner + plots,
  reliability test runner covering every row of brief §9.

### Verification so far
- All Python files parse; dashboards JSON generated and validated (unique panel ids/refIds).
- Unit tests: **43 passed** (`pytest`). The chunking tests caught a real bug: an overlap-only remainder
  could be merged into the previous chunk and exceed `chunk_size`. Fixed by tracking how many *new*
  units a chunk holds and only folding tiny tails when they fit.

### Environment limits (still open)
- Docker is not installed here, so `docker compose up`, replica load tests and container-kill fault tests
  cannot be executed on this machine. Scripts are ready to run where Docker exists.
- No LLM API key configured: Ragas / real end-to-end runs are pending a key.
- Network to PyPI is ~70 KB/s, so dependency and model downloads are slow.

### PDF extraction moved to pypdfium2; parser quality pass
- **Decision:** PyMuPDF → **pypdfium2** (PDFium). Reasons: permissive licence (PyMuPDF is AGPL),
  a ~3 MB wheel (the PyMuPDF download stalled on this connection), and one layout routine for
  every page: pdfium text runs and OCR boxes both go through `ocr.lines_to_text`.
- **Bug found and fixed:** pdfium splits runs at kerning changes ("as d" + "etermined"). Runs
  are now joined without a space when the gap is under 0.3 line-heights and neither side
  carries whitespace.
- **Bug found and fixed:** the claim-procedure PDFs are two-column, and same-baseline runs were
  merged across columns. Added gutter detection (a vertical band almost no run crosses, in the
  middle half of the page). A prose-on-both-sides guard keeps tables such as
  "Accidental Death … 100%" intact.
- **Bug found and fixed:** section detection labelled the whole domestic-travel benefits area
  "We/Us/Our" (a defined term), and missed coverage headings that end in ":". New rules: an
  all-caps heading needs two or more distinct words; strong keywords may end in a colon; the
  wording template's "<Cover>:" followed by "What It Covers?" is a heading; "Exclusions - …" is
  a heading; numbered covers like "5) Delayed Departure:" are headings. Sections now match the
  documents' structure (e.g. `5) Delayed Departure`, `Exclusions - Baggage Loss (Airline only)`).
- Re-downloaded the two truncated claim-procedure PDFs. The truncated copy is kept as a test
  fixture and is rejected as `corrupt_pdf`.
- The corpus now includes `data/supplementary` (claim procedures). `DATA_DIR` accepts a
  comma-separated list. Added `data/manifest.json` with SHA-256 hashes.
- Unit tests: **56 passed**.

### Phase 8 — evaluation dataset
- `evaluation/dataset/eval_questions.jsonl`: **66 questions**: 22 simple, 14 complex,
  12 cross-document, 7 exclusions, 6 unanswerable, 5 irrelevant. All 10 brief sample questions
  are included and flagged. Every reference has a `doc_id` and page list, checked against the
  ids the pipeline generates.
- Scanned documents were read with the Windows built-in OCR (independent of the pipeline's
  RapidOCR) plus page-image checks for tables. See [dataset.md](dataset.md).
- Data-quality findings recorded in dataset.md (PKR 10,000 vs 2,000 inconsistency, source typos).

### Environment
- Measured PyPI file-host throughput: **~18–25 KB/s**. fastembed/onnxruntime/rapidocr and the
  embedding models (~300 MB in total) are still downloading in the background. Retrieval
  experiments and OCR runs with RapidOCR are waiting on them.

### Generation model change, B1 cache, log redaction fix
- Groq shut down `llama-3.1-8b-instant` on 2026-08-16 (console.groq.com/docs/deprecations, read
  2026-12-09). The default model is now `openai/gpt-oss-20b`, run with `reasoning_effort=low`
  (sent through a new `extra_body` option of the LLM client). The prices in the config are not
  verified for this account, and the config says so.
- Generation records provider quota headers (`x-ratelimit-remaining-*`) as gauges. Added a
  "Provider quota remaining" panel to Grafana.
- **Bug found and fixed:** the log redactor masked any key that *contained* "token", which
  included `prompt_tokens`. The key pattern now matches only whole names (`api_key`,
  `token`, `password` …). Added a regression test.
- **B1 (query cache)**: exact, embedding and semantic layers. Invalidation works through an
  index epoch: the ingestion worker and the DELETE endpoint increment `rag:index_epoch`,
  and every cache key contains it.

### Bonus phases B3–B7 (code)
- **B7 versioning**: `VersionedIngestionPipeline` writes a new version hidden
  (`is_latest=false`), then promotes it and demotes the old one. Re-uploading an old version
  rolls back without re-embedding, and a swap interrupted half-way is completed on retry.
  Pruning keeps the most recently *live* versions. A first draft kept the highest version
  numbers, which deleted the rollback target after a rollback; a test caught it. Added
  `GET /ingest/documents/{doc_id}/versions`. Tests run on qdrant-client's local mode.
- **B3 RabbitMQ**: `rabbit.py` (aio-pika 10.2.3, API checked against the installed package):
  durable queue, persistent messages, publisher confirms, manual ack,
  prefetch = worker concurrency, DLX into `<queue>.dead`, and a 2 h `consumer_timeout` for long
  OCR jobs. The AMQP URL is now built from user + password (env or secret file), so no default
  password is left in compose. The broker runs only with `--profile rabbitmq`. The startup
  scan retries in the background while the broker is still starting.
- **Reliability fix found while writing B4**: on Kubernetes, pod names change on restart, so a
  dead pod's in-flight jobs (its Redis processing list) would never be recovered. Workers now
  write a 30 s heartbeat key, and every minute any live worker requeues the lists of workers
  whose heartbeat has expired (the orphan sweep). Tests added.
- **B5 tracing**: `ragcommon/tracing.py`, using OpenTelemetry 1.46.1 with OTLP/HTTP and
  auto-instrumented FastAPI and httpx. Named spans: `rag.embed`, `rag.retrieve`, `rag.generate`,
  `llm.chat`, `ingest.job`. Every log line inside a span gets a `trace_id`. External `https://`
  calls are excluded from auto-instrumentation, so no trace header is sent to the LLM
  provider. Tempo 2.10.10 runs with `--profile tracing`; the 3.x series was not used because
  its architecture changed and could not be checked offline. A subprocess test confirms the
  server span, the log `trace_id` and `traceparent` propagation.
- **B4 Kubernetes**: kustomize manifests, headless Services (so client-side balancing and
  ejection still work), a Qdrant StatefulSet with bootstrap, HPAs (autoscaling/v2), PDBs, an
  Ingress, and optional KEDA queue-depth scaling and mock-LLM manifests. They are YAML-parsed
  locally. There is no kubectl here, so schema validation runs in CI (kubeconform).
- **B6 CI**: `.github/workflows/ci.yml` runs tests, config validation (compose, promtool,
  kubeconform), the offline evaluation gate (`evaluation/gate.py`), image builds on main, and
  a manual end-to-end evaluation with an optional Ragas gate. `run_eval.py --limit` now samples
  round-robin across categories.
- Installed rapidocr 3.10.1 from wheels downloaded with resumable curl (the pip download kept
  timing out). The checksum matched PyPI. The OCR models ship inside the wheel.
- Unit tests: **76 passed**.

### OCR run, parser fixes, cache performance fix
- **Corpus OCR'd with RapidOCR** (20 scanned pages, 13–24 s per page on the laptop CPU).
  Quality was checked against the page images; the measurements are in doc 02.
- **Bug found and fixed:** on OCR text, numbered list items whose first line wrapped
  ("1. The Insured confirms that the premium has been paid") were taken as numbered headings.
  That split the item from its continuation and produced junk section labels. Numbered lines
  with more than 7 words, mostly lower-case, are now treated as sentences. Regression tests
  added.
- Section names keep Roman numerals upper-case ("Section II", not "Section Ii").
- **Semantic cache threshold checked on the real model.** True paraphrase: 0.988. Traps
  ("covered" vs "excluded" 0.940; home vs motor 0.906; Rs. 500 vs Rs. 5000 0.956) all fall
  below 0.97. The number-only trap was within 0.014 of the threshold, so a **number guard**
  was added: the question's numbers are part of the semantic list key.
- **Performance bug found and fixed (B1):** semantic entries were stored as JSON float lists.
  A lookup at the 500-entry cap decoded 1.8 MB in **≈180 ms**, slower than the embedding call
  it saves. Entries are now fixed-size binary records (16-byte key hash + float16 vector,
  784 B) and decode with one `np.frombuffer`: **≈4 ms**. Float16 changes cosines by
  about 1e-4.
- **Reranking cost measured:** the cross-encoder rescoring 20 candidates of ~512 tokens takes
  several seconds per question on this CPU (~200+ GFLOP per question). See doc 06 / doc 09 B2.
- **Doc corrections:** `max_tokens` is 1024 (gpt-oss reasoning tokens), not 512. Example
  responses are labelled illustrative. The API doc's scan default and failure-reason list
  were fixed to match the code.

### Retrieval experiments, calibration, CI baseline (2026-12-09/10)
- **Full experiment grid run** (`experiments/run_retrieval_experiments.py`, ~45 min on the
  laptop): chunk size 256/512/1024 × overlap 0/10/20 % × top-k 3/5/10, plus dense / hybrid /
  rerank on the default chunking. Results, discussion and caveats: doc 06.
- **Default changed: hybrid retrieval.** It beat dense at every k (k = 5: MRR 0.751 → 0.826)
  for about 3 % more tokens. The index already stored BM25 vectors, so this is a config change
  (compose, `.env.example`, K8s, settings, docs).
- **Reranking is a negative result.** It lowered MRR in every configuration and costs ~5 s per
  query. A follow-up on 256-token chunks (no truncation) also lost, which rules out truncation
  as the main cause. Kept off by default.
- **Threshold recalibrated: `MIN_RELEVANCE_SCORE` 0.60 → 0.65.** That is the midpoint between
  the highest catchable unanswerable score (0.621) and the lowest answerable score (0.681).
  Effect: 7/11 correct abstentions instead of 5/11, still 0/55 false. The other 4 unanswerable
  questions score inside the answerable range and depend on the LLM gate.
- **CI gate baselined** at the deployed configuration (hybrid): thresholds = baseline minus
  about 2 questions (`evaluation/gate_thresholds.json`).
- **Recommendation not yet adopted:** 256-token chunks match 512 on hit rate with 44 % fewer
  context tokens. Adoption waits for an end-to-end Ragas check of answer completeness.
- **Ragas judge default fixed.** The fallback made the generator judge itself, and the
  hard-coded `llama-3.3-70b-versatile` was unverified. On Groq it is now
  `openai/gpt-oss-120b`, with a warning when judge == generator.
- **Evaluation runner:** `--offset` and subset selection now also apply to `--from-responses`,
  so a full Ragas run can be judged in disjoint, category-balanced daily batches within the
  provider's daily token quota. 4 tests added (88 total, all passing).
- Docs: doc 06 written; doc 09 B2/B6 and the technical report's §5 filled; request sequence
  diagram added to the API reference; demo runbook linked from the README.
- Not run: plotting (matplotlib is not installed here; `score_distribution.png` is produced
  when it is). The score distribution is tabulated in doc 06 instead.

### Submission report, run guide, commits (2026-12-10)
- **Technical report rewritten as the submission document** (`docs/technical-report.md`):
  architecture, pipelines, evaluation, observability, load testing, bottlenecks, reliability,
  bonus features, limitations, improvements, live demo. Everything measured during development
  is filled in. Every result that needs Docker or an LLM key is a `[[FILL R<n>]]` blank naming
  the run that produces it and the file to copy it from.
- **Run guide** (`docs/run-guide.md`): runs R0–R12 in order, with time, quota cost, outputs
  and the report blanks each fills; a quota-aware multi-day schedule; troubleshooting.
- **Word version** built from the Markdown by `tools/report` (docx + marked + puppeteer-core
  with the local Chrome/Edge for Mermaid figures). Unfilled blanks are highlighted yellow.
  Validated against the OOXML schemas; visually checked through an HTML rendering, since no
  Word or LibreOffice was available here.
- `evaluation/combine_ragas.py`: combines Ragas batches judged on different days (1 test;
  89 total, all passing).
- `.gitattributes` pins LF line endings (configs are mounted into Linux containers, and this
  machine has `core.autocrlf=true`).
- Fixed: the API reference's sequence diagram named `POST /search`; the route is
  `POST /retrieve`.
