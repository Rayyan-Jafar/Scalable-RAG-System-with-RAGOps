# Run guide: the runs that produce the report's results

This guide lists, in order, every run that fills a `[[FILL …]]` blank in
[technical-report.md](technical-report.md). Each step says what to run, how long it takes,
what it costs in LLM quota, which files it writes, and which report blanks it fills. Step
numbers match the report's `R<n>` markers.

Everything here was written and unit-tested, but **not executed end to end on Docker**. That
was not possible in the development environment. If a step fails, the troubleshooting notes at
the end cover the likely causes. Record anything unexpected in report §11 (Limitations).

## Overview

| Step | What | Needs LLM key? | Time | Report section |
|---|---|---|---|---|
| R0 | Install prerequisites | – | 30–60 min, once | – |
| R1 | Configure `.env` | – | 5 min | – |
| R2 | Deploy and index the corpus | – | 15–30 min (first build) | §4, App. A |
| R3 | Live Grafana URL and screenshots | – | 10 min (during R7/R9) | §7, header |
| R4 | End-to-end evaluation, config A | **yes** | 20–40 min | §1, §6.5 |
| R5 | Ragas for config A | **yes** (judge) | 1 batch per day of quota | §1, §6.5 |
| R6 | Configs B, C (and D): end to end + Ragas subset | **yes** | 1 config per day of quota | §6.5 |
| R7 | Load-test matrix with the mock LLM | – | 30–40 min | §1, §8.1, §8.3 |
| R8 | Load test with the real LLM | **yes** | 10–15 min | §8, §8.2 |
| R9 | Fault-injection tests | **yes** (a few queries) | 10–15 min | §1, §9 |
| R10 | Optional bonus demonstrations | – | 15–60 min each | §10 |
| R11 | CI on GitHub | optional secret | 20 min | §10 |
| R12 | Fill the report, build the Word file, rehearse the demo | – | 1–2 h | all |

### LLM quota decides the schedule

Groq limits apply per model and per organisation. The generator (`openai/gpt-oss-20b`) and
the Ragas judge (`openai/gpt-oss-120b`) have **separate** quotas, so generation and judging
can run on the same day. Published developer-plan limits for each model (read 2026-12-09):
30 requests/min, 1K requests/day, **8K tokens/min, 200K tokens/day**. **Free-tier limits may
be lower.** Check your account at console.groq.com → Settings → Limits before planning.

These budgets are **estimates**. Measure batch 1 and adjust:

| Run | Model | Tokens (estimate) | Fits in one day at 200K/day? |
|---|---|---|---|
| End-to-end, one config, 66 questions | generator | 140–170K | yes, just |
| Ragas, one batch of 12 questions | judge | 150–250K | roughly; measure it |
| Ragas, all 55 answerable questions | judge | 0.7–1.1M | no: 5 batches over 5 days |
| Real-LLM load test (R8) | generator | ≤ 8K × minutes run (≈ 50–80K) | yes, on a day without R4/R6 |

**Suggested schedule on a 200K/day plan** (on a free tier with lower limits, stretch it):

| Day | Generator quota (20b) | Judge quota (120b) | No quota needed |
|---|---|---|---|
| 1 | R4 (config A) | R5 batch 1 (also the comparison subset) | R0–R3, R7 |
| 2 | R6 config B | R6 Ragas subset for B | R9 (uses only a little generator quota) |
| 3 | R6 config C | R6 Ragas subset for C | R10, R11 |
| 4 | R8 | R5 batch 2 | |
| 5–7 | (R6 config D, optional) | R5 batches 3–5 | R12 |

**Faster option.** A paid plan, or a judge on another OpenAI-compatible provider
(`EVAL_LLM_BASE_URL`, `EVAL_LLM_MODEL`, `EVAL_LLM_API_KEY` in `.env`), removes the multi-day
wait. Use **one judge model for every batch and config**, or the scores can't be compared.

**Minimum for a complete report,** if time runs short: R2, R3, R4, R5 batch 1, R6 for B and C
on the subset, R7, R9. The brief's §7.2 table then has three measured configurations.

---

## R0 — Prerequisites (once)

1. **Docker Desktop** (Windows: WSL 2 backend). In Settings → Resources give it
   **≥ 8 CPUs and ≥ 12 GB memory** if possible. The 4-replica load test runs four embedding
   replicas at up to 1.5 GB each. With less memory, run R7 with `--replicas 1 2` and say so in
   the report.
2. **Git Bash** for the commands below (they use bash syntax).
3. **Python 3.12 or 3.13** on the host, for the evaluation, load and fault scripts:

   ```bash
   cd Scalable-RAG-System-with-RAGOps
   python -m venv .venv
   source .venv/Scripts/activate          # macOS/Linux: source .venv/bin/activate
   pip install -r evaluation/requirements.txt -e services/common
   ```

4. **A Groq API key** from <https://console.groq.com/keys>. Treat it like a password. It goes
   only into `.env`, which git ignores, and is never committed, pasted into chats or shown on
   screen during the demo.

## R1 — Configure

```bash
cp .env.example .env
git check-ignore .env      # must print ".env"; if it prints nothing, stop and fix .gitignore
```

Edit `.env`:

* `LLM_API_KEY=` your Groq key;
* `GRAFANA_ADMIN_PASSWORD=` something other than `change-me`;
* leave everything else at its defaults: hybrid retrieval, threshold 0.65, 512-token chunks,
  2 replicas per service.

## R2 — Deploy and index the corpus

```bash
docker compose up --build -d
docker compose ps                          # wait until every service is "healthy" (first build: 10–20 min)
python evaluation/wait_for_index.py        # returns when all 9 documents are indexed
curl -s localhost:8080/ingest/stats        # documents, chunks, queue depth, dead letters
```

Smoke test, one answerable and one irrelevant question:

```bash
curl -s localhost:8080/v1/query -H 'Content-Type: application/json' \
  -d '{"question": "Is flood damage covered under the motor policy?"}' | python -m json.tool
curl -s localhost:8080/v1/query -H 'Content-Type: application/json' \
  -d '{"question": "What is the price of Bitcoin today?"}' | python -m json.tool   # abstained: true
```

**Fills §4 "measured ingestion throughput":** open Grafana (<http://localhost:3000>) →
*Ingestion* dashboard, and note the chunks/s and total time. Or note the wall time
`wait_for_index.py` printed and the chunk total from `/ingest/stats` (expect about 114 chunks).

## R3 — Live URL and screenshots

```bash
docker compose --profile tunnel up -d tunnel
docker compose logs tunnel | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'
```

Put that URL in the report header. **It changes every time the tunnel restarts**, so start it
again on demo day and update the URL. Take screenshots while R7 or R9 is running:

1. *Overview* dashboard under load (throughput, P95, stage latencies, tokens);
2. *Logs* dashboard filtered by one `request_id`, showing the request in every service;
3. an alert firing: open <http://localhost:9090/alerts> during the R9 Qdrant or embedding
   failure (`ServiceDown` fires after 30 s).

## R4 — End-to-end evaluation, config A (default)

```bash
python evaluation/run_eval.py --name A-baseline --workers 1
python evaluation/gate.py check evaluation/results/A-baseline/summary.json --profile e2e
```

* `--workers 1` keeps within 8K tokens/min. 429s are retried automatically; they only slow
  the run down.
* Output in `evaluation/results/A-baseline/`: `report.md` (readable), `summary.json`,
  `responses.jsonl` (every answer, which R5 re-uses).
* **Fills** §1 (abstention, P50/P95) and §6.5 row A of the abstention, citations, latency and
  cost table, plus the per-stage latency line. In `report.md`: *Abstention* table → the
  unanswerable / irrelevant / false-abstention rates; *Citations* → `cites_reference_doc`;
  *Latency* → server-side P50/P95; *Per stage* → embedding / retrieval / generation / total;
  *Cost* → tokens and cost per query.
* The e2e gate thresholds are initial targets, not a baseline. If they fail, that is a
  finding, not an error. Re-base them in `evaluation/gate_thresholds.json` after you review
  the numbers.

**Before quoting any cost:** the prices in `.env` (`LLM_PRICE_*`) are unverified placeholders.
Check Groq's pricing page and update them first, or leave cost out of the report.

## R5 — Ragas for config A

Ragas judges the **saved** answers from R4. It doesn't query the system again, so judging can
run on later days. Batches use only the four answerable categories, 3 questions each:

```bash
R=evaluation/results/A-baseline/responses.jsonl
CATS="simple complex cross_document exclusions"
python evaluation/run_eval.py --from-responses $R --ragas --categories $CATS --limit 12 --offset 0  --name A-ragas-b1   # day 1 (= comparison subset)
python evaluation/run_eval.py --from-responses $R --ragas --categories $CATS --limit 12 --offset 12 --name A-ragas-b2   # day 2
python evaluation/run_eval.py --from-responses $R --ragas --categories $CATS --limit 12 --offset 24 --name A-ragas-b3   # day 3
python evaluation/run_eval.py --from-responses $R --ragas --categories $CATS --limit 12 --offset 36 --name A-ragas-b4   # day 4
python evaluation/run_eval.py --from-responses $R --ragas --categories $CATS --limit 12 --offset 48 --name A-ragas-b5   # day 5 (7 left)
python evaluation/combine_ragas.py evaluation/results/A-ragas-b{1,2,3,4,5} --out evaluation/results/A-ragas-combined
```

* **After batch 1:** check token usage at console.groq.com (Usage). If 12 questions used far
  less than the daily limit, raise `--limit` and adjust the offsets so the batches still
  don't overlap. If it hit the limit, lower it.
* Look at `A-ragas-b1/ragas_per_question.json`. If many values are `null`, the judge's
  replies could not be parsed; see troubleshooting.
* **Fills** §6.5 Ragas rows "A (subset)" from `A-ragas-b1/report.md` and "A (all
  answerable)" from `A-ragas-combined/report.md`; also §1 and the judge-model line.

## R6 — Configs B, C (and D)

Run each config on its own day; each uses the generator quota for a full set of answers.

**Config B: dense retrieval** (same index):

```bash
python evaluation/run_eval.py --name B-dense --mode dense --workers 1
python evaluation/run_eval.py --from-responses evaluation/results/B-dense/responses.jsonl --ragas \
  --categories simple complex cross_document exclusions --limit 12 --offset 0 --name B-ragas-subset
```

**Config C: 256-token chunks.** Index a second collection with the ingestion services only,
evaluate against it, then restore:

```bash
QDRANT_COLLECTION=insurance_policies_c256 CHUNK_SIZE=256 \
  docker compose up -d --no-deps ingestion-api ingestion-worker   # restarts ingestion; auto-scan fills the new collection
python evaluation/wait_for_index.py                                # expect about 205 chunks in /ingest/stats
python evaluation/run_eval.py --name C-chunk256 --collection insurance_policies_c256 --workers 1
python evaluation/run_eval.py --from-responses evaluation/results/C-chunk256/responses.jsonl --ragas \
  --categories simple complex cross_document exclusions --limit 12 --offset 0 --name C-ragas-subset
docker compose up -d --no-deps ingestion-api ingestion-worker      # back to the default collection (rescan finds only duplicates)
```

**Config D (optional): reranking.** About 5 s extra per query on CPU:

```bash
python evaluation/run_eval.py --name D-rerank --rerank --workers 1
python evaluation/run_eval.py --from-responses evaluation/results/D-rerank/responses.jsonl --ragas \
  --categories simple complex cross_document exclusions --limit 12 --offset 0 --name D-ragas-subset
```

**Fills** §6.5 rows B, C and D. Then write the §6.5 discussion; the questions to answer are
listed in the blank. If C holds faithfulness and correctness within about 0.03 of A, recommend
the 256-token default in §12. You could also switch it and re-run `python evaluation/gate.py
offline` to re-base the CI gate.

## R7 — Load-test matrix with the mock LLM (no quota)

```bash
python loadtest/run_matrix.py --label mock-llm --llm mock          # 3 replica counts × 5 user levels
python loadtest/plot_results.py loadtest/results/mock-llm          # writes the PNG graphs
```

* The script scales `query-api`, `embedding`, `retrieval` and `generation` to 1, 2 and 4
  replicas, points generation at the mock LLM for the run, and samples CPU and memory. Don't
  use the machine for anything heavy while it runs.
* Afterwards, return to the configured replica counts and the real LLM:
  `docker compose up -d`.
* **Fills** §8.1 (15-row table straight from `loadtest/results/mock-llm/summary.csv`, plus
  the four graphs), the test-host line in §8 (CPU model, cores, RAM, Docker version), §8.3
  "observed" and "effect of horizontal scaling", and §1's peak-throughput line.
* How to read it: find the user level where throughput stops growing for each replica count.
  The service with the highest CPU at that point is the bottleneck. Rising 503s mean admission
  control is shedding load, which is intended.
* Optional cache measurement for §10: re-run with `--label mock-llm-cache --use-cache
  --replicas 2` after setting `CACHE_ENABLED=true` in `.env` and running `docker compose up -d`.

## R8 — Load test with the real LLM

On a day with generator quota left (not the same day as R4 or R6):

```bash
python loadtest/run_matrix.py --label real-llm --llm real --users 1 5 10 --replicas 1 2
python loadtest/plot_results.py loadtest/results/real-llm
```

**Fills** §8.2. Expect throughput to stay flat across replica counts at the provider's limit,
with retries and then 503s as users increase. That documents the external limit (brief §8).
While it runs, note the `rag_llm_ratelimit_remaining` panel on the Overview dashboard for the
§8 "observed quota" blank.

## R9 — Fault-injection tests

Run with the real LLM configured (the default `.env`). The "relevant context unavailable"
scenario needs a real model to refuse in-domain questions:

```bash
python reliability/run_fault_tests.py
```

* It runs eight scenarios: it stops and restarts containers, switches generation to the mock
  for the LLM-failure case, uploads bad and duplicate files, and restores everything after
  each scenario.
* Output in `reliability/results/<timestamp>.md` and `.json`.
* **Fills** §9 (observed behaviour and PASS/FAIL per row) and §1's "scenarios passed". Take
  the alert screenshot (R3) during the Qdrant or embedding scenario.
* Re-run one scenario with `--only qdrant_node_fails` (names are listed by `--help`).

## R10 — Optional bonus demonstrations

Each one fills an "optional" blank in report §10. Skip any you don't have time for.

* **RabbitMQ (B3):** set `QUEUE_BACKEND=rabbitmq` and a `RABBITMQ_PASSWORD` in `.env`, then
  `docker compose --profile rabbitmq up -d` and upload a document. The management UI is
  <http://localhost:15672>.
* **Tracing (B5):** set `OTEL_EXPORTER_OTLP_ENDPOINT=http://tempo:4318`, run
  `docker compose --profile tracing up -d`, send a query, then Grafana → Explore → Tempo →
  search by trace ID (from the logs). Screenshot one trace.
* **Kubernetes + HPA (B4):** follow "Try it locally" in
  [09-bonus-features.md](09-bonus-features.md#b4--kubernetes-with-autoscaling).
  In short: build the images with Compose, load them into kind, create the `rag-secrets`
  secret as described at the top of `k8s/config.yaml`, then `kubectl apply -k k8s/`. Watch
  `kubectl get hpa -n ragops -w` while running a short Locust load, and screenshot the replica
  count rising.

## R11 — CI on GitHub

1. Create the GitHub repository and push the branch (see the commit list in the hand-over
   message), then open a pull request into `main` or merge it.
2. In Actions, the workflow runs tests, config checks and the offline evaluation gate on every
   push. The first run is slower because it downloads the models and OCRs 20 pages.
3. Optional: add the repository secret `LLM_API_KEY` and start the workflow manually
   (*Run workflow*) with `e2e` enabled to run the end-to-end gate in CI.
4. **Fills** §10: a link to the green run.

## R12 — Fill the report, build the Word file, rehearse

1. List the remaining blanks:

   ```bash
   grep -n "\[\[FILL" docs/technical-report.md
   ```

2. Replace each with the number from the file named in its table caption. Keep three
   decimals for Ragas, and milliseconds or seconds for latency, as in the tables.
3. Rebuild the Word version (Node.js 18+):

   ```bash
   cd tools/report && npm install && npm run build      # → docs/report/Technical-Report.docx
   ```

   Blanks still unfilled are highlighted yellow in the Word file. You can also fill them
   directly in Word, but then the Markdown copy goes stale.
4. Rehearse the live demo with [demo.md](demo.md), then restart the tunnel and update the live
   URL on demo day.
5. Commit the results folders (`evaluation/results/`, `loadtest/results/`,
   `reliability/results/`) and the filled report. The brief asks for the scripts **and the
   results**.

---

## Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| A service stays "unhealthy" | not enough Docker memory, or a slow first model load | `docker compose logs <service>`; raise Docker memory; `docker compose up -d` again |
| `wait_for_index.py` times out | OCR is slow on a small CPU (the home policy alone is about 3 min) | wait longer (`--timeout 3600`); check `curl localhost:8080/ingest/stats` for dead letters |
| Many `429` / `503 generation_unavailable` in R4 | provider rate limit | keep `--workers 1`; run on a fresh day's quota; check the Limits page |
| Ragas values are mostly `null` | the judge's replies don't parse, or it was rate-limited | lower `--ragas-workers` to 1; try another judge model via `EVAL_LLM_MODEL` and note it in the report; use the same judge everywhere |
| R7 CPU columns are empty | cAdvisor can't see container labels on some Docker Desktop setups | the `docker stats` columns in the same CSV are the fallback; say which you used |
| R7 4-replica runs crash or OOM | memory | run `--replicas 1 2` and report the limitation |
| Fault test fails | real finding, or the scenario's timing on a slow machine | read the scenario's JSON; re-run with `--only <name>`; report what happened honestly |

**Human review.** Before submitting, have someone review the generated answers quoted in the
report and the reference answers. The report must not present the system's answers as
authoritative statements of what the policies cover.
