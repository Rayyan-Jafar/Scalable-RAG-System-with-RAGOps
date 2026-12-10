# 06 — Evaluation

How the system's quality is measured, what was measured, what the numbers mean, and what is
still pending. Brief §7 asks for an automated evaluation with Ragas over at least 50
questions and experiments on at least three parameters. This document covers:

1. the evaluation set and the metrics;
2. **retrieval experiments** (chunk size, overlap, top-k, dense vs. hybrid, reranking): run;
3. **abstention-threshold calibration**: run;
4. the **CI evaluation gate** baseline (bonus B6): run;
5. **end-to-end and Ragas evaluation**: implemented, pending an LLM API key (see §6.6).

Every number below was measured on this repository's code. Where something is an estimate
it says so.

```mermaid
flowchart LR
    DS[("eval_questions.jsonl<br/>66 questions<br/>reference answers + pages")]
    subgraph offline["Offline: no LLM, no Docker"]
        EXP["experiments/run_retrieval_experiments.py<br/>production ingestion + search<br/>embedded Qdrant"]
        GATE["evaluation/gate.py offline<br/>(CI, every push)"]
    end
    subgraph online["End-to-end: full stack + LLM key"]
        RUN["evaluation/run_eval.py<br/>POST /v1/query?include_contexts=true"]
        RAGAS["evaluation/ragas_eval.py<br/>judge LLM (EVAL_LLM_*)"]
    end
    DS --> EXP --> R1["retrieval_grid.csv<br/>threshold_sweep.csv<br/>score_distribution.png"]
    DS --> GATE --> R2["pass / fail vs<br/>gate_thresholds.json"]
    DS --> RUN --> R3["responses.jsonl<br/>summary.json · report.md"]
    RUN --> RAGAS --> R3
```

## 6.1 Evaluation set

`evaluation/dataset/eval_questions.jsonl`: **66 questions**, rendered with their reference
answers in [eval-questions.md](eval-questions.md) and in the README.

| category | n | what it tests | right behaviour |
|---|---|---|---|
| simple | 22 | one fact from one passage | answer + cite |
| complex | 14 | conditions, limits, several clauses | answer + cite |
| cross_document | 12 | facts from two or more policies | answer + cite each document |
| exclusions | 7 | what is *not* covered | answer + cite |
| unanswerable | 6 | in-domain, but the corpus does not say | **abstain** |
| irrelevant | 5 | off-topic | **abstain** |

Each answerable question has a **reference answer** and **reference sources**
(`doc_id` + page numbers). Both were written from the documents and their page numbers
checked against the parsed text. The ten sample queries from the brief are included (★).

> **Human review needed.** The reference answers were drafted with AI assistance and checked
> against the source pages, but they have had one reviewer. Before they are used to make
> claims about coverage to anyone outside the team, a second person should verify them
> against the policy PDFs. They are evaluation data, not policy advice.

## 6.2 Metrics

**Retrieval** (`evaluation/metrics.py`, deterministic, no LLM). A retrieved chunk is
*relevant* if it comes from a reference document and its page span overlaps a reference page.

| metric | definition | why it matters here |
|---|---|---|
| hit rate@k | share of answerable questions with ≥ 1 relevant chunk in the top k | if this misses, the LLM cannot answer |
| MRR@k | mean of 1 / rank of the first relevant chunk | LLMs weight early passages more; ranking quality |
| source recall@k | share of reference (document, page) items covered | complex answers need *all* the clauses |
| doc recall@k | share of reference documents present | the cross-document category |
| context tokens | tokens of the k passages | cost, latency and the provider's token-per-minute limit |

**Abstention.** Correct-abstention rate on unanswerable + irrelevant, false-abstention
rate on answerable, plus precision and recall of abstaining.

**End-to-end** (`run_eval.py`). Failed requests, abstention, citation accuracy (answers that
cite at least one reference document), server and client latency (mean/P50/P95/P99),
per-stage timings, tokens and cost.

**Ragas** (`ragas_eval.py`, LLM judge, answerable questions only):

| metric | question it answers | inputs |
|---|---|---|
| Faithfulness | are the answer's claims supported by the retrieved passages? | answer, contexts |
| Answer (response) relevancy | does the answer address the question? | question, answer, embeddings |
| Context precision (with reference) | are the relevant passages ranked high? | question, contexts, reference |
| Context recall | do the passages contain what the reference answer needs? | contexts, reference |
| Answer correctness | does the answer agree with the reference answer? | answer, reference, embeddings |

Latency is measured by the application, not by Ragas.

## 6.3 Retrieval experiments

**Method.** `experiments/run_retrieval_experiments.py` indexes the 9 PDFs (71 pages) with the
**production** ingestion pipeline: the same parser, OCR (cached per page), section detection,
chunker, embedder and payload. The index goes into an in-process Qdrant. Every question then
runs through the **production** search function (`ragcommon.search.search`, which the
retrieval service also uses). Settings:

* in-process Qdrant does exact (brute-force) search, not HNSW. With 64–212 chunks HNSW would
  find the same neighbours, so the quality numbers carry over. The `search_ms` column is
  brute-force time on a laptop, not production latency;
* query embeddings are computed once and reused across configurations (`embed_ms` 49 ms,
  measured once on the same laptop CPU);
* 55 answerable questions, so **one question = 1.8 points of hit rate**. Differences
  smaller than about 2 questions (3.6 points) are within noise. The run is deterministic, so
  repeated runs give identical numbers; the noise is in which 55 questions were chosen.

```bash
python experiments/run_retrieval_experiments.py   # full grid, ~45 min on a laptop CPU
python experiments/render_tables.py               # -> experiments/results/summary_tables.md
```

Raw results: `experiments/results/retrieval_grid.csv`, `threshold_sweep.csv`,
`top_scores.json`; rendered tables: `experiments/results/summary_tables.md`.

### Retrieval experiments

#### Parameter 1 and 2: chunk size × overlap (dense, top-k 5)

| chunk | overlap | chunks | hit rate | MRR | source recall | doc recall | context tokens |
|---|---|---|---|---|---|---|---|
| 256 | 0 % | 198 | 0.909 | 0.765 | 0.796 | 0.938 | 1,092 |
| 256 | 10 % | 205 | 0.945 | **0.851** | 0.841 | 0.949 | 1,153 |
| 256 | 20 % | 212 | 0.909 | 0.803 | 0.791 | 0.947 | 1,160 |
| 512 | 0 % | 111 | **0.964** | 0.750 | 0.859 | 0.945 | 1,992 |
| **512** | **10 %** | 114 | 0.945 | 0.751 | 0.853 | 0.945 | 2,007 |
| 512 | 20 % | 115 | 0.927 | 0.746 | 0.824 | 0.935 | 2,061 |
| 1024 | 0 % | 64 | **0.964** | 0.741 | **0.861** | **0.962** | 3,409 |
| 1024 | 10 % | 65 | **0.964** | 0.744 | **0.861** | 0.958 | 3,436 |
| 1024 | 20 % | 66 | **0.964** | 0.733 | **0.861** | **0.962** | 3,421 |

What this shows:

* **Hit rate barely moves with chunk size.** The spread is 0.909–0.964, i.e. three questions,
  which is close to noise. The hit criterion also favours big chunks: a 1024-token chunk spans
  more pages, so it "overlaps a reference page" more easily.
* **Small chunks rank much better.** 256/10 % has MRR **0.851** against about 0.75 for 512
  and 1024. That gap is about 0.10, well beyond noise. A 256-token chunk is usually one clause,
  so its embedding is about one thing. A 1024-token chunk averages several clauses and matches
  everything a little.
* **Cost scales with chunk size.** Five 1024-token chunks are 3.4K tokens per query: 70 %
  more than 512 and 3× more than 256, with no measurable quality gain.
* **Overlap matters only for small chunks.** At 256 tokens, 10 % overlap lifts MRR from
  0.765 to 0.851. A 256-token chunk often ends mid-clause, and the overlap carries the rest of
  that clause into the next chunk. At 512 and 1024 tokens the differences between 0, 10 and
  20 % are within noise. 20 % is never better than 10 %: it only duplicates more text.
* **The fair comparison is at equal token budget.** 256 at top-k 10 (2,295 tokens) against
  512 at top-k 5 (2,007 tokens): hit rate 0.982 vs 0.945, MRR 0.856 vs 0.751, source recall
  0.889 vs 0.853. The smaller chunks win on every metric for about the same cost.

#### Parameter 3: top-k (512 / 10 %, dense)

| top-k | hit rate | MRR | source recall | doc recall | context tokens |
|---|---|---|---|---|---|
| 3 | 0.836 | 0.727 | 0.708 | 0.932 | 1,202 |
| 5 | 0.945 | 0.751 | 0.853 | 0.945 | 2,007 |
| 10 | 0.982 | 0.756 | 0.907 | 0.973 | 4,103 |

Going from 3 to 5 adds 11 points of hit rate (6 questions) and 15 points of source recall.
Going from 5 to 10 adds 3.6 points of hit rate for **twice the tokens**, and every query
pays for that. **k = 5 is the knee.** The same shape holds at 256 tokens (0.891 → 0.945 →
0.982) and at 1024 (0.836 → 0.964 → 0.982).

#### Parameter 4: retrieval mode (512 / 10 %)

| top-k | mode | rerank | hit rate | MRR | source recall | doc recall | tokens | rerank ms |
|---|---|---|---|---|---|---|---|---|
| 3 | dense | – | 0.836 | 0.727 | 0.708 | 0.932 | 1,202 | – |
| 3 | hybrid | – | **0.909** | **0.815** | **0.794** | 0.930 | 1,209 | – |
| 3 | dense | ✓ | 0.818 | 0.694 | 0.711 | 0.912 | 1,240 | 5,146 |
| 3 | hybrid | ✓ | 0.836 | 0.691 | 0.709 | 0.912 | 1,249 | 5,291 |
| 5 | dense | – | 0.945 | 0.751 | 0.853 | 0.945 | 2,007 | – |
| **5** | **hybrid** | – | **0.964** | **0.826** | **0.882** | **0.970** | 2,069 | – |
| 5 | dense | ✓ | 0.927 | 0.719 | 0.831 | 0.952 | 2,141 | 5,110 |
| 5 | hybrid | ✓ | 0.927 | 0.710 | 0.837 | 0.952 | 2,195 | 5,342 |
| 10 | dense | – | 0.982 | 0.756 | 0.907 | 0.973 | 4,103 | – |
| 10 | hybrid | – | **1.000** | **0.833** | **0.950** | **0.996** | 4,195 | – |
| 10 | dense | ✓ | 0.982 | 0.724 | 0.908 | 0.989 | 4,356 | 5,206 |
| 10 | hybrid | ✓ | **1.000** | 0.719 | 0.937 | **0.996** | 4,364 | 5,269 |

**Hybrid (dense + BM25, RRF) beats dense at every k** for about 3 % more tokens: at k = 5,
MRR is +0.076, source recall +0.029 and doc recall +0.024. Policy questions contain exact
tokens that dense embeddings blur, such as "CNIC", "Rs. 500" and clause names, and BM25
matches them. The extra cost is a BM25 query embedding and a second prefetch branch: about
24 ms in brute-force local mode, an upper bound for the indexed server. The relevance gate
still uses the **dense** cosine of the top dense hit, so the threshold below applies to both
modes. **Hybrid is therefore the deployed default** (`DEFAULT_MODE=hybrid`).

One caveat: at 256-token chunks hybrid and dense are level. Hybrid scored hit rate 0.964 vs
0.945 and source recall 0.853 vs 0.841, but MRR 0.842 vs 0.851 (rerank diagnostic below). The
ranking gain of hybrid shows at 512 tokens, not everywhere.

**Reranking is a measured negative result.** The `ms-marco-MiniLM-L-6-v2` cross-encoder makes
ranking *worse* in every configuration. At k = 5 it lowers MRR by 0.03 in dense mode and
0.12 in hybrid mode. It also adds **about 5.1 s per query** on CPU: 20 (question, passage)
pairs of up to 512 tokens each. That makes it 60–90× slower than the whole rest of
retrieval. It stays available per request (`"rerank": true`) and off by default.

*Why it hurts: one hypothesis tested, one not.*

* **Truncation, tested and ruled out as the main cause.** The cross-encoder reads at most
  512 tokens of question + passage, so the tail of a 512-token chunk is cut off. A follow-up
  run on 256-token chunks, which fit the window, still lost ranking quality (k = 5):

  | 256 / 10 % | MRR without rerank | MRR with rerank | rerank ms |
  |---|---|---|---|
  | dense | 0.851 | 0.764 | 2,600 |
  | hybrid | 0.842 | 0.761 | 2,449 |

* **Domain mismatch, untested.** The model was trained on MS MARCO, which is web search
  queries over web passages. Policy wordings are long conditional legal sentences, and the
  model may be scoring surface topicality ("motor", "claim") over the clause that answers.
  The test would be a reranker trained on broader data, e.g. `bge-reranker-base`, or a few
  hundred in-domain pairs. Either costs more CPU per query.

#### Per category (default 512 / 10 %, top-k 5)

| category | n | dense hit | dense MRR | **hybrid hit** | **hybrid MRR** | hybrid source recall | hybrid doc recall |
|---|---|---|---|---|---|---|---|
| simple | 22 | 1.000 | 0.816 | 0.955 | 0.845 | 0.924 | 1.000 |
| complex | 14 | 1.000 | 0.848 | 1.000 | 0.964 | 1.000 | 1.000 |
| cross_document | 12 | 0.917 | 0.649 | 1.000 | 0.767 | 0.750 | 0.861 |
| exclusions | 7 | 0.714 | 0.529 | 0.857 | 0.595 | 0.738 | 1.000 |

Questions with no relevant chunk in the top 5: dense misses x07, e03, e05; hybrid misses
s14 and e01.

* **Exclusions are the weakest category.** Exclusion lists are long, spread over several
  pages (e05's reference covers six pages of the home policy), and phrased as negations that
  embeddings handle poorly.
* **Cross-document questions** reach every reference document in only 86 % of cases. Five
  passages are too few for two or three policies at once. Per-document retrieval (top-k per
  matched policy) would fix this structurally.
* **s14** ("What risks are covered under the motor insurance policy?", a sample query from
  the brief) is borderline in both modes. Dense finds the coverage section (p.1) only at rank
  5 and ranks *General Exceptions* and *Conditions* above it. Hybrid pushes it to rank 6
  because BM25 rewards the generic words "insurance policy" in other documents. Broad
  "what is covered" questions are a known weak spot. Section-aware boosting (prefer chunks
  whose section is a coverage section) or query rewriting would address it.

### Recommended next change: 256-token chunks (not yet adopted)

At about the same retrieval quality, 256/10 % hybrid at k = 5 needs **1,155 context tokens
instead of 2,069 (−44 %)**: hit 0.964 vs 0.964, MRR 0.842 vs 0.826, source recall 0.853 vs
0.882. With an 8K tokens-per-minute provider limit (see
[07-load-testing.md](07-load-testing.md)), that is roughly 1.5× more real queries per minute (2.5–3K → about 1.6–2K tokens per query,
an estimate).
It is **not** the default yet, for two reasons:

1. These are page-level retrieval proxies. Smaller passages give the LLM less surrounding
   text, which could hurt *answer* completeness on complex questions. Only the end-to-end
   Ragas run (faithfulness, correctness) can show that.
2. It needs re-ingestion (`CHUNK_SIZE=256`, then `POST /ingest/scan`). That is cheap, but it
   should follow evidence.

It is the first A/B to run once an LLM key is available (§6.6).

## 6.4 Abstention-threshold calibration

The retrieval gate abstains without calling the LLM when the best dense cosine similarity is
below `MIN_RELEVANCE_SCORE`. Best scores per question (512 / 10 %, top-k 5):

| group | n | best-score range | lowest scores |
|---|---|---|---|
| answerable | 55 | **0.681** – 0.865 | x06 0.681, x09 0.687, e01 0.698, s09 0.701 |
| irrelevant | 5 | 0.463 – 0.544 | all far below the answerable range |
| unanswerable | 6 | 0.617 – 0.785 | u03 0.617, u04 0.621 · u01 0.702, u05 0.712, u06 0.782, u02 0.785 |

Sweep (`threshold_sweep.csv`):

| threshold | correct abstention (11) | false abstention (55) | irrelevant abstained (5) |
|---|---|---|---|
| 0.50 | 0.09 | 0.00 | 0.2 |
| 0.55 | 0.45 | 0.00 | 1.0 |
| 0.60 (old default) | 0.45 | 0.00 | 1.0 |
| **0.625 – 0.675** | **0.64** | **0.00** | **1.0** |
| 0.70 | 0.64 | 0.05 | 1.0 |
| 0.725 | 0.82 | 0.18 | 1.0 |
| 0.80 | 1.00 | 0.75 | 1.0 |

**Chosen: 0.65.** That is the midpoint of the gap between the highest score the gate can
catch (u04, 0.621) and the lowest answerable score (x06, 0.681), so the margin on each side
is about 0.03. It catches all 5 off-topic questions and 2 of the 6 unanswerable ones ("pet
insurance", "claim settlement ratio") at **zero false abstentions**. Raising the threshold
further starts refusing real questions (0.70 → 3 of 55) before it catches more unanswerable
ones.

The other four unanswerable questions (spacecraft damage, no-claim bonus, Muhafiz sum
insured, domestic medical deductible) **score as high as answerable ones** (0.70–0.79). They
are about real policies and retrieve real, related passages, so no similarity threshold can
separate them. They rely on the second gate: the LLM must answer `INSUFFICIENT_CONTEXT`
([03-online-pipeline.md §3.4](03-online-pipeline.md)). How well it does is measured by the
end-to-end run (`abstention.unanswerable`).

Caveats:

* The threshold is tuned on the same questions it is evaluated on, with no held-out split,
  so these rates are optimistic. With a gap of only 0.06, new phrasings will land on the
  wrong side sometimes.
* Scores are specific to the embedding model, the chunking and the query prefix. Change any
  of them and re-run the sweep.
* The calibration used dense mode. Hybrid mode gates on the same dense top-1 score, so the
  numbers are identical; the CI gate re-measured them in hybrid mode (§6.5).

## 6.5 CI gate

`evaluation/gate.py offline` runs on every push and pull request (bonus B6,
[09-bonus-features.md](09-bonus-features.md)). It needs no LLM and no Docker: it rebuilds the
index with the production pipeline at the deployed configuration and checks the result
against `evaluation/gate_thresholds.json`. It also fails if the threshold in the gate
config differs from the `MIN_RELEVANCE_SCORE` default in `docker-compose.yml`.

Baseline at the deployed configuration (512 / 10 % / **hybrid** / top-k 5 / threshold 0.65),
measured 2026-12-09:

| metric | baseline | gate | margin |
|---|---|---|---|
| hit rate | 0.9636 (53/55) | ≥ 0.92 | 2 questions |
| MRR | 0.8264 | ≥ 0.79 | ~2 questions losing first rank |
| source recall | 0.8817 | ≥ 0.84 | ~2 questions |
| doc recall | 0.9697 | ≥ 0.93 | ~2 questions |
| correct abstention (retrieval gate) | 0.6364 (7/11) | ≥ 0.54 | 1 question |
| false abstention | 0.0 | ≤ 0.04 | 2 of 55 |

The offline run is deterministic, so a failure means the code, data or configuration really
changed; it is not flakiness. The margin exists so that a deliberate small trade-off (e.g. a
parser fix that moves one page boundary) does not block a merge. To re-base after an
intended change, run the gate, review the new numbers, and edit the JSON in the same pull
request.

The `e2e` and `ragas` profiles (manual workflow with the `LLM_API_KEY` secret) still use
**initial targets, not baselines**. No LLM run was possible while building this. Re-base them
after the first real run.

## 6.6 End-to-end and Ragas evaluation (pending an LLM key)

Implemented and unit-tested, **not yet run**: this environment has no LLM API key and no
Docker. To run it:

```bash
docker compose up --build -d
python evaluation/wait_for_index.py                     # waits until all documents are indexed
python evaluation/run_eval.py --name baseline           # 66 questions, no judge
python evaluation/run_eval.py --from-responses evaluation/results/baseline/responses.jsonl \
       --name baseline-ragas --ragas                    # judge the saved answers later
python evaluation/gate.py check evaluation/results/baseline-ragas/summary.json --profile ragas
```

`run_eval.py` writes `responses.jsonl` (every answer with its contexts), `summary.json` and a
readable `report.md`: retrieval by category, abstention by category, citation accuracy,
latency percentiles, per-stage timings, tokens and cost. `--from-responses` separates
*generating* the answers from *judging* them. The two can then run on different days, or
with different keys.

**Judge model.** `EVAL_LLM_BASE_URL / EVAL_LLM_MODEL / EVAL_LLM_API_KEY`. The base URL and key
fall back to the generator's `LLM_*`. On Groq the model defaults to `openai/gpt-oss-120b`,
a larger sibling of the `gpt-oss-20b` generator. If the judge ends up equal to the generator,
the runner prints a warning: a model grading its own answers tends to score them higher.

**Token budget: an estimate, not a measurement.**

| step | per question | 66 questions |
|---|---|---|
| generation: ~2.1K context + prompt + answer + reasoning | ~2.5–3K | ~140–170K (11 abstentions cost 0) |
| Ragas judge: 5 metrics, several calls each, every prompt with few-shot examples and the passages | ~12–20K (rough) | ~0.7–1.1M for 55 answerable |

Against the Groq Developer-plan limits documented in
[07-load-testing.md §7.4](07-load-testing.md#74-external-llm-rate-limits-real-end-to-end-runs)
(8K tokens/min, 200K tokens/day per model, read 2026-12-09; check the account's Limits page):

* **generation** for the full set fits in a day, but 8K TPM caps it at about 3 questions a
  minute, so at least ~20–30 minutes. The runner retries 429s with back-off; use
  `--workers 1`;
* **a full Ragas run does not fit in one day's quota.** Options: judge the saved answers in
  daily, category-balanced batches (below); use a judge on a different provider or plan; or
  judge a stratified subset only.

```bash
# one batch per day: disjoint, category-balanced slices of the same saved answers
R=evaluation/results/baseline/responses.jsonl
python evaluation/run_eval.py --from-responses $R --ragas --limit 18 --offset 0  --name ragas-b1  # day 1
python evaluation/run_eval.py --from-responses $R --ragas --limit 18 --offset 18 --name ragas-b2  # day 2
python evaluation/run_eval.py --from-responses $R --ragas --limit 18 --offset 36 --name ragas-b3  # day 3
python evaluation/run_eval.py --from-responses $R --ragas --limit 18 --offset 54 --name ragas-b4  # day 4
```

Each batch's `summary.json` reports the Ragas means and `n` for its questions; the
per-question scores are in `ragas_per_question.json`, so the batches can be combined
afterwards (weight each mean by its `n`).

**First experiments to run with a key:**

1. Baseline: default configuration, all 66 questions, Ragas on the answerable ones.
2. Chunk-size A/B (§6.3): 512 vs 256 at k = 5, hybrid. Does the 44 % token saving cost
   faithfulness or correctness?
3. Unanswerable handling: the four in-domain unanswerable questions that pass the retrieval
   gate. Does the LLM gate refuse them?

## 6.7 Limitations of this evaluation

* **Small set.** 55 answerable questions; one question is 1.8 points. Differences under about
  2 questions should not drive decisions on their own.
* **Page-level relevance.** A chunk "hits" if it overlaps a reference page, even when the
  answering sentence is elsewhere on that page. That flatters large chunks.
* **One annotator.** Reference answers and pages were written and checked once (see the
  review note in §6.1). A second annotator would catch disagreements.
* **Same-set threshold tuning.** No held-out split (§6.4).
* **LLM-judge metrics are themselves noisy**, judge-dependent, and not yet measured here.
  Report them with the judge model's name, as `report.md` does.
* **Laptop timings.** Latency columns are relative comparisons on one CPU, not production
  latency; [07-load-testing.md](07-load-testing.md) covers production latency.

> **Human review needed** before these results are quoted in customer-facing material or
> used to make claims about what the policies cover. They measure the system's retrieval
> behaviour on a test set, not the correctness of any coverage advice.
