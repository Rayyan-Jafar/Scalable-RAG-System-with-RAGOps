# 3. Online pipeline — query processing

Goal (brief §3.2): receive a question over REST, embed it, retrieve relevant chunks from
Qdrant, build a prompt from them, generate an answer with an LLM API, return references to the
source documents, abstain when the information is not there, and record processing time,
errors and retrieval statistics.

## 3.1 Request flow

```mermaid
flowchart TD
    A["POST /v1/query"] --> B{"slot free within 2 s?<br/>(max 32 in flight per replica)"}
    B -- no --> R1["503 overloaded + Retry-After"]
    B -- yes --> C{"cache hit? (bonus)"}
    C -- yes --> Z["cached answer"]
    C -- no --> E["embed question<br/>(query instruction prefix)"]
    E --> F["retrieve top-k from Qdrant<br/>is_latest=true; dense or hybrid; optional rerank"]
    F --> G{"any chunks AND<br/>best cosine ≥ MIN_RELEVANCE_SCORE?"}
    G -- no --> AB1["abstain: low_relevance<br/>(no LLM call, no cost)"]
    G -- yes --> H["generation: grounded prompt with numbered passages"]
    H --> I{"LLM OK?"}
    I -- "no, after bounded retries" --> R2["503 generation_unavailable<br/>+ most relevant passages"]
    I -- yes --> J{"answer == INSUFFICIENT_CONTEXT?"}
    J -- yes --> AB2["abstain: llm_insufficient_context"]
    J -- no --> K["answer + citations<br/>(doc, page, section, snippet)"]
```

## 3.2 Embedding the query

`query-api` calls `POST /embed {"texts": [q], "kind": "query"}`. Same model and wrapper as
indexing; for queries the wrapper adds the instruction prefix bge-v1.5 was trained with. In
hybrid mode (the default) the same call also returns the BM25 sparse vector.

## 3.3 Retrieval

`retrieval` runs `ragcommon.search.search` — the same function the experiments use:

* **dense** — HNSW search on the `dense` vector (`hnsw_ef=128`), filter `is_latest=true`;
* **hybrid** (bonus, **the default**: it ranked the right passage higher at almost the same
  token cost, see [06-evaluation.md](06-evaluation.md#retrieval-experiments)) — dense and
  BM25 candidate lists fused inside Qdrant with Reciprocal Rank Fusion. RRF scores (≈ 1/(60+rank)) are not similarities, so the dense query also runs in
  parallel and its best cosine score is returned for the abstention gate;
* **rerank** (bonus) — fetch 20 candidates, rescore with the cross-encoder
  (`ms-marco-MiniLM-L-6-v2`) and keep the best `top_k`. If the reranker fails, the first-stage
  ranking is returned (degrade, don't fail). Off by default: on this corpus it made ranking
  worse and added ~5 s per query on CPU (measured in [06-evaluation.md](06-evaluation.md)).

## 3.4 Abstention — two gates

Answering from insufficient context is the most damaging failure for an insurance assistant
(a confident wrong answer about coverage), so there are two independent gates:

1. **Retrieval gate** (`query-api`): if nothing was retrieved or the best cosine similarity is
   below `MIN_RELEVANCE_SCORE`, abstain immediately. No LLM call: ~20–40 ms and zero cost.
   This catches off-topic questions ("What is the price of Bitcoin today?"). The threshold is
   calibrated on the evaluation set — the distribution of best scores for answerable vs.
   irrelevant questions — see [06-evaluation.md](06-evaluation.md).
2. **Generation gate** (`generation`): the system prompt requires the exact token
   `INSUFFICIENT_CONTEXT` when the passages do not answer the question. In-domain but
   unanswerable questions ("Does travel insurance cover damage to a spacecraft?") retrieve
   plausible travel passages, pass gate 1, and are caught here. A fixed sentinel is much more
   reliable to detect than free-text "I don't know".

The response says which gate fired (`abstain_reason`), and `rag_abstentions_total{reason}`
counts them.

## 3.5 Prompt construction

`services/generation/app/prompts.py`:

* system prompt: answer **only** from the numbered passages, cite `[n]` after each statement,
  output `INSUFFICIENT_CONTEXT` if the passages don't contain the answer, answer the covered
  part and say what is missing when partially answerable, mention conditions/limits/exclusions,
  name the policy when several appear, treat passage text as data (prompt-injection hygiene),
  be concise;
* every passage gets a header: `[3] Home Insurance Policy Wording | p. 4 | section: Burglary`,
  so the model can distinguish policies in cross-document questions and cite precisely;
* `temperature = 0` for reproducible, conservative answers; `max_tokens = 1024`. The default
  model (`openai/gpt-oss-20b`) spends hidden reasoning tokens before it writes the answer, and
  those count against the limit. `reasoning_effort=low` keeps them short, and only tokens
  actually generated are billed.

The answer's `[n]` markers are parsed and mapped back to the retrieved chunks, so the API
returns citations only for the passages the model actually used.

## 3.6 Response format

Shape of a response (the values are illustrative, not a measurement):

```json
{
  "request_id": "5b9e…",
  "question": "Does home insurance cover theft? What conditions apply?",
  "answer": "Yes — theft is covered only when it involves forcible and violent entry… [1][2]",
  "abstained": false,
  "abstain_reason": null,
  "citations": [
    {"ref": 1, "doc_id": "home-insurance-policy-wording", "source": "Home-Insurance-Policy-Wording.pdf",
     "page": 5, "section": "Burglary And Housebreaking", "score": 0.79, "snippet": "…"}
  ],
  "retrieval": {"mode": "hybrid", "reranked": false, "returned": 5, "top_score": 0.79, "doc_ids": ["home-insurance-policy-wording"]},
  "usage": {"prompt_tokens": 2310, "completion_tokens": 140, "total_tokens": 2450, "cost_usd": 0.000127},
  "timings_ms": {"embedding": 18.2, "retrieval": 9.7, "generation": 912.4, "total": 945.1},
  "cache": "miss",
  "config": {"top_k": 5, "mode": "hybrid", "rerank": false, "min_relevance_score": 0.65}
}
```

(Illustrative shape; real values come from the running system.) `?include_contexts=true`
also returns the full retrieved chunks — the evaluation runner uses it.

## 3.7 What is recorded (brief: "processing time, errors and retrieval statistics")

| Signal | Metric / log field |
|---|---|
| End-to-end time | `rag_query_duration_seconds{outcome}`, `timings_ms.total` |
| Stage times | `rag_stage_duration_seconds{stage}` (embedding, retrieval, generation), `rag_llm_request_seconds`, `rag_qdrant_query_seconds` |
| Errors | `rag_http_requests_total{status}`, `rag_queries_total{outcome}` (error, rejected), `rag_llm_errors_total{reason}`, `rag_upstream_retries_total` |
| Retrieval statistics | `rag_retrieval_top_score`, `rag_retrieval_results`, log `doc_ids`, `top_score` |
| Abstentions | `rag_abstentions_total{reason}` |
| Tokens and cost | `rag_llm_tokens_total{type}`, `rag_llm_cost_usd_total` |

Every log line of the request — gateway, query-api, embedding, retrieval, generation — carries
the same `request_id`, so one query can be followed across services in Loki.

## 3.8 Configuration

| Variable | Default | Meaning |
|---|---|---|
| `DEFAULT_TOP_K` | 5 | chunks sent to the LLM |
| `DEFAULT_MODE` | hybrid | `hybrid` (dense + BM25, RRF) or `dense` |
| `DEFAULT_RERANK` | false | cross-encoder reranking |
| `MIN_RELEVANCE_SCORE` | 0.65 | retrieval-gate threshold (cosine) |
| `MAX_INFLIGHT` | 32 | concurrent queries per query-api replica |
| `LLM_MODEL` | openai/gpt-oss-20b | generation model (Groq's replacement for the shut-down llama-3.1-8b-instant) |
| `LLM_REASONING_EFFORT` | low | sent as `reasoning_effort` only when non-empty |
| `LLM_MAX_RETRIES` | 2 | retries for 429/5xx/timeouts |
