"""Ragas LLM-judge metrics.

Metrics (brief §7): Faithfulness, Answer (Response) Relevancy, Context Precision,
Context Recall, Answer Correctness. Latency is measured by the application itself, not by Ragas.

* **Judge LLM**: any OpenAI-compatible endpoint (``EVAL_LLM_*``; base URL and key fall back to
  ``LLM_*``; on Groq the model defaults to ``openai/gpt-oss-120b``, a larger model than the
  generator, and a warning is printed if judge == generator).
  Using a *different / larger* model than the generator reduces self-preference bias.
* **Embeddings** (needed by answer relevancy and correctness): the same local
  bge-small-en-v1.5 model via FastEmbed, wrapped as a LangChain ``Embeddings``; no paid API.
* ``strictness=1`` for answer relevancy because several providers (e.g. Groq) reject
  ``n > 1`` completions.
* Low ``max_workers`` and generous retries: free-tier judge APIs are rate limited
  (see docs/07-load-testing.md for the documented limits).

Pinned to the Ragas 0.2.x API (see evaluation/requirements.txt).
"""

from __future__ import annotations

import math
import os
import statistics


GROQ_BASE = "https://api.groq.com/openai/v1"
# Larger sibling of the default generator (openai/gpt-oss-20b): same provider/key, less
# self-preference bias than judging with the generator itself.
DEFAULT_GROQ_JUDGE = "openai/gpt-oss-120b"


def _judge_config() -> tuple[str, str, str]:
    base = os.environ.get("EVAL_LLM_BASE_URL") or os.environ.get("LLM_BASE_URL") or GROQ_BASE
    model = os.environ.get("EVAL_LLM_MODEL") or (
        DEFAULT_GROQ_JUDGE if base.rstrip("/") == GROQ_BASE else os.environ.get("LLM_MODEL", ""))
    key = os.environ.get("EVAL_LLM_API_KEY") or os.environ.get("LLM_API_KEY", "")
    if not model:
        raise RuntimeError("No judge model: set EVAL_LLM_MODEL")
    if model == os.environ.get("LLM_MODEL"):
        print(f"WARNING: judge model == generator model ({model}); Ragas scores will carry "
              "self-preference bias. Set EVAL_LLM_MODEL to a different (ideally larger) model.")
    return base, model, key


class _FastEmbedLC:
    """Minimal LangChain Embeddings implementation backed by FastEmbed."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)


def run_ragas(rows: list[dict], max_workers: int = 2, timeout_s: int = 180) -> dict:
    """rows: [{"question", "answer", "contexts": [str], "reference_answer"}] -> metrics"""
    from langchain_core.embeddings import Embeddings
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerCorrectness,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    class FastEmbedEmbeddings(_FastEmbedLC, Embeddings):
        pass

    base, model, key = _judge_config()
    if not key:
        raise RuntimeError("No judge LLM key: set EVAL_LLM_API_KEY or LLM_API_KEY")
    llm = LangchainLLMWrapper(ChatOpenAI(base_url=base, api_key=key, model=model, temperature=0, timeout=120,
                                         max_retries=6))
    emb = LangchainEmbeddingsWrapper(FastEmbedEmbeddings())

    samples = [
        SingleTurnSample(user_input=r["question"], response=r["answer"],
                         retrieved_contexts=r["contexts"] or [""], reference=r["reference_answer"])
        for r in rows
    ]
    metrics = [Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference(),
               LLMContextRecall(), AnswerCorrectness()]
    result = evaluate(
        EvaluationDataset(samples=samples), metrics=metrics, llm=llm, embeddings=emb,
        run_config=RunConfig(max_workers=max_workers, timeout=timeout_s, max_retries=10, max_wait=60),
        show_progress=True, raise_exceptions=False,
    )
    df = result.to_pandas()
    rename = {"faithfulness": "faithfulness", "answer_relevancy": "answer_relevancy",
              "llm_context_precision_with_reference": "context_precision", "context_recall": "context_recall",
              "answer_correctness": "answer_correctness"}
    per_question = []
    for i, rec in enumerate(df.to_dict(orient="records")):
        per_question.append({"id": rows[i].get("id"), **{v: _clean(rec.get(k)) for k, v in rename.items()}})
    summary = {}
    for v in rename.values():
        vals = [q[v] for q in per_question if q[v] is not None]
        summary[v] = round(statistics.mean(vals), 4) if vals else None
        summary[f"{v}_n"] = len(vals)
    return {"judge_model": model, "summary": summary, "per_question": per_question}


def _clean(x):
    try:
        f = float(x)
        return None if math.isnan(f) else round(f, 4)
    except (TypeError, ValueError):
        return None
