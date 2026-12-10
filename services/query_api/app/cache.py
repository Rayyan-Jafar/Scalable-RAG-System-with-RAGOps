"""Redis caching for the online pipeline (bonus B1).

Three layers, checked from cheapest to most expensive:

1. **Response cache (exact).** Key = hash(normalised question + retrieval config + index epoch).
   A hit skips embedding, retrieval and the LLM: zero tokens, a few ms.
2. **Embedding cache.** Key = hash(model + normalised question). Query embeddings depend only
   on the text and the model, never on the index, so they live longer (7 days).
3. **Semantic cache.** After embedding, the question vector is compared with vectors of
   recently answered questions (same config, same epoch). A cosine similarity at or above
   ``SEMANTIC_CACHE_THRESHOLD`` (default 0.97, i.e. a near-paraphrase such as
   "Is flood damage covered by motor insurance?" vs "Does motor insurance cover flood damage?")
   returns the stored answer. The candidate set is capped (``max_semantic_entries``).
   **Number guard:** a candidate is only eligible if it contains exactly the same numbers as
   the new question. Embeddings barely separate "repairs costing Rs. 500" from "Rs. 5000"
   (cosine 0.956 with bge-small, measured), but the answers differ. The numbers are part of
   the semantic list's key, so questions with different numbers are never even compared.
   **Layout:** each entry is a fixed-size binary record (16-byte answer-key hash + float16
   unit vector, 784 bytes for 384 dims), so a whole list decodes with one ``np.frombuffer``
   and similarity is one matrix-vector product. A first version stored JSON float lists and
   spent ~180 ms decoding 500 of them, more than the embedding call the cache saves.

Invalidation
------------
A cached answer is only valid for the index it was computed from. Ingestion workers
``INCR rag:index_epoch`` after a document is indexed or deleted, and the epoch is part of every
response and semantic key. When the index changes, all old entries become unreachable at once
and expire through their TTL. No scan or delete storm is needed.

Safety
------
* Only successful, non-degraded responses are stored (the caller decides). Errors and 503s
  never enter the cache.
* ``contexts`` and per-request fields are stripped. ``usage`` is zeroed on a hit because no LLM
  call was made.
* Redis errors never fail a query: every operation degrades to a cache miss and is counted.
"""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import redis.asyncio as aioredis

from ragcommon.logging import get_logger
from ragcommon.metrics import CACHE_EVENTS

log = get_logger("query_api.cache")

EPOCH_KEY = "rag:index_epoch"
_WS = re.compile(r"\s+")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def normalise_question(q: str) -> str:
    return _WS.sub(" ", q.strip().lower()).rstrip(" ?!.")


def _h(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:32]


def question_numbers(q: str) -> list[str]:
    """Numbers in a question, normalised ("5,000" -> "5000"), for the semantic-cache guard."""
    return sorted(n.replace(",", "") for n in _NUM.findall(q))


_KEY_BYTES = 16  # _h() is 32 hex chars = 16 bytes


def pack_entry(vec: list[float], key_hash: str) -> bytes:
    """Semantic-index entry: 16-byte answer-key hash + float16 unit vector (fixed size)."""
    v = np.asarray(vec, dtype=np.float32)
    return bytes.fromhex(key_hash) + (v / (np.linalg.norm(v) or 1.0)).astype("<f2").tobytes()


def unpack_entries(items: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    """Decode a whole semantic list at once -> (key-hash bytes per row, float32 unit vectors).

    Use ``row_hash(keys, i)`` to get the answer key of the best row only.
    """
    if not items:
        return np.zeros((0, _KEY_BYTES), dtype=np.uint8), np.zeros((0, 0), dtype=np.float32)
    size = max(set(map(len, items)), key=[len(i) for i in items].count)  # skip entries of another dim
    rows = np.frombuffer(b"".join(i for i in items if len(i) == size), dtype=np.uint8).reshape(-1, size)
    return rows[:, :_KEY_BYTES], rows[:, _KEY_BYTES:].copy().view("<f2").astype(np.float32)


def row_hash(keys: np.ndarray, i: int) -> str:
    return keys[i].tobytes().hex()


def _sem_key(epoch: str, sig: str, question: str) -> str:
    return f"rag:sem:{_h(epoch, sig, ','.join(question_numbers(question)))}"


def _cfg_sig(cfg: dict) -> str:
    keys = ("top_k", "mode", "rerank", "min_relevance_score", "collection")
    return json.dumps({k: cfg.get(k) for k in keys}, sort_keys=True)


class QueryCache:
    def __init__(self, redis_url: str, ttl_s: int = 3600, semantic_threshold: float = 0.97,
                 embedding_model: str = "default", embedding_ttl_s: int = 7 * 24 * 3600,
                 max_semantic_entries: int = 500, client: aioredis.Redis | None = None):
        self.r = client or aioredis.from_url(redis_url, socket_timeout=0.5, socket_connect_timeout=0.5)
        self.ttl_s = ttl_s
        self.semantic_threshold = semantic_threshold
        self.embedding_model = embedding_model
        self.embedding_ttl_s = embedding_ttl_s
        self.max_semantic_entries = max_semantic_entries

    async def close(self) -> None:
        await self.r.aclose()

    async def _epoch(self) -> str:
        return (await self.r.get(EPOCH_KEY) or b"0").decode()

    # -- exact response cache ---------------------------------------------------------
    async def get_response(self, question: str, cfg: dict) -> dict | None:
        try:
            raw = await self.r.get(f"rag:resp:{_h(await self._epoch(), _cfg_sig(cfg), normalise_question(question))}")
        except Exception as exc:
            return self._error("response", exc)
        CACHE_EVENTS.labels("response", "hit" if raw else "miss").inc()
        return self._hit(raw) if raw else None

    async def put_response(self, question: str, vec: list[float] | None, cfg: dict, resp: dict) -> None:
        try:
            epoch, sig = await self._epoch(), _cfg_sig(cfg)
            payload = json.dumps(self._storable(resp))
            pipe = self.r.pipeline(transaction=False)
            pipe.set(f"rag:resp:{_h(epoch, sig, normalise_question(question))}", payload, ex=self.ttl_s)
            if vec is not None:
                # semantic index: one list per (epoch, config, numbers in the question), newest first
                skey = _sem_key(epoch, sig, question)
                entry_hash = _h(epoch, sig, normalise_question(question))
                pipe.set(f"rag:semresp:{entry_hash}", payload, ex=self.ttl_s)
                pipe.lpush(skey, pack_entry(vec, entry_hash))
                pipe.ltrim(skey, 0, self.max_semantic_entries - 1)
                pipe.expire(skey, self.ttl_s)
            await pipe.execute()
        except Exception as exc:
            self._error("response_put", exc)

    # -- embedding cache --------------------------------------------------------------
    async def get_embedding(self, question: str) -> list[float] | None:
        try:
            raw = await self.r.get(f"rag:emb:{_h(self.embedding_model, normalise_question(question))}")
        except Exception as exc:
            return self._error("embedding", exc)
        CACHE_EVENTS.labels("embedding", "hit" if raw else "miss").inc()
        return json.loads(raw) if raw else None

    async def put_embedding(self, question: str, vec: list[float]) -> None:
        try:
            await self.r.set(f"rag:emb:{_h(self.embedding_model, normalise_question(question))}",
                             json.dumps(vec), ex=self.embedding_ttl_s)
        except Exception as exc:
            self._error("embedding_put", exc)

    # -- semantic cache ---------------------------------------------------------------
    async def get_semantic(self, vec: list[float], cfg: dict, question: str = "") -> dict | None:
        try:
            items = await self.r.lrange(_sem_key(await self._epoch(), _cfg_sig(cfg), question), 0, -1)
            keys, mat = unpack_entries(items)
            q = np.asarray(vec, dtype=np.float32)
            if not len(keys) or mat.shape[1] != q.shape[0]:
                CACHE_EVENTS.labels("semantic", "miss").inc()
                return None
            sims = mat @ (q / (np.linalg.norm(q) or 1.0))
            best = int(np.argmax(sims))
            if float(sims[best]) < self.semantic_threshold:
                CACHE_EVENTS.labels("semantic", "miss").inc()
                return None
            raw = await self.r.get(f"rag:semresp:{row_hash(keys, best)}")
        except Exception as exc:
            return self._error("semantic", exc)
        CACHE_EVENTS.labels("semantic", "hit" if raw else "miss").inc()
        if not raw:
            return None
        hit = self._hit(raw)
        hit["cache_similarity"] = round(float(sims[best]), 4)
        return hit

    # -- helpers ----------------------------------------------------------------------
    @staticmethod
    def _storable(resp: dict) -> dict:
        body = {k: v for k, v in resp.items() if k not in ("request_id", "timings_ms", "contexts", "cache")}
        return body

    @staticmethod
    def _hit(raw: bytes) -> dict:
        body = json.loads(raw)
        body["contexts"] = []
        body["usage"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0}
        return body

    @staticmethod
    def _error(op: str, exc: Exception) -> None:
        CACHE_EVENTS.labels(op, "error").inc()
        log.warning("cache_unavailable", extra={"op": op, "error": type(exc).__name__})
        return None


async def bump_index_epoch(client: aioredis.Redis) -> int:
    """Called by ingestion after the index changes; invalidates every cached answer."""
    return int(await client.incr(EPOCH_KEY))
