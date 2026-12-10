"""Query cache (bonus B1): exact, embedding and semantic layers, epoch invalidation, failure safety."""

import asyncio

import pytest

from conftest import service_module

pytest.importorskip("numpy")
cache_mod = service_module("query_api", "cache")


class FakeRedis:
    """The handful of async Redis commands QueryCache uses (TTL is ignored)."""

    def __init__(self):
        self.kv, self.lists = {}, {}

    async def get(self, k):
        return self.kv.get(k)

    async def set(self, k, v, ex=None):
        self.kv[k] = v.encode() if isinstance(v, str) else v

    async def incr(self, k):
        self.kv[k] = str(int(self.kv.get(k, b"0")) + 1).encode()
        return int(self.kv[k])

    async def lrange(self, k, a, b):
        items = self.lists.get(k, [])
        return items[a:] if b == -1 else items[a:b + 1]

    def pipeline(self, transaction=False):
        return FakePipe(self)

    async def aclose(self):
        pass


class FakePipe:
    def __init__(self, r):
        self.r, self.ops = r, []

    def __getattr__(self, name):
        return lambda *a, **kw: self.ops.append((name, a, kw))

    async def execute(self):
        for name, a, kw in self.ops:
            if name == "set":
                await self.r.set(*a, **kw)
            elif name == "lpush":
                self.r.lists.setdefault(a[0], []).insert(0, a[1] if isinstance(a[1], bytes) else a[1].encode())
            elif name == "ltrim":
                self.r.lists[a[0]] = self.r.lists.get(a[0], [])[a[1]:a[2] + 1]


class BrokenRedis(FakeRedis):
    async def get(self, k):
        raise ConnectionError("redis down")


CFG = {"top_k": 5, "mode": "dense", "rerank": False, "min_relevance_score": 0.6, "collection": None}
RESP = {"request_id": "r1", "question": "Does motor insurance cover flood damage?", "answer": "Yes [1]",
        "abstained": False, "citations": [{"n": 1}], "contexts": [{"text": "long"}], "timings_ms": {"total": 900},
        "usage": {"prompt_tokens": 1500, "completion_tokens": 80, "total_tokens": 1580, "cost_usd": 0.0002},
        "cache": "miss"}


def _cache(r=None, **kw):
    return cache_mod.QueryCache("redis://unused", client=r or FakeRedis(), **kw)


def run(coro):
    return asyncio.run(coro)


def test_exact_hit_ignores_case_and_punctuation_and_zeroes_usage():
    c = _cache()
    run(c.put_response("Does motor insurance cover flood damage?", None, CFG, RESP))
    hit = run(c.get_response("  does MOTOR insurance cover flood damage ", CFG))
    assert hit["answer"] == "Yes [1]"
    assert hit["usage"]["cost_usd"] == 0 and hit["contexts"] == [] and "request_id" not in hit


def test_different_config_is_a_miss():
    c = _cache()
    run(c.put_response("q?", None, CFG, RESP))
    assert run(c.get_response("q?", {**CFG, "top_k": 10})) is None


def test_semantic_hit_above_threshold_only():
    c = _cache(semantic_threshold=0.97)
    run(c.put_response("Does motor insurance cover flood damage?", [1.0, 0.0, 0.0], CFG, RESP))
    near = run(c.get_semantic([0.99, 0.05, 0.0], CFG))     # cosine ≈ 0.9987
    far = run(c.get_semantic([0.7, 0.7, 0.0], CFG))        # cosine ≈ 0.707
    assert near and near["answer"] == "Yes [1]" and near["cache_similarity"] > 0.99
    assert far is None


def test_semantic_hit_requires_the_same_numbers():
    c = _cache(semantic_threshold=0.97)
    run(c.put_response("Can I authorise repairs costing Rs. 500?", [1.0, 0.0, 0.0], CFG, RESP))
    # Same vector (embeddings barely separate 500 from 5000), different amount: no hit.
    assert run(c.get_semantic([1.0, 0.0, 0.0], CFG, "Can I authorise repairs costing Rs. 5,000?")) is None
    assert run(c.get_semantic([1.0, 0.0, 0.0], CFG, "May I authorise a repair of Rs. 500?"))["answer"] == "Yes [1]"
    assert cache_mod.question_numbers("Rs. 5,000 within 7 days") == ["5000", "7"]


def test_index_epoch_bump_invalidates_answers_but_not_embeddings():
    r = FakeRedis()
    c = _cache(r)
    run(c.put_response("q?", [1.0, 0.0], CFG, RESP))
    run(c.put_embedding("q?", [1.0, 0.0]))
    run(cache_mod.bump_index_epoch(r))
    assert run(c.get_response("q?", CFG)) is None
    assert run(c.get_semantic([1.0, 0.0], CFG)) is None
    assert run(c.get_embedding("q?")) == [1.0, 0.0]   # embeddings do not depend on the index


def test_redis_failure_degrades_to_miss():
    c = _cache(BrokenRedis())
    assert run(c.get_response("q?", CFG)) is None
    assert run(c.get_embedding("q?")) is None
