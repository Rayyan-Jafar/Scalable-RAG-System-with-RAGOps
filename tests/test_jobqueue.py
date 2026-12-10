"""Reliable Redis queue: own-list recovery and the orphan sweep for workers that never return."""

from __future__ import annotations

import asyncio
import fnmatch

from conftest import service_module

jobqueue = service_module("ingestion", "jobqueue")


class FakeRedis:
    def __init__(self):
        self.kv: dict[str, bytes] = {}
        self.lists: dict[str, list[bytes]] = {}

    async def set(self, k, v, ex=None):
        self.kv[k] = v.encode() if isinstance(v, str) else v

    async def exists(self, k):
        return int(k in self.kv)

    async def lpush(self, k, v):
        self.lists.setdefault(k, []).insert(0, v.encode() if isinstance(v, str) else v)

    async def lmove(self, src, dst, wherefrom, whereto):
        items = self.lists.get(src) or []
        if not items:
            return None
        v = items.pop() if wherefrom == "RIGHT" else items.pop(0)
        target = self.lists.setdefault(dst, [])
        target.insert(0, v) if whereto == "LEFT" else target.append(v)
        return v

    async def scan_iter(self, match="*", count=None):
        for k in list(self.lists):
            if fnmatch.fnmatchcase(k, match):
                yield k.encode()


def test_orphan_sweep_requeues_only_dead_workers():
    async def run():
        r = FakeRedis()
        live = jobqueue.RedisJobQueue(r, "ingest.jobs", "worker-live")
        await live.heartbeat()
        busy = jobqueue.RedisJobQueue(r, "ingest.jobs", "worker-busy")
        await busy.heartbeat()
        r.lists["ingest.jobs:processing:worker-busy"] = [b"job-busy"]      # alive: leave alone
        r.lists["ingest.jobs:processing:pod-abc12"] = [b"job-1", b"job-2"]  # no heartbeat: dead
        moved = await live.recover_orphans()
        assert moved == 2
        assert sorted(r.lists["ingest.jobs"]) == [b"job-1", b"job-2"]
        assert r.lists["ingest.jobs:processing:worker-busy"] == [b"job-busy"]
        assert r.lists["ingest.jobs:processing:pod-abc12"] == []
        # A second sweep finds nothing left to move.
        assert await live.recover_orphans() == 0

    asyncio.run(run())


def test_restarted_worker_recovers_its_own_list():
    async def run():
        r = FakeRedis()
        q = jobqueue.RedisJobQueue(r, "ingest.jobs", "ingestion-worker-1")
        r.lists[q.processing] = [b"job-x"]
        assert await q.recover() == 1
        assert r.lists["ingest.jobs"] == [b"job-x"]

    asyncio.run(run())
