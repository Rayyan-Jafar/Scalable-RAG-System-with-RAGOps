"""Job queue abstraction for ingestion.

Core implementation: a **reliable Redis queue**.

* Producers ``LPUSH`` a job onto ``<queue>``.
* A worker atomically moves a job to its own processing list with ``BLMOVE`` (blocking), so a
  job is never "in flight" without being stored somewhere.
* On success or permanent failure the worker removes it from its processing list (ack).
* If a worker container dies, its processing list survives in Redis; when it restarts (same
  hostname under Compose) it pushes leftovers back onto the main queue (recovery).
* A worker that never comes back (scaled down, or a Kubernetes pod, whose name changes on every
  restart) is detected by its expired heartbeat key; any live worker then moves that worker's
  leftovers back onto the main queue (orphan sweep).
* Transient failures are re-queued with ``attempt + 1`` until ``max_attempts``; then the job
  goes to a dead-letter list for inspection.

Job status (queued / processing / indexed / duplicate / failed) is kept in a Redis hash per
job with a 7-day TTL so the API can report it.

The RabbitMQ backend (bonus B3) implements the same interface.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Protocol

import redis.asyncio as aioredis

JOB_TTL_S = 7 * 24 * 3600
HEARTBEAT_TTL_S = 30   # a worker is presumed dead this long after its last heartbeat


@dataclass
class Job:
    path: str
    source: str
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    attempt: int = 1
    enqueued_at: float = field(default_factory=time.time)
    request_id: str = "-"

    def dumps(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def loads(cls, raw: str | bytes) -> "Job":
        return cls(**json.loads(raw))


class JobQueue(Protocol):
    async def enqueue(self, job: Job) -> None: ...
    async def depth(self) -> int: ...


class JobStatusStore:
    def __init__(self, redis: aioredis.Redis):
        self.redis = redis

    async def set(self, job_id: str, **fields) -> None:
        key = f"ingest:job:{job_id}"
        clean = {k: (json.dumps(v) if isinstance(v, (dict, list)) else ("" if v is None else str(v)))
                 for k, v in fields.items()}
        clean["updated_at"] = str(time.time())
        await self.redis.hset(key, mapping=clean)
        await self.redis.expire(key, JOB_TTL_S)
        await self.redis.zadd("ingest:jobs:index", {job_id: time.time()})

    async def get(self, job_id: str) -> dict | None:
        data = await self.redis.hgetall(f"ingest:job:{job_id}")
        return {k.decode() if isinstance(k, bytes) else k: v.decode() if isinstance(v, bytes) else v
                for k, v in data.items()} or None

    async def recent(self, limit: int = 50) -> list[dict]:
        ids = await self.redis.zrevrange("ingest:jobs:index", 0, limit - 1)
        out = []
        for jid in ids:
            jid = jid.decode() if isinstance(jid, bytes) else jid
            rec = await self.get(jid)
            if rec:
                out.append({"job_id": jid, **rec})
        return out


class RedisJobQueue:
    def __init__(self, redis: aioredis.Redis, name: str, worker_id: str = "producer"):
        self.redis = redis
        self.name = name
        self.worker_id = worker_id
        self.processing = f"{name}:processing:{worker_id}"
        self.dead = f"{name}:dead"

    async def enqueue(self, job: Job) -> None:
        await self.redis.lpush(self.name, job.dumps())

    async def depth(self) -> int:
        return int(await self.redis.llen(self.name))

    async def recover(self) -> int:
        """Move jobs this worker left unfinished (crash/restart) back onto the main queue."""
        moved = 0
        while await self.redis.lmove(self.processing, self.name, "RIGHT", "LEFT"):
            moved += 1
        return moved

    async def heartbeat(self) -> None:
        await self.redis.set(f"{self.name}:alive:{self.worker_id}", "1", ex=HEARTBEAT_TTL_S)

    async def recover_orphans(self) -> int:
        """Requeue the in-flight jobs of workers whose heartbeat has expired.

        LMOVE is atomic per job, so two workers sweeping the same orphan list at once still
        move every job exactly once.
        """
        prefix = f"{self.name}:processing:"
        moved = 0
        async for key in self.redis.scan_iter(match=prefix + "*", count=100):
            key = key.decode() if isinstance(key, bytes) else key
            owner = key[len(prefix):]
            if key == self.processing or await self.redis.exists(f"{self.name}:alive:{owner}"):
                continue
            while await self.redis.lmove(key, self.name, "RIGHT", "LEFT"):
                moved += 1
        return moved

    async def reserve(self, timeout_s: int = 5) -> tuple[Job, bytes] | None:
        raw = await self.redis.blmove(self.name, self.processing, timeout_s, "RIGHT", "LEFT")
        if raw is None:
            return None
        return Job.loads(raw), raw

    async def ack(self, raw: bytes) -> None:
        await self.redis.lrem(self.processing, 1, raw)

    async def retry(self, raw: bytes, job: Job) -> None:
        job.attempt += 1
        pipe = self.redis.pipeline()
        pipe.lrem(self.processing, 1, raw)
        pipe.lpush(self.name, job.dumps())
        await pipe.execute()

    async def dead_letter(self, raw: bytes, job: Job) -> None:
        pipe = self.redis.pipeline()
        pipe.lrem(self.processing, 1, raw)
        pipe.lpush(self.dead, job.dumps())
        await pipe.execute()
