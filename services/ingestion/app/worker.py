"""Ingestion worker: consumes jobs from the queue and runs the indexing pipeline.

Run one container per worker and scale with ``docker compose up --scale ingestion-worker=N``.
Workers are independent consumers of the same queue, so throughput grows with N until the
embedding service or Qdrant becomes the bottleneck.

The worker is also a tiny FastAPI app so it gets ``/health/*`` and ``/metrics`` for free;
the consumer loop runs as a background task inside the app's lifespan.

Online availability during ingestion: workers only talk to the embedding service and
Qdrant. Queries never wait on ingestion; Qdrant applies upserts while serving searches,
and the embedding service is a separate deployment that can be scaled for the indexing
burst.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import socket
from contextlib import asynccontextmanager
from pathlib import Path

import redis.asyncio as aioredis
from qdrant_client import AsyncQdrantClient

from ragcommon.app import create_app
from ragcommon.config import read_secret
from ragcommon.http_client import ServiceClient
from ragcommon.logging import configure_logging, get_logger, request_id_var
from ragcommon.metrics import INGEST_IN_PROGRESS, INGEST_QUEUE_DEPTH
from ragcommon.tracing import set_attributes, span

from .chunking import Chunker, get_token_counter
from .embedders import RemoteEmbedder
from .jobqueue import Job, JobStatusStore, RedisJobQueue
from .pipeline import IngestionPipeline, TransientError
from .settings import IngestionSettings

settings = IngestionSettings(service_name=os.environ.get("SERVICE_NAME", "ingestion-worker"))
configure_logging(settings.service_name, settings.log_level)
log = get_logger("ingestion.worker")
WORKER_ID = os.environ.get("WORKER_ID") or socket.gethostname()


class WorkerState:
    redis: aioredis.Redis
    cache_redis: aioredis.Redis | None = None
    qdrant: AsyncQdrantClient
    embed_client: ServiceClient
    pipeline: IngestionPipeline
    status: JobStatusStore
    queue: RedisJobQueue
    stopping: asyncio.Event


state = WorkerState()


def build_pipeline(qdrant: AsyncQdrantClient, embedder) -> IngestionPipeline:
    chunker = Chunker(get_token_counter(settings.tokenizer_model), settings.chunk_size, settings.chunk_overlap)
    pipeline_cls = IngestionPipeline
    extra: dict = {}
    if settings.document_versioning:
        from .versioning import VersionedIngestionPipeline  # bonus B7

        pipeline_cls = VersionedIngestionPipeline
        extra["keep_versions"] = settings.keep_versions
    return pipeline_cls(
        qdrant=qdrant,
        embedder=embedder,
        chunker=chunker,
        collection=settings.qdrant_collection,
        dim=settings.embedding_dim,
        embed_batch=settings.embed_batch,
        embed_with_header=settings.embed_with_header,
        shard_number=settings.qdrant_shard_number,
        replication_factor=settings.qdrant_replication_factor,
        write_consistency_factor=settings.qdrant_write_consistency_factor,
        versioning=settings.document_versioning,
        **extra,
    )


def _content_key(path: str) -> str:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return hashlib.sha256(path.encode()).hexdigest()


async def invalidate_query_cache() -> None:
    """Bump the index epoch read by the query cache (B1). Never fails the job."""
    if state.cache_redis is None:
        return
    try:
        epoch = await state.cache_redis.incr("rag:index_epoch")
        log.info("query_cache_invalidated", extra={"index_epoch": epoch})
    except Exception as exc:
        log.warning("query_cache_invalidation_failed", extra={"error": type(exc).__name__})


async def process_job(job: Job) -> str:
    """Process one job. Returns 'ack' | 'retry' | 'dead' | 'requeue'."""
    lock_key = f"ingest:lock:{await asyncio.to_thread(_content_key, job.path)}"
    if not await state.redis.set(lock_key, WORKER_ID, nx=True, ex=settings.lock_ttl_s):
        # Same content is being indexed by another worker right now; check again shortly.
        log.info("document_locked_by_other_worker", extra={"source": job.source, "job_id": job.job_id})
        await asyncio.sleep(2)
        return "requeue"
    try:
        await state.status.set(job.job_id, status="processing", worker=WORKER_ID, attempt=job.attempt,
                               source=job.source)
        # A worker job has no incoming HTTP request, so it gets its own root span (bonus B5);
        # the embedding and Qdrant calls inside it become child spans.
        with span("ingest.job", **{"ingest.source": job.source, "ingest.attempt": job.attempt}):
            result = await state.pipeline.ingest_file(Path(job.path), source_name=job.source)
            set_attributes(**{"ingest.status": result.status, "ingest.chunks": result.chunks})
        await state.status.set(job.job_id, **result.to_dict())
        if result.status == "indexed":
            await invalidate_query_cache()
        return "ack"
    except TransientError as exc:
        if job.attempt >= settings.max_attempts:
            log.error("job_dead_lettered", extra={"job_id": job.job_id, "source": job.source, "error": str(exc),
                                                  "attempt": job.attempt})
            await state.status.set(job.job_id, status="failed", reason="max_attempts_exceeded", error=str(exc),
                                   attempt=job.attempt)
            return "dead"
        backoff = min(30, 2 ** job.attempt)
        log.warning("job_transient_failure_retrying", extra={"job_id": job.job_id, "source": job.source,
                                                             "error": str(exc), "attempt": job.attempt,
                                                             "backoff_s": backoff})
        await state.status.set(job.job_id, status="retrying", error=str(exc), attempt=job.attempt)
        await asyncio.sleep(backoff)
        return "retry"
    finally:
        await state.redis.delete(lock_key)


async def consume_loop(slot: int) -> None:
    log.info("consumer_started", extra={"worker": WORKER_ID, "slot": slot, "queue": settings.queue_name})
    while not state.stopping.is_set():
        try:
            item = await state.queue.reserve(timeout_s=5)
            INGEST_QUEUE_DEPTH.set(await state.queue.depth())
            if item is None:
                continue
            job, raw = item
            token = request_id_var.set(job.request_id or job.job_id)
            INGEST_IN_PROGRESS.inc()
            try:
                outcome = await process_job(job)
            finally:
                INGEST_IN_PROGRESS.dec()
                request_id_var.reset(token)
            if outcome == "ack":
                await state.queue.ack(raw)
            elif outcome == "retry":
                await state.queue.retry(raw, job)
            elif outcome == "requeue":
                job.attempt -= 1  # lock contention is not a failed attempt
                await state.queue.retry(raw, job)
            else:
                await state.queue.dead_letter(raw, job)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # Redis hiccup etc.: never let the loop die
            log.exception("consumer_loop_error", extra={"error": str(exc)})
            await asyncio.sleep(2)


async def heartbeat_loop(interval_s: float = 10.0, sweep_every: int = 6) -> None:
    """Keep this worker's heartbeat fresh and, every minute, requeue jobs of dead workers."""
    n = 0
    while not state.stopping.is_set():
        try:
            await state.queue.heartbeat()
            if n % sweep_every == 0:
                moved = await state.queue.recover_orphans()
                if moved:
                    log.warning("recovered_orphaned_jobs", extra={"count": moved})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("heartbeat_failed", extra={"error": str(exc)})
        n += 1
        await asyncio.sleep(interval_s)


@asynccontextmanager
async def lifespan(app):
    state.stopping = asyncio.Event()
    state.redis = aioredis.from_url(settings.redis_url)
    if settings.cache_redis_url:
        state.cache_redis = aioredis.from_url(settings.cache_redis_url)
    state.qdrant = AsyncQdrantClient(url=settings.qdrant_url, api_key=read_secret(settings.qdrant_api_key),
                                     timeout=int(settings.qdrant_timeout_s))
    state.embed_client = ServiceClient(settings.embedding_url, "embedding", settings.service_name,
                                       timeout_s=settings.embedding_timeout_s, retries=2)
    state.pipeline = build_pipeline(state.qdrant, RemoteEmbedder(state.embed_client))
    state.status = JobStatusStore(state.redis)
    tasks: list[asyncio.Task] = []
    if settings.queue_backend == "rabbitmq":
        from .rabbit import run_rabbit_consumer  # bonus B3

        tasks.append(asyncio.create_task(run_rabbit_consumer(settings, state, process_job)))
    else:
        state.queue = RedisJobQueue(state.redis, settings.queue_name, WORKER_ID)
        await _safe(state.queue.heartbeat())  # before the sweep, so no peer treats us as dead
        recovered = await _safe(state.queue.recover())
        if recovered:
            log.warning("recovered_unfinished_jobs", extra={"count": recovered})
        tasks = [asyncio.create_task(consume_loop(i)) for i in range(settings.worker_concurrency)]
        tasks.append(asyncio.create_task(heartbeat_loop()))
    yield
    state.stopping.set()
    for t in tasks:
        t.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await t
    await state.embed_client.close()
    await state.qdrant.close()
    await state.redis.aclose()


async def _safe(coro):
    try:
        return await coro
    except Exception as exc:
        log.warning("startup_step_failed", extra={"error": str(exc)})
        return 0


async def ready_check() -> dict:
    checks = {}
    try:
        checks["redis"] = bool(await state.redis.ping())
    except Exception as exc:
        checks["redis"] = f"error: {exc}"
    try:
        await state.qdrant.get_collections()
        checks["qdrant"] = True
    except Exception as exc:
        checks["qdrant"] = f"error: {exc}"
    return {"ok": all(v is True for v in checks.values()), "checks": checks, "worker": WORKER_ID}


app = create_app(settings.service_name, title="Ingestion worker", ready_check=ready_check, lifespan=lifespan)
