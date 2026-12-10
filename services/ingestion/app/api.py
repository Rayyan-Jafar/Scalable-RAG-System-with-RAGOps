"""Ingestion API: accepts documents and enqueues indexing jobs (it never indexes inline).

Decoupling upload from indexing means an upload burst cannot slow down the API or the
online query path: the API only writes the file to a shared volume and pushes a job.
Workers drain the queue at their own pace.

Endpoints
---------
* ``POST /ingest/upload``     multipart upload of one document -> 202 + job id
* ``POST /ingest/scan``       enqueue every supported file in the dataset directory
* ``GET  /ingest/jobs``       recent jobs with status
* ``GET  /ingest/jobs/{id}``  one job
* ``GET  /ingest/stats``      queue depth, dead letters, indexed documents and point count
* ``DELETE /ingest/documents/{doc_id}``  remove a document's vectors
"""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import redis.asyncio as aioredis
from fastapi import File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient, models

from ragcommon.app import create_app
from ragcommon.config import read_secret
from ragcommon.logging import configure_logging, get_logger, request_id_var
from ragcommon.metrics import INGEST_QUEUE_DEPTH
from ragcommon.qdrant_schema import ensure_collection

from .jobqueue import Job, JobStatusStore, RedisJobQueue
from .parsing import SUPPORTED_SUFFIXES
from .settings import IngestionSettings

settings = IngestionSettings(service_name=os.environ.get("SERVICE_NAME", "ingestion-api"))
configure_logging(settings.service_name, settings.log_level)
log = get_logger("ingestion.api")


class State:
    redis: aioredis.Redis
    qdrant: AsyncQdrantClient
    queue: object
    status: JobStatusStore


state = State()


def _make_queue():
    if settings.queue_backend == "rabbitmq":
        from .rabbit import RabbitJobQueue  # bonus B3

        return RabbitJobQueue(settings.rabbitmq_url, settings.queue_name)
    return RedisJobQueue(state.redis, settings.queue_name)


async def enqueue_file(path: Path, source: str) -> str:
    job = Job(path=str(path), source=source, request_id=request_id_var.get())
    await state.status.set(job.job_id, status="queued", source=source, path=str(path), attempt=1)
    await state.queue.enqueue(job)
    log.info("job_enqueued", extra={"job_id": job.job_id, "source": source})
    return job.job_id


async def scan_directory(directory: Path) -> list[dict]:
    jobs = []
    for path in sorted(directory.glob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            jobs.append({"source": path.name, "job_id": await enqueue_file(path, path.name)})
    return jobs


async def _startup_scan(attempts: int = 12, delay_s: float = 10.0) -> None:
    """Enqueue the corpus at startup. Runs in the background and retries, because the queue
    (Redis, or RabbitMQ in bonus B3) may still be starting. Dedup makes repeats harmless."""
    pending = [d for d in settings.data_dirs if Path(d).is_dir()]
    for attempt in range(1, attempts + 1):
        for data_dir in list(pending):
            try:
                jobs = await scan_directory(Path(data_dir))
                log.info("startup_scan_enqueued", extra={"jobs": len(jobs), "dir": data_dir})
                pending.remove(data_dir)
            except Exception as exc:
                log.warning("startup_scan_failed", extra={"dir": data_dir, "attempt": attempt, "error": str(exc)})
        if not pending:
            return
        await asyncio.sleep(delay_s)
    log.error("startup_scan_gave_up", extra={"dirs": pending})


@asynccontextmanager
async def lifespan(app):
    state.redis = aioredis.from_url(settings.redis_url)
    state.qdrant = AsyncQdrantClient(url=settings.qdrant_url, api_key=read_secret(settings.qdrant_api_key),
                                     timeout=int(settings.qdrant_timeout_s))
    state.status = JobStatusStore(state.redis)
    state.queue = _make_queue()
    if hasattr(state.queue, "connect"):
        await state.queue.connect()
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    try:
        # Create the collection once, up front, with the configured sharding/replication.
        await ensure_collection(state.qdrant, settings.qdrant_collection, settings.embedding_dim,
                                settings.qdrant_shard_number, settings.qdrant_replication_factor,
                                settings.qdrant_write_consistency_factor)
    except Exception as exc:
        log.warning("collection_init_deferred", extra={"error": str(exc)})
    scan_task = asyncio.create_task(_startup_scan()) if settings.auto_scan_on_start else None
    yield
    if scan_task is not None and not scan_task.done():
        scan_task.cancel()
    if hasattr(state.queue, "close"):
        await state.queue.close()
    await state.qdrant.close()
    await state.redis.aclose()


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
    return {"ok": all(v is True for v in checks.values()), "checks": checks}


app = create_app(settings.service_name, title="Ingestion API", ready_check=ready_check, lifespan=lifespan,
                 description="Offline pipeline entry point: upload documents and track indexing jobs.")

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._\-]+")


@app.post("/ingest/upload", status_code=202, tags=["ingestion"])
async def upload(file: UploadFile = File(...)):
    name = _SAFE_NAME.sub("_", Path(file.filename or "upload").name)[:150] or "upload"
    if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
        # Rejected at the door, but still logged/counted as an ingestion failure.
        log.warning("upload_rejected", extra={"source": name, "reason": "unsupported_type"})
        raise HTTPException(415, f"unsupported file type; allowed: {sorted(SUPPORTED_SUFFIXES)}")
    dest = Path(settings.upload_dir) / f"{uuid.uuid4().hex[:12]}_{name}"
    limit = settings.max_upload_mb * 1024 * 1024
    size = 0
    with dest.open("wb") as out:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > limit:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"file larger than {settings.max_upload_mb} MiB")
            out.write(chunk)
    job_id = await enqueue_file(dest, name)
    return {"job_id": job_id, "source": name, "bytes": size, "status": "queued"}


class ScanRequest(BaseModel):
    directory: str | None = None


@app.post("/ingest/scan", status_code=202, tags=["ingestion"])
async def scan(req: ScanRequest | None = None):
    allowed = {Path(d).resolve() for d in settings.data_dirs} | {Path(settings.upload_dir).resolve()}
    directories = [Path(req.directory)] if req and req.directory else [Path(d) for d in settings.data_dirs]
    jobs = []
    for directory in directories:
        # Only the configured corpus/upload directories: never an arbitrary path from the request.
        if directory.resolve() not in allowed:
            raise HTTPException(400, "directory must be a dataset or the upload directory")
        if not directory.is_dir():
            raise HTTPException(404, f"directory not found: {directory}")
        jobs += await scan_directory(directory)
    return {"enqueued": len(jobs), "jobs": jobs}


@app.get("/ingest/jobs", tags=["ingestion"])
async def list_jobs(limit: int = 50):
    return {"jobs": await state.status.recent(min(limit, 500))}


@app.get("/ingest/jobs/{job_id}", tags=["ingestion"])
async def get_job(job_id: str):
    rec = await state.status.get(job_id)
    if not rec:
        raise HTTPException(404, "job not found")
    return {"job_id": job_id, **rec}


@app.get("/ingest/stats", tags=["ingestion"])
async def stats():
    out: dict = {"collection": settings.qdrant_collection}
    if isinstance(state.queue, RedisJobQueue):
        out["queue_depth"] = await state.queue.depth()
        out["dead_letters"] = int(await state.redis.llen(state.queue.dead))
        INGEST_QUEUE_DEPTH.set(out["queue_depth"])
    try:
        info = await state.qdrant.get_collection(settings.qdrant_collection)
        out["points"] = info.points_count
        out["status"] = str(info.status)
        facet = await state.qdrant.facet(settings.qdrant_collection, key="source", limit=100, exact=True)
        out["documents"] = {hit.value: hit.count for hit in facet.hits}
    except Exception as exc:
        out["qdrant_error"] = str(exc)
    return out


@app.get("/ingest/documents/{doc_id}/versions", tags=["ingestion"])
async def document_versions(doc_id: str):
    """Stored versions of a document, newest first (bonus B7). Without versioning there is one."""
    from .versioning import list_versions

    versions = await list_versions(state.qdrant, settings.qdrant_collection, doc_id)
    if not versions:
        return JSONResponse({"doc_id": doc_id, "versions": []}, status_code=404)
    return {"doc_id": doc_id, "versioning": settings.document_versioning, "versions": versions}


@app.delete("/ingest/documents/{doc_id}", tags=["ingestion"])
async def delete_document(doc_id: str):
    flt = models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])
    count = (await state.qdrant.count(settings.qdrant_collection, count_filter=flt, exact=True)).count
    if count == 0:
        return JSONResponse({"deleted": 0, "doc_id": doc_id}, status_code=404)
    await state.qdrant.delete(settings.qdrant_collection, points_selector=models.FilterSelector(filter=flt), wait=True)
    log.info("document_deleted", extra={"doc_id": doc_id, "points": count})
    if settings.cache_redis_url:  # cached answers may cite the deleted document (B1)
        try:
            cache = aioredis.from_url(settings.cache_redis_url)
            await cache.incr("rag:index_epoch")
            await cache.aclose()
        except Exception as exc:
            log.warning("query_cache_invalidation_failed", extra={"error": type(exc).__name__})
    return {"deleted": count, "doc_id": doc_id}
