"""RabbitMQ job queue (bonus B3). Enable with ``QUEUE_BACKEND=rabbitmq``.

Same contract as the Redis reliable queue (``jobqueue.py``), built on broker features instead
of hand-made lists:

=====================  ===========================  ======================================
concern                Redis backend                RabbitMQ backend
=====================  ===========================  ======================================
durability             AOF-persisted list           durable queue + persistent messages
in-flight safety       BLMOVE to a processing list  manual ack; unacked messages are
                       recovered at worker restart  redelivered when the channel closes
back-pressure          one BLMOVE per free slot     ``prefetch_count = worker_concurrency``
retry                  LPUSH with attempt+1         publish with attempt+1, then ack
dead letters           ``<queue>:dead`` list        ``nack(requeue=False)`` → DLX →
                                                    ``<queue>.dead`` queue
=====================  ===========================  ======================================

Job status stays in Redis (``JobStatusStore``) in both modes, so the API is unchanged.
Note: RabbitMQ's ``consumer_timeout`` (default 30 min) must exceed the slowest document
(large scanned PDFs with OCR); the compose service raises it to 2 h.
"""

from __future__ import annotations

import asyncio
import contextlib

import aio_pika
from aio_pika.abc import AbstractIncomingMessage

from ragcommon.logging import get_logger, request_id_var
from ragcommon.metrics import INGEST_IN_PROGRESS, INGEST_QUEUE_DEPTH

from .jobqueue import Job

log = get_logger(__name__)


def _queue_args(name: str) -> dict:
    # Rejected messages (nack requeue=False) are routed by the default exchange to <name>.dead.
    return {"x-dead-letter-exchange": "", "x-dead-letter-routing-key": f"{name}.dead"}


async def _declare(channel: aio_pika.abc.AbstractChannel, name: str) -> aio_pika.abc.AbstractQueue:
    await channel.declare_queue(f"{name}.dead", durable=True)
    return await channel.declare_queue(name, durable=True, arguments=_queue_args(name))


def _message(job: Job) -> aio_pika.Message:
    return aio_pika.Message(body=job.dumps().encode(), delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                            message_id=job.job_id, content_type="application/json")


class RabbitJobQueue:
    """Producer side, used by ingestion-api. Connects lazily and reconnects (connect_robust)."""

    def __init__(self, url: str, name: str):
        self.url = url
        self.name = name
        self._conn: aio_pika.abc.AbstractRobustConnection | None = None
        self._channel: aio_pika.abc.AbstractChannel | None = None
        self._lock = asyncio.Lock()

    async def _ch(self) -> aio_pika.abc.AbstractChannel:
        async with self._lock:
            if self._channel is None or self._channel.is_closed:
                if self._conn is None or self._conn.is_closed:
                    self._conn = await aio_pika.connect_robust(self.url)
                # Publisher confirms: enqueue() returns only after the broker has stored the job.
                self._channel = await self._conn.channel(publisher_confirms=True)
                await _declare(self._channel, self.name)
            return self._channel

    async def enqueue(self, job: Job) -> None:
        ch = await self._ch()
        await ch.default_exchange.publish(_message(job), routing_key=self.name)

    async def depth(self) -> int:
        ch = await self._ch()
        q = await ch.declare_queue(self.name, passive=True, robust=False)
        return int(q.declaration_result.message_count or 0)

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()


async def handle_message(msg: AbstractIncomingMessage, process_job, republish) -> str:
    """Run one delivery through ``process_job`` and settle it. Returns the outcome."""
    try:
        job = Job.loads(msg.body)
    except Exception:
        log.error("rabbit_message_unparseable", extra={"message_id": msg.message_id})
        await msg.reject(requeue=False)  # → dead-letter queue
        return "dead"
    token = request_id_var.set(job.request_id or job.job_id)
    INGEST_IN_PROGRESS.inc()
    try:
        outcome = await process_job(job)
    except Exception as exc:  # process_job handles known errors; this is a bug guard
        log.exception("rabbit_job_crashed", extra={"job_id": job.job_id, "error": str(exc)})
        outcome = "retry"
    finally:
        INGEST_IN_PROGRESS.dec()
        request_id_var.reset(token)
    if outcome == "ack":
        await msg.ack()
    elif outcome in ("retry", "requeue"):
        if outcome == "retry":  # lock contention ("requeue") is not a failed attempt
            job.attempt += 1
        # Publish the updated job (confirmed) before acking the old one: a crash in between
        # duplicates the job, which content-hash dedup makes harmless.
        await republish(job)
        await msg.ack()
    else:
        await msg.nack(requeue=False)  # dead letter
    return outcome


async def run_rabbit_consumer(settings, state, process_job) -> None:
    """Consumer side, used by ingestion-worker. Runs until cancelled; reconnects on broker loss."""
    while not state.stopping.is_set():
        try:
            await _consume(settings, state, process_job)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("rabbit_consumer_error_reconnecting", extra={"error": f"{type(exc).__name__}: {exc}"})
            await asyncio.sleep(3)


async def _consume(settings, state, process_job) -> None:
    conn = await aio_pika.connect_robust(settings.rabbitmq_url)
    async with conn:
        channel = await conn.channel(publisher_confirms=True)
        # At most worker_concurrency unacked jobs per worker: RabbitMQ spreads the rest over
        # the other replicas, which is the queue-level load balancing for the offline pipeline.
        await channel.set_qos(prefetch_count=max(1, settings.worker_concurrency))
        queue = await _declare(channel, settings.queue_name)
        log.info("consumer_started", extra={"backend": "rabbitmq", "queue": settings.queue_name,
                                            "prefetch": settings.worker_concurrency})

        async def republish(job: Job) -> None:
            await channel.default_exchange.publish(_message(job), routing_key=settings.queue_name)

        async def on_message(msg: AbstractIncomingMessage) -> None:
            await handle_message(msg, process_job, republish)

        consumer_tag = await queue.consume(on_message)
        try:
            while not state.stopping.is_set():
                with contextlib.suppress(Exception):
                    # robust=False: a passive probe must not replace the durable declaration
                    # that connect_robust replays after a reconnect.
                    q = await channel.declare_queue(settings.queue_name, passive=True, robust=False)
                    INGEST_QUEUE_DEPTH.set(q.declaration_result.message_count or 0)
                await asyncio.sleep(5)
        finally:
            with contextlib.suppress(Exception):
                await queue.cancel(consumer_tag)
