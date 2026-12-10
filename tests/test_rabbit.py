"""RabbitMQ backend (bonus B3): message settlement and URL assembly, without a broker."""

from __future__ import annotations

import asyncio

import pytest

from conftest import service_module

rabbit = service_module("ingestion", "rabbit")
jobqueue = service_module("ingestion", "jobqueue")
settings_mod = service_module("ingestion", "settings")


class FakeMessage:
    def __init__(self, body: bytes):
        self.body = body
        self.message_id = "m1"
        self.settled: list[str] = []

    async def ack(self):
        self.settled.append("ack")

    async def nack(self, requeue: bool = True):
        self.settled.append(f"nack:{requeue}")

    async def reject(self, requeue: bool = False):
        self.settled.append(f"reject:{requeue}")


def _run(outcome_or_exc, body: bytes | None = None):
    job = jobqueue.Job(path="/data/raw/a.pdf", source="a.pdf", attempt=1)
    msg = FakeMessage(body if body is not None else job.dumps().encode())
    republished: list = []

    async def process_job(j):
        if isinstance(outcome_or_exc, Exception):
            raise outcome_or_exc
        return outcome_or_exc

    async def republish(j):
        republished.append(j)

    outcome = asyncio.run(rabbit.handle_message(msg, process_job, republish))
    return outcome, msg.settled, republished


def test_ack_on_success():
    assert _run("ack") == ("ack", ["ack"], [])


def test_retry_republishes_with_next_attempt_before_ack():
    outcome, settled, republished = _run("retry")
    assert outcome == "retry" and settled == ["ack"]
    assert [j.attempt for j in republished] == [2]


def test_lock_contention_requeue_keeps_attempt():
    _, settled, republished = _run("requeue")
    assert settled == ["ack"] and [j.attempt for j in republished] == [1]


def test_dead_letter_and_poison_message():
    assert _run("dead")[1] == ["nack:False"]
    assert _run("ack", body=b"not json")[:2] == ("dead", ["reject:False"])


def test_unexpected_crash_is_retried():
    outcome, _, republished = _run(RuntimeError("bug"))
    assert outcome == "retry" and republished[0].attempt == 2


def test_rabbitmq_url_requires_password_and_escapes_it(monkeypatch):
    monkeypatch.delenv("RABBITMQ_PASSWORD", raising=False)
    s = settings_mod.IngestionSettings()
    with pytest.raises(RuntimeError):
        _ = s.rabbitmq_url
    monkeypatch.setenv("RABBITMQ_PASSWORD", "p@ss/word")
    assert settings_mod.IngestionSettings().rabbitmq_url == "amqp://rag:p%40ss%2Fword@rabbitmq:5672/"
