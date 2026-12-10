from __future__ import annotations

from urllib.parse import quote

from pydantic import SecretStr

from ragcommon.config import BaseServiceSettings, read_secret


class IngestionSettings(BaseServiceSettings):
    service_name: str = "ingestion"

    embedding_url: str = "http://embedding:8000"
    embedding_timeout_s: float = 60.0
    redis_url: str = "redis://redis:6379/0"
    # Redis DB of the query cache (bonus B1). When set, the index epoch is bumped after every
    # change to the index so cached answers computed from the old index are never served.
    cache_redis_url: str | None = None

    # Queue backend: "redis" (core) or "rabbitmq" (bonus B3)
    queue_backend: str = "redis"
    # The AMQP URL is assembled from parts so no password needs a default anywhere. The password
    # comes from RABBITMQ_PASSWORD or a Docker secret file (RABBITMQ_PASSWORD_FILE).
    rabbitmq_host: str = "rabbitmq:5672"
    rabbitmq_user: str = "rag"
    rabbitmq_password: SecretStr | None = None
    rabbitmq_password_file: str | None = None
    queue_name: str = "ingest.jobs"

    # Corpus directories, comma-separated: the instructor snapshot (policy wordings) and the
    # supplementary claim-procedure PDFs (the assignment scope includes claim procedures).
    data_dir: str = "/data/raw,/data/supplementary"
    upload_dir: str = "/data/uploads"    # files uploaded through the API (shared volume)
    auto_scan_on_start: bool = True      # enqueue every file in data_dir at startup (dedup makes this idempotent)

    chunk_size: int = 512
    chunk_overlap: float = 0.10
    embed_batch: int = 32
    embed_with_header: bool = True
    tokenizer_model: str = "BAAI/bge-small-en-v1.5"

    max_attempts: int = 3                # transient failures are retried this many times
    lock_ttl_s: int = 600                # per-document lock so two workers don't process the same file
    worker_concurrency: int = 1          # documents processed in parallel per worker container
    document_versioning: bool = False    # bonus B7
    keep_versions: int = 2               # B7: versions retained per doc_id, latest included
    max_upload_mb: int = 50

    @property
    def data_dirs(self) -> list[str]:
        return [d.strip() for d in self.data_dir.split(",") if d.strip()]

    @property
    def rabbitmq_url(self) -> str:
        password = read_secret(self.rabbitmq_password, self.rabbitmq_password_file)
        if not password:
            raise RuntimeError("QUEUE_BACKEND=rabbitmq needs RABBITMQ_PASSWORD (or RABBITMQ_PASSWORD_FILE)")
        return f"amqp://{quote(self.rabbitmq_user, safe='')}:{quote(password, safe='')}@{self.rabbitmq_host}/"
