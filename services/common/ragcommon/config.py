"""Settings shared by all services.

Every value comes from environment variables (12-factor). Secrets such as the LLM API key
are read from the environment or from a Docker secret file and are never logged:
``SecretStr`` keeps them out of ``repr()`` and our log formatter redacts anything that
still looks like a key.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class BaseServiceSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore", case_sensitive=False)

    service_name: str = Field(default="rag-service")
    log_level: str = Field(default="INFO")
    environment: str = Field(default="dev")

    # Qdrant (shared by ingestion, retrieval and experiments)
    qdrant_url: str = Field(default="http://qdrant-node1:6333")
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = Field(default="insurance_policies")
    qdrant_timeout_s: float = 10.0
    qdrant_shard_number: int = 3
    qdrant_replication_factor: int = 2
    qdrant_write_consistency_factor: int = 1

    # Embedding model contract. Indexing and querying MUST agree on these two values.
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_dim: int = 384
    sparse_model: str = Field(default="Qdrant/bm25")

    # Tracing (bonus B5). Empty endpoint = tracing disabled.
    otel_exporter_otlp_endpoint: str = ""


def read_secret(value: SecretStr | None, file_path: str | None = None) -> str | None:
    """Return a secret from an env value, falling back to a Docker secret file."""
    if value is not None and value.get_secret_value():
        return value.get_secret_value()
    if file_path and Path(file_path).is_file():
        return Path(file_path).read_text(encoding="utf-8").strip() or None
    return None
