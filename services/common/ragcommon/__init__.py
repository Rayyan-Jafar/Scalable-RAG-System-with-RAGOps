"""Shared building blocks used by every RAG service.

Keeping these in one package guarantees that every service logs the same JSON shape,
exposes the same Prometheus metric names and talks to its peers with the same timeout,
retry and failover policy.
"""

__version__ = "1.0.0"
