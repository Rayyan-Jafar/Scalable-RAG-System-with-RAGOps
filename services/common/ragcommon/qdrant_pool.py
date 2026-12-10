"""Qdrant client with failover across cluster nodes.

In a Qdrant cluster every node accepts every request and forwards it to the nodes holding
the relevant shards. If the node we happen to be connected to dies, a single-URL client
fails even though the data is still available on the other replicas. This wrapper holds
one client per node and, on a connection error or 5xx, retries the same call on the next
node. Combined with ``replication_factor >= 2`` this keeps retrieval working while any one
node is down (brief §9, "Qdrant node fails").

Usage is a drop-in for ``AsyncQdrantClient``: ``await pool.query_points(...)``.
"""

from __future__ import annotations

import itertools

from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from .logging import get_logger

log = get_logger("ragcommon.qdrant_pool")


class QdrantPool:
    def __init__(self, urls: str | list[str], api_key: str | None = None, timeout: float = 10.0):
        if isinstance(urls, str):
            urls = [u.strip() for u in urls.split(",") if u.strip()]
        if not urls:
            raise ValueError("at least one Qdrant URL is required")
        self.urls = urls
        self.clients = [AsyncQdrantClient(url=u, api_key=api_key, timeout=int(timeout), check_compatibility=False)
                        for u in urls]
        self._preferred = 0
        self._rr = itertools.count()

    def __getattr__(self, name: str):
        attr = getattr(self.clients[0], name)
        if not callable(attr):
            return attr

        async def call(*args, **kwargs):
            n = len(self.clients)
            start = self._preferred
            last_exc: Exception | None = None
            for i in range(n):
                idx = (start + i) % n
                try:
                    result = await getattr(self.clients[idx], name)(*args, **kwargs)
                    if idx != self._preferred:
                        log.warning("qdrant_failover", extra={"from": self.urls[self._preferred], "to": self.urls[idx],
                                                              "op": name})
                        self._preferred = idx
                    return result
                except ResponseHandlingException as exc:  # connection refused / timeout
                    last_exc = exc
                except UnexpectedResponse as exc:
                    if exc.status_code is None or exc.status_code < 500:
                        raise  # 4xx is our bug, not a node failure: don't mask it
                    last_exc = exc
                log.warning("qdrant_node_error", extra={"node": self.urls[idx], "op": name, "error": str(last_exc)[:300]})
            assert last_exc is not None
            raise last_exc

        return call

    async def close(self) -> None:
        for c in self.clients:
            await c.close()
