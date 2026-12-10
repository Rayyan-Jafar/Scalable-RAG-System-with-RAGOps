"""Structured JSON logging with request IDs and secret redaction.

Every log line is one JSON object on stdout. Docker captures stdout, Grafana Alloy ships it
to Loki, and Loki's ``| json`` parser turns the fields back into queryable labels.

Fields always present: ``ts`` (UTC ISO-8601), ``level``, ``service``, ``logger``, ``msg``,
``request_id`` (``-`` outside a request). Any ``extra={...}`` passed to the logger is added
as top-level fields, e.g. ``duration_ms``, ``doc_ids``, ``error``.
"""

from __future__ import annotations

import contextvars
import datetime as _dt
import json
import logging
import re
import sys
from typing import Any

from .tracing import current_trace_id

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_SERVICE_NAME = "rag-service"

# Attributes that exist on every LogRecord; everything else came in through ``extra``.
_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}

# Values that look like credentials are masked wherever they appear.
_SECRET_PATTERNS = [
    re.compile(r"\b(sk|gsk|pk|rk)[-_][A-Za-z0-9_\-]{12,}"),  # OpenAI / Groq style keys
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"),  # Google API keys
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+"),
]
# Field names that hold credentials. Matched as the *last* name part so that counters such as
# "prompt_tokens" or "token_count" are not masked, while "api_key", "llm_api_key",
# "auth_token", "client_secret" and "Authorization" are.
_SECRET_KEYS = re.compile(r"(?i)(^|[_\-.])(api[_-]?key|authorization|password|passwd|secret|token|credentials?)$")


def redact(value: Any) -> Any:
    if isinstance(value, str):
        for pattern in _SECRET_PATTERNS:
            value = pattern.sub("***REDACTED***", value)
        return value
    if isinstance(value, dict):
        return {
            k: ("***REDACTED***" if _SECRET_KEYS.search(str(k)) else redact(v)) for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": _dt.datetime.fromtimestamp(record.created, tz=_dt.timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "service": _SERVICE_NAME,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        trace_id = current_trace_id()  # bonus B5: links the log line to its trace in Tempo
        if trace_id:
            payload["trace_id"] = trace_id
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(redact(payload), default=str, ensure_ascii=False)


def configure_logging(service_name: str, level: str = "INFO") -> None:
    global _SERVICE_NAME
    _SERVICE_NAME = service_name
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    # Uvicorn's own access log duplicates our access middleware; silence it.
    for noisy in ("uvicorn.access", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    for name in ("uvicorn", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.handlers[:] = []
        lg.propagate = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
