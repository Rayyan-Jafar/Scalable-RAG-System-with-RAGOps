"""Generate the Grafana dashboards (JSON) from compact Python definitions.

    python monitoring/grafana/build_dashboards.py

Dashboards are provisioned read-only from monitoring/grafana/dashboards/. Editing this
script and regenerating keeps them reviewable in git (a 3,000-line JSON diff is not).
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).parent / "dashboards"
PROM = {"type": "prometheus", "uid": "prometheus"}
LOKI = {"type": "loki", "uid": "loki"}

_id = 0


def _next_id() -> int:
    global _id
    _id += 1
    return _id


def target(expr: str, legend: str = "", ds=PROM, ref: str = "A", instant: bool = False) -> dict:
    t = {"datasource": ds, "expr": expr, "legendFormat": legend, "refId": ref}
    if instant:
        t["instant"] = True
        t["range"] = False
    return t


def ts(title, targets, x, y, w=12, h=8, unit="short", desc="", stack=False, min0=True):
    return {
        "id": _next_id(), "type": "timeseries", "title": title, "description": desc, "datasource": PROM,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "fieldConfig": {"defaults": {"unit": unit, "min": 0 if min0 else None, "custom": {
            "lineWidth": 2, "fillOpacity": 15 if stack else 5, "showPoints": "never",
            "stacking": {"mode": "normal" if stack else "none"}}}, "overrides": []},
        "options": {"legend": {"displayMode": "table", "placement": "bottom", "calcs": ["mean", "max", "lastNotNull"]},
                    "tooltip": {"mode": "multi", "sort": "desc"}},
        # refIds must be unique within a panel: assign A, B, C... by position.
        "targets": [{**(target(*t) if isinstance(t, tuple) else t), "refId": chr(65 + i)} for i, t in enumerate(targets)],
    }


def stat(title, expr, x, y, w=4, h=4, unit="short", desc="", thresholds=None, decimals=None):
    steps = thresholds or [{"color": "green", "value": None}]
    return {
        "id": _next_id(), "type": "stat", "title": title, "description": desc, "datasource": PROM,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "fieldConfig": {"defaults": {"unit": unit, "decimals": decimals,
                                     "thresholds": {"mode": "absolute", "steps": steps}}, "overrides": []},
        "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "background", "graphMode": "area"},
        "targets": [target(expr)],
    }


def row(title, y):
    return {"id": _next_id(), "type": "row", "title": title, "collapsed": False, "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}}


def logs(title, expr, x, y, w=24, h=12):
    return {"id": _next_id(), "type": "logs", "title": title, "datasource": LOKI, "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "options": {"showTime": True, "wrapLogMessage": True, "enableLogDetails": True, "sortOrder": "Descending",
                        "prettifyLogMessage": False},
            "targets": [target(expr, ds=LOKI)]}


def dashboard(uid, title, panels, templating=None, refresh="10s", time_from="now-30m", tags=("ragops",)):
    return {
        "uid": uid, "title": title, "tags": list(tags), "timezone": "browser", "schemaVersion": 39, "version": 1,
        "refresh": refresh, "time": {"from": time_from, "to": "now"}, "editable": False,
        "templating": {"list": templating or []}, "panels": panels, "annotations": {"list": []},
        "links": [{"type": "dashboards", "tags": ["ragops"], "asDropdown": True, "title": "RAGOps dashboards"}],
    }


Q = 'service="query-api", route="/v1/query"'
RED, YELLOW, GREEN = "red", "yellow", "green"


def overview():
    p = [
        row("Golden signals — online pipeline (query-api /v1/query)", 0),
        stat("Throughput", f'sum(rate(rag_http_requests_total{{{Q}}}[1m]))', 0, 1, unit="reqps", decimals=2,
             desc="Queries per second over the last minute"),
        stat("Error rate", f'sum(rate(rag_http_requests_total{{{Q},status=~"5.."}}[2m])) / clamp_min(sum(rate(rag_http_requests_total{{{Q}}}[2m])), 1e-9)',
             4, 1, unit="percentunit", decimals=2,
             thresholds=[{"color": GREEN, "value": None}, {"color": YELLOW, "value": 0.01}, {"color": RED, "value": 0.05}]),
        stat("P50 latency", 'histogram_quantile(0.50, sum by (le) (rate(rag_query_duration_seconds_bucket[5m])))', 8, 1, unit="s", decimals=2),
        stat("P95 latency", 'histogram_quantile(0.95, sum by (le) (rate(rag_query_duration_seconds_bucket[5m])))', 12, 1, unit="s", decimals=2,
             thresholds=[{"color": GREEN, "value": None}, {"color": YELLOW, "value": 5}, {"color": RED, "value": 8}]),
        stat("P99 latency", 'histogram_quantile(0.99, sum by (le) (rate(rag_query_duration_seconds_bucket[5m])))', 16, 1, unit="s", decimals=2),
        stat("Abstention rate", 'sum(rate(rag_queries_total{outcome="abstained"}[15m])) / clamp_min(sum(rate(rag_queries_total{outcome=~"answered|abstained"}[15m])), 1e-9)',
             20, 1, unit="percentunit", decimals=1),
        ts("End-to-end latency percentiles", [
            ('histogram_quantile(0.50, sum by (le) (rate(rag_query_duration_seconds_bucket[1m])))', "P50"),
            ('histogram_quantile(0.95, sum by (le) (rate(rag_query_duration_seconds_bucket[1m])))', "P95", PROM, "B"),
            ('histogram_quantile(0.99, sum by (le) (rate(rag_query_duration_seconds_bucket[1m])))', "P99", PROM, "C"),
        ], 0, 5, unit="s"),
        ts("Stage latency (P95)", [
            ('histogram_quantile(0.95, sum by (le, stage) (rate(rag_stage_duration_seconds_bucket[1m])))', "{{stage}}"),
            ('histogram_quantile(0.95, sum by (le) (rate(rag_qdrant_query_seconds_bucket{mode=~"dense|hybrid"}[1m])))', "qdrant search", PROM, "B"),
            ('histogram_quantile(0.95, sum by (le) (rate(rag_llm_request_seconds_bucket[1m])))', "llm api call", PROM, "C"),
        ], 12, 5, unit="s", desc="Where the time goes: embedding vs retrieval vs generation"),
        ts("Queries by outcome", [('sum by (outcome) (rate(rag_queries_total[1m]))', "{{outcome}}")], 0, 13, unit="reqps", stack=True),
        ts("HTTP status codes (query-api)", [(f'sum by (status) (rate(rag_http_requests_total{{{Q}}}[1m]))', "{{status}}")], 12, 13, unit="reqps", stack=True),

        row("LLM usage & cost", 21),
        stat("Tokens (1h)", 'sum(increase(rag_llm_tokens_total[1h]))', 0, 22, unit="short", decimals=0),
        stat("LLM cost (1h)", 'sum(increase(rag_llm_cost_usd_total[1h]))', 4, 22, unit="currencyUSD", decimals=4),
        stat("Cost per answered query", 'sum(increase(rag_llm_cost_usd_total[1h])) / clamp_min(sum(increase(rag_queries_total{outcome="answered"}[1h])), 1)',
             8, 22, unit="currencyUSD", decimals=6),
        stat("LLM errors (15m)", 'sum(increase(rag_llm_errors_total[15m]))', 12, 22, decimals=0,
             thresholds=[{"color": GREEN, "value": None}, {"color": RED, "value": 1}]),
        stat("LLM retries (15m)", 'sum(increase(rag_llm_retries_total[15m]))', 16, 22, decimals=0,
             thresholds=[{"color": GREEN, "value": None}, {"color": YELLOW, "value": 1}]),
        stat("Cache hit ratio", 'sum(rate(rag_queries_total{outcome="cache_hit"}[15m])) / clamp_min(sum(rate(rag_queries_total[15m])), 1e-9)',
             20, 22, unit="percentunit", decimals=1),
        ts("Token consumption", [('sum by (type) (rate(rag_llm_tokens_total[1m]))', "{{type}} tokens/s")], 0, 26, w=6, stack=True),
        ts("Estimated LLM spend (USD/hour)", [('sum by (model) (rate(rag_llm_cost_usd_total[5m])) * 3600', "{{model}}")], 6, 26, w=6, unit="currencyUSD"),
        ts("LLM failures & retries", [('sum by (reason) (rate(rag_llm_errors_total[1m]))', "error: {{reason}}"),
                                      ('sum by (reason) (rate(rag_llm_retries_total[1m]))', "retry: {{reason}}", PROM, "B")], 12, 26, w=6),
        ts("Provider quota remaining", [('min by (model, kind) (rag_llm_ratelimit_remaining)', "{{model}} {{kind}}")], 18, 26, w=6,
           desc="From the provider's x-ratelimit-remaining-* headers. On Groq: requests = daily request quota (RPD), tokens = tokens per minute (TPM)."),

        row("Retrieval quality signals", 34),
        ts("Top retrieval score (P10 / P50 / P90)", [
            ('histogram_quantile(0.10, sum by (le) (rate(rag_retrieval_top_score_bucket[5m])))', "P10"),
            ('histogram_quantile(0.50, sum by (le) (rate(rag_retrieval_top_score_bucket[5m])))', "P50", PROM, "B"),
            ('histogram_quantile(0.90, sum by (le) (rate(rag_retrieval_top_score_bucket[5m])))', "P90", PROM, "C"),
        ], 0, 35, unit="none", desc="Cosine similarity of the best chunk. A drop means queries drift away from the indexed content."),
        ts("Abstentions by reason", [('sum by (reason) (rate(rag_abstentions_total[5m]))', "{{reason}}")], 12, 35, unit="reqps", stack=True),

        row("Scaling & load balancing", 43),
        ts("Healthy replicas per service", [('sum by (job) (up{job=~"query-api|embedding|retrieval|generation|ingestion-worker"})', "{{job}}")],
           0, 44, w=8, desc="Replicas discovered via DNS service discovery and currently scrapeable"),
        ts("Requests per replica — embedding", [('sum by (instance) (rate(rag_http_requests_total{service="embedding", route="/embed"}[1m]))', "{{instance}}")],
           8, 44, w=8, unit="reqps", desc="Even lines = load is balanced across replicas"),
        ts("Requests per replica — query-api", [(f'sum by (instance) (rate(rag_http_requests_total{{{Q}}}[1m]))', "{{instance}}")],
           16, 44, w=8, unit="reqps"),
        ts("In-flight requests per service", [('sum by (service) (rag_http_requests_in_flight)', "{{service}}")], 0, 52, w=8),
        ts("Upstream retries / replica ejections", [
            ('sum by (target, reason) (rate(rag_upstream_retries_total[1m]))', "retry {{target}} {{reason}}"),
            ('sum by (target) (rate(rag_upstream_ejections_total[1m]))', "eject {{target}}", PROM, "B")], 8, 52, w=8),
        ts("Rejected by admission control", [('sum(rate(rag_queries_total{outcome="rejected"}[1m]))', "rejected/s")], 16, 52, w=8, unit="reqps",
           desc="Backpressure: queries shed with 503 when a replica's in-flight limit is reached"),
    ]
    return dashboard("rag-overview", "RAG — Overview (online pipeline)", p)


def resources():
    svc = 'container_label_com_docker_compose_project="ragops"'
    p = [
        row("Per-service resources (cAdvisor)", 0),
        ts("CPU usage by service (cores)", [(f'sum by (container_label_com_docker_compose_service) (rate(container_cpu_usage_seconds_total{{{svc}}}[1m]))',
                                            "{{container_label_com_docker_compose_service}}")], 0, 1, unit="short"),
        ts("Memory working set by service", [(f'sum by (container_label_com_docker_compose_service) (container_memory_working_set_bytes{{{svc}}})',
                                             "{{container_label_com_docker_compose_service}}")], 12, 1, unit="bytes"),
        ts("Network RX by service", [(f'sum by (container_label_com_docker_compose_service) (rate(container_network_receive_bytes_total{{{svc}}}[1m]))',
                                     "{{container_label_com_docker_compose_service}}")], 0, 9, unit="Bps"),
        ts("CPU throttling (limit reached)", [(f'sum by (container_label_com_docker_compose_service) (rate(container_cpu_cfs_throttled_seconds_total{{{svc}}}[1m]))',
                                              "{{container_label_com_docker_compose_service}}")], 12, 9, unit="s",
           desc="Seconds per second a service was throttled by its CPU limit — a saturation signal"),
        row("Per-replica process metrics (from the Python services themselves)", 17),
        ts("Process CPU by replica (cores)", [('rate(process_cpu_seconds_total{job=~"query-api|embedding|retrieval|generation|ingestion-.*"}[1m])', "{{job}} {{instance}}")],
           0, 18, unit="short"),
        ts("Process RSS by replica", [('process_resident_memory_bytes{job=~"query-api|embedding|retrieval|generation|ingestion-.*"}', "{{job}} {{instance}}")],
           12, 18, unit="bytes"),
    ]
    return dashboard("rag-resources", "RAG — Resources (CPU / memory)", p)


def ingestion():
    p = [
        row("Offline pipeline", 0),
        stat("Documents indexed", 'sum(rag_ingestion_documents_total{status="indexed"})', 0, 1, decimals=0),
        stat("Duplicates skipped", 'sum(rag_ingestion_documents_total{status="duplicate"})', 4, 1, decimals=0),
        stat("Failed documents", 'sum(rag_ingestion_documents_total{status="failed"})', 8, 1, decimals=0,
             thresholds=[{"color": GREEN, "value": None}, {"color": RED, "value": 1}]),
        stat("Chunks indexed", 'sum(rag_ingestion_chunks_total)', 12, 1, decimals=0),
        stat("Queue depth", 'max(rag_ingestion_queue_depth)', 16, 1, decimals=0),
        stat("Active workers", 'sum(up{job="ingestion-worker"})', 20, 1, decimals=0),
        ts("Ingestion throughput", [('sum(rate(rag_ingestion_chunks_total[1m]))', "chunks/s"),
                                    ('sum(rate(rag_ingestion_documents_total{status="indexed"}[1m]))', "documents/s", PROM, "B")], 0, 5),
        ts("Documents by status", [('sum by (status) (increase(rag_ingestion_documents_total[5m]))', "{{status}}")], 12, 5, stack=True),
        ts("Stage latency per document (P95)", [('histogram_quantile(0.95, sum by (le, stage) (rate(rag_ingestion_document_seconds_bucket[5m])))', "{{stage}}")],
           0, 13, unit="s"),
        ts("Failures by reason", [('sum by (reason) (increase(rag_ingestion_failures_total[5m]))', "{{reason}}")], 12, 13, stack=True),
        ts("Jobs in progress per worker", [('rag_ingestion_jobs_in_progress', "{{instance}}")], 0, 21),
        ts("Embedding service load during ingestion", [('sum by (kind) (rate(rag_embedding_texts_total[1m]))', "{{kind}} texts/s")], 12, 21),
        logs("Ingestion logs", '{service=~"ingestion-.*"} | json | line_format "{{.level}} {{.msg}} {{.source}} {{.reason}} {{.error}}"', 0, 29),
    ]
    return dashboard("rag-ingestion", "RAG — Ingestion (offline pipeline)", p)


def qdrant():
    p = [
        row("Qdrant cluster", 0),
        stat("Points in collection", 'max(rag_qdrant_collection_points)', 0, 1, decimals=0),
        stat("Vectors (all collections, per node sum)", 'sum(collections_vector_total)', 4, 1, decimals=0,
             desc="Includes replicas: each replicated point is counted on every node holding it"),
        stat("Nodes up", 'sum(up{job="qdrant"})', 8, 1, decimals=0,
             thresholds=[{"color": RED, "value": None}, {"color": YELLOW, "value": 2}, {"color": GREEN, "value": 3}]),
        stat("Collection green", 'min(rag_qdrant_collection_green)', 12, 1, decimals=0,
             thresholds=[{"color": RED, "value": None}, {"color": GREEN, "value": 1}]),
        stat("Segments", 'max(rag_qdrant_collection_segments)', 16, 1, decimals=0),
        stat("Est. vector storage (x RF)", 'max(rag_qdrant_collection_points) * 384 * 4 * 2', 20, 1, unit="bytes",
             desc="points x 384 dims x 4 bytes x replication factor 2 (vectors only, excludes payload and HNSW graph)"),
        ts("Search latency seen by retrieval service", [
            ('histogram_quantile(0.50, sum by (le, mode) (rate(rag_qdrant_query_seconds_bucket[1m])))', "P50 {{mode}}"),
            ('histogram_quantile(0.95, sum by (le, mode) (rate(rag_qdrant_query_seconds_bucket[1m])))', "P95 {{mode}}", PROM, "B")], 0, 5, unit="s"),
        ts("Qdrant REST avg response time by node", [('max by (instance) (rest_responses_avg_duration_seconds)', "{{instance}}")], 12, 5, unit="s"),
        ts("Qdrant REST requests by node", [('sum by (instance) (rate(rest_responses_total[1m]))', "{{instance}}")], 0, 13, unit="reqps",
           desc="Requests spread over nodes; with failover, a dead node's share moves to the others"),
        ts("Qdrant memory (resident) by node", [('memory_resident_bytes{job="qdrant"}', "{{instance}}")], 12, 13, unit="bytes"),
        ts("Cluster peers seen by each node", [('cluster_peers_total', "{{instance}}")], 0, 21, desc="3 = healthy 3-node cluster"),
        ts("Qdrant failed responses", [('sum by (instance) (rate(rest_responses_fail_total[1m]))', "{{instance}}")], 12, 21, unit="reqps"),
    ]
    return dashboard("rag-qdrant", "RAG — Qdrant vector database", p)


def logs_dash():
    templ = [
        {"name": "service", "type": "query", "datasource": LOKI, "query": "label_values(service)", "refresh": 2,
         "includeAll": True, "multi": True, "current": {"text": "All", "value": "$__all"}},
        {"name": "request_id", "type": "textbox", "label": "request_id", "query": "", "current": {"text": "", "value": ""}},
        {"name": "search", "type": "textbox", "label": "text search", "query": "", "current": {"text": "", "value": ""}},
    ]
    vol = {"id": _next_id(), "type": "timeseries", "title": "Log volume by level", "datasource": LOKI,
           "gridPos": {"x": 0, "y": 0, "w": 24, "h": 7},
           "fieldConfig": {"defaults": {"custom": {"stacking": {"mode": "normal"}, "fillOpacity": 30, "drawStyle": "bars"}}, "overrides": []},
           "targets": [target('sum by (level) (count_over_time({service=~"$service"} [1m]))', "{{level}}", LOKI)]}
    p = [
        vol,
        logs("Logs (filter by service, request_id, text)", '{service=~"$service"} |= "$request_id" |= "$search"', 0, 7, h=14),
        logs("Errors and warnings", '{service=~"$service", level=~"error|warning"}', 0, 21, h=10),
        logs("LLM API failures", '{service="generation"} | json | msg=~"llm_.*(failed|rejected|retry|circuit).*"', 0, 31, h=8),
    ]
    return dashboard("rag-logs", "RAG — Centralized logs (Loki)", p, templating=templ)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("rag-overview", overview), ("rag-resources", resources), ("rag-ingestion", ingestion),
                     ("rag-qdrant", qdrant), ("rag-logs", logs_dash)]:
        (OUT / f"{name}.json").write_text(json.dumps(fn(), indent=2), encoding="utf-8")
        print("wrote", OUT / f"{name}.json")


if __name__ == "__main__":
    main()
