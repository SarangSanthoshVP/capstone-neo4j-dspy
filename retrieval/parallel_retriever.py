"""
Parallel Multi-Engine Retriever (`ThreadPoolExecutor`).

Fires SQLite, FAISS Hybrid (BM25 + Dense + RRF), and Neo4j GraphRAG
simultaneously for a single entity, recording individual and wall-clock latencies.
If any single engine fails or is unreachable, the other engines still return
cleanly alongside a tagged error string — never crashing the full request.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

import config
from retrieval.faiss_engine import query_faiss
from retrieval.graph_engine import query_graph
from retrieval.sql_engine import query_sql


@dataclass
class RetrievalResult:
    """Structured bundle returned by `retrieve_all_parallel`."""

    entity: str
    sql_context: str
    faiss_context: str
    graph_context: str
    latencies_ms: dict[str, float] = field(default_factory=dict)
    total_parallel_ms: float = 0.0
    sequential_sum_ms: float = 0.0
    engine_status: dict[str, str] = field(default_factory=dict)

    @property
    def speedup_ratio(self) -> float:
        if self.total_parallel_ms <= 0:
            return 1.0
        return self.sequential_sum_ms / self.total_parallel_ms

    @property
    def healthy_engine_count(self) -> int:
        return sum(1 for status in self.engine_status.values() if status == "ok")

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity": self.entity,
            "sql_context": self.sql_context,
            "faiss_context": self.faiss_context,
            "graph_context": self.graph_context,
            "latencies_ms": self.latencies_ms,
            "total_parallel_ms": round(self.total_parallel_ms, 2),
            "sequential_sum_ms": round(self.sequential_sum_ms, 2),
            "speedup_ratio": round(self.speedup_ratio, 2),
            "engine_status": self.engine_status,
        }


def _timed_call(fn: Callable[[], str], error_tag: str) -> tuple[str, float, str]:
    t0 = time.perf_counter()
    try:
        output = fn()
    except Exception as exc:
        output = f"[{error_tag}] Unexpected failure: {type(exc).__name__}: {exc}"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    status = "error" if output.lstrip().startswith(f"[{error_tag}]") else "ok"
    return output, round(elapsed_ms, 2), status


def retrieve_all_parallel(
    entity: str,
    semantic_query: str | None = None,
    top_k: int = config.DEFAULT_TOP_K,
    neo4j_uri_override: str | None = None,
) -> RetrievalResult:
    """
    Execute all three retrieval engines concurrently via ThreadPoolExecutor.
    Returns a `RetrievalResult` containing all contexts, latencies, and health status.
    """
    graph_uri = neo4j_uri_override or config.NEO4J_URI
    overall_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=3) as executor:
        f_sql = executor.submit(_timed_call, lambda: query_sql(entity), "SQL_ERROR")
        f_faiss = executor.submit(
            _timed_call,
            lambda: query_faiss(entity, query=semantic_query, top_k=top_k),
            "FAISS_ERROR",
        )
        f_graph = executor.submit(
            _timed_call,
            lambda: query_graph(entity, uri=graph_uri),
            "GRAPH_ERROR",
        )

        sql_ctx, sql_ms, sql_status = f_sql.result()
        faiss_ctx, faiss_ms, faiss_status = f_faiss.result()
        graph_ctx, graph_ms, graph_status = f_graph.result()

    total_parallel_ms = (time.perf_counter() - overall_start) * 1000.0
    sequential_sum_ms = sql_ms + faiss_ms + graph_ms

    return RetrievalResult(
        entity=entity,
        sql_context=sql_ctx,
        faiss_context=faiss_ctx,
        graph_context=graph_ctx,
        latencies_ms={
            "sql": sql_ms,
            "faiss": faiss_ms,
            "graph": graph_ms,
        },
        total_parallel_ms=round(total_parallel_ms, 2),
        sequential_sum_ms=round(sequential_sum_ms, 2),
        engine_status={
            "sql": sql_status,
            "faiss": faiss_status,
            "graph": graph_status,
        },
    )
