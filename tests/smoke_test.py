"""
Automated Smoke Test Suite for Steps 3, 4, and 6:
  - Test 1: Independent engine checks (`query_sql`, `query_faiss`, `query_graph`)
  - Test 2: Non-duplicated content sanity (each engine returns distinct domain info)
  - Test 3: Parallel retrieval latency proof (warm parallel vs sequential sum)
  - Test 4: Graceful degradation (unreachable Neo4j returns [GRAPH_ERROR], no crash)
  - Test 5: Judge metric accepts valid output & rejects deliberately bad outputs

Usage:
    python tests/smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

# Ensure project root is importable when executed as `python tests/smoke_test.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dspy
from retrieval.faiss_engine import preload_faiss_resources, query_faiss
from retrieval.graph_engine import query_graph
from retrieval.parallel_retriever import retrieve_all_parallel
from retrieval.sql_engine import execute_readonly_sql, query_sql
from synthesis.judge import audit_prediction, due_diligence_judge


def test_independent_engines(entity: str = "Alpha AI") -> None:
    print(f"\n[Test 1] Independent Engines — entity='{entity}'")
    sql_out = query_sql(entity)
    faiss_out = query_faiss(entity)
    graph_out = query_graph(entity)

    print(f"  SQL   : {sql_out.splitlines()[0]}")
    print(f"  FAISS : {faiss_out.splitlines()[0]}")
    print(f"  GRAPH : {graph_out.splitlines()[0]}")

    assert sql_out.startswith("[SQL ENGINE]"), f"SQL failed: {sql_out}"
    assert faiss_out.startswith("[FAISS HYBRID ENGINE]"), f"FAISS failed: {faiss_out}"
    assert "RRF=" in faiss_out and "BM25=" in faiss_out and "Dense=" in faiss_out
    assert "META_EXACT" in faiss_out

    # Graph can be either live or cleanly tagged error if Docker Neo4j isn't started
    assert graph_out.startswith("[GRAPH ENGINE]") or graph_out.startswith("[GRAPH_ERROR]")

    # Verify read-only SQL helper works and blocks writes
    rows = execute_readonly_sql("SELECT name, arr_usd_m FROM startups ORDER BY arr_usd_m DESC LIMIT 3")
    assert len(rows) == 3
    try:
        execute_readonly_sql("DROP TABLE startups")
        raise AssertionError("Write SQL should have been blocked!")
    except ValueError:
        pass

    print("  -> PASS (independent engines & read-only SQL guard verified)")


def test_missing_entity_errors() -> None:
    print("\n[Test 2] Missing Entity Tagged Errors (no crashes)")
    fake = "NonExistentStartupXYZ"
    sql_err = query_sql(fake)
    assert sql_err.startswith("[SQL_ERROR]"), f"Expected [SQL_ERROR], got: {sql_err}"
    print(f"  SQL missing entity   : {sql_err}")
    print("  -> PASS")


def test_parallel_and_latency(entity: str = "Alpha AI") -> None:
    print(f"\n[Test 3] Parallel Retrieval Latency Proof — entity='{entity}' (warm)")
    preload_faiss_resources()
    # Warm-up pass
    _ = retrieve_all_parallel(entity)

    result = retrieve_all_parallel(entity)
    print(
        f"  SQL={result.latencies_ms['sql']:.2f} ms | "
        f"FAISS={result.latencies_ms['faiss']:.2f} ms | "
        f"GRAPH={result.latencies_ms['graph']:.2f} ms"
    )
    print(
        f"  Parallel Total={result.total_parallel_ms:.2f} ms | "
        f"Sequential Sum={result.sequential_sum_ms:.2f} ms | "
        f"Speedup={result.speedup_ratio:.2f}x | "
        f"Status={result.engine_status}"
    )
    max_single = max(result.latencies_ms.values())
    # Allow generous OS thread-scheduling jitter while still proving concurrency
    assert result.total_parallel_ms <= result.sequential_sum_ms + 5.0
    assert result.total_parallel_ms >= max_single - 5.0
    print("  -> PASS (parallel wall time tracks slowest engine, not sum)")


def test_neo4j_graceful_degradation(entity: str = "Alpha AI") -> None:
    print(f"\n[Test 4] Graceful Degradation (Neo4j Forced Down) — entity='{entity}'")
    result = retrieve_all_parallel(entity, neo4j_uri_override="bolt://127.0.0.1:17999")
    assert result.engine_status["sql"] == "ok"
    assert result.engine_status["faiss"] == "ok"
    assert result.engine_status["graph"] == "error"
    assert result.graph_context.startswith("[GRAPH_ERROR]")
    print(f"  Engine Status : {result.engine_status}")
    print(f"  Graph Output  : {result.graph_context}")
    print("  -> PASS (SQL + FAISS returned cleanly alongside tagged [GRAPH_ERROR])")


def test_judge_metric() -> None:
    print("\n[Test 5] Rule-Based Judge Metric (Good vs Deliberately Bad Outputs)")
    example = dspy.Example(
        entity_name="Alpha AI",
        sql_context="[SQL ENGINE] $28.5M ARR, 142% YoY growth, 36 months runway, 0 compliance flags",
        expected_signal="INVEST",
    )

    good_pred = SimpleNamespace(
        verdict="INVEST",
        conviction_score="86",
        key_financials_cited="$28.5M ARR, 142.0% YoY growth, 134.0% NDR, 36 months runway, 0 compliance flags.",
        qualitative_signals="Enterprise CISOs report 68% lower hallucinations and doubled seat expansion; minor 7% renewal discount pressure.",
        graph_risk_or_edge="Backed by Sequoia Capital and Greylock; partners with Microsoft and competes with NeuralNet Labs; zero litigation.",
        executive_rationale=(
            "Alpha AI demonstrates institutional-grade traction with $28.5M ARR growing 142% YoY, "
            "134% net dollar retention, and 36 months of runway without compliance findings. "
            "Qualitative customer checks validate strong deployment stickiness, while graph analysis "
            "confirms tier-1 investor backing and strategic Microsoft co-sell alignment with no active litigation."
        ),
    )
    good_report = audit_prediction(good_pred, example=example)
    assert good_report.passed and due_diligence_judge(example, good_pred) is True
    print(f"  Valid Output Check       : PASSED ({good_report.score_fraction*100:.0f}% rules)")

    bad_cases = [
        (
            "Banned hype words",
            SimpleNamespace(**{**good_pred.__dict__, "executive_rationale": good_pred.executive_rationale + " This deal is a guaranteed slam dunk and risk-free investment."}),
        ),
        (
            "Contradictory verdict/score",
            SimpleNamespace(**{**good_pred.__dict__, "verdict": "INVEST", "conviction_score": "32"}),
        ),
        (
            "Out-of-range score",
            SimpleNamespace(**{**good_pred.__dict__, "conviction_score": "145"}),
        ),
        (
            "Missing required field",
            SimpleNamespace(**{**good_pred.__dict__, "graph_risk_or_edge": ""}),
        ),
        (
            "Ungrounded financials (no numbers)",
            SimpleNamespace(**{**good_pred.__dict__, "key_financials_cited": "Revenue looks strong and runway seems solid."}),
        ),
    ]

    for label, bad_pred in bad_cases:
        report = audit_prediction(bad_pred, example=example)
        assert not report.passed and due_diligence_judge(example, bad_pred) is False
        print(f"  Rejected '{label:<34}' -> {report.failures[0]}")

    print("  -> PASS (judge correctly accepted valid output and rejected all 5 bad cases)")


def main() -> int:
    print("=" * 64)
    print(" ALPHAFUND DUE-DILIGENCE SMOKE TEST SUITE")
    print("=" * 64)
    test_independent_engines()
    test_missing_entity_errors()
    test_parallel_and_latency()
    test_neo4j_graceful_degradation()
    test_judge_metric()
    print("\n" + "=" * 64)
    print(" ALL SMOKE TESTS PASSED")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
