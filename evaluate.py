"""
Step 8 — Analyze & Compare Uncompiled Baseline vs Compiled DSPy Synthesizer.

Evaluates BOTH the uncompiled `DueDiligenceSynthesizer` and the compiled
BootstrapFewShot state (`artifacts/compiled_due_diligence_state.json`) across
the 6 HELD-OUT entities that were NEVER included in compilation.

Outputs:
  - `artifacts/eval_comparison.json`
  - `artifacts/eval_comparison.md` (ready-to-quote side-by-side table & example)

Usage:
    python evaluate.py
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

import dspy

import config
from data.entities_manifest import HELD_OUT_NAMES, get_entity_by_name
from retrieval.faiss_engine import preload_faiss_resources
from retrieval.parallel_retriever import retrieve_all_parallel
from synthesis.dspy_module import (
    DueDiligenceSynthesizer,
    configure_student_lm,
    load_compiled_synthesizer,
)
from synthesis.judge import audit_prediction


def _run_module(module: DueDiligenceSynthesizer, entity: str, bundle) -> dict[str, Any]:
    meta = get_entity_by_name(entity)
    expected = meta["expected_signal"] if meta else ""

    t0 = time.perf_counter()
    pred = module(
        entity_name=entity,
        sql_context=bundle.sql_context,
        faiss_context=bundle.faiss_context,
        graph_context=bundle.graph_context,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    ex = dspy.Example(
        entity_name=entity,
        sql_context=bundle.sql_context,
        expected_signal=expected,
    )
    report = audit_prediction(pred, example=ex)

    return {
        "entity": entity,
        "expected_signal": expected,
        "latency_ms": latency_ms,
        "reasoning": str(getattr(pred, "reasoning", "") or ""),
        "verdict": str(getattr(pred, "verdict", "")).strip(),
        "conviction_score": str(getattr(pred, "conviction_score", "")).strip(),
        "key_financials_cited": str(getattr(pred, "key_financials_cited", "")).strip(),
        "qualitative_signals": str(getattr(pred, "qualitative_signals", "")).strip(),
        "graph_risk_or_edge": str(getattr(pred, "graph_risk_or_edge", "")).strip(),
        "executive_rationale": str(getattr(pred, "executive_rationale", "")).strip(),
        "judge": report.to_dict(),
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows) or 1
    judge_pass = sum(1 for r in rows if r["judge"]["passed"])
    signal_match = sum(1 for r in rows if r["judge"]["checks"].get("matches_expected_signal", False))
    avg_rule_score = sum(r["judge"]["score_fraction"] for r in rows) / n
    strict_format = sum(
        1
        for r in rows
        if r["judge"]["checks"].get("valid_verdict_enum", False)
        and r["judge"]["checks"].get("valid_score_range", False)
        and r["judge"]["checks"].get("verdict_score_consistent", False)
    )
    hype_free = sum(1 for r in rows if r["judge"]["checks"].get("no_banned_hype_words", False))
    avg_latency = sum(r["latency_ms"] for r in rows) / n

    return {
        "count": len(rows),
        "judge_pass_count": judge_pass,
        "judge_pass_rate": round(judge_pass / n, 3),
        "signal_accuracy": round(signal_match / n, 3),
        "avg_rule_score": round(avg_rule_score, 3),
        "strict_format_rate": round(strict_format / n, 3),
        "hype_free_rate": round(hype_free / n, 3),
        "avg_latency_ms": round(avg_latency, 1),
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    b = payload["baseline_summary"]
    c = payload["compiled_summary"]
    lines = [
        "# Uncompiled vs Compiled Evaluation (Held-Out Set)",
        "",
        f"- **Student Model**: `{payload['student_model']}`",
        f"- **Held-Out Entities**: {', '.join(payload['held_out_entities'])} ({b['count']} unseen during compilation)",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Uncompiled Baseline | Compiled (`BootstrapFewShot`) | Delta |",
        "|---|---:|---:|---:|",
        f"| Judge Full Pass Rate | {b['judge_pass_count']}/{b['count']} ({b['judge_pass_rate']*100:.1f}%) | {c['judge_pass_count']}/{c['count']} ({c['judge_pass_rate']*100:.1f}%) | {(c['judge_pass_rate']-b['judge_pass_rate'])*100:+.1f}% |",
        f"| Expected Signal Accuracy | {b['signal_accuracy']*100:.1f}% | {c['signal_accuracy']*100:.1f}% | {(c['signal_accuracy']-b['signal_accuracy'])*100:+.1f}% |",
        f"| Avg Rule Compliance Score | {b['avg_rule_score']*100:.1f}% | {c['avg_rule_score']*100:.1f}% | {(c['avg_rule_score']-b['avg_rule_score'])*100:+.1f}% |",
        f"| Strict Verdict/Score Format | {b['strict_format_rate']*100:.1f}% | {c['strict_format_rate']*100:.1f}% | {(c['strict_format_rate']-b['strict_format_rate'])*100:+.1f}% |",
        f"| Hype-Free Rate (0 Banned Words) | {b['hype_free_rate']*100:.1f}% | {c['hype_free_rate']*100:.1f}% | {(c['hype_free_rate']-b['hype_free_rate'])*100:+.1f}% |",
        f"| Avg Synthesis Latency | {b['avg_latency_ms']:.1f} ms | {c['avg_latency_ms']:.1f} ms | {c['avg_latency_ms']-b['avg_latency_ms']:+.1f} ms |",
        "",
        "## Per-Entity Held-Out Breakdown",
        "",
        "| Entity | Expected | Baseline Verdict (Score) | Baseline Judge | Compiled Verdict (Score) | Compiled Judge |",
        "|---|---|---|---|---|---|",
    ]

    for b_row, c_row in zip(payload["baseline_results"], payload["compiled_results"]):
        b_ok = "PASS" if b_row["judge"]["passed"] else "FAIL"
        c_ok = "PASS" if c_row["judge"]["passed"] else "FAIL"
        lines.append(
            f"| {b_row['entity']} | {b_row['expected_signal']} | "
            f"`{b_row['verdict']}` ({b_row['conviction_score']}) | {b_ok} | "
            f"`{c_row['verdict']}` ({c_row['conviction_score']}) | {c_ok} |"
        )

    # Highlight first cross-source conflict case if present, else first held-out
    spotlight_idx = 0
    for i, row in enumerate(payload["compiled_results"]):
        if row["entity"] == "MirageMetrics AI":
            spotlight_idx = i
            break

    sb = payload["baseline_results"][spotlight_idx]
    sc = payload["compiled_results"][spotlight_idx]
    lines.extend(
        [
            "",
            f"## Side-by-Side Spotlight: `{sb['entity']}` (Expected: `{sb['expected_signal']}`)",
            "",
            "| Field | Uncompiled Baseline | Compiled (`BootstrapFewShot`) |",
            "|---|---|---|",
            f"| Verdict | `{sb['verdict']}` | `{sc['verdict']}` |",
            f"| Conviction Score | `{sb['conviction_score']}` | `{sc['conviction_score']}` |",
            f"| Financials Cited | {sb['key_financials_cited']} | {sc['key_financials_cited']} |",
            f"| Qualitative Signals | {sb['qualitative_signals']} | {sc['qualitative_signals']} |",
            f"| Graph Risk / Edge | {sb['graph_risk_or_edge']} | {sc['graph_risk_or_edge']} |",
            f"| Executive Rationale | {sb['executive_rationale']} | {sc['executive_rationale']} |",
            f"| Judge Result | {'PASS' if sb['judge']['passed'] else 'FAIL: ' + '; '.join(sb['judge']['failures'])} | {'PASS' if sc['judge']['passed'] else 'FAIL: ' + '; '.join(sc['judge']['failures'])} |",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    print("=" * 64)
    print(" HELD-OUT EVALUATION: UNCOMPILED vs COMPILED DSPY MODULE")
    print("=" * 64)

    configure_student_lm(config.STUDENT_MODEL)
    preload_faiss_resources()

    baseline_module = DueDiligenceSynthesizer()
    compiled_module, is_compiled = load_compiled_synthesizer()
    if not is_compiled:
        print(f"[Eval] ERROR: Compiled state not found at {config.COMPILED_STATE_PATH}. Run `python compile_dspy.py` first.")
        return 1

    baseline_results: list[dict[str, Any]] = []
    compiled_results: list[dict[str, Any]] = []

    for name in HELD_OUT_NAMES:
        bundle = retrieve_all_parallel(name)
        print(f"\n[Eval] Entity: {name} | Engines: {bundle.engine_status} | Parallel: {bundle.total_parallel_ms:.1f} ms")
        b_res = _run_module(baseline_module, name, bundle)
        c_res = _run_module(compiled_module, name, bundle)
        baseline_results.append(b_res)
        compiled_results.append(c_res)
        print(f"  Baseline : {b_res['verdict']:<6} ({b_res['conviction_score']:>3}) | Judge={'PASS' if b_res['judge']['passed'] else 'FAIL'} | {b_res['latency_ms']:.0f} ms")
        print(f"  Compiled : {c_res['verdict']:<6} ({c_res['conviction_score']:>3}) | Judge={'PASS' if c_res['judge']['passed'] else 'FAIL'} | {c_res['latency_ms']:.0f} ms")

    payload = {
        "student_model": config.STUDENT_MODEL,
        "held_out_entities": HELD_OUT_NAMES,
        "baseline_summary": _summarize(baseline_results),
        "compiled_summary": _summarize(compiled_results),
        "baseline_results": baseline_results,
        "compiled_results": compiled_results,
    }

    config.EVAL_REPORT_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_text = _render_markdown(payload)
    config.EVAL_REPORT_MD_PATH.write_text(md_text, encoding="utf-8")

    print("\n" + "=" * 64)
    print(md_text)
    print("=" * 64)
    print(f"Saved JSON report -> {config.EVAL_REPORT_JSON_PATH}")
    print(f"Saved MD report   -> {config.EVAL_REPORT_MD_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
