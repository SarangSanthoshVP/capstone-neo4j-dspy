"""
Step 7 — Compile the DSPy Synthesizer with `BootstrapFewShot`.

Runs parallel retrieval across the 22 training entities (`TRAIN_NAMES`), builds
`dspy.Example` records, optimizes `DueDiligenceSynthesizer` using the
Teacher -> Student model pair (`TEACHER_MODEL` -> `STUDENT_MODEL`), persists the
compiled state to `artifacts/compiled_due_diligence_state.json`, and saves a
post-compilation student reasoning trace to `artifacts/sample_trace.json`.

Usage:
    python compile_dspy.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import dspy

import config
from data.entities_manifest import TRAIN_NAMES, get_entity_by_name
from retrieval.faiss_engine import preload_faiss_resources
from retrieval.parallel_retriever import retrieve_all_parallel
from synthesis.dspy_module import (
    DueDiligenceSynthesizer,
    configure_student_lm,
    get_teacher_lm,
)
from synthesis.judge import audit_prediction, due_diligence_judge


def build_trainset(max_entities: int | None = None) -> list[dspy.Example]:
    """Run parallel retrieval across training startups and wrap as dspy.Example."""
    preload_faiss_resources()
    names = TRAIN_NAMES[:max_entities] if max_entities else TRAIN_NAMES
    examples: list[dspy.Example] = []

    print(f"[Compile] Building trainset from {len(names)} training entities via parallel retrieval...", flush=True)
    for idx, name in enumerate(names, start=1):
        meta = get_entity_by_name(name)
        bundle = retrieve_all_parallel(name)
        ex = dspy.Example(
            entity_name=name,
            sql_context=bundle.sql_context,
            faiss_context=bundle.faiss_context,
            graph_context=bundle.graph_context,
            expected_signal=meta["expected_signal"] if meta else "",
        ).with_inputs("entity_name", "sql_context", "faiss_context", "graph_context")
        examples.append(ex)
        status_str = f"SQL:{bundle.engine_status['sql']} FAISS:{bundle.engine_status['faiss']} GRAPH:{bundle.engine_status['graph']}"
        print(f"  [{idx:02d}/{len(names):02d}] {name:<22} ({bundle.total_parallel_ms:6.1f} ms) | {status_str}", flush=True)

    return examples


def compile_pipeline(
    max_bootstrapped_demos: int = 4,
    max_rounds: int = 1,
    trainset_limit: int | None = None,
    state_path: Path = config.COMPILED_STATE_PATH,
    trace_path: Path = config.SAMPLE_TRACE_PATH,
) -> dict:
    """Compile and save the optimized DSPy module using BootstrapFewShot."""
    print("=" * 64)
    print(" DSPY BOOTSTRAPFEWSHOT COMPILATION")
    print("=" * 64)
    print(f"Student LM : {config.STUDENT_MODEL}")
    print(f"Teacher LM : {config.TEACHER_MODEL}")
    print(f"Output     : {state_path}")

    student_lm = configure_student_lm(config.STUDENT_MODEL)
    teacher_lm = get_teacher_lm(config.TEACHER_MODEL)

    # Pre-check Neo4j once so compilation finishes cleanly even if Docker isn't running
    from retrieval.graph_engine import check_neo4j_health
    neo4j_ok, neo4j_msg = check_neo4j_health()
    print(f"Neo4j      : {'ONLINE — ' + neo4j_msg if neo4j_ok else 'OFFLINE — ' + neo4j_msg + ' (re-run after starting Docker Neo4j for full graph demos)'}", flush=True)

    # Fallback cleanly if configured teacher model is unavailable in the user's API tier
    try:
        teacher_lm("Respond with OK.")
        active_teacher_name = config.TEACHER_MODEL
    except Exception as exc:
        print(f"[Compile] WARNING: Teacher model '{config.TEACHER_MODEL}' unavailable ({type(exc).__name__}: {exc}).", flush=True)
        print(f"[Compile] Falling back to '{config.STUDENT_MODEL}' as teacher for this run.", flush=True)
        teacher_lm = student_lm
        active_teacher_name = f"{config.STUDENT_MODEL} (fallback)"

    trainset = build_trainset(max_entities=trainset_limit)

    unoptimized = DueDiligenceSynthesizer()
    optimizer = dspy.BootstrapFewShot(
        metric=due_diligence_judge,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=0,
        max_rounds=max_rounds,
    )

    print(f"\n[Compile] Running BootstrapFewShot with teacher={active_teacher_name} ...")
    with dspy.context(lm=teacher_lm):
        compiled = optimizer.compile(
            student=unoptimized,
            trainset=trainset,
        )

    compiled.save(str(state_path))
    print(f"[Compile] Saved compiled DSPy state -> {state_path}")

    # Capture a post-compilation student reasoning trace on Alpha AI
    print("\n[Compile] Running student smoke test with compiled state...")
    prod = DueDiligenceSynthesizer()
    prod.load(str(state_path))

    sample_entity = "Alpha AI"
    sample_bundle = retrieve_all_parallel(sample_entity)
    sample_pred = prod(
        entity_name=sample_entity,
        sql_context=sample_bundle.sql_context,
        faiss_context=sample_bundle.faiss_context,
        graph_context=sample_bundle.graph_context,
    )
    sample_report = audit_prediction(
        sample_pred,
        example=dspy.Example(
            entity_name=sample_entity,
            sql_context=sample_bundle.sql_context,
            expected_signal="INVEST",
        ),
    )

    trace_payload = {
        "entity": sample_entity,
        "student_model": config.STUDENT_MODEL,
        "teacher_model": active_teacher_name,
        "trainset_size": len(trainset),
        "max_bootstrapped_demos": max_bootstrapped_demos,
        "engine_status": sample_bundle.engine_status,
        "reasoning": str(getattr(sample_pred, "reasoning", "") or ""),
        "prediction": {
            "verdict": getattr(sample_pred, "verdict", ""),
            "conviction_score": getattr(sample_pred, "conviction_score", ""),
            "key_financials_cited": getattr(sample_pred, "key_financials_cited", ""),
            "qualitative_signals": getattr(sample_pred, "qualitative_signals", ""),
            "graph_risk_or_edge": getattr(sample_pred, "graph_risk_or_edge", ""),
            "executive_rationale": getattr(sample_pred, "executive_rationale", ""),
        },
        "judge_report": sample_report.to_dict(),
    }
    trace_path.write_text(json.dumps(trace_payload, indent=2), encoding="utf-8")

    print(f"[Compile] Sample verdict: {trace_payload['prediction']['verdict']} "
          f"(score={trace_payload['prediction']['conviction_score']}) | "
          f"Judge passed: {sample_report.passed}")
    print(f"[Compile] Saved sample reasoning trace -> {trace_path}")
    return trace_payload


if __name__ == "__main__":
    compile_pipeline()
    sys.exit(0)
