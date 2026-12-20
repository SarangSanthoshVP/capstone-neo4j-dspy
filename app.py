"""
Step 9 — AlphaFund Startup Due-Diligence Transparency UI (Streamlit).

Displays all three raw retrieval contexts SIDE BY SIDE alongside the compiled
DSPy synthesized verdict, judge audit checklist, parallel latency breakdown,
and Chain-of-Thought reasoning trace — transparency into retrieval, not a chatbot.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import dspy
import streamlit as st

import config
from data.entities_manifest import HELD_OUT_NAMES, TRAIN_NAMES, get_entity_by_name
from retrieval.faiss_engine import preload_faiss_resources
from retrieval.graph_engine import check_neo4j_health
from retrieval.parallel_retriever import retrieve_all_parallel
from synthesis.dspy_module import (
    DueDiligenceSynthesizer,
    configure_student_lm,
    load_compiled_synthesizer,
)
from synthesis.judge import audit_prediction


st.set_page_config(
    page_title="AlphaFund Due-Diligence Transparency UI",
    page_icon="📊",
    layout="wide",
)

# Subtle clean styling
st.markdown(
    """
    <style>
    .verdict-invest {
        background: linear-gradient(135deg, #065f46 0%, #047857 100%);
        color: #ffffff; padding: 1rem 1.25rem; border-radius: 10px;
        font-size: 1.45rem; font-weight: 700; text-align: center;
    }
    .verdict-pass {
        background: linear-gradient(135deg, #7f1d1d 0%, #b91c1c 100%);
        color: #ffffff; padding: 1rem 1.25rem; border-radius: 10px;
        font-size: 1.45rem; font-weight: 700; text-align: center;
    }
    .context-box {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.78rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def _init_faiss() -> bool:
    try:
        preload_faiss_resources()
        return True
    except Exception:
        return False


@st.cache_resource(show_spinner=False)
def _init_dspy(use_compiled: bool):
    configure_student_lm(config.STUDENT_MODEL)
    if use_compiled:
        return load_compiled_synthesizer()
    return DueDiligenceSynthesizer(), False


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Due-Diligence Controls")

    split_choice = st.radio(
        "Entity Pool",
        ["Held-Out Evaluation (6)", "Training Manifest (22)", "Custom Entity"],
        index=0,
    )

    if split_choice == "Held-Out Evaluation (6)":
        entity_name = st.selectbox("Select Startup", HELD_OUT_NAMES)
    elif split_choice == "Training Manifest (22)":
        entity_name = st.selectbox("Select Startup", TRAIN_NAMES)
    else:
        entity_name = st.text_input("Startup Name", value="Alpha AI").strip()

    semantic_override = st.text_input(
        "Optional Hybrid Search Focus Query",
        placeholder="e.g. litigation compliance churn moat",
    )

    st.divider()
    compare_mode = st.checkbox("Compare Compiled vs Uncompiled", value=False)
    simulate_graph_down = st.checkbox(
        "Simulate Neo4j Down (Graceful Degradation)",
        value=False,
        help="Forces Graph Engine to target an unreachable port to verify SQL + FAISS survive.",
    )

    st.divider()
    st.subheader("Engine Health")
    sql_ok = config.SQLITE_DB_PATH.exists()
    faiss_ok = _init_faiss()
    neo4j_ok, neo4j_msg = (False, "Simulated down") if simulate_graph_down else check_neo4j_health()
    compiled_exists = config.COMPILED_STATE_PATH.exists()

    st.markdown(f"- SQLite: {'🟢 Ready' if sql_ok else '🔴 Missing DB'}")
    st.markdown(f"- FAISS Hybrid: {'🟢 Ready' if faiss_ok else '🔴 Missing Index'}")
    st.markdown(f"- Neo4j Graph: {'🟢 ' + neo4j_msg if neo4j_ok else '🟠 ' + neo4j_msg}")
    st.markdown(f"- DSPy State: {'🟢 Compiled' if compiled_exists else '🟡 Uncompiled'}")

    st.caption(
        "Note: On hosted deployments, Neo4j must point to a reachable graph DB "
        "(e.g., AuraDB via `NEO4J_URI`) or run locally via `docker compose up -d neo4j`."
    )

# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.title("AlphaFund Startup Due-Diligence Engine")
st.caption(
    "Parallel Multi-Source Retrieval (SQLite · Hybrid FAISS+BM25+RRF · Neo4j GraphRAG) "
    "→ Single DSPy `ChainOfThought` Compiled Synthesizer"
)

run_btn = st.button("Run Parallel Retrieval & Synthesize Verdict", type="primary", use_container_width=True)

if run_btn:
    if not entity_name:
        st.warning("Please select or enter a startup name.")
        st.stop()

    override_uri = "bolt://127.0.0.1:17999" if simulate_graph_down else None

    with st.spinner(f"Querying SQLite, FAISS Hybrid, and Neo4j in parallel for **{entity_name}**..."):
        bundle = retrieve_all_parallel(
            entity=entity_name,
            semantic_query=semantic_override or None,
            neo4j_uri_override=override_uri,
        )

    # Latency & Engine Status Bar
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("SQLite Latency", f"{bundle.latencies_ms['sql']:.1f} ms", bundle.engine_status["sql"].upper())
    m2.metric("FAISS Hybrid Latency", f"{bundle.latencies_ms['faiss']:.1f} ms", bundle.engine_status["faiss"].upper())
    m3.metric("Neo4j Graph Latency", f"{bundle.latencies_ms['graph']:.1f} ms", bundle.engine_status["graph"].upper())
    m4.metric("Parallel Total", f"{bundle.total_parallel_ms:.1f} ms", f"vs {bundle.sequential_sum_ms:.1f} ms seq")
    m5.metric("Speedup", f"{bundle.speedup_ratio:.2f}x", f"{bundle.healthy_engine_count}/3 healthy")

    # -----------------------------------------------------------------------
    # Side-by-Side Raw Context Transparency (Core Requirement!)
    # -----------------------------------------------------------------------
    st.subheader("1. Side-by-Side Raw Retrieval Contexts")
    c_sql, c_faiss, c_graph = st.columns(3)

    with c_sql:
        st.markdown("#### 🗄️ SQL Engine (SQLite)")
        if bundle.engine_status["sql"] == "ok":
            st.code(bundle.sql_context, language="text")
        else:
            st.error(bundle.sql_context)

    with c_faiss:
        st.markdown("#### 🔎 FAISS Hybrid (BM25 + Dense + RRF)")
        if bundle.engine_status["faiss"] == "ok":
            st.code(bundle.faiss_context, language="text")
        else:
            st.error(bundle.faiss_context)

    with c_graph:
        st.markdown("#### 🕸️ Graph Engine (Neo4j)")
        if bundle.engine_status["graph"] == "ok":
            st.code(bundle.graph_context, language="text")
        else:
            st.warning(bundle.graph_context)

    # -----------------------------------------------------------------------
    # DSPy Synthesis Section
    # -----------------------------------------------------------------------
    st.divider()
    st.subheader("2. DSPy Synthesized Verdict & Judge Audit")

    if not config.GEMINI_API_KEY:
        st.warning(
            "GEMINI_API_KEY is not configured in `.env`. Raw retrieval transparency works offline, "
            "and adding your key enables live DSPy synthesis."
        )
        st.stop()

    meta = get_entity_by_name(entity_name)
    eval_example = dspy.Example(
        entity_name=entity_name,
        sql_context=bundle.sql_context,
        expected_signal=meta["expected_signal"] if meta else "",
    )

    def _render_synthesis_card(title: str, module: DueDiligenceSynthesizer, is_compiled: bool):
        tag = "Compiled BootstrapFewShot" if is_compiled else "Uncompiled Baseline"
        st.markdown(f"##### {title} — `{tag}`")
        with st.spinner(f"Synthesizing ({tag})..."):
            pred = module(
                entity_name=entity_name,
                sql_context=bundle.sql_context,
                faiss_context=bundle.faiss_context,
                graph_context=bundle.graph_context,
            )
        report = audit_prediction(pred, example=eval_example)

        verdict_val = str(getattr(pred, "verdict", "")).strip().upper()
        score_val = report.parsed_score if report.parsed_score is not None else 0
        css_cls = "verdict-invest" if verdict_val == "INVEST" else "verdict-pass"
        st.markdown(
            f"<div class='{css_cls}'>{verdict_val or 'UNKNOWN'} &nbsp;|&nbsp; Conviction: {getattr(pred, 'conviction_score', '?')}/100</div>",
            unsafe_allow_html=True,
        )
        st.progress(max(0, min(100, score_val)) / 100.0)

        st.markdown(f"**Key Financials Cited (SQL):** {getattr(pred, 'key_financials_cited', '')}")
        st.markdown(f"**Qualitative Signals (FAISS):** {getattr(pred, 'qualitative_signals', '')}")
        st.markdown(f"**Graph Risk / Edge (Neo4j):** {getattr(pred, 'graph_risk_or_edge', '')}")
        st.info(f"**Executive Rationale:** {getattr(pred, 'executive_rationale', '')}")

        # Judge Audit Pill
        if report.passed:
            st.success(f"Judge Audit: PASSED ({int(report.score_fraction * 100)}% rules satisfied)")
        else:
            st.error("Judge Audit: FAILED — " + "; ".join(report.failures))

        with st.expander("View Rule-by-Rule Judge Checklist"):
            for rule, ok in report.checks.items():
                st.write(f"{'✅' if ok else '❌'} `{rule}`")

        with st.expander("View DSPy Chain-of-Thought Reasoning Trace"):
            st.text(str(getattr(pred, "reasoning", "") or "No reasoning trace returned."))

    if compare_mode:
        col_base, col_comp = st.columns(2)
        with col_base:
            base_mod, _ = _init_dspy(use_compiled=False)
            _render_synthesis_card("Baseline", base_mod, False)
        with col_comp:
            comp_mod, loaded = _init_dspy(use_compiled=True)
            _render_synthesis_card("Production", comp_mod, loaded)
    else:
        prod_mod, loaded = _init_dspy(use_compiled=True)
        _render_synthesis_card("AlphaFund Committee Memo", prod_mod, loaded)
else:
    st.info(
        "Pick a startup in the sidebar and click **Run Parallel Retrieval & Synthesize Verdict** "
        "to inspect all three retrieval engines side by side."
    )
