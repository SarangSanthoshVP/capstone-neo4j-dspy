"""
DSPy Declarative Signature & ChainOfThought Synthesis Module.

Mirrors `project4_DSPY` and `project6_AutomatedPromptTuning`:
  - Student LM: fast/cheap model (default `gemini/gemini-3.5-flash-lite`)
  - Teacher LM: stronger model used during BootstrapFewShot (default `gemini/gemini-3-flash-preview`)
  - Single compiled `dspy.ChainOfThought` call — NOT a multi-step agent loop.
"""

from __future__ import annotations

from pathlib import Path

import dspy

import config


class StartupDueDiligenceSignature(dspy.Signature):
    """Synthesize parallel retrieval outputs from SQLite (structured financials),
    FAISS Hybrid Search (qualitative memos & risks), and Neo4j (multi-hop graph
    relationships) into one objective, institutional-grade venture investment verdict.

    Rules:
    - Weigh all three engines together. Active litigation, whistleblower findings,
      or severe compliance flags in FAISS or Neo4j can override strong SQL financials.
    - If any engine reports an error tag (e.g. [GRAPH_ERROR]), note the missing
      source transparently instead of fabricating facts.
    - Never use promotional hype language (e.g., 'guaranteed', 'risk-free', 'no-brainer',
      'slam dunk', 'to the moon', 'sure thing', 'buy now', 'miracle', 'magic').
    - Return verdict strictly as INVEST or PASS, and conviction_score as an integer 0-100
      (INVEST must be >= 55; PASS must be <= 54).
    """

    entity_name: str = dspy.InputField(desc="Canonical name of the startup being evaluated")
    sql_context: str = dspy.InputField(desc="Structured financial metrics and funding history from SQLite")
    faiss_context: str = dspy.InputField(desc="Qualitative press releases, DD memos, and risk notes from Hybrid FAISS+BM25+RRF")
    graph_context: str = dspy.InputField(desc="Direct and 2-hop relationship paths (founders, investors, partners, competitors, litigation) from Neo4j")

    verdict: str = dspy.OutputField(desc="Strictly one token: INVEST or PASS")
    conviction_score: str = dspy.OutputField(desc="Integer from 0 to 100 ONLY (no % or text). INVEST >= 55, PASS <= 54.")
    key_financials_cited: str = dspy.OutputField(desc="Concise exact numbers cited from SQL (ARR, growth, runway, NDR, churn, flags) or note [SQL_ERROR].")
    qualitative_signals: str = dspy.OutputField(desc="Concise synthesis of customer, moat, or risk signals from FAISS memos or note [FAISS_ERROR].")
    graph_risk_or_edge: str = dspy.OutputField(desc="Concise insight on founders, investors, partners, competitors, or litigation from Neo4j (or note [GRAPH_ERROR]).")
    executive_rationale: str = dspy.OutputField(desc="Objective 3-5 sentence investment committee rationale naming the startup and integrating all available sources without hype words.")


class DueDiligenceSynthesizer(dspy.Module):
    """Single-call ChainOfThought module synthesizing all three retrieval contexts."""

    def __init__(self) -> None:
        super().__init__()
        self.synthesize = dspy.ChainOfThought(StartupDueDiligenceSignature)

    def forward(
        self,
        entity_name: str,
        sql_context: str,
        faiss_context: str,
        graph_context: str,
    ) -> dspy.Prediction:
        return self.synthesize(
            entity_name=entity_name,
            sql_context=sql_context,
            faiss_context=faiss_context,
            graph_context=graph_context,
        )


def build_lm(model_name: str, temperature: float = 0.0, max_tokens: int = 2048) -> dspy.LM:
    """Create a configured DSPy LM instance."""
    if not config.GEMINI_API_KEY and model_name.startswith("gemini/"):
        raise EnvironmentError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. "
            "Copy `.env.example` to `.env` and add your Gemini API key."
        )
    return dspy.LM(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        num_retries=2,
        timeout=60,
    )


def configure_student_lm(model_name: str = config.STUDENT_MODEL, temperature: float = 0.0) -> dspy.LM:
    """Configure the global DSPy default LM to the student model."""
    lm = build_lm(model_name, temperature=temperature, max_tokens=2048)
    dspy.configure(lm=lm)
    return lm


def get_teacher_lm(model_name: str = config.TEACHER_MODEL, temperature: float = 0.0) -> dspy.LM:
    """Return the stronger teacher LM used inside `with dspy.context(lm=teacher_lm):`."""
    return build_lm(model_name, temperature=temperature, max_tokens=3072)


def load_compiled_synthesizer(
    state_path: Path = config.COMPILED_STATE_PATH,
) -> tuple[DueDiligenceSynthesizer, bool]:
    """
    Instantiate `DueDiligenceSynthesizer` and load compiled BootstrapFewShot state
    if available. Returns (module, is_compiled).
    """
    module = DueDiligenceSynthesizer()
    if state_path.exists():
        module.load(str(state_path))
        return module, True
    return module, False
