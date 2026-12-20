"""
Rule-Based Judge Metric for DSPy BootstrapFewShot Optimization & Audit.

Validates:
  1. Valid structure & all 6 required fields present and non-empty
  2. `verdict` strictly in {"INVEST", "PASS"}
  3. `conviction_score` parses cleanly as integer in [0, 100]
  4. Consistency between `verdict` and `conviction_score` (INVEST >= 55, PASS <= 54)
  5. No placeholder tokens ("TODO", "TBD", "N/A", "INSERT HERE")
  6. Minimum rationale substance (>= 25 words)
  7. HARD CONTENT RULE: zero banned promotional / hype words
  8. Numeric grounding in `key_financials_cited` (unless SQL returned `[SQL_ERROR]`)
  9. Entity name mention in `executive_rationale` (when `entity_name` is available)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


REQUIRED_FIELDS = (
    "verdict",
    "conviction_score",
    "key_financials_cited",
    "qualitative_signals",
    "graph_risk_or_edge",
    "executive_rationale",
)

VALID_VERDICTS = {"INVEST", "PASS"}

# Hard content constraint: institutional memos must not use hype language
BANNED_HYPE_WORDS = (
    "guaranteed",
    "risk-free",
    "risk free",
    "100% certain",
    "to the moon",
    "no-brainer",
    "no brainer",
    "slam dunk",
    "sure thing",
    "can't lose",
    "cannot lose",
    "buy now",
    "miracle",
    "magic",
    "jackpot",
)

PLACEHOLDER_PATTERNS = (
    r"\bTODO\b",
    r"\bTBD\b",
    r"\bINSERT HERE\b",
    r"^\s*N/?A\s*$",
)


@dataclass
class JudgeReport:
    """Detailed audit report explaining why a prediction passed or failed."""

    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    parsed_verdict: str | None = None
    parsed_score: int | None = None

    @property
    def score_fraction(self) -> float:
        if not self.checks:
            return 0.0
        return sum(1 for ok in self.checks.values() if ok) / len(self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "score_fraction": round(self.score_fraction, 3),
            "parsed_verdict": self.parsed_verdict,
            "parsed_score": self.parsed_score,
            "checks": self.checks,
            "failures": self.failures,
        }


def _get_field(obj: Any, name: str) -> str:
    val = getattr(obj, name, None)
    if val is None and isinstance(obj, dict):
        val = obj.get(name)
    return "" if val is None else str(val).strip()


def _parse_score(raw: str) -> int | None:
    """Accept clean integer strings (reject prose, floats, out-of-range text)."""
    cleaned = raw.strip()
    if not re.fullmatch(r"\d{1,3}", cleaned):
        return None
    val = int(cleaned)
    return val if 0 <= val <= 100 else None


def audit_prediction(pred: Any, example: Any | None = None) -> JudgeReport:
    """Run every deterministic judge rule and return a full `JudgeReport`."""
    checks: dict[str, bool] = {}
    failures: list[str] = []

    values = {f: _get_field(pred, f) for f in REQUIRED_FIELDS}

    # 1. Required fields present and non-empty
    missing = [f for f, v in values.items() if not v]
    checks["required_fields_present"] = len(missing) == 0
    if missing:
        failures.append(f"Missing or empty required field(s): {', '.join(missing)}")

    # 2. Valid verdict enum
    verdict = values["verdict"].upper()
    verdict_ok = verdict in VALID_VERDICTS
    checks["valid_verdict_enum"] = verdict_ok
    if not verdict_ok:
        failures.append(f"Invalid verdict '{values['verdict']}'; expected exactly INVEST or PASS.")

    # 3. Valid conviction_score integer in [0, 100]
    score = _parse_score(values["conviction_score"])
    score_ok = score is not None
    checks["valid_score_range"] = score_ok
    if not score_ok:
        failures.append(
            f"Invalid conviction_score '{values['conviction_score']}'; expected bare integer in 0..100."
        )

    # 4. Verdict / conviction_score consistency
    if verdict_ok and score_ok and score is not None:
        consistent = (verdict == "INVEST" and score >= 55) or (verdict == "PASS" and score <= 54)
    else:
        consistent = False
    checks["verdict_score_consistent"] = consistent
    if verdict_ok and score_ok and not consistent:
        failures.append(
            f"Inconsistent verdict/score pair: verdict={verdict} with conviction_score={score} "
            "(INVEST requires >=55; PASS requires <=54)."
        )

    # 5. No placeholder tokens
    has_placeholder = False
    for f, v in values.items():
        if any(re.search(pat, v, flags=re.IGNORECASE) for pat in PLACEHOLDER_PATTERNS):
            has_placeholder = True
            failures.append(f"Placeholder text detected in field '{f}'.")
            break
    checks["no_placeholders"] = not has_placeholder

    # 6. Rationale length & depth
    rationale_words = len(values["executive_rationale"].split())
    depth_ok = rationale_words >= 25
    checks["rationale_min_length"] = depth_ok
    if not depth_ok:
        failures.append(f"executive_rationale too short ({rationale_words} words; minimum 25).")

    # 7. Hard content rule: banned promotional / hype words
    all_text_lower = " ".join(values.values()).lower()
    found_banned = [w for w in BANNED_HYPE_WORDS if w in all_text_lower]
    no_hype = len(found_banned) == 0
    checks["no_banned_hype_words"] = no_hype
    if not no_hype:
        failures.append(f"Banned hype term(s) found: {', '.join(found_banned)}")

    # 8. Financial grounding (must cite numeric metric or acknowledge [SQL_ERROR])
    sql_ctx = _get_field(example, "sql_context") if example is not None else ""
    fin_text = values["key_financials_cited"]
    if "[SQL_ERROR]" in sql_ctx:
        fin_grounded = "SQL_ERROR" in fin_text.upper() or "unavailable" in fin_text.lower() or "missing" in fin_text.lower()
    else:
        fin_grounded = bool(re.search(r"\d", fin_text))
    checks["financials_grounded"] = fin_grounded
    if not fin_grounded:
        failures.append("key_financials_cited must include numeric metric(s) from SQL (or cite [SQL_ERROR]).")

    # 9. Entity grounding (if example specifies entity_name)
    entity_name = _get_field(example, "entity_name") if example is not None else ""
    if entity_name:
        entity_mentioned = entity_name.lower() in values["executive_rationale"].lower()
        checks["entity_mentioned"] = entity_mentioned
        if not entity_mentioned:
            failures.append(f"executive_rationale must explicitly mention entity '{entity_name}'.")

    # 10. Optional label alignment check (ONLY used when example carries expected_signal!)
    expected_signal = _get_field(example, "expected_signal").upper() if example is not None else ""
    if expected_signal in VALID_VERDICTS:
        aligned = verdict == expected_signal
        checks["matches_expected_signal"] = aligned
        if not aligned:
            failures.append(f"Verdict '{verdict}' did not match expected investment signal '{expected_signal}'.")

    passed = all(checks.values())
    return JudgeReport(
        passed=passed,
        checks=checks,
        failures=failures,
        parsed_verdict=verdict if verdict_ok else None,
        parsed_score=score,
    )


def due_diligence_judge(example: Any, pred: Any, trace: Any = None) -> bool:
    """
    DSPy-compatible metric function returning strictly True / False.
    Passed directly to `dspy.BootstrapFewShot(metric=due_diligence_judge)`.
    """
    return audit_prediction(pred, example=example).passed
