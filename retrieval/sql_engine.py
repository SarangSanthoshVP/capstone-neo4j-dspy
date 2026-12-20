"""
Engine 1 — Structured SQL Retrieval (SQLite).

Provides an independently testable `query_sql(entity)` function returning a
clearly labeled `[SQL ENGINE]` context string (or `[SQL_ERROR]` without
crashing when the database is missing, empty, or the entity is not found).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import config


def list_sql_startups(db_path: Path = config.SQLITE_DB_PATH) -> list[str]:
    """Return all startup names stored in SQLite (empty list if unavailable)."""
    if not db_path.exists():
        return []
    try:
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute("SELECT name FROM startups ORDER BY name").fetchall()
            return [r[0] for r in rows]
    except Exception:
        return []


def execute_readonly_sql(sql_query: str, db_path: Path = config.SQLITE_DB_PATH) -> list[dict[str, Any]]:
    """
    Safe read-only SQL execution helper (for Text-to-SQL / analytics inspection).
    Blocks any statement that does not start with SELECT or WITH.
    """
    normalized = sql_query.strip().upper()
    if not (normalized.startswith("SELECT") or normalized.startswith("WITH")):
        raise ValueError("Only read-only SELECT / WITH queries are permitted.")
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found at {db_path}")

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql_query).fetchall()
        return [dict(r) for r in rows]


def query_sql(entity: str, db_path: Path = config.SQLITE_DB_PATH) -> str:
    """
    Fetch structured financial metrics, derived valuation ratios, funding history,
    and sector peer benchmarks for a startup entity from SQLite.
    """
    if not entity or not entity.strip():
        return "[SQL_ERROR] Empty entity name provided."

    if not db_path.exists():
        return (
            f"[SQL_ERROR] Database not found at {db_path}. "
            "Run `python generate_sandbox.py` first."
        )

    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()

            total_rows = cur.execute("SELECT COUNT(*) FROM startups").fetchone()[0]
            if total_rows == 0:
                return "[SQL_ERROR] SQLite `startups` table is empty."

            row = cur.execute(
                "SELECT * FROM startups WHERE LOWER(name) = LOWER(?)",
                (entity.strip(),),
            ).fetchone()

            if row is None:
                # Try substring fallback before returning tagged error
                row = cur.execute(
                    "SELECT * FROM startups WHERE LOWER(name) LIKE LOWER(?) LIMIT 1",
                    (f"%{entity.strip()}%",),
                ).fetchone()

            if row is None:
                return f"[SQL_ERROR] No structured financial record found for entity '{entity}'."

            rounds = cur.execute(
                """
                SELECT round_name, round_year, amount_usd_m, lead_investor
                FROM funding_rounds
                WHERE startup_name = ?
                ORDER BY round_year ASC, id ASC
                """,
                (row["name"],),
            ).fetchall()

            peer = cur.execute(
                """
                SELECT
                    COUNT(*) AS peer_count,
                    AVG(yoy_growth_pct) AS avg_growth,
                    AVG(net_dollar_retention_pct) AS avg_ndr,
                    AVG(annual_churn_pct) AS avg_churn
                FROM startups
                WHERE sector = ? AND name != ?
                """,
                (row["sector"], row["name"]),
            ).fetchone()

    except sqlite3.Error as exc:
        return f"[SQL_ERROR] SQLite query failed for '{entity}': {exc}"
    except Exception as exc:
        return f"[SQL_ERROR] Unexpected SQL failure for '{entity}': {type(exc).__name__}: {exc}"

    arr = float(row["arr_usd_m"])
    val = float(row["valuation_usd_m"])
    ev_arr_multiple = (val / arr) if arr > 0 else 0.0
    annual_burn_m = (float(row["monthly_burn_usd_k"]) * 12.0) / 1000.0
    efficiency_note = (
        "Cash-flow positive / breakeven"
        if annual_burn_m == 0
        else f"${annual_burn_m:.2f}M annualized burn"
    )

    lines = [
        f"[SQL ENGINE] Structured Financial Record — {row['name']}",
        f"Sector / Stage / HQ : {row['sector']} | {row['stage']} | {row['hq_city']} (Founded {row['founded_year']}, {row['headcount']} FTEs)",
        f"Valuation / Raised  : ${val:.1f}M post-money | ${row['total_raised_usd_m']:.1f}M raised | {ev_arr_multiple:.1f}x EV/ARR",
        f"Revenue & Growth    : ${arr:.1f}M ARR | {row['yoy_growth_pct']:.1f}% YoY growth | {row['net_margin_pct']:.1f}% net margin",
        f"Cash & Runway       : ${row['monthly_burn_usd_k']:.0f}K/mo burn ({efficiency_note}) | {row['runway_months']} months runway",
        f"Retention & Churn   : {row['net_dollar_retention_pct']:.1f}% NDR | {row['annual_churn_pct']:.1f}% annual logo churn",
        f"Audit & Compliance  : Status = {row['audit_status']} | Open compliance flags = {row['compliance_flags']}",
    ]

    if rounds:
        round_str = " -> ".join(
            f"{r['round_name']} {r['round_year']} (${r['amount_usd_m']:.1f}M, lead: {r['lead_investor']})"
            for r in rounds
        )
        lines.append(f"Funding History     : {round_str}")

    if peer and peer["peer_count"] > 0:
        lines.append(
            f"Sector Peer Avg ({row['sector']}, n={peer['peer_count']}): "
            f"YoY Growth {peer['avg_growth']:.1f}% | NDR {peer['avg_ndr']:.1f}% | Churn {peer['avg_churn']:.1f}%"
        )

    return "\n".join(lines)
