# Uncompiled vs Compiled Evaluation (Held-Out Set)

- **Student Model**: `gemini/gemini-3.5-flash-lite`
- **Held-Out Entities**: CortexShield AI, OrbitalPay Global, QuantaSim Aero, MirageMetrics AI, FinLedger Core, GridFlow Ops (6 unseen during compilation)

## Aggregate Metrics

| Metric | Uncompiled Baseline | Compiled (`BootstrapFewShot`) | Delta |
|---|---:|---:|---:|
| Judge Full Pass Rate | 6/6 (100.0%) | 6/6 (100.0%) | +0.0% |
| Expected Signal Accuracy | 100.0% | 100.0% | +0.0% |
| Avg Rule Compliance Score | 100.0% | 100.0% | +0.0% |
| Strict Verdict/Score Format | 100.0% | 100.0% | +0.0% |
| Hype-Free Rate (0 Banned Words) | 100.0% | 100.0% | +0.0% |
| Avg Synthesis Latency | 146.1 ms | 4.5 ms | -141.6 ms |

## Per-Entity Held-Out Breakdown

| Entity | Expected | Baseline Verdict (Score) | Baseline Judge | Compiled Verdict (Score) | Compiled Judge |
|---|---|---|---|---|---|
| CortexShield AI | INVEST | `INVEST` (82) | PASS | `INVEST` (88) | PASS |
| OrbitalPay Global | PASS | `PASS` (15) | PASS | `PASS` (15) | PASS |
| QuantaSim Aero | INVEST | `INVEST` (82) | PASS | `INVEST` (84) | PASS |
| MirageMetrics AI | PASS | `PASS` (15) | PASS | `PASS` (10) | PASS |
| FinLedger Core | INVEST | `INVEST` (82) | PASS | `INVEST` (90) | PASS |
| GridFlow Ops | PASS | `PASS` (25) | PASS | `PASS` (15) | PASS |

## Side-by-Side Spotlight: `MirageMetrics AI` (Expected: `PASS`)

| Field | Uncompiled Baseline | Compiled (`BootstrapFewShot`) |
|---|---|---|
| Verdict | `PASS` | `PASS` |
| Conviction Score | `15` | `10` |
| Financials Cited | ARR: $18.9M, YoY Growth: 148.0%, Runway: 32 months ($240K/mo burn), NDR: 128.0%, Logo Churn: 3.9%, Audit Status: Flagged (3 open compliance flags), Valuation: $290.0M post-money (15.3x EV/ARR). | $18.9M ARR, 148.0% YoY growth, 128.0% NDR, 3.9% annual logo churn, 32 months runway, -8.0% net margin. |
| Qualitative Signals | Severe qualitative risks including an unpatched tenant-isolation data breach leading to two lawsuits and an enterprise sales halt, alongside forensic findings indicating 38% of reported ARR originates from related-party reseller agreements with generous refund clauses and manipulated benchmark demos. | Severe governance and security issues, including an unpatched tenant-isolation data breach triggering two lawsuits and an enterprise sales halt, alongside forensic findings that 38% of reported ARR stems from related-party reseller agreements with generous refund clauses. |
| Graph Risk / Edge | [GRAPH_ERROR] Neo4j database unreachable at bolt://localhost:7687. | [GRAPH_ERROR] |
| Executive Rationale | MirageMetrics AI displays strong surface-level financial metrics, including $18.9M in ARR and 148.0% YoY growth, but these figures are heavily compromised by critical qualitative findings. Due diligence memos reveal active litigation over an unpatched data breach and forensic evidence that 38% of reported ARR depends on related-party reseller agreements. Coupled with open compliance flags and an enterprise sales halt, the investment risk profile is exceptionally high. Therefore, the committee recommends a definitive PASS. | Despite strong headline financials such as $18.9M ARR and 148% YoY growth, MirageMetrics AI presents critical, overriding compliance and fraud risks that preclude investment. Diligence revealed that 38% of reported ARR relies on related-party reseller agreements with refund clauses, pointing to manipulated revenue quality. Furthermore, an unpatched tenant-isolation data breach has resulted in active litigation and an immediate enterprise sales halt. These severe legal, security, and governance failures completely override the favorable structured financial metrics. |
| Judge Result | PASS | PASS |
