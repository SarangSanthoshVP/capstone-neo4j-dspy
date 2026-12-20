# Entity Schema Note — AlphaFund Startup Due-Diligence Engine

> **Step 1 Deliverable** — One-page schema contract covering all three independent retrieval engines before implementation.

## 1. Domain & Core Entity

- **Domain**: Option #1 — **Startup Due-Diligence Engine**
- **Core Entity**: `Startup` (28 synthetic companies: **22 training entities** for `BootstrapFewShot` compilation + **6 held-out evaluation entities** never seen during optimization)
- **Final Verdict**: `INVEST` or `PASS` (accompanied by `conviction_score` 0–100, cited evidence from each engine, and a concise rationale)

Each of the three stores holds **genuinely distinct, non-duplicated information** about the same startup so that no single engine can produce a complete investment decision alone.

---

## 2. Store-by-Store Schema

### Store A — Structured Store (`SQLite`: `stores/startups.db`)
Holds **numeric, categorical, and financial facts** suitable for exact lookup, filtering, and aggregation.

- **Table `startups`**
  | Column | Type | Description |
  |---|---|---|
  | `name` | `TEXT PRIMARY KEY` | Startup display name (canonical entity key) |
  | `sector` | `TEXT` | e.g. `Enterprise AI`, `FinTech`, `BioTech`, `ClimateTech`, `Cybersecurity` |
  | `stage` | `TEXT` | `Seed`, `Series A`, `Series B`, `Series C` |
  | `hq_city` | `TEXT` | Headquarters city |
  | `founded_year` | `INTEGER` | Founding year |
  | `headcount` | `INTEGER` | Current full-time employees |
  | `valuation_usd_m` | `REAL` | Post-money valuation ($M) |
  | `total_raised_usd_m` | `REAL` | Cumulative equity funding raised ($M) |
  | `arr_usd_m` | `REAL` | Annual Recurring Revenue ($M) |
  | `yoy_growth_pct` | `REAL` | Year-over-year ARR growth (%) |
  | `net_margin_pct` | `REAL` | Net margin (%, negative = burn margin) |
  | `monthly_burn_usd_k` | `REAL` | Monthly cash burn ($K) |
  | `runway_months` | `INTEGER` | Estimated cash runway at current burn |
  | `net_dollar_retention_pct` | `REAL` | Customer expansion / retention (NDR %) |
  | `annual_churn_pct` | `REAL` | Logo churn (%) |
  | `compliance_flags` | `INTEGER` | Count of open regulatory/audit findings |
  | `audit_status` | `TEXT` | `Clean`, `Qualified`, `Pending`, `Flagged` |
  | `data_split` | `TEXT` | `train` (22 entities) or `heldout` (6 entities) |

- **Table `funding_rounds`** (1-to-many historical rounds)
  | Column | Type | Description |
  |---|---|---|
  | `id` | `INTEGER PRIMARY KEY` | Auto-increment ID |
  | `startup_name` | `TEXT FK -> startups.name` | Foreign key |
  | `round_name` | `TEXT` | `Seed`, `Series A`, `Series B`, `Series C` |
  | `round_year` | `INTEGER` | Year closed |
  | `amount_usd_m` | `REAL` | Round size ($M) |
  | `lead_investor` | `TEXT` | Lead investor name |

---

### Store B — Semantic Store (`FAISS + BM25 + RRF`: `stores/memos.index` + `stores/memos_metadata.json`)
Holds **unstructured free-text documents** chunked and embedded locally with `sentence-transformers/all-MiniLM-L6-v2` (384-dim cosine-normalized vectors via `faiss.IndexFlatIP`), paired with BM25 lexical scoring and fused via **Reciprocal Rank Fusion (RRF, k = 60)**.

- **Document types per startup**:
  - `press_release` — Product launches, partnerships, expansion announcements
  - `dd_memo` — Analyst due-diligence observations (moat, execution, customer sentiment)
  - `incident_or_risk_note` — Security incidents, leadership turnover, pricing pressure, or regulatory commentary
- **Chunk metadata schema (`memos_metadata.json`)**:
  ```json
  {
    "chunk_id": "alpha-ai-0",
    "entity": "Alpha AI",
    "doc_type": "dd_memo",
    "title": "Q3 Customer Reference Checks",
    "source_date": "2026-09-14",
    "sentiment": "positive | neutral | negative",
    "text": "..."
  }
  ```

---

### Store C — Graph Store (`Neo4j 5.20`: `bolt://localhost:7687`)
Holds **multi-hop entity relationships** invisible to tabular SQL rows or isolated text chunks.

- **Node Labels**:
  - `:Startup` (`name`, `sector`, `stage`, `status`)
  - `:Founder` (`name`, `track_record`)
  - `:Investor` (`name`, `tier`)
  - `:Company` (`name`, `category` — enterprise partners, customers, or acquirers)
- **Typed Relationship Edges**:
  - `(:Founder)-[:FOUNDED]->(:Startup)`
  - `(:Founder)-[:FORMERLY_AT {role}]->(:Company)`
  - `(:Investor)-[:INVESTED_IN {round, amount_m}]->(:Startup)`
  - `(:Startup)-[:COMPETES_WITH {intensity}]->(:Startup)`
  - `(:Startup)-[:PARTNERS_WITH {scope}]->(:Company)`
  - `(:Startup)-[:LITIGATED_WITH {issue}]->(:Company | :Startup)`
  - `(:Company)-[:ACQUIRED {year}]->(:Startup)`
  - `(:Company)-[:SUPPLIES {criticality}]->(:Startup)`
- **Traversal Strategy**: 1–2 hop Cypher walk starting at `Startup {name: $entity}`, pruning generic hub nodes (`COUNT { (n)--() } < 100`), returning serialized paths (`EntityA --[EDGE]--> EntityB`) and flagging high-signal structural patterns (litigation, shared tier-1 investors, competitor pressure, prior founder exits).

---

## 3. Synthesis Output Contract (DSPy `ChainOfThought`)

| Field | Type / Constraint | Purpose |
|---|---|---|
| `verdict` | `INVEST` \| `PASS` | Final binary investment decision |
| `conviction_score` | Integer `0–100` | `INVEST` ≥ 55, `PASS` ≤ 54 |
| `key_financials_cited` | Non-empty string with numeric metric(s) | Grounded in SQL context |
| `qualitative_signals` | Non-empty string | Grounded in FAISS hybrid chunks |
| `graph_risk_or_edge` | Non-empty string | Grounded in Neo4j multi-hop paths |
| `executive_rationale` | ≥ 25 words, zero banned hype words | Concise investment memo synthesizing all 3 engines |
