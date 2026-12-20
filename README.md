# AlphaFund Startup Due-Diligence Engine

A modular multi-source retrieval system that queries **three independent data stores in parallel** — **SQLite** (structured financials), **FAISS Hybrid Search** (`Exact Metadata + BM25 + Dense + RRF`), and **Neo4j** (multi-hop knowledge graph) — and synthesizes one structured **`INVEST` / `PASS`** verdict using a **DSPy `ChainOfThought` module** compiled with `BootstrapFewShot` and verified by a deterministic rule-based judge.

> **Scope Note**: The synthesis layer is a **single compiled DSPy `ChainOfThought` call** (no LangGraph agent loops or multi-agent supervisors).

---

## Architecture

```text
                         Startup Name (e.g. "Alpha AI")
                                       │
                                       ▼
                 ┌───────────────────────────────────────────┐
                 │  Parallel Retriever (ThreadPoolExecutor)  │
                 │       retrieval/parallel_retriever.py     │
                 └──────────┬─────────────┬─────────────┬────┘
                            │             │             │
            (concurrent)    ▼             ▼             ▼    (concurrent)
                ┌───────────────┐ ┌───────────────┐ ┌───────────────┐
                │  SQL Engine   │ │ FAISS Hybrid  │ │ Graph Engine  │
                │   (SQLite)    │ │ BM25+Dense+RRF│ │ (Neo4j 5.20)  │
                │ startups.db   │ │ memos.index   │ │ Bolt :7687    │
                └───────┬───────┘ └───────┬───────┘ └───────┬───────┘
                        │                 │                 │
                [SQL ENGINE]     [FAISS HYBRID]      [GRAPH ENGINE]
                 or [SQL_ERROR]   or [FAISS_ERROR]    or [GRAPH_ERROR]
                        │                 │                 │
                        └────────────┬────┴─────────────────┘
                                     ▼
                 ┌───────────────────────────────────────────┐
                 │   DSPy DueDiligenceSynthesizer (CoT)      │
                 │   Compiled via BootstrapFewShot           │
                 │   Teacher: gemini/gemini-3-flash-preview  │
                 │   Student: gemini/gemini-3.5-flash-lite   │
                 └───────────────────┬───────────────────────┘
                                     ▼
                 ┌───────────────────────────────────────────┐
                 │  Rule-Based Judge Audit (synthesis/judge) │
                 │  schema · enum · range · consistency ·    │
                 │  no banned hype words · numeric grounding │
                 └───────────────────┬───────────────────────┘
                                     ▼
                 Streamlit Transparency UI (app.py)
            [Raw SQL | Raw FAISS | Raw Graph] + Verdict + Trace
```

---

## Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| **Structured Store** | SQLite (`stores/startups.db`) | Financial KPIs, valuation multiples, churn, compliance flags, funding history, sector peer averages |
| **Semantic Hybrid Store** | FAISS (`IndexFlatIP`) + `rank-bm25` + `all-MiniLM-L6-v2` (384-dim) | Press releases, DD memos, and risk notes fused via **Reciprocal Rank Fusion (`k = 60`)** + exact metadata anchoring |
| **Graph Store** | Neo4j 5.20 (Docker Compose + APOC plugin) | Multi-hop relationships: founders, prior employers, investors, partners, suppliers, competitors, active litigation |
| **Parallel Execution** | `concurrent.futures.ThreadPoolExecutor(max_workers=3)` | Fires all three engines simultaneously with per-engine latency tracking and fault isolation |
| **Synthesis & Optimization** | DSPy 3.5+ (`Signature`, `ChainOfThought`, `BootstrapFewShot`) | Single compiled declarative module using a Teacher/Student Gemini model pair |
| **Evaluation / Judge** | Deterministic Python rule engine (`synthesis/judge.py`) | Enforces required fields, verdict enum, score range, verdict-score consistency, banned hype word ban, and numeric grounding |
| **Transparency UI** | Streamlit (`app.py`) | Side-by-side raw contexts, latency bar, live Neo4j-down toggle, and compiled vs baseline comparison |

Full schema details for all three stores and the synthesis output contract live in [docs/SCHEMA.md](docs/SCHEMA.md).

---

## Project Structure

```text
capstone_neo4j_dspy/
├── .env.example                 # Environment variable template
├── .gitignore
├── requirements.txt             # Python dependencies
├── docker-compose.yml           # Neo4j 5.20 + APOC plugin
├── config.py                    # Centralized paths, Neo4j, embedding & DSPy config
├── generate_sandbox.py          # Reproducible 3-store synthetic data generator
├── compile_dspy.py              # BootstrapFewShot optimizer & state persistence
├── evaluate.py                  # Uncompiled vs compiled held-out benchmark
├── app.py                       # Streamlit Transparency UI
├── docs/
│   └── SCHEMA.md                # Entity schema contract (SQL, FAISS, Neo4j, Verdict)
├── data/
│   ├── __init__.py
│   └── entities_manifest.py     # 28 synthetic startups (22 train + 6 held-out)
├── retrieval/
│   ├── __init__.py
│   ├── sql_engine.py            # query_sql(entity) + safe read-only SQL helper
│   ├── faiss_engine.py          # query_faiss(entity) BM25 + Dense + RRF hybrid
│   ├── graph_engine.py          # query_graph(entity) hub-pruned Cypher traversal
│   └── parallel_retriever.py    # ThreadPoolExecutor runner & latency stats
├── synthesis/
│   ├── __init__.py
│   ├── dspy_module.py           # Signature, ChainOfThought module, Teacher/Student LMs
│   └── judge.py                 # Rule-based judge metric & detailed audit report
├── tests/
│   ├── __init__.py
│   └── smoke_test.py            # Engine, parallelism, degradation & judge checks
├── stores/                      # Generated locally via generate_sandbox.py (gitignored)
└── artifacts/                   # Compiled DSPy state, sample trace & eval reports
    ├── compiled_due_diligence_state.json
    ├── sample_trace.json
    ├── eval_comparison.json
    └── eval_comparison.md
```

---

## Quick Start (End-to-End Setup)

### Prerequisites
- **Python 3.10+** (tested on Python 3.13)
- **Docker Desktop** (for local Neo4j 5.20) — *optional if using Neo4j AuraDB or running in degraded mode*
- **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/)

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd capstone_neo4j_dspy
```

### 2. Create a Virtual Environment & Install Dependencies

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your Gemini API key:

**macOS / Linux:**
```bash
cp .env.example .env
```

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
STUDENT_MODEL=gemini/gemini-3.5-flash-lite
TEACHER_MODEL=gemini/gemini-3-flash-preview
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=AlphaFund2026!
```

> **Model note**: Defaults use `gemini/gemini-3.5-flash-lite` (student) and `gemini/gemini-3-flash-preview` (teacher) because they work reliably on current Gemini API keys including free tier. If your billing tier enables Pro models (e.g., `gemini/gemini-3.1-pro-preview`), update `TEACHER_MODEL` in `.env`.

### 4. Start Neo4j (Docker)
Make sure Docker Desktop is running, then launch Neo4j:
```bash
docker compose up -d neo4j
```
- Neo4j Browser UI: `http://localhost:7474`
- Bolt URI: `bolt://localhost:7687`
- Default credentials: `neo4j` / `AlphaFund2026!`

*(Wait ~15–20 seconds for the container healthcheck to pass before seeding.)*

To stop Neo4j later:
```bash
docker compose down
```

### 5. Populate All Three Databases
> The `stores/` directory is gitignored so every clone builds a clean, reproducible local dataset. The first run downloads `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) locally and caches it for offline reuse.

```bash
python generate_sandbox.py
```

Expected output summary:
```text
Manifest entities: 28 (22 train, 6 held-out)
[SQLite] Populated startups.db: 28 startups, 65 funding_rounds rows.
[FAISS]  Persisted memos.index & memos_metadata.json: 84 vectors (384 dims, all-MiniLM-L6-v2).
[Neo4j]  Populated bolt://localhost:7687: <nodes> nodes, <edges> relationship edges.
```

If you want to run without Docker / Neo4j (testing graceful degradation):
```bash
python generate_sandbox.py --skip-neo4j
```

### 6. Run the Smoke Tests
Verifies independent engine queries, read-only SQL protection, parallel latency, Neo4j-down graceful degradation, and judge rejection rules:
```bash
python tests/smoke_test.py
```

### 7. (Optional) Re-Compile the DSPy Module
A pre-compiled `artifacts/compiled_due_diligence_state.json` is already included so you can run the UI immediately. To re-compile from scratch (recommended after starting live Neo4j so bootstrapped demos include graph paths):
```bash
python compile_dspy.py
```

### 8. (Optional) Run Held-Out Evaluation
Compares the uncompiled baseline vs. the compiled module on the 6 unseen held-out startups and updates `artifacts/eval_comparison.md` and `artifacts/eval_comparison.json`:
```bash
python evaluate.py
```

### 9. Launch the Transparency UI
```bash
streamlit run app.py
```
Open the URL printed in your terminal (typically `http://localhost:8501`).

In the sidebar you can:
- Switch between the **6 Held-Out** startups, **22 Training** startups, or enter a custom name.
- Optionally enter a focused query for the hybrid BM25 + FAISS search.
- Toggle **Compare Compiled vs Uncompiled** to inspect both modules side by side.
- Toggle **Simulate Neo4j Down** to verify graceful `[GRAPH_ERROR]` degradation live.

---

## Deploying to the Cloud (Hosted UI Note)

If you deploy `app.py` (e.g., on Streamlit Community Cloud), `bolt://localhost:7687` will not be reachable from the cloud host. To enable live graph traversal in production:
1. Create a free hosted graph database (e.g., **Neo4j AuraDB Free**).
2. Set `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, and `GEMINI_API_KEY` as deployment secrets.
3. Run `python generate_sandbox.py` once with those AuraDB environment variables to seed the remote graph.
4. Run `python generate_sandbox.py --skip-neo4j` during build (or commit the generated `stores/` files if your deployment platform has an ephemeral filesystem without a build hook).

Without a reachable Neo4j instance, the deployed app still works without crashing — SQLite and FAISS return normally alongside a tagged `[GRAPH_ERROR]`.

---

## Sample Verification Results

### 1. Parallel Retrieval & Graceful Degradation (`tests/smoke_test.py`)
```text
[Test 1] Independent Engines — entity='Alpha AI'
  SQL   : [SQL ENGINE] Structured Financial Record — Alpha AI
  FAISS : [FAISS HYBRID ENGINE] BM25 + Dense + RRF (k=60) — Alpha AI (Top 5 chunks; 3 exact metadata match(es))
  GRAPH : [GRAPH_ERROR] Neo4j unreachable at bolt://localhost:7687 (ServiceUnavailable)...
  -> PASS (independent engines & read-only SQL guard verified)

[Test 3] Parallel Retrieval Latency Proof — entity='Alpha AI' (warm)
  SQL=7.08 ms | FAISS=25.70 ms | GRAPH=4020.70 ms
  Parallel Total=4024.85 ms | Sequential Sum=4053.48 ms | Speedup=1.01x | Status={'sql': 'ok', 'faiss': 'ok', 'graph': 'error'}
  -> PASS (parallel wall time tracks slowest engine, not sum)

[Test 4] Graceful Degradation (Neo4j Forced Down) — entity='Alpha AI'
  Engine Status : {'sql': 'ok', 'faiss': 'ok', 'graph': 'error'}
  Graph Output  : [GRAPH_ERROR] Neo4j unreachable at bolt://127.0.0.1:17999 (ServiceUnavailable)...
  -> PASS (SQL + FAISS returned cleanly alongside tagged [GRAPH_ERROR])
```

### 2. Rule-Based Judge Rejects Deliberately Bad Outputs
```text
[Test 5] Rule-Based Judge Metric (Good vs Deliberately Bad Outputs)
  Valid Output Check       : PASSED (100% rules)
  Rejected 'Banned hype words                 ' -> Banned hype term(s) found: guaranteed, risk-free, slam dunk
  Rejected 'Contradictory verdict/score       ' -> Inconsistent verdict/score pair: verdict=INVEST with conviction_score=32 (INVEST requires >=55; PASS requires <=54).
  Rejected 'Out-of-range score                ' -> Invalid conviction_score '145'; expected bare integer in 0..100.
  Rejected 'Missing required field            ' -> Missing or empty required field(s): graph_risk_or_edge
  Rejected 'Ungrounded financials (no numbers)' -> key_financials_cited must include numeric metric(s) from SQL (or cite [SQL_ERROR]).
  -> PASS (judge correctly accepted valid output and rejected all 5 bad cases)
```

### 3. DSPy Compilation Summary (`artifacts/compiled_due_diligence_state.json`)
- **Teacher**: `gemini/gemini-3-flash-preview`
- **Student**: `gemini/gemini-3.5-flash-lite`
- **Optimization**: `Bootstrapped 4 full traces after 4 examples for up to 1 rounds, amounting to 4 attempts.` (2 `INVEST` + 2 `PASS` demos).
- **Post-compilation check (`Alpha AI`)**: `INVEST` (`conviction_score=82`, 10/10 judge rules passed — see [artifacts/sample_trace.json](artifacts/sample_trace.json)).

### 4. Held-Out Evaluation: Uncompiled vs Compiled (6 Unseen Startups)
*Full report in [artifacts/eval_comparison.md](artifacts/eval_comparison.md) and [artifacts/eval_comparison.json](artifacts/eval_comparison.json). Uncached synthesis latencies from the initial live run are shown below.*

| Entity | Expected | Baseline Verdict (Score) | Compiled Verdict (Score) | Uncached Latency (Base → Comp) |
|---|---|---|---|---|
| CortexShield AI | `INVEST` | `INVEST` (82) | `INVEST` (88) | 5,354 ms → 4,675 ms |
| OrbitalPay Global | `PASS` | `PASS` (15) | `PASS` (15) | 5,062 ms → 3,834 ms |
| QuantaSim Aero | `INVEST` | `INVEST` (82) | `INVEST` (84) | 4,749 ms → 3,293 ms |
| MirageMetrics AI *(conflict trap)* | `PASS` | `PASS` (15) | `PASS` (10) | 4,018 ms → 3,096 ms |
| FinLedger Core | `INVEST` | `INVEST` (82) | `INVEST` (90) | 4,278 ms → 3,576 ms |
| GridFlow Ops | `PASS` | `PASS` (25) | `PASS` (15) | 4,395 ms → 8,482 ms |

Both modules passed 6/6 held-out judge audits (including catching the `MirageMetrics AI` conflict trap where headline SQL looks strong at `$18.9M ARR, 148% YoY growth` while FAISS uncovers related-party ARR inflation and a breach). The **compiled** module produced sharper conviction calibration (`84 / 88 / 90` differentiated by margin, runway, and breakeven status vs. flat `82 / 82 / 82` on baseline) and more consistent citation formatting.

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `SQL_ERROR` / `FAISS_ERROR` on startup | Run `python generate_sandbox.py` (or `--skip-neo4j`) to build `stores/`. |
| `[GRAPH_ERROR] Neo4j unreachable` | Ensure Docker Desktop is running and execute `docker compose up -d neo4j`, then re-run `python generate_sandbox.py`. |
| `GEMINI_API_KEY is not set` | Copy `.env.example` to `.env` and set a valid key. |
| Gemini `404` or `429` quota error | Set `STUDENT_MODEL` / `TEACHER_MODEL` in `.env` to models enabled on your Gemini API tier. |
| Slow first `generate_sandbox.py` run | Normal on first launch while `all-MiniLM-L6-v2` downloads into the local HuggingFace cache; subsequent runs load offline instantly. |
| `python: command not found` on macOS/Linux | Use `python3` instead of `python`. |
