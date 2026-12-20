"""
Centralized configuration for the AlphaFund Startup Due-Diligence Engine.

All paths, database connection details, embedding settings, and DSPy model names
are resolved from this single module so every engine and script stays consistent.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Avoid HuggingFace tokenizer thread hangs on Windows shutdown
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
STORES_DIR = PROJECT_ROOT / "stores"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

STORES_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Environment loading (project .env first, workspace root .env as fallback)
# ---------------------------------------------------------------------------
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(WORKSPACE_ROOT / ".env", override=False)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
if GEMINI_API_KEY:
    os.environ.setdefault("GEMINI_API_KEY", GEMINI_API_KEY)
    os.environ.setdefault("GOOGLE_API_KEY", GEMINI_API_KEY)

# ---------------------------------------------------------------------------
# Data Store Paths
# ---------------------------------------------------------------------------
SQLITE_DB_PATH = STORES_DIR / "startups.db"
FAISS_INDEX_PATH = STORES_DIR / "memos.index"
FAISS_META_PATH = STORES_DIR / "memos_metadata.json"

# ---------------------------------------------------------------------------
# Neo4j Graph Store Settings (matches docker-compose.yml)
# ---------------------------------------------------------------------------
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "AlphaFund2026!")
NEO4J_CONNECTION_TIMEOUT_S = float(os.getenv("NEO4J_CONNECTION_TIMEOUT_S", "1.0"))

# ---------------------------------------------------------------------------
# Embedding & Hybrid Search Settings
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE_WORDS = 90
CHUNK_OVERLAP_WORDS = 18
RRF_K = 60
DEFAULT_TOP_K = 5

# ---------------------------------------------------------------------------
# DSPy Teacher / Student Models & Saved State
# ---------------------------------------------------------------------------
STUDENT_MODEL = os.getenv("STUDENT_MODEL", "gemini/gemini-3.5-flash-lite")
TEACHER_MODEL = os.getenv("TEACHER_MODEL", "gemini/gemini-3-flash-preview")

COMPILED_STATE_PATH = ARTIFACTS_DIR / "compiled_due_diligence_state.json"
SAMPLE_TRACE_PATH = ARTIFACTS_DIR / "sample_trace.json"
EVAL_REPORT_JSON_PATH = ARTIFACTS_DIR / "eval_comparison.json"
EVAL_REPORT_MD_PATH = ARTIFACTS_DIR / "eval_comparison.md"
