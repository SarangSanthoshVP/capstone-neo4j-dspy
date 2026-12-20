"""
Engine 2 — Hybrid Semantic Retrieval (Exact Metadata + BM25 + FAISS Dense + RRF).

Combines three complementary signals over chunked press releases, analyst DD memos,
and risk/incident notes:
  1. Exact metadata match (`chunk['entity'] == target`)
  2. BM25 lexical scoring (exact keywords, acronyms, incident terms)
  3. FAISS dense vector similarity (`all-MiniLM-L6-v2`, cosine via IndexFlatIP)

Fuses BM25 and Dense rankings with Reciprocal Rank Fusion (RRF, k = 60) plus an
exact metadata anchor bonus so queries always retrieve the target startup's richest
qualitative context while still surfacing relevant cross-entity risk memos.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config

# Thread-safe lazy cache for FAISS index, metadata, BM25 index, and embedder
_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {
    "loaded": False,
    "index": None,
    "metadata": None,
    "bm25": None,
    "embedder": None,
    "index_mtime": None,
    "meta_mtime": None,
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def preload_faiss_resources(
    index_path: Path = config.FAISS_INDEX_PATH,
    meta_path: Path = config.FAISS_META_PATH,
    model_name: str = config.EMBEDDING_MODEL,
) -> None:
    """Load (or refresh if files changed) FAISS index, metadata, BM25, and embedder."""
    if not index_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"FAISS store files missing ({index_path.name} / {meta_path.name}). "
            "Run `python generate_sandbox.py` first."
        )

    idx_mtime = index_path.stat().st_mtime
    meta_mtime = meta_path.stat().st_mtime

    with _LOCK:
        needs_reload = (
            not _CACHE["loaded"]
            or _CACHE["index_mtime"] != idx_mtime
            or _CACHE["meta_mtime"] != meta_mtime
        )
        if not needs_reload:
            return

        index = faiss.read_index(str(index_path))
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        tokenized_corpus = [
            _tokenize(f"{r['entity']} {r['doc_type']} {r['title']} {r['text']}")
            for r in metadata
        ]
        bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

        embedder = _CACHE["embedder"]
        if embedder is None:
            try:
                embedder = SentenceTransformer(model_name, local_files_only=True)
            except Exception:
                embedder = SentenceTransformer(model_name, local_files_only=False)

        _CACHE.update(
            {
                "loaded": True,
                "index": index,
                "metadata": metadata,
                "bm25": bm25,
                "embedder": embedder,
                "index_mtime": idx_mtime,
                "meta_mtime": meta_mtime,
            }
        )


def query_faiss(
    entity: str,
    query: str | None = None,
    top_k: int = config.DEFAULT_TOP_K,
    index_path: Path = config.FAISS_INDEX_PATH,
    meta_path: Path = config.FAISS_META_PATH,
) -> str:
    """
    Hybrid retrieval (Exact Metadata + BM25 + FAISS Dense fused via RRF).
    Returns a clearly labeled `[FAISS HYBRID ENGINE]` string, or `[FAISS_ERROR]`.
    """
    if not entity or not entity.strip():
        return "[FAISS_ERROR] Empty entity name provided."

    try:
        preload_faiss_resources(index_path=index_path, meta_path=meta_path)
    except FileNotFoundError as exc:
        return f"[FAISS_ERROR] {exc}"
    except Exception as exc:
        return f"[FAISS_ERROR] Failed loading FAISS resources: {type(exc).__name__}: {exc}"

    metadata: list[dict[str, Any]] = _CACHE["metadata"]
    index: faiss.Index = _CACHE["index"]
    bm25: BM25Okapi | None = _CACHE["bm25"]
    embedder: SentenceTransformer = _CACHE["embedder"]

    if not metadata or index.ntotal == 0 or bm25 is None:
        return "[FAISS_ERROR] FAISS index or metadata store is empty."

    search_text = (
        query.strip()
        if query and query.strip()
        else f"{entity} due diligence memo customer sentiment risk litigation press release"
    )
    target_lower = entity.strip().lower()

    try:
        # 1. BM25 lexical ranking
        q_tokens = _tokenize(search_text)
        bm25_scores = bm25.get_scores(q_tokens)
        bm25_order = np.argsort(bm25_scores)[::-1]
        bm25_rank = {int(doc_idx): rank + 1 for rank, doc_idx in enumerate(bm25_order)}

        # 2. FAISS dense vector ranking (cosine similarity via normalized Inner Product)
        q_vec = embedder.encode(
            [search_text],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        search_n = min(len(metadata), max(top_k * 4, 20))
        dense_sims, dense_idxs = index.search(q_vec, search_n)
        dense_score_map: dict[int, float] = {}
        dense_rank: dict[int, int] = {}
        for rank, (doc_idx, sim) in enumerate(zip(dense_idxs[0], dense_sims[0])):
            if doc_idx < 0:
                continue
            dense_rank[int(doc_idx)] = rank + 1
            dense_score_map[int(doc_idx)] = float(sim)

        # 3. Exact metadata match + Reciprocal Rank Fusion (RRF, k = 60)
        k = config.RRF_K
        fused: list[tuple[float, int, bool, float, float]] = []
        candidate_indices = set(dense_rank.keys()) | set(int(i) for i in bm25_order[:search_n])

        # Guarantee all exact-entity chunks enter candidate pool
        for idx, rec in enumerate(metadata):
            if rec["entity"].lower() == target_lower or target_lower in rec["entity"].lower():
                candidate_indices.add(idx)

        for idx in candidate_indices:
            rec = metadata[idx]
            is_exact_meta = rec["entity"].lower() == target_lower
            r_bm25 = bm25_rank.get(idx, len(metadata) + 1)
            r_dense = dense_rank.get(idx, len(metadata) + 1)
            rrf_score = (1.0 / (k + r_bm25)) + (1.0 / (k + r_dense))
            if is_exact_meta:
                # Anchor boost so target startup's own DD memos rank above semantic neighbors
                rrf_score += 0.05
            fused.append(
                (rrf_score, idx, is_exact_meta, float(bm25_scores[idx]), dense_score_map.get(idx, 0.0))
            )

        fused.sort(key=lambda x: x[0], reverse=True)
        top_hits = fused[:top_k]
    except Exception as exc:
        return f"[FAISS_ERROR] Hybrid retrieval failed for '{entity}': {type(exc).__name__}: {exc}"

    if not top_hits:
        return f"[FAISS_ERROR] No document chunks matched '{entity}'."

    exact_hits = sum(1 for _, _, is_meta, _, _ in top_hits if is_meta)
    lines = [
        f"[FAISS HYBRID ENGINE] BM25 + Dense + RRF (k={config.RRF_K}) — {entity} "
        f"(Top {len(top_hits)} chunks; {exact_hits} exact metadata match(es))"
    ]
    for rank, (rrf, idx, is_meta, bm25_s, dense_s) in enumerate(top_hits, start=1):
        rec = metadata[idx]
        match_tag = "META_EXACT" if is_meta else "SEMANTIC_NEIGHBOR"
        lines.append(
            f"{rank}. [{match_tag} | {rec['doc_type']} | sentiment={rec['sentiment']} | {rec['source_date']}] "
            f"{rec['entity']} — {rec['title']} "
            f"(RRF={rrf:.4f}, BM25={bm25_s:.2f}, Dense={dense_s:.3f})\n"
            f"   \"{rec['text']}\""
        )

    return "\n".join(lines)
