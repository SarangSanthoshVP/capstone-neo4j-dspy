"""
Synthetic Data Generator — populates all three independent stores from the
deterministic 28-startup manifest (`data/entities_manifest.py`):

  1. SQLite (`stores/startups.db`)         -> structured financials & funding rounds
  2. FAISS  (`stores/memos.index` + json)  -> locally chunked & embedded free text
  3. Neo4j  (`bolt://localhost:7687`)      -> typed nodes & multi-hop relationships

Usage:
    python generate_sandbox.py
    python generate_sandbox.py --skip-neo4j   # populate SQLite + FAISS only
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

import faiss
import numpy as np
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

import config
from data.entities_manifest import COMPANIES, ENTITIES_MANIFEST, FOUNDERS, INVESTORS


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _chunk_text(text: str, chunk_size: int = config.CHUNK_SIZE_WORDS, overlap: int = config.CHUNK_OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text.strip()]
    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return chunks


# ---------------------------------------------------------------------------
# 1. SQLite Population
# ---------------------------------------------------------------------------
def populate_sqlite(db_path: Path = config.SQLITE_DB_PATH) -> tuple[int, int]:
    """Create tables cleanly and insert structured startup & round rows."""
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA foreign_keys = ON;")

    cur.execute(
        """
        CREATE TABLE startups (
            name TEXT PRIMARY KEY,
            sector TEXT NOT NULL,
            stage TEXT NOT NULL,
            hq_city TEXT NOT NULL,
            founded_year INTEGER NOT NULL,
            headcount INTEGER NOT NULL,
            valuation_usd_m REAL NOT NULL,
            total_raised_usd_m REAL NOT NULL,
            arr_usd_m REAL NOT NULL,
            yoy_growth_pct REAL NOT NULL,
            net_margin_pct REAL NOT NULL,
            monthly_burn_usd_k REAL NOT NULL,
            runway_months INTEGER NOT NULL,
            net_dollar_retention_pct REAL NOT NULL,
            annual_churn_pct REAL NOT NULL,
            compliance_flags INTEGER NOT NULL,
            audit_status TEXT NOT NULL,
            data_split TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE funding_rounds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            startup_name TEXT NOT NULL,
            round_name TEXT NOT NULL,
            round_year INTEGER NOT NULL,
            amount_usd_m REAL NOT NULL,
            lead_investor TEXT NOT NULL,
            FOREIGN KEY (startup_name) REFERENCES startups(name)
        )
        """
    )

    startup_count = 0
    round_count = 0

    for entity in ENTITIES_MANIFEST:
        s = entity["sql"]
        cur.execute(
            """
            INSERT INTO startups (
                name, sector, stage, hq_city, founded_year, headcount,
                valuation_usd_m, total_raised_usd_m, arr_usd_m, yoy_growth_pct,
                net_margin_pct, monthly_burn_usd_k, runway_months,
                net_dollar_retention_pct, annual_churn_pct,
                compliance_flags, audit_status, data_split
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entity["name"], s["sector"], s["stage"], s["hq_city"],
                s["founded_year"], s["headcount"], s["valuation_usd_m"],
                s["total_raised_usd_m"], s["arr_usd_m"], s["yoy_growth_pct"],
                s["net_margin_pct"], s["monthly_burn_usd_k"], s["runway_months"],
                s["net_dollar_retention_pct"], s["annual_churn_pct"],
                s["compliance_flags"], s["audit_status"], entity["split"],
            ),
        )
        startup_count += 1

        for round_name, round_year, amount_m, lead_investor in s["rounds"]:
            cur.execute(
                """
                INSERT INTO funding_rounds (startup_name, round_name, round_year, amount_usd_m, lead_investor)
                VALUES (?, ?, ?, ?, ?)
                """,
                (entity["name"], round_name, round_year, amount_m, lead_investor),
            )
            round_count += 1

    conn.commit()
    conn.close()
    return startup_count, round_count


# ---------------------------------------------------------------------------
# 2. FAISS + Metadata JSON Population (Local Embeddings)
# ---------------------------------------------------------------------------
def populate_faiss(
    index_path: Path = config.FAISS_INDEX_PATH,
    meta_path: Path = config.FAISS_META_PATH,
    model_name: str = config.EMBEDDING_MODEL,
) -> tuple[int, int]:
    """Chunk unstructured documents, embed locally, and persist FAISS + metadata."""
    records: list[dict] = []
    texts_to_embed: list[str] = []

    for entity in ENTITIES_MANIFEST:
        name = entity["name"]
        slug = _slugify(name)
        idx = 0
        for doc_type, title, source_date, sentiment, body in entity["documents"]:
            for chunk in _chunk_text(body):
                chunk_id = f"{slug}-{idx}"
                records.append(
                    {
                        "chunk_id": chunk_id,
                        "entity": name,
                        "doc_type": doc_type,
                        "title": title,
                        "source_date": source_date,
                        "sentiment": sentiment,
                        "data_split": entity["split"],
                        "text": chunk,
                    }
                )
                # Prefix entity + title in embedding input for stronger dense alignment
                texts_to_embed.append(f"{name} | {doc_type} | {title}: {chunk}")
                idx += 1

    print(f"[FAISS] Loading local embedding model: {model_name} ...")
    try:
        embedder = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        embedder = SentenceTransformer(model_name, local_files_only=False)
    vectors = embedder.encode(
        texts_to_embed,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    faiss.write_index(index, str(index_path))
    meta_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return len(records), dim


# ---------------------------------------------------------------------------
# 3. Neo4j Population (Docker / Hosted AuraDB)
# ---------------------------------------------------------------------------
def populate_neo4j(
    uri: str = config.NEO4J_URI,
    user: str = config.NEO4J_USER,
    password: str = config.NEO4J_PASSWORD,
) -> tuple[int, int]:
    """Reset sandbox graph labels and write typed nodes & relationship edges."""
    driver = GraphDatabase.driver(
        uri,
        auth=(user, password),
        connection_timeout=config.NEO4J_CONNECTION_TIMEOUT_S,
    )
    try:
        driver.verify_connectivity()
        with driver.session() as session:
            # Clean existing graph for idempotent reproducibility
            session.run("MATCH (n) DETACH DELETE n").consume()

            # Uniqueness constraints
            session.run("CREATE CONSTRAINT unique_startup IF NOT EXISTS FOR (s:Startup) REQUIRE s.name IS UNIQUE").consume()
            session.run("CREATE CONSTRAINT unique_founder IF NOT EXISTS FOR (f:Founder) REQUIRE f.name IS UNIQUE").consume()
            session.run("CREATE CONSTRAINT unique_investor IF NOT EXISTS FOR (i:Investor) REQUIRE i.name IS UNIQUE").consume()
            session.run("CREATE CONSTRAINT unique_company IF NOT EXISTS FOR (c:Company) REQUIRE c.name IS UNIQUE").consume()

            # Seed catalog nodes
            for inv_name, attrs in INVESTORS.items():
                session.run(
                    "MERGE (i:Investor {name: $name}) SET i.tier = $tier",
                    name=inv_name, tier=attrs["tier"],
                ).consume()

            for comp_name, attrs in COMPANIES.items():
                session.run(
                    "MERGE (c:Company {name: $name}) SET c.category = $category",
                    name=comp_name, category=attrs["category"],
                ).consume()

            for f_name, attrs in FOUNDERS.items():
                session.run(
                    "MERGE (f:Founder {name: $name}) SET f.track_record = $track_record",
                    name=f_name, track_record=attrs["track_record"],
                ).consume()

            # Seed startup nodes first
            for entity in ENTITIES_MANIFEST:
                s = entity["sql"]
                session.run(
                    """
                    MERGE (st:Startup {name: $name})
                    SET st.sector = $sector,
                        st.stage = $stage,
                        st.audit_status = $audit_status,
                        st.data_split = $data_split
                    """,
                    name=entity["name"],
                    sector=s["sector"],
                    stage=s["stage"],
                    audit_status=s["audit_status"],
                    data_split=entity["split"],
                ).consume()

            # Seed typed relationship edges
            for entity in ENTITIES_MANIFEST:
                name = entity["name"]
                g = entity["graph"]

                for founder_name, former_company in g["founders"]:
                    session.run(
                        """
                        MATCH (f:Founder {name: $founder}), (st:Startup {name: $startup})
                        MERGE (f)-[:FOUNDED]->(st)
                        WITH f
                        MATCH (c:Company {name: $company})
                        MERGE (f)-[:FORMERLY_AT]->(c)
                        """,
                        founder=founder_name, startup=name, company=former_company,
                    ).consume()

                for inv_name, round_name, amount_m in g["investors"]:
                    session.run(
                        """
                        MATCH (i:Investor {name: $inv}), (st:Startup {name: $startup})
                        MERGE (i)-[:INVESTED_IN {round: $round, amount_m: $amount_m}]->(st)
                        """,
                        inv=inv_name, startup=name, round=round_name, amount_m=amount_m,
                    ).consume()

                for partner_name, scope in g["partners"]:
                    session.run(
                        """
                        MATCH (st:Startup {name: $startup}), (c:Company {name: $partner})
                        MERGE (st)-[:PARTNERS_WITH {scope: $scope}]->(c)
                        """,
                        startup=name, partner=partner_name, scope=scope,
                    ).consume()

                for supplier_name, criticality in g["suppliers"]:
                    session.run(
                        """
                        MATCH (c:Company {name: $supplier}), (st:Startup {name: $startup})
                        MERGE (c)-[:SUPPLIES {criticality: $criticality}]->(st)
                        """,
                        supplier=supplier_name, startup=name, criticality=criticality,
                    ).consume()

                for comp_startup, intensity in g["competitors"]:
                    session.run(
                        """
                        MATCH (a:Startup {name: $startup}), (b:Startup {name: $comp})
                        MERGE (a)-[:COMPETES_WITH {intensity: $intensity}]->(b)
                        """,
                        startup=name, comp=comp_startup, intensity=intensity,
                    ).consume()

                for opponent, issue in g["litigation"]:
                    session.run(
                        """
                        MATCH (st:Startup {name: $startup})
                        OPTIONAL MATCH (oppC:Company {name: $opponent})
                        OPTIONAL MATCH (oppS:Startup {name: $opponent})
                        WITH st, coalesce(oppC, oppS) AS target
                        WHERE target IS NOT NULL
                        MERGE (st)-[:LITIGATED_WITH {issue: $issue}]->(target)
                        """,
                        startup=name, opponent=opponent, issue=issue,
                    ).consume()

            node_count = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            edge_count = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            return node_count, edge_count
    finally:
        driver.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Populate SQLite, FAISS, and Neo4j synthetic stores.")
    parser.add_argument("--skip-neo4j", action="store_true", help="Only populate SQLite and FAISS.")
    args = parser.parse_args()

    print("=" * 64)
    print(" ALPHAFUND DUE-DILIGENCE SANDBOX GENERATOR")
    print("=" * 64)
    print(f"Manifest entities: {len(ENTITIES_MANIFEST)} "
          f"({sum(1 for e in ENTITIES_MANIFEST if e['split'] == 'train')} train, "
          f"{sum(1 for e in ENTITIES_MANIFEST if e['split'] == 'heldout')} held-out)")

    # 1. SQLite
    startups, rounds = populate_sqlite()
    print(f"[SQLite] Populated {config.SQLITE_DB_PATH.name}: "
          f"{startups} startups, {rounds} funding_rounds rows.")

    # 2. FAISS
    chunks, dim = populate_faiss()
    print(f"[FAISS]  Persisted {config.FAISS_INDEX_PATH.name} & {config.FAISS_META_PATH.name}: "
          f"{chunks} vectors ({dim} dims, all-MiniLM-L6-v2).")

    # 3. Neo4j
    if args.skip_neo4j:
        print("[Neo4j]  Skipped (--skip-neo4j flag).")
        return 0

    try:
        nodes, edges = populate_neo4j()
        print(f"[Neo4j]  Populated {config.NEO4J_URI}: {nodes} nodes, {edges} relationship edges.")
    except Exception as exc:
        print(f"[Neo4j]  WARNING: Could not connect to {config.NEO4J_URI} ({type(exc).__name__}: {exc})")
        print("         Start Neo4j via `docker compose up -d neo4j` and re-run `python generate_sandbox.py`.")
        return 1

    print("=" * 64)
    print(" ALL THREE STORES POPULATED SUCCESSFULLY")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
