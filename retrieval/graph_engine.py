"""
Engine 3 — Neo4j GraphRAG Relationship Traversal.

Runs a 1–2 hop Cypher traversal starting at the target `:Startup` node with
hub-node degree pruning (`COUNT { (n)--() } < 100`, mirroring project3_graphragOG).
Degrades gracefully with a `[GRAPH_ERROR]` tagged string if Neo4j is stopped,
unreachable, or empty — never crashes the caller.
"""

from __future__ import annotations

from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError, ServiceUnavailable

import config


def check_neo4j_health(
    uri: str = config.NEO4J_URI,
    user: str = config.NEO4J_USER,
    password: str = config.NEO4J_PASSWORD,
) -> tuple[bool, str]:
    """Quick connectivity check returning (is_healthy, detail_message)."""
    driver = None
    try:
        driver = GraphDatabase.driver(
            uri,
            auth=(user, password),
            connection_timeout=config.NEO4J_CONNECTION_TIMEOUT_S,
        )
        driver.verify_connectivity()
        with driver.session() as session:
            nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        return True, f"Connected ({nodes} nodes)"
    except Exception as exc:
        return False, f"Unavailable ({type(exc).__name__})"
    finally:
        if driver is not None:
            driver.close()


def query_graph(
    entity: str,
    max_hops: int = 2,
    uri: str = config.NEO4J_URI,
    user: str = config.NEO4J_USER,
    password: str = config.NEO4J_PASSWORD,
) -> str:
    """
    Query Neo4j for direct connections and 2-hop multi-hop paths around a startup.
    Returns a labeled `[GRAPH ENGINE]` context string, or `[GRAPH_ERROR]`.
    """
    if not entity or not entity.strip():
        return "[GRAPH_ERROR] Empty entity name provided."

    hops = max(1, min(int(max_hops), 3))
    driver = None
    try:
        driver = GraphDatabase.driver(
            uri,
            auth=(user, password),
            connection_timeout=config.NEO4J_CONNECTION_TIMEOUT_S,
        )
        driver.verify_connectivity()

        with driver.session() as session:
            # Verify entity exists in graph
            start_rec = session.run(
                """
                MATCH (st:Startup)
                WHERE toLower(st.name) = toLower($entity)
                RETURN st.name AS name, st.sector AS sector, st.stage AS stage
                LIMIT 1
                """,
                entity=entity.strip(),
            ).single()

            if start_rec is None:
                return f"[GRAPH_ERROR] No :Startup node found in Neo4j for '{entity}'."

            canonical_name = start_rec["name"]

            # 1-hop typed relationships (direct facts)
            direct_rows = session.run(
                """
                MATCH (st:Startup {name: $name})-[r]-(neighbor)
                RETURN
                    startNode(r).name AS src,
                    type(r) AS rel,
                    endNode(r).name AS dst,
                    labels(neighbor)[0] AS neighbor_label,
                    properties(r) AS rel_props,
                    properties(neighbor) AS neighbor_props
                ORDER BY type(r), neighbor.name
                """,
                name=canonical_name,
            ).data()

            # 2-hop pruned neighborhood traversal (mirrors project3_graphragOG hub pruning)
            hop_query = f"""
            MATCH path = (st:Startup {{name: $name}})-[*2..{hops}]-(target)
            WHERE target <> st
              AND ALL(n IN nodes(path)[1..-1] WHERE COUNT {{ (n)--() }} < 100)
              AND (target:Startup OR target:Company OR target:Investor)
            RETURN DISTINCT
                [n IN nodes(path) | n.name] AS node_seq,
                [r IN relationships(path) | type(r)] AS edge_seq
            LIMIT 12
            """
            multihop_rows = session.run(hop_query, name=canonical_name).data()

    except (ServiceUnavailable, OSError, TimeoutError) as exc:
        return (
            f"[GRAPH_ERROR] Neo4j unreachable at {uri} ({type(exc).__name__}). "
            "Start Neo4j via `docker compose up -d neo4j` to restore graph traversal."
        )
    except Neo4jError as exc:
        return f"[GRAPH_ERROR] Neo4j Cypher error for '{entity}': {exc.message}"
    except Exception as exc:
        return f"[GRAPH_ERROR] Graph query failed for '{entity}': {type(exc).__name__}: {exc}"
    finally:
        if driver is not None:
            driver.close()

    if not direct_rows and not multihop_rows:
        return f"[GRAPH_ERROR] Startup '{canonical_name}' exists in Neo4j but has no edges."

    # Group direct edges for concise readability
    grouped: dict[str, list[str]] = {}
    litigation_alerts: list[str] = []

    for row in direct_rows:
        rel = row["rel"]
        src, dst = row["src"], row["dst"]
        props = row["rel_props"] or {}
        n_props = row["neighbor_props"] or {}

        detail_parts = []
        for key in ("round", "amount_m", "scope", "intensity", "issue", "criticality"):
            if key in props and props[key] is not None:
                val = f"${props[key]}M" if key == "amount_m" else str(props[key])
                detail_parts.append(f"{key}={val}")
        if "tier" in n_props:
            detail_parts.append(f"tier={n_props['tier']}")
        if "track_record" in n_props:
            detail_parts.append(f"track_record={n_props['track_record']}")

        detail_str = f" ({', '.join(detail_parts)})" if detail_parts else ""
        edge_str = f"({src}) --[{rel}]--> ({dst}){detail_str}"
        grouped.setdefault(rel, []).append(edge_str)

        if rel == "LITIGATED_WITH":
            litigation_alerts.append(f"({src}) --[LITIGATED_WITH]--> ({dst}){detail_str}")

    lines = [
        f"[GRAPH ENGINE] Neo4j Relationship Topology — {canonical_name} "
        f"({len(direct_rows)} direct edge(s), {len(multihop_rows)} multi-hop path(s))"
    ]

    if litigation_alerts:
        lines.append("RISK ALERT — Active Litigation:")
        for alert in litigation_alerts:
            lines.append(f"  ! {alert}")
    else:
        lines.append("Litigation Check: None recorded in graph.")

    lines.append("Direct Relationships (1-hop):")
    for rel_type in sorted(grouped.keys()):
        for item in grouped[rel_type]:
            lines.append(f"  - {item}")

    if multihop_rows:
        lines.append(f"Multi-Hop Ecosystem Paths (up to {hops}-hop, hub-pruned):")
        seen: set[str] = set()
        for row in multihop_rows:
            nodes = row["node_seq"]
            edges = row["edge_seq"]
            path_str = nodes[0]
            for i, edge in enumerate(edges):
                path_str += f" --[{edge}]-- {nodes[i + 1]}"
            if path_str not in seen:
                seen.add(path_str)
                lines.append(f"  - {path_str}")

    return "\n".join(lines)
