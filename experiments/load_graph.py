"""Load the GDPR-XRef graph into Neo4j and check that nothing was lost.

Reads the exported graph (nodes, edges, metadata), writes it into an empty
Neo4j database, then counts what the database holds and compares it, kind by
kind and edge type by edge type, with what the file contains. Any difference
stops the script with a non-zero exit code.

The check exists because the obvious way of loading edges fails silently: a
query that MATCHes both endpoints and then CREATEs the relationship simply
creates nothing when an endpoint is missing, and reports no error.

Usage, from the project root:
    python experiments/load_graph.py --graph dataset/processed/gdpr_graph.json --dry-run
    python experiments/load_graph.py --graph dataset/processed/gdpr_graph.json --uri bolt://localhost:7687

The password is read from the environment variable NEO4J_PASSWORD, never from
the command line, so that it does not end up in a notebook or a shell history.
"""

import argparse
import json
import os
import re
import sys
from collections import Counter

NODE_LABELS = {"root": "Root", "clause": "Clause", "recital": "Recital",
               "citation": "Citation", "chapter": "Chapter", "section": "Section"}

EDGE_PROPERTIES = ("rel", "sub", "cites_text", "cited_level", "internal")


def relationship_type(sub):
    """'hasArticle' -> 'HAS_ARTICLE', 'is_part_of' -> 'IS_PART_OF'."""
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", sub).upper()
    if not re.fullmatch(r"[A-Z]+(_[A-Z]+)*", name):
        raise ValueError(f"edge sub-type {sub!r} gives an invalid relationship type {name!r}")
    return name


def read_graph(path):
    """Load the file and check it against its own metadata before touching the database."""
    with open(path, encoding="utf-8") as f:
        graph = json.load(f)
    nodes, edges, meta = graph["nodes"], graph["edges"], graph["metadata"]

    problems = []
    if len(nodes) != meta["nodes_total"]:
        problems.append(f"{len(nodes)} nodes, metadata says {meta['nodes_total']}")
    if len(edges) != meta["edges_total"]:
        problems.append(f"{len(edges)} edges, metadata says {meta['edges_total']}")
    if dict(Counter(n["kind"] for n in nodes)) != meta["node_kinds"]:
        problems.append("node kinds differ from metadata")
    if dict(Counter(e["rel"] for e in edges)) != meta["edge_relations"]:
        problems.append("edge relations differ from metadata")

    ids = [n["id"] for n in nodes]
    if len(set(ids)) != len(ids):
        problems.append("duplicate node identifiers")
    unknown_kinds = {n["kind"] for n in nodes} - NODE_LABELS.keys()
    if unknown_kinds:
        problems.append(f"node kinds with no label: {sorted(unknown_kinds)}")
    known = set(ids)
    dangling = [e for e in edges if e["source"] not in known or e["target"] not in known]
    if dangling:
        problems.append(f"{len(dangling)} edges with an endpoint not among the nodes")

    types = {}
    for sub in {e["sub"] for e in edges}:
        types.setdefault(relationship_type(sub), set()).add(sub)
    clashes = {t: s for t, s in types.items() if len(s) > 1}
    if clashes:
        problems.append(f"two sub-types map to one relationship type: {clashes}")

    if problems:
        sys.exit("The graph file is inconsistent; nothing was loaded:\n  " + "\n  ".join(problems))
    return nodes, edges


def expected_counts(nodes, edges):
    by_label = Counter(NODE_LABELS[n["kind"]] for n in nodes)
    by_type = Counter(relationship_type(e["sub"]) for e in edges)
    return by_label, by_type


def load(driver, nodes, edges):
    with driver.session() as session:
        session.run("CREATE CONSTRAINT node_id IF NOT EXISTS "
                    "FOR (n:Node) REQUIRE n.id IS UNIQUE").consume()

        for kind, label in NODE_LABELS.items():
            rows = [{k: n[k] for k in ("id", "kind", "is_hub", "text", "heading")}
                    for n in nodes if n["kind"] == kind]
            created = session.execute_write(
                lambda tx, rows=rows, label=label: tx.run(
                    f"UNWIND $rows AS r CREATE (n:Node:{label}) SET n = r "
                    "RETURN count(n) AS c", rows=rows).single()["c"])
            if created != len(rows):
                sys.exit(f"{label}: {created} nodes created out of {len(rows)}")

        by_type = {}
        for e in edges:
            by_type.setdefault(relationship_type(e["sub"]), []).append(e)
        for rtype, group in sorted(by_type.items()):
            rows = [{"source": e["source"], "target": e["target"],
                     "props": {k: e[k] for k in EDGE_PROPERTIES}} for e in group]
            created = session.execute_write(
                lambda tx, rows=rows, rtype=rtype: tx.run(
                    "UNWIND $rows AS r "
                    "MATCH (a:Node {id: r.source}) MATCH (b:Node {id: r.target}) "
                    f"CREATE (a)-[x:{rtype}]->(b) SET x = r.props "
                    "RETURN count(x) AS c", rows=rows).single()["c"])
            if created != len(rows):
                sys.exit(f"{rtype}: {created} relationships created out of {len(rows)}")


def database_counts(driver):
    with driver.session() as session:
        labels = Counter()
        for label in NODE_LABELS.values():
            labels[label] = session.run(
                f"MATCH (n:{label}) RETURN count(n) AS c").single()["c"]
        types = Counter({r["t"]: r["c"] for r in session.run(
            "MATCH ()-[x]->() RETURN type(x) AS t, count(x) AS c")})
        total_nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    return labels, types, total_nodes


def compare(expected, found, what):
    rows, ok = [], True
    for key in sorted(set(expected) | set(found)):
        e, f = expected.get(key, 0), found.get(key, 0)
        ok &= e == f
        rows.append(f"  {key:<22}{e:>7}{f:>9}{'' if e == f else '   <-- differs'}")
    print(f"\n{what:<24}{'file':>7}{'database':>9}")
    print("\n".join(rows))
    print(f"  {'total':<22}{sum(expected.values()):>7}{sum(found.values()):>9}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--graph", required=True, help="path to gdpr_graph.json")
    parser.add_argument("--uri", default="bolt://localhost:7687")
    parser.add_argument("--user", default="neo4j")
    parser.add_argument("--reset", action="store_true",
                        help="delete everything in the database before loading")
    parser.add_argument("--dry-run", action="store_true",
                        help="check the file and print the expected counts, without a database")
    args = parser.parse_args()

    nodes, edges = read_graph(args.graph)
    by_label, by_type = expected_counts(nodes, edges)

    if args.dry_run:
        for title, counts in (("Nodes by label", by_label), ("Edges by type", by_type)):
            print(f"\n{title}")
            for key, value in sorted(counts.items()):
                print(f"  {key:<22}{value:>7}")
            print(f"  {'total':<22}{sum(counts.values()):>7}")
        print("\nDry run: the file is consistent; no database was contacted.")
        return

    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        sys.exit("Set the environment variable NEO4J_PASSWORD first.")

    from neo4j import GraphDatabase  # imported here so that --dry-run needs no driver

    with GraphDatabase.driver(args.uri, auth=(args.user, password)) as driver:
        driver.verify_connectivity()
        with driver.session() as session:
            present = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        if present and not args.reset:
            sys.exit(f"The database already holds {present} nodes. "
                     "Use --reset to delete them and load again.")
        if args.reset:
            with driver.session() as session:
                session.run("MATCH (n) DETACH DELETE n").consume()

        load(driver, nodes, edges)
        labels, types, total = database_counts(driver)

    ok = compare(by_label, labels, "Nodes by label")
    ok &= compare(by_type, types, "Edges by type")
    ok &= total == len(nodes)
    if not ok:
        sys.exit("\nThe database does not match the file.")
    print(f"\nLoaded and checked: {len(nodes)} nodes, {len(edges)} edges.")


if __name__ == "__main__":
    main()