"""Retrievers V and G-fixed, their variants, and the structural counts behind them.

The configurations:

- V: the first k chunks of a hybrid ranking, in which exact vector similarity
  and full-text search are fused by reciprocal rank fusion.
- G-fixed: the first k/2 chunks of the same ranking, then up to k/2 chunks
  reached through the references of the graph, one per citation, the most
  similar to the question; places left empty are filled from the ranking.

The graph is queried in Cypher; the selection rules of G are applied in Python
to what the queries return. A check mode recomputes the neighbourhood of every
chunk from the graph file and compares it with what the Cypher queries return,
because a wrong pattern in a query returns fewer rows without an error.

Usage, from the project root, once the chunks are stored (build_chunks.py):
    python experiments/retrievers.py --stats
    python experiments/retrievers.py --check --graph dataset/processed/gdpr_graph.json
    python experiments/retrievers.py --questions FILE --chunks DIR --revision REV --out DIR

Environment: NEO4J_PASSWORD, and HF_TOKEN for the query embeddings.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from gdpr_structure import chapter_of  # noqa: E402

URI = "bolt://localhost:7687"
MODEL = "google/embeddinggemma-300m"
QUERY_PROMPT = "task: search result | query: "
FULLTEXT_INDEX = "chunk_fulltext"
FULLTEXT_ANALYZER = "english"   # the analyzer build_chunks.py gives the index
RRF_K = 60                       # Cormack, Clarke and Buettcher (SIGIR 2009)
DEPTHS = (5, 10, 20)
KEEP_RANKING = 50                # positions of each ranking kept in the output
REFERENCE_TYPES = ("CITES_TEXT", "CITES_CHAPTER", "CITES_SECTION")
LUCENE_SPECIAL = set('+-&|!(){}[]^"~*?:\\/')

# share: the part of the k places taken from the ranking.
CONFIGS = {
    "V":         {"kind": "V", "ranking": "hybrid"},
    "V-vec":     {"kind": "V", "ranking": "vector"},
    "V-txt":     {"kind": "V", "ranking": "fulltext"},
    "G":         {"kind": "G", "share": 0.5, "per_reference": 1, "chapters": True,
                  "directions": ("out", "in")},
    "G-3":       {"kind": "G", "share": 0.3, "per_reference": 1, "chapters": True,
                  "directions": ("out", "in")},
    "G-7":       {"kind": "G", "share": 0.7, "per_reference": 1, "chapters": True,
                  "directions": ("out", "in")},
    "G-cand2":   {"kind": "G", "share": 0.5, "per_reference": 2, "chapters": True,
                  "directions": ("out", "in")},
    "G-candall": {"kind": "G", "share": 0.5, "per_reference": None, "chapters": True,
                  "directions": ("out", "in")},
    "G-nochap":  {"kind": "G", "share": 0.5, "per_reference": 1, "chapters": False,
                  "directions": ("out", "in")},
    "G-out":     {"kind": "G", "share": 0.5, "per_reference": 1, "chapters": True,
                  "directions": ("out",)},
    # Exploratory, decided after the first run on the evaluation questions:
    # G with seeds and fill from the vector ranking, to be compared with V-vec.
    "G-vec":     {"kind": "G", "ranking": "vector", "share": 0.5, "per_reference": 1,
                  "chapters": True, "directions": ("out", "in")},
}


def seeds_for(share, k):
    """Places taken from the ranking: share * k, rounded half up."""
    return int(share * k + 0.5)


MAX_SEEDS = max(seeds_for(c["share"], k) for c in CONFIGS.values() if c["kind"] == "G"
                for k in DEPTHS)
SEED_RANKINGS = sorted({c.get("ranking", "hybrid") for c in CONFIGS.values()
                        if c["kind"] == "G"})


def seed_pool(rankings):
    """Every chunk that can be a seed of some configuration, in ranking order."""
    return list(dict.fromkeys(c for r in SEED_RANKINGS for c in rankings[r][:MAX_SEEDS]))


# ---------------------------------------------------------------- structure

def scope(chunk_id):
    """Nodes whose references belong to a chunk, for the expansion of G.

    Outgoing: the chunk's node and, for a point, its paragraph, whose opening and
    closing words the chunk carries. Incoming: the same, and the chunk's article.
    """
    parts = chunk_id.split("-")
    nodes = [chunk_id]
    if len(parts) == 3:
        nodes.append("-".join(parts[:2]))
    return nodes, nodes + [parts[0]]


def group_key(row):
    """One citation, one reference, for the expansion of G."""
    if row["dir"] == "in":
        return ("in", row["citing"])
    if row["rtype"] == "CITES_TEXT":
        return ("out", row["citing"], row["text"])
    return ("out", row["citing"], row["rtype"], chapter_of(row["reached"]))


# ---------------------------------------------------------------- Cypher

Q_VECTOR = ("MATCH (c:Chunk) "
            "RETURN c.id AS id, vector.similarity.cosine(c.embedding, $q) AS score")
Q_FULLTEXT = (f"CALL db.index.fulltext.queryNodes('{FULLTEXT_INDEX}', $text) "
              "YIELD node, score RETURN node.id AS id, score")
Q_OUT = ("UNWIND $scopes AS sc "
         "MATCH (n:Node {id: sc.node})-[r:CITES_TEXT|CITES_CHAPTER|CITES_SECTION]->(t:Node) "
         "MATCH (t)-[:HAS_POINT|HAS_SUB_POINT*0..2]->(leaf:Chunk) "
         "RETURN sc.seed AS seed, 'out' AS dir, n.id AS citing, type(r) AS rtype, "
         "r.cites_text AS text, t.id AS reached, leaf.id AS leaf, "
         "CASE WHEN $q IS NULL THEN null "
         "ELSE vector.similarity.cosine(leaf.embedding, $q) END AS sim")
Q_IN = ("UNWIND $scopes AS sc "
        "MATCH (x:Node)-[r:CITES_TEXT|CITES_CHAPTER|CITES_SECTION]->(n:Node {id: sc.node}) "
        "MATCH (x)-[:HAS_POINT|HAS_SUB_POINT*0..2]->(leaf:Chunk) "
        "RETURN sc.seed AS seed, 'in' AS dir, x.id AS citing, type(r) AS rtype, "
        "r.cites_text AS text, x.id AS reached, leaf.id AS leaf, "
        "CASE WHEN $q IS NULL THEN null "
        "ELSE vector.similarity.cosine(leaf.embedding, $q) END AS sim")


def neighbourhood(session, seeds, q):
    """Rows of the references of the seeds, one per chunk under each node reached."""
    out_scopes, in_scopes = [], []
    for s in seeds:
        out_nodes, in_nodes = scope(s)
        out_scopes += [{"seed": s, "node": n} for n in out_nodes]
        in_scopes += [{"seed": s, "node": n} for n in in_nodes]
    rows = [dict(r) for r in session.run(Q_OUT, scopes=out_scopes, q=q)]
    rows += [dict(r) for r in session.run(Q_IN, scopes=in_scopes, q=q)]
    return rows


def fulltext_query(text):
    """Lower case, so that AND, OR and NOT are not operators; escape special characters."""
    return "".join("\\" + ch if ch in LUCENE_SPECIAL else ch for ch in text.lower())


# ---------------------------------------------------------------- selection

def ordered(scores):
    """Ids by decreasing score, ties broken by id."""
    return [i for i, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def rrf(*rankings):
    fused = defaultdict(float)
    for ranking in rankings:
        for position, chunk in enumerate(ranking, start=1):
            fused[chunk] += 1.0 / (RRF_K + position)
    return ordered(fused)


def expand(rows, seeds, config, budget):
    """Up to `budget` chunks reached through the references of the seeds.

    The result does not depend on the order in which the rows arrive: candidates are
    chosen by similarity and identifier, and every seed whose references reach a
    chosen chunk is recorded, the reference shown being the first in sorted order.
    """
    seeds = set(seeds)
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["seed"] not in seeds or row["dir"] not in config["directions"]:
            continue
        if not config["chapters"] and row["rtype"] != "CITES_TEXT":
            continue
        if row["leaf"] in seeds:
            continue
        groups[group_key(row)][row["leaf"]].append(row)

    def order(row):
        return (row["seed"], row["dir"], row["citing"], row["rtype"], row["text"] or "",
                row["reached"])

    picked = {}
    for key in sorted(groups, key=str):
        leaves = sorted(groups[key].items(), key=lambda item: (-item[1][0]["sim"], item[0]))
        for leaf, leaf_rows in leaves[:config["per_reference"]]:
            first = min(leaf_rows, key=order)
            if leaf not in picked:
                picked[leaf] = {"chunk": leaf, "origin": "expansion", "sim": first["sim"],
                                "seed": first["seed"], "seeds": set(),
                                "dir": first["dir"], "citing": first["citing"],
                                "rtype": first["rtype"], "text": first["text"],
                                "reached": first["reached"]}
            picked[leaf]["seeds"].update(r["seed"] for r in leaf_rows)
    for p in picked.values():
        p["seeds"] = sorted(p["seeds"])
    chosen = sorted(picked.values(), key=lambda p: (-p["sim"], p["chunk"]))
    return chosen[:budget], len(groups)


def select(config, k, rankings, rows):
    """The k chunks a configuration returns at depth k, with their origin."""
    if config["kind"] == "V":
        ranking = rankings[config["ranking"]]
        return [{"chunk": c, "origin": "ranking", "rank": i + 1}
                for i, c in enumerate(ranking[:k])], {}
    fused = rankings[config.get("ranking", "hybrid")]
    n_seeds = seeds_for(config["share"], k)
    seeds = fused[:n_seeds]
    result = [{"chunk": c, "origin": "ranking", "rank": i + 1} for i, c in enumerate(seeds)]
    expansion, references = expand(rows, seeds, config, k - n_seeds)
    result += expansion
    taken = {r["chunk"] for r in result}
    for i, c in enumerate(fused[n_seeds:], start=n_seeds + 1):
        if len(result) == k:
            break
        if c not in taken:
            result.append({"chunk": c, "origin": "fill", "rank": i})
            taken.add(c)
    return result, {"seeds": n_seeds, "expansion": len(expansion),
                    "references_available": references}


# ---------------------------------------------------------------- reference computation

def reference_rows(graph_path, chunk_ids):
    """The neighbourhood of every chunk, computed from the graph file, without Neo4j."""
    with open(graph_path, encoding="utf-8") as f:
        graph = json.load(f)
    rtype = {"cites_text": "CITES_TEXT", "cites_chapter": "CITES_CHAPTER",
             "cites_section": "CITES_SECTION"}
    children, edges = defaultdict(list), []
    for e in graph["edges"]:
        if e["sub"] in ("hasPoint", "hasSubPoint"):
            children[e["source"]].append(e["target"])
        elif e["sub"] in rtype:
            edges.append(e)
    chunk_set = set(chunk_ids)

    def leaves(node, depth=0):
        found = [node] if node in chunk_set else []
        if depth < 2:
            for child in children.get(node, []):
                found += leaves(child, depth + 1)
        return found

    out_index, in_index = defaultdict(list), defaultdict(list)
    for e in edges:
        out_index[e["source"]].append(e)
        in_index[e["target"]].append(e)
    rows = set()
    for seed in chunk_ids:
        out_nodes, in_nodes = scope(seed)
        for n in out_nodes:
            for e in out_index.get(n, []):
                for leaf in leaves(e["target"]):
                    rows.add((seed, "out", n, rtype[e["sub"]], e["cites_text"],
                              e["target"], leaf))
        for n in in_nodes:
            for e in in_index.get(n, []):
                for leaf in leaves(e["source"]):
                    rows.add((seed, "in", e["source"], rtype[e["sub"]], e["cites_text"],
                              e["source"], leaf))
    return rows


def as_tuple(row):
    return (row["seed"], row["dir"], row["citing"], row["rtype"], row["text"],
            row["reached"], row["leaf"])


# ---------------------------------------------------------------- modes

def connect():
    from neo4j import GraphDatabase
    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        sys.exit("Set the environment variable NEO4J_PASSWORD first.")
    driver = GraphDatabase.driver(URI, auth=("neo4j", password))
    driver.verify_connectivity()
    return driver


def chunk_ids(session):
    ids = sorted(r["id"] for r in session.run("MATCH (c:Chunk) RETURN c.id AS id"))
    if not ids:
        sys.exit("No chunks in the database: run build_chunks.py first.")
    return ids


def stats(session):
    """The structural counts behind the expansion of G."""
    total = session.run("MATCH ()-[r:CITES_TEXT]->() RETURN count(r) AS c").single()["c"]
    sources = Counter({("chunk" if r["chunk"] else "paragraph with points"): r["c"]
                       for r in session.run("MATCH (a)-[r:CITES_TEXT]->() "
                                            "RETURN a:Chunk AS chunk, count(*) AS c")})
    targets = Counter()
    for r in session.run("MATCH ()-[r:CITES_TEXT]->(b) RETURN b:Chunk AS chunk, "
                         "b.id CONTAINS '-' AS below, count(*) AS c"):
        targets["chunk" if r["chunk"] else
                ("paragraph with points" if r["below"] else "article")] += r["c"]
    under = [r["n"] for r in session.run(
        "MATCH ()-[:CITES_TEXT]->(b) WHERE NOT b:Chunk "
        "CALL (b) { MATCH (b)-[:HAS_POINT|HAS_SUB_POINT*1..2]->(l:Chunk) "
        "RETURN count(l) AS n } RETURN n")]
    per_citation = Counter((r["s"], r["t"]) for r in session.run(
        "MATCH (a)-[r:CITES_TEXT]->() RETURN a.id AS s, r.cites_text AS t"))
    multi = {k: v for k, v in per_citation.items() if v > 1}
    chapter_refs = {(r["s"], r["type"], chapter_of(r["t"])) for r in session.run(
        "MATCH (a)-[r:CITES_CHAPTER|CITES_SECTION]->(b) "
        "RETURN a.id AS s, type(r) AS type, b.id AS t")}

    print(f"Textual references (CITES_TEXT): {total}")
    for name, counts in (("leaving", sources), ("reaching", targets)):
        for kind, n in sorted(counts.items()):
            print(f"  {name}: {kind:<24}{n:>5}")
    print(f"References reaching a node without a chunk: {len(under)}; chunks under it: "
          f"median {statistics.median(under)}, max {max(under)}")
    print(f"Citations producing more than one edge: {len(multi)}, "
          f"with {sum(multi.values())} edges")
    print(f"Chapter and section references, grouped by citing node and chapter: "
          f"{len(chapter_refs)}")


def check(session, graph_path):
    """Cypher neighbourhood of every chunk against the one computed from the graph file."""
    ids = chunk_ids(session)
    expected = reference_rows(graph_path, ids)
    found = {as_tuple(r) for r in neighbourhood(session, ids, None)}
    missing, extra = expected - found, found - expected
    print(f"Neighbourhood rows: {len(expected)} from the graph file, {len(found)} from Cypher; "
          f"{len(missing)} missing, {len(extra)} extra")
    for label, rows in (("missing", missing), ("extra", extra)):
        for row in sorted(rows)[:5]:
            print(f"  {label}: {row}")
    if missing or extra:
        sys.exit("The Cypher queries do not return the neighbourhood of the graph file.")
    print("Check passed: the Cypher queries return exactly the neighbourhood of the graph file.")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__)),
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(session, questions_path, chunks_dir, revision, out_dir):
    import neo4j
    import sentence_transformers
    import torch
    import yaml
    from sentence_transformers import SentenceTransformer

    with open(os.path.join(chunks_dir, "manifest.json"), encoding="utf-8") as f:
        chunks_manifest = json.load(f)
    if os.path.exists(os.path.join(out_dir, "manifest.json")):
        sys.exit(f"{out_dir} already holds a run; choose another folder.")
    os.makedirs(out_dir, exist_ok=True)

    with open(questions_path, encoding="utf-8") as f:
        questions = [{"id": q["id"], "question": q["question"].strip()}
                     for q in yaml.safe_load(f)]

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set the environment variable HF_TOKEN first.")
    model = SentenceTransformer(MODEL, revision=revision, token=token, device="cpu")
    if model.prompts.get("query") != QUERY_PROMPT:
        sys.exit(f"The model's query prompt is {model.prompts.get('query')!r}, "
                 f"not {QUERY_PROMPT!r}.")
    n_chunks = len(chunk_ids(session))
    analyzer = session.run("SHOW FULLTEXT INDEXES YIELD name, options WHERE name = $n "
                           "RETURN options.indexConfig.`fulltext.analyzer` AS a",
                           n=FULLTEXT_INDEX).single()["a"]
    if analyzer != FULLTEXT_ANALYZER:
        sys.exit(f"The full-text index uses the analyzer {analyzer!r}, not "
                 f"{FULLTEXT_ANALYZER!r}: store the chunks again with build_chunks.py --reset.")

    results_path = os.path.join(out_dir, "retrieval.jsonl")
    with open(results_path, "w", encoding="utf-8") as out:
        for q in questions:
            vector = model.encode_query(q["question"], normalize_embeddings=True,
                                        convert_to_numpy=True).astype("float32").tolist()
            vec_scores = {r["id"]: r["score"] for r in session.run(Q_VECTOR, q=vector)}
            if len(vec_scores) != n_chunks:
                sys.exit(f"{q['id']}: {len(vec_scores)} chunks scored, not {n_chunks}.")
            txt_scores = {r["id"]: r["score"] for r in session.run(
                Q_FULLTEXT, text=fulltext_query(q["question"]))}
            rankings = {"vector": ordered(vec_scores), "fulltext": ordered(txt_scores)}
            rankings["hybrid"] = rrf(rankings["vector"], rankings["fulltext"])

            rows = neighbourhood(session, seed_pool(rankings), vector)
            results = {}
            for name, config in CONFIGS.items():
                results[name] = {}
                for k in DEPTHS:
                    chunks, info = select(config, k, rankings, rows)
                    results[name][str(k)] = {"chunks": chunks, **info}
            record = {"id": q["id"], "question": q["question"],
                      "fulltext_query": fulltext_query(q["question"]),
                      "fulltext_matches": len(txt_scores),
                      "rankings": {n: r[:KEEP_RANKING] for n, r in rankings.items()},
                      "results": results}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{q['id']}: {len(txt_scores)} full-text matches; G expansion at k=10: "
                  f"{results['G']['10']['expansion']} of "
                  f"{10 - seeds_for(0.5, 10)} places, "
                  f"{results['G']['10']['references_available']} references")

    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"),
        "git_commit": git_commit(), "questions_file": os.path.basename(questions_path),
        "questions_sha256": sha256(questions_path), "questions": len(questions),
        "chunks_dir": chunks_dir, "chunks_created_utc": chunks_manifest.get("created_utc"),
        "model": MODEL, "revision": revision, "query_prompt": QUERY_PROMPT,
        "rrf_k": RRF_K, "depths": list(DEPTHS), "configs": CONFIGS,
        "fulltext_analyzer": analyzer,
        "neo4j": session.run("CALL dbms.components() YIELD name, versions "
                             "WHERE name = 'Neo4j Kernel' "
                             "RETURN versions[0] AS v").single()["v"],
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "sentence_transformers": sentence_transformers.__version__,
                     "neo4j_driver": neo4j.__version__},
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\nWritten to {out_dir}: retrieval.jsonl, manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stats", action="store_true", help="print the structural counts")
    parser.add_argument("--check", action="store_true",
                        help="compare the Cypher neighbourhood with the graph file")
    parser.add_argument("--graph", help="graph file, for --check")
    parser.add_argument("--questions", help="questions file (YAML)")
    parser.add_argument("--chunks", help="folder of the stored chunks (build_chunks.py --out)")
    parser.add_argument("--revision", help="commit hash of the embedding model")
    parser.add_argument("--out", help="folder for the results")
    args = parser.parse_args()

    driver = connect()
    with driver, driver.session() as session:
        if args.stats:
            stats(session)
        if args.check:
            if not args.graph:
                parser.error("--check needs --graph")
            check(session, args.graph)
        if args.questions:
            if not (args.chunks and args.revision and args.out):
                parser.error("--questions needs --chunks, --revision and --out")
            run(session, args.questions, args.chunks, args.revision, args.out)
        if not (args.stats or args.check or args.questions):
            parser.error("nothing to do: give --stats, --check or --questions")


if __name__ == "__main__":
    main()
