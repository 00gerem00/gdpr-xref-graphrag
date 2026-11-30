"""Build the text chunks of the provisions, embed them, and store them in Neo4j.

One chunk per leaf of the structure: a lettered point, a paragraph without
points, or a definition of Art. 4 without points. A paragraph that has points,
and an article node, get no chunk of their own: their text is carried by the
chunks of their points. Recitals and footnotes get no chunk.

Each chunk has a title (the article number and heading) and a text: the
structural path, then the opening words of the paragraph, the point with its
label, and the closing words of the paragraph where there are any.

The chunks and their embeddings are saved as soon as they are computed, and a
later session can start from the saved files instead of computing them again.
In Neo4j the chunks receive a full-text index and no vector index: vector search
is exact, over all chunks, because the approximate index returned results that
differed from exact search.

Every count is checked against values fixed in advance, and the script stops
at the first one that differs. The values below were measured on the graph
file and are the graph's, not a target: if the graph changes, they change.

Usage, from the project root:
    python experiments/build_chunks.py --graph GRAPH --dry-run             (chunks only)
    python experiments/build_chunks.py --graph GRAPH --out DIR             (compute and store)
    python experiments/build_chunks.py --graph GRAPH --from DIR            (reuse and store)

Environment: NEO4J_PASSWORD, and HF_TOKEN when the embeddings are computed.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from gdpr_structure import DEFINITIONS_ARTICLE, NO_NUMBERED_PARAGRAPHS  # noqa: E402

EXPECTED = {
    "paragraph": 327,    # paragraphs without points, all articles but Art. 4
    "definition": 23,    # definitions of Art. 4 without points
    "point": 363,        # lettered points, including those of three definitions
                         # and the four indents of Art. 53(1)
}
EXPECTED_PARENTS = 65    # nodes with points: 62 paragraphs and 3 definitions
EXPECTED_CLOSING = 5     # of those, the ones with words after the list

INDENT_ARTICLE = 53      # the only list introduced by dashes, numbered 1 to 4 in the graph
ORDINALS = ("first", "second", "third", "fourth")

MODEL = "google/embeddinggemma-300m"
DIMENSION = 768                            # from the model card; checked on the output
DOCUMENT_PROMPT = "title: none | text: "   # the model's own document prompt, checked at run time
FULLTEXT_INDEX = "chunk_fulltext"
FULLTEXT_ANALYZER = "english"            # stemming and English stop words
CHUNK_FIELDS = ("id", "kind", "title", "text", "document")
URI = "bolt://localhost:7687"


def split_id(node_id):
    parts = node_id.split("-")
    return int(parts[0][len("article"):]), parts[1:]


def reference(node_id):
    """'article6-1-f' -> 'Article 6(1)(f)'; 'article19-1' -> 'Article 19';
    'article50-1-a' -> 'Article 50(a)', since Art. 50 has points but no numbered paragraph."""
    article, rest = split_id(node_id)
    if len(rest) == 2 and article == INDENT_ARTICLE:
        return f"Article {article}({rest[0]}), {ORDINALS[int(rest[1]) - 1]} indent"
    if len(rest) == 2 and not re.fullmatch(r"[a-z]", rest[1]):
        sys.exit(f"{node_id}: unexpected point label")
    ref = f"Article {article}"
    if article not in NO_NUMBERED_PARAGRAPHS:
        ref += f"({rest[0]})"
    if len(rest) == 2:
        ref += f"({rest[1]})"
    return ref


def label(node_id):
    """The label a unit carries in the text: '(f) ', '(16) ', '- ', or nothing."""
    article, rest = split_id(node_id)
    if len(rest) == 2:
        return "- " if article == INDENT_ARTICLE else f"({rest[1]}) "
    if article == DEFINITIONS_ARTICLE:
        return f"({rest[0]}) "
    return ""


def build_chunks(nodes, edges):
    by_id = {n["id"]: n for n in nodes}
    children = defaultdict(list)
    chapter, section = {}, {}
    for e in edges:
        if e["sub"] in ("hasPoint", "hasSubPoint"):
            children[e["source"]].append(e["target"])
        elif e["sub"] == "isPartOfChapter":
            chapter[e["source"]] = e["target"]
        elif e["sub"] == "isPartOfSection":
            section[e["source"]] = e["target"]

    article_chapeaus = [i for i, n in by_id.items() if n["kind"] == "clause"
                        and "-" not in i and n["text"] != n["heading"]]
    if article_chapeaus != [f"article{DEFINITIONS_ARTICLE}"]:
        sys.exit(f"Expected text beyond the heading on Art. 4 only, found {article_chapeaus}")

    parents = {i for i in children if i.startswith("article") and "-" in i}
    chunks, closing = [], set()
    for node_id, node in by_id.items():
        if node["kind"] != "clause" or "-" not in node_id or children.get(node_id):
            continue
        article_id = node_id.split("-")[0]
        article = by_id[article_id]
        number, rest = split_id(node_id)

        path = []
        chapter_id = chapter[article_id]
        path.append(f"Chapter {chapter_id[len('chapter'):]} ({by_id[chapter_id]['heading']})")
        if article_id in section:
            section_id = section[article_id]
            path.append(f"Section {section_id.split('-')[1]} ({by_id[section_id]['heading']})")
        path.append(reference(node_id))

        body = []
        if article["text"] != article["heading"]:
            body.append(article["text"])
        if len(rest) == 2:
            parent_id = "-".join(node_id.split("-")[:2])
            opening, *after = by_id[parent_id]["text"].split("\n\n", 1)
            body.append(label(parent_id) + opening)
            body.append(label(node_id) + node["text"])
            if after:
                body.append(after[0])
                closing.add(parent_id)
            kind = "point"
        else:
            body.append(label(node_id) + node["text"])
            kind = "definition" if number == DEFINITIONS_ARTICLE else "paragraph"

        title = f"Article {number} ({article['heading']})"
        text = " > ".join(path) + "\n" + "\n".join(body)
        chunks.append({"id": node_id, "kind": kind, "title": title, "text": text,
                       "document": f"title: {title} | text: {text}"})

    found = Counter(c["kind"] for c in chunks)
    problems = [f"{k}: {found.get(k, 0)} chunks, expected {v}"
                for k, v in EXPECTED.items() if found.get(k, 0) != v]
    if len(parents) != EXPECTED_PARENTS:
        problems.append(f"{len(parents)} nodes with points, expected {EXPECTED_PARENTS}")
    if len(closing) != EXPECTED_CLOSING:
        problems.append(f"{len(closing)} nodes with closing words, expected {EXPECTED_CLOSING}")
    if len({c["id"] for c in chunks}) != len(chunks):
        problems.append("duplicate chunk identifiers")
    if problems:
        sys.exit("The chunks differ from what was expected; nothing was written:\n  "
                 + "\n  ".join(problems))
    chunks.sort(key=lambda c: c["id"])
    return chunks, sorted(closing)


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


def check_vectors(vectors, n):
    import numpy as np
    if vectors.shape != (n, DIMENSION):
        sys.exit(f"Unexpected embedding shape {vectors.shape}.")
    if not np.isfinite(vectors).all():
        sys.exit("Some embeddings are not finite.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        sys.exit("Some embeddings are not unit length.")


def embed(chunks, revision, device):
    import numpy as np
    import sentence_transformers
    import torch
    import transformers
    from huggingface_hub import HfApi
    from sentence_transformers import SentenceTransformer

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set the environment variable HF_TOKEN first.")
    sha = HfApi().model_info(MODEL, revision=revision, token=token).sha
    model = SentenceTransformer(MODEL, revision=sha, token=token, device=device)

    dtype = next(model.parameters()).dtype
    if dtype != torch.float32:
        sys.exit(f"The model loaded in {dtype}, not float32.")
    if model.prompts.get("document") != DOCUMENT_PROMPT:
        sys.exit(f"The model's document prompt is {model.prompts.get('document')!r}, "
                 f"not {DOCUMENT_PROMPT!r}: the chunk format has to be revised.")

    # The documents carry their own prompt, with the real title, so the library must add
    # none. Check that on three chunks: our string with title 'none' must give exactly what
    # the library's own document encoding gives.
    sample = [c["text"] for c in chunks[:3]]
    ours = model.encode_document([DOCUMENT_PROMPT + t for t in sample], prompt="",
                                 normalize_embeddings=True, convert_to_numpy=True)
    theirs = model.encode_document(sample, normalize_embeddings=True, convert_to_numpy=True)
    if not np.allclose(ours, theirs, atol=1e-5):
        sys.exit("The explicit prompt does not reproduce the library's document encoding.")

    lengths = [len(model.tokenizer(c["document"])["input_ids"]) for c in chunks]
    for c, n in zip(chunks, lengths):
        c["n_tokens"] = n
    if max(lengths) > model.max_seq_length:
        longest = max(chunks, key=lambda c: c["n_tokens"])
        sys.exit(f"{longest['id']} has {longest['n_tokens']} tokens; the model reads "
                 f"{model.max_seq_length}. It would be truncated without warning.")

    vectors = model.encode_document([c["document"] for c in chunks], prompt="", batch_size=16,
                                    normalize_embeddings=True, convert_to_numpy=True,
                                    show_progress_bar=True).astype("float32")
    check_vectors(vectors, len(chunks))

    info = {
        "model": MODEL, "revision": sha, "device": device, "dtype": str(dtype),
        "dimension": int(vectors.shape[1]), "max_seq_length": model.max_seq_length,
        "prompts": model.prompts, "normalized": True,
        "tokens": {"max": max(lengths), "median": sorted(lengths)[len(lengths) // 2]},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__,
                     "sentence_transformers": sentence_transformers.__version__},
    }
    return vectors, info


def save(out, chunks, vectors, info):
    import numpy as np
    with open(os.path.join(out, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    np.save(os.path.join(out, "embeddings.npy"), vectors)
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out}: chunks.jsonl, embeddings.npy, manifest.json")


def load_saved(folder, chunks, graph_path, revision):
    """Reuse saved chunks and embeddings, after checking that the saved chunks equal those built now."""
    import numpy as np
    with open(os.path.join(folder, "manifest.json"), encoding="utf-8") as f:
        info = json.load(f)
    with open(os.path.join(folder, "chunks.jsonl"), encoding="utf-8") as f:
        saved = [json.loads(line) for line in f]
    vectors = np.load(os.path.join(folder, "embeddings.npy"))

    problems = []
    if [{k: c[k] for k in CHUNK_FIELDS} for c in saved] != [
            {k: c[k] for k in CHUNK_FIELDS} for c in chunks]:
        problems.append("the saved chunks differ from the chunks built now")
    if problems:
        sys.exit("The saved files cannot be reused:\n  " + "\n  ".join(problems))
    check_vectors(vectors, len(chunks))
    print(f"\nReusing {folder}: model revision {info['revision']}, "
          f"computed {info.get('created_utc')} from commit {info.get('git_commit')}")
    return vectors, info


def preflight(reset):
    """Check the database before the slow part, not after it."""
    from neo4j import GraphDatabase

    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        sys.exit("Set the environment variable NEO4J_PASSWORD first.")
    with GraphDatabase.driver(URI, auth=("neo4j", password)) as driver:
        driver.verify_connectivity()
        with driver.session() as s:
            if s.run("MATCH (n) RETURN count(n) AS c").single()["c"] == 0:
                sys.exit("The database is empty: load the graph first.")
            if s.run("MATCH (n) WHERE n:Chunk RETURN count(n) AS c").single()["c"] and not reset:
                sys.exit("Chunks are already stored. Use --reset to store them again.")


def store(chunks, vectors, reset):
    import numpy as np
    from neo4j import GraphDatabase

    password = os.environ["NEO4J_PASSWORD"]
    rows = [{"id": c["id"], "title": c["title"], "text": c["text"], "embedding": v.tolist()}
            for c, v in zip(chunks, vectors)]

    with GraphDatabase.driver(URI, auth=("neo4j", password)) as driver:
        with driver.session() as s:
            def count(query, **params):
                return s.run(query, **params).single()["c"]

            if reset:
                for r in list(s.run("SHOW INDEXES YIELD name, labelsOrTypes "
                                    "WHERE 'Chunk' IN labelsOrTypes RETURN name")):
                    s.run(f"DROP INDEX `{r['name']}`").consume()
                s.run("MATCH (n) WHERE n:Chunk REMOVE n:Chunk, n.chunk_title, n.chunk_text, "
                      "n.embedding").consume()
            graph_before = (count("MATCH (n) RETURN count(n) AS c"),
                            count("MATCH ()-[r]->() RETURN count(r) AS c"))

            written = s.execute_write(lambda tx: tx.run(
                "UNWIND $rows AS r MATCH (n:Node {id: r.id}) "
                "SET n:Chunk, n.chunk_title = r.title, n.chunk_text = r.text, "
                "n.embedding = r.embedding RETURN count(n) AS c", rows=rows).single()["c"])
            if written != len(rows):
                sys.exit(f"{written} chunks written out of {len(rows)}")

            s.run(f"CREATE FULLTEXT INDEX {FULLTEXT_INDEX} IF NOT EXISTS FOR (n:Chunk) "
                  "ON EACH [n.chunk_title, n.chunk_text] "
                  "OPTIONS {indexConfig: {`fulltext.analyzer`: '" + FULLTEXT_ANALYZER + "'}}"
                  ).consume()
            s.run("CALL db.awaitIndexes(300)").consume()
            fulltext_state = s.run("SHOW INDEXES YIELD name, state WHERE name = $n "
                                   "RETURN state", n=FULLTEXT_INDEX).single()["state"]
            analyzer = s.run("SHOW FULLTEXT INDEXES YIELD name, options WHERE name = $n "
                             "RETURN options.indexConfig.`fulltext.analyzer` AS a",
                             n=FULLTEXT_INDEX).single()["a"]

            # The vectors read back from the database must be the ones computed.
            stored = {r["id"]: r["e"] for r in s.run(
                "MATCH (n:Chunk) RETURN n.id AS id, n.embedding AS e")}
            back = np.array([stored[c["id"]] for c in chunks], dtype="float64")
            drift = float(np.abs(back - vectors.astype("float64")).max())

            # Exact search: each chunk, searched with its own vector against all chunks,
            # must come back first. This is the search the retrievers will use.
            not_first = count(
                "UNWIND $rows AS r CALL (r) { MATCH (m:Chunk) "
                "WITH m, vector.similarity.cosine(r.embedding, m.embedding) AS s "
                "ORDER BY s DESC LIMIT 1 RETURN m.id AS top } "
                "WITH r, top WHERE top <> r.id RETURN count(*) AS c", rows=rows)

            checks = {
                "chunks": (count("MATCH (n:Chunk) RETURN count(n) AS c"), len(rows)),
                "chunks on non-clause nodes": (count(
                    "MATCH (n:Chunk) WHERE NOT n:Clause RETURN count(n) AS c"), 0),
                "graph nodes": (count("MATCH (n) RETURN count(n) AS c"), graph_before[0]),
                "graph edges": (count("MATCH ()-[r]->() RETURN count(r) AS c"),
                                graph_before[1]),
                "full-text index online": (fulltext_state, "ONLINE"),
                "full-text analyzer": (analyzer, FULLTEXT_ANALYZER),
                "vector indexes": (count("SHOW VECTOR INDEXES YIELD name RETURN count(*) AS c"),
                                   0),
                "stored vectors differ (max abs)": ("ok" if drift < 1e-6 else f"{drift:.2e}",
                                                    "ok"),
                "chunks not first for their own vector": (not_first, 0),
            }
            sample = [r["id"] for r in s.run(
                f"CALL db.index.fulltext.queryNodes('{FULLTEXT_INDEX}', 'lawfulness') "
                "YIELD node RETURN node.id AS id LIMIT 3")]

    print("\nStore checks                               found  expected")
    ok = True
    for name, (got, want) in checks.items():
        ok &= got == want
        print(f"  {name:<40}{str(got):>7}{str(want):>10}{'' if got == want else '   <-- differs'}")
    print(f"\nFull-text search for 'lawfulness', first three: {sample}")
    if not ok:
        sys.exit("\nThe database does not match the chunks.")
    print(f"\nStored and checked: {len(rows)} chunks, exact vector search, full-text index.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--graph", required=True)
    parser.add_argument("--out", help="folder where computed chunks and embeddings are saved")
    parser.add_argument("--from", dest="saved", help="folder of a previous run to reuse")
    parser.add_argument("--revision", help="commit hash of the embedding model; latest if omitted")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reset", action="store_true", help="store chunks again in the database")
    parser.add_argument("--dry-run", action="store_true",
                        help="build and check the chunks only: no model, no database")
    args = parser.parse_args()
    if not args.dry_run and bool(args.out) == bool(args.saved):
        parser.error("give exactly one of --out (compute) and --from (reuse)")

    with open(args.graph, encoding="utf-8") as f:
        graph = json.load(f)
    chunks, closing = build_chunks(graph["nodes"], graph["edges"])

    counts = Counter(c["kind"] for c in chunks)
    print("Chunks by kind")
    for kind in EXPECTED:
        print(f"  {kind:<12}{counts[kind]:>5}")
    print(f"  {'total':<12}{len(chunks):>5}")
    print(f"Paragraphs and definitions with closing words: {', '.join(closing)}")
    if args.dry_run:
        for example in ("article6-1-f", "article21-1", "article4-16-a", "article53-1-2"):
            chunk = next(c for c in chunks if c["id"] == example)
            print(f"\n--- {example}\n{chunk['document']}")
        print("\nDry run: chunks built and checked; no model, no database, nothing written.")
        return

    preflight(args.reset)
    if args.saved:
        vectors, _ = load_saved(args.saved, chunks, args.graph, args.revision)
    else:
        if os.path.exists(os.path.join(args.out, "manifest.json")):
            sys.exit(f"{args.out} already holds a run. Reuse it with --from, "
                     "or choose another folder.")
        os.makedirs(args.out, exist_ok=True)
        vectors, info = embed(chunks, args.revision, args.device)
        info.update({
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
                timespec="seconds"),
            "git_commit": git_commit(), "graph_sha256": sha256(args.graph),
            "chunks": dict(counts), "closing": closing,
            "order": "embeddings.npy rows follow chunks.jsonl lines",
        })
        save(args.out, chunks, vectors, info)

    store(chunks, vectors, args.reset)


if __name__ == "__main__":
    main()