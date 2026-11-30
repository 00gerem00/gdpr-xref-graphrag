"""Variants of the retrieval on the reranker ranking, computed offline.

Reads the reranker ranking saved by retrievers_rerank.py (outputs/retrieval_rr, first
50 chunks per question), recomputes the neighbourhood of the seeds from the graph file
(retrievers.reference_rows, the computation checked against Cypher by --check), the
similarity of each candidate to the question from the chunk embeddings and the query
embedding (EmbeddingGemma, as in retrievers.py), and selects the chunks of each variant
with retrievers.expand, the expansion of G.

Before measuring anything, the script recomputes G-rr at k = 5, 10 and 20 and compares
each selection with the one saved in retrieval_rr; a difference is reported, not
treated as an error.

Variants:
  - V-rr@n: the first n chunks of the reranker ranking.
  - G-rr@k, per reference p: as in retrievers_rerank.py (k/2 seeds, k/2 places of expansion, fill), with
    p candidates per reference (1 is the configuration of record).
  - app k+m, seeds s, p: the first k chunks of the reranker ranking kept whole, then up to
    m chunks of the expansion of the first s of them, excluding chunks already taken.
    The expansion never takes a place from the reranker.

Measures, per variant: chunks in the context, recall (partial-match rule), strict recall (a unit counts
only when every chunk under it is in the context), questions whose context holds every
gold unit, links covered (partial-match rule), gold chunks among the chunks added by the expansion, and
recall per question against V-rr with a context of the same size.

The variants include the 72 combinations of places, seeds and candidates per citation
at 15 chunks (GRID) and the rule of G-rr15 after bases of 5 to 25 chunks (SIZES).

Usage, from the project root (no GPU, no Neo4j; HF_TOKEN for the query embeddings):
    python experiments/rr_variants.py --retrieval outputs/retrieval_rr
        --chunks outputs/chunks_v1 --questions questions/questions.yaml
        --graph dataset/processed/gdpr_graph.json --rerank-scores outputs/rerank_scores_v1
        --out outputs/rr_variants.md
"""

import argparse
import json
import math
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_retrieval as er  # noqa: E402
import retrievers as R  # noqa: E402

G_RR = {"kind": "G", "ranking": "rerank", "share": 0.5, "per_reference": 1,
        "chapters": True, "directions": ("out", "in")}           # retrievers_rerank.py
V_SIZES = tuple(range(8, 31)) + (25, 30)
G_VARIANTS = [(k, p) for k in (10, 20) for p in (1, 2, None)]
RR_APPENDED = [(10, 5, 5, 1), (10, 5, 5, 2), (10, 5, 5, 3), (10, 5, 5, None),
               (10, 5, 10, 1), (10, 5, 10, 2), (10, 5, 10, 3), (10, 5, 10, None),
               (15, 5, 15, 1), (20, 10, 20, 1),
               (10, 10, 10, None), (15, 5, 15, None), (20, 10, 20, None)]
GRID = [(15 - m, m, s, p) for m in (3, 4, 5, 6, 7) for s in (3, 5, 7, 10)
        if s <= 15 - m for p in (1, 2, 3, None)]
SIZES = ([(n - 5, 5, 5, 1) for n in range(10, 31)] +
         [(n - n // 3, n // 3, 5, 1) for n in range(9, 22, 3)])
APPENDED = [(10, 5, 5, 1), (10, 5, 5, 2), (10, 5, 10, 1), (10, 5, 10, 2),
            (10, 10, 10, 1), (10, 10, 10, 2),
            (15, 5, 15, 1), (15, 5, 15, 2),
            (20, 5, 20, 1), (20, 5, 20, 2), (20, 10, 20, 1), (20, 10, 20, 2)]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def read_chunks(chunks_dir):
    """Chunk embeddings saved by build_chunks.py: embeddings.npy rows follow chunks.jsonl lines."""
    import numpy as np
    with open(os.path.join(chunks_dir, "chunks.jsonl"), encoding="utf-8") as f:
        ids = [json.loads(line)["id"] for line in f if line.strip()]
    vectors = np.load(os.path.join(chunks_dir, "embeddings.npy"))
    if vectors.shape != (len(ids), 768) or len(set(ids)) != len(ids):
        sys.exit(f"embeddings.npy has shape {vectors.shape} for {len(ids)} chunks.")
    return {i: v.astype("float64").tolist() for i, v in zip(ids, vectors)}


def query_vectors(records, revision):
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set the environment variable HF_TOKEN first.")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(R.MODEL, revision=revision, token=token, device="cpu")
    if model.prompts.get("query") != R.QUERY_PROMPT:
        sys.exit(f"The model's query prompt is {model.prompts.get('query')!r}.")
    return {r["id"]: model.encode_query(r["question"], normalize_embeddings=True,
                                        convert_to_numpy=True).astype("float32").tolist()
            for r in records}


SIMS = {}


def rows_for(index, seeds, q, emb, scores=None):
    """Rows of the seeds' references; a candidate's score is its similarity to the question
    or, given the reranker scores of the question, its reranker score."""
    rows = []
    for s in dict.fromkeys(seeds):
        for seed, d, citing, rtype, text, reached, leaf in index.get(s, ()):
            key = (id(scores), leaf) if scores is not None else (id(q), leaf)
            if key not in SIMS:
                SIMS[key] = scores[leaf] if scores is not None else cosine(emb[leaf], q)
            rows.append({"seed": seed, "dir": d, "citing": citing, "rtype": rtype,
                         "text": text, "reached": reached, "leaf": leaf, "sim": SIMS[key]})
    return rows


def appended(ranking, k, m, s, p, index, q, emb, scores=None, fill=False):
    """First k of the ranking, then up to m expansion chunks of its first s, no place lost;
    with fill, places left empty are filled with the next chunks of the ranking."""
    base = ranking[:k]
    seeds = ranking[:s]
    config = dict(G_RR, per_reference=p)
    exp, _ = R.expand(rows_for(index, seeds, q, emb, scores), seeds, config, 10 ** 6)
    taken = set(base)
    added = [e["chunk"] for e in exp if e["chunk"] not in taken][:m]
    ctx = base + added
    if fill:
        for c in ranking[k:]:
            if len(ctx) == k + m:
                break
            if c not in ctx:
                ctx.append(c)
    return ctx, set(added)


def measure(question, ctx, added):
    units, links = question["units"], question["links"]
    found = {u for u, ch in units.items() if ch & ctx}
    strict = {u for u, ch in units.items() if ch <= ctx}
    allg = set().union(*units.values())
    covered = sum(all(u in found for end in l["ends"] for u in end["units"]) for l in links)
    return {"found": found, "size": len(ctx), "recall": len(found) / len(units),
            "strict": len(strict) / len(units), "complete": len(found) == len(units),
            "complete_strict": len(strict) == len(units),
            "links": covered, "n_links": len(links),
            "added": len(added), "added_gold": len(added & allg)}


FINAL = {"V-rr15": {"kind": "V", "ranking": "rerank", "k": 15},
         "G-rr15": {"kind": "G", "ranking": "rerank", "first": 10, "added": 5, "seeds": 5,
                    "per_reference": 1, "candidates": "reranker score", "chapters": True,
                    "directions": ["out", "in"], "fill": "reranker ranking"}}


def write_final(a, manifest, records, index, qv, emb, rr_scores):
    """The two configurations chosen, at 15 chunks, in the format generate.py reads."""
    import datetime
    os.makedirs(a.write_retrieval, exist_ok=True)
    fills = 0
    with open(os.path.join(a.write_retrieval, "retrieval.jsonl"), "w", encoding="utf-8") as out:
        for rec in records:
            ranking = rec["rankings"]["rerank"]
            v = [{"chunk": c, "origin": "ranking", "rank": i + 1} for i, c in enumerate(ranking[:15])]
            ctx, added = appended(ranking, 10, 5, 5, 1, index, qv[rec["id"]], emb, rr_scores[rec["id"]])
            g = [{"chunk": c, "origin": "expansion" if c in added else "ranking",
                  "rank": ranking.index(c) + 1 if c in ranking else None} for c in ctx]
            for i, c in enumerate(ranking[10:], start=11):          # fill, if fewer than 5 added
                if len(g) == 15:
                    break
                if c not in ctx:
                    g.append({"chunk": c, "origin": "fill", "rank": i})
                    ctx.append(c)
                    fills += 1
            if len(v) != 15 or len(g) != 15 or len({c["chunk"] for c in g}) != 15:
                sys.exit(f"{rec['id']}: the final contexts are not 15 distinct chunks.")
            out.write(json.dumps({"id": rec["id"], "question": rec["question"],
                                  "results": {"V-rr15": {"15": {"chunks": v}},
                                              "G-rr15": {"15": {"chunks": g}}}},
                                 ensure_ascii=False) + "\n")
    with open(os.path.join(a.write_retrieval, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
                       timespec="seconds"),
                   "git_commit": R.git_commit(), "questions_sha256": manifest["questions_sha256"],
                   "chunks_dir": manifest["chunks_dir"], "source_retrieval": a.retrieval,
                   "rerank_scores": a.rerank_scores, "depths": [15], "configs": FINAL},
                  f, indent=2, ensure_ascii=False)
    print(f"Final retrieval written to {a.write_retrieval}: V-rr15 and G-rr15, 15 chunks each; "
          f"places of G-rr15 filled from the ranking because the expansion gave fewer than 5: {fills}.")


def pilot(a):
    """Final retrieval for questions with reranker scores only (no retrieval_rr, no gold)."""
    if not (a.rerank_scores and a.write_retrieval):
        sys.exit("--pilot needs --rerank-scores and --write-retrieval.")
    if os.path.exists(os.path.join(a.write_retrieval, "manifest.json")):
        sys.exit(f"{a.write_retrieval} already holds a run; choose another folder.")
    import yaml
    with open(a.questions, encoding="utf-8") as f:
        questions = [{"id": q["id"], "question": q["question"].strip()} for q in yaml.safe_load(f)]
    with open(os.path.join(a.rerank_scores, "manifest.json"), encoding="utf-8") as f:
        sm = json.load(f)
    with open(os.path.join(a.rerank_scores, "scores.jsonl"), encoding="utf-8") as f:
        rr_scores = {r["id"]: r["scores"] for r in map(json.loads, f)}
    with open(os.path.join(a.chunks, "chunks.jsonl"), encoding="utf-8") as f:
        chunk_ids = sorted(json.loads(line)["id"] for line in f if line.strip())
    if {q["id"] for q in questions} != set(rr_scores) or any(
            set(v) != set(chunk_ids) for v in rr_scores.values()):
        sys.exit("The reranker scores do not cover every question and every chunk.")
    index = defaultdict(list)
    for row in R.reference_rows(a.graph, chunk_ids):
        index[row[0]].append(row)
    records = [{"id": q["id"], "question": q["question"],
                "rankings": {"rerank": R.ordered(rr_scores[q["id"]])[:R.KEEP_RANKING]}}
               for q in questions]
    manifest = {"questions_sha256": sm["questions_sha256"], "chunks_dir": a.chunks}
    write_final(a, manifest, records, index, {q["id"]: None for q in questions}, None, rr_scores)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--retrieval")
    p.add_argument("--chunks", required=True)
    p.add_argument("--questions", required=True)
    p.add_argument("--graph", required=True)
    p.add_argument("--rerank-scores", help="folder of rerank_scores.py: candidates also chosen "
                   "by the reranker score")
    p.add_argument("--write-retrieval", help="with --rerank-scores: folder for the final retrieval "
                   "(V-rr15 and G-rr15), in the format of retrievers.py, for generate.py")
    p.add_argument("--pilot", action="store_true",
                   help="questions never retrieved (pilot): build the final retrieval from the "
                        "reranker scores alone; needs --rerank-scores and --write-retrieval; "
                        "no check and no measures (--retrieval and --out are not read)")
    p.add_argument("--out")
    a = p.parse_args()
    if a.pilot:
        return pilot(a)
    if not (a.retrieval and a.out):
        sys.exit("--retrieval and --out are required unless --pilot is given.")
    if a.write_retrieval and not a.rerank_scores:
        sys.exit("--write-retrieval needs --rerank-scores.")
    if a.write_retrieval and os.path.exists(os.path.join(a.write_retrieval, "manifest.json")):
        sys.exit(f"{a.write_retrieval} already holds a run; choose another folder.")
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; choose another file.")
    with open(os.path.join(a.retrieval, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    with open(os.path.join(a.retrieval, "retrieval.jsonl"), encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    emb = read_chunks(a.chunks)
    chunk_ids = sorted(emb)
    questions = er.read_questions(a.questions, er.Structure(a.graph, chunk_ids))
    index = defaultdict(list)
    for row in R.reference_rows(a.graph, chunk_ids):
        index[row[0]].append(row)
    qv = query_vectors(records, manifest["revision"])
    rr_scores = None
    if a.rerank_scores:
        with open(os.path.join(a.rerank_scores, "manifest.json"), encoding="utf-8") as f:
            sm = json.load(f)
        with open(os.path.join(a.rerank_scores, "scores.jsonl"), encoding="utf-8") as f:
            rr_scores = {r["id"]: r["scores"] for r in map(json.loads, f)}
        if set(rr_scores) != {r["id"] for r in records} or any(
                set(v) != set(chunk_ids) for v in rr_scores.values()):
            sys.exit("The reranker scores do not cover every question and every chunk.")
        print(f"Reranker scores: first 50 in a different order than retrieval_rr for "
              f"{len(sm['check_against_retrieval_rr']['questions_order_differs'])} questions.")

    # 1. the offline computation must reproduce G-rr of record
    mismatches = []
    for rec in records:
        ranking = rec["rankings"]["rerank"]
        rows = rows_for(index, ranking[:max(R.seeds_for(0.5, k) for k in R.DEPTHS)],
                        qv[rec["id"]], emb)
        for k in R.DEPTHS:
            got, _ = R.select(G_RR, k, {"rerank": ranking}, rows)
            saved = [c["chunk"] for c in rec["results"]["G-rr"][str(k)]["chunks"]]
            if [c["chunk"] for c in got] != saved:
                mismatches.append((rec["id"], k))
    if mismatches:
        print(f"Note: G-rr recomputed offline differs from retrieval_rr in {len(mismatches)} "
              f"selections, e.g. {mismatches[:5]}.")
    else:
        print(f"G-rr recomputed offline equals retrieval_rr for {len(records)} "
              f"questions at k = {', '.join(map(str, R.DEPTHS))}.")

    # 2. the variants
    results = defaultdict(dict)       # name -> question -> measures
    for rec in records:
        q, ranking, question = qv[rec["id"]], rec["rankings"]["rerank"], questions[rec["id"]]
        for n in V_SIZES:
            results[f"V-rr@{n}"][rec["id"]] = measure(question, set(ranking[:n]), set())
        for k, per in G_VARIANTS:
            config = dict(G_RR, per_reference=per)
            rows = rows_for(index, ranking[:R.seeds_for(0.5, k)], q, emb)
            got, _ = R.select(config, k, {"rerank": ranking}, rows)
            added = {c["chunk"] for c in got if c["origin"] == "expansion"}
            name = f"G-rr@{k}, per reference {per or 'all'}"
            results[name][rec["id"]] = measure(question, {c["chunk"] for c in got}, added)
        for k, m, s, per in APPENDED:
            ctx, added = appended(ranking, k, m, s, per, index, q, emb, fill=True)
            name = f"app {k}+{m}, seeds {s}, per reference {per or 'all'}"
            results[name][rec["id"]] = measure(question, set(ctx), added)
        if rr_scores:
            sc = rr_scores[rec["id"]]
            for k in (10, 20):
                rows = rows_for(index, ranking[:R.seeds_for(0.5, k)], q, emb, sc)
                got, _ = R.select(G_RR, k, {"rerank": ranking}, rows)
                added = {c["chunk"] for c in got if c["origin"] == "expansion"}
                results[f"G-rr@{k}, candidates by reranker"][rec["id"]] = measure(
                    question, {c["chunk"] for c in got}, added)
            for k, m, s_, per in dict.fromkeys(RR_APPENDED + GRID + SIZES):
                ctx, added = appended(ranking, k, m, s_, per, index, q, emb, sc, fill=True)
                results[f"app {k}+{m}, seeds {s_}, per reference {per or 'all'}, "
                        f"candidates by reranker"][rec["id"]] = measure(question, set(ctx), added)

    ids = sorted(questions)
    lines = ["# Retrieval variants on the reranker ranking\n",
             f"{len(ids)} questions; G-rr recomputed offline "
             + ("equals the run of record. " if not mismatches else
                f"differs from the run of record in {len(mismatches)} selections. ")
             + "Recall and links under the partial-match rule; strict recall counts a unit only when every chunk "
             "under it is in the context. Complete: questions whose context holds every gold "
             "unit (partial-match rule); strict: every chunk of every gold unit. Against V-rr: recall per question against V-rr with "
             "the same number of chunks (better, equal, worse; mean difference in points).\n",
             "| Variant | Chunks | Recall | Strict | Complete | Complete, strict | Links covered | "
             "Added: gold / all | Against V-rr, same size |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, per_q in results.items():
        ms = [per_q[i] for i in ids]
        size = statistics.mean(m["size"] for m in ms)
        vname = f"V-rr@{min(V_SIZES, key=lambda n: abs(n - size))}"
        versus = ""
        if not name.startswith("V-rr"):
            d = [per_q[i]["recall"] - results[vname][i]["recall"] for i in ids]
            versus = (f"{sum(x > 0 for x in d)} / {sum(x == 0 for x in d)} / "
                      f"{sum(x < 0 for x in d)}, {100 * statistics.mean(d):+.1f}")
        added = sum(m["added"] for m in ms)
        lines.append(
            f"| {name} | {size:.0f} | {100 * statistics.mean(m['recall'] for m in ms):.1f} | "
            f"{100 * statistics.mean(m['strict'] for m in ms):.1f} | "
            f"{sum(m['complete'] for m in ms)} | {sum(m['complete_strict'] for m in ms)} | "
            f"{100 * sum(m['links'] for m in ms) / sum(m['n_links'] for m in ms):.1f} | "
            f"{sum(m['added_gold'] for m in ms)} / {added} | {versus} |")
    adopted = "app 10+5, seeds 5, per reference 1, candidates by reranker"
    best = "app 8+7, seeds 7, per reference 1, candidates by reranker"
    d = [results[best][i]["recall"] - results[adopted][i]["recall"] for i in ids]
    lines.append(f"\n{best} against {adopted}: higher {sum(x > 0 for x in d)}, "
                 f"equal {sum(x == 0 for x in d)}, lower {sum(x < 0 for x in d)}, "
                 f"mean difference {100 * statistics.mean(d):+.1f} points, "
                 f"exact permutation p {er.permutation_test(d):.6f}")
    names = ["app 10+5, seeds 5, per reference 1, candidates by reranker",
             "app 10+5, seeds 5, per reference 2, candidates by reranker",
             "app 8+7, seeds 5, per reference 1, candidates by reranker",
             "app 8+7, seeds 5, per reference 2, candidates by reranker"]
    lines.append("\nGold units retrieved per question, where the four variants differ: "
                 + "; ".join(names))
    for i in ids:
        r = [results[n][i]["recall"] for n in names]
        if len(set(r)) > 1:
            n_units = len(questions[i]["units"])
            lines.append(f"{i}: " + " / ".join(f"{round(x * n_units)} of {n_units}" for x in r))
    if rr_scores:
        lines.append("\nContext size: the rule of the adopted configuration (5 places, 5 seeds, "
                     "one candidate per citation chosen by the reranker score, places left "
                     "empty filled from the ranking) after "
                     "the first b chunks of the ranking, against V-rr with b + 5 chunks. Gold "
                     "units under the partial-match rule, counted over the questions.\n")
        lines.append("| Chunks | Base b | Recall V | Recall G | Better / equal / worse | "
                     "Gained | Lost | Net | Contexts with fewer chunks |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for n in range(10, 31):
            g = results[f"app {n - 5}+5, seeds 5, per reference 1, candidates by reranker"]
            v = results[f"V-rr@{n}"]
            gained = sum(len(g[i]["found"] - v[i]["found"]) for i in ids)
            lost = sum(len(v[i]["found"] - g[i]["found"]) for i in ids)
            d = [g[i]["recall"] - v[i]["recall"] for i in ids]
            short = sum(g[i]["size"] < n for i in ids)
            lines.append(
                f"| {n} | {n - 5} | {100 * statistics.mean(v[i]['recall'] for i in ids):.1f} | "
                f"{100 * statistics.mean(g[i]['recall'] for i in ids):.1f} | "
                f"{sum(x > 0 for x in d)} / {sum(x == 0 for x in d)} / {sum(x < 0 for x in d)} | "
                f"{gained} | {lost} | {gained - lost} | {short} |")
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[2:]))
    if a.write_retrieval:
        write_final(a, manifest, records, index, qv, emb, rr_scores)
    print(f"\nWritten to {a.out}")


if __name__ == "__main__":
    main()
