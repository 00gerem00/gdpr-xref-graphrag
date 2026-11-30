"""Gold units gained and lost between G-rr15 and three variants (post hoc, descriptive).

The variants change the seeds (7 instead of 5), the places of the expansion (7 instead of
5, with a base of 8 chunks) or both; the last is the variant with the highest recall
among the 72 of rr_variants.py. Candidates chosen by the reranker score, one per
citation, no fill.

Usage, from the project root (no GPU, no Neo4j):
    python experiments/variant_gains.py --retrieval outputs/retrieval_rr
        --rerank-scores outputs/rerank_scores_v1 --chunks outputs/chunks_v1
        --questions questions/questions.yaml --graph dataset/processed/gdpr_graph.json
        --out outputs/variant_gains.md
"""

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_retrieval as er  # noqa: E402
import retrievers as R  # noqa: E402
import rr_variants as RV  # noqa: E402

# name: (first k of the ranking, places of the expansion, seeds, candidates per citation)
VARIANTS = {"adopted, 10+5, seeds 5": (10, 5, 5, 1),
            "more seeds, 10+5, seeds 7": (10, 5, 7, 1),
            "more places, 8+7, seeds 5": (8, 7, 5, 1),
            "both, 8+7, seeds 7": (8, 7, 7, 1)}
ADOPTED = "adopted, 10+5, seeds 5"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--retrieval", "--rerank-scores", "--chunks", "--questions", "--graph", "--out"):
        p.add_argument(name, required=True)
    a = p.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; choose another file.")

    with open(os.path.join(a.retrieval, "retrieval.jsonl"), encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(a.rerank_scores, "scores.jsonl"), encoding="utf-8") as f:
        scores = {r["id"]: r["scores"] for r in map(json.loads, f)}
    with open(os.path.join(a.chunks, "chunks.jsonl"), encoding="utf-8") as f:
        chunk_ids = sorted(json.loads(line)["id"] for line in f if line.strip())
    questions = er.read_questions(a.questions, er.Structure(a.graph, chunk_ids))
    if {r["id"] for r in records} != set(questions) or set(scores) != set(questions):
        sys.exit("Retrieval, reranker scores and questions do not cover the same questions.")
    index = defaultdict(list)
    for row in R.reference_rows(a.graph, chunk_ids):
        index[row[0]].append(row)

    # variant -> question -> unit -> "base" / "expansion" (units retrieved, partial-match rule)
    held = {}
    for name, (k, m, s, per) in VARIANTS.items():
        held[name] = {}
        for rec in records:
            ranking = rec["rankings"]["rerank"]
            ctx, added = RV.appended(ranking, k, m, s, per, index, None, None, scores[rec["id"]])
            base = set(ranking[:k])
            units = {}
            for u, chunks in questions[rec["id"]]["units"].items():
                if chunks & base:
                    units[u] = "base"
                elif chunks & added:
                    units[u] = "expansion"
            held[name][rec["id"]] = units

    recall = {name: 100 * sum(len(held[name][q]) / len(questions[q]["units"]) for q in questions)
              / len(questions) for name in VARIANTS}

    rank_of = {rec["id"]: rec["rankings"]["rerank"] for rec in records}

    def best_position(q, u):
        pos = [rank_of[q].index(c) + 1 for c in questions[q]["units"][u] if c in rank_of[q]]
        return str(min(pos)) if pos else "beyond 50"

    lines = ["# Gold units gained and lost between G-rr15 and three variants\n",
             "Post hoc and descriptive, decided after the results on these questions. Candidates chosen "
             "by the reranker score, one per citation, no fill. Gold units matched by the partial-match "
             "rule. Origin changed: the unit is in both contexts, through the base in one and through "
             "the expansion in the other.\n",
             "## Totals\n",
             "| Variant | Recall | Gold units retrieved | Through the base | Through the expansion | "
             "Gained against adopted | Lost against adopted | Origin changed |",
             "|---|---|---|---|---|---|---|---|"]
    details = []
    for name in VARIANTS:
        h = held[name]
        n = sum(len(v) for v in h.values())
        via_base = sum(o == "base" for v in h.values() for o in v.values())
        via_exp = sum(o == "expansion" for v in h.values() for o in v.values())
        gained = [(q, u) for q in sorted(questions) for u in h[q] if u not in held[ADOPTED][q]]
        lost = [(q, u) for q in sorted(questions) for u in held[ADOPTED][q] if u not in h[q]]
        moved = [(q, u) for q in sorted(questions) for u in h[q]
                 if u in held[ADOPTED][q] and h[q][u] != held[ADOPTED][q][u]]
        lines.append(f"| {name} | {recall[name]:.1f} | {n} | {via_base} | {via_exp} | {len(gained)} | {len(lost)} | "
                     f"{len(moved)} |")
        if name != ADOPTED:
            for q, u in gained:
                details.append(f"| {name} | {q} | {u} | gained | {best_position(q, u)} | "
                               f"- | {h[q][u]} |")
            for q, u in lost:
                details.append(f"| {name} | {q} | {u} | lost | {best_position(q, u)} | "
                               f"{held[ADOPTED][q][u]} | - |")
            for q, u in moved:
                details.append(f"| {name} | {q} | {u} | origin changed | {best_position(q, u)} | "
                               f"{held[ADOPTED][q][u]} | {h[q][u]} |")
    lines += ["\n## Units gained, lost or with a changed origin, against the adopted variant\n",
              "| Variant | Question | Unit | Change | Best position in the ranking | "
              "Origin in adopted | Origin in variant |",
              "|---|---|---|---|---|---|---|"] + details
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten to {a.out}")


if __name__ == "__main__":
    main()