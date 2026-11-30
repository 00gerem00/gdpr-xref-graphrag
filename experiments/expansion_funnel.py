"""Where the expansion of G-rr15 stops, for each gold unit outside the first 10 chunks.

The first 10 chunks are common to V-rr15 and G-rr15; the systems differ only in the last
5 places. For each gold unit outside the first 10, the script follows the stages of the
expansion of G-rr15 and records the last stage the unit reaches:

  4. admitted:   in the context, as one of the 5 chunks added by the expansion;
  3. chosen:     the candidate of a citation of a seed, not among the first 5 admitted;
  2. reachable:  under a reference of a seed, but another chunk of the same citation
                 scored higher;
  1. not reachable from the seeds. Split by the links of the chain that end at the unit:
       1a. no seed under the other end of any such link, though a reference leads from
           a chunk under that end to the unit;
       1b. a seed under the other end, but not a chunk whose reference reaches the unit;
       1c. no reference leads from the other end of any such link to the unit
           (implicit links, or a reference that does not lead to it in one step).

Under the partial-match rule a unit reaches a stage when any of its chunks does; under
the full-match rule, when every chunk not among the first 10 does. A gold chunk filled from the ranking is listed
apart.

Before anything is measured, the expansion is recomputed with rr_variants.appended, the
function that wrote retrieval_final, and the script reports the questions, if any, for
which it does not give the expansion chunks recorded there, in the same order.

Usage, from the project root (no GPU, no Neo4j, no HF_TOKEN):
    python experiments/expansion_funnel.py --retrieval outputs/retrieval_final
        --rerank-scores outputs/rerank_scores_v1 --chunks outputs/chunks_v1
        --questions questions/questions.yaml
        --graph dataset/processed/gdpr_graph.json --out outputs/expansion_funnel.md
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

FIRST, ADDED, SEEDS = 10, 5, 5
STAGES = ("admitted, along the chain", "admitted, through another reference",
          "chosen, not admitted", "reachable, not chosen",
          "1a. no seed under the other end", "1b. seed under the other end, not citing",
          "1c. no reference from the other end", "filled from the ranking")


def table(title, header, rows):
    out = [f"### {title}\n", "| " + " | ".join(header) + " |",
           "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--retrieval", required=True, help="outputs/retrieval_final")
    p.add_argument("--rerank-scores", required=True, help="folder of rerank_scores.py")
    p.add_argument("--chunks", required=True)
    p.add_argument("--questions", required=True)
    p.add_argument("--graph", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; choose another file.")

    with open(os.path.join(a.chunks, "chunks.jsonl"), encoding="utf-8") as f:
        chunk_ids = sorted(json.loads(line)["id"] for line in f if line.strip())
    with open(os.path.join(a.rerank_scores, "scores.jsonl"), encoding="utf-8") as f:
        scores = {r["id"]: r["scores"] for r in map(json.loads, f)}
    with open(os.path.join(a.retrieval, "retrieval.jsonl"), encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if set(scores) != {r["id"] for r in records} or any(
            set(v) != set(chunk_ids) for v in scores.values()):
        sys.exit("The reranker scores do not cover every question and every chunk.")
    gold = er.read_questions(a.questions, er.Structure(a.graph, chunk_ids))
    if set(gold) != {r["id"] for r in records}:
        sys.exit("The questions of retrieval_final and of the questions file differ.")
    index = defaultdict(list)
    for row in R.reference_rows(a.graph, chunk_ids):
        index[row[0]].append(row)
    leaves_of = {s: {row[6] for row in rows} for s, rows in index.items()}

    # 1. the expansion recomputed must be the one recorded
    stage_of, info, differs = {}, {}, []
    for rec in records:
        q, chunks = rec["id"], rec["results"]["G-rr15"]["15"]["chunks"]
        first = [c["chunk"] for c in chunks[:FIRST]]
        if [c["origin"] for c in chunks[:FIRST]] != ["ranking"] * FIRST or \
                [c["rank"] for c in chunks[:FIRST]] != list(range(1, FIRST + 1)):
            sys.exit(f"{q}: the first {FIRST} chunks of G-rr15 are not ranks 1 to {FIRST}.")
        recorded = [c["chunk"] for c in chunks if c["origin"] == "expansion"]
        filled = {c["chunk"] for c in chunks if c["origin"] == "fill"}
        ctx, added = RV.appended(first, FIRST, ADDED, SEEDS, 1, index, None, None, scores[q])
        if ctx[FIRST:] != recorded:
            differs.append(q)
        seeds = first[:SEEDS]
        rows = RV.rows_for(index, seeds, None, None, scores[q])
        reachable = {r["leaf"] for r in rows} - set(seeds)
        reached_by = defaultdict(set)              # leaf -> seeds whose references reach it
        for r in rows:
            reached_by[r["leaf"]].add(r["seed"])    
        candidates, _ = R.expand(rows, seeds, dict(RV.G_RR, per_reference=1), 10 ** 6)
        candidates = [c["chunk"] for c in candidates]
        open_list = [c for c in candidates if c not in first]   # admitted in this order

        def chunk_stage(c):
            if c in added:
                return 6
            if c in filled:            # in the context, but not through the graph
                return 5.5
            if c in open_list:
                return 5
            if c in reachable:
                return 4
            return 1

        for u, ch in gold[q]["units"].items():
            # the links of the chain that end at u, with their other end
            others = [end_b for l in gold[q]["links"] for end_a, end_b in
                      ((l["ends"][0], l["ends"][1]), (l["ends"][1], l["ends"][0]))
                      if u in end_a["units"]]
            for rule in ("partial", "full"):
                if (ch & set(first)) if rule == "partial" else ch <= set(first):
                    continue
                todo = ch - set(first)
                st = max(map(chunk_stage, todo)) if rule == "partial" else \
                    min(map(chunk_stage, todo))
                if st == 1:                                    # split stage 1
                    lost = {c for c in todo if chunk_stage(c) == 1}
                    cites = [o for o in others
                             if any(leaves_of.get(c, set()) & lost for c in o["region"])]
                    if not cites:
                        st = 1
                    elif any(set(seeds) & o["region"] for o in cites):
                        st = 2
                    else:
                        st = 3
                if st == 6:                                    # split admitted
                    along = any(reached_by[c] & o["region"] for c in todo if c in added
                                for o in others)
                    st = 6 if along else 6.5
                name = {6: STAGES[0], 6.5: STAGES[1], 5: STAGES[2], 4: STAGES[3],
                        3: STAGES[4], 2: STAGES[5], 1: STAGES[6], 5.5: STAGES[7]}[st]
                stage_of[(q, u, rule)] = name
                if st == 5:
                    pos = min(open_list.index(c) for c in todo if chunk_stage(c) == 5) + 1
                    name += f" (candidate {pos} of {len(open_list)})"
                info[(q, u, rule)] = name

    # 2. report
    out = ["# Where the expansion of G-rr15 stops\n",
           f"{len(records)} questions. Gold units outside the first {FIRST} chunks, by the last "
           "stage of the expansion they reach. The expansion recomputed "
           + ("equals retrieval_final for every question. " if not differs else
              f"differs from retrieval_final for {len(differs)} questions: {', '.join(differs)}. ")
           + "Rules: partial-match and full-match. Descriptive only.\n"]
    rows = []
    for rule in ("partial-match", "full-match"):
        n = [sum(v == s for (q, u, r), v in stage_of.items() if r == rule.split("-")[0]) for s in STAGES]
        rows.append([rule] + n + [sum(n)])
    out.append(table("Gold units outside the first 10, by stage", ["Rule"] + list(STAGES) +
                     ["Total"], rows))
    per_q = defaultdict(lambda: defaultdict(list))
    for (q, u, rule), name in sorted(info.items()):
        per_q[q][rule].append(f"{u}: {name}")
    out.append(table("Per question", ["Question", "Partial-match rule", "Full-match rule"],
                     [[q, "; ".join(per_q[q]["partial"]) or "none",
                       "; ".join(per_q[q]["full"]) or "none"] for q in sorted(per_q)]))
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out))
    if differs:
        print(f"Note: the expansion recomputed differs from retrieval_final for "
              f"{len(differs)} questions: {', '.join(differs)}.")
    else:
        print(f"The expansion recomputed equals retrieval_final for {len(records)} questions.")
    print(f"Units outside the first {FIRST}: "
          f"{sum(r == 'partial' for (_, _, r) in stage_of)} (partial-match rule). "
          f"Report written to {a.out}")


if __name__ == "__main__":
    main()