"""What the expansion takes from the ranking and what it adds, by where its places go.

G-rr15 gives 5 places to the expansion after the first 10 chunks of the reranker
ranking: the expansion replaces ranking positions 11-15. This script measures what
that costs and gains, and how cost and gain change with the position of those places.

  1. The configurations of record. G-rr at 10 chunks of the second iteration (5 from the
     ranking, 5 from the expansion, candidates chosen by vector similarity) against
     V-rr at 10, from retrieval_rr; G-rr15 against V-rr15, from retrieval_final. Gold
     units held by V-rr only (lost) and by G-rr only (gained), with the ranking positions
     of the units lost.
  2. The position of the places. The rule of G-rr15 (5 seeds, the first 5 of the
     ranking; up to 5 places; one candidate per citation, chosen by the reranker score;
     places left empty filled from the ranking) after a base of b chunks of the ranking,
     b = 5 to 25, against V-rr with b + 5 chunks. For each b: units lost and gained, the
     share of the context given to the expansion, and the mean difference in recall
     with a 95% percentile bootstrap interval over the questions. The points share most
     of their contexts and are not tested one by one.
  3. A paired test of the contrast that motivates the choice of G-rr15: for each
     question, the difference in recall between G and V at b = 10, minus the same at
     b = 5. Sign test, permutation test and bootstrap interval.

Gold units are matched by the partial-match rule. Part 2 is recomputed with the functions
that wrote retrieval_final; the script reports whether at b = 10 it gives G-rr15 of
retrieval_final, chunk for chunk. Defined after the choice of G-rr15, on the same
questions: it describes the choice, it does not validate it independently.

Usage, from the project root (no GPU):
    python experiments/displacement.py --retrieval-rr outputs/retrieval_rr
        --retrieval-final outputs/retrieval_final --rerank-scores outputs/rerank_scores_v1
        --chunks outputs/chunks_v1 --questions questions/questions.yaml
        --graph dataset/processed/gdpr_graph.json --out outputs/displacement.md
"""

import argparse
import json
import os
import random
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_retrieval as er  # noqa: E402
import retrievers as R  # noqa: E402
import rr_variants as RV  # noqa: E402

BANDS = ((1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30))
BASES = range(5, 26)
PLACES, SEEDS = 5, 5                     # places of the expansion and seeds, as in G-rr15
RESAMPLES, BOOT_SEED = 10000, 20261110   # bootstrap, as in equal_text.py


def table(title, header, rows):
    out = [f"### {title}\n", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def interval(diffs):
    """95% percentile bootstrap interval of the mean, resampling the questions."""
    rng = random.Random(BOOT_SEED)
    n, means = len(diffs), []
    for _ in range(RESAMPLES):
        means.append(sum(diffs[int(rng.random() * n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * (RESAMPLES - 1))], means[int(0.975 * (RESAMPLES - 1))]


def lost_gained(units, cv, cg):
    """Units held by the first context only, with their position in it, and by the
    second only (partial-match rule)."""
    sv, sg = set(cv), set(cg)
    lost = [(u, min(cv.index(c) + 1 for c in ch if c in sv))
            for u, ch in units.items() if ch & sv and not ch & sg]
    gained = [u for u, ch in units.items() if ch & sg and not ch & sv]
    return lost, gained


def recall(units, ctx):
    s = set(ctx)
    return sum(bool(ch & s) for ch in units.values()) / len(units)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--retrieval-rr", required=True)
    p.add_argument("--retrieval-final", required=True)
    p.add_argument("--rerank-scores", required=True)
    p.add_argument("--chunks", required=True)
    p.add_argument("--questions", required=True)
    p.add_argument("--graph", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; choose another file.")

    recs = {}
    for name, folder in (("rr", a.retrieval_rr), ("final", a.retrieval_final)):
        with open(os.path.join(folder, "retrieval.jsonl"), encoding="utf-8") as f:
            recs[name] = {r["id"]: r for r in map(json.loads, f)}
    with open(os.path.join(a.rerank_scores, "scores.jsonl"), encoding="utf-8") as f:
        scores = {r["id"]: r["scores"] for r in map(json.loads, f)}
    with open(os.path.join(a.chunks, "chunks.jsonl"), encoding="utf-8") as f:
        chunk_ids = sorted(json.loads(line)["id"] for line in f if line.strip())
    gold = er.read_questions(a.questions, er.Structure(a.graph, chunk_ids))
    qids = sorted(gold)
    if any(set(recs[n]) != set(qids) for n in recs) or set(scores) != set(qids) or any(
            set(v) != set(chunk_ids) for v in scores.values()):
        sys.exit("Questions, retrievals and reranker scores do not match.")
    index = defaultdict(list)
    for row in R.reference_rows(a.graph, chunk_ids):
        index[row[0]].append(row)
    ranking = {q: recs["rr"][q]["rankings"]["rerank"] for q in qids}

    def stored(src, conf, k, q):
        return [c["chunk"] for c in recs[src][q]["results"][conf][k]["chunks"]]

    out = ["# What the expansion takes from the ranking and what it adds\n",
           f"{len(qids)} questions. Gold units matched by the partial-match rule. Defined after the "
           "choice of G-rr15, on the same questions; descriptive except for the paired "
           f"test of part 3. Bootstrap: {RESAMPLES} resamples over questions, seed "
           f"{BOOT_SEED}; permutation test exact.\n"]

    # 1. the configurations of record
    rows, detail = [], []
    for label, src, v, g, k, common in (
            ("second iteration, 10 chunks", "rr", "V-rr", "G-rr", "10", 5),
            ("final, 15 chunks", "final", "V-rr15", "G-rr15", "15", 10)):
        n_lost = n_gained = 0
        lost_at = dict.fromkeys(BANDS, 0)
        for q in qids:
            cv, cg = stored(src, v, k, q), stored(src, g, k, q)
            if cv != ranking[q][:len(cv)]:
                sys.exit(f"{q}: {v} is not the top of the reranker ranking.")
            if cg[:common] != cv[:common]:
                sys.exit(f"{q}: the first {common} chunks of {g} and {v} differ.")
            lost, gained = lost_gained(gold[q]["units"], cv, cg)
            n_lost, n_gained = n_lost + len(lost), n_gained + len(gained)
            for u, pos in lost:
                lost_at[next(b for b in BANDS if b[0] <= pos <= b[1])] += 1
                detail.append([label, q, u, "lost", pos])
            detail += [[label, q, u, "gained", ""] for u in gained]
        rows.append([label, n_lost, n_gained, n_gained - n_lost,
                     ", ".join(f"{b[0]}-{b[1]}: {n}" for b, n in lost_at.items() if n)
                     or "none"])
    out.append("## 1. The configurations of record\n")
    out.append(table("Gold units lost and gained", ["Comparison", "Lost", "Gained", "Net",
                                                    "Positions in V-rr of the units lost"],
                     rows))
    out.append(table("Units lost and gained", ["Comparison", "Question", "Unit",
                                               "Lost or gained", "Position in V-rr"], detail))

    # 2. the position of the places
    diff = {}                              # b -> per-question difference in recall
    rows, differs = [], []
    for b in BASES:
        n_lost = n_gained = n_added = 0
        d = []
        for q in qids:
            r = ranking[q]
            ctx, added = RV.appended(r, b, PLACES, SEEDS, 1, index, None, None, scores[q])
            for c in r[b:]:                # fill, as write_final does
                if len(ctx) == b + PLACES:
                    break
                if c not in ctx:
                    ctx.append(c)
            if len(ctx) != b + PLACES:
                sys.exit(f"{q}, b = {b}: the context has {len(ctx)} chunks.")
            if b == 10 and ctx != stored("final", "G-rr15", "15", q):
                differs.append(q)
            cv = r[:b + PLACES]
            lost, gained = lost_gained(gold[q]["units"], cv, ctx)
            n_lost, n_gained, n_added = n_lost + len(lost), n_gained + len(gained), \
                n_added + len(added)
            d.append(recall(gold[q]["units"], ctx) - recall(gold[q]["units"], cv))
        diff[b] = d
        lo, hi = interval(d)
        better, worse = sum(x > 1e-12 for x in d), sum(x < -1e-12 for x in d)
        rows.append([b, b + PLACES, f"{100 * n_added / (len(qids) * (b + PLACES)):.0f}%",
                     n_lost, n_gained, n_gained - n_lost,
                     f"{better} / {len(qids) - better - worse} / {worse}",
                     f"{100 * statistics.mean(d):+.1f}", f"{100 * lo:+.1f} to {100 * hi:+.1f}"])
    out.append("## 2. The position of the places given to the expansion\n\n"
               f"The rule of G-rr15 after a base of b chunks of the ranking, against V-rr "
               f"with b + {PLACES} chunks. Share of the context: chunks added by the "
               "expansion over all chunks. Better / equal / worse: questions where the "
               "recall of G is higher, equal, lower. Mean difference in recall and its "
               "interval in points. b = 10 is G-rr15; b = 5 is the rule of G-rr15 applied "
               "to the 10 chunks of the second iteration.\n")
    out.append(table("Cost and gain by the position of the places",
                     ["Base b", "Chunks", "Share of the context from the expansion", "Lost",
                      "Gained", "Net", "Better / equal / worse", "Mean difference",
                      "95% CI"], rows))

    # 3. paired test of the motivating contrast
    d = [x10 - x5 for x10, x5 in zip(diff[10], diff[5])]
    better, worse = sum(x > 1e-12 for x in d), sum(x < -1e-12 for x in d)
    lo, hi = interval(d)
    out.append("## 3. Places after the 10th position against places after the 5th\n\n"
               "For each question, the difference in recall between G and V at b = 10, minus "
               "the same at b = 5. Positive: the expansion gains more, or loses less, after "
               "the 10th position.\n")
    out.append(table("Paired comparison, b = 10 against b = 5",
                     ["Questions higher / equal / lower", "Sign test p",
                      "Mean difference (points)", "Permutation p", "95% CI"],
                     [[f"{better} / {len(qids) - better - worse} / {worse}",
                       f"{er.sign_test(better, worse):.3f}", f"{100 * statistics.mean(d):+.1f}",
                       f"{er.permutation_test(d):.4f}",
                       f"{100 * lo:+.1f} to {100 * hi:+.1f}"]]))
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out))
    if differs:
        print(f"Note: at b = 10 the recomputation differs from G-rr15 of retrieval_final for "
              f"{len(differs)} questions: {', '.join(differs)}.")
    else:
        print(f"At b = 10 the recomputation equals G-rr15 of retrieval_final for "
              f"{len(qids)} questions.")
    print(f"Report written to {a.out}")


if __name__ == "__main__":
    main()