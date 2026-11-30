"""G-rr with a smaller base, no longer than V-rr15, against V-rr15, per question.

The reverse of equal_text.py. Instead of giving V-rr more chunks, G keeps the rule of
G-rr15 (the first b chunks of the reranker ranking, then up to 5 chunks of the expansion of
the first 5, one candidate per citation chosen by the reranker score, places left empty
filled from the ranking) with, for each question, the largest base b from 5 to 10 whose
prompt is not longer than that of V-rr15. With b = 10 the rule gives G-rr15, so that G never
receives more than the configuration of record. Where even b = 5 gives a longer prompt,
b = 5 is kept and the question is listed as an exception. Rules fixed on 16 November 2026,
before the run.

Lengths, checks, measures and tests as in equal_text.py: whole prompt with context, in
tokens of the generator. Before anything is measured, the script stops unless, for every
question, V-rr15 is the first 15 chunks of the reranker ranking and the contexts are those
of the answers; it reports the questions, if any, for which the rule with a base of 10 does
not reproduce G-rr15 of retrieval_final chunk by chunk, or for which the difference between
the lengths of G-rr15 and V-rr15 is not that of the input tokens the generator recorded.

A table per gold provision gives its best position in the reranker ranking (the best of
its chunks, partial-match rule) and whether V-rr15, G-rr15, V-rr at or above (the fewest
chunks of the ranking, at least 15, whose prompt is at least as long as that of G-rr15, as
in equal_text.py) and G-rr with the reduced base hold it, in full or in part, with the
origin of its chunks in the two G contexts. The script stops unless, for every context and
question, the recall recomputed from the table equals that of equal_text.measures. A last
table lists the questions on which G-rr15 and the reduced base differ in links covered or
in complete context (full-match rule). These tables were added after the first run; they
describe, and change none of the rules above.

Usage, from the project root (no GPU; HF_TOKEN, to download the tokenizer):
    python experiments/equal_text_reverse.py --retrieval outputs/retrieval_final
        --ranking outputs/retrieval_rr --rerank-scores outputs/rerank_scores_v1
        --answers outputs/generation_final_on --chunks outputs/chunks_v1
        --questions questions/questions.yaml --graph dataset/processed/gdpr_graph.json
        --out outputs/equal_text_reverse.md
"""

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import equal_text as ET  # noqa: E402
import evaluate_retrieval as er  # noqa: E402
import retrievers as R  # noqa: E402
import rr_variants as RV  # noqa: E402

V, G = "V-rr15", "G-rr15"
V_SIZE, FIRST, ADDED, SEEDS, MIN_BASE = 15, 10, 5, 5, 5
REDUCED = "G-rr, reduced base"
LONGER = "V-rr at or above"
SIDES = ("V15", "G15", "up", "G")
NAMES = {"V15": V, "G15": G, "up": LONGER, "G": REDUCED}
SHORT = {"ranking": "rank", "expansion": "exp", "fill": "fill"}


def cell(chunks, ctx, origin):
    """'-' if no chunk of the provision is in the context; otherwise 'yes' (V) or the
    origin of the chunks held (G), followed by '(part)' if only some of them are held."""
    held = chunks & ctx
    if not held:
        return "-"
    label = "+".join(sorted({SHORT[origin[c]] for c in held})) if origin else "yes"
    return label if held == chunks else f"{label} (part)"


def g_context(ranking, b, index, scores):
    """The rule of G-rr15 after the first b chunks of the ranking, filled from the ranking
    as rr_variants.write_final fills G-rr15."""
    ctx, _ = RV.appended(ranking, b, ADDED, SEEDS, 1, index, None, None, scores)
    for c in ranking[b:]:
        if len(ctx) == b + ADDED:
            break
        if c not in ctx:
            ctx.append(c)
    if len(ctx) != b + ADDED or len(set(ctx)) != len(ctx):
        sys.exit(f"Base {b}: the context is not {b + ADDED} distinct chunks.")
    return ctx


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--retrieval", required=True, help="outputs/retrieval_final")
    p.add_argument("--ranking", required=True, help="outputs/retrieval_rr (reranker ranking)")
    p.add_argument("--rerank-scores", required=True, help="folder of rerank_scores.py")
    p.add_argument("--answers", required=True, help="outputs/generation_final_on")
    p.add_argument("--chunks", required=True)
    p.add_argument("--questions", required=True)
    p.add_argument("--graph", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; choose another file.")
    import yaml

    with open(os.path.join(a.answers, "manifest.json"), encoding="utf-8") as f:
        am = json.load(f)
    with open(os.path.join(a.chunks, "chunks.jsonl"), encoding="utf-8") as f:
        chunks = {c["id"]: c for c in map(json.loads, f)}
    chunk_ids = sorted(chunks)
    with open(a.questions, encoding="utf-8") as f:
        qtext = {q["id"]: q["question"].strip() for q in yaml.safe_load(f)}
    with open(os.path.join(a.retrieval, "retrieval.jsonl"), encoding="utf-8") as f:
        final = {r["id"]: r for r in map(json.loads, f)}
    with open(os.path.join(a.ranking, "retrieval.jsonl"), encoding="utf-8") as f:
        ranking = {r["id"]: r["rankings"]["rerank"] for r in map(json.loads, f)}
    with open(os.path.join(a.answers, "answers.jsonl"), encoding="utf-8") as f:
        answers = {(r["id"], r["condition"]): r for r in map(json.loads, f)}
    with open(os.path.join(a.rerank_scores, "scores.jsonl"), encoding="utf-8") as f:
        scores = {r["id"]: r["scores"] for r in map(json.loads, f)}
    gold = er.read_questions(a.questions, er.Structure(a.graph, chunk_ids))
    qids = sorted(gold)
    if set(final) != set(qids) or set(ranking) != set(qids) or set(scores) != set(qids):
        sys.exit("The questions of the retrievals, of the scores and of the questions file differ.")
    if any(set(v) != set(chunk_ids) for v in scores.values()):
        sys.exit("The reranker scores do not cover every chunk.")
    index = defaultdict(list)
    for row in R.reference_rows(a.graph, chunk_ids):
        index[row[0]].append(row)
    count_tokens = ET.load_tokenizer(am["model_revision"])

    def length(q, ctx):
        prompt = am["prompt_context"].format(provisions=ET.provisions_block(ctx, chunks),
                                             question=qtext[q])
        return count_tokens(prompt)

    rows_q, rows_u, found, exceptions = [], [], {}, []
    rule_differs, length_differs = [], []
    for q in qids:
        ctx = {c: [x["chunk"] for x in final[q]["results"][c]["15"]["chunks"]] for c in (V, G)}
        if ctx[V] != ranking[q][:V_SIZE]:
            sys.exit(f"{q}: V-rr15 is not the first {V_SIZE} chunks of the reranker ranking.")
        for c in (V, G):
            if answers[(q, c)]["context"] != ctx[c]:
                sys.exit(f"{q} {c}: the context of the answer is not that of retrieval_final.")
        if g_context(ranking[q], FIRST, index, scores[q]) != ctx[G]:
            rule_differs.append(q)
        lv, lg = length(q, ctx[V]), length(q, ctx[G])
        recorded = answers[(q, G)]["input_tokens"] - answers[(q, V)]["input_tokens"]
        if lg - lv != recorded:
            length_differs.append(q)
        chosen = None
        for b in range(FIRST, MIN_BASE - 1, -1):
            gb = g_context(ranking[q], b, index, scores[q])
            lb = length(q, gb)
            if lb <= lv:
                chosen = (b, gb, lb)
                break
        if chosen is None:
            gb = g_context(ranking[q], MIN_BASE, index, scores[q])
            chosen = (MIN_BASE, gb, length(q, gb))
            exceptions.append(q)
        b, gb, lb = chosen
        n_up = V_SIZE                         # V-rr at or above, as in equal_text.py
        while length(q, ranking[q][:n_up]) < lg:
            n_up += 1
            if n_up > len(ranking[q]):
                sys.exit(f"{q}: the {len(ranking[q])} chunks saved of the ranking are too few.")
        _, added_b = RV.appended(ranking[q], b, ADDED, SEEDS, 1, index, None, None, scores[q])
        units, links = gold[q]["units"], gold[q]["links"]
        found[q] = {"G": ET.measures(units, links, set(gb)),
                    "V15": ET.measures(units, links, set(ctx[V])),
                    "G15": ET.measures(units, links, set(ctx[G])),
                    "up": ET.measures(units, links, set(ranking[q][:n_up]))}
        rows_q.append([q, lv, lg, b, len(gb), lb, lv - lb, n_up,
                       length(q, ranking[q][:n_up])])
        held = {"V15": (set(ctx[V]), None),
                "G15": (set(ctx[G]), {x["chunk"]: x["origin"]
                                      for x in final[q]["results"][G]["15"]["chunks"]}),
                "up": (set(ranking[q][:n_up]), None),
                "G": (set(gb), {c: "ranking" if c in ranking[q][:b] else
                                "expansion" if c in added_b else "fill" for c in gb})}
        cells = {u: {s: cell(ch, *held[s]) for s in SIDES} for u, ch in units.items()}
        for s in SIDES:
            share = sum(cells[u][s] != "-" for u in units) / len(units)
            if abs(share - found[q][s]["recall"]) > 1e-12:
                sys.exit(f"{q} {NAMES[s]}: recall {share} from the table, "
                         f"{found[q][s]['recall']} from equal_text.measures.")
        for u, ch in units.items():
            pos = er.best_rank(ch, ranking[q])
            rows_u.append([q, u, pos if pos else f"beyond {len(ranking[q])}"]
                          + [cells[u][s] for s in SIDES])

    n = len(qids)
    by_question = [[i] for i in range(n)]
    out = ["# G-rr with a reduced base against V-rr15, at no more text\n",
           f"{n} questions. Lengths: whole prompt with context, in tokens of the tokenizer of "
           f"{ET.MODEL} at revision {am['model_revision']}; for every question V-rr15 is the "
           "first 15 chunks of the ranking. The rule with a base of 10 "
           + ("reproduces G-rr15 of retrieval_final for every question" if not rule_differs else
              f"does not reproduce G-rr15 of retrieval_final for {', '.join(rule_differs)}")
           + "; the difference between G-rr15 and V-rr15 "
           + ("equals that of the input tokens recorded by the generator for every question. "
              if not length_differs else
              f"differs from that of the input tokens recorded by the generator for "
              f"{', '.join(length_differs)}. ")
           + "G-rr, reduced base: the rule of G-rr15 "
           f"after the first b chunks of the ranking, b the largest from {MIN_BASE} to {FIRST} "
           f"whose prompt is not longer than that of V-rr15; where none is, b = {MIN_BASE} "
           "(exception). Tests as in equal_text.py (sign test, McNemar, exact permutation "
           "test). Mean differences and intervals: recall in points, links covered and "
           "complete context as totals over the questions (links, questions). Intervals: 95% "
           f"percentile bootstrap, {ET.RESAMPLES} resamples, seed {ET.BOOT_SEED}, resampling "
           "the questions. Rules fixed before the run; the analysis was decided after the "
           "results of the configurations on these questions. "
           f"{LONGER}: the fewest chunks of the ranking, at least 15, whose prompt is at "
           "least as long as that of G-rr15, as in equal_text.py. Per gold provision: best "
           "position of its chunks in the reranker ranking; '-' not held; 'yes' held (V); "
           "for the G contexts, the origin of the chunks held (rank: the first b chunks of "
           "the ranking, b = 10 for G-rr15; exp: expansion; fill: filled from the ranking); "
           "'(part)': only some of its chunks held. For every context and question, the "
           "recall recomputed from that table equals that of equal_text.measures. The "
           "tables per gold provision and of the questions on which the two G differ were "
           "added after the first run.\n"]
    bases = [r[3] for r in rows_q]
    out.append(ET.table("Base of G and chunks in its context",
                        ["", "Median", "Min", "Max"],
                        [["Base b", statistics.median(bases), min(bases), max(bases)],
                         ["Chunks", statistics.median(r[4] for r in rows_q),
                          min(r[4] for r in rows_q), max(r[4] for r in rows_q)]]))
    out.append(ET.table("Questions by base", ["Base b", "Questions"],
                        [[b, bases.count(b)] for b in range(FIRST, MIN_BASE - 1, -1)]))
    out.append(f"Exceptions (b = {MIN_BASE}, prompt still longer than that of V-rr15): "
               f"{len(exceptions)}" + (f" ({', '.join(exceptions)})" if exceptions else "")
               + "\n")
    gaps = [r[6] for r in rows_q if r[0] not in exceptions]
    gaps_reduced = [r[6] for r in rows_q if r[3] < FIRST and r[0] not in exceptions]
    out.append(ET.table("Prompt length, tokens",
                        ["", "Median", "Min", "Max"],
                        [["V-rr15", statistics.median(r[1] for r in rows_q),
                          min(r[1] for r in rows_q), max(r[1] for r in rows_q)],
                         ["G-rr15", statistics.median(r[2] for r in rows_q),
                          min(r[2] for r in rows_q), max(r[2] for r in rows_q)],
                         [REDUCED, statistics.median(r[5] for r in rows_q),
                          min(r[5] for r in rows_q), max(r[5] for r in rows_q)],
                         ["V-rr15 minus reduced, all but exceptions",
                          statistics.median(gaps), min(gaps), max(gaps)],
                         ["V-rr15 minus reduced, questions with b < 10",
                          statistics.median(gaps_reduced) if gaps_reduced else "",
                          min(gaps_reduced) if gaps_reduced else "",
                          max(gaps_reduced) if gaps_reduced else ""]]))
    rows = []
    for name, field, scale in (("Recall, partial-match", "recall", 100),
                               ("Recall, full-match", "recall_strict", 100),
                               ("Links covered", "links", n)):
        d = [found[q]["G"][field] - found[q]["V15"][field] for q in qids]
        bt, wt = sum(x > 1e-12 for x in d), sum(x < -1e-12 for x in d)
        tot = ((lambda s: f"{100 * statistics.mean(found[q][s][field] for q in qids):.1f}")
               if scale == 100 else (lambda s: str(sum(found[q][s][field] for q in qids))))
        ci = [scale * x for x in ET.interval(d, by_question)]
        rows.append([name, tot("V15"), tot("G"), bt, n - bt - wt, wt,
                     f"{er.sign_test(bt, wt):.3f}", f"{scale * statistics.mean(d):+.2f}",
                     f"{er.permutation_test(d):.4f}", f"{ci[0]:+.1f} to {ci[1]:+.1f}"])
    for name, field in (("Complete context, partial-match", "complete"),
                        ("Complete context, full-match", "complete_strict")):
        bt = sum(found[q]["G"][field] and not found[q]["V15"][field] for q in qids)
        wt = sum(found[q]["V15"][field] and not found[q]["G"][field] for q in qids)
        d = [int(found[q]["G"][field]) - int(found[q]["V15"][field]) for q in qids]
        ci = [n * x for x in ET.interval(d, by_question)]
        rows.append([name, sum(found[q]["V15"][field] for q in qids),
                     sum(found[q]["G"][field] for q in qids), bt, n - bt - wt, wt,
                     f"{er.sign_test(bt, wt):.3f}", f"{n * statistics.mean(d):+.2f}", "",
                     f"{ci[0]:+.1f} to {ci[1]:+.1f}"])
    out.append(ET.table(f"{REDUCED} against V-rr15",
                        ["Measure", "V-rr15", REDUCED, "Better", "Equal", "Worse",
                         "Sign test p", "Mean difference", "Permutation p",
                         "95% CI, questions"], rows))
    total = len(rows_u)
    out.append(ET.table(
        f"Gold provisions retrieved, of {total}",
        ["Context", "Recall, partial-match", "Retrieved, partial-match",
         "Retrieved in full (full-match)"],
        [[NAMES[s], f"{100 * statistics.mean(found[q][s]['recall'] for q in qids):.1f}",
          sum(r[3 + i] != "-" for r in rows_u),
          sum(r[3 + i] != "-" and not r[3 + i].endswith("(part)") for r in rows_u)]
         for i, s in enumerate(SIDES)]))
    differ = [[q, found[q]["G15"]["links"], found[q]["G"]["links"],
               "yes" if found[q]["G15"]["complete_strict"] else "no",
               "yes" if found[q]["G"]["complete_strict"] else "no"]
              for q in qids if found[q]["G15"]["links"] != found[q]["G"]["links"]
              or found[q]["G15"]["complete_strict"] != found[q]["G"]["complete_strict"]]
    title = (f"Questions on which G-rr15 and {REDUCED} differ in links covered (partial-match) "
             "or in complete context (full-match)")
    out.append(ET.table(title, ["Question", "Links, G-rr15", f"Links, {REDUCED}",
                                "Complete, G-rr15", f"Complete, {REDUCED}"], differ)
               if differ else f"### {title}\n\nNone.\n")
    out.append(ET.table("Per gold provision",
                        ["Question", "Provision", "Best position"] + [NAMES[s] for s in SIDES],
                        rows_u))
    out.append(ET.table("Per question",
                        ["Question", "Tokens V-rr15", "Tokens G-rr15", "Base b", "Chunks of G",
                         "Tokens of G", "V-rr15 minus G", f"Chunks of {LONGER}",
                         f"Tokens of {LONGER}"], rows_q))
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out))
    for label, qs in (("the rule with a base of 10 does not reproduce G-rr15", rule_differs),
                      ("the difference in length differs from that of the input tokens",
                       length_differs)):
        if qs:
            print(f"Note: {label} for {len(qs)} questions: {', '.join(qs)}.")
    print(f"{n} questions: V-rr15 is the first 15 chunks of the ranking, contexts as in the "
          "answers; recall from the table per gold provision as in equal_text.measures. "
          f"Exceptions: {len(exceptions)}. Report written to {a.out}")


if __name__ == "__main__":
    main()
