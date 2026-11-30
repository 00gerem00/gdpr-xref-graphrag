"""G-rr15 against V-rr with at least as much text, per question.

G-rr15 gives the generator 15 chunks whose text is, in most questions, longer than that
of the 15 chunks of V-rr15. Here V-rr takes, for each question, the smallest number of
chunks of the reranker ranking (at least 15) whose prompt is at least as long, in tokens
of the generator, as the prompt of G-rr15; as a bracket, also the largest number (at
least 15) whose prompt is not longer. Recall (partial-match and full-match rules), links
covered and complete context are compared per question as in hand_results.py, section 0.

Lengths are those of the whole prompt with context, built as generate.py builds it (the
prompt recorded in the manifest of the answers, the provisions block, the question), in
tokens of the tokenizer of the generator at the revision recorded there. Before anything
is measured, the script stops unless the contexts of V-rr15 and G-rr15 are those of
retrieval_final and of the answers, and reports the questions, if any, for which the
difference between the lengths of G-rr15 and V-rr15 is not the difference between the
input tokens the generator recorded for the two answers. Each difference has two 95%
bootstrap intervals, resampling the questions, or the groups of questions that share a
gold unit, with all their questions.

Usage, from the project root (no GPU; HF_TOKEN, to download the tokenizer):
    python experiments/equal_text.py --retrieval outputs/retrieval_final
        --ranking outputs/retrieval_rr --answers outputs/generation_final_on
        --chunks outputs/chunks_v1 --questions questions/questions.yaml
        --graph dataset/processed/gdpr_graph.json --out outputs/equal_text.md
"""

import argparse
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_retrieval as er  # noqa: E402

MODEL = "google/gemma-4-E4B-it"                  # as in hand_results.py
RESAMPLES, BOOT_SEED = 10000, 20261110   # percentile bootstrap


def interval(diffs, groups):
    """95% percentile bootstrap interval of the mean of diffs, resampling the groups
    (each a list of indices into diffs) with replacement."""
    rng = random.Random(BOOT_SEED)
    k, means = len(groups), []
    for _ in range(RESAMPLES):
        idx = [i for _ in range(k) for i in groups[int(rng.random() * k)]]
        means.append(sum(diffs[i] for i in idx) / len(idx))
    means.sort()
    return means[int(0.025 * (RESAMPLES - 1))], means[int(0.975 * (RESAMPLES - 1))]


V, G, BASE = "V-rr15", "G-rr15", 15


def provisions_block(chunk_ids, chunks):
    """As in generate.py."""
    return "\n\n".join(f"[P{i}] {chunks[c]['title']}\n{chunks[c]['text']}"
                       for i, c in enumerate(chunk_ids, start=1))


def load_tokenizer(revision):
    from transformers import AutoTokenizer
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set the environment variable HF_TOKEN first.")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision, token=token)
    return lambda text: len(tok(text, add_special_tokens=False)["input_ids"])


def measures(units, links, ctx):
    hit = {u for u, ch in units.items() if ch & ctx}
    return {"recall": len(hit) / len(units),
            "recall_strict": sum(ch <= ctx for ch in units.values()) / len(units),
            "links": sum(all(u in hit for end in l["ends"] for u in end["units"])
                         for l in links),
            "complete": all(ch & ctx for ch in units.values()),
            "complete_strict": all(ch <= ctx for ch in units.values())}


def table(title, header, rows):
    out = [f"### {title}\n", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def main(count_tokens=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--retrieval", required=True, help="outputs/retrieval_final")
    p.add_argument("--ranking", required=True, help="outputs/retrieval_rr (reranker ranking)")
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
    with open(a.questions, encoding="utf-8") as f:
        qtext = {q["id"]: q["question"].strip() for q in yaml.safe_load(f)}
    with open(os.path.join(a.retrieval, "retrieval.jsonl"), encoding="utf-8") as f:
        final = {r["id"]: r for r in map(json.loads, f)}
    with open(os.path.join(a.ranking, "retrieval.jsonl"), encoding="utf-8") as f:
        ranking = {r["id"]: r["rankings"]["rerank"] for r in map(json.loads, f)}
    with open(os.path.join(a.answers, "answers.jsonl"), encoding="utf-8") as f:
        answers = {(r["id"], r["condition"]): r for r in map(json.loads, f)}
    gold = er.read_questions(a.questions, er.Structure(a.graph, sorted(chunks)))
    qids = sorted(gold)
    if set(final) != set(qids) or set(ranking) != set(qids):
        sys.exit("The questions of the retrievals and of the questions file differ.")
    by_question = [[i] for i in range(len(qids))]
    parent = list(range(len(qids)))           # questions sharing a gold unit, transitively

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first_with = {}
    for i, q in enumerate(qids):
        for u in gold[q]["units"]:
            if u in first_with:
                parent[root(i)] = root(first_with[u])
            first_with.setdefault(u, i)
    members = {}
    for i in range(len(qids)):
        members.setdefault(root(i), []).append(i)
    by_shared = sorted(members.values())
    if sorted(i for g in by_shared for i in g) != list(range(len(qids))):
        sys.exit("The groups of questions sharing a gold unit do not partition the questions.")
    if count_tokens is None:
        count_tokens = load_tokenizer(am["model_revision"])

    def length(q, ctx):
        prompt = am["prompt_context"].format(provisions=provisions_block(ctx, chunks),
                                             question=qtext[q])
        return count_tokens(prompt)

    # checks: contexts, and lengths against the input tokens recorded by the generator
    rows_q, found, length_differs = [], {}, []
    for q in qids:
        ctx = {c: [x["chunk"] for x in final[q]["results"][c]["15"]["chunks"]] for c in (V, G)}
        if ctx[V] != ranking[q][:BASE]:
            sys.exit(f"{q}: V-rr15 is not the first {BASE} chunks of the reranker ranking.")
        for c in (V, G):
            if answers[(q, c)]["context"] != ctx[c]:
                sys.exit(f"{q} {c}: the context of the answer is not that of retrieval_final.")
        lv, lg = length(q, ctx[V]), length(q, ctx[G])
        recorded = answers[(q, G)]["input_tokens"] - answers[(q, V)]["input_tokens"]
        if lg - lv != recorded:
            length_differs.append(q)
        n_up = n_down = BASE
        while length(q, ranking[q][:n_up]) < lg:
            n_up += 1
            if n_up > len(ranking[q]):
                sys.exit(f"{q}: the {len(ranking[q])} chunks saved of the ranking are too few.")
        while n_down + 1 <= len(ranking[q]) and length(q, ranking[q][:n_down + 1]) <= lg:
            n_down += 1
        units, links = gold[q]["units"], gold[q]["links"]
        found[q] = {"G": measures(units, links, set(ctx[G])),
                    "up": measures(units, links, set(ranking[q][:n_up])),
                    "down": measures(units, links, set(ranking[q][:n_down])),
                    "V15": measures(units, links, set(ctx[V]))}
        rows_q.append([q, lv, lg, n_down, length(q, ranking[q][:n_down]), n_up,
                       length(q, ranking[q][:n_up])])

    out = ["# G-rr15 against V-rr with at least as much text\n",
           f"{len(qids)} questions. Lengths: whole prompt with context, in tokens of the "
           f"tokenizer of {MODEL} at revision {am['model_revision']}; the difference between "
           "G-rr15 and V-rr15 "
           + ("equals that of the input tokens recorded by the generator for every question. "
              if not length_differs else
              f"differs from that of the input tokens recorded by the generator for "
              f"{len(length_differs)} questions ({', '.join(length_differs)}). ")
           + "V-rr at or above: the fewest chunks of the reranker ranking, at "
           "least 15, whose prompt is at least as long as that of G-rr15; at or below: the "
           "most, at least 15, whose prompt is not longer. Tests as in hand_results.py, "
           "section 0 (sign test, McNemar, exact permutation test). "
           "Mean differences and intervals: recall and complete context in points (for "
           "complete context, the difference between the shares of questions), links covered "
           "in links, as a total over the questions. Intervals: 95% percentile bootstrap, "
           f"{RESAMPLES} resamples, seed {BOOT_SEED}, resampling the questions, or the "
           f"{len(by_shared)} groups of questions that share a gold unit, directly or through "
           f"other questions (sizes {', '.join(str(len(g)) for g in sorted(by_shared, key=len, reverse=True))}). "
           "The configuration was chosen after measuring variants on these questions.\n"]
    sizes = [[name, statistics.median(r[i] for r in rows_q), min(r[i] for r in rows_q),
              max(r[i] for r in rows_q)] for name, i in
             (("Chunks of V-rr at or below", 3), ("Chunks of V-rr at or above", 5))]
    out.append(table("Size of V-rr", ["", "Median", "Min", "Max"], sizes))
    toks = [[name, statistics.median(r[i] for r in rows_q)] for name, i in
            (("V-rr15", 1), ("G-rr15", 2), ("V-rr at or below", 4), ("V-rr at or above", 6))]
    out.append(table("Prompt length, tokens", ["", "Median"], toks))
    for side, label in (("V15", "V-rr15 (same chunks)"), ("down", "V-rr at or below"),
                        ("up", "V-rr at or above")):
        rows = []
        for name, field, scale in (("Recall, partial-match", "recall", 100),
                                   ("Recall, full-match", "recall_strict", 100),
                                   ("Links covered", "links", len(qids))):
            d = [found[q]["G"][field] - found[q][side][field] for q in qids]
            b, w = sum(x > 1e-12 for x in d), sum(x < -1e-12 for x in d)
            tot = (lambda s: f"{100 * statistics.mean(found[q][s][field] for q in qids):.1f}") \
                if scale == 100 else (lambda s: str(sum(found[q][s][field] for q in qids)))
            ciq = [scale * x for x in interval(d, by_question)]
            cip = [scale * x for x in interval(d, by_shared)]
            rows.append([name, tot(side), tot("G"), b, len(qids) - b - w, w,
                         f"{er.sign_test(b, w):.3f}", f"{scale * statistics.mean(d):+.2f}",
                         f"{er.permutation_test(d):.4f}", f"{ciq[0]:+.1f} to {ciq[1]:+.1f}",
                         f"{cip[0]:+.1f} to {cip[1]:+.1f}"])
        for name, field in (("Complete context, partial-match", "complete"),
                            ("Complete context, full-match", "complete_strict")):
            b = sum(found[q]["G"][field] and not found[q][side][field] for q in qids)
            w = sum(found[q][side][field] and not found[q]["G"][field] for q in qids)
            d = [int(found[q]["G"][field]) - int(found[q][side][field]) for q in qids]
            ciq = [100 * x for x in interval(d, by_question)]
            cip = [100 * x for x in interval(d, by_shared)]
            rows.append([name, sum(found[q][side][field] for q in qids),
                         sum(found[q]["G"][field] for q in qids), b, len(qids) - b - w, w,
                         f"{er.sign_test(b, w):.3f}", f"{100 * statistics.mean(d):+.2f}", "",
                         f"{ciq[0]:+.1f} to {ciq[1]:+.1f}", f"{cip[0]:+.1f} to {cip[1]:+.1f}"])
        out.append(table(f"G-rr15 against {label}", ["Measure", label, "G-rr15", "Better",
                         "Equal", "Worse", "Sign test p", "Mean difference",
                         "Permutation p", "95% CI, questions",
                         "95% CI, shared provisions"], rows))
    out.append(table("Per question", ["Question", "Tokens V-rr15", "Tokens G-rr15",
                                      "V-rr at or below: chunks", "tokens",
                                      "V-rr at or above: chunks", "tokens"], rows_q))
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out))
    if length_differs:
        print(f"Note: for {len(length_differs)} questions the difference in length differs from "
              f"that of the input tokens of the answers: {', '.join(length_differs)}.")
    else:
        print(f"Lengths match the input tokens of the answers for {len(qids)} questions.")
    print(f"Contexts as in retrieval_final and in the answers. Report written to {a.out}")


if __name__ == "__main__":
    main()