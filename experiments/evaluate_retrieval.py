"""Measure the output of retrievers.py against the gold units of the questions.

This script is the only one of the pipeline that reads the gold units;
retrievers.py never does.

Inputs: one or more folders written by retrievers.py or by the scripts that share
its format (retrievers_rerank.py), the questions file they were run on and the
graph file. No database and no model are needed. With several folders, their
configurations are measured
together, so that configurations of different runs can be compared.

Usage, from the project root:
    python experiments/evaluate_retrieval.py --retrieval DIR [DIR ...] --questions FILE
        --graph dataset/processed/gdpr_graph.json --out DIR

Writes to --out: summary.md (the tables), questions.csv (one row per question,
configuration and depth) and links.csv (one row per link, configuration and depth).
"""

import argparse
import csv
import hashlib
import json
import math
import os
from fractions import Fraction
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gdpr_structure import article_of, chapter_articles, clause_to_node  # noqa: E402
from retrievers import DEPTHS, KEEP_RANKING, reference_rows, seeds_for  # noqa: E402

MAIN = ("V", "G")
EXPLORATORY_PAIR = ("V-vec", "G-vec")   # exploratory, added after the first run
SECOND_ITERATION = ("V-rr", "G-rr")     # ranking reordered by the reranker
PAIRS = (MAIN, EXPLORATORY_PAIR, SECOND_ITERATION, ("V", "V-rr"), ("G", "G-rr"))
RANKINGS = ("vector", "fulltext", "hybrid")
OPTIONAL_RANKINGS = ("rerank",)
BINS = ((1, 5), (6, 10), (11, 20), (21, KEEP_RANKING))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- gold

class Structure:
    """Chunks under each node of the graph, from the graph file."""

    def __init__(self, graph_path, chunk_ids):
        with open(graph_path, encoding="utf-8") as f:
            graph = json.load(f)
        self.nodes = {n["id"] for n in graph["nodes"]}
        self.children = defaultdict(list)
        for e in graph["edges"]:
            if e["sub"] in ("hasPoint", "hasSubPoint"):
                self.children[e["source"]].append(e["target"])
        self.chunks = set(chunk_ids)

    def under(self, node, depth=0):
        found = {node} if node in self.chunks else set()
        if depth < 2:
            for child in self.children.get(node, []):
                found |= self.under(child, depth + 1)
        return found

    def resolve(self, provision):
        """'Art. 13' or 'Chapter V' -> the chunks under it; stops if there are none."""
        articles = chapter_articles(provision)
        nodes = sorted(articles) if articles else clause_to_node(provision)
        missing = [n for n in nodes if n not in self.nodes]
        chunks = set().union(*(self.under(n) for n in nodes)) if nodes else set()
        if not nodes or missing or not chunks:
            sys.exit(f"{provision!r} does not resolve to chunks of the graph "
                     f"(nodes {nodes}, missing {missing}).")
        return chunks


def read_questions(path, structure):
    """Gold units and links of each question, resolved to chunks."""
    import yaml
    with open(path, encoding="utf-8") as f:
        records = yaml.safe_load(f)
    questions = {}
    for q in records:
        units = {u: structure.resolve(u) for u in q["gold_units"]}
        links = []
        for i, link in enumerate(q["dependency_chain"], start=1):
            ends = []
            for end in (link["from"], link["to"]):
                if end in units:
                    ends.append({"name": end, "region": units[end], "units": [end]})
                    continue
                reached = link.get("reaches") or []
                reached = [reached] if isinstance(reached, str) else reached
                if not reached or any(u not in units for u in reached):
                    sys.exit(f"{q['id']}, link {i}: {end!r} is not a gold unit and "
                             f"'reaches' does not name gold units under it.")
                region = structure.resolve(end)
                if any(not units[u] <= region for u in reached):
                    sys.exit(f"{q['id']}, link {i}: a unit in 'reaches' is not under {end!r}.")
                ends.append({"name": end, "region": region, "units": reached})
            links.append({"n": i, "from": link["from"], "to": link["to"],
                          "type": link["type"], "direction": link["direction"],
                          "ends": ends})
        questions[q["id"]] = {"units": units, "links": links}
    return questions


def targets(end, units):
    return set().union(*(units[u] for u in end["units"]))


# ---------------------------------------------------------------- measures

def reachable(link, units, rows_by_seed):
    """A reference usable by the expansion of G (main configuration) leads from a chunk under one end to a
    gold chunk of the other."""
    a, b = link["ends"]
    for start, goal in ((a, b), (b, a)):
        aim = targets(goal, units)
        for seed in start["region"]:
            if rows_by_seed.get(seed, set()) & aim:
                return True
    return False


def followed(link, units, expansion):
    """An expansion chunk is a gold chunk of one end and a seed that reached it lies
    under the other. Runs before 15 October 2026 record one seed per chunk."""
    a, b = link["ends"]
    for start, goal in ((a, b), (b, a)):
        aim = targets(goal, units)
        if any(e["chunk"] in aim and any(seed in start["region"]
                                         for seed in e.get("seeds", [e["seed"]]))
               for e in expansion):
            return True
    return False


CASES = {1: "no seed under either end", 2: "followed by the expansion",
         3: "covered without the expansion", 4: "seed present, other end missed"}


def diagnose(link, units, seeds, expansion, covered):
    """Where a link is lost in G: the case, and the end holding a seed."""
    a, b = link["ends"]
    ends = [name for name, end in (("from", a), ("to", b)) if seeds & end["region"]]
    seed_end = "both" if len(ends) == 2 else (ends[0] if ends else "none")
    if not ends:
        return 1, seed_end
    if followed(link, units, expansion):
        return 2, seed_end
    return (3 if covered else 4), seed_end


def sign_test(better, worse):
    """Exact two-sided sign test over the questions that differ."""
    n = better + worse
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(better, worse) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def permutation_test(differences):
    """Exact two-sided paired permutation test of the mean difference.

    Under the null hypothesis each question's difference is as likely to be
    positive as negative, independently of the others. The p-value is the share
    of the 2^k sign assignments of the k nonzero differences whose sum is at
    least as large in absolute value as the observed one. Questions with no
    difference do not change the sum and are left out. The distribution of the
    sum is built exactly, one question at a time, on fractions: no random draws
    and no rounding in the comparison."""
    nonzero = [d for d in differences if abs(d) > 1e-12]
    if not nonzero:
        return 1.0
    values = []
    for d in nonzero:
        f = Fraction(d).limit_denominator(10 ** 6)
        if abs(float(f) - d) > 1e-12:
            sys.exit(f"Permutation test: the difference {d!r} is not a fraction "
                     "with a small denominator.")
        values.append(f)
    observed = abs(sum(values))
    counts = {Fraction(0): 1}          # signed sum -> number of assignments
    for v in values:
        following = defaultdict(int)
        for s, c in counts.items():
            following[s + v] += c
            following[s - v] += c
        counts = following
    return sum(c for s, c in counts.items() if abs(s) >= observed) / 2 ** len(values)


def best_rank(chunks, ranking):
    """Best position of one of the chunks in a ranking, or None beyond the saved part."""
    positions = [i for i, c in enumerate(ranking, start=1) if c in chunks]
    return min(positions) if positions else None


def rank_bin(rank):
    for low, high in BINS:
        if rank is not None and low <= rank <= high:
            return f"{low}-{high}"
    return f"beyond {KEEP_RANKING}"


def measure(question, result):
    """Measures of one configuration at one depth."""
    units, links = question["units"], question["links"]
    retrieved = {c["chunk"] for c in result["chunks"]}
    found = {u: bool(chunks & retrieved) for u, chunks in units.items()}
    parents = {u: f"{len(chunks & retrieved)}/{len(chunks)}"
               for u, chunks in units.items() if len(chunks) > 1}
    expansion = [c for c in result["chunks"] if c["origin"] == "expansion"]
    seeds = [c["chunk"] for c in result["chunks"] if c["origin"] == "ranking"]
    seed_articles = {article_of(s) for s in seeds}
    is_g = "seeds" in result
    out = {
        "chunks": " ".join(c["chunk"] + (f"<{c['seed']}" if c["origin"] == "expansion" else "")
                           for c in result["chunks"]),
        "units": len(units), "retrieved": sum(found.values()),
        "recall": sum(found.values()) / len(units),
        "missed": "; ".join(u for u, ok in found.items() if not ok),
        "parent_points": "; ".join(f"{u}: {p}" for u, p in parents.items()),
        "expansion": len(expansion) if "seeds" in result else "",
        "internal": (sum(article_of(e["chunk"]) in seed_articles for e in expansion)
                     if "seeds" in result else ""),
        "references_available": result.get("references_available", ""),
    }
    link_rows = []
    for link in links:
        a, b = link["ends"]
        covered = all(found[u] for end in (a, b) for u in end["units"])
        row = {"covered": covered,
               "followed": followed(link, units, expansion) if is_g else "",
               "case": "", "seed_end": ""}
        if is_g:
            row["case"], row["seed_end"] = diagnose(link, units, set(seeds), expansion,
                                                    covered)
        link_rows.append(row)
    out["links_followed"] = (sum(r["followed"] for r in link_rows)
                             if "seeds" in result else "")
    return out, link_rows


# ---------------------------------------------------------------- report

def pct(values):
    return f"{100 * statistics.mean(values):.1f}" if values else "n/a"


def table(title, header, rows):
    lines = [f"### {title}", "", "| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def report(qrows, lrows, reach, ranks, configs, manifests, questions_path, rankings_used):
    names = list(configs)
    present = lambda pair: all(n in configs for n in pair)  # noqa: E731
    by = defaultdict(list)
    for r in qrows:
        by[(r["config"], r["k"])].append(r)
    lby = defaultdict(list)
    for r in lrows:
        lby[(r["config"], r["k"])].append(r)

    if len(manifests) == 1:
        manifest = manifests[0][1]
        runs = (f"Retrieval run: commit `{manifest['git_commit']}`, "
                f"{manifest['created_utc']}.\n")
    else:
        runs = "Retrieval runs: " + "; ".join(
            f"`{os.path.basename(os.path.normpath(folder))}`, commit `{m['git_commit']}`, "
            f"{m['created_utc']}" for folder, m in manifests) + ".\n"
    parts = [
        "# Retrieval measures\n",
        f"Questions: `{os.path.basename(questions_path)}`, "
        f"{len({r['id'] for r in qrows})} questions, "
        f"SHA-256 `{manifests[0][1]['questions_sha256']}`. " + runs,
        "Recall is the mean over questions of the share of gold units retrieved. "
        "A link is covered when every gold unit at both its ends is retrieved.\n",
    ]
    parts.append(table(
        "Recall (%)", ["Configuration"] + [f"k = {k}" for k in DEPTHS],
        [[n] + [pct([r["recall"] for r in by[(n, k)]]) for k in DEPTHS] for n in names]))
    parts.append(table(
        "Links covered (%)", ["Configuration"] + [f"k = {k}" for k in DEPTHS],
        [[n] + [pct([r["covered"] for r in lby[(n, k)]]) for k in DEPTHS] for n in names]))

    def stratified(pair, label):
        out = []
        for field in ("type", "direction"):
            values = sorted({r[field] for r in lrows})
            rows = []
            for v in values:
                count = len([1 for r in lby[(names[0], DEPTHS[0])] if r[field] == v])
                reach_v = [x["reachable"] for x in reach if x[field] == v]
                rows.append([v, count, pct(reach_v)] + [
                    pct([r["covered"] for r in lby[(n, k)] if r[field] == v])
                    for n in pair for k in DEPTHS])
            out.append(table(
                f"Links covered by {field} (%), {label}",
                [field.capitalize(), "Links", "Reachable"] +
                [f"{n} k={k}" for n in pair for k in DEPTHS], rows))
        sizes = sorted({r["units"] for r in qrows})
        out.append(table(
            f"Recall by number of gold units (%), {label}",
            ["Units", "Questions"] + [f"{n} k={k}" for n in pair for k in DEPTHS],
            [[s, len([1 for r in by[(names[0], DEPTHS[0])] if r["units"] == s])] +
             [pct([r["recall"] for r in by[(n, k)] if r["units"] == s])
              for n in pair for k in DEPTHS] for s in sizes]))
        return out

    if present(MAIN):
        parts += stratified(MAIN, "main configurations")

    g_names = [n for n in names if configs[n]["kind"] == "G"]
    rows = []
    for n in g_names:
        for k in DEPTHS:
            rs, ls = by[(n, k)], lby[(n, k)]
            rows.append([n, k, f"{statistics.mean(r['expansion'] for r in rs):.1f}",
                         f"{statistics.mean(r['references_available'] for r in rs):.1f}",
                         f"{statistics.mean(r['internal'] for r in rs):.1f}",
                         f"{sum(r['followed'] for r in ls)}/{len(ls)}"])
    parts.append(table(
        "Expansion (means per question; links followed over all links)",
        ["Configuration", "k", "Places used", "References available",
         "In the article of a seed", "Links followed"], rows))

    def diagnosis(config):
        rows_c = [r for r in lrows if r["config"] == config]
        out, rows = [], []
        for kind, select in (("with an edge", lambda r: r["type"] != "implicit"),
                             ("implicit", lambda r: r["type"] == "implicit")):
            for case, label in CASES.items():
                rows.append([kind, f"{case}. {label}"] + [
                    sum(1 for r in rows_c if r["k"] == k and select(r) and r["case"] == case)
                    for k in DEPTHS])
        out.append(table("Where links are lost", ["Links", "Case"] +
                         [f"k = {k}" for k in DEPTHS], rows))
        for field in ("type", "direction"):
            values = sorted({r[field] for r in rows_c if r["type"] != "implicit"})
            rows = [[v, sum(1 for r in rows_c if r["k"] == 10 and r[field] == v)] +
                    [sum(1 for r in rows_c if r["k"] == 10 and r[field] == v
                         and r["case"] == c) for c in CASES] for v in values]
            out.append(table(f"Cases by {field}, links with an edge, k = 10",
                             [field.capitalize(), "Links"] + [f"Case {c}" for c in CASES],
                             rows))
        ends = ("from", "to", "both")
        rows = [[f"{c}. {CASES[c]}"] +
                [sum(1 for r in rows_c if r["k"] == 10 and r["type"] != "implicit"
                     and r["case"] == c and r["seed_end"] == e) for e in ends]
                for c in (2, 3, 4)]
        out.append(table("End holding a seed, links with an edge, k = 10",
                         ["Case", "First end only", "Second end only", "Both"], rows))
        return out

    labels = [rank_bin(low) for low, _ in BINS] + [rank_bin(None)]

    def lost_positions(config):
        lost = [r for r in lrows if r["config"] == config and r["k"] == 10
                and r["type"] != "implicit" and r["case"] == 1]
        return table(
            f"Links with an edge in case 1, {config} at k = 10 ({len(lost)} links): best "
            "position of a chunk under either end",
            ["Position"] + [r.capitalize() for r in rankings_used],
            [[label] + [sum(1 for x in lost if rank_bin(x[f"nearest_{r}"] or None) == label)
                        for r in rankings_used] for label in labels])

    if present(MAIN):
        parts.append(
            "## Diagnosis of the links, main G configuration\n\n"
            "Added after the first run on the evaluation questions. "
            "A seed lies under an end when it is a chunk under the provision recorded "
            "there.\n")
        parts += diagnosis("G")

    parts.append(
        "## Position of the gold units in the rankings\n\n"
        "Added after the first run on the evaluation questions. "
        f"The first {KEEP_RANKING} chunks of each ranking are saved; a unit not among "
        f"them, or without any full-text match, is counted beyond {KEEP_RANKING}. A "
        "gold paragraph with points takes the best position of its points.\n")
    parts.append(table(
        f"Best position of each gold unit ({len(ranks)} units)",
        ["Position"] + [r.capitalize() for r in rankings_used],
        [[label] + [sum(1 for u in ranks if rank_bin(u[r]) == label) for r in rankings_used]
         for label in labels]))
    if present(MAIN):
        parts.append(lost_positions("G"))

    if all(n in configs for n in EXPLORATORY_PAIR):
        parts.append(
            "## Exploratory E1: G built on the vector ranking\n\n"
            "Decided after the first run on the evaluation questions. "
            "G-vec takes its seeds and its fill from the vector ranking; it is "
            "compared with V-vec, which takes its k chunks from the same ranking.\n")
        parts += stratified(EXPLORATORY_PAIR, "V-vec and G-vec")
        parts += diagnosis(EXPLORATORY_PAIR[1])
        parts.append(lost_positions(EXPLORATORY_PAIR[1]))

    def paired(first, second, k):
        a = {r["id"]: r["recall"] for r in by[(first, k)]}
        b = {r["id"]: r["recall"] for r in by[(second, k)]}
        better = sum(1 for q in a if b[q] > a[q])
        worse = sum(1 for q in a if b[q] < a[q])
        differences = [b[q] - a[q] for q in a]
        return a, better, worse, differences

    if present(MAIN):
        pairs = [MAIN] + ([EXPLORATORY_PAIR] if present(EXPLORATORY_PAIR) else [])
        rows = []
        for first, second in pairs:
            for k in DEPTHS:
                a, better, worse, differences = paired(first, second, k)
                mean = statistics.mean(differences)
                rows.append([f"{second} against {first}", k, better,
                             len(a) - better - worse, worse, f"{100 * mean:+.1f}",
                             f"{sign_test(better, worse):.3f}"])
        parts.append(
            "## Paired comparison of recall per question\n\n"
            "Added after the first run on the evaluation questions. "
            "For each question, whether the second configuration retrieves a larger, equal "
            "or smaller share of its gold units than the first; exact two-sided sign test "
            "over the questions that differ. No correction for the number of tests; the "
            "comparison of V-vec and G-vec is exploratory.\n")
        parts.append(table("Recall per question",
                           ["Comparison", "k", "Better", "Equal", "Worse",
                            "Mean difference (points)", "Sign test p"], rows))

        n_reach = sum(x["reachable"] for x in reach)
        parts.append(f"Reachability, main G configuration: {n_reach} of {len(reach)} links "
                     "have a reference usable by the expansion from a chunk under one end to a gold chunk of "
                     "the other. A ceiling for the links G can follow, descriptive only.\n")

    if present(SECOND_ITERATION):
        parts.append(
            "## Second iteration: ranking reordered by the reranker\n\n"
            "Added on 17 October 2026, after the first run on the evaluation questions. "
            "V-rr takes its k chunks from the ranking of the reranker; G-rr takes its "
            "seeds and its fill from it, with the expansion of G unchanged.\n")
        parts += stratified(SECOND_ITERATION, "V-rr and G-rr")
        parts += diagnosis(SECOND_ITERATION[1])
        parts.append(lost_positions(SECOND_ITERATION[1]))

    rows = []
    for first, second in (p for p in PAIRS if present(p)):
        for k in DEPTHS:
            a, better, worse, differences = paired(first, second, k)
            rows.append([f"{second} against {first}", k, better, len(a) - better - worse,
                         worse, f"{100 * statistics.mean(differences):+.1f}",
                         f"{sign_test(better, worse):.3f}",
                         f"{permutation_test(differences):.6f}"])
    parts.append(
        "## Paired comparison of recall per question, with a permutation test\n\n"
        "Added on 17 October 2026. The pairs available among V and G, V-vec and G-vec, "
        "V-rr and G-rr, V and V-rr, G and G-rr. Beside the sign test, an exact two-sided "
        "paired permutation test of the mean difference, over all sign assignments. "
        "No correction for the number of tests.\n")
    parts.append(table("Recall per question, sign and permutation tests",
                       ["Comparison", "k", "Better", "Equal", "Worse",
                        "Mean difference (points)", "Sign test p", "Permutation p"], rows))
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--retrieval", required=True, nargs="+",
                        help="one or more folders written by retrievers.py")
    parser.add_argument("--questions", required=True, help="questions file they were run on")
    parser.add_argument("--graph", required=True, help="graph file")
    parser.add_argument("--out", required=True, help="folder for the measures")
    parser.add_argument("--chunks", help="local folder of the chunks, when the one "
                        "recorded in the manifests is not available")
    args = parser.parse_args()

    manifests = []
    for folder in args.retrieval:
        with open(os.path.join(folder, "manifest.json"), encoding="utf-8") as f:
            manifests.append((folder, json.load(f)))
    if os.path.exists(os.path.join(args.out, "summary.md")):
        sys.exit(f"{args.out} already holds measures; choose another folder.")

    with open(os.path.join(args.chunks or manifests[0][1]["chunks_dir"], "chunks.jsonl"),
              encoding="utf-8") as f:
        chunk_ids = sorted(json.loads(line)["id"] for line in f)
    structure = Structure(args.graph, chunk_ids)
    questions = read_questions(args.questions, structure)

    configs, merged, order = {}, {}, []
    for folder, manifest in manifests:
        with open(os.path.join(folder, "retrieval.jsonl"), encoding="utf-8") as f:
            run_records = [json.loads(line) for line in f]
        if sorted(r["id"] for r in run_records) != sorted(questions):
            sys.exit(f"{folder}: the questions in the retrieval output differ from those "
                     "in the file.")
        if any(set(r["results"]) != set(manifest["configs"]) for r in run_records):
            sys.exit(f"{folder}: the configurations in the retrieval output differ from "
                     "its manifest.")
        for name, config in manifest["configs"].items():
            if name in configs:
                sys.exit(f"Configuration {name} appears in more than one run.")
            configs[name] = config
        for r in run_records:
            if r["id"] not in merged:
                merged[r["id"]] = {"id": r["id"], "results": {}, "rankings": {}}
                order.append(r["id"])
            merged[r["id"]]["results"].update(r["results"])
            for name, ranking in r["rankings"].items():
                if merged[r["id"]]["rankings"].get(name, ranking) != ranking:
                    sys.exit(f"{r['id']}: the {name} ranking differs between runs.")
                merged[r["id"]]["rankings"][name] = ranking
    records = [merged[i] for i in order]
    rankings_used = RANKINGS + tuple(
        r for r in OPTIONAL_RANKINGS if all(r in rec["rankings"] for rec in records))
    for name, config in configs.items():
        if config["kind"] == "G" and config.get("ranking", "hybrid") not in rankings_used:
            sys.exit(f"{name}: its ranking {config.get('ranking')!r} is not saved.")

    rows_by_seed = defaultdict(set)
    for row in reference_rows(args.graph, chunk_ids):
        rows_by_seed[row[0]].add(row[6])

    qrows, lrows, reach, ranks = [], [], [], []
    for rec in records:
        q = questions[rec["id"]]
        rankings = rec["rankings"]
        for name in ("vector", "hybrid") + rankings_used[len(RANKINGS):]:
            if len(rankings[name]) != KEEP_RANKING:
                sys.exit(f"{rec['id']}: the {name} ranking saved has {len(rankings[name])} "
                         f"chunks, not {KEEP_RANKING}.")
        for unit, chunks in q["units"].items():
            ranks.append({"id": rec["id"], "unit": unit,
                          **{r: best_rank(chunks, rankings[r]) for r in rankings_used}})
        nearest = {}
        for link in q["links"]:
            region = link["ends"][0]["region"] | link["ends"][1]["region"]
            nearest[link["n"]] = {f"nearest_{r}": best_rank(region, rankings[r]) or ""
                                  for r in rankings_used}
        for link in q["links"]:
            reach.append({"id": rec["id"], "link": link["n"], "type": link["type"],
                          "direction": link["direction"],
                          "reachable": reachable(link, q["units"], rows_by_seed)})
        for name in configs:
            for k in DEPTHS:
                out, links = measure(q, rec["results"][name][str(k)])
                qrows.append({"id": rec["id"], "config": name, "k": k, **out})
                for link, lr in zip(q["links"], links):
                    lrows.append({"id": rec["id"], "link": link["n"], "from": link["from"],
                                  "to": link["to"], "type": link["type"],
                                  "direction": link["direction"], "config": name, "k": k,
                                  **lr, **nearest[link["n"]]})

    os.makedirs(args.out, exist_ok=True)
    for name, rows in (("questions.csv", qrows), ("links.csv", lrows)):
        with open(os.path.join(args.out, name), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for name, config in configs.items():
        if config["kind"] != "G":
            continue
        seeds_10 = seeds_for(config["share"], 10)
        column = f"nearest_{config.get('ranking', 'hybrid')}"
        if any(r[column] != "" and r[column] <= seeds_10
               for r in lrows if r["config"] == name and r["k"] == 10 and r["case"] == 1):
            sys.exit(f"{name}: a link in case 1 has a chunk among the seeds; "
                     "the diagnosis is inconsistent.")
    summary = report(qrows, lrows, reach, ranks, configs, manifests, args.questions,
                     rankings_used)
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary)
    print(summary)
    print(f"Written to {args.out}: summary.md, questions.csv, links.csv")


if __name__ == "__main__":
    main()