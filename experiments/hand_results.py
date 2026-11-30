"""Results on the final answers, from the grading by hand.

Reads the two sheets graded by hand (117 answers of Gemma 4 E4B, reasoning on, conditions
closed, V-rr15 and G-rr15), the key that maps each code to its question and condition,
the reference parts and the final retrieval, and writes to --out:
  0. the retrieval of the final configuration, G-rr15 against V-rr15 per question:
     recall (partial-match and full-match rule) and links covered, with sign and
     permutation tests, and complete contexts with the exact McNemar test, with
     bootstrap intervals as in section 2;
  1. per condition: the four outcomes (Correct, Partial, Incorrect, No conclusion), the
     mean share of required parts stated (parts judged on contradiction left out; none
     stated when the answer reaches no conclusion), the parts contradicted and the
     answers with an erroneous claim; and how the parts contradicted are spread over
     the questions;
  2. paired comparisons per question, G-rr15 against V-rr15, V-rr15 against closed and
     G-rr15 against closed: outcome better, equal or worse with an exact two-sided sign
     test; mean difference of the share of required parts stated with a two-sided
     paired permutation test; answers with an erroneous claim in one condition only,
     with an exact sign test; 95% percentile bootstrap intervals (R = 10,000, seed
     20261110) of the mean differences of the share and of the erroneous claims;
  3. per part, descriptive: for each pair, the required parts stated in both, in the
     first only, in the second only, in neither, and the parts contradicted;
  4. G-rr15 against V-rr15 by what the two contexts hold: questions where the context
     of G-rr15 holds a gold unit that of V-rr15 lacks, the reverse, both, neither;
  5. outcome by whether the context holds every gold unit, for V-rr15 and G-rr15, under
     the partial-match rule (a paragraph with points counts if any point is in the
     context) and the full-match rule (every chunk under the unit);
  6. one row per question: outcomes, shares, gold units in each context;
  7. with --link-parts: the use of the links in the answers. Each link of the dependency
     chains is mapped, in the file given, to the parts of the reference answer that
     express it; a link is counted as used by an answer, as an operational indicator,
     when every part mapped to it is stated. The indicator records what the answer
     expresses, not whether the generator combined the two provisions in producing it.
     For each condition, the links used, and for V-rr15 and G-rr15 the direct links
     used crossed with the direct links covered by the context (covered and used,
     covered only, used only, neither); by type of link; and G-rr15 against V-rr15,
     link by link. Links with no part mapped are counted and left out. For robustness
     the counts are repeated with a link used when any of its parts is stated, on the
     links whose mapping is direct only, and, with --answers, when its parts are stated
     and the answer cites each of its ends: a citation counts for an end only if every
     chunk it designates lies under that end, so that a citation at the level of the
     end or below it counts, and one above it (Art. 6(1) for an end at Art. 6(1)(f))
     does not;
  8. with --answers: the fields SUFFICIENT and SOURCE of the answers with context, which
     are statements of the generator about its own answer, set against what the data
     show. SUFFICIENT against complete context (both rules) and against the outcome;
     SOURCE against a non-empty OTHER PROVISIONS and against direct links used but not
     covered by the context; one row per answer. Each field is read from its first
     line: SUFFICIENT by its first word (yes, partly, no), provided no other of the
     three appears before a colon ("partly or no: ..." is other), SOURCE by its opening
     words ("provisions only", "provisions and own knowledge"); any other value is
     counted as other, an empty or absent field as missing, and both are listed with
     their text. Descriptive only.

Gold units are matched to the context by the functions of evaluate_retrieval.py. Before
anything is computed, the sheets are checked against the key and the parts: every code
once, every part with one valid label, the text and mark of every part as in
reference_parts.yaml. The script prints only counts; the tables are written only to the
file given with --out.

Usage, from the project root:
    python experiments/hand_results.py --sheets outputs/blind_final
        --key outputs/blind_final/final_key.csv
        --questions questions/questions.yaml --parts questions/reference_parts.yaml
        --retrieval outputs/retrieval_final --chunks outputs/chunks_v1
        --graph dataset/processed/gdpr_graph.json --out outputs/hand_results.md
    with the use of the links (sections 7 and 8), add:
        --link-parts questions/link_parts.yaml --answers outputs/generation_final_on
"""

import argparse
import collections
import csv
import json
import os
import random
import re
import statistics
import sys

import yaml
from openpyxl import load_workbook

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_retrieval as er  # noqa: E402

CONDITIONS = ("closed", "V-rr15", "G-rr15")
WITH_CONTEXT = ("V-rr15", "G-rr15")
PAIRS = (("V-rr15", "G-rr15"), ("closed", "V-rr15"), ("closed", "G-rr15"))  # second tested
MODE = "on"
K = "15"
SAMPLE = "final"
LABELS = ("stated", "not stated", "contradicted")
OUTCOMES = ("Correct", "Partial", "Incorrect", "No conclusion")
RANK = {"Correct": 2, "Partial": 1, "Incorrect": 0, "No conclusion": 0}
SUFFICIENT_VALUES = ("yes", "partly", "no")                      # as the prompt asks
SOURCE_VALUES = ("provisions only", "provisions and own knowledge")
BOOT_R = 10_000            # bootstrap resamples
BOOT_SEED = 20261110       # seed of the intervals of the retrieval results


def clean(x):
    return x.strip() if isinstance(x, str) else x


# ---------------------------------------------------------------- inputs

def read_key(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    key = {r["code"]: (r["question"], r["condition"], r["thinking_mode"]) for r in rows}
    if len(key) != len(rows):
        sys.exit("A code appears twice in the key.")
    return key


def read_sheet(path):
    ws = load_workbook(path, read_only=True)["grades"]
    rows = list(ws.iter_rows(values_only=True))
    return [dict(zip(rows[0], r)) for r in rows[1:] if any(v is not None for v in r)]


def read_grades(sheets, key, parts):
    """Labels, conclusion and erroneous claim of each answer, checked as the docstring says."""
    p1, p2 = read_sheet(os.path.join(sheets, f"{SAMPLE}_pass1.xlsx")), \
        read_sheet(os.path.join(sheets, f"{SAMPLE}_pass2.xlsx"))
    graded = collections.defaultdict(lambda: {"labels": {}, "conclusion": None})
    for r in p1:
        code, q, item, grade = r["code"], r["question"], clean(r["item"]), clean(r["grade"])
        if code not in key or key[code][0] != q:
            sys.exit(f"Pass 1, {code} {q}: not in the key, or another question.")
        g = graded[code]
        if item == "conclusion":
            if grade not in ("yes", "no") or g["conclusion"] is not None:
                sys.exit(f"Pass 1, {code}: conclusion {grade!r}, or given twice.")
            g["conclusion"] = grade
            continue
        i = int(item.split()[1])
        p = parts[q]
        if not 1 <= i <= len(p["parts"]) or i in g["labels"]:
            sys.exit(f"Pass 1, {code}: {item} out of range or given twice.")
        if clean(r["text"]) != str(p["parts"][i - 1]).strip() or \
                (clean(r["judged on contradiction"]) == "yes") != (i in (p.get("contradiction_only") or [])):
            sys.exit(f"Pass 1, {code}: the text or mark of {item} differs from reference_parts.yaml.")
        if grade not in LABELS:
            sys.exit(f"Pass 1, {code}: {item} graded {grade!r}.")
        g["labels"][i] = grade
    erroneous = {}
    for r in p2:
        code, grade = r["code"], clean(r["grade"])
        if code not in key or key[code][0] != r["question"] or grade not in ("yes", "no") \
                or code in erroneous:
            sys.exit(f"Pass 2, {code}: not in the key, another question, grade {grade!r}, or twice.")
        erroneous[code] = grade == "yes"
    if set(graded) != set(key) or set(erroneous) != set(key):
        sys.exit("The codes of the sheets are not those of the key.")
    answers = {}
    for code, (q, c, m) in key.items():
        g = graded[code]
        n = len(parts[q]["parts"])
        if g["conclusion"] is None or len(g["labels"]) != n:
            sys.exit(f"{code}: {len(g['labels'])} labels for {n} parts, or no conclusion.")
        if m != MODE or c not in CONDITIONS or (q, c) in answers:
            sys.exit(f"{code}: {q} {c} {m}, not expected or given twice.")
        marked = set(parts[q].get("contradiction_only") or [])
        required = [i for i in range(1, n + 1) if i not in marked]
        if not required:
            sys.exit(f"{q}: every part is judged on contradiction; no required part.")
        stated = sum(g["labels"][i] == "stated" for i in required)
        answers[(q, c)] = {
            "labels": g["labels"], "required": required,
            "outcome": outcome(g["labels"], marked, g["conclusion"]),
            "share": 0.0 if g["conclusion"] == "no" else stated / len(required),
            "contradicted": sum(v == "contradicted" for v in g["labels"].values()),
            "erroneous": erroneous[code]}
    return answers


def outcome(labels, marked, conclusion):
    """The outcome of an answer, first rule that applies; labels indexed from 1."""
    if conclusion == "no":
        return "No conclusion"
    required = [k for k in labels if k not in marked]
    if any(v == "contradicted" for v in labels.values()) or \
            not any(labels[k] == "stated" for k in required):
        return "Incorrect"
    if all(v == "stated" for v in labels.values()):
        return "Correct"
    return "Partial"


def resolver(structure):
    """A function from a cited provision to the chunks under it, None if it does not resolve."""
    cache = {}

    def resolve(text):
        if text not in cache:
            chunks = None
            try:
                articles = er.chapter_articles(text)
                nodes = sorted(articles) if articles else er.clause_to_node(text)
                if nodes and all(n in structure.nodes for n in nodes):
                    chunks = set().union(*(structure.under(n) for n in nodes)) or None
            except Exception:      # an unparsable citation is counted, not hidden
                chunks = None
            cache[text] = chunks
        return cache[text]
    return resolve


def first_words(value):
    """The words of the first line of a field, lower case, punctuation removed."""
    return re.sub(r"[^a-z ]+", " ", str(value).strip().split("\n")[0].lower()).split()


def sufficient_value(value):
    """The first word, if it is yes, partly or no and no other of the three appears in
    the first line before a colon ("partly or no: ..." is other)."""
    if value is None or not str(value).strip():
        return "missing"
    w = first_words(str(value).strip().split("\n")[0].split(":")[0])
    named = {x for x in w if x in SUFFICIENT_VALUES}
    return w[0] if w and w[0] in SUFFICIENT_VALUES and len(named) == 1 else "other"


def source_value(value):
    if value is None or not str(value).strip():
        return "missing"
    text = " ".join(first_words(value))
    for s in sorted(SOURCE_VALUES, key=len, reverse=True):
        if text == s or text.startswith(s + " "):
            return s
    return "other"


def read_citations(answers_dir, structure):
    """The chunks each answer cites, from the answers graded; and, for the answers with
    context, the fields SUFFICIENT, SOURCE and whether OTHER PROVISIONS is empty."""
    path = os.path.join(answers_dir, "answers.jsonl")
    resolve = resolver(structure)
    cited, unresolved, reports = {}, [], {}
    with open(path, encoding="utf-8") as f:
        for r in (json.loads(line) for line in f if line.strip()):
            closed = r["condition"] == "closed"
            if not closed:
                reports[(r["id"], r["condition"])] = {
                    "sufficient": sufficient_value(r.get("sufficient")),
                    "source": source_value(r.get("source")),
                    "sufficient_text": r.get("sufficient"), "source_text": r.get("source"),
                    "other": bool(r.get("other_provisions"))}
            entries = list(r.get("other_provisions") or [])
            entries += list(r.get("provisions") or []) if closed else \
                list(r.get("provisions_unmapped") or [])
            # one set of chunks per citation: a label stands for its chunk alone
            citations = [] if closed else [{c} for c in (r.get("provisions") or [])]
            for e in entries:
                got = resolve(e)
                if got is None:
                    unresolved.append((r["id"], r["condition"], e))
                else:
                    citations.append(set(got))
            cited[(r["id"], r["condition"])] = citations
    return cited, unresolved, reports


def contexts(folder, questions_path, chunks_dir, graph):
    """Gold units of each question in the context of each condition with provisions."""
    with open(os.path.join(chunks_dir, "chunks.jsonl"), encoding="utf-8") as f:
        chunk_ids = sorted(json.loads(line)["id"] for line in f if line.strip())
    structure = er.Structure(graph, chunk_ids)
    gold = er.read_questions(questions_path, structure)
    found = {}
    with open(os.path.join(folder, "retrieval.jsonl"), encoding="utf-8") as f:
        for rec in (json.loads(line) for line in f if line.strip()):
            for c in WITH_CONTEXT:
                ctx = {x["chunk"] for x in rec["results"][c][K]["chunks"]}
                if len(ctx) != int(K):
                    sys.exit(f"{folder}, {rec['id']} {c}: {len(ctx)} distinct chunks, not {K}.")
                units = gold[rec["id"]]["units"]
                hit = {u for u, ch in units.items() if ch & ctx}
                links = gold[rec["id"]]["links"]
                found[(rec["id"], c)] = {
                    "covered": [all(u in hit for end in l["ends"] for u in end["units"])
                                for l in links],
                    "covered_strict": [all(units[u] <= ctx for end in l["ends"] for u in end["units"])
                                       for l in links],                                
                    "units": hit,
                    "recall": len(hit) / len(units),
                    "recall_strict": sum(ch <= ctx for ch in units.values()) / len(units),
                    "complete": all(ch & ctx for ch in units.values()),
                    "complete_strict": all(ch <= ctx for ch in units.values()),
                    "links": sum(all(u in hit for end in l["ends"] for u in end["units"])
                                 for l in links),
                    "links_strict": sum(all(units[u] <= ctx for end in l["ends"]
                                            for u in end["units"]) for l in links),
                    "n_links": len(links), "n_units": len(units),
                    "order": [x["chunk"] for x in rec["results"][c][K]["chunks"]]}
    if set(found) != {(q, c) for q in gold for c in WITH_CONTEXT}:
        sys.exit(f"{folder} does not hold {' and '.join(WITH_CONTEXT)} for every question.")
    return found, gold, structure


def read_link_parts(path, gold, parts):
    """The parts of the reference answer mapped to each link, checked against the chains
    and the parts."""
    with open(path, encoding="utf-8") as f:
        mapping = yaml.safe_load(f)
    if set(mapping) != set(gold):
        sys.exit(f"{path}: the questions are not those of the questions file.")
    out = {}
    for q, rows in mapping.items():
        links = gold[q]["links"]
        if len(rows) != len(links):
            sys.exit(f"{path}, {q}: {len(rows)} links, the chain has {len(links)}.")
        marked = set(parts[q].get("contradiction_only") or [])
        n = len(parts[q]["parts"])
        for i, (row, link) in enumerate(zip(rows, links), start=1):
            if row["link"] != i or row["from"] != link["from"] or row["to"] != link["to"]:
                sys.exit(f"{path}, {q}, link {i}: {row['from']} -> {row['to']} is not "
                         f"{link['from']} -> {link['to']} of the chain.")
            mapped = row.get("parts")
            if mapped is not None and (not mapped or any(
                    not isinstance(p, int) or not 1 <= p <= n or p in marked for p in mapped)):
                sys.exit(f"{path}, {q}, link {i}: parts {mapped} out of range or judged on "
                         "contradiction.")
            strength = row.get("strength")
            if mapped is not None and strength not in ("direct", "indirect"):
                sys.exit(f"{path}, {q}, link {i}: strength {strength!r}, not direct or indirect.")
            out[(q, i)] = {"parts": mapped, "type": link["type"], "strength": strength}
    return out


# ---------------------------------------------------------------- tables

def pct(x):
    return f"{100 * x:.1f}"


def table(title, header, rows):
    return "\n".join([f"### {title}", "", "| " + " | ".join(header) + " |",
                      "|" + "---|" * len(header)] +
                     ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]) + "\n"


def compare(answers, qs, a, b):
    better = sum(RANK[answers[(q, b)]["outcome"]] > RANK[answers[(q, a)]["outcome"]] for q in qs)
    worse = sum(RANK[answers[(q, b)]["outcome"]] < RANK[answers[(q, a)]["outcome"]] for q in qs)
    diffs = [answers[(q, b)]["share"] - answers[(q, a)]["share"] for q in qs]
    return better, len(qs) - better - worse, worse, diffs


def interval(differences, scale):
    """95% percentile bootstrap interval of the mean difference: the questions are
    resampled with replacement BOOT_R times, each with its own difference, and the
    interval runs from the 0.025 to the 0.975 quantile of the means, times scale."""
    rng = random.Random(BOOT_SEED)
    n = len(differences)
    means = sorted(statistics.mean(rng.choices(differences, k=n)) for _ in range(BOOT_R))
    low, high = means[int(0.025 * BOOT_R)], means[int(0.975 * BOOT_R) - 1]
    return f"{scale * low:+.1f} to {scale * high:+.1f}"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sheets", required=True, help="folder written by draw_samples.py")
    p.add_argument("--key", required=True, help="final_key.csv, opened after grading")
    p.add_argument("--questions", required=True)
    p.add_argument("--parts", required=True)
    p.add_argument("--retrieval", required=True, help="outputs/retrieval_final")
    p.add_argument("--chunks", required=True)
    p.add_argument("--graph", required=True)
    p.add_argument("--link-parts", help="parts of the reference answer mapped to each link (YAML)")
    p.add_argument("--answers", help="with --link-parts: the folder of the answers graded")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; choose another file.")
    with open(a.questions, encoding="utf-8") as f:
        qids = sorted(q["id"] for q in yaml.safe_load(f))
    with open(a.parts, encoding="utf-8") as f:
        parts = yaml.safe_load(f)

    key = read_key(a.key)
    answers = read_grades(a.sheets, key, parts)
    if set(answers) != {(q, c) for q in qids for c in CONDITIONS}:
        sys.exit("The answers graded are not one per question and condition.")
    found, gold, structure = contexts(a.retrieval, a.questions, a.chunks, a.graph)
    link_parts = read_link_parts(a.link_parts, gold, parts) if a.link_parts else None
    if a.answers and not a.link_parts:
        sys.exit("--answers goes with --link-parts.")
    cited, unresolved, reports = (read_citations(a.answers, structure)
                                  if a.answers else (None, [], None))
    if cited is not None and set(cited) != set(answers):
        sys.exit("The answers file does not hold one answer per question and condition graded.")
    if reports is not None and set(reports) != {(q, c) for q in qids for c in WITH_CONTEXT}:
        sys.exit("The answers file does not hold one answer with context per question and condition.")

    out = ["# Results on the final answers, graded by hand\n",
           f"Gemma 4 E4B, reasoning {MODE}; {len(qids)} questions, {len(answers)} answers, "
           f"conditions {', '.join(CONDITIONS)}; context of {K} chunks. Graded by hand, blind "
           "to the condition. Required parts: those not judged on "
           "contradiction. Outcome ordered Correct, Partial, then Incorrect and No conclusion "
           "tied.\n"]

    # 0. retrieval of the final configuration, paired
    f, s = WITH_CONTEXT
    rows = []
    for name, field, scale in (("Recall, partial-match", "recall", 100), ("Recall, full-match", "recall_strict", 100),
                               ("Links covered, partial-match", "links", 1),
                               ("Links covered, full-match", "links_strict", 1)):
        d = [found[(q, s)][field] - found[(q, f)][field] for q in qids]
        better, worse = sum(x > 1e-12 for x in d), sum(x < -1e-12 for x in d)
        tot = (lambda c: f"{100 * statistics.mean(found[(q, c)][field] for q in qids):.1f}") \
            if scale == 100 else (lambda c: str(sum(found[(q, c)][field] for q in qids)))
        rows.append([name, tot(f), tot(s), better, len(qids) - better - worse, worse,
                     f"{er.sign_test(better, worse):.3f}", f"{scale * statistics.mean(d):+.2f}",
                     f"{er.permutation_test(d):.4f}",
                     interval(d, 100 if scale == 100 else len(qids))])
    for name, field in (("Complete context, partial-match", "complete"), ("Complete context, full-match",
                                                                  "complete_strict")):
        only_s = sum(found[(q, s)][field] and not found[(q, f)][field] for q in qids)
        only_f = sum(found[(q, f)][field] and not found[(q, s)][field] for q in qids)
        rows.append([name, sum(found[(q, f)][field] for q in qids),
                     sum(found[(q, s)][field] for q in qids), only_s,
                     len(qids) - only_s - only_f, only_f,
                     f"{er.sign_test(only_s, only_f):.3f}", "", "",
                     interval([int(found[(q, s)][field]) - int(found[(q, f)][field])
                               for q in qids], len(qids))])
    out.append("## 0. Retrieval of the final configuration\n\n"
               f"{s} against {f}, per question. Recall: mean over questions (%); links "
               f"covered: total over questions, of {sum(found[(q, f)]['n_links'] for q in qids)}; "
               "complete context: questions. Better, equal, worse: questions where the second "
               "is higher, equal, lower. Exact two-sided sign test over the questions that differ "
               "(for complete context, the exact McNemar test); two-sided paired permutation test "
               "of the mean difference (exact, over all sign assignments), in points for "
               f"recall, in links for links covered. 95% percentile bootstrap interval (R = "
               f"{BOOT_R:,}, seed {BOOT_SEED}), in points for recall and as a total over the "
               "questions for links covered and complete context. The configuration was chosen "
               "after measuring "
               "variants on these questions, so the differences are likely to be optimistic and "
               "the tests do not correct for that choice.\n")
    out.append(table(f"{s} against {f}", ["Measure", f, s, "Better", "Equal", "Worse",
                                         "Sign test p", "Mean difference", "Permutation p", "Interval (95%)"], rows))

    # 0b. where the gold units lie: the first 10 chunks, common to both, or the last 5
    def held(chunks, ctx, rule):
        return bool(chunks & ctx) if rule == "partial-match" else chunks <= ctx

    cats = ("first 10", "both", f"{f} only", f"{s} only", "neither")
    rows, detail = [], {}
    for rule in ("partial-match", "full-match"):
        n = dict.fromkeys(cats, 0)
        for q in qids:
            of, os_ = found[(q, f)]["order"], found[(q, s)]["order"]
            if set(of[:10]) != set(os_[:10]):
                sys.exit(f"{q}: the first 10 chunks of {f} and {s} differ.")
            top, cf, cs = set(of[:10]), set(of), set(os_)
            for u, ch in gold[q]["units"].items():
                if held(ch, top, rule):
                    cat = "first 10"
                else:
                    in_f, in_s = held(ch, cf, rule), held(ch, cs, rule)
                    cat = ("both" if in_f and in_s else f"{f} only" if in_f
                           else f"{s} only" if in_s else "neither")
                    detail.setdefault(q, {}).setdefault(rule, []).append(f"{u}: {cat}")
                n[cat] += 1
            if rule == "partial-match":       # must agree with the matching of section 0
                for c, ctx in ((f, cf), (s, cs)):
                    if {u for u, ch in gold[q]["units"].items() if held(ch, ctx, rule)} \
                            != found[(q, c)]["units"]:
                        sys.exit(f"{q} {c}: section 0b disagrees with section 0.")
        rows.append([rule] + [n[c] for c in cats] + [sum(n.values())])
    out.append("## 0b. Where the gold units lie\n\n"
               f"Each gold unit of each question, by where the contexts hold it: among the first "
               f"10 chunks, which the two contexts share; otherwise in the last 5 positions of "
               f"both, of {f} only, of {s} only, or of neither. Under the partial-match rule (any "
               "chunk under the unit) and the full-match rule (every chunk under the unit). "
               "Descriptive only.\n")
    out.append(table("Gold units by where they lie", ["Rule"] + list(cats) + ["Total"], rows))
    out.append(table("Gold units outside the first 10, per question",
                     ["Question", "Partial-match", "Full-match"],
                     [[q, "; ".join(detail[q].get("partial-match", [])) or "none",
                       "; ".join(detail[q].get("full-match", [])) or "none"]
                      for q in qids if q in detail]))

    # 0c. links covered, by type and direction
    groups = [("explicit", "forward"), ("explicit", "reverse"), ("internal", "forward"),
              ("internal", "reverse"), ("implicit", "none")]
    tally = {g: [0, 0, 0, 0, 0] for g in groups}     # links, first, second, second only, first only
    for q in qids:
        for i, l in enumerate(gold[q]["links"]):
            g = (l["type"], l["direction"] or "none")
            if g not in tally:
                sys.exit(f"{q}, link {i + 1}: type and direction {g} not expected.")
            in_f, in_s = found[(q, f)]["covered"][i], found[(q, s)]["covered"][i]
            for j, x in enumerate((True, in_f, in_s, in_s and not in_f, in_f and not in_s)):
                tally[g][j] += x
    total = [sum(tally[g][j] for g in groups) for j in range(5)]
    if total[1] != sum(found[(q, f)]["links"] for q in qids) or \
            total[2] != sum(found[(q, s)]["links"] for q in qids):
        sys.exit("Section 0c disagrees with section 0 on the links covered.")
    out.append("## 0c. Links covered, by type and direction\n\n"
               "A link is covered when every gold unit at both its ends is in the context "
               "(partial-match rule). Descriptive only: the groups are small.\n")
    out.append(table("Links covered by type and direction",
                     ["Type", "Direction", "Links", f"Covered, {f}", f"Covered, {s}",
                      f"{s} only", f"{f} only"],
                     [[t, d] + tally[(t, d)] for t, d in groups]
                     + [["all", ""] + total]))

    # 1. per condition
    rows = []
    for c in CONDITIONS:
        ans = [answers[(q, c)] for q in qids]
        err = sum(x["erroneous"] for x in ans)
        rows.append([c] + [sum(x["outcome"] == o for x in ans) for o in OUTCOMES] +
                    [pct(statistics.mean(x["share"] for x in ans)),
                     sum(x["contradicted"] for x in ans), f"{err} ({pct(err / len(ans))})"])
    out.append(table("1. Per condition", ["Condition"] + list(OUTCOMES) +
                     ["Required parts stated, mean (%)", "Parts contradicted",
                      "Erroneous claim (n, %)"], rows))
    rows = []
    for c in CONDITIONS:
        per_q = {q: answers[(q, c)]["contradicted"] for q in qids if answers[(q, c)]["contradicted"]}
        top = sorted(per_q.items(), key=lambda x: (-x[1], x[0]))
        rows.append([c, sum(per_q.values()), len(per_q), max(per_q.values(), default=0),
                     ", ".join(f"{q} ({n})" for q, n in top)])
    out.append(table("1b. Where the contradicted parts are", ["Condition", "Parts contradicted",
                                                            "Questions with one or more",
                                                            "Most in one question",
                                                            "Questions (parts contradicted)"],
                     rows))

    # 2. paired per question
    rows = []
    for f, s in PAIRS:
        better, equal, worse, diffs = compare(answers, qids, f, s)
        hi, lo = sum(x > 1e-12 for x in diffs), sum(x < -1e-12 for x in diffs)
        only_f = sum(answers[(q, f)]["erroneous"] and not answers[(q, s)]["erroneous"] for q in qids)
        only_s = sum(answers[(q, s)]["erroneous"] and not answers[(q, f)]["erroneous"] for q in qids)
        err = [int(answers[(q, s)]["erroneous"]) - int(answers[(q, f)]["erroneous"]) for q in qids]
        rows.append([f"{s} against {f}", better, equal, worse, f"{er.sign_test(better, worse):.3f}",
                     f"{hi}/{len(qids) - hi - lo}/{lo}",
                     f"{100 * statistics.mean(diffs):+.1f}", f"{er.permutation_test(diffs):.4f}",
                     interval(diffs, 100), only_f, only_s, f"{er.sign_test(only_s, only_f):.3f}",
                     f"{sum(err):+d}", interval(err, len(qids))])
    out.append("## 2. Paired comparisons per question\n\nExact two-sided sign test over the "
               "questions whose outcome differs; two-sided paired permutation test of the mean "
               "difference in the share of required parts stated (exact, over all sign assignments); "
               "for the erroneous claims, the exact sign test over the questions on which one "
               "condition only has one (the exact McNemar test); 95% percentile bootstrap "
               f"intervals of the mean differences (R = {BOOT_R:,}, seed {BOOT_SEED}), in points "
               "for the share and as a total over the questions for the erroneous claims. "
               f"No correction for the number of tests; with {len(qids)} questions "
               "the tests have little power.\n")
    out.append(table("Second against first", ["Comparison", "Better", "Equal", "Worse",
                                              "Sign test p", "Share higher/equal/lower", "Required parts stated, mean difference (points)",
                                              "Permutation p", "Interval (95%, points)", "Erroneous claim, first only",
                                              "Erroneous claim, second only", "Erroneous claim, sign test p", "Erroneous claim, difference (answers)",
                                              "Interval (95%, answers)"], rows))

    # 3. per part
    rows = []
    for f, s in PAIRS:
        n = collections.Counter()
        for q in qids:
            lf, ls = answers[(q, f)]["labels"], answers[(q, s)]["labels"]
            for i in answers[(q, f)]["required"]:
                n[(lf[i] == "stated", ls[i] == "stated")] += 1
            n["contradicted first"] += sum(v == "contradicted" for v in lf.values())
            n["contradicted second"] += sum(v == "contradicted" for v in ls.values())
        total = sum(v for k, v in n.items() if isinstance(k, tuple))
        rows.append([f"{s} against {f}", total, n[(True, True)], n[(True, False)],
                     n[(False, True)], n[(False, False)], n["contradicted first"],
                     n["contradicted second"]])
    out.append("## 3. Per part\n\nDescriptive: the parts of one question are not independent. "
               "Required parts only for stated; every part for contradicted.\n")
    out.append(table("Required parts, second against first",
                     ["Comparison", "Required parts", "Stated in both", "First only",
                      "Second only", "Neither", "Contradicted, first", "Contradicted, second"],
                     rows))

    # 4. by what the contexts hold
    f, s = PAIRS[0]
    groups = collections.defaultdict(list)
    for q in qids:
        gain = found[(q, s)]["units"] - found[(q, f)]["units"]
        loss = found[(q, f)]["units"] - found[(q, s)]["units"]
        groups[("both" if gain and loss else f"{s} holds a gold unit {f} lacks" if gain else
                f"{f} holds a gold unit {s} lacks" if loss else "same gold units")].append(q)
    rows = []
    for g in (f"{s} holds a gold unit {f} lacks", f"{f} holds a gold unit {s} lacks", "both",
              "same gold units"):
        qs = groups.get(g, [])
        if not qs:
            rows.append([g, 0, "", "", "", "", ""])
            continue
        better, equal, worse, diffs = compare(answers, qs, f, s)
        rows.append([g, len(qs), better, equal, worse, f"{100 * statistics.mean(diffs):+.1f}",
                     ", ".join(qs)])
    out.append("## 4. G-rr15 against V-rr15, by what the contexts hold\n\nDescriptive only. "
               "Gold units matched to the context under the partial-match rule.\n")
    out.append(table(f"{s} against {f}", ["Questions where", "n", "Better", "Equal", "Worse",
                                         "Required parts stated, mean difference (points)",
                                         "Questions"], rows))

    # chunks in which the two contexts differ, by set of questions (4.6.3)
    sets = {"only G-rr15 complete": [], "same gold chunks": [], "other": []}
    for q in qids:
        cf, cs = set(found[(q, f)]["order"]), set(found[(q, s)]["order"])
        gold_chunks = set().union(*gold[q]["units"].values())
        if found[(q, s)]["complete_strict"] and not found[(q, f)]["complete_strict"]:
            key = "only G-rr15 complete"
        elif cf & gold_chunks == cs & gold_chunks:
            key = "same gold chunks"
        else:
            key = "other"
        sets[key].append((q, len(cs - cf)))
    rows = []
    for key, items in sets.items():
        n = collections.Counter(k for _, k in items)
        rows.append([key, len(items)] + [n.get(k, 0) for k in range(6)] +
                    [", ".join(f"{q} ({k})" for q, k in items)])
    total = collections.Counter(k for items in sets.values() for _, k in items)
    rows.append(["all", len(qids)] + [total.get(k, 0) for k in range(6)] + [""])
    out.append(table("Chunks in which the two contexts differ, by set of questions",
                     ["Set", "Questions"] + [f"{k} differ" for k in range(6)] + ["Questions (chunks)"],
                     rows))

    # 5. complete context against outcome
    rows = []
    for c in WITH_CONTEXT:
        for rule in ("complete", "complete_strict"):
            for value in (True, False):
                qs = [q for q in qids if found[(q, c)][rule] == value]
                rows.append([c, "partial-match" if rule == "complete" else "full-match",
                             "yes" if value else "no", len(qs)] +
                            [sum(answers[(q, c)]["outcome"] == o for q in qs) for o in OUTCOMES] +
                            [pct(statistics.mean(answers[(q, c)]["share"] for q in qs)) if qs else ""])
    out.append("## 5. Outcome by complete context\n\nA context is complete when it holds every "
               "gold unit of the question: under the partial-match rule, or under the full-match "
               "rule, every chunk under "
               "each unit. Descriptive only.\n")
    out.append(table("Outcome by complete context", ["Condition", "Rule", "Complete", "Questions"] +
                     list(OUTCOMES) + ["Required parts stated, mean (%)"], rows))

    # 6. per question
    rows = []
    for q in qids:
        n_units = found[(q, "V-rr15")]["n_units"]
        rows.append([q] + [answers[(q, c)]["outcome"] for c in CONDITIONS] +
                    [pct(answers[(q, c)]["share"]) for c in CONDITIONS] +
                    [f"{len(found[(q, c)]['units'])}/{n_units}" for c in WITH_CONTEXT] +
                    [", ".join(sorted(found[(q, 'G-rr15')]['units'] - found[(q, 'V-rr15')]['units']))])
    out.append("## 6. Per question\n")
    out.append(table("Outcomes, shares and gold units in the context",
                     ["Question"] + [f"Outcome {c}" for c in CONDITIONS] +
                     [f"Stated % {c}" for c in CONDITIONS] +
                     [f"Gold units {c}" for c in WITH_CONTEXT] + ["Units in G-rr15 only"], rows))

    # 7. use of the links
    if link_parts:
        mapped = {k: v for k, v in link_parts.items() if v["parts"]}
        direct = {k: v for k, v in mapped.items() if v["strength"] == "direct"}
        ends = {(q, l["n"]): l["ends"] for q in gold for l in gold[q]["links"]}

        def stated(q, c, i, rule):
            labels = [answers[(q, c)]["labels"][p] == "stated" for p in mapped[(q, i)]["parts"]]
            return all(labels) if rule == "all" else any(labels)

        def both_cited(q, c, i):
            # a citation counts for an end only if all its chunks lie under the end
            return all(any(s <= end["region"] for s in cited[(q, c)] if s)
                       for end in ends[(q, i)])

        variants = [("all parts stated", lambda q, c, i: stated(q, c, i, "all"), None),
                    ("any part stated", lambda q, c, i: stated(q, c, i, "any"), None),
                    ("all parts stated, direct links only", lambda q, c, i: stated(q, c, i, "all"),
                     "direct")]
        if cited is not None:
            variants.append(("all parts stated and both ends cited",
                             lambda q, c, i: stated(q, c, i, "all") and both_cited(q, c, i), None))
        used = variants[0][1]

        def covered(q, c, i):
            return found[(q, c)]["covered"][i - 1]

        n_dir = sum(v["strength"] == "direct" for v in mapped.values())
        out.append("## 7. Use of the links in the answers\n\nEach link is mapped to the parts "
                   f"of the reference answer that express it (`{os.path.basename(a.link_parts)}`); "
                   "a link is counted as used, as an operational indicator, when every part "
                   "mapped to it is stated. The indicator records what the answer expresses, "
                   "not whether the generator combined the two provisions in producing it. "
                   "Parts judged on contradiction are "
                   f"never mapped. Links: {len(link_parts)}; mapped: {len(mapped)} ({n_dir} "
                   f"direct, {len(mapped) - n_dir} indirect); with no part mapped, left out: "
                   f"{len(link_parts) - len(mapped)}. A link is covered when both its ends are in "
                   "the context (partial-match rule). The first table counts the direct links only, on which "
                   "the comparisons are made. Descriptive only.\n")
        
        rows = []
        for c in CONDITIONS:
            u = {k for k in direct if used(k[0], c, k[1])}
            if c == "closed":
                rows.append([c, len(direct), len(u), "", "", "", "", ""])
                continue
            cov = {k for k in direct if covered(k[0], c, k[1])}
            rows.append([c, len(direct), len(u), len(cov), len(u & cov), len(cov - u),
                         len(u - cov), len(direct) - len(u | cov)])
        out.append(table("Direct links used, and covered by the context",
                         ["Condition", "Direct links", "Used", "Covered", "Covered and used",
                          "Covered, not used", "Used, not covered", "Neither"], rows))
        f, s = PAIRS[0]

        def covered_strict(q, c, i):
            return found[(q, c)]["covered_strict"][i - 1]

        rows = []
        for c in CONDITIONS:
            u = {k for k in direct if used(k[0], c, k[1])}
            if c == "closed":
                rows.append([c, len(direct), len(u), "", "", "", "", ""])
                continue
            cov = {k for k in direct if covered_strict(k[0], c, k[1])}
            rows.append([c, len(direct), len(u), len(cov), len(u & cov), len(cov - u),
                         len(u - cov), len(direct) - len(u | cov)])
        out.append(table("Direct links used, and covered by the context under the full-match rule",
                         ["Condition", "Direct links", "Used", "Covered", "Covered and used",
                          "Covered, not used", "Used, not covered", "Neither"], rows))
        only = sorted(k for k in direct
                      if covered_strict(k[0], s, k[1]) and not covered_strict(k[0], f, k[1]))
        out.append(f"Direct links covered by {s} only under the full-match rule: {len(only)}, "
                   f"used by {s}: {sum(used(q, s, i) for q, i in only)} "
                   f"({', '.join(f'{q} link {i}' for q, i in only)}).\n")

        
        rows = []
        for name, fn, only in variants:
            ks_all = [k for k, v in mapped.items() if only is None or v["strength"] == only]
            for t in ["all types"] + sorted({v["type"] for v in mapped.values()}):
                ks = [k for k in ks_all if t == "all types" or mapped[k]["type"] == t]
                row = [name, t, len(ks)]
                for c in CONDITIONS:
                    u = sum(fn(k[0], c, k[1]) for k in ks)
                    if c == "closed":
                        row.append(str(u))
                    else:
                        cu = sum(fn(k[0], c, k[1]) and covered(k[0], c, k[1]) for k in ks)
                        row.append(f"{u} ({cu} of {sum(covered(k[0], c, k[1]) for k in ks)} covered)")
                rows.append(row)
        out.append("Robustness: the same counts under other rules for a link to be used. In "
                   "brackets, for V-rr15 and G-rr15, the links used among those covered, of the "
                   "links covered." + (f" Both ends cited: the answer cites each end in "
                   "PROVISIONS USED or OTHER PROVISIONS, a citation counting for an end only if "
                   "every chunk it designates lies under that end (a citation of Art. 6(1) does "
                   "not count for an end at Art. 6(1)(f)); citations that do not resolve to chunks "
                   f"of the graph: {len(unresolved)}."
                   if cited is not None else "") + "\n")
        out.append(table("Links used, by rule and by type",
                         ["Rule", "Type", "Links"] + list(CONDITIONS), rows))
        if unresolved:
            out.append("Citations that do not resolve: " + "; ".join(
                f"{q} {c}: {e!r}" for q, c, e in unresolved) + "\n")

        f, s = PAIRS[0]
        rows = []
        for name, fn, only in variants:
            ks = [k for k, v in mapped.items() if only is None or v["strength"] == only]
            both = sum(fn(q, f, i) and fn(q, s, i) for q, i in ks)
            only_s = sum(fn(q, s, i) and not fn(q, f, i) for q, i in ks)
            only_f = sum(fn(q, f, i) and not fn(q, s, i) for q, i in ks)
            gained = [k for k in ks if covered(k[0], s, k[1]) and not covered(k[0], f, k[1])]
            rows.append([name, len(ks), both, only_s, only_f, len(ks) - both - only_s - only_f,
                         len(gained), sum(fn(q, s, i) for q, i in gained)])
        out.append(table(f"{s} against {f}, link by link",
                         ["Rule", "Links", "Used in both", f"{s} only", f"{f} only", "Neither",
                          f"Covered by {s} only", f"of which used by {s}"], rows))
        short = {"stated": "S", "not stated": "N", "contradicted": "C"}
        rows = []
        for (q, i), v in sorted(mapped.items()):
            if covered(q, s, i) and not covered(q, f, i):
                l = gold[q]["links"][i - 1]
                rows.append([q, i, f"{l['from']} -> {l['to']}", l["type"], v["strength"],
                             ", ".join(str(p) for p in v["parts"]),
                             " ".join(short[answers[(q, f)]["labels"][p]] for p in v["parts"]),
                             " ".join(short[answers[(q, s)]["labels"][p]] for p in v["parts"]),
                             "yes" if used(q, f, i) else "no", "yes" if used(q, s, i) else "no"])
        out.append(table(f"Links covered by {s} only, one row each",
                         ["Question", "Link", "From -> to", "Type", "Strength", "Parts",
                          f"Labels {f}", f"Labels {s}", f"Used by {f}", f"Used by {s}"], rows))
        

        # 8. statements of the generator about its own answer
        if reports is not None:
            cats_s = SUFFICIENT_VALUES + ("other", "missing")
            cats_o = SOURCE_VALUES + ("other", "missing")

            def unc(q, c):  # links used (all parts stated) that the context does not cover
                return sum(used(q, c, i) and not covered(q, c, i) for qq, i in direct if qq == q)

            out.append("## 8. Statements of the generator about its own answer\n\nAnswers with "
                       "context only. SUFFICIENT: whether the provisions given were enough, as the "
                       "generator states it; SOURCE: whether it relied on the provisions only or "
                       "also on its own knowledge. Each field is read from its first line: "
                       "SUFFICIENT by its first word, provided no other of yes, partly and no "
                       "appears before a colon, SOURCE by its opening words; other values "
                       "are counted as other, empty or absent fields as missing, and both are "
                       "listed below. The statements are set against what the data show: whether "
                       "the context holds every gold unit; the outcome; whether OTHER PROVISIONS "
                       "names a provision not given; whether the answer uses a direct link (all parts "
                       "stated, section 7) that the context does not cover. Defined after the "
                       "results of sections 0 to 7; descriptive only.\n")
            rows = []
            for c in WITH_CONTEXT:
                for rule in ("complete", "complete_strict"):
                    for value in (True, False):
                        qs = [q for q in qids if found[(q, c)][rule] == value]
                        rows.append([c, "partial-match" if rule == "complete" else "full-match",
                                     "yes" if value else "no", len(qs)] +
                                    [sum(reports[(q, c)]["sufficient"] == x for q in qs)
                                     for x in cats_s])
            out.append(table("SUFFICIENT by complete context",
                             ["Condition", "Rule", "Complete", "Answers"] +
                             [f"SUFFICIENT {x}" for x in cats_s], rows))
            rows = []
            for c in WITH_CONTEXT:
                for x in cats_s:
                    qs = [q for q in qids if reports[(q, c)]["sufficient"] == x]
                    rows.append([c, x, len(qs)] +
                                [sum(answers[(q, c)]["outcome"] == o for q in qs) for o in OUTCOMES] +
                                [pct(statistics.mean(answers[(q, c)]["share"] for q in qs))
                                 if qs else ""])
            out.append(table("Outcome by SUFFICIENT", ["Condition", "SUFFICIENT", "Answers"] +
                             list(OUTCOMES) + ["Required parts stated, mean (%)"], rows))
            rows = []
            for c in WITH_CONTEXT:
                for label, test in (("names a provision not given",
                                     lambda q, c: reports[(q, c)]["other"]),
                                    ("names none", lambda q, c: not reports[(q, c)]["other"]),
                                    ("uses a direct link not covered", lambda q, c: unc(q, c) > 0),
                                    ("uses no direct link not covered", lambda q, c: unc(q, c) == 0)):
                    qs = [q for q in qids if test(q, c)]
                    rows.append([c, label, len(qs)] +
                                [sum(reports[(q, c)]["source"] == x for q in qs) for x in cats_o])
            out.append(table("SOURCE by OTHER PROVISIONS and by direct links used but not covered",
                             ["Condition", "The answer", "Answers"] +
                             [f"SOURCE {x}" for x in cats_o], rows))
            rows = [[q, c, "yes" if found[(q, c)]["complete"] else "no",
                     reports[(q, c)]["sufficient"], answers[(q, c)]["outcome"],
                     reports[(q, c)]["source"], "yes" if reports[(q, c)]["other"] else "no",
                     unc(q, c)] for q in qids for c in WITH_CONTEXT]
            out.append(table("Per answer", ["Question", "Condition", "Complete (partial-match)",
                                            "SUFFICIENT", "Outcome", "SOURCE",
                                            "OTHER PROVISIONS not empty",
                                            "Direct links used, not covered"], rows))
            odd = sorted((q, c, fld, str(v[fld + "_text"])[:100]) for (q, c), v in reports.items()
                         for fld in ("sufficient", "source") if v[fld] in ("other", "missing"))
            out.append(f"Values read as other or missing: {len(odd)}" +
                       ("".join(f"\n- {q} {c} {fld.upper()}: {t!r}" for q, c, fld, t in odd)
                        if odd else "") + "\n")
            for fld, cats in (("sufficient", cats_s), ("source", cats_o)):
                counts = collections.Counter(v[fld] for v in reports.values())
                print(f"{fld.upper()}: " + ", ".join(f"{x} {counts[x]}" for x in cats))

    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out))
    print(f"{len(qids)} questions, {len(answers)} answers graded by hand; parts: "
          f"{sum(len(x['labels']) for x in answers.values())}. Report written to {a.out}")


if __name__ == "__main__":
    main()
