"""Check of the corrigendum of 23 May 2018 against the EUR-Lex consolidated text.

Reads every corrected segment in both forms used by the publisher: block
(U+25BC C1 ... U+25BC B) and in-line (U+25BA C1 ... U+25C4). Splits block
segments into paragraph or point units and attributes each unit to the graph
clause with the most similar text (check 1 of annotation/corrigendum.md). Then
extracts the reference targets of each clause from the corpus text and from the
text in force with src/references.py, and compares them (check 2). Both results
are compared with CORRIGENDUM_REPLACED and CORRIGENDUM_DIVERGENT in
gdpr_structure.py. Stops if the segments read do not match the publisher's C1-
anchors, so that a missed form cannot pass unnoticed.

Run from the repository root:  python src/check_corrigendum.py
"""

import html
import json
import os
import re
import sys
from difflib import SequenceMatcher

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gdpr_structure import CORRIGENDUM_DIVERGENT, CORRIGENDUM_REPLACED
from references import citations_in, resolve

HTML_PATH = "dataset/raw/eurlex/02016R0679-20160504.html"
GRAPH_PATH = "dataset/processed/gdpr_graph.json"

BLOCK_OPEN, BLOCK_CLOSE = "\u25bcC1", "\u25bcB"
INLINE_OPEN, INLINE_CLOSE = "\u25baC1", "\u25c4"

# The clauses listed in annotation/corrigendum.md, attributed there by reading,
# and defined once in gdpr_structure.py.
EXPECTED = CORRIGENDUM_REPLACED


def clean(fragment):
    text = re.sub(r"<[^>]+>", " ", fragment)
    text = html.unescape(text).replace("\xa0", " ")
    for mark in (BLOCK_OPEN, BLOCK_CLOSE, INLINE_OPEN, INLINE_CLOSE):
        text = text.replace(mark, " ")
    return re.sub(r"\s+", " ", text).strip()


def norm(text):
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip().lower()


def read_segments(body):
    pattern = "|".join(map(re.escape, (BLOCK_OPEN, BLOCK_CLOSE, INLINE_OPEN, INLINE_CLOSE)))
    marks = [(m.start(), m.group()) for m in re.finditer(pattern, body)]
    segments = []
    for i, (pos, mark) in enumerate(marks):
        if mark not in (BLOCK_OPEN, INLINE_OPEN):
            continue
        closer = BLOCK_CLOSE if mark == BLOCK_OPEN else INLINE_CLOSE
        end = next((p for p, m in marks[i + 1:] if m == closer), None)
        if end is None:
            sys.exit(f"No closing marker after {mark!r} at offset {pos}: stopping.")
        anchor = re.search(r'id="(C1-\d+)"', body[pos:pos + 400])
        if anchor is None:
            sys.exit(f"No C1- anchor after {mark!r} at offset {pos}: stopping.")
        form = "block" if mark == BLOCK_OPEN else "in-line"
        segments.append((anchor.group(1), form, body[pos + len(mark):end]))
    return segments


def split_units(fragment, form):
    if form == "in-line":
        parts = [fragment]
    else:
        parts = re.split(r'class="(?:list grid-list-column-1|no-parag)"', fragment)
    return [t for t in (clean(p) for p in parts) if len(t) >= 20]


def load_clauses():
    with open(GRAPH_PATH, encoding="utf-8") as f:
        graph = json.load(f)
    nodes = graph.get("nodes") if isinstance(graph, dict) else None
    if not isinstance(nodes, list):
        sys.exit("Unexpected graph structure: no 'nodes' list at the top level.")
    clauses = {n["id"]: norm(n["text"]) for n in nodes
               if n.get("kind") == "clause" and n.get("text")}
    if not clauses:
        sys.exit("No clause nodes with text found: stopping.")
    return clauses


def best_two(unit, clauses, contained=False):
    """Return the two clauses most similar to unit, best first.

    With contained=False the score is SequenceMatcher.ratio(), which compares
    whole texts. An in-line correction covers only part of its clause, so for
    those the score is the share of the unit found in the clause
    (contained=True): ratio would penalise the clause for the text it carries
    beyond the corrected passage.
    """
    u = norm(unit)
    candidates = []
    for cid, text in clauses.items():
        sm = SequenceMatcher(None, u, text, autojunk=False)
        # Upper bound of either score, from the characters the texts share
        # regardless of order: quick_ratio = 2 * shared / (len(u) + len(text)).
        shared = sm.quick_ratio() * (len(u) + len(text)) / 2
        upper = shared / len(u) if contained else sm.quick_ratio()
        candidates.append((upper, cid, sm))
    candidates.sort(key=lambda c: c[0], reverse=True)
    best = []
    for upper, cid, sm in candidates:
        # Once the upper bound falls below the second best score found, no
        # remaining clause can enter the top two.
        if len(best) == 2 and upper < best[1][0]:
            break
        if contained:
            score = sum(b.size for b in sm.get_matching_blocks()) / len(u)
        else:
            score = sm.ratio()
        best.append((score, cid))
        best.sort(reverse=True)
        best = best[:2]
    return best


# The label an HTML unit starts with: "(c)" for a point, "3." for a paragraph,
# preceded by the ">" left over from splitting the markup.
LABEL = re.compile(r"^>?\s*(?:\([a-z]\)|\d+\.)\s*")
SENTENCE_END = re.compile(r"(?<=[.;])\s+(?=[A-Z])")


def source_of(clause_id):
    """'article64-1-c' -> ('64', '1'): the citing article and paragraph."""
    m = re.fullmatch(r"article(\d+)(?:-(\d+))?(?:-[a-z])?", clause_id)
    if m is None:
        sys.exit(f"Unexpected clause identifier {clause_id!r}: stopping.")
    return m.group(1), m.group(2) or ""


def targets(text, clause_id, node_ids):
    """Nodes cited by text, resolved as the graph build resolves them."""
    article, paragraph = source_of(clause_id)
    return sorted({resolve(c, node_ids.__contains__) or f"unresolved: {c}"
                   for c in citations_in(text, article, paragraph)})


def corpus_counterpart(unit, corpus_text):
    """The corpus sentences an in-line correction replaces, or None.

    Handled only when the correction starts the clause, as both in-line
    corrections of the English text do. Otherwise None: the pair is then
    reported as not compared, to be read by hand, rather than compared against
    the whole clause, which would report differences that are not there.
    """
    n = len(SENTENCE_END.split(unit.strip()))
    head = " ".join(SENTENCE_END.split(corpus_text.strip())[:n])
    if norm(head)[:25] != norm(unit)[:25]:
        return None
    return head


def main():
    with open(HTML_PATH, encoding="utf-8") as f:
        raw = f.read()
    start = raw.find('id="B-1"')
    if start < 0:
        sys.exit("Start of the enacting text (anchor B-1) not found: stopping.")
    body = raw[start:]

    anchors = set(re.findall(r'id="(C1-\d+)"', body))
    segments = read_segments(body)
    n_block = sum(s[1] == "block" for s in segments)
    print(f"C1- anchors in the enacting text: {len(anchors)}")
    print(f"Segments read: {len(segments)} ({n_block} block, {len(segments) - n_block} in-line)")
    if len(segments) != len(anchors) or {s[0] for s in segments} != anchors:
        sys.exit("Segments read do not match the anchors: stopping.")

    clauses = load_clauses()
    attributed = []
    pairs = []
    print()
    for anchor, form, fragment in segments:
        units = split_units(fragment, form)
        if not units:
            sys.exit(f"{anchor}: no text unit extracted: stopping.")
        for unit in units:
            (r1, c1), (r2, c2) = best_two(unit, clauses, contained=(form == "in-line"))
            attributed.append(c1)
            pairs.append((form, unit, c1))
            print(f"{anchor:6} {form:8} {c1:16} {r1:.3f}  next: {c2:16} {r2:.3f}  | {unit[:60]}")
            if form == "in-line":
                print(f"    in force: {unit}")
                print(f"    corpus:   {clauses[c1]}")

    found = set(attributed)
    print()
    print(f"Units attributed: {len(attributed)}; distinct clauses: {len(found)}")
    if len(found) != len(attributed):
        print("WARNING: two units attributed to the same clause.")
    print(f"Agreement with CORRIGENDUM_REPLACED (gdpr_structure.py): {len(found & EXPECTED)} of {len(EXPECTED)}")
    print(f"Listed but not found: {sorted(EXPECTED - found) or 'none'}")
    print(f"Found but not listed: {sorted(found - EXPECTED) or 'none'}")

    # Check 2 of annotation/corrigendum.md: reference targets extracted by the
    # project's own extractor from the corpus text and from the text in force.
    with open(GRAPH_PATH, encoding="utf-8") as f:
        nodes = json.load(f)["nodes"]
    node_ids = {n["id"] for n in nodes}
    raw = {n["id"]: n["text"] for n in nodes}

    print()
    print("Reference targets, corpus against text in force:")
    with_refs, differing, not_compared = set(), set(), []
    for form, unit, cid in pairs:
        in_force = LABEL.sub("", unit)
        corpus = raw[cid]
        if form == "in-line":
            corpus = corpus_counterpart(in_force, corpus)
            if corpus is None:
                not_compared.append(cid)
                print(f"  {cid:16} NOT COMPARED: in-line correction not at the start of the clause")
                continue
        before = targets(corpus, cid, node_ids)
        after = targets(in_force, cid, node_ids)
        if before or after:
            with_refs.add(cid)
        if before != after:
            differing.add(cid)
        flag = "same     " if before == after else "DIFFERENT"
        print(f"  {cid:16} {flag}  corpus: {before}")
        print(f"  {'':16} {'':9}  force:  {after}")

    print()
    print(f"Clauses containing references: {len(with_refs)} of {len(pairs)}")
    print(f"Clauses whose targets differ: {sorted(differing)}")
    agree = differing == set(CORRIGENDUM_DIVERGENT)
    print(f"Agreement with CORRIGENDUM_DIVERGENT (gdpr_structure.py): {'yes' if agree else 'NO'}")
    if not agree:
        print(f"  expected: {sorted(CORRIGENDUM_DIVERGENT)}")
    print(f"Not compared automatically: {not_compared or 'none'}")


if __name__ == "__main__":
    main()