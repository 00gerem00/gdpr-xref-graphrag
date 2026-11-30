#!/usr/bin/env python3
# =============================================================================
# validate_graph_coverage.py
#
# Validates the built graph against GDPRtEXT's own structured source
# (dataset/raw/GDPRtEXT/gdpr.json) on three properties that fail independently:
#
#   1. COVERAGE     every text block in the source appears somewhere in the graph
#   2. ATTRIBUTION  each block sits on the node the source structure implies
#   3. FIDELITY     every block of node text is traceable to the source
#
# Why this is not the same check as validate_text.py:
#   validate_text.py compares the text a node carries against the official
#   EUR-Lex regulation. That establishes authenticity but says nothing about
#   whether every part of the regulation is present, or whether each block sits
#   on the right node. Defect R6 passed that check while 8 blocks were silently
#   discarded and 5 were attached to the wrong paragraph. Both checks are needed
#   and neither replaces the other.
#
# RUN (from the project root, venv active):
#   python src/validate_graph_coverage.py
#
# Exit code 0 if coverage and attribution pass, 1 otherwise.
# =============================================================================

import os
import re
import sys
import json
from collections import defaultdict

REPO_DIR = os.path.join("dataset", "raw", "GDPRtEXT")
GRAPH_PATH = os.path.join("dataset", "processed", "gdpr_graph.json")
SOURCE_PATH = os.path.join(REPO_DIR, "gdpr.json")

# Blocks shorter than this are skipped: short fragments such as "their
# parliament;" recur verbatim and cannot be matched to a single node.
MIN_BLOCK_CHARS = 40

# Node kinds that carry no text of the enacting terms, or none this check can
# trace to gdpr.json: ontology concepts, the root, GDPRtEXT's schema classes, and
# the preamble citations, which the source walker below does not load.
EXCLUDED_KINDS = {"concept", "root", "citation"}

def match_key(value):
    """Whitespace- and line-ending-insensitive key for comparing text."""
    return " ".join(str(value).replace("\r\n", "\n").replace("\r", "\n").split())


def canonical(node_id):
    """Collapse GDPRtEXT's optional '-1' level.

    An article with no numbered paragraphs is modelled as `articleN-1`, and its
    lettered points as `articleN-1-a` rather than `articleN-a`. This is an
    upstream naming convention, not a misattribution, so ids are compared with
    that level removed.
    """
    return re.sub(r"(?<=\d)-1(?=-|$)", "", node_id)


def load_source_blocks(path):
    """Return [(expected_node_id, text)] from gdpr.json, in reading order."""
    with open(path, encoding="utf-8") as handle:
        source = json.load(handle)

    blocks = []

    def walk_article(article):
        base = f"article{article.get('number')}"
        current = [None]

        def descend(node, parent_id):
            if isinstance(node, dict):
                kind, number = node.get("type"), node.get("number")
                node_id = parent_id
                if kind == "point" and number is not None:
                    current[0] = node_id = f"{base}-{number}"
                elif kind == "subpoint" and number is not None:
                    node_id = f"{parent_id}-{number}"
                elif number is None and kind in ("text", "subpoint"):
                    node_id = current[0] or base
                if node.get("text"):
                    blocks.append((node_id, node["text"]))
                for child in node.get("subpoints", []) or []:
                    descend(child, node_id)
            elif isinstance(node, list):
                for item in node:
                    descend(item, parent_id)

        descend(article.get("contents", []), base)

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "article":
                walk_article(node)
                return
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(source)

    for index, recital in enumerate(source.get("recitals", []) or [], start=1):
        if not isinstance(recital, dict):
            continue
        text = recital.get("text")
        if text:
            blocks.append((f"recital{recital.get('number', index)}", text))

    return blocks


def main():
    for path in (SOURCE_PATH, GRAPH_PATH):
        if not os.path.exists(path):
            print(f"ERROR: {path} not found. Run from the project root.")
            return 1

    with open(GRAPH_PATH, encoding="utf-8") as handle:
        graph = json.load(handle)

    node_text = {n["id"]: match_key(n["text"]) for n in graph["nodes"]}
    by_canonical = defaultdict(list)
    for node_id in node_text:
        by_canonical[canonical(node_id)].append(node_id)

    blocks = load_source_blocks(SOURCE_PATH)
    checked = [(nid, match_key(t)) for nid, t in blocks
               if len(match_key(t)) >= MIN_BLOCK_CHARS]
    skipped = len(blocks) - len(checked)

    print(f"Source blocks found:   {len(blocks)}")
    print(f"  checked:             {len(checked)}")
    print(f"  skipped (<{MIN_BLOCK_CHARS} chars):  {skipped}")
    print()

    missing, misattributed, ambiguous = [], [], []
    for expected, text in checked:
        holders = [nid for nid, body in node_text.items() if text and text in body]
        if not holders:
            missing.append((expected, text))
            continue
        expected_ids = set(by_canonical.get(canonical(expected), []))
        expected_ids.add(expected)
        if any(h in expected_ids for h in holders):
            continue
        # Text placed on a descendant of the expected node is a finer-grained
        # placement, not a wrong attribution: GDPRtEXT numbers unnumbered
        # sub-points sequentially (e.g. the items under Art. 53(1) become
        # article53-1-1 .. article53-1-4).
        if any(canonical(h).startswith(canonical(expected) + "-") for h in holders):
            continue
        if len(holders) > 1:
            ambiguous.append((expected, holders, text))
        else:
            misattributed.append((expected, holders, text))

    present = len(checked) - len(missing)
    print("1. COVERAGE - every source block present somewhere in the graph")
    print(f"   {present} / {len(checked)} present")
    for expected, text in missing[:15]:
        print(f"   MISSING   expected on {expected}: {text[:80]}...")
    print()

    correct = present - len(misattributed) - len(ambiguous)
    print("2. ATTRIBUTION - each block on the node the source structure implies")
    print(f"   {correct} / {present} correctly attributed")
    for expected, holders, text in misattributed[:15]:
        print(f"   MISPLACED expected {expected}, found on {holders}: {text[:60]}...")
    if ambiguous:
        print(f"   {len(ambiguous)} block(s) recur verbatim elsewhere (boilerplate), "
              f"not counted as defects:")
        for expected, holders, text in ambiguous[:5]:
            print(f"     {expected} also on {holders[:4]}: {text[:55]}...")
    print()

    # Short blocks are left out of the two counts above because they recur
    # verbatim ("the purposes of the processing;" lies on three nodes), so a
    # match cannot attribute them. Each is checked here for presence on the
    # node the source structure implies, or a descendant of it, which a
    # recurrence elsewhere does not make ambiguous.
    short = [(nid, match_key(t)) for nid, t in blocks
             if len(match_key(t)) < MIN_BLOCK_CHARS]
    short_missing = [
        (expected, text) for expected, text in short
        if not any(text in body and (canonical(h) == canonical(expected)
                                     or canonical(h).startswith(canonical(expected) + "-"))
                   for h, body in node_text.items())]
    print(f"   {len(short) - len(short_missing)} / {len(short)} blocks under "
          f"{MIN_BLOCK_CHARS} chars on the node the source structure implies")
    for expected, text in short_missing:
        print(f"   SHORT BLOCK MISSING expected on {expected}: {text}")
    print()

    # Fidelity is checked per block, not per node: a corrected multi-block node
    # joins two source blocks with a blank line and would never match as a whole.
    source_corpus = " ||| ".join(t for _, t in checked)
    untraceable = []
    def is_heading_only(node):
        """Article headings are absent from GDPRtEXT and are attached from the
        consolidated text (docs/GRAPH_CONSTRUCTION.md, section 8). Checking them against the source
        would report a fixed set of false alarms on every run and train the
        reader to skip this section, which is the section that caught R6."""
        return node["text"].strip() == (node.get("heading") or "").strip()

    for node in graph["nodes"]:
        if not node["text"] or node["kind"] in EXCLUDED_KINDS:
            continue
        if is_heading_only(node):
            continue
        for part in (match_key(p) for p in node["text"].split("\n\n")):
            if len(part) >= MIN_BLOCK_CHARS and part not in source_corpus:
                untraceable.append((node["id"], part))

    bearing = len([n for n in graph["nodes"]
                   if n["text"] and n["kind"] not in EXCLUDED_KINDS
                   and not is_heading_only(n)])
    headings_only = len([n for n in graph["nodes"]
                         if n["text"] and n["kind"] not in EXCLUDED_KINDS
                         and is_heading_only(n)])
    print("3. FIDELITY - node text traceable to the source")
    print(f"   {bearing - len(untraceable)} / {bearing} text-bearing nodes fully traceable")
    if headings_only:
        print(f"   ({headings_only} article nodes carry only a heading, which comes "
              f"from the consolidated text, not from GDPRtEXT: excluded)")
    for node_id, part in untraceable[:15]:
        print(f"   UNTRACEABLE {node_id}: {part[:80]}...")
    if len(untraceable) > 15:
        print(f"   ... and {len(untraceable) - 15} more")
    print()

    ok = not missing and not misattributed and not short_missing
    print("RESULT:", "PASS" if ok else "FAIL")
    if not ok:
        print("Coverage or attribution defects remain; see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
