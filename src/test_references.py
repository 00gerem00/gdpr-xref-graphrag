"""Test the extraction rules against the manual annotation.

The manual record is the oracle: it was built by reading the official text
independently of any extractor, so it can measure this one. Run:

    python test_references.py --graph ../gdpr_graph.json --csv references.csv
"""

import argparse
import csv
import json
import re
from collections import defaultdict

from references import citations_in, resolve
from gdpr_structure import clause_to_node




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="dataset/processed/gdpr_graph.json")
    ap.add_argument("--csv", default="annotation/references.csv")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    with open(args.graph, encoding="utf-8") as fh:
        graph = json.load(fh)
    text = {str(n["id"]): (n.get("text") or "") for n in graph["nodes"]}
    exists = set(text)

    with open(args.csv, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["id"].strip()]

    # Expected: per citing clause, the set of target nodes the reading found.
    # Only rows the patch is meant to produce: chapter, external,
    # whole-instrument and implicit references are out of scope by design.
    expected = defaultdict(set)
    clauses = set()
    for row in rows:
        nodes = clause_to_node(row["source_clause"])
        if not nodes:
            continue
        # An article whose text is split across children maps to all of them.
        node = nodes[0]
        clauses.update(nodes)
        if row["dep_type"] not in ("explicit", "internal"):
            continue
        # `OUT` marks a reference the rules are not meant to produce: a
        # self-referential citation to the citing clause's own container, or a
        # self-loop. Counting those as misses would penalise correct behaviour.
        if row["status"].strip().upper() == "OUT":
            continue
        target = row["target_node_expected"].strip()
        if target:
            expected[node].add(target)

    tp = fp = fn = deg = 0
    details = []
    for node in sorted(clauses):
        m = re.match(r"article(\d+)(?:-(\d+))?", node)
        if not m:
            continue
        got = set()
        for c in citations_in(text.get(node, ""), m.group(1), m.group(2) or ""):
            r = resolve(c, lambda n: n in exists)
            if r and r != node:
                got.add(r)
        want = expected.get(node, set())
        tp += len(got & want)
        missed = want - got
        # An edge reaching a level above an expected target is a degradation
        # (R1, R10), not an invented edge: the text does cite something there.
        # Only an edge with no expected target beneath it is a false positive.
        coarse = {g for g in got - want
                  if any(w.startswith(g + "-") for w in want)}
        spurious = got - want - coarse
        fn += len(missed)
        fp += len(spurious)
        deg += len(coarse)
        if missed or spurious or coarse:
            details.append((node, sorted(missed), sorted(spurious),
                            sorted(coarse)))

    total = tp + fn
    print(f"targets expected by the manual reading : {total}")
    print(f"resolved by the new rules              : {tp}"
          f"  ({tp / total:.2f})" if total else "")
    print(f"missed                                 : {fn}")
    print(f"resolved to a coarser level than cited  : {deg}")
    print(f"produced but not in the reading        : {fp}  <-- precision risk")

    if details and args.verbose:
        print("\nper clause:")
        for node, missed, spurious, coarse in details:
            if missed:
                print(f"  {node:<18} missed    {', '.join(missed)}")
            if coarse:
                print(f"  {node:<18} coarse    {', '.join(coarse)}")
            if spurious:
                print(f"  {node:<18} spurious  {', '.join(spurious)}")
    elif details:
        print(f"\n{len(details)} clauses differ; rerun with --verbose")

    return 0 if fp == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
