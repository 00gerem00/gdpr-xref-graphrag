#!/usr/bin/env python3
"""Draw the held-out sample of articles, reproducibly.

Run from the project root:

    python src/draw_heldout.py            # prints the sample
    python src/draw_heldout.py --check    # verifies it matches what is recorded

The extraction rules in `src/references.py` were written by observing the
citation forms of a declared development sample, so their recall on that sample
is not evidence of generalisation. This script selects articles the rules have
never seen, from which an independent measure can be taken.

The selection must be reproducible by a reviewer without trusting anyone's
account of it. Everything it depends on is fixed here: the seed, the pool, and
the ordering of the pool before sampling. `random.sample` consumes the pool in
order, so an unsorted pool — a set, or dictionary insertion order — would give a
different sample from the same seed.

Selecting the sample *before* reading, and never revising it afterwards, is what
makes the measure meaningful. An article that turns out to be awkward is
information about the rules, not a reason to draw again.
"""

import argparse
import json
import os
import random
import re
from collections import defaultdict

SEED = 20260911
SIZE = 10

# The development sample: Chapters II and III, plus the six articles they cite
# literally. Recorded here so the pool is defined by code, not by a list in prose.
DEVELOPMENT_SAMPLE = set(range(5, 24)) | {34, 46, 47, 49, 89, 92}

# The sample as drawn on 11 September 2026, recorded so --check can detect any
# later drift in the pool or in the drawing procedure.
RECORDED = [2, 31, 43, 56, 65, 70, 76, 81, 86, 88]


def article_text(graph_path):
    """Total text length per article number, summed over its clause nodes."""
    with open(graph_path, encoding="utf-8") as fh:
        graph = json.load(fh)
    lengths = defaultdict(int)
    for node in graph["nodes"]:
        m = re.match(r"article(\d+)", str(node["id"]))
        if m:
            lengths[int(m.group(1))] += len((node.get("text") or "").strip())
    return lengths


def draw(graph_path, seed=SEED, size=SIZE):
    lengths = article_text(graph_path)
    # sorted(): random.sample walks the sequence in order, so the pool must have
    # a deterministic order or the same seed yields a different sample.
    pool = sorted(a for a, n in lengths.items()
                  if a not in DEVELOPMENT_SAMPLE and n > 0)
    rng = random.Random(seed)
    return sorted(rng.sample(pool, size)), pool, lengths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default=os.path.join("dataset", "processed",
                                                    "gdpr_graph.json"))
    ap.add_argument("--check", action="store_true",
                    help="fail if the drawn sample differs from the recorded one")
    args = ap.parse_args()

    sample, pool, lengths = draw(args.graph)

    print(f"seed                     {SEED}")
    print(f"pool (articles with text, outside the development sample)  {len(pool)}")
    print(f"sample size              {SIZE}")
    print(f"\nsample: {sample}\n")
    print(f"{'art':>4} {'characters':>11}")
    for a in sample:
        print(f"{a:>4} {lengths[a]:>11,}")
    print(f"{'all':>4} {sum(lengths[a] for a in sample):>11,}")

    if args.check:
        if sample == RECORDED:
            print("\nmatches the recorded sample")
            return 0
        print(f"\nDIFFERS from the recorded sample {RECORDED}")
        print("The pool or the drawing procedure has changed. The recorded "
              "sample is the one that was annotated; do not silently adopt the "
              "new draw, investigate what moved.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
