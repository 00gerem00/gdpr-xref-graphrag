#!/usr/bin/env python3
"""Structural profile of the knowledge graph.

Run from the project root:

    python src/profile_graph.py
    python src/profile_graph.py --markdown --out docs/graph_profile.md

Everything here is computed from the graph file, nothing is transcribed. The
purpose is a single reproducible description of the object the experiments will
run on: what it contains, at what granularity, how it is connected, and what it
does not represent.
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gdpr_structure import (NO_NUMBERED_PARAGRAPHS, SPLIT_ACROSS_CHILDREN,
                            DEFINITIONS_ARTICLE, CORRIGENDUM_DIVERGENT,
                            CORRIGENDUM_REPLACED, article_of, level)

GRAPH = os.path.join("dataset", "processed", "gdpr_graph.json")


# The sample from which the extraction rules were derived: Chapters II and III
# plus the six articles they cite literally.
DEVELOPMENT = set(range(5, 24)) | {34, 46, 47, 49, 89, 92}
HELD_OUT = {2, 31, 43, 56, 65, 70, 76, 81, 86, 88}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default=GRAPH)
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--out",
                    help="write to this file instead of stdout. Preferred over "
                         "shell redirection: PowerShell's `>` writes UTF-16, "
                         "which the other scripts cannot read.")
    args = ap.parse_args()

    with open(args.graph, encoding="utf-8") as fh:
        g = json.load(fh)
    nodes = {str(n["id"]): n for n in g["nodes"]}
    edges = g["edges"]
    out = []
    p = out.append

    # --- composition -------------------------------------------------------
    kinds = Counter(n.get("kind") for n in g["nodes"])
    with_text = {k: n for k, n in nodes.items() if (n.get("text") or "").strip()}
    p("## Composition")
    p("")
    p("| | count |")
    p("|---|---|")
    p(f"| Nodes | {len(nodes):,} |")
    for k, v in kinds.most_common():
        p(f"| &nbsp;&nbsp;of kind `{k}` | {v:,} |")
    p(f"| Nodes carrying text | {len(with_text):,} |")
    p(f"| Edges | {len(edges):,} |")
    rel = Counter(e.get("rel") for e in edges)
    for k, v in rel.most_common():
        p(f"| &nbsp;&nbsp;of relation `{k}` | {v:,} |")
    p("")

    hier = [e for e in edges if e.get("rel") == "hierarchy"]
    with_parent = {str(e["source"]) for e in hier if e.get("sub") == "is_part_of"}
    p("**Hierarchy edges by predicate.** Each containment is recorded to every")
    p("ancestor, once generically and once typed, and again in the inverse")
    p(f"direction. Direct containment, one edge per node that has a parent,")
    p(f"accounts for {len(with_parent):,} of {len(hier):,}.")
    p("")
    p("| Predicate | edges |")
    p("|---|---|")
    for k, v in Counter(e.get("sub") for e in hier).most_common():
        p(f"| `{k}` | {v:,} |")
    p("")

    # --- clause granularity ------------------------------------------------
    clause = [k for k, n in nodes.items() if n.get("kind") == "clause"
              and re.match(r"article\d+", k)]
    lv = Counter(level(k) for k in clause)
    lv_text = Counter(level(k) for k in clause if k in with_text)
    p("## Clause granularity")
    p("")
    p("The unit of annotation is the smallest self-contained provision, so the")
    p("graph must model that level. Operative text sits on paragraph and point")
    p("nodes; article nodes carry the article heading, which GDPRtEXT does not")
    p("contain and which is attached from the consolidated text (see")
    p("docs/GRAPH_CONSTRUCTION.md, section 8). Before that addition an edge")
    p("landing on an article reached a node with no text at all.")
    p("")
    p("| Level | nodes | of which carrying text |")
    p("|---|---|---|")
    for k in ("article", "paragraph", "definition", "point"):
        p(f"| {k} | {lv[k]:,} | {lv_text[k]:,} |")
    p("")
    heading_only = sum(
        1 for k in clause if level(k) == "article"
        and (nodes[k].get("text") or "").strip()
        == (nodes[k].get("heading") or "").strip())
    p("**Three structural exceptions**, stated here because the identifier alone")
    p("does not reveal them and a reader would otherwise take the three levels")
    p("to be homogeneous.")
    p("")
    p("- **Art. 4** is the only article whose own node carries operative text: a")
    p("  chapeau at article level followed by 26 numbered definitions. Its children")
    p("  have the shape of paragraphs and are definitions, counted separately above.")
    p(f"  The other {heading_only} article nodes carry a heading only.")
    p(f"- **{len(NO_NUMBERED_PARAGRAPHS)} articles have no numbered paragraphs**")
    p("  in the official text — 10, 16, 19, 29, 31, 44, 48, 50, 59, 63, 67, 86,")
    p("  87, 95, 96, 98 — yet their text sits under numbered children. A gold")
    p("  unit here is cited as \"Art. 16\", never \"Art. 16(1)\": the paragraph")
    p("  does not exist in law, and the mapping to `article16-1` belongs to the")
    p("  graph, not to the Regulation.")
    p("- **Art. 67** is the one case in that group whose single unnumbered block")
    p("  was split across two children, `article67-1` and `article67-2`. A lookup")
    p("  that appends `-1` to reach it would silently retrieve half the article.")
    p("")

    # --- reference edges ---------------------------------------------------
    lit = [e for e in edges if e.get("sub") == "cites_text"]
    chap = [e for e in edges if e.get("sub") == "cites_chapter"]
    sect = [e for e in edges if e.get("sub") == "cites_section"]
    internal = [e for e in lit if e.get("internal") is True]
    by_level = Counter(level(e["target"]) for e in lit)
    degraded = [e for e in lit
                if e.get("cited_level") and e["cited_level"] != e["target"]]
    p("## Cross-references")
    p("")
    p("| | count |")
    p("|---|---|")
    p(f"| Literal references (`cites_text`) | {len(lit):,} |")
    p(f"| &nbsp;&nbsp;internal to the citing article | {len(internal):,} |")
    p(f"| &nbsp;&nbsp;to another article | {len(lit) - len(internal):,} |")
    for k in ("article", "paragraph", "point"):
        art = "an" if k == "article" else "a"
        p(f"| &nbsp;&nbsp;resolving to {art} {k} node | {by_level[k]:,} |")
    p(f"| &nbsp;&nbsp;resolved to a coarser level than cited | {len(degraded):,} |")
    p(f"| Chapter expansions (`cites_chapter`, expanded from a citation of a "
      f"chapter) | {len(chap):,} |")
    p(f"| Section expansions (`cites_section`, expanded from a citation of a "
      f"section) | {len(sect):,} |")
    p("")
    p("A provision citing a whole chapter yields an edge to each of its articles.")
    p("The citation is in the text and the expansion follows from the structure")
    p("of the Regulation, but each edge is more specific than the text: Art. 6(2)")
    p("refers to what Chapter IX provides, not to Art. 88 in particular. The")
    p("edges are therefore kept under a separate `sub`, and where a gold chain")
    p("passes through a reference to a chapter, the record says so. In the")
    p("extraction figures a chapter reference counts as one reference.")
    p("The one citation of a section, \"this Section\" in Art. 63(1), is")
    p("expanded in the same way, under its own `sub`, `cites_section`.")
    p("")

    # --- connectivity ------------------------------------------------------
    outdeg, indeg = Counter(), Counter()
    for e in lit:
        outdeg[str(e["source"])] += 1
        indeg[str(e["target"])] += 1
    citing = len(outdeg)
    cited = len(indeg)
    clause_with_text = [k for k in clause if k in with_text]
    p("## Connectivity through literal references")
    p("")
    p("| | count |")
    p("|---|---|")
    p(f"| Clauses that cite at least one provision | {citing:,} |")
    p(f"| Clauses cited by at least one provision | {cited:,} |")
    p(f"| Text-bearing clauses neither citing nor cited | "
      f"{len([k for k in clause_with_text if k not in outdeg and k not in indeg]):,} |")
    p("")
    p("**Most cited provisions**")
    p("")
    p("| Node | incoming |")
    p("|---|---|")
    for k, v in indeg.most_common(10):
        p(f"| `{k}` | {v} |")
    p("")
    p("**Provisions citing the most**")
    p("")
    p("| Node | outgoing |")
    p("|---|---|")
    for k, v in outdeg.most_common(10):
        p(f"| `{k}` | {v} |")
    p("")

    # --- chains ------------------------------------------------------------
    adj = defaultdict(set)
    for e in lit:
        adj[str(e["source"])].add(str(e["target"]))
    two_hop = sum(1 for s in adj for m in adj[s] for _ in adj.get(m, ()))
    p("## Chains of literal references")
    p("")
    p(f"Paths of length two that use reference edges only: **{two_hop:,}**.")
    p("Before the extraction patch there were none: every reference ran from a")
    p("sub-clause to a bare article node, and bare article nodes emit no")
    p("references, so a citation chain could not form without hierarchy edges.")
    p("")

    # --- what the graph does not represent ---------------------------------
    recitals = [k for k in nodes if re.fullmatch(r"recital\d+", k)]
    rec_to_clause = sum(
        1 for e in edges
        if (re.fullmatch(r"recital\d+", str(e["source"]))
            and re.match(r"article\d+", str(e["target"])))
        or (re.fullmatch(r"recital\d+", str(e["target"]))
            and re.match(r"article\d+", str(e["source"]))))
    p("## What the graph does not represent")
    p("")
    p(f"- **Recital-to-provision links.** {len(recitals)} recital nodes, "
      f"{rec_to_clause} edges to or from a provision. A recital is unreachable "
      "from the provision it interprets. Whether a recital layer is added is "
      "open: see docs/PROJECT_STATE.md.")
    p("- **Implicit dependencies.** Real in law but carrying no citation, they "
      "cannot be extracted: nothing in the text anchors them. They are recorded "
      "in the annotation and reported as a stratum, never as edges.")
    p("- **Unnumbered subparagraphs.** Blocks inside a paragraph with no number "
      "or letter are not nodes (defect R10, not patchable upstream). A reference "
      "to one resolves to its paragraph and the full wording is kept on the edge.")
    p("- **Provisions of other instruments.** References such as "
      "\"Article 25(6) of Directive 95/46/EC\" are deliberately excluded, since "
      "their shape would otherwise produce edges to the same-numbered GDPR "
      "article.")
    p("")

    # --- vintage -----------------------------------------------------------
    replaced_missing = sorted(k for k in CORRIGENDUM_REPLACED if k not in nodes)
    if replaced_missing:
        sys.exit(f"Corrigendum clauses not found in the graph: {replaced_missing}")
    divergent_present = sorted(CORRIGENDUM_DIVERGENT)
    n_replaced, n_divergent = len(CORRIGENDUM_REPLACED), len(divergent_present)
    p("## Vintage of the text")
    p("")
    p("The corpus is the Regulation as published on 4 May 2016. The corrigendum")
    p(f"of 23 May 2018 replaced {n_replaced} clauses, {n_divergent} of which cite different")
    p(f"provisions than the corpus does. Those {n_divergent} are present in the graph with")
    p("their superseded references:")
    p("")
    for k in divergent_present:
        p(f"- `{k}`")
    p("")
    p(f"Evaluation questions must not turn on any of the {n_replaced} replaced clauses,")
    p(f"not only on these {n_divergent}: a reworded clause can carry the same references and")
    p("still yield the opposite answer. The full list and the reason are in")
    p("`annotation/corrigendum.md`.")
    p("")

    # --- measured region ---------------------------------------------------
    dev_edges = [e for e in lit if article_of(e["source"]) in DEVELOPMENT]
    held_edges = [e for e in lit if article_of(e["source"]) in HELD_OUT]
    rest = len(lit) - len(dev_edges) - len(held_edges)
    p("## How much of the graph has been checked against the text")
    p("")
    p("| Region | articles | literal reference edges |")
    p("|---|---|---|")
    p(f"| Development sample | {len(DEVELOPMENT)} | {len(dev_edges):,} |")
    p(f"| Held-out sample | {len(HELD_OUT)} | {len(held_edges):,} |")
    p(f"| Never read | {99 - len(DEVELOPMENT | HELD_OUT)} | {rest:,} |")
    p("")
    p("On the development sample every reference found by reading is reached at")
    p("the level the text cites. On the held-out sample, drawn at random and")
    p("never used to write the rules, recall was the same and one precision")
    p("defect surfaced and was corrected. Outside both, no manual denominator")
    p("exists: the edges there are unverified.")

    text = "\n".join(out)
    if args.markdown:
        text = ("<!-- generated by src/profile_graph.py; do not edit by hand -->"
                "\n\n" + text)
    else:
        text = re.sub(r"\|", " ", text)
    if args.out:
        # newline="\n" and an explicit encoding: the file is read back by
        # check_consistency.py, and a shell-produced UTF-16 file breaks it.
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")
        print(f"written to {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
