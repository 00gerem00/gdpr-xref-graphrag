#!/usr/bin/env python3
"""Recompute parser output from the graph and report extraction metrics.

The CSV in this folder is the manual record: one row per reference found by
reading the official text. This script never writes to it. It reads the graph,
recomputes what the parser produced, and reports agreement, so that the manual
annotation and the automatic extraction remain two independent sources.

Usage:
    python annotation/annotation_report.py
"""

import argparse
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "src"))
from gdpr_structure import clause_to_node, chapter_articles, chapter_of
from collections import Counter, defaultdict

# Reference types the extractor is meant to produce. A reference to a whole
# chapter counts since 28 September 2026: the citation is in the text, and its
# expansion into the chapter's articles follows from the structure of the
# Regulation. It counts as one reference, not one per article.
EXTRACTABLE_TYPES = ("explicit", "internal", "chapter")

# Every type the record may use. A row of any other type would fail
# is_extractable and drop out of every figure without warning, so the record is
# refused instead (load_record).
KNOWN_TYPES = EXTRACTABLE_TYPES + ("external", "regulation_as_whole",
                                   "implicit", "none")

# Reference edges this report measures. Any other kind leaving an annotated
# article would count neither as reached nor as a false positive, so the report
# stops instead (check_unmeasured_edges).
MEASURED_SUBS = ("cites_text", "cites_chapter")


def load_parser_edges(graph_path):
    """Reference edges, as two maps from citing clause to targets: literal
    citations of a provision (`cites_text`), and edges expanded from a citation
    of a chapter (`cites_chapter`)."""
    with open(graph_path, encoding="utf-8") as fh:
        graph = json.load(fh)
    literal, chapter = defaultdict(set), defaultdict(set)
    for edge in graph["edges"]:
        if edge.get("rel") != "reference":
            continue
        if edge.get("sub") == "cites_text":
            literal[str(edge["source"])].add(str(edge["target"]))
        elif edge.get("sub") == "cites_chapter":
            chapter[str(edge["source"])].add(str(edge["target"]))
    return literal, chapter

def check_unmeasured_edges(graph_path, rows):
    """Stop if a reference edge of a kind this report does not measure leaves an
    annotated article. Section expansions (`cites_section`, from "this Section"
    in Art. 63(1)) are the case in point: no annotated article carries one, and
    if one ever does, its edges must be measured, not silently ignored."""
    annotated = {r["article"] for r in rows}
    with open(graph_path, encoding="utf-8") as fh:
        graph = json.load(fh)
    found = []
    for edge in graph["edges"]:
        if edge.get("rel") != "reference" or edge.get("sub") in MEASURED_SUBS:
            continue
        art = re.match(r"article(\d+)", str(edge["source"]))
        if art and art.group(1) in annotated:
            found.append(f"{edge['source']} -> {edge['target']} ({edge.get('sub')})")
    if found:
        raise SystemExit(
            "reference edges this report does not measure leave annotated "
            "articles:\n  " + "\n  ".join(found)
            + "\nThey would count neither as reached nor as false positives. "
              "Extend the report before trusting any figure.")

    
def load_record(csv_path):
    """The manual record, refused if it would silently distort the figures."""
    with open(csv_path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows, malformed = [], []
        for row in reader:
            if None in row or None in row.values():
                malformed.append(str(reader.line_num))
            elif row["id"].strip():
                rows.append(row)
    if malformed:
        raise SystemExit(
            f"{csv_path}: rows with missing or extra columns at lines "
            + ", ".join(malformed)
            + "\nA shifted row reads its fields from the wrong columns, which "
              "can change what is counted without any error.")
    duplicates = [i for i, n in Counter(r["id"] for r in rows).items() if n > 1]
    if duplicates:
        raise SystemExit(
            "duplicate ids in the manual record: " + ", ".join(sorted(duplicates))
            + "\nThe record is append-only; a repeated append silently inflates "
              "every figure. Fix the CSV before trusting any number below.")
    unknown = sorted({r["dep_type"] for r in rows} - set(KNOWN_TYPES))
    if unknown:
        raise SystemExit(
            "dep_type values this report does not handle: " + ", ".join(unknown)
            + "\nA row of an unknown type is excluded from every rate without "
              "warning. Extend the report before trusting any figure.")
    stale = [r["id"] for r in rows if r["dep_type"] == "chapter"
             and r["status"].strip().upper() == "OUT"]
    if stale:
        raise SystemExit(
            "chapter references still marked OUT: " + ", ".join(stale)
            + "\nSince 28 September they count as extractable. Left as OUT they "
              "would be dropped from every figure without warning.")
    return rows


def resolve_source(clause):
    """First node for a cited clause. Articles split across children (Art. 67)
    map to several; the first is used for keying, and `gdpr_structure` holds the
    full list for any caller that needs it."""
    nodes = clause_to_node(clause)
    return nodes[0] if nodes else None


def is_extractable(row):
    """A reference the rules are meant to produce. Excluded: external-instrument
    and whole-instrument references, which cannot be edges between clauses;
    implicit dependencies, which carry no formula and so have no denominator
    (protocol 2.4); and rows marked OUT, which are references the rules
    deliberately do not produce — a citation to the citing clause's own
    container ("within the meaning of this Article") or a self-loop. Counting
    those as losses would penalise correct behaviour."""
    return (row["dep_type"] in EXTRACTABLE_TYPES
            and row["status"].strip().upper() != "OUT")


def target_levels(row):
    """Node ids from the cited target down to the bare article: the reading
    records the deepest one, and an edge reaching a coarser level still counts
    as found but not as exact."""
    node, out = row["target_node_expected"].strip(), []
    while node:
        out.append(node)
        node = node.rpartition("-")[0]
    return out


def is_reached(row, literal, chapter):
    """A literal reference is reached when an edge lands on the cited target or
    a coarser level. A chapter reference is reached when edges run from the
    citing clause to every article of the chapter; membership comes from
    `gdpr_structure`, not from the graph's hierarchy, so the check does not
    compare the graph with itself."""
    source = resolve_source(row["source_clause"])
    if row["dep_type"] == "chapter":
        wanted = chapter_articles(row["target_cited"])
        return bool(wanted) and wanted <= chapter.get(source, set())
    got = literal.get(source, set())
    return any(n in got for n in target_levels(row))


def is_exact(row, literal, chapter):
    """Reached at the level the text cites. A chapter has no finer level, so a
    chapter reference that is reached is reached exactly."""
    if row["dep_type"] == "chapter":
        return is_reached(row, literal, chapter)
    target = row["target_node_expected"].strip()
    return bool(target) and target in literal.get(
        resolve_source(row["source_clause"]), set())


def unclaimed_edges(parser_edges, rows):
    """Parser edges leaving an annotated article that no row of the reading
    accounts for, at the recorded target or at any coarser level: a coarser
    resolution is a degradation (R1, R10), not an invented edge. The reading is
    the oracle, so every edge returned is a false positive unless the reading
    itself missed a reference. Computed here, never stated: an earlier version
    of the markdown block printed a constant 0."""
    annotated = {r["article"] for r in rows}
    claimed = set()
    for row in rows:
        node = row["target_node_expected"].strip()
        source = resolve_source(row["source_clause"])
        while node:
            claimed.add((source, node))
            node = node.rpartition("-")[0]
    out = []
    for source, targets in parser_edges.items():
        art = re.match(r"article(\d+)", source)
        if not art or art.group(1) not in annotated:
            continue
        out += [(source, t) for t in sorted(targets) if (source, t) not in claimed]
    return out


def unclaimed_chapters(chapter, rows):
    """Chapters reached by expanded edges from an annotated article with no
    chapter reference in the reading behind them. Counted per chapter, not per
    edge, the same unit as the recall."""
    annotated = {r["article"] for r in rows}
    claimed = {(resolve_source(r["source_clause"]), r["target_cited"].strip())
               for r in rows if r["dep_type"] == "chapter"}
    out = []
    for source, targets in chapter.items():
        art = re.match(r"article(\d+)", source)
        if not art or art.group(1) not in annotated:
            continue
        for roman in sorted({chapter_of(t) for t in targets} - {None}):
            if (source, f"Chapter {roman}") not in claimed:
                out.append((source, f"Chapter {roman}"))
    return out


def _measure(graph_path, rows):
    """Recompute, from the graph, what the extractor reaches for each recorded
    reference. The manual record holds no computed column: it records what the
    reading found, and everything else is derived here. An earlier version kept
    the extractor's output in the CSV, which froze at the state of one build and
    stopped tracking the graph."""
    check_unmeasured_edges(graph_path, rows)
    literal, chapter = load_parser_edges(graph_path)
    ext = [r for r in rows if is_extractable(r)]
    reached = [r for r in ext if is_reached(r, literal, chapter)]
    exact = [r for r in reached if is_exact(r, literal, chapter)]
    formulas = {}
    for r in ext:
        formulas.setdefault(r["formula_id"], []).append(r)
    for fid, group in formulas.items():
        sizes = {int(x.get("enum_size") or 1) for x in group}
        if sizes != {len(group)}:
            sys.exit(f"Formula {fid}: {len(group)} rows but enum_size {sorted(sizes)}: stopping.")
    resolved = sum(
        1 for g in formulas.values()
        if all(r in reached for r in g))
    single = [r for r in ext if int(r.get("enum_size") or 1) == 1]
    multi = [r for r in ext if int(r.get("enum_size") or 1) > 1]
    chap = [r for r in ext if r["dep_type"] == "chapter"]
    return {
        "extractable": len(ext),
        "reached": len(reached),
        "exact": len(exact),
        "formulas": len(formulas),
        "resolved": resolved,
        "single": (sum(1 for r in single if r in reached), len(single)),
        "multi": (sum(1 for r in multi if r in reached), len(multi)),
        "chapter": (sum(1 for r in chap if r in reached), len(chap)),
        "lost_internal": sum(1 for r in ext
                             if r["dep_type"] == "internal" and r not in reached),
        "lost_enum": sum(1 for r in ext
                         if r["dep_type"] == "explicit" and r not in reached),
        "degraded": len(reached) - len(exact),
        "false_positives": (len(unclaimed_edges(literal, rows))
                            + len(unclaimed_chapters(chapter, rows))),
    }


def emit_markdown(graph_path, csv_path, baseline=None):
    """Regenerable figures block. Every extraction figure in the thesis
    documents comes from here, never from transcription. With --baseline the
    block becomes the before/after comparison, which is the reportable result."""
    import datetime
    rows = load_record(csv_path)
    empty = {r["article"] for r in rows if r["dep_type"] == "none"}
    arts = sorted({r["article"] for r in rows}, key=int)
    now = _measure(graph_path, rows)
    before = _measure(baseline, rows) if baseline else None

    def rate(a, b):
        return f"{a}/{b} = {a / b:.2f}" if b else "n/a"

    print(f"<!-- generated by annotation_report.py --markdown on "
          f"{datetime.date.today().isoformat()}; do not edit by hand -->")
    print(f"\nArticles annotated: {len(arts)} ({', '.join(arts)}), of which "
          f"{len(empty)} contain no reference in the text "
          f"({', '.join(sorted(empty, key=int))}). "
          f"{len(rows) - len(empty)} references recorded, "
          f"{now['extractable']} extractable.\n")

    if before:
        print("| Measure | Before the patch | After |")
        print("|---|---|---|")
        rowspec = [
            ("**Recall per citing formula (headline)**",
             lambda d: f"**{rate(d['resolved'], d['formulas'])}**"),
            ("Recall, single-target formulas", lambda d: rate(*d["single"][::1])),
            ("Recall, enumeration members", lambda d: rate(*d["multi"][::1])),
            ("References reached", lambda d: rate(d["reached"], d["extractable"])),
            ("Reached at the cited level, not a coarser one",
             lambda d: rate(d["exact"], d["reached"])),
            ("Chapter references reached, every article of the chapter",
             lambda d: rate(*d["chapter"])),
            ("Lost to R5 (internal references)", lambda d: str(d["lost_internal"])),
            ("Lost to R9 (targets in an enumeration)",
             lambda d: str(d["lost_enum"])),
            ("False positives (edges with no matching reading)",
             lambda d: str(d["false_positives"])),
        ]
        for label, fn in rowspec:
            print(f"| {label} | {fn(before)} | {fn(now)} |")
    else:
        print("| Measure | Value |")
        print("|---|---|")
        print(f"| **Recall per citing formula (headline)** | "
              f"**{rate(now['resolved'], now['formulas'])}** |")
        print(f"| Recall, single-target formulas | {rate(*now['single'])} |")
        print(f"| Recall, enumeration members | {rate(*now['multi'])} |")
        print(f"| References reached | {rate(now['reached'], now['extractable'])} |")
        print(f"| Reached at the cited level | {rate(now['exact'], now['reached'])} |")
        print(f"| Chapter references reached, every article of the chapter | "
              f"{rate(*now['chapter'])} |")
        print(f"| Lost to R5 (internal references) | {now['lost_internal']} |")
        print(f"| Lost to R9 (targets in an enumeration) | {now['lost_enum']} |")
        print(f"| False positives (edges with no matching reading) | "
              f"{now['false_positives']} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", default="dataset/processed/gdpr_graph.json")
    parser.add_argument("--csv", default="annotation/references.csv")
    parser.add_argument("--markdown", action="store_true",
                        help="emit a markdown block for inclusion in the "
                             "methodology documents, so no figure is "
                             "transcribed by hand")
    parser.add_argument("--out",
                        help="write to this file instead of stdout. Preferred "
                             "over shell redirection: PowerShell's `>` writes "
                             "UTF-16, which check_consistency.py cannot read.")
    parser.add_argument("--baseline",
                        help="a second graph to compare against: turns the "
                             "markdown block into a before/after table. The "
                             "graph to pass is this project's first extraction "
                             "attempt, not GDPRtEXT, which has no reference "
                             "edges at all; the table therefore measures the "
                             "rules, not the existence of the layer.")
    args = parser.parse_args()

    if args.markdown:
        import contextlib, io
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            emit_markdown(args.graph, args.csv, args.baseline)
        if args.out:
            with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(buffer.getvalue())
            print(f"written to {args.out}")
        else:
            print(buffer.getvalue(), end="")
        return

    rows = load_record(args.csv)
    check_unmeasured_edges(args.graph, rows)
    literal, chapter = load_parser_edges(args.graph)

    def reached(row):
        return is_reached(row, literal, chapter)

    def exact(row):
        return is_exact(row, literal, chapter)

    by_article = defaultdict(list)
    for row in rows:
        by_article[row["article"]].append(row)

    print(f"{'art':>4} {'manual':>7} {'extractable':>12} {'found':>6} "
          f"{'recall':>7} {'para-ok':>8}")
    print("-" * 50)

    totals = Counter()
    for article, group in sorted(by_article.items(), key=lambda kv: int(kv[0])):
        # implicit dependencies have no denominator, external ones cannot be
        # nodes in the graph: both are excluded from recall
        extractable = [r for r in group if is_extractable(r)]
        found = [r for r in extractable if reached(r)]
        para_ok = [r for r in found if exact(r)]
        recall = len(found) / len(extractable) if extractable else float("nan")
        if not extractable:
            # nothing to measure: an article read and found empty, or one whose
            # references are all excluded from recall
            manual = 0 if all(r["dep_type"] == "none" for r in group) else len(group)
            print(f"{article:>4} {manual:>7} {0:>12} {0:>6} {'--':>7} {'--':>8}")
        else:
            print(f"{article:>4} {len(group):>7} {len(extractable):>12} "
                  f"{len(found):>6} {recall:>7.2f} {len(para_ok):>8}")
        if all(r["dep_type"] == "none" for r in group):
            totals["empty_articles"] += 1
            continue
        totals["manual"] += len(group)
        totals["extractable"] += len(extractable)
        totals["found"] += len(found)
        totals["para_ok"] += len(para_ok)

    print("-" * 50)
    recall = totals["found"] / totals["extractable"] if totals["extractable"] else 0
    print(f"{'all':>4} {totals['manual']:>7} {totals['extractable']:>12} "
          f"{totals['found']:>6} {recall:>7.2f} {totals['para_ok']:>8}")

    # Stratification by enumeration: a single formula citing many articles
    # ("Articles 15 to 22") yields one row per target. Those rows are the ones
    # the extractor handles best, so an undifferentiated aggregate tracks how
    # many lists the sample happens to contain rather than extraction quality.
    print(f"\nArticles read with no reference in the text: "
          f"{totals['empty_articles']}")

    print("\nStratified by enumeration:")
    print(f"{'stratum':<26} {'extractable':>12} {'found':>6} {'recall':>7}")
    strata = {
        "single-target formulas": lambda r: int(r.get("enum_size") or 1) == 1,
        "enumeration members": lambda r: int(r.get("enum_size") or 1) > 1,
    }
    for label, keep in strata.items():
        sel = [r for r in rows if is_extractable(r) and keep(r)]
        hit = [r for r in sel if reached(r)]
        rate = len(hit) / len(sel) if sel else float("nan")
        print(f"{label:<26} {len(sel):>12} {len(hit):>6} {rate:>7.2f}")

    # Recall counted once per citing formula rather than per target.
    formulas = {}
    for row in rows:
        if not is_extractable(row):
            continue
        key = row["formula_id"]
        formulas.setdefault(key, []).append(row)
    for fid, group in formulas.items():
        sizes = {int(x.get("enum_size") or 1) for x in group}
        if sizes != {len(group)}:
            sys.exit(f"Formula {fid}: {len(group)} rows but enum_size {sorted(sizes)}: stopping.")        
    hit = sum(1 for g in formulas.values() if all(reached(r) for r in g))
    print(f"\nPer citing formula (fully resolved): {hit} / {len(formulas)} "
          f"= {hit / len(formulas):.2f}")

    chap = [r for r in rows if is_extractable(r) and r["dep_type"] == "chapter"]
    print(f"Chapter references reached, every article of the chapter: "
          f"{sum(1 for r in chap if reached(r))} / {len(chap)}")

    print("\nBy dependency type (manual rows):")
    for dep_type, count in Counter(r["dep_type"] for r in rows).most_common():
        print(f"  {dep_type:<10} {count}")

    # Cross-check: parser edges on annotated articles not accounted for in the CSV.
    unclaimed = (unclaimed_edges(literal, rows)
                 + unclaimed_chapters(chapter, rows))

    print("\nParser edges on annotated articles with no matching CSV row "
          "(candidate false positives):")
    if unclaimed:
        for source, target in unclaimed:
            print(f"  {source} -> {target}")
    else:
        print("  none")



    # Reference edges leaving the annotated articles, by kind. With the totals
    # printed by profile_graph.py they give the number of edges that lie outside
    # every sample. Section expansions need no line: check_unmeasured_edges has
    # already stopped the report if any leaves an annotated article.
    annotated = {r["article"] for r in rows}

    def leaving(edges):
        return sum(len(targets) for source, targets in edges.items()
                   if (m := re.match(r"article(\d+)", source))
                   and m.group(1) in annotated)

    print("\nReference edges leaving the annotated articles:")
    print(f"  cites_text     {leaving(literal)}")
    print(f"  cites_chapter  {leaving(chapter)}")


if __name__ == "__main__":
    main()