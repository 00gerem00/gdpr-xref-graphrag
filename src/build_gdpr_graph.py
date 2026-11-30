#!/usr/bin/env python3
# =============================================================================
# build_gdpr_graph.py
#
# Builds a multi-layer GDPR knowledge graph for GraphRAG multi-hop retrieval.
#
# PROJECT LAYOUT (run from the project root "Tesi Magistrale"):
#   dataset/raw/GDPRtEXT/   cloned GDPRtEXT repo (input)
#   dataset/processed/      generated graph (output)
#   src/build_gdpr_graph.py this file
#
# PREREQUISITES (from the project root, venv active):
#   pip install -r requirements.txt
#   git clone https://github.com/coolharsh55/GDPRtEXT.git dataset/raw/GDPRtEXT
#
# RUN:
#   python src/build_gdpr_graph.py
# =============================================================================

import os
import re
import json
import pickle
from collections import Counter, defaultdict

import rdflib
from rdflib import Graph, RDFS, URIRef
import networkx as nx
from references import citations_in, resolve

REPO_DIR = os.path.join("dataset", "raw", "GDPRtEXT")
OUT_DIR = os.path.join("dataset", "processed")

ELI_DESC = URIRef("http://data.europa.eu/eli/ontology#description")
ELI_TITLE = URIRef("http://data.europa.eu/eli/ontology#title")
INVOLVES = URIRef("https://w3id.org/GDPRtEXT#involves")

HIERARCHY_PREDICATES = {
    "is_part_of", "isPartOfArticle", "isPartOfChapter", "isPartOfSection",
    "isPartOfPoint", "hasPoint", "hasSubPoint", "hasArticle", "hasChapter",
    "hasSection", "hasRecital",
}

# GDPRtEXT ontology layer (concept nodes, isDefinedBy and involves edges).
# Excluded: no stated linking criterion and no validation. See docs/GRAPH_CONSTRUCTION.md.
INCLUDE_CONCEPTS = False

def normalise_id(uri):
    s = str(uri)
    for separator in ["gdpr#", "resources/GDPRtEXT#", "GDPRtEXT#"]:
        if separator in s:
            return s.split(separator)[-1]
    return s.split("#")[-1]


def node_kind(node_id):
    if node_id == "GDPR":
        return "root"
    if node_id.startswith("citation"):
        return "citation"
    if node_id.startswith("recital"):
        return "recital"
    if node_id.startswith("article"):
        return "clause"
    if node_id.startswith("chapter"):
        return "section" if "-" in node_id else "chapter"
    return "concept"


def load_layers():
    text_path = os.path.join(REPO_DIR, "gdpr.ttl")
    onto_path = os.path.join(REPO_DIR, "docs", "ontology.ttl")
    if not os.path.exists(text_path):
        raise FileNotFoundError(
            f"Could not find {text_path}. Clone GDPRtEXT first:\n"
            f"  git clone https://github.com/coolharsh55/GDPRtEXT.git dataset/raw/GDPRtEXT"
        )
    print("Loading GDPRtEXT layers...")
    g_text = Graph(); g_text.parse(text_path, format="turtle")
    g_onto = Graph(); g_onto.parse(onto_path, format="turtle")
    print(f"  text layer:    {len(g_text)} triples")
    print(f"  ontology file: {len(g_onto)} triples"
          + ("" if INCLUDE_CONCEPTS else " (loaded, not used)"))
    return g_text, g_onto


def _normalise_text(value):
    """Normalise a text literal for storage and comparison.

    Line endings are normalised because a git checkout on Windows may convert
    LF to CRLF, which would otherwise make the exported graph differ between
    environments for the same source revision (see methodology, defect R7).
    """
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def _match_key(value):
    """Whitespace-insensitive key used to align a turtle literal with gdpr.json."""
    return " ".join(_normalise_text(value).split())


def _load_article_headings():
    """Article headings, absent from GDPRtEXT, extracted from the consolidated
    text by src/extract_headings.py. Keyed by article number as a string."""
    path = os.path.join(OUT_DIR, "article_headings.json")
    if not os.path.exists(path):
        print("  article headings: not found, article nodes will stay empty"
              " (run src/extract_headings.py)")
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
    

def _load_text_layout(repo_dir):
    """Return {match_key: (owner_node_id, position)} taken from GDPRtEXT's gdpr.json.

    Two source defects are addressed here (see methodology, defect R6):

    1. Some clause nodes in gdpr.ttl carry more than one eli:description literal:
       the numbered paragraph plus an unnumbered closing subparagraph. RDF is
       unordered and the document order of the turtle does not reliably reflect
       reading order (verified: 5 of 8 cases only), so `position` supplies it.

    2. For 4 of those 8 blocks the turtle attaches the subparagraph to the wrong
       paragraph node (e.g. the closing subparagraph of Article 6(3) is attached
       to article6-2). `owner_node_id` re-attaches each block to the paragraph it
       actually follows in gdpr.json, which stores the article's blocks in
       reading order inside `contents`.

    This is a uniform structural rule applied to every block, not a per-case
    correction: the blocks are re-attached to the paragraph that precedes them in
    the source's own structure. Returns an empty mapping if gdpr.json is absent,
    in which case the turtle's attribution and order are kept unchanged.
    """
    json_path = os.path.join(repo_dir, "gdpr.json")
    if not os.path.exists(json_path):
        print("  WARNING: gdpr.json not found; multi-block ordering and "
              "re-attribution disabled. Text may be lost (defect R6).")
        return {}
    with open(json_path, encoding="utf-8") as handle:
        source = json.load(handle)

    layout, counter = {}, [0]

    def register(text, owner):
        if not (isinstance(text, str) and text.strip()):
            return
        key = _match_key(text)
        if key not in layout:
            layout[key] = (owner, counter[0])
        counter[0] += 1

    def walk_article(article):
        number = article.get("number")
        base = f"article{number}"
        current = None  # paragraph the following unnumbered blocks belong to

        def descend(node):
            nonlocal current
            if isinstance(node, dict):
                kind, num = node.get("type"), node.get("number")
                if kind == "point" and num is not None:
                    current = f"{base}-{num}"
                    register(node.get("text"), current)
                elif num is None and kind in ("text", "subpoint"):
                    # unnumbered continuation: belongs to the preceding paragraph,
                    # or to the article itself when it precedes paragraph 1
                    register(node.get("text"), current or base)
                for value in node.values():
                    descend(value)
            elif isinstance(node, list):
                for item in node:
                    descend(item)

        descend(article.get("contents", []))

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
    return layout


def build_base_graph(g_text, g_onto, layout=None):
    G = nx.MultiDiGraph()
    layout = layout or {}

    # Collect every description literal per node instead of overwriting.
    # Assigning in a loop kept only the last literal, silently discarding the
    # other block on the 8 nodes that carry two (defect R6).
    raw_blocks = defaultdict(list)
    for subject, _, obj in g_text.triples((None, ELI_DESC, None)):
        text = _normalise_text(obj)
        if text:
            raw_blocks[normalise_id(subject)].append(text)

    recovered = sum(len(v) - 1 for v in raw_blocks.values() if len(v) > 1)
    multi_nodes = sorted(n for n, v in raw_blocks.items() if len(v) > 1)

    # Only nodes that carry more than one literal are affected by defect R6, so
    # re-attribution is restricted to them. Single-literal nodes keep the
    # turtle's attribution unchanged: GDPRtEXT models unnumbered articles as
    # `articleN-1`, and rewriting those would change ids that the hierarchy and
    # reference layers depend on.
    owned, unmatched, moved = defaultdict(list), [], []
    for nid, parts in raw_blocks.items():
        if len(parts) == 1:
            owned[nid].append((0, parts[0]))
            continue
        for fallback_pos, part in enumerate(parts):
            owner, position = layout.get(_match_key(part), (None, None))
            if owner is None:
                unmatched.append(nid)
                owned[nid].append((fallback_pos, part))
                continue
            if owner != nid:
                moved.append((nid, owner, part[:60]))
            owned[owner].append((position, part))

    clause_text = {}
    for nid, parts in owned.items():
        parts.sort(key=lambda pair: pair[0])
        clause_text[nid] = "\n\n".join(part for _, part in parts)
        G.add_node(nid, kind=node_kind(nid), text=clause_text[nid])


    print(f"\nClauses/recitals with text: {len(clause_text)}")
    print(f"  nodes carrying multiple text blocks in the source: {len(multi_nodes)}")
    print(f"  extra blocks recovered (would have been overwritten): {recovered}")
    if multi_nodes:
        print(f"    {', '.join(multi_nodes)}")
    if moved:
        print(f"  blocks re-attached to the correct paragraph: {len(moved)}")
        for src_id, dst_id, snippet in sorted(moved):
            print(f"    {src_id} -> {dst_id}: {snippet}...")
    if unmatched:
        print(f"  WARNING: {len(set(unmatched))} node(s) had text absent from gdpr.json; "
              f"turtle attribution kept: {', '.join(sorted(set(unmatched))[:8])}")

    hierarchy_edges = 0
    for subject, predicate, obj in g_text:
        pred_label = str(predicate).split("#")[-1].split("/")[-1]
        if pred_label in HIERARCHY_PREDICATES:
            a, b = normalise_id(subject), normalise_id(obj)
            for n in (a, b):
                if n not in G:
                    G.add_node(n, kind=node_kind(n), text=clause_text.get(n, ""))
            G.add_edge(a, b, rel="hierarchy", sub=pred_label)
            hierarchy_edges += 1

    concept_edges = 0
    involves_edges = 0
    if INCLUDE_CONCEPTS:
        concept_labels = {}
        for subject, _, obj in g_onto.triples((None, RDFS.label, None)):
            concept_labels[normalise_id(subject)] = str(obj)

        for subject, _, obj in g_onto.triples((None, RDFS.isDefinedBy, None)):
            concept, clause = normalise_id(subject), normalise_id(obj)
            if concept not in G:
                G.add_node(concept, kind="concept", text=concept_labels.get(concept, concept))
            if clause in G:
                G.add_edge(clause, concept, rel="concept", sub="isDefinedBy")
                concept_edges += 1

        for subject, _, obj in g_onto.triples((None, INVOLVES, None)):
            c1, c2 = normalise_id(subject), normalise_id(obj)
            for c in (c1, c2):
                if c not in G:
                    G.add_node(c, kind="concept", text=concept_labels.get(c, c))
            G.add_edge(c1, c2, rel="concept", sub="involves")
            involves_edges += 1

    print(f"  hierarchical edges: {hierarchy_edges}")
    if INCLUDE_CONCEPTS:
        print(f"  concept edges (isDefinedBy): {concept_edges}")
        print(f"  concept edges (involves):    {involves_edges}")
    else:
        print("  concept layer: excluded (INCLUDE_CONCEPTS = False)")

        
    headings = _load_article_headings()
    attached = 0
    for number, heading in headings.items():
        nid = f"article{number}"
        if nid not in G:
            continue
        # Article nodes are containers: GDPRtEXT gives them no text, so an edge
        # landing on one reaches nothing. The heading is the only text that
        # belongs to the article as a whole. Kept in its own attribute so a
        # consumer can tell a heading from operative text, and copied into
        # `text` only where that is empty, never overwriting Art. 4's chapeau.
        G.nodes[nid]["heading"] = heading
        if not (G.nodes[nid].get("text") or "").strip():
            G.nodes[nid]["text"] = heading
            attached += 1
    print(f"  article headings attached: {attached} / {len(headings)}")

    # Chapter and section titles. GDPRtEXT carries them as eli:title, but these
    # nodes were created from the hierarchy triples alone and held nothing.
    # Unlike article headings they are stored in `heading` only: no reference
    # edge lands on a chapter or section, and hub nodes are excluded from
    # traversal, so the reason for copying article headings into `text` does
    # not apply. The build stops unless every chapter and section node receives
    # exactly one title, since an identifier that failed to match would
    # otherwise leave a node empty without notice.
    structural = {n for n in G if node_kind(n) in ("chapter", "section")}
    titled = Counter()
    for subject, _, obj in g_text.triples((None, ELI_TITLE, None)):
        nid = normalise_id(subject)
        if nid not in structural:
            raise SystemExit(f"eli:title on {nid}, which is not a chapter or "
                             f"section node: stopping.")
        G.nodes[nid]["heading"] = _normalise_text(obj)
        titled[nid] += 1
    if set(titled) != structural or any(c != 1 for c in titled.values()):
        raise SystemExit(f"Titles attached to {len(titled)} of {len(structural)} "
                         f"chapter and section nodes, "
                         f"{sum(c > 1 for c in titled.values())} of them more "
                         f"than once: stopping.")
    by_kind = Counter(node_kind(n) for n in titled)
    print(f"  chapter and section titles attached: {by_kind['chapter']} chapters, "
          f"{by_kind['section']} sections")
    return G, clause_text


def _build_chapter_map(G):
    """From the graph hierarchy, map each chapter id (e.g. 'chapterIX') to the set
    of article numbers it contains. Used to expand chapter references into edges."""
    chap_articles = {}
    for u, v, d in G.edges(data=True):
        if d.get("sub") == "isPartOfChapter" and v.startswith("chapter"):
            m = re.match(r"article(\d+)", u)
            if m:
                chap_articles.setdefault(v, set()).add(m.group(1))
    return chap_articles


def _build_section_map(G):
    """From the graph hierarchy, map each section id (e.g. 'chapterVII-2') to the
    set of article numbers it contains. Used to expand "this Section"."""
    sec_articles = {}
    for u, v, d in G.edges(data=True):
        if d.get("sub") == "isPartOfSection" and v.startswith("chapter"):
            m = re.match(r"article(\d+)", u)
            if m:
                sec_articles.setdefault(v, set()).add(m.group(1))
    return sec_articles


# Roman-numeral chapter tokens the GDPR text uses, mapped to graph chapter ids.
_ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"]


def enrich_with_references(G, clause_text):
    """Add reference edges extracted from clause text.

    Two kinds of reference are recovered:
      1. article-to-article, resolved to the granularity the text specifies
         (paragraph or point, not the bare article: R1), including internal
         references (R5) and every target of an enumeration (R9), and excluding
         references to provisions of other instruments (R11). The rules and the
         order they run in are in references.py.
      2. article-to-chapter ("Chapter IX"), expanded into edges to every article
         of that chapter, using the hierarchy already in the graph.
         The citation is literal; its expansion into articles follows from the
         structure of the Regulation, and each edge is more specific than the
         text, so these edges are kept under a separate `sub` (R2).
         "this Chapter" is expanded to the chapter of the citing article.
      3. article-to-section: "this Section" is expanded in the same way, to
         the section of the citing article, under its own `sub`,
         `cites_section`. Art. 63(1) is the only citation of a section in the
         Regulation; no section is cited by number.

    Remaining limitation: unnumbered subparagraphs are not modelled upstream
    (R10), so a reference to one resolves to its paragraph; the full wording is
    retained on the edge in `cites_text` so the degradation stays visible.
    Implicit dependencies, real in law but carrying no citation, are out of
    reach by construction and are not extracted."""
    chap_articles = _build_chapter_map(G)
    sec_articles = _build_section_map(G)
    node_exists = lambda n: n in G

    reference_edges = 0
    degraded = 0
    chapter_ref_edges = 0
    section_ref_edges = 0
    for node_id, text in clause_text.items():
        if not node_id.startswith("article"):
            continue
        sm = re.match(r"article(\d+)(?:-(\d+))?", node_id)
        if not sm:
            continue
        source_article = sm.group(1)
        source_paragraph = sm.group(2) or ""

        # 1) article-to-article, at the granularity the text specifies
        for citation in citations_in(text, source_article, source_paragraph):
            target = resolve(citation, node_exists)
            if target is None or target == node_id:
                continue
            deepest = citation.target_levels()[0]
            if target != deepest:
                degraded += 1
            G.add_edge(node_id, target, rel="reference", sub="cites_text",
                       cites_text=citation.raw,
                       cited_level=deepest,
                       internal=citation.internal)
            reference_edges += 1

        # 2) article-to-chapter: "Chapter IX" -> edges to every article in it.
        # "this Chapter" cites the chapter containing the citing article and is
        # expanded the same way: under the hub exclusion of the usage note, the
        # other articles of a chapter are not reachable from one another, so
        # unlike "this Article" the step is not redundant (Art. 44(1)). Chapters
        # are collected in a set first, so a chapter cited twice in one clause
        # yields its edges once.
        chap_ids = {f"chapter{rm.group(1).upper()}"
                    for rm in re.finditer(r"Chapter\s+([IVXLC]+)\b", text)
                    if rm.group(1).upper() in _ROMAN}
        if re.search(r"\bthis\s+Chapter\b", text):
            chap_ids |= {c for c, arts in chap_articles.items()
                         if source_article in arts}
        for chap_id in sorted(chap_ids):
            for target_num in sorted(chap_articles.get(chap_id, []), key=int):
                if target_num == source_article:
                    continue
                target = f"article{target_num}"
                if target not in G:
                    G.add_node(target, kind="clause", text=clause_text.get(target, ""))
                G.add_edge(node_id, target, rel="reference", sub="cites_chapter")
                chapter_ref_edges += 1

        # 3) article-to-section: "this Section" cites the section containing
        # the citing article and is expanded as "this Chapter" is, for the same
        # reason: section nodes are hubs, so without these edges the other
        # articles of the section are not reachable from the citing clause.
        if re.search(r"\bthis\s+Section\b", text):
            sec_ids = sorted(s for s, arts in sec_articles.items()
                             if source_article in arts)
            if not sec_ids:
                raise SystemExit(f"{node_id} cites \"this Section\" but its "
                                 f"article lies in no section: stopping.")
            for sec_id in sec_ids:
                for target_num in sorted(sec_articles[sec_id], key=int):
                    if target_num == source_article:
                        continue
                    G.add_edge(node_id, f"article{target_num}",
                               rel="reference", sub="cites_section")
                    section_ref_edges += 1

    print(f"  article-article references extracted: {reference_edges}")
    print(f"    of which degraded to a coarser level: {degraded}")
    print(f"  article-chapter references expanded:  {chapter_ref_edges}")
    print(f"  article-section references expanded:  {section_ref_edges}")
    return G

def flag_hubs(G):
    hubs = {"GDPR"} | {n for n in G.nodes if n.startswith("chapter")}
    for node_id, data in G.nodes(data=True):
        data["is_hub"] = node_id in hubs
    print(f"\nHub nodes flagged: {len(hubs)} (GDPR root, chapters and sections)")
    return G, hubs


def sanity_checks(G, hubs):
    G_sem = nx.MultiDiGraph()
    G_sem.add_nodes_from((n, d) for n, d in G.nodes(data=True) if n not in hubs)
    for u, v, d in G.edges(data=True):
        if u not in hubs and v not in hubs and d["rel"] in ("concept", "reference"):
            G_sem.add_edge(u, v, **d)
    print("\nSanity checks:")
    if G_sem.has_node("article9-2-j") and G_sem.has_node("article89"):
        try:
            p = nx.shortest_path(G_sem.to_undirected(), "article9-2-j", "article89")
            print(f"  Art.9(2)(j) -> Art.89: {' -> '.join(p)} ({len(p)-1} hop)")
        except nx.NetworkXNoPath:
            print("  Art.9(2)(j) -> Art.89: no path")
    # verifica dei rimandi dell'art.89 ai diritti (il caso che prima falliva)
    out89 = sorted({v for u, v, d in G.edges(data=True)
                    if d.get("rel") == "reference" and u.startswith("article89")})
    print(f"  Art.89 references -> {out89}")


def export(G, hubs):
    # Nodes and edges are written in a fixed order. The build iterates over the
    # RDF graph and over sets, whose order is not stable between runs, so the
    # same input produced files identical in content but not in order (found on
    # 28 September 2026). Sorting here fixes the order of every export at once.
    def edge_key(edge):
        u, v, d = edge
        return (str(u), str(v), d.get("rel", ""), d.get("sub", ""),
                d.get("cites_text", ""), d.get("cited_level", ""),
                str(d.get("internal", False)))
    ordered = G.__class__()
    ordered.graph.update(G.graph)
    ordered.add_nodes_from(sorted(G.nodes(data=True), key=lambda nd: str(nd[0])))
    ordered.add_edges_from(sorted(G.edges(data=True), key=edge_key))
    G = ordered
        
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "gdpr_graph.pkl"), "wb") as f:
        pickle.dump(G, f)
    G_simple = nx.DiGraph()
    for n, d in G.nodes(data=True):
        G_simple.add_node(n, kind=d.get("kind", ""), is_hub=str(d.get("is_hub", False)),
                          text=d.get("text", "")[:5000], heading=d.get("heading", ""))
    for u, v, d in G.edges(data=True):
        if G_simple.has_edge(u, v):
            # GraphML cannot hold parallel edges. One dependency reached by more
            # than one citation stays one edge, but no wording is dropped: which
            # one survived would otherwise be arbitrary, and a reference degraded
            # to a coarser level (R10) would become invisible.
            prev = G_simple[u][v]
            if d.get("cites_text"):
                prev["cites_text"] = "; ".join(
                    filter(None, [prev.get("cites_text"), d["cites_text"]]))
        else:
            G_simple.add_edge(u, v, rel=d.get("rel", ""), sub=d.get("sub", ""),
                              cites_text=d.get("cites_text", ""),
                              cited_level=d.get("cited_level", ""),
                              internal=str(d.get("internal", False)))
    # binary handle: write_graphml emits bytes, bypassing newline translation
    with open(os.path.join(OUT_DIR, "gdpr_graph.graphml"), "wb") as f:
        nx.write_graphml(G_simple, f)
    node_kinds = defaultdict(int)
    for _, d in G.nodes(data=True):
        node_kinds[d.get("kind", "?")] += 1
    edge_rels = defaultdict(int)
    for _, _, d in G.edges(data=True):
        edge_rels[d.get("rel", "?")] += 1
    payload = {
        "metadata": {
            "source": "GDPRtEXT (CC-BY-4.0) enriched with article-article references extracted from the official text",
            "nodes_total": G.number_of_nodes(), "edges_total": G.number_of_edges(),
            "graphml_edges": G_simple.number_of_edges(),
            "hub_nodes": sorted(hubs), "node_kinds": dict(node_kinds),
            "edge_relations": dict(edge_rels),
            "usage_note": ("For multi-hop, exclude hub_nodes and prefer edges with rel "
                           + ("in {concept, reference}." if INCLUDE_CONCEPTS
                              else "= reference.")),
        },
        "nodes": [{"id": n, "kind": d.get("kind", ""), "is_hub": d.get("is_hub", False),
                   "text": d.get("text", ""), "heading": d.get("heading", "")} for n, d in G.nodes(data=True)],
        # The JSON keeps every edge, including parallel ones: unlike GraphML it
        # is not constrained to a simple graph, so no citation is merged here.
        "edges": [{"source": u, "target": v, "rel": d.get("rel", ""),
                   "sub": d.get("sub", ""),
                   "cites_text": d.get("cites_text", ""),
                   "cited_level": d.get("cited_level", ""),
                   "internal": d.get("internal", False)}
                  for u, v, d in G.edges(data=True)],
    }
    # newline="\n" prevents Windows from translating LF to CRLF on write, so the
    # exported file is byte-identical across platforms for the same input
    # (defect R7).
    with open(os.path.join(OUT_DIR, "gdpr_graph.json"), "w",
              encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print("\nExported to", OUT_DIR + ":")
    for fn in ["gdpr_graph.json", "gdpr_graph.graphml", "gdpr_graph.pkl"]:
        print(f"  {fn}: {os.path.getsize(os.path.join(OUT_DIR, fn))//1024} KB")

def main():
    g_text, g_onto = load_layers()
    layout = _load_text_layout(REPO_DIR)
    G, clause_text = build_base_graph(g_text, g_onto, layout)
    G = enrich_with_references(G, clause_text)
    G, hubs = flag_hubs(G)
    sanity_checks(G, hubs)
    export(G, hubs)
    print("\nDone.")


if __name__ == "__main__":
    main()
