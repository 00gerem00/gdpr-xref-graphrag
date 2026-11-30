"""Structural facts about the Regulation and how the graph models it.

Single source for the facts that several scripts need: the articles whose
structure departs from the usual article/paragraph/point nesting, and the
mapping from a clause as cited in law ("Art. 17(3)(d)") to a node identifier.

This module exists because those facts were previously duplicated across
`test_references.py`, `annotation_report.py` and `profile_graph.py` in three
slightly different versions, and one of them silently fell out of date: it
listed fifteen articles with no numbered paragraphs where there are sixteen.
Nothing broke, because the missing article was never annotated — which is
precisely what makes that class of defect dangerous.
"""

import re

__all__ = [
    "NO_NUMBERED_PARAGRAPHS", "SPLIT_ACROSS_CHILDREN", "DEFINITIONS_ARTICLE",
    "clause_to_node", "article_of", "level", "CHAPTERS", "chapter_articles", 
    "chapter_of",
]

# Articles with no numbered paragraph in the official text. GDPRtEXT still
# models their text under numbered children, so `article16-1` is a convention
# of the graph, not a provision of the Regulation. A gold unit here is cited as
# "Art. 16", never "Art. 16(1)".
NO_NUMBERED_PARAGRAPHS = {10, 16, 19, 29, 31, 44, 48, 50, 59, 63,
                          67, 86, 87, 95, 96, 98}

# Of those, the ones whose text is split across more than one child. Appending
# "-1" reaches only part of the article, so they need the children enumerated.
SPLIT_ACROSS_CHILDREN = {67: 2}

# Art. 4 is structurally unique: a chapeau at article level — the only text the
# graph holds on an article node — followed by 26 numbered definitions. Its
# children have the shape of paragraphs and are not paragraphs.
DEFINITIONS_ARTICLE = 4

_SUFFIXES = re.compile(
    r"\s*(chapeau|tail|closing subpara\w*|first subpara\w*|second subpara\w*)\s*",
    re.IGNORECASE,
)


def article_of(node_id):
    """Article number from a node identifier, or None."""
    m = re.match(r"article(\d+)", str(node_id))
    return int(m.group(1)) if m else None


def level(node_id):
    """article / paragraph / definition / point.

    The identifier alone is not enough: `article4-1` has the shape of a
    paragraph and is the definition of 'personal data'.
    """
    parts = str(node_id).split("-")
    if not parts[0].startswith("article"):
        return None
    if len(parts) == 2 and article_of(node_id) == DEFINITIONS_ARTICLE:
        return "definition"
    return {1: "article", 2: "paragraph"}.get(len(parts), "point")


def clause_to_node(clause):
    """'17(3)(d)' -> ['article17-3-d'].

    Returns a list because an article with no numbered paragraphs may have its
    text spread over several children: "Art. 67" reaches two nodes, and a
    caller that assumed one would silently see half the article.

    Annotation suffixes such as 'chapeau' or 'second subpara' denote the text
    of the clause itself, which lives on the node named by the numeric part:
    unnumbered subparagraphs are not modelled (defect R10).
    """
    clause = _SUFFIXES.sub("", str(clause)).strip()
    parts = re.findall(r"\d+|\([a-z]\)", clause)
    if not parts:
        return []
    head, rest = parts[0], [p.strip("()") for p in parts[1:]]
    if rest and int(head) in NO_NUMBERED_PARAGRAPHS and rest[0].isalpha():
        # Art. 50 has points but no numbered paragraph: "Art. 50(a)" is the node
        # article50-1-a, under the paragraph the graph adds by convention.
        return ["-".join([f"article{head}", "1"] + rest)]
    if rest:
        return ["-".join([f"article{head}"] + rest)]
    number = int(head)
    if number in SPLIT_ACROSS_CHILDREN:
        return [f"article{head}-{i}"
                for i in range(1, SPLIT_ACROSS_CHILDREN[number] + 1)]
    if number in NO_NUMBERED_PARAGRAPHS:
        return [f"article{head}-1"]
    return [f"article{head}"]


# Chapters of the Regulation and the articles each contains, from the official
# text. Defined here rather than read from the graph's hierarchy, so that a
# check of the chapter expansions does not compare the graph with itself.
CHAPTERS = {"I": (1, 4), "II": (5, 11), "III": (12, 23), "IV": (24, 43),
            "V": (44, 50), "VI": (51, 59), "VII": (60, 76), "VIII": (77, 84),
            "IX": (85, 91), "X": (92, 93), "XI": (94, 99)}


def chapter_articles(label):
    """'Chapter IX' -> {'article85', ..., 'article91'}; empty if not a chapter."""
    m = re.fullmatch(r"\s*Chapter\s+([IVX]+)\s*", str(label))
    if not m or m.group(1) not in CHAPTERS:
        return set()
    first, last = CHAPTERS[m.group(1)]
    return {f"article{n}" for n in range(first, last + 1)}


def chapter_of(node_id):
    """Roman numeral of the chapter containing a node's article, or None."""
    number = article_of(node_id)
    for roman, (first, last) in CHAPTERS.items():
        if number is not None and first <= number <= last:
            return roman
    return None


# Clauses replaced by the corrigendum of 23 May 2018 (OJ L 127), identified from
# the publisher's markers in the English consolidated text, in block form
# (U+25BC C1) and in-line form (U+25BA C1). The list and the method are in
# annotation/corrigendum.md; the attribution is checked by
# src/check_corrigendum.py.
CORRIGENDUM_REPLACED = frozenset({
    "article37-1-c", "article41-3", "article41-5", "article42-7",
    "article43-3", "article43-6", "article57-1-p", "article64-1-c",
    "article64-6", "article64-7", "article64-8", "article65-1-a",
    "article69-2", "article70-1-l", "article70-1-o", "article70-1-p",
})

# Of those, the clauses whose cross-references differ from the text in force,
# also checked by src/check_corrigendum.py.
CORRIGENDUM_DIVERGENT = frozenset({
    "article64-1-c", "article64-8", "article69-2",
    "article70-1-l", "article70-1-o", "article70-1-p",
})

# A divergent clause is by definition a replaced one. Checked with an explicit
# exception rather than assert, which python -O would skip without a word.
if not CORRIGENDUM_DIVERGENT <= CORRIGENDUM_REPLACED:
    raise ValueError("gdpr_structure: a divergent clause is missing from "
                     f"the replaced ones: {sorted(CORRIGENDUM_DIVERGENT - CORRIGENDUM_REPLACED)}")