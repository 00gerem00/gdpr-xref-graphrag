"""Cross-reference extraction from the text of Regulation (EU) 2016/679.

Isolated from graph construction so the rules can be tested without rebuilding
the graph. `build_gdpr_graph.py` calls `citations_in` and `resolve`; everything
else here is internal.

The rules address four defects recorded in REGISTRO.md, and the order in which
they are applied is not arbitrary:

  R11  references to a provision of another instrument ("Article 25(6) of
       Directive 95/46/EC") are masked out first, before anything else runs.
       Their shape is indistinguishable from an internal GDPR citation, and a
       single unmasked one produces a false-positive edge. The pre-patch build 
       produced one false positive on the development sample, and it was of exactly
       this kind: "Article 26(2) of Directive 95/46/EC" in Art. 46(5) became an edge to 
       Art. 26 of the GDPR.

       The anaphoric form is masked too: "Articles 12 to 15 of that Directive"
       (Art. 2(4)) cites another instrument even though the instrument is named
       earlier in the sentence. It is distinguished from "Article 45(3) of this
       Regulation" (Art. 97(2)(a)), which cites the GDPR itself and must resolve
       normally. This was found by the held-out sample, where the unmasked form
       produced four edges to Arts. 12-15 of the GDPR. 

       "Thereof" is resolved the same way: in "Article 8 of Regulation (EU)
       No 182/2011, in conjunction with Article 5 thereof" (Art. 93(3)) it
       resumes the instrument cited just before it. It is masked only when the
       nearest preceding article citation in the same sentence was masked as
       external. Found on 6 October by a search of anaphoric forms across all
       99 articles, outside both samples.

  R1   a citation carries the level the text specifies. The previous
       implementation returned a set of article *numbers*, so the paragraph was
       discarded before an edge was ever created.

  R9   every target of an enumeration yields a citation. Two mechanisms were
       measured: elliptical continuation, where a target omits the citation head
       ("Article 46 or 47"), and deduplication, which followed from returning a
       set of article numbers rather than a list of citations.

  R5   internal references ("paragraph 1", "paragraph 1 of this Article",
       "point (b) of this paragraph") resolve to the citing article's own
       clauses. Internal ranges ("paragraphs 1 to 4") are expanded by the same
       code path as external ones: R5 previously blocked that path before it ran,
       which is why the two defects had to be fixed together rather than in
       sequence.
"""

import re
from dataclasses import dataclass, field

__all__ = ["Citation", "citations_in", "resolve"]

# Bounded so a malformed match cannot expand into hundreds of targets.
MAX_RANGE = 30


@dataclass(frozen=True)
class Citation:
    """One cited target. `raw` is the wording that produced it, kept so a
    reference degraded by resolution (§5.2b) stays inspectable on the edge."""

    article: str          # article number, as a string
    paragraph: str = ""   # paragraph number, "" when the text cites the article
    point: str = ""       # point letter, "" when the text cites no point
    raw: str = ""
    internal: bool = False

    def target_levels(self):
        """Node ids from most to least specific, for resolution with fallback."""
        out = []
        base = f"article{self.article}"
        if self.paragraph and self.point:
            out.append(f"{base}-{self.paragraph}-{self.point}")
        if self.paragraph:
            out.append(f"{base}-{self.paragraph}")
        out.append(base)
        return out


# --- R11: mask external instruments -----------------------------------------

_EXTERNAL = re.compile(
    r"""(
        Article\s+\d+(?:\(\d+\))?(?:\([a-z]\))?\s+of\s+
            (?:Directive|Regulation|Decision)[^,;.)]*
      | Articles?\s+\d+(?:\s*(?:to|,|and|or)\s*\d+)*(?:\(\d+\))?\s+of\s+
            (?:that|the\s+said|the\s+aforementioned)\s+
            (?:Directive|Regulation|Decision)
      | (?:Directive|Decision)\s+\d+/\d+(?:/[A-Z]+)*
      | Regulation\s*\((?:EC|EU|EEC|Euratom)\)\s*(?:No\s*)?\d+/\d+
    )""",
    re.VERBOSE | re.IGNORECASE,
)


# "Article 8 of Regulation (EU) No 182/2011, in conjunction with Article 5
# thereof" (Art. 93(3)): "thereof" resumes the instrument cited just before it.
# Masked only when the nearest preceding article citation in the same sentence
# was itself masked as external, so a "thereof" resuming the GDPR still resolves.
_THEREOF = re.compile(
    r"Articles?\s+\d+(?:\(\d+\))?(?:\([a-z]\))?(?:\s*(?:to|,|and|or)\s*\d+)*"
    r"\s+thereof\b",
    re.IGNORECASE,
)
_ARTICLE_HEAD = re.compile(r"Articles?\s+\d+", re.IGNORECASE)


def _mask_external(text):
    """Blank out external-instrument references, preserving offsets so the
    remaining patterns see the same string length."""
    spans = [m.span() for m in _EXTERNAL.finditer(text)]
    for m in _THEREOF.finditer(text):
        sentence_start = max(text.rfind(".", 0, m.start()),
                             text.rfind(";", 0, m.start())) + 1
        heads = list(_ARTICLE_HEAD.finditer(text, sentence_start, m.start()))
        if heads and any(s <= heads[-1].start() < e for s, e in spans):
            spans.append(m.span())
    chars = list(text)
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


# --- helpers ----------------------------------------------------------------

_LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _letter_range(first, last):
    i, j = _LETTERS.index(first), _LETTERS.index(last)
    return list(_LETTERS[i:j + 1]) if 0 <= i <= j else [first]


def _expand_numeric_range(start, end):
    start, end = int(start), int(end)
    if end < start or end - start > MAX_RANGE:
        return [str(start)]
    return [str(n) for n in range(start, end + 1)]


# Continuation tails: "(1) and (4)", "or 47", ", 16, 18 and 21", "to (e) and (g)"
_TAIL_NUM_PAREN = re.compile(r"\s*(?:,|and|or)\s*\((\d+)\)")
_TAIL_NUM_BARE = re.compile(r"\s*(?:,|and|or)\s+(\d+)\b")
_TAIL_LETTER = re.compile(r"\s*(?:,|and|or)\s*\(([a-z])\)")
_TAIL_LETTER_RANGE = re.compile(r"\s*to\s*\(([a-z])\)")


def _letters_from(first, tail):
    """Letters denoted by a head letter and its tail: "(a)" plus " to (e) and
    (g)" gives a b c d e g. Ranges and enumerations may be mixed."""
    rng = _TAIL_LETTER_RANGE.search(tail)
    letters = _letter_range(first, rng.group(1)) if rng else [first]
    letters += re.findall(r"(?:,|and|or)\s*\(([a-z])\)", tail)
    return list(dict.fromkeys(letters))


def _consume(pattern, text, pos):
    """Repeatedly apply `pattern` from `pos`, returning captures and new pos."""
    out = []
    while True:
        m = pattern.match(text, pos)
        if not m:
            return out, pos
        out.append(m.group(1))
        pos = m.end()


# --- citation patterns ------------------------------------------------------

# "points (h) and (i) of Article 9(2)" / "point (e) or (f) of Article 6(1)"
_POINTS_OF_ARTICLE = re.compile(
    r"points?\s+\(([a-z])\)((?:\s*(?:,|and|or)\s*\([a-z]\))*)"
    r"\s+of\s+Article\s+(\d+)(?:\((\d+)\))?",
    re.IGNORECASE,
)

# "Articles 15 to 22", optional trailing "and 34"
_ARTICLE_RANGE = re.compile(r"Articles?\s+(\d+)\s+to\s+(\d+)", re.IGNORECASE)

# "Article 6(1)(a)" / "Article 22(1) and (4)" / "Article 46 or 47"
_ARTICLE = re.compile(
    r"Articles?\s+(\d+)(?:\((\d+)\))?(?:\(([a-z])\))?", re.IGNORECASE
)

# "paragraph 1", "paragraphs 1 and 2", "paragraphs 1 to 4",
# "paragraph 1 of this Article"
_PARAGRAPH = re.compile(r"paragraphs?\s+(\d+)", re.IGNORECASE)

# "points (c) and (e) of paragraph 1" — points of a numbered paragraph of the
# citing article. Must run before _PARAGRAPH, which would otherwise consume
# "paragraph 1" and yield the paragraph instead of its points.
# A subparagraph may sit between the letters and the paragraph: "point (g) of
# the first subparagraph of paragraph 1". The subparagraph is not modelled as a
# node (R10), but it does not need to be — it only says which part of the
# paragraph holds those letters, and the letters themselves are nodes. Ignoring
# the qualifier and resolving to the point is therefore exact, not a fallback.
_POINTS_OF_PARAGRAPH = re.compile(
    r"points?\s+\(([a-z])\)((?:\s*(?:to|,|and|or)\s*\([a-z]\))*)"
    r"\s+of\s+(?:the\s+(?:first|second|third|fourth)\s+subparagraph\s+of\s+)?"
    r"paragraph\s+(\d+)",
    re.IGNORECASE,
)

# "the second subparagraph thereof", "the first subparagraph of this paragraph",
# "the second subparagraph of paragraph 1". A subparagraph carries no number or
# letter and is not modelled as a node (R10), so the reference resolves to the
# paragraph that contains it. Unlike the points case above, this is a genuine
# fallback: the cited level does not exist in the graph.
_SUBPARAGRAPH = re.compile(
    r"(?:first|second|third|fourth)\s+subparagraph\s+"
    r"(?:thereof|of\s+this\s+paragraph|of\s+paragraph\s+(\d+))",
    re.IGNORECASE,
)

# "point (b) of this paragraph", "points (a) to (e) and (g)"
_POINTS_INTERNAL = re.compile(
    r"points?\s+\(([a-z])\)((?:\s*(?:to|,|and|or)\s*\([a-z]\))*)", re.IGNORECASE
)


def citations_in(text, source_article, source_paragraph=""):
    """Every reference in `text`, in order, as `Citation` objects.

    `source_article` and `source_paragraph` identify the citing clause and are
    used to resolve internal references. Duplicates are removed while preserving
    order: one row per (clause, target) pair, matching the counting unit fixed in
    GRAPH_CONSTRUCTION.md §3.
    """
    if not text:
        return []
    masked = _mask_external(text)
    found = []
    claimed = []  # spans already consumed, so later patterns do not re-read them

    def free(start, end):
        return not any(s < end and start < e for s, e in claimed)

    # 1) points before the article: "points (h) and (i) of Article 9(2)"
    for m in _POINTS_OF_ARTICLE.finditer(masked):
        art, para = m.group(3), m.group(4) or ""
        letters = [m.group(1)] + re.findall(r"\(([a-z])\)", m.group(2) or "")
        for letter in letters:
            found.append(Citation(art, para, letter, m.group(0)))
        claimed.append((m.start(), m.end()))

    # 2) article ranges: "Articles 15 to 22" (+ elliptical numeric tail)
    for m in _ARTICLE_RANGE.finditer(masked):
        if not free(m.start(), m.end()):
            continue
        nums = _expand_numeric_range(m.group(1), m.group(2))
        extra, end = _consume(_TAIL_NUM_BARE, masked, m.end())
        raw = text[m.start():end]
        for n in nums + extra:
            found.append(Citation(n, raw=raw))
        claimed.append((m.start(), end))

    # 3) single article, with paragraph/point and elliptical continuations
    for m in _ARTICLE.finditer(masked):
        if not free(m.start(), m.end()):
            continue
        art, para, point = m.group(1), m.group(2) or "", m.group(3) or ""
        pos = m.end()
        pending = [Citation(art, para, point)]
        if para:
            # "Article 22(1) and (4)" — continuation at paragraph level
            tail, pos = _consume(_TAIL_NUM_PAREN, masked, pos)
            pending += [Citation(art, p) for p in tail]
            if point:
                # "Article 9(2)(a) or (g)" — continuation at point level
                letters, pos = _consume(_TAIL_LETTER, masked, pos)
                pending += [Citation(art, para, letter) for letter in letters]
        else:
            # "Article 46 or 47" — continuation at article level
            tail, pos = _consume(_TAIL_NUM_BARE, masked, pos)
            pending += [Citation(n) for n in tail]
        # `raw` spans the whole citation, continuations included: an attribute
        # holding only "Articles 13" where the text reads "Articles 13 and 14"
        # cannot serve its purpose, which is to keep the wording inspectable.
        raw = text[m.start():pos]
        found += [Citation(c.article, c.paragraph, c.point, raw, c.internal)
                  for c in pending]
        claimed.append((m.start(), pos))

    # 3b) points of a numbered paragraph of the citing article (R5)
    for m in _POINTS_OF_PARAGRAPH.finditer(masked):
        if not free(m.start(), m.end()):
            continue
        para = m.group(3)
        letters = _letters_from(m.group(1), m.group(2) or "")
        for letter in letters:
            found.append(Citation(source_article, para, letter,
                                  raw=m.group(0), internal=True))
        claimed.append((m.start(), m.end()))

    # 4) internal paragraph references (R5)
    for m in _PARAGRAPH.finditer(masked):
        if not free(m.start(), m.end()):
            continue
        first = m.group(1)
        pos = m.end()
        rng = re.compile(r"\s+to\s+(\d+)").match(masked, pos)
        if rng:
            nums = _expand_numeric_range(first, rng.group(1))
            pos = rng.end()
        else:
            nums = [first]
        tail, pos = _consume(_TAIL_NUM_BARE, masked, pos)
        nums += tail
        raw = text[m.start():pos]
        for n in nums:
            found.append(Citation(source_article, n, raw=raw, internal=True))
        claimed.append((m.start(), pos))

    # 4b) subparagraph references, resolved to their paragraph (R10)
    for m in _SUBPARAGRAPH.finditer(masked):
        if not free(m.start(), m.end()):
            continue
        # "thereof" is anaphoric: it refers to the paragraph named just before
        # it ("of paragraph 1 and the second subparagraph thereof"), not to the
        # citing paragraph. Resolve it to the nearest preceding paragraph
        # number, falling back to the citing paragraph when there is none.
        para = m.group(1)
        if not para:
            back = list(_PARAGRAPH.finditer(masked, 0, m.start()))
            para = back[-1].group(1) if back else source_paragraph
        if not para:
            continue
        found.append(Citation(source_article, para, raw=text[m.start():m.end()],
                              internal=True))
        claimed.append((m.start(), m.end()))

    # 5) internal point references (R5): "point (b) of this paragraph",
    #    "points (a) to (e) and (g)" inside a paragraph
    if source_paragraph:
        for m in _POINTS_INTERNAL.finditer(masked):
            if not free(m.start(), m.end()):
                continue
            for letter in _letters_from(m.group(1), m.group(2) or ""):
                found.append(Citation(source_article, source_paragraph, letter,
                                      raw=m.group(0), internal=True))
            claimed.append((m.start(), m.end()))

    # de-duplicate on (article, paragraph, point), preserving order
    # One row per (article, paragraph, point), preserving order. Where the same
    # target is denoted twice, keep the fuller wording rather than the first.
    best = {}
    order = []
    for c in found:
        key = (c.article, c.paragraph, c.point)
        if key not in best:
            best[key] = c
            order.append(key)
        elif len(c.raw) > len(best[key].raw):
            best[key] = c
    return [best[k] for k in order]


def resolve(citation, node_exists):
    """Deepest existing node for `citation`, or None.

    Falls back one level at a time. Unnumbered subparagraphs are not modelled
    upstream (R10), so a citation to one resolves to its paragraph and the full
    wording is retained on the edge by the caller.
    """
    for node_id in citation.target_levels():
        if node_exists(node_id):
            return node_id
    return None
