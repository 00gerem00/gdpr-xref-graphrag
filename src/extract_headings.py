#!/usr/bin/env python3
"""Extract article headings from the consolidated EUR-Lex text.

Run from the project root:

    python src/extract_headings.py
    python src/extract_headings.py --check

Writes `dataset/processed/article_headings.json`, a mapping from article number
to heading. `build_gdpr_graph.py` reads it and attaches each heading to its
article node.

Why this exists. GDPRtEXT models the text and the structure of the Regulation
but not the headings of its articles: it carries `eli:title` for the 11 chapters
and 15 sections and nothing for the 99 articles. The article nodes in the graph are
therefore empty containers, and an edge landing on one reaches a node with no
text at all.

For a graph meant to support retrieval this is a real gap rather than a cosmetic
one. "Right to erasure" is exactly the string a lexical retriever would use to
reach Art. 17, and the heading is the natural context to prepend to a
paragraph-level chunk so that the chunk is interpretable on its own.

Source of the headings is the consolidated text already cached for
`validate_text.py`, so no new dependency is introduced. Note that the
consolidated text is post-corrigendum while the corpus is not: headings are
unaffected by the corrigendum, which replaced operative provisions (see
`annotation/corrigendum.md`), but the provenance is stated here rather than
left implicit.
"""

import argparse
import html
import json
import os
import re

HTML = os.path.join("dataset", "raw", "eurlex", "02016R0679-20160504.html")
OUT = os.path.join("dataset", "processed", "article_headings.json")

# The consolidated text marks the number and the heading as adjacent paragraphs
# with distinct classes: `title-article-norm` then `stitle-article-norm`.
PATTERN = re.compile(
    r'<p class="title-article-norm"[^>]*>\s*Article\s+(\d+)\s*</p>'
    r'.{0,400}?'
    r'<p class="stitle-article-norm"[^>]*>(.*?)</p>',
    re.DOTALL,
)


def clean(text):
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    # non-breaking spaces and the like: the source uses them inside headings
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def extract(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
    headings = {}
    for m in PATTERN.finditer(raw):
        number, heading = m.group(1), clean(m.group(2))
        # Each article occurs once in the cached consolidated text (checked on
        # 8 October 2026); setdefault keeps the first should that ever change.
        headings.setdefault(number, heading)
    return headings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", default=HTML)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true",
                    help="report coverage and exit without writing")
    args = ap.parse_args()

    headings = extract(args.html)
    missing = [str(n) for n in range(1, 100) if str(n) not in headings]

    print(f"articles with a heading : {len(headings)} / 99")
    if missing:
        print(f"missing                 : {', '.join(missing)}")
    print()
    for n in ("5", "17", "21", "89"):
        if n in headings:
            print(f"  Article {n:<3} {headings[n]}")

    if args.check:
        return 0 if not missing else 1

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(headings, fh, ensure_ascii=False, indent=1, sort_keys=True)
    print(f"\nwritten to {args.out}")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
