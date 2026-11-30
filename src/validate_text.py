#!/usr/bin/env python3
# =============================================================================
# validate_text.py
#
# Checks that the clause text carried by the graph is authentic text of
# Regulation (EU) 2016/679, by comparing it against the consolidated version
# published on EUR-Lex (CELEX 02016R0679-20160504, which incorporates the
# corrigendum of 23 May 2018).
#
# WHAT THIS CHECKS, AND WHAT IT DOES NOT
#   Checks   : FIDELITY. Every text block held by a clause or recital node
#              occurs verbatim in the official regulation. Article nodes that
#              carry only their heading are excluded: the heading is taken
#              from the consolidated text, so checking it against that text
#              would verify nothing.
#   Does not : COVERAGE (is all of the regulation present in the graph?) or
#              ATTRIBUTION (is each block on the right node?). Defect R6 passed
#              a fidelity check while 8 blocks were discarded and 5 sat on the
#              wrong paragraph. Run validate_graph_coverage.py for those two.
#
# The downloaded page is cached under dataset/raw/eurlex/ so the check is
# repeatable offline and the exact source revision used is archived alongside
# the results.
#
# RUN (from the project root, venv active):
#   python src/validate_text.py                # downloads on first run
#   python src/validate_text.py --refresh      # forces a fresh download
#
# Exit code 0 if every block matches, 1 otherwise.
# =============================================================================

import os
import re
import sys
import json
import argparse
import unicodedata

try:
    import requests
except ImportError:
    print("ERROR: requests is required.  pip install requests")
    sys.exit(1)

try:
    from bs4 import BeautifulSoup
except ImportError:
    print("ERROR: beautifulsoup4 is required.  pip install beautifulsoup4")
    sys.exit(1)

# Several URL forms serve the same consolidated document; EUR-Lex is sensitive
# to headers and to how the colon in the CELEX id is encoded, so more than one
# is tried before giving up.
EURLEX_URLS = [
    "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX%3A02016R0679-20160504",
    "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:02016R0679-20160504",
    "https://eur-lex.europa.eu/eli/reg/2016/679/2016-05-04/eng",
]
BROWSER_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-GB,en;q=0.9",
}
# A page that does not contain this is not the regulation, whatever its status code.
SENTINEL = "processing of personal data"
MIN_HTML_BYTES = 200_000

CACHE_DIR = os.path.join("dataset", "raw", "eurlex")
CACHE_PATH = os.path.join(CACHE_DIR, "02016R0679-20160504.html")
GRAPH_PATH = os.path.join("dataset", "processed", "gdpr_graph.json")

# Blocks shorter than this are skipped: fragments such as "their parliament;"
# are too short for a meaningful verbatim check.
MIN_BLOCK_CHARS = 40

MANUAL_INSTRUCTIONS = f"""
Could not retrieve the official text automatically.

Download it by hand instead, once:
  1. open  {EURLEX_URLS[1]}
  2. save the page as HTML (Ctrl+S, "Web page, HTML only")
  3. save it to  {CACHE_PATH}
  4. re-run this script, or point it at the file:
       python src/validate_text.py --html path/to/saved.html

The cached copy is reused on later runs, so this is needed only once.
"""


def _looks_like_regulation(text):
    return bool(text) and len(text) >= MIN_HTML_BYTES and SENTINEL in text.lower()


def fetch_official_text(refresh=False, html_path=None):
    """Return the official text as a single string, caching the raw HTML.

    The downloaded body is validated before use: a short or unexpected response
    is treated as a failure rather than silently producing a 0% match rate.
    """
    if html_path:
        print(f"Using supplied HTML: {html_path}")
        with open(html_path, encoding="utf-8", errors="replace") as handle:
            raw = handle.read()
        if not _looks_like_regulation(raw):
            print(f"ERROR: {html_path} does not look like the regulation "
                  f"({len(raw):,} bytes).")
            return None
        return _to_text(raw)

    os.makedirs(CACHE_DIR, exist_ok=True)

    if not refresh and os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding="utf-8", errors="replace") as handle:
            raw = handle.read()
        if _looks_like_regulation(raw):
            print(f"Using cached official text: {CACHE_PATH}")
            print("  (run with --refresh to download again)")
            return _to_text(raw)
        print(f"Cached file at {CACHE_PATH} is unusable "
              f"({len(raw):,} bytes); re-downloading.")

    session = requests.Session()
    session.headers.update(BROWSER_HEADERS)
    for url in EURLEX_URLS:
        print(f"Downloading official text: {url}")
        try:
            response = session.get(url, timeout=90, allow_redirects=True)
        except requests.RequestException as error:
            print(f"  request failed: {error}")
            continue
        raw = response.text or ""
        print(f"  HTTP {response.status_code}, {len(raw):,} bytes")
        if not _looks_like_regulation(raw):
            print("  response does not look like the regulation; trying next form")
            continue
        with open(CACHE_PATH, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(raw)
        print(f"  cached at {CACHE_PATH}")
        return _to_text(raw)

    print(MANUAL_INSTRUCTIONS)
    return None


def _to_text(raw_html):
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(" ")


def normalise(text):
    """Reduce text to a form suitable for verbatim comparison.

    Differences removed here carry no substantive legal meaning:
      - typographic quotation marks and dashes vs their ASCII equivalents
      - non-breaking spaces and all whitespace runs
      - case
      - EUR-Lex consolidation markers (>B, |C1, ...), footnote call-outs and
        spaces before punctuation left by inline markup,
        which are editorial apparatus rather than text of the regulation
    """
    text = unicodedata.normalize("NFKC", str(text))
    for source, target in (
        ("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'),
        ("\u2013", "-"), ("\u2014", "-"), ("\u00a0", " "), ("\u2032", "'"),
    ):
        text = text.replace(source, target)
    # consolidation and corrigendum markers: U+25BC (block), U+25BA (in-line open)
    # and U+25C4 followed by B, C or M; a lone U+25C4 closing an in-line
    # correction is not removed
    text = re.sub(r"[\u25ba\u25bc\u25c4][BCM]\d*", " ", text)
    # footnote call-outs only: a number in parentheses attached to a word or
    # to ")" is a paragraph citation ("Article 21(1)"), and one following
    # "and", "or" or ", " is an elliptical continuation ("(1) and (4)")
    text = re.sub(r"(?<![\w),])(?<!and )(?<!or )(?<!, )\(\s*\d{1,2}\s*\)", " ", text)
    # a space before punctuation, left in the EUR-Lex page by inline markup
    text = re.sub(r"\s+(?=[,.;:])", "", text)
    return " ".join(text.lower().split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true",
                        help="re-download the official text")
    parser.add_argument("--html", metavar="PATH",
                        help="use a locally saved copy of the EUR-Lex page")
    parser.add_argument("--show", type=int, default=15,
                        help="how many failures to list (default 15)")
    args = parser.parse_args()

    if not os.path.exists(GRAPH_PATH):
        print(f"ERROR: {GRAPH_PATH} not found. Run from the project root.")
        return 1

    raw_text = fetch_official_text(args.refresh, args.html)
    if raw_text is None:
        print("ABORTED: no official text to compare against. "
              "No conclusion can be drawn about the graph.")
        return 2

    official = normalise(raw_text)
    print(f"  official text length (normalised): {len(official):,} chars")
    if len(official) < 100_000:
        print("ABORTED: the official text is implausibly short after parsing; "
              "the page is probably not the full regulation.")
        return 2
    print()

    with open(GRAPH_PATH, encoding="utf-8") as handle:
        graph = json.load(handle)

    checked = failed = skipped = heading_only = 0
    failures = []
    by_kind = {}

    for node in graph["nodes"]:
        if node["kind"] not in ("clause", "recital") or not node["text"]:
            continue
        # An article node whose text is only its heading carries text taken
        # from the consolidated version itself (extract_headings.py), so
        # checking it against that version verifies nothing and inflates the
        # match rate. Excluded and counted, as validate_graph_coverage.py does.
        if node.get("heading") and node["text"] == node["heading"]:
            heading_only += 1
            continue
        # A corrected node joins two source blocks with a blank line; the pair
        # is not contiguous in the official text, so blocks are checked singly.
        for block in node["text"].split("\n\n"):
            key = normalise(block)
            if len(key) < MIN_BLOCK_CHARS:
                skipped += 1
                continue
            checked += 1
            stats = by_kind.setdefault(node["kind"], [0, 0])
            stats[0] += 1
            if key not in official:
                failed += 1
                stats[1] += 1
                failures.append((node["id"], block))

    source = os.path.basename(args.html) if args.html else "consolidated text, 02016R0679-20160504"
    print(f"FIDELITY vs official EUR-Lex text ({source})")
    print(f"  blocks checked:  {checked}")
    print(f"  blocks skipped:  {skipped} (< {MIN_BLOCK_CHARS} chars)")
    print(f"  heading-only:    {heading_only} article nodes, text taken from the "
          "consolidated version: excluded")
    print(f"  matched:         {checked - failed} / {checked} "
          f"({100.0 * (checked - failed) / checked:.2f}%)" if checked else "")
    for kind, (total, bad) in sorted(by_kind.items()):
        print(f"    {kind:8}: {total - bad} / {total}")
    print()

    if failures:
        print(f"Blocks not found verbatim in the official text ({len(failures)}):")
        for node_id, block in failures[:args.show]:
            print(f"  {node_id}: {' '.join(block.split())[:110]}...")
        if len(failures) > args.show:
            print(f"  ... and {len(failures) - args.show} more "
                  f"(use --show N to list more)")
        print()
        print("A failure means the block differs from the official text beyond")
        print("case, whitespace and typography. Inspect before assuming a defect:")
        print("the cause may be an upstream transcription difference, a")
        print("corrigendum, or an artefact of this script's normalisation.")

    print()
    print("RESULT:", "PASS" if not failures else "FAIL")
    print("NOTE: this establishes authenticity only. Run "
          "validate_graph_coverage.py for coverage and attribution.")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
