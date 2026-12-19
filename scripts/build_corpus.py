"""Rebuild src/lgpd_rag/data/corpus.json from the official text of the law.

    python scripts/build_corpus.py            # download from camara.leg.br
    python scripts/build_corpus.py page.html  # or use a saved page

The law itself is in the public domain in Brazil (Lei 9.610/1998, art. 8, IV).
"""

from __future__ import annotations

import html
import json
import re
import sys
import urllib.request
from pathlib import Path

SOURCE = (
    "https://www2.camara.leg.br/legin/fed/lei/2018/"
    "lei-13709-14-agosto-2018-787077-normaatualizada-pl.html"
)
TARGET = Path(__file__).parent.parent / "src" / "lgpd_rag" / "data" / "corpus.json"
MAX_CHARS = 900

# "(Inciso acrescido pela Lei nº 13.853, de 8/7/2019)" is history, not law.
_NOTE = re.compile(r"\s*\([^()]*(?:\([^()]*\)[^()]*)*\bLei nº [^()]*\)\s*$")
_ARTICLE = re.compile(r"Art\. (\d+(?:-[A-Z])?)[º.]?\s")
_HEADING = re.compile(r"(CAPÍTULO|Seção) [IVX]+(-[A-Z])?$")
# Only the vetoed line goes: its neighbours in the same article are still law.
_VETOED = re.compile(r"^(Art\. \S+|§ \S+|[IVX]+ -|[a-z]\))?\s*\(?VETADO\)?[;.]?$")
_PARAGRAPH = re.compile(r"(§ \d+|Parágrafo único)")


def lines_of(page: str) -> list[str]:
    found = re.findall(r"<p.*?</p>", page, re.S | re.I)
    texts = (re.sub(r"<[^>]+>", "", item) for item in found)
    clean = (re.sub(r"\s+", " ", html.unescape(text)).strip() for text in texts)
    return [line for line in clean if line]


def split_block(lines: list[str]) -> list[str]:
    """Keep a block whole when it is short. When it is long, repeat its opening
    line on every piece: `II - the data subject` means nothing without it."""
    if sum(map(len, lines)) <= MAX_CHARS or len(lines) == 1:
        return ["\n".join(lines)]
    opening, *items = lines
    pieces: list[list[str]] = [[]]
    for item in items:
        if pieces[-1] and sum(map(len, pieces[-1])) + len(item) > MAX_CHARS // 2:
            pieces.append([])
        pieces[-1].append(item)
    return ["\n".join([opening, *piece]) for piece in pieces]


def build(page: str) -> list[dict[str, str]]:
    chapter = section = article = ""
    expecting: str | None = None
    chunks: list[dict[str, str]] = []
    blocks: list[list[str]] = []

    def flush() -> None:
        if not article:
            return
        topic = " - ".join(part for part in (chapter, section) if part)
        for text in (piece for block in blocks for piece in split_block(block)):
            number = sum(chunk["article"] == article for chunk in chunks) + 1
            chunks.append(
                {
                    "id": f"art-{article}.{number}",
                    "article": article,
                    "topic": topic,
                    "text": text,
                }
            )

    for line in lines_of(page):
        if line.startswith("Brasília,"):
            break
        if heading := _HEADING.match(line):
            flush()
            article, blocks = "", []
            expecting = heading[1]
            continue
        line = _NOTE.sub("", line)
        if _VETOED.match(line) and not _ARTICLE.match(line):
            continue
        if expecting:
            if expecting == "Seção":
                section = line
            else:
                chapter, section = line, ""
            expecting = None
        elif match := _ARTICLE.match(line):
            flush()
            article, blocks = match[1], [[line]]
        elif article and _PARAGRAPH.match(line):
            blocks.append([line])
        elif article and line:
            blocks[-1].append(line)
    flush()
    return [chunk for chunk in chunks if not _VETOED.match(chunk["text"])]


def main() -> None:
    if len(sys.argv) > 1:
        page = Path(sys.argv[1]).read_text(encoding="utf-8")
    else:
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            page = response.read().decode("utf-8")
    chunks = build(page)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    document = {"source": SOURCE, "chunks": chunks}
    text = json.dumps(document, ensure_ascii=False, indent=1) + "\n"
    TARGET.write_text(text, encoding="utf-8", newline="\n")
    articles = {chunk["article"] for chunk in chunks}
    print(f"{len(chunks)} chunks from {len(articles)} articles")


if __name__ == "__main__":
    main()
