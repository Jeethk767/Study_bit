"""PDF text extraction, page by page.

Uses PyMuPDF (fast, accurate page boundaries). Note its licence is AGPL-3.0: fine for a
personal or open-source project; for a closed commercial product, swap in another
`PdfParser` (e.g. pypdf) — nothing else depends on PyMuPDF.
"""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pymupdf

from app.services.ingestion.errors import IngestionError

# A page with less text than this is treated as having no text layer (e.g. a scanned image).
MIN_PAGE_CHARS = 20
# How many blocks at the top and bottom of each page are checked for running headers/footers.
EDGE_BLOCKS = 2
# A block is boilerplate if it recurs at a page edge on at least this share of pages.
BOILERPLATE_SHARE = 0.4
BOILERPLATE_MIN_PAGES = 3
# Running headers and footers are short; anything longer is never treated as boilerplate.
BOILERPLATE_MAX_CHARS = 100


@dataclass(frozen=True)
class ParsedPage:
    number: int  # 1-based
    paragraphs: list[str]

    @property
    def has_text(self) -> bool:
        return sum(len(p) for p in self.paragraphs) >= MIN_PAGE_CHARS


@dataclass(frozen=True)
class ParsedDocument:
    pages: list[ParsedPage]

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def pages_without_text(self) -> int:
        return sum(1 for p in self.pages if not p.has_text)


class PdfParser(Protocol):
    def parse(self, path: Path) -> ParsedDocument: ...


def _clean_block(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1-\2", text)  # word split across lines: keep the hyphen, drop the break
    text = re.sub(r"\s*\n\s*", " ", text)  # remaining line breaks inside a block are just wrapping
    return re.sub(r"[ \t ]+", " ", text).strip()


def _signature(text: str) -> str:
    """Normalise a block for header/footer comparison: digits vary (page numbers), so mask them."""
    return re.sub(r"\d+", "#", text.lower()).strip()


def _page_number_offset(pages: list[list[str]]) -> int | None:
    """Printed page numbers rise by one per page (e.g. 207, 208, 209 on PDF pages 1, 2, 3).
    Find that constant offset, if enough pages show it, so a page number can be removed even
    when layout places it mid-page rather than at the top or bottom."""
    offsets: Counter[int] = Counter()
    for index, blocks in enumerate(pages):
        offsets.update({int(b) - index for b in blocks if re.fullmatch(r"\d{1,4}", b)})
    if not offsets:
        return None
    offset, count = offsets.most_common(1)[0]
    return offset if count >= max(BOILERPLATE_MIN_PAGES, BOILERPLATE_SHARE * len(pages)) else None


def strip_boilerplate(pages: list[list[str]]) -> list[list[str]]:
    """Remove running headers, footers and page numbers: blocks that recur at the top or bottom
    of many pages. Generic: no document-specific rules."""
    if len(pages) < BOILERPLATE_MIN_PAGES:
        return [[b for b in blocks if not re.fullmatch(r"\d{1,4}", b)] for blocks in pages]

    edge_counts: Counter[str] = Counter()
    for blocks in pages:
        edges = {_signature(b) for b in blocks[:EDGE_BLOCKS] + blocks[-EDGE_BLOCKS:] if len(b) <= BOILERPLATE_MAX_CHARS}
        edge_counts.update(edges)
    threshold = max(BOILERPLATE_MIN_PAGES, BOILERPLATE_SHARE * len(pages))
    repeated = {sig for sig, n in edge_counts.items() if n >= threshold}

    page_number_offset = _page_number_offset(pages)
    cleaned = []
    for index, blocks in enumerate(pages):
        last = len(blocks) - 1
        kept = []
        for i, block in enumerate(blocks):
            at_edge = i < EDGE_BLOCKS or i > last - EDGE_BLOCKS
            short = len(block) <= BOILERPLATE_MAX_CHARS
            if at_edge and short and (_signature(block) in repeated or re.fullmatch(r"\d{1,4}", block)):
                continue
            if page_number_offset is not None and block.isdigit() and int(block) - index == page_number_offset:
                continue  # the printed page number, wherever layout put it on the page
            kept.append(block)
        cleaned.append(kept)
    return cleaned


def merge_broken_paragraphs(blocks: list[str]) -> list[str]:
    """Layout often splits one sentence across text blocks. Re-join a block onto the previous one
    when the previous ends mid-sentence and this one continues in lower case."""
    merged: list[str] = []
    for block in blocks:
        if merged and not re.search(r"[.!?:;\"')\]]$", merged[-1]) and re.match(r"[a-z(]", block):
            merged[-1] = f"{merged[-1]} {block}"
        else:
            merged.append(block)
    return merged


class PyMuPdfParser:
    def parse(self, path: Path) -> ParsedDocument:
        try:
            with pymupdf.open(path) as doc:
                if doc.needs_pass and not doc.authenticate(""):
                    raise IngestionError("The PDF is password-protected")
                raw_pages = []
                for page in doc:
                    blocks = [
                        _clean_block(b[4])
                        for b in page.get_text("blocks")
                        if b[6] == 0  # text blocks only, not images
                    ]
                    raw_pages.append([b for b in blocks if b])
        except IngestionError:
            raise
        except Exception as exc:
            raise IngestionError("The PDF couldn't be read") from exc

        pages = [
            ParsedPage(number=i + 1, paragraphs=merge_broken_paragraphs(blocks))
            for i, blocks in enumerate(strip_boilerplate(raw_pages))
        ]
        if not pages:
            raise IngestionError("The PDF has no pages")
        if all(not p.has_text for p in pages):
            raise IngestionError(
                "No text could be extracted. The PDF looks like scanned images, and OCR isn't supported yet"
            )
        return ParsedDocument(pages=pages)
