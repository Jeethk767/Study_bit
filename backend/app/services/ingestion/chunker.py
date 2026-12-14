"""Token-aware chunking that keeps track of pages.

Sizes are measured with the embedding model's own tokenizer, so no chunk is longer than the
model can read. (The prototype used 2,000-character chunks; all-mpnet-base-v2 reads at most
384 tokens, so roughly the last fifth of each chunk was silently cut off when embedded.)

Text is split into sentence-sized units, which are packed into chunks of up to `chunk_size`
tokens. Each chunk starts with the last ~`overlap` tokens of the previous one, so a fact that
straddles a boundary is still found whole in one of them.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from app.services.ingestion.parser import ParsedDocument

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_ENDS_SENTENCE = re.compile(r"[.!?:;\"')\]]$")

TokenCounter = Callable[[str], int]


@dataclass(frozen=True)
class TextChunk:
    ordinal: int
    text: str
    page_start: int
    page_end: int
    token_count: int


@dataclass(frozen=True)
class _Unit:
    text: str
    page: int
    tokens: int
    starts_paragraph: bool


class TokenChunker:
    def __init__(self, count_tokens: TokenCounter, *, chunk_size: int, overlap: int):
        if chunk_size < 32:
            raise ValueError("chunk_size must be at least 32 tokens")
        if not 0 <= overlap < chunk_size // 2:
            raise ValueError("overlap must be non-negative and less than half of chunk_size")
        self.count_tokens = count_tokens
        self.chunk_size = chunk_size
        self.overlap = overlap

    @property
    def version(self) -> str:
        """Recorded per document, so changing the chunking rules shows which documents need re-processing."""
        return f"tokens-v1:{self.chunk_size}/{self.overlap}"

    # --- splitting into units ---------------------------------------------------

    def _split_long(self, sentence: str) -> list[str]:
        """Break a sentence longer than a whole chunk at word boundaries."""
        words, pieces, current = sentence.split(), [], []
        for word in words:
            candidate = " ".join([*current, word])
            if current and self.count_tokens(candidate) > self.chunk_size:
                pieces.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            pieces.append(" ".join(current))
        return pieces

    def _units(self, document: ParsedDocument) -> list[_Unit]:
        units = []
        for page in document.pages:
            for paragraph in page.paragraphs:
                first = True
                for sentence in _SENTENCE_END.split(paragraph):
                    sentence = sentence.strip()
                    if not sentence:
                        continue
                    tokens = self.count_tokens(sentence)
                    parts = [sentence] if tokens <= self.chunk_size else self._split_long(sentence)
                    for part in parts:
                        # A sentence that runs on from the previous page isn't a new paragraph.
                        continues = bool(units) and not _ENDS_SENTENCE.search(units[-1].text) and part[:1].islower()
                        units.append(_Unit(part, page.number, self.count_tokens(part), first and not continues))
                        first = False
        return units

    # --- packing units into chunks -------------------------------------------

    def chunk(self, document: ParsedDocument) -> list[TextChunk]:
        units = self._units(document)
        chunks: list[TextChunk] = []
        start = 0
        while start < len(units):
            end, total = start, 0
            while end < len(units) and (end == start or total + units[end].tokens <= self.chunk_size):
                total += units[end].tokens
                end += 1
            chunks.append(self._make_chunk(len(chunks), units[start:end]))
            if end >= len(units):
                break
            # Step back over trailing units worth up to `overlap` tokens, but always make progress.
            back, carried = end, 0
            while back - 1 > start and carried + units[back - 1].tokens <= self.overlap:
                back -= 1
                carried += units[back].tokens
            start = back
        return chunks

    def _make_chunk(self, ordinal: int, units: list[_Unit]) -> TextChunk:
        parts = []
        for i, unit in enumerate(units):
            if i > 0:
                parts.append("\n\n" if unit.starts_paragraph else " ")
            parts.append(unit.text)
        text = "".join(parts)
        return TextChunk(
            ordinal=ordinal,
            text=text,
            page_start=units[0].page,
            page_end=units[-1].page,
            token_count=self.count_tokens(text),
        )
