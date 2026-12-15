"""Keyword search with Okapi BM25 over chunk text from Postgres.

Each document's chunks are tokenised once and cached in memory (keyed by document and the
time it was processed, so re-processing invalidates the cache). Corpus statistics (document
frequency, average length) are computed per query over just the documents in scope, so
scores are correct whichever documents a conversation covers.

Tokenisation: lower-case words, English stop words removed, Snowball (Porter2) stemming so
"chains" matches "chain". Numbers and terms such as "CO2" are kept.
"""

import math
import re
import threading
import unicodedata
import uuid
from collections import Counter, OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

import snowballstemmer

_WORD = re.compile(r"[a-z0-9]+")
_STEMMER = snowballstemmer.stemmer("english")
_STEM_LOCK = threading.Lock()  # snowballstemmer instances aren't thread-safe

STOP_WORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have
    having he her here hers herself him himself his how i if in into is it its itself just me more most
    my myself no nor not now of off on once only or other our ours ourselves out over own same she should
    so some such than that the their theirs them themselves then there these they this those through to
    too under until up very was we were what when where which while who whom why will with would you your
    yours yourself yourselves also may might must shall one ie eg etc""".split()
)


def analyze(text: str) -> list[str]:
    """Text → search terms. The same function is used for documents and queries."""
    text = unicodedata.normalize("NFKC", text).lower()
    words = [w for w in _WORD.findall(text) if w not in STOP_WORDS and (len(w) > 1 or w.isdigit())]
    with _STEM_LOCK:
        return _STEMMER.stemWords(words)


@dataclass(frozen=True)
class _IndexedChunk:
    chunk_id: uuid.UUID
    term_counts: Counter[str]
    length: int


@dataclass(frozen=True)
class KeywordHit:
    chunk_id: uuid.UUID
    score: float


ChunkLoader = Callable[[uuid.UUID], list[tuple[uuid.UUID, str]]]


class BM25Index:
    """BM25 over a set of documents, with a per-document cache of tokenised chunks."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75, max_cached_documents: int = 256):
        self.k1 = k1
        self.b = b
        self.max_cached_documents = max_cached_documents
        self._cache: OrderedDict[tuple[uuid.UUID, datetime | None], list[_IndexedChunk]] = OrderedDict()
        self._lock = threading.Lock()

    def _document_chunks(
        self, document_id: uuid.UUID, version: datetime | None, load: ChunkLoader
    ) -> list[_IndexedChunk]:
        key = (document_id, version)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        indexed = []
        for chunk_id, text in load(document_id):
            terms = analyze(text)
            indexed.append(_IndexedChunk(chunk_id, Counter(terms), len(terms)))
        with self._lock:
            self._cache[key] = indexed
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_cached_documents:
                self._cache.popitem(last=False)
        return indexed

    def search(
        self,
        query: str,
        documents: Sequence[tuple[uuid.UUID, datetime | None]],
        load: ChunkLoader,
        limit: int,
    ) -> list[KeywordHit]:
        """`documents` are (document_id, processed_at) pairs; `load` fetches a document's
        (chunk_id, text) rows when it isn't cached yet."""
        terms = list(dict.fromkeys(analyze(query)))  # unique, order kept
        if not terms or not documents or limit < 1:
            return []
        corpus = [c for doc_id, version in documents for c in self._document_chunks(doc_id, version, load)]
        if not corpus:
            return []

        n = len(corpus)
        avg_len = sum(c.length for c in corpus) / n or 1.0
        doc_freq = {t: sum(1 for c in corpus if t in c.term_counts) for t in terms}
        # BM25+ style floor keeps IDF positive for very common terms.
        idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items() if df}

        hits = []
        for chunk in corpus:
            score = 0.0
            for term, weight in idf.items():
                tf = chunk.term_counts.get(term, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * chunk.length / avg_len)
                    score += weight * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                hits.append(KeywordHit(chunk.chunk_id, score))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
