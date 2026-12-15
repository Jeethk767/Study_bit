"""Retrieval strategies over a user's documents.

    dense          embedding similarity (ChromaDB)
    dense_mmr      dense, diversified with Maximal Marginal Relevance: the prototype's behaviour
    bm25           keyword search (BM25 over chunk text in Postgres)
    hybrid         dense + BM25 combined with Reciprocal Rank Fusion
    hybrid_rerank  hybrid, then the top candidates re-ordered by a cross-encoder (default)

Keeping every strategy selectable lets the evaluation phase measure what each step adds.
"""

import enum
import logging
import math
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Chunk, Document, DocumentStatus
from app.services.ingestion.embedder import Embedder
from app.services.retrieval.bm25 import BM25Index
from app.services.retrieval.ranking import maximal_marginal_relevance, reciprocal_rank_fusion
from app.services.retrieval.reranker import Reranker
from app.vectorstore import VectorStore

logger = logging.getLogger(__name__)


class Strategy(enum.StrEnum):
    DENSE = "dense"
    DENSE_MMR = "dense_mmr"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


@dataclass(frozen=True)
class RetrievalConfig:
    candidates: int = 30  # taken from each of dense and BM25 before fusion
    rerank_candidates: int = 20  # fused results the cross-encoder re-orders
    rrf_k: int = 60
    mmr_lambda: float = 0.5
    mmr_fetch: int = 20


@dataclass
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    text: str
    page_start: int
    page_end: int
    score: float  # meaning depends on the strategy; higher is better
    dense_rank: int | None = None
    bm25_rank: int | None = None
    fused_rank: int | None = None
    rerank_score: float | None = None


@dataclass
class RetrievalResult:
    query: str
    strategy: Strategy
    chunks: list[RetrievedChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _Row:
    chunk: Chunk
    document_title: str


class Retriever:
    def __init__(
        self,
        session: Session,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25: BM25Index,
        reranker: Reranker | None,
        config: RetrievalConfig | None = None,
    ):
        self.session = session
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25 = bm25
        self.reranker = reranker
        self.config = config or RetrievalConfig()

    def effective_strategy(self, requested: Strategy) -> Strategy:
        """Without a reranker configured, hybrid_rerank falls back to plain hybrid."""
        if requested == Strategy.HYBRID_RERANK and self.reranker is None:
            return Strategy.HYBRID
        return requested

    def retrieve(
        self, *, owner_id: uuid.UUID, documents: list[Document], query: str, top_k: int, strategy: Strategy
    ) -> RetrievalResult:
        strategy = self.effective_strategy(strategy)
        timings: dict[str, float] = {}

        @contextmanager
        def timed(stage: str) -> Iterator[None]:
            started = time.perf_counter()
            yield
            timings[stage] = round((time.perf_counter() - started) * 1000, 1)

        documents = [d for d in documents if d.owner_id == owner_id and d.status == DocumentStatus.COMPLETED]
        if not documents:
            return RetrievalResult(query, strategy, [], timings)
        doc_ids = [d.id for d in documents]
        cfg = self.config

        uses_dense = strategy != Strategy.BM25
        uses_bm25 = strategy in (Strategy.BM25, Strategy.HYBRID, Strategy.HYBRID_RERANK)

        dense_ids: list[uuid.UUID] = []
        dense_sim: dict[uuid.UUID, float] = {}
        dense_emb: dict[uuid.UUID, list[float]] = {}
        query_embedding: list[float] = []
        if uses_dense:
            with timed("embed_query"):
                query_embedding = self.embedder.embed_query(query)
            with timed("dense"):
                hits = self.vector_store.query(
                    query_embedding,
                    owner_id=owner_id,
                    document_ids=doc_ids,
                    limit=cfg.mmr_fetch if strategy == Strategy.DENSE_MMR else cfg.candidates,
                    include_embeddings=strategy == Strategy.DENSE_MMR,
                )
            dense_ids = [h.chunk_id for h in hits]
            dense_sim = {h.chunk_id: h.similarity for h in hits}
            dense_emb = {h.chunk_id: h.embedding for h in hits if h.embedding is not None}

        bm25_ids: list[uuid.UUID] = []
        bm25_score: dict[uuid.UUID, float] = {}
        if uses_bm25:
            with timed("bm25"):
                hits = self.bm25.search(
                    query, [(d.id, d.processed_at) for d in documents], self._chunk_loader(), cfg.candidates
                )
            bm25_ids = [h.chunk_id for h in hits]
            bm25_score = {h.chunk_id: h.score for h in hits}

        # Load text and pages from Postgres, the source of truth. Vectors whose chunk no longer
        # exists (or whose document isn't completed) are dropped here, before ranking.
        with timed("load_chunks"):
            rows = self._load_rows(owner_id, set(dense_ids) | set(bm25_ids))
        dense_ids = [i for i in dense_ids if i in rows]
        bm25_ids = [i for i in bm25_ids if i in rows]
        dense_rank = {cid: r for r, cid in enumerate(dense_ids, start=1)}
        bm25_rank = {cid: r for r, cid in enumerate(bm25_ids, start=1)}

        def make(cid: uuid.UUID, score: float, **extra) -> RetrievedChunk:
            row = rows[cid]
            return RetrievedChunk(
                chunk_id=cid,
                document_id=row.chunk.document_id,
                document_title=row.document_title,
                text=row.chunk.text,
                page_start=row.chunk.page_start,
                page_end=row.chunk.page_end,
                score=score,
                dense_rank=dense_rank.get(cid),
                bm25_rank=bm25_rank.get(cid),
                **extra,
            )

        if strategy == Strategy.DENSE:
            chunks = [make(cid, dense_sim[cid]) for cid in dense_ids[:top_k]]
        elif strategy == Strategy.DENSE_MMR:
            with timed("mmr"):
                picked = maximal_marginal_relevance(
                    query_embedding,
                    [(cid, dense_emb[cid]) for cid in dense_ids if cid in dense_emb],
                    limit=top_k,
                    lambda_=cfg.mmr_lambda,
                )
            chunks = [make(cid, dense_sim[cid]) for cid in picked]
        elif strategy == Strategy.BM25:
            chunks = [make(cid, bm25_score[cid]) for cid in bm25_ids[:top_k]]
        else:
            with timed("fuse"):
                fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=cfg.rrf_k)
            fused_rank = {cid: r for r, (cid, _) in enumerate(fused, start=1)}
            if strategy == Strategy.HYBRID:
                chunks = [make(cid, s, fused_rank=fused_rank[cid]) for cid, s in fused[:top_k]]
            else:
                candidates = [cid for cid, _ in fused[: cfg.rerank_candidates]]
                with timed("rerank"):
                    try:
                        scores = self.reranker.score(query, [rows[cid].chunk.text for cid in candidates])  # type: ignore[union-attr]
                    except Exception:
                        logger.exception("Reranker %s failed", getattr(self.reranker, "model_name", "?"))
                        scores = [math.nan] * len(candidates)
                if all(math.isfinite(s) for s in scores):
                    order = sorted(zip(candidates, scores, strict=True), key=lambda x: x[1], reverse=True)
                    chunks = [
                        make(cid, s, fused_rank=fused_rank[cid], rerank_score=round(s, 4)) for cid, s in order[:top_k]
                    ]
                else:
                    # A broken reranker must not make every passage look irrelevant: fall back to
                    # the fused order, and report the strategy that actually ran.
                    logger.warning(
                        "Reranker %s gave no usable scores (failed, or NaN/inf); using hybrid order instead",
                        getattr(self.reranker, "model_name", "?"),
                    )
                    strategy = Strategy.HYBRID
                    chunks = [make(cid, s, fused_rank=fused_rank[cid]) for cid, s in fused[:top_k]]

        timings["total"] = round(sum(v for k, v in timings.items()), 1)
        return RetrievalResult(query, strategy, chunks, timings)

    # --- Postgres access ------------------------------------------------------------

    def _chunk_loader(self) -> Callable[[uuid.UUID], list[tuple[uuid.UUID, str]]]:
        def load(document_id: uuid.UUID) -> list[tuple[uuid.UUID, str]]:
            rows = self.session.execute(
                select(Chunk.id, Chunk.text).where(Chunk.document_id == document_id).order_by(Chunk.ordinal)
            )
            return [(r.id, r.text) for r in rows]

        return load

    def _load_rows(self, owner_id: uuid.UUID, chunk_ids: set[uuid.UUID]) -> dict[uuid.UUID, _Row]:
        if not chunk_ids:
            return {}
        result = self.session.execute(
            select(Chunk, Document.title)
            .join(Document, Document.id == Chunk.document_id)
            .where(
                Chunk.id.in_(chunk_ids),
                Document.owner_id == owner_id,
                Document.status == DocumentStatus.COMPLETED,
            )
        )
        return {chunk.id: _Row(chunk, title) for chunk, title in result}
