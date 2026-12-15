"""Answer generation: retrieval-augmented, cited, and honest about missing information.

For each question:
1. Rewrite a follow-up ("what about its function?") into a standalone question, using the
   conversation history, so search knows what "its" means.
2. Search the conversation's documents (hybrid + rerank by default).
3. Relevance check: if nothing relevant was found, reply that the documents don't cover it,
   without calling the LLM at all (no cost, no chance of an invented answer).
4. Ask the LLM to answer from the numbered passages only, citing them as [n], or to reply
   INSUFFICIENT_CONTEXT when they don't contain the answer.
5. Validate the citations: markers that don't match a passage are removed.

ChatService depends only on the AnswerService protocol, so tests substitute a fake.
"""

import logging
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Protocol

from app.core.config import Settings
from app.models import AnswerStatus, Document, DocumentStatus, Message
from app.services.generation.citations import validate_citations
from app.services.generation.llm import ChatModel, LLMError
from app.services.generation.prompts import INSUFFICIENT_SENTINEL, answer_messages, rewrite_messages
from app.services.retrieval.retriever import RetrievalResult, Retriever, Strategy
from app.vectorstore import VectorStoreError

logger = logging.getLogger(__name__)

NOT_FOUND_MESSAGE = (
    "I couldn't find this in your documents, so I won't guess. Try rephrasing the question, "
    "or check that the right documents are part of this conversation."
)
NO_DOCUMENTS_MESSAGE = (
    "There are no processed documents to search yet. Upload a PDF and wait until its status "
    "is “completed”, then ask again."
)


class AnswerGenerationError(Exception):
    """The answer couldn't be produced (e.g. the LLM provider is down or not configured)."""


@dataclass(frozen=True)
class AnswerRequest:
    owner_id: uuid.UUID
    question: str
    history: list[Message]  # earlier turns, oldest first, excluding `question`
    documents: list[Document]  # what to search


@dataclass(frozen=True)
class CitationData:
    marker: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    page_start: int
    page_end: int
    score: float | None = None


@dataclass(frozen=True)
class AnswerResult:
    content: str
    status: AnswerStatus = AnswerStatus.ANSWERED
    citations: list[CitationData] = field(default_factory=list)
    rewritten_query: str | None = None
    model: str | None = None
    latency_ms: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    retrieval_trace: dict | None = None


class AnswerService(Protocol):
    def generate(self, request: AnswerRequest) -> AnswerResult: ...


def _finite(value: float | None, digits: int = 6) -> float | None:
    """JSON (and Postgres JSONB) can't hold NaN or infinity."""
    if value is None or not math.isfinite(value):
        return None
    return round(value, digits)


def retrieval_trace(result: RetrievalResult, *, top_k: int) -> dict:
    return {
        "query": result.query,
        "strategy": str(result.strategy),
        "top_k": top_k,
        "timings_ms": {k: _finite(v, 1) for k, v in result.timings_ms.items()},
        "results": [
            {
                "chunk_id": str(c.chunk_id),
                "document_id": str(c.document_id),
                "pages": [c.page_start, c.page_end],
                "score": _finite(c.score),
                "dense_rank": c.dense_rank,
                "bm25_rank": c.bm25_rank,
                "fused_rank": c.fused_rank,
                "rerank_score": _finite(c.rerank_score, 4),
            }
            for c in result.chunks
        ],
    }


class RagAnswerService:
    def __init__(
        self,
        retriever: Retriever,
        chat_model: ChatModel | None,
        rewrite_model: ChatModel | None,
        settings: Settings,
    ):
        self.retriever = retriever
        self.chat_model = chat_model
        self.rewrite_model = rewrite_model or chat_model
        self.settings = settings

    def generate(self, request: AnswerRequest) -> AnswerResult:
        started = time.perf_counter()
        if self.chat_model is None:
            raise AnswerGenerationError("Answer generation isn't configured: set GROQ_API_KEY in .env")

        def elapsed() -> int:
            return int((time.perf_counter() - started) * 1000)

        standalone = self._standalone_question(request)
        documents = [d for d in request.documents if d.status == DocumentStatus.COMPLETED]
        if not documents:
            return AnswerResult(
                NO_DOCUMENTS_MESSAGE,
                AnswerStatus.INSUFFICIENT_CONTEXT,
                rewritten_query=standalone,
                latency_ms=elapsed(),
            )

        top_k = self.settings.answer_top_k
        try:
            found = self.retriever.retrieve(
                owner_id=request.owner_id,
                documents=documents,
                query=standalone,
                top_k=top_k,
                strategy=Strategy(self.settings.retrieval_strategy),
            )
        except VectorStoreError as exc:
            raise AnswerGenerationError("The search index is unavailable") from exc
        trace = retrieval_trace(found, top_k=top_k)
        chunks = found.chunks

        if not chunks or not self._relevant_enough(found):
            logger.info("No relevant passages for %r (strategy %s)", standalone, found.strategy)
            return AnswerResult(
                NOT_FOUND_MESSAGE,
                AnswerStatus.INSUFFICIENT_CONTEXT,
                rewritten_query=standalone,
                latency_ms=elapsed(),
                retrieval_trace=trace,
            )

        try:
            reply = self.chat_model.complete(answer_messages(request.question, standalone, chunks))
        except LLMError as exc:
            raise AnswerGenerationError(str(exc)) from exc

        common = {
            "rewritten_query": standalone,
            "model": reply.model,
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "retrieval_trace": trace,
        }
        text = reply.text.strip()
        if not text or INSUFFICIENT_SENTINEL in text:
            return AnswerResult(NOT_FOUND_MESSAGE, AnswerStatus.INSUFFICIENT_CONTEXT, latency_ms=elapsed(), **common)

        cleaned, cited = validate_citations(text, len(chunks))
        if not cited:
            logger.warning("Answer for %r cites no sources", standalone)
        citations = [
            CitationData(
                marker=n,
                chunk_id=chunks[n - 1].chunk_id,
                document_id=chunks[n - 1].document_id,
                document_title=chunks[n - 1].document_title,
                page_start=chunks[n - 1].page_start,
                page_end=chunks[n - 1].page_end,
                score=chunks[n - 1].rerank_score if chunks[n - 1].rerank_score is not None else chunks[n - 1].score,
            )
            for n in cited
        ]
        return AnswerResult(cleaned, AnswerStatus.ANSWERED, citations, latency_ms=elapsed(), **common)

    def _relevant_enough(self, found: RetrievalResult) -> bool:
        """The cross-encoder's score is calibrated (0–1), so it can gate answers. Other
        strategies' scores aren't comparable across queries; there the LLM decides."""
        best = found.chunks[0].rerank_score
        if best is None:
            return True
        return math.isfinite(best) and best >= self.settings.answer_min_relevance

    def _standalone_question(self, request: AnswerRequest) -> str:
        history = [(m.role.value, m.content) for m in request.history][-self.settings.answer_history_messages :]
        if not history:
            return request.question
        try:
            reply = self.rewrite_model.complete(rewrite_messages(history, request.question), max_tokens=300)  # type: ignore[union-attr]
        except LLMError as exc:
            logger.warning("Question rewriting failed, searching with the original: %s", exc)
            return request.question
        rewritten = reply.text.strip().strip('"').strip()
        return rewritten if 0 < len(rewritten) <= 1000 else request.question


__all__ = [
    "AnswerGenerationError",
    "AnswerRequest",
    "AnswerResult",
    "AnswerService",
    "CitationData",
    "RagAnswerService",
]
