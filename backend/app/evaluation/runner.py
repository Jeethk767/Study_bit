"""Runs an evaluation end to end, in-process, against the configured database and models.

1. Ingest the dataset's PDFs for a dedicated evaluation account (reused across runs; it never
   sees anyone else's documents, and nobody else sees its documents).
2. Retrieval: run every question through each strategy; compute Hit@K, Recall@K and MRR.
3. Refusals: sweep the relevance threshold over the hybrid_rerank scores to see which value
   best separates answerable from unanswerable questions.
4. Answers (optional, calls the LLM): generate each answer as chat would, then measure
   refusals, citation accuracy and faithfulness (LLM judge).
"""

import logging
import secrets
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker
from starlette.datastructures import UploadFile

from app.core.config import Settings
from app.core.errors import ConflictError
from app.core.security import hash_password
from app.evaluation.dataset import EvalItem
from app.evaluation.judge import FaithfulnessJudge
from app.evaluation.metrics import (
    RetrievedPassage,
    best_threshold,
    first_relevant_rank,
    hit_at_k,
    mean,
    recall_at_k,
    reciprocal_rank,
    refusal_scores,
    threshold_sweep,
)
from app.models import AnswerStatus, Document, DocumentStatus, User
from app.services.answer_service import AnswerGenerationError, AnswerRequest, RagAnswerService
from app.services.document_service import DocumentService
from app.services.generation.llm import ChatModel
from app.services.ingestion.embedder import Embedder
from app.services.retrieval.bm25 import BM25Index
from app.services.retrieval.reranker import Reranker
from app.services.retrieval.retriever import RetrievalConfig, Retriever, Strategy
from app.storage import FileStorage
from app.vectorstore import VectorStore

logger = logging.getLogger(__name__)

EVAL_EMAIL = "evaluation-account@example.com"
DEPTH = 10  # passages retrieved per question for the retrieval metrics
THRESHOLDS = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]


@dataclass
class EvalComponents:
    session_factory: sessionmaker[Session]
    settings: Settings
    storage: FileStorage
    vector_store: VectorStore
    embedder: Embedder
    reranker: Reranker | None
    process_queue: Callable[[], bool]  # processes one ingestion job; False when the queue is empty
    chat_model: ChatModel | None = None
    judge_model: ChatModel | None = None


@dataclass
class EvalReport:
    dataset: str
    settings: dict
    retrieval: dict = field(default_factory=dict)  # strategy → metrics
    retrieval_details: dict = field(default_factory=dict)  # strategy → per-question rows
    threshold_sweep: list[dict] = field(default_factory=list)
    recommended_threshold: dict | None = None
    answers: dict | None = None
    answer_details: list[dict] = field(default_factory=list)


class EvaluationRunner:
    def __init__(self, components: EvalComponents, pause_seconds: float = 0.0):
        self.c = components
        self.pause_seconds = pause_seconds  # between questions, to stay under provider rate limits
        self._bm25 = BM25Index()

    # --- 1. documents ---------------------------------------------------------------------

    def _owner(self, session: Session) -> User:
        user = session.scalar(select(User).where(User.email == EVAL_EMAIL))
        if user is None:
            user = User(
                email=EVAL_EMAIL, hashed_password=hash_password(secrets.token_urlsafe(32)), full_name="Evaluation"
            )
            session.add(user)
            session.commit()
        return user

    def prepare_documents(self, items: list[EvalItem], data_dir: Path) -> tuple[User, dict[str, Document]]:
        """Upload and process every PDF the dataset refers to (skipping ones already done)."""
        names = sorted({doc for item in items for doc in item.documents})
        with self.c.session_factory() as session:
            owner = self._owner(session)
            service = DocumentService(session, self.c.storage, self.c.vector_store, self.c.settings)
            for name in names:
                path = data_dir / name
                if not path.is_file():
                    raise FileNotFoundError(f"The dataset refers to {name}, but {path} doesn't exist")
                with path.open("rb") as handle:
                    try:
                        service.upload(owner, UploadFile(file=handle, filename=name), title=None)
                        logger.info("Uploaded %s for evaluation", name)
                    except ConflictError:
                        pass  # already uploaded on an earlier run
            owner_id = owner.id

        deadline = time.monotonic() + 1800
        while True:
            with self.c.session_factory() as session:
                docs = list(session.scalars(select(Document).where(Document.owner_id == owner_id)))
                by_name = {d.original_filename: d for d in docs if d.original_filename in names}
                states = {d.status for d in by_name.values()}
                if DocumentStatus.FAILED in states:
                    failed = [
                        f"{d.original_filename}: {d.error_message}"
                        for d in by_name.values()
                        if d.status == DocumentStatus.FAILED
                    ]
                    raise RuntimeError(f"Processing failed: {failed}")
                if states == {DocumentStatus.COMPLETED} and len(by_name) == len(names):
                    owner = session.get(User, owner_id)
                    session.expunge_all()
                    return owner, by_name  # type: ignore[return-value]
            if time.monotonic() > deadline:
                raise TimeoutError("Documents weren't processed within 30 minutes")
            if not self.c.process_queue():
                time.sleep(1)

    # --- 2. retrieval -----------------------------------------------------------------------

    def _retriever(self, session: Session) -> Retriever:
        s = self.c.settings
        config = RetrievalConfig(
            candidates=s.retrieval_candidates,
            rerank_candidates=s.rerank_candidates,
            rrf_k=s.rrf_k,
            mmr_lambda=s.mmr_lambda,
        )
        return Retriever(session, self.c.embedder, self.c.vector_store, self._bm25, self.c.reranker, config)

    def run_retrieval(
        self,
        items: list[EvalItem],
        owner: User,
        documents: dict[str, Document],
        strategies: list[Strategy],
        ks: list[int],
    ) -> tuple[dict, dict, list[float | None]]:
        name_of = {d.id: name for name, d in documents.items()}
        summary, details = {}, {}
        best_rerank: list[float | None] = []
        with self.c.session_factory() as session:
            retriever = self._retriever(session)
            for strategy in strategies:
                rows, latencies = [], []
                for item in items:
                    result = retriever.retrieve(
                        owner_id=owner.id,
                        documents=list(documents.values()),
                        query=item.question,
                        top_k=DEPTH,
                        strategy=strategy,
                    )
                    latencies.append(result.timings_ms.get("total", 0.0))
                    passages = [
                        RetrievedPassage(name_of[c.document_id], c.page_start, c.page_end) for c in result.chunks
                    ]
                    if strategy == Strategy.HYBRID_RERANK and result.strategy == Strategy.HYBRID_RERANK:
                        best_rerank.append(result.chunks[0].rerank_score if result.chunks else None)
                    if not item.answerable:
                        continue
                    relevant = item.relevant_pages()
                    rows.append(
                        {
                            "id": item.id,
                            "question": item.question,
                            "first_relevant_rank": first_relevant_rank(passages, relevant),
                            "rr": reciprocal_rank(passages, relevant),
                            **{f"hit@{k}": hit_at_k(passages, relevant, k) for k in ks},
                            **{f"recall@{k}": recall_at_k(passages, relevant, k) for k in ks},
                            "top_pages": [f"{p.document} p.{p.page_start}-{p.page_end}" for p in passages[:3]],
                        }
                    )
                summary[str(strategy)] = {
                    "questions": len(rows),
                    **{f"hit@{k}": round(mean([r[f"hit@{k}"] for r in rows]), 4) for k in ks},
                    **{f"recall@{k}": round(mean([r[f"recall@{k}"] for r in rows]), 4) for k in ks},
                    "mrr": round(mean([r["rr"] for r in rows]), 4),
                    "avg_latency_ms": round(mean(latencies), 1),
                }
                details[str(strategy)] = rows
                logger.info("Retrieval %s: %s", strategy, summary[str(strategy)])
        return summary, details, best_rerank

    # --- 4. answers -----------------------------------------------------------------------------

    def run_answers(
        self, items: list[EvalItem], owner: User, documents: dict[str, Document]
    ) -> tuple[dict, list[dict]]:
        if self.c.chat_model is None:
            raise RuntimeError("Answer evaluation needs a chat model: set GROQ_API_KEY (or use --skip-answers)")
        judge = FaithfulnessJudge(self.c.judge_model or self.c.chat_model)
        name_of = {d.id: name for name, d in documents.items()}
        rows = []
        with self.c.session_factory() as session:
            service = RagAnswerService(self._retriever(session), self.c.chat_model, self.c.chat_model, self.c.settings)
            for number, item in enumerate(items, start=1):
                if number > 1 and self.pause_seconds:
                    time.sleep(self.pause_seconds)
                logger.info("Answering %d/%d: %s", number, len(items), item.id)
                started = time.perf_counter()
                try:
                    result = service.generate(
                        AnswerRequest(
                            owner_id=owner.id, question=item.question, history=[], documents=list(documents.values())
                        )
                    )
                except AnswerGenerationError as exc:
                    logger.warning("Answer failed for %s: %s", item.id, exc)
                    rows.append(
                        {"id": item.id, "question": item.question, "answerable": item.answerable, "error": str(exc)}
                    )
                    continue
                row = {
                    "id": item.id,
                    "question": item.question,
                    "answerable": item.answerable,
                    "status": str(result.status),
                    "answer": result.content,
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                    "citations": [
                        f"{name_of.get(c.document_id, '?')} p.{c.page_start}-{c.page_end}" for c in result.citations
                    ],
                }
                if result.status == AnswerStatus.ANSWERED:
                    relevant = item.relevant_pages()
                    cited_ok = [
                        any((name_of.get(c.document_id), p) in relevant for p in range(c.page_start, c.page_end + 1))
                        for c in result.citations
                    ]
                    row["citation_accuracy"] = mean([1.0 if ok else 0.0 for ok in cited_ok]) if cited_ok else None
                    passages = self._cited_texts(session, result)
                    judgement = judge.judge(item.question, result.content, passages)
                    row["faithfulness"] = judgement.score
                    row["claims"] = judgement.claims
                    if judgement.error:
                        logger.warning("Judge failed for %s: %s", item.id, judgement.error)
                        row["judge_error"] = judgement.error
                rows.append(row)

        ok = [r for r in rows if "error" not in r]
        answerable = [r for r in ok if r["answerable"]]
        refusals = refusal_scores([r["status"] == "insufficient_context" for r in ok], [r["answerable"] for r in ok])
        faith = [r["faithfulness"] for r in ok if r.get("faithfulness") is not None]
        cites = [r["citation_accuracy"] for r in ok if r.get("citation_accuracy") is not None]
        judge_errors = [r["judge_error"] for r in ok if r.get("judge_error")]
        answer_errors = [r["error"] for r in rows if "error" in r]
        summary = {
            "questions": len(rows),
            "unanswerable_questions": sum(1 for r in rows if not r["answerable"]),
            "errors": len(answer_errors),
            "first_error": answer_errors[0] if answer_errors else None,
            "judge_errors": len(judge_errors),
            "first_judge_error": judge_errors[0] if judge_errors else None,
            "answered": sum(1 for r in ok if r["status"] == "answered"),
            "faithfulness": round(mean(faith), 4) if faith else None,
            "judged_answers": len(faith),
            "citation_accuracy": round(mean(cites), 4) if cites else None,
            "answers_without_citations": sum(1 for r in answerable if r["status"] == "answered" and not r["citations"]),
            "refusal_precision": round(refusals.precision, 4),
            "refusal_recall": round(refusals.recall, 4),
            "false_refusal_rate": round(refusals.false_refusal_rate, 4),
            "avg_latency_ms": round(mean([r["latency_ms"] for r in ok]), 1),
        }
        return summary, rows

    @staticmethod
    def _cited_texts(session: Session, result) -> list[str]:
        from app.models import Chunk

        ids = [c.chunk_id for c in result.citations]
        if not ids:
            # No citations: judge against what retrieval found, so unsupported claims still show.
            ids = [uuid.UUID(r["chunk_id"]) for r in (result.retrieval_trace or {}).get("results", [])]
        texts = {c.id: c.text for c in session.scalars(select(Chunk).where(Chunk.id.in_(ids)))}
        return [texts[i] for i in ids if i in texts]

    # --- everything ---------------------------------------------------------------------------

    def run(
        self,
        items: list[EvalItem],
        data_dir: Path,
        *,
        dataset_name: str,
        strategies: list[Strategy],
        ks: list[int],
        with_answers: bool,
    ) -> EvalReport:
        s = self.c.settings
        report = EvalReport(
            dataset=dataset_name,
            settings={
                "embedding_model": s.embedding_model_label,
                "reranker": getattr(self.c.reranker, "model_name", None),
                "reranker_backend": s.reranker_backend,
                "chunk_size_tokens": s.chunk_size_tokens,
                "chunk_overlap_tokens": s.chunk_overlap_tokens,
                "answer_strategy": s.retrieval_strategy,
                "answer_top_k": s.answer_top_k,
                "answer_min_relevance": s.answer_min_relevance,
                "llm_model": getattr(self.c.chat_model, "model_name", None),
                "judge_model": getattr(self.c.judge_model or self.c.chat_model, "model_name", None),
            },
        )
        owner, documents = self.prepare_documents(items, data_dir)
        report.retrieval, report.retrieval_details, best = self.run_retrieval(items, owner, documents, strategies, ks)

        if best and len(best) == len(items) and any(not i.answerable for i in items):
            sweep = threshold_sweep(best, [i.answerable for i in items], THRESHOLDS)
            report.threshold_sweep = [vars(x) for x in sweep]
            chosen = best_threshold(sweep)
            report.recommended_threshold = vars(chosen) if chosen else None

        if with_answers:
            report.answers, report.answer_details = self.run_answers(items, owner, documents)
        return report
