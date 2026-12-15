"""Run the evaluation:

    python -m app.evaluation                      # retrieval + answers (needs GROQ_API_KEY)
    python -m app.evaluation --skip-answers       # retrieval only: no LLM calls, no cost
    python -m app.evaluation --limit 10           # quick try on 10 questions (same answerable/unanswerable mix)

Uses the same .env, database, ChromaDB and models as the app. Documents are processed for a
dedicated evaluation account, so your own documents and conversations are untouched.
"""

import argparse
import logging
from pathlib import Path

from app.core.config import REPO_ROOT, get_settings
from app.core.logging import configure_logging
from app.db.session import create_db_engine, create_session_factory
from app.evaluation.dataset import load_dataset, take_sample
from app.evaluation.report import to_markdown, write_report
from app.evaluation.runner import EvalComponents, EvaluationRunner
from app.services.generation.llm import ChatMessage, GroqChatModel, LLMError, build_chat_models
from app.services.ingestion.chunker import TokenChunker
from app.services.ingestion.embedder import build_embedder
from app.services.ingestion.parser import PyMuPdfParser
from app.services.ingestion.pipeline import DocumentIngestionPipeline
from app.services.retrieval.reranker import build_reranker
from app.services.retrieval.retriever import Strategy
from app.storage import LocalFileStorage
from app.vectorstore import build_vector_store
from app.worker.runner import IngestionWorker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate StudyPal's retrieval and answers on a labelled question set."
    )
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "eval" / "datasets" / "ncert_biology.jsonl")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "class_12" / "biology")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "eval" / "results")
    parser.add_argument(
        "--strategies", nargs="+", default=[s.value for s in Strategy], choices=[s.value for s in Strategy]
    )
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--skip-answers", action="store_true", help="retrieval metrics only (no LLM calls)")
    parser.add_argument("--judge-model", help="Groq model for the faithfulness judge (default: the answer model)")
    parser.add_argument("--limit", type=int, help="only N questions (keeps the answerable/unanswerable mix)")
    parser.add_argument("--max-retries", type=int, default=6, help="Groq retries per call, with backoff (rate limits)")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds to wait between questions")
    return parser.parse_args()


def check_model(role: str, model) -> None:
    """One tiny call before the run, so a wrong model name or key fails in seconds rather than
    after many answers' worth of API calls."""
    try:
        model.complete([ChatMessage("user", "Reply with the word OK.")], max_tokens=20)
    except LLMError as exc:
        raise SystemExit(
            f"The {role} model {model.model_name!r} can't be used: {exc}\n"
            "List the models your key can use with GET https://api.groq.com/openai/v1/models"
        ) from exc


def main() -> None:
    args = parse_args()
    settings = get_settings()
    configure_logging(settings.log_level)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    items = take_sample(load_dataset(args.dataset), args.limit)
    settings = settings.model_copy(update={"llm_max_retries": args.max_retries})
    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)
    storage = LocalFileStorage(settings.storage_dir)
    vector_store = build_vector_store(settings)
    embedder = build_embedder(settings)
    chunker = TokenChunker(
        embedder.count_tokens, chunk_size=settings.chunk_size_tokens, overlap=settings.chunk_overlap_tokens
    )
    pipeline = DocumentIngestionPipeline(PyMuPdfParser(), chunker, embedder, vector_store)
    worker = IngestionWorker(session_factory, storage, pipeline, settings)

    chat_model = judge_model = None
    if not args.skip_answers:
        chat_model, _ = build_chat_models(settings)
        if chat_model is None:
            raise SystemExit("Answer evaluation needs GROQ_API_KEY in .env (or run with --skip-answers).")
        if args.judge_model:
            judge_model = GroqChatModel(
                api_key=settings.groq_api_key.get_secret_value(),  # type: ignore[union-attr]
                model=args.judge_model,
                timeout=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
                max_tokens=2000,
            )

    for role, model in (("answer", chat_model), ("judge", judge_model)):
        if model is not None:
            check_model(role, model)

    runner = EvaluationRunner(
        pause_seconds=args.pause,
        components=EvalComponents(
            session_factory=session_factory,
            settings=settings,
            storage=storage,
            vector_store=vector_store,
            embedder=embedder,
            reranker=build_reranker(settings),
            process_queue=worker.process_next_job,
            chat_model=chat_model,
            judge_model=judge_model,
        ),
    )
    ks = sorted(set(args.k))
    report = runner.run(
        items,
        args.data_dir,
        dataset_name=args.dataset.name,
        strategies=[Strategy(s) for s in args.strategies],
        ks=ks,
        with_answers=not args.skip_answers,
    )
    folder = write_report(report, args.out, ks)
    print("\n" + to_markdown(report, ks))
    print(f"Saved to {folder}")
    engine.dispose()


if __name__ == "__main__":
    main()
