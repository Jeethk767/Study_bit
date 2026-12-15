"""Phase 5: evaluation metrics, the judge, the dataset, and a full run with stand-in models."""

import json
import sys
from pathlib import Path

import pytest

from app.evaluation.dataset import EvalItem, load_dataset
from app.evaluation.judge import FaithfulnessJudge, parse_judgement
from app.evaluation.metrics import (
    RetrievedPassage,
    best_threshold,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    refusal_scores,
    threshold_sweep,
)
from app.evaluation.report import to_markdown, write_report
from app.evaluation.runner import EvalComponents, EvaluationRunner
from app.services.generation.llm import ExtractiveChatModel, LLMResponse
from app.services.retrieval.reranker import TermOverlapReranker
from app.services.retrieval.retriever import Strategy
from tests.helpers import TOPIC_PAGES, make_topic_pdf

REPO = Path(__file__).resolve().parents[2]

# --- metrics ------------------------------------------------------------------------------------

RELEVANT = {("book.pdf", 4), ("book.pdf", 5)}


def P(doc, start, end=None):
    return RetrievedPassage(doc, start, end or start)


def test_hit_recall_and_rr():
    ranked = [P("book.pdf", 1), P("other.pdf", 4), P("book.pdf", 3, 4), P("book.pdf", 5)]
    assert hit_at_k(ranked, RELEVANT, 2) == 0.0  # page 4 of a *different* document doesn't count
    assert hit_at_k(ranked, RELEVANT, 3) == 1.0  # a chunk spanning pages 3–4 counts
    assert recall_at_k(ranked, RELEVANT, 3) == 0.5
    assert recall_at_k(ranked, RELEVANT, 4) == 1.0
    assert reciprocal_rank(ranked, RELEVANT) == pytest.approx(1 / 3)
    assert reciprocal_rank([P("book.pdf", 9)], RELEVANT) == 0.0


def test_refusal_scores_and_threshold_choice():
    scores = refusal_scores(refused=[True, True, False, False], answerable=[False, True, True, False])
    assert (scores.precision, scores.recall, scores.false_refusal_rate) == (0.5, 0.5, 0.5)

    best = [0.95, 0.80, 0.30, 0.02, 0.001, None]  # last three unanswerable
    answerable = [True, True, True, False, False, False]
    sweep = threshold_sweep(best, answerable, [0.0, 0.01, 0.1, 0.5])
    assert [round(s.recall, 3) for s in sweep] == [0.333, 0.667, 1.0, 1.0]  # None always refused
    assert sweep[3].false_refusal_rate == pytest.approx(1 / 3)  # 0.5 would refuse an answerable one
    assert best_threshold(sweep).threshold == 0.1


# --- judge ----------------------------------------------------------------------------------------


def test_parse_judgement_ignores_thinking():
    text = '<think>The {format} needs claims... {"claims": []} no wait</think>\n{"claims": [{"claim": "A", "supported": true}]}'
    assert parse_judgement(text).score == 1.0


def test_parse_judgement():
    good = parse_judgement('Sure! {"claims": [{"claim": "A", "supported": true}, {"claim": "B", "supported": false}]}')
    assert good.score == 0.5 and good.error is None
    assert parse_judgement("no json here").error
    assert parse_judgement('{"claims": [}').error
    assert parse_judgement('{"claims": []}').score is None  # nothing to judge


class ScriptedJudge:
    model_name = "scripted-judge"

    def __init__(self, supported=True):
        self.supported = supported
        self.prompts = []

    def complete(self, messages, *, max_tokens=None):
        self.prompts.append(messages[-1].content)
        claims = [{"claim": "the answer's claim", "supported": self.supported}]
        return LLMResponse(json.dumps({"claims": claims}), self.model_name)


def test_judge_sees_sources_question_and_answer():
    judge = ScriptedJudge()
    result = FaithfulnessJudge(judge).judge("Q?", "A [1].", ["passage one"])
    assert result.score == 1.0
    assert "[1] passage one" in judge.prompts[0] and "QUESTION: Q?" in judge.prompts[0]


# --- dataset --------------------------------------------------------------------------------------


def test_items_validate_answerability():
    with pytest.raises(ValueError):
        EvalItem(id="x", question="q", answerable=True, relevant=[])
    with pytest.raises(ValueError):
        EvalItem(id="x", question="q", answerable=False, relevant=[{"document": "a.pdf", "pages": [1]}])


def test_committed_dataset_loads():
    items = load_dataset(REPO / "eval" / "datasets" / "ncert_biology.jsonl")
    assert len(items) >= 60
    assert sum(not i.answerable for i in items) >= 10
    assert all(i.evidence for i in items if i.answerable)


@pytest.mark.skipif(not (REPO / "data" / "class_12" / "biology").exists(), reason="sample PDFs not present")
def test_committed_dataset_matches_the_pdfs():
    """Every label must still be what the builder derives from the PDFs (catches parser
    changes that move text between pages, and hand edits to the JSONL)."""
    sys.path.insert(0, str(REPO / "backend" / "scripts"))
    import build_eval_dataset as builder

    indexes = {doc: builder.page_index(builder.DATA_DIR / doc) for doc in (builder.ECO, builder.EVO)}
    for item in load_dataset(REPO / "eval" / "datasets" / "ncert_biology.jsonl"):
        if not item.answerable:
            continue
        [rel] = item.relevant
        text, spans = indexes[rel.document]
        derived = set().union(*(builder.pages_for(q, text, spans) for q in item.evidence))
        assert sorted(derived) == rel.pages, item.id


# --- a full run with stand-in models -----------------------------------------------------------------


@pytest.fixture
def mini_dataset(tmp_path):
    data_dir = tmp_path / "pdfs"
    data_dir.mkdir()
    (data_dir / "notes.pdf").write_bytes(make_topic_pdf())  # page 1 photosynthesis … page 4 heart
    lines = [
        {
            "id": "a1",
            "question": "Which enzyme fixes carbon dioxide in the Calvin cycle?",
            "answerable": True,
            "relevant": [{"document": "notes.pdf", "pages": [1]}],
            "evidence": ["Rubisco"],
        },
        {
            "id": "a2",
            "question": "What did Darwin observe in Galapagos finches?",
            "answerable": True,
            "relevant": [{"document": "notes.pdf", "pages": [2]}],
            "evidence": ["finches"],
        },
        {
            "id": "a3",
            "question": "What does the detritus food chain begin with?",
            "answerable": True,
            "relevant": [{"document": "notes.pdf", "pages": [3]}],
            "evidence": ["detritus"],
        },
        {
            "id": "a4",
            "question": "Which node sets the rhythm of the heartbeat?",
            "answerable": True,
            "relevant": [{"document": "notes.pdf", "pages": [4]}],
            "evidence": ["sinoatrial"],
        },
        {"id": "u1", "question": "Who won the 2011 cricket world cup?", "answerable": False},
        {"id": "u2", "question": "What is the capital city of Australia?", "answerable": False},
    ]
    path = tmp_path / "mini.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return load_dataset(path), data_dir


def components(settings, session_factory, storage, vector_store, worker, judge):
    from app.services.ingestion.embedder import HashingEmbedder

    return EvalComponents(
        session_factory=session_factory,
        settings=settings,
        storage=storage,
        vector_store=vector_store,
        embedder=HashingEmbedder(),
        reranker=TermOverlapReranker(),
        process_queue=worker.process_next_job,
        chat_model=ExtractiveChatModel(),
        judge_model=judge,
    )


def test_full_evaluation_run(settings, engine, session_factory, storage, vector_store, worker, mini_dataset, tmp_path):
    items, data_dir = mini_dataset
    judge = ScriptedJudge()
    runner = EvaluationRunner(components(settings, session_factory, storage, vector_store, worker, judge))
    report = runner.run(
        items, data_dir, dataset_name="mini", strategies=list(Strategy), ks=[1, 3, 5], with_answers=True
    )

    assert set(report.retrieval) == {s.value for s in Strategy}
    for metrics in report.retrieval.values():
        assert metrics["questions"] == 4
        assert 0 <= metrics["mrr"] <= 1 and metrics["hit@5"] >= metrics["hit@1"]
    assert report.retrieval["bm25"]["hit@1"] == 1.0  # distinct topics per page: keyword search nails it

    assert len(report.threshold_sweep) > 0  # hybrid_rerank scores were collected for every question
    answers = report.answers
    assert answers["questions"] == 6 and answers["errors"] == 0
    assert answers["refusal_recall"] == 1.0  # both unanswerable questions refused
    assert answers["faithfulness"] == 1.0 and answers["judged_answers"] == answers["answered"]
    assert answers["citation_accuracy"] is not None
    assert len(judge.prompts) == answers["answered"]  # refusals aren't sent to the judge

    folder = write_report(report, tmp_path / "results", [1, 3, 5])
    markdown = (folder / "report.md").read_text()
    assert "| `hybrid_rerank`" in markdown and "Faithfulness" in markdown
    assert json.loads((folder / "report.json").read_text())["answers"]["questions"] == 6


def test_rerunning_reuses_documents(settings, engine, session_factory, storage, vector_store, worker, mini_dataset):
    from sqlalchemy import func, select

    from app.models import Document

    items, data_dir = mini_dataset
    runner = EvaluationRunner(components(settings, session_factory, storage, vector_store, worker, ScriptedJudge()))
    for _ in range(2):
        runner.run(items, data_dir, dataset_name="mini", strategies=[Strategy.BM25], ks=[1], with_answers=False)
    with session_factory() as s:
        assert s.scalar(select(func.count()).select_from(Document)) == 1


def test_unfaithful_answers_are_scored_down(
    settings, engine, session_factory, storage, vector_store, worker, mini_dataset
):
    items, data_dir = mini_dataset
    runner = EvaluationRunner(
        components(settings, session_factory, storage, vector_store, worker, ScriptedJudge(False))
    )
    report = runner.run(
        items, data_dir, dataset_name="mini", strategies=[Strategy.HYBRID_RERANK], ks=[1], with_answers=True
    )
    assert report.answers["faithfulness"] == 0.0


def test_missing_pdf_is_reported(
    settings, engine, session_factory, storage, vector_store, worker, mini_dataset, tmp_path
):
    items, _ = mini_dataset
    runner = EvaluationRunner(components(settings, session_factory, storage, vector_store, worker, ScriptedJudge()))
    with pytest.raises(FileNotFoundError, match="notes.pdf"):
        runner.run(
            items, tmp_path / "empty", dataset_name="mini", strategies=[Strategy.BM25], ks=[1], with_answers=False
        )


def test_markdown_handles_retrieval_only_reports():
    from app.evaluation.runner import EvalReport

    report = EvalReport(dataset="d", settings={"answer_min_relevance": 0.05})
    report.retrieval = {"bm25": {"questions": 1, "hit@1": 1.0, "recall@1": 1.0, "mrr": 1.0, "avg_latency_ms": 2.0}}
    text = to_markdown(report, [1])
    assert "| `bm25`" in text and "## Answers" not in text


assert TOPIC_PAGES  # the mini dataset's pages follow tests.helpers.TOPIC_PAGES' order


def test_sample_keeps_unanswerable_questions():
    from app.evaluation.dataset import take_sample

    items = load_dataset(REPO / "eval" / "datasets" / "ncert_biology.jsonl")
    sample = take_sample(items, 20)
    assert len(sample) == 20
    assert 2 <= sum(not i.answerable for i in sample) <= 4  # same mix as the full set (10 of 68)
    assert take_sample(items, None) == items
    assert sum(not i.answerable for i in take_sample(items, 3)) == 1


def test_judge_and_answer_failures_are_reported(
    settings, engine, session_factory, storage, vector_store, worker, mini_dataset
):
    class FailingJudge:
        model_name = "failing"

        def complete(self, messages, *, max_tokens=None):
            from app.services.generation.llm import LLMError

            raise LLMError("RateLimitError: 429 tokens per minute exceeded")

    items, data_dir = mini_dataset
    runner = EvaluationRunner(components(settings, session_factory, storage, vector_store, worker, FailingJudge()))
    report = runner.run(
        items, data_dir, dataset_name="mini", strategies=[Strategy.HYBRID_RERANK], ks=[1], with_answers=True
    )
    answers = report.answers
    assert answers["judge_errors"] == answers["answered"] > 0
    assert "429" in answers["first_judge_error"] and answers["faithfulness"] is None
    markdown = to_markdown(report, [1])
    assert "Judge calls that failed" in markdown and "429 tokens per minute" in markdown
