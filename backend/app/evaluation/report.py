"""Write an evaluation report as JSON (everything) and Markdown (the tables you read)."""

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from app.evaluation.runner import EvalReport

STRATEGY_NOTES = {
    "dense": "embedding similarity only",
    "dense_mmr": "dense + MMR diversity (the original prototype)",
    "bm25": "keyword search only",
    "hybrid": "dense + BM25, Reciprocal Rank Fusion",
    "hybrid_rerank": "hybrid + cross-encoder reranking",
}


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def to_markdown(report: EvalReport, ks: list[int]) -> str:
    lines = [f"# Evaluation: {report.dataset}", "", f"_Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC_", ""]
    lines += ["## Setup", "", "| Setting | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in report.settings.items()]

    any_strategy = next(iter(report.retrieval.values()), {})
    lines += [
        "",
        f"## Retrieval ({any_strategy.get('questions', 0)} answerable questions, top {max(ks)} passages)",
        "",
        "| Strategy | "
        + " | ".join(f"Hit@{k}" for k in ks)
        + " | "
        + " | ".join(f"Recall@{k}" for k in ks)
        + " | MRR | Avg latency |",
        "|---|" + "---|" * (2 * len(ks) + 2),
    ]
    for name, m in report.retrieval.items():
        hits = " | ".join(_pct(m[f"hit@{k}"]) for k in ks)
        recalls = " | ".join(_pct(m[f"recall@{k}"]) for k in ks)
        lines.append(
            f"| `{name}` ({STRATEGY_NOTES.get(name, '')}) | {hits} | {recalls} | {m['mrr']:.3f} | {m['avg_latency_ms']:.0f} ms |"
        )
    lines += [
        "",
        "Hit@K: questions with a relevant passage in the top K. Recall@K: share of the labelled pages "
        "covered by the top K. MRR: mean of 1/rank of the first relevant passage.",
    ]

    if report.threshold_sweep:
        lines += [
            "",
            "## Relevance threshold (hybrid_rerank)",
            "",
            'Refusing when the best reranker score is below the threshold. "Unanswerable" is the positive class.',
            "",
            "| Threshold | Refusal precision | Refusal recall | Answerable wrongly refused | F1 |",
            "|---|---|---|---|---|",
        ]
        for row in report.threshold_sweep:
            lines.append(
                f"| {row['threshold']} | {_pct(row['precision'])} | {_pct(row['recall'])} | "
                f"{_pct(row['false_refusal_rate'])} | {row['f1']:.3f} |"
            )
        rec = report.recommended_threshold
        current = report.settings.get("answer_min_relevance")
        if rec:
            lines += [
                "",
                f"**Recommended `ANSWER_MIN_RELEVANCE={rec['threshold']}`** (best F1 while wrongly refusing at most 5% "
                f"of answerable questions; currently {current}).",
            ]
        else:
            lines += ["", "No threshold keeps wrong refusals of answerable questions at or below 5%."]

    if report.answers:
        a = report.answers
        lines += [
            "",
            f"## Answers ({a['questions']} questions, model `{report.settings.get('llm_model')}`, "
            f"judge `{report.settings.get('judge_model')}`)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Faithfulness (supported claims, {a['judged_answers']} judged answers) | {_pct(a['faithfulness'])} |",
            f"| Citation accuracy (citations pointing at a labelled page) | {_pct(a['citation_accuracy'])} |",
            f"| Answered without any citation | {a['answers_without_citations']} |",
            f"| Unanswerable questions correctly refused (refusal recall) | {_pct(a['refusal_recall'])} |",
            f"| Refusals that were correct (refusal precision) | {_pct(a['refusal_precision'])} |",
            f"| Answerable questions wrongly refused | {_pct(a['false_refusal_rate'])} |",
            f"| Answers that failed (e.g. rate limits) | {a['errors']} |",
            f"| Judge calls that failed | {a.get('judge_errors', 0)} |",
            f"| Average latency | {a['avg_latency_ms']:.0f} ms |",
        ]
        if not a.get("unanswerable_questions"):
            lines += ["", "_No unanswerable questions in this run, so the refusal rows only show wrong refusals._"]
        for label, key in (("First answer error", "first_error"), ("First judge error", "first_judge_error")):
            if a.get(key):
                lines += ["", f"**{label}:** `{a[key][:300]}`"]

    default = report.retrieval_details.get("hybrid_rerank") or next(iter(report.retrieval_details.values()), [])
    misses = [r for r in default if not r.get(f"hit@{min(5, max(ks))}")]
    if misses:
        lines += ["", f"## Missed in the top {min(5, max(ks))} (default strategy)", ""]
        lines += [f"- **{r['id']}** {r['question']} → got {', '.join(r['top_pages']) or 'nothing'}" for r in misses]
    return "\n".join(lines) + "\n"


def write_report(report: EvalReport, out_dir: Path, ks: list[int]) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    folder = out_dir / stamp
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(asdict(report), indent=2, default=str), encoding="utf-8")
    (folder / "report.md").write_text(to_markdown(report, ks), encoding="utf-8")
    return folder
