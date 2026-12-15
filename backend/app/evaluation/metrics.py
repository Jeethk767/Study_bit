"""Retrieval and refusal metrics.

A retrieved chunk is *relevant* when it comes from a labelled document and its page range
overlaps a labelled page.

- Hit@K     share of questions with at least one relevant chunk in the top K
- Recall@K  share of the labelled pages covered by the top K chunks (averaged per question)
- MRR       mean of 1 / rank of the first relevant chunk (0 if none is retrieved)

Refusal metrics treat "unanswerable" as the positive class: precision = refusals that were
right, recall = unanswerable questions that were refused.
"""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedPassage:
    document: str  # file name, as in the dataset
    page_start: int
    page_end: int


def is_relevant(passage: RetrievedPassage, relevant_pages: set[tuple[str, int]]) -> bool:
    return any((passage.document, page) in relevant_pages for page in range(passage.page_start, passage.page_end + 1))


def first_relevant_rank(passages: Sequence[RetrievedPassage], relevant_pages: set[tuple[str, int]]) -> int | None:
    for rank, passage in enumerate(passages, start=1):
        if is_relevant(passage, relevant_pages):
            return rank
    return None


def hit_at_k(passages: Sequence[RetrievedPassage], relevant_pages: set[tuple[str, int]], k: int) -> float:
    return 1.0 if any(is_relevant(p, relevant_pages) for p in passages[:k]) else 0.0


def recall_at_k(passages: Sequence[RetrievedPassage], relevant_pages: set[tuple[str, int]], k: int) -> float:
    if not relevant_pages:
        return 0.0
    covered = {
        (p.document, page)
        for p in passages[:k]
        for page in range(p.page_start, p.page_end + 1)
        if (p.document, page) in relevant_pages
    }
    return len(covered) / len(relevant_pages)


def reciprocal_rank(passages: Sequence[RetrievedPassage], relevant_pages: set[tuple[str, int]]) -> float:
    rank = first_relevant_rank(passages, relevant_pages)
    return 1.0 / rank if rank else 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


@dataclass(frozen=True)
class RefusalScores:
    threshold: float | None
    precision: float  # of the refusals, how many were for unanswerable questions
    recall: float  # of the unanswerable questions, how many were refused
    false_refusal_rate: float  # answerable questions wrongly refused
    f1: float


def refusal_scores(
    refused: Sequence[bool], answerable: Sequence[bool], threshold: float | None = None
) -> RefusalScores:
    true_pos = sum(1 for r, a in zip(refused, answerable, strict=True) if r and not a)
    false_pos = sum(1 for r, a in zip(refused, answerable, strict=True) if r and a)
    unanswerable = sum(1 for a in answerable if not a)
    answerable_count = sum(1 for a in answerable if a)
    precision = true_pos / (true_pos + false_pos) if true_pos + false_pos else 0.0
    recall = true_pos / unanswerable if unanswerable else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    false_rate = false_pos / answerable_count if answerable_count else 0.0
    return RefusalScores(threshold, precision, recall, false_rate, f1)


def threshold_sweep(
    best_scores: Sequence[float | None], answerable: Sequence[bool], thresholds: Sequence[float]
) -> list[RefusalScores]:
    """How the relevance check would behave at each threshold: a question is refused when its
    best reranker score is below the threshold (or nothing was retrieved)."""
    results = []
    for t in thresholds:
        refused = [score is None or score < t for score in best_scores]
        results.append(refusal_scores(refused, answerable, threshold=t))
    return results


def best_threshold(sweep: Sequence[RefusalScores], max_false_refusal: float = 0.05) -> RefusalScores | None:
    """The threshold with the best F1 among those that wrongly refuse at most
    `max_false_refusal` of answerable questions (refusing a real question is the worse error).
    Ties go to the lower threshold."""
    allowed = [s for s in sweep if s.false_refusal_rate <= max_false_refusal]
    if not allowed:
        return None
    return max(allowed, key=lambda s: (round(s.f1, 6), -(s.threshold or 0)))
