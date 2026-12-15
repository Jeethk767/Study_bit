"""Rank fusion and diversification."""

import uuid
from collections.abc import Sequence


def reciprocal_rank_fusion(rankings: Sequence[Sequence[uuid.UUID]], k: int = 60) -> list[tuple[uuid.UUID, float]]:
    """Combine ranked lists: score(d) = Σ 1 / (k + rank_i(d)), ranks starting at 1.

    Uses only positions, not raw scores, so BM25 scores and cosine similarities (which are on
    unrelated scales) can be fused without any normalisation. k=60 is the value from the
    original paper (Cormack et al., 2009); it damps the influence of any single list's top spot.
    """
    scores: dict[uuid.UUID, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def maximal_marginal_relevance(
    query: Sequence[float],
    candidates: Sequence[tuple[uuid.UUID, Sequence[float]]],
    *,
    limit: int,
    lambda_: float = 0.5,
) -> list[uuid.UUID]:
    """Pick results that are relevant to the query but not near-duplicates of each other.

    Each step chooses the candidate maximising
        λ · sim(query, c) − (1 − λ) · max sim(c, already chosen).
    Embeddings must be normalised, so the dot product is the cosine similarity. This is what
    the prototype's `search_type="mmr"` did (LangChain's default λ = 0.5).
    """
    remaining = list(candidates)
    relevance = {cid: _dot(query, emb) for cid, emb in remaining}
    chosen: list[tuple[uuid.UUID, Sequence[float]]] = []
    while remaining and len(chosen) < limit:
        best, best_score = None, float("-inf")
        for cid, emb in remaining:
            redundancy = max((_dot(emb, e) for _, e in chosen), default=0.0)
            score = lambda_ * relevance[cid] - (1 - lambda_) * redundancy
            if score > best_score:
                best, best_score = (cid, emb), score
        chosen.append(best)  # type: ignore[arg-type]
        remaining.remove(best)  # type: ignore[arg-type]
    return [cid for cid, _ in chosen]
