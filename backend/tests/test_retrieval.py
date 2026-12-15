"""Phase 3: keyword search, rank fusion, MMR, reranking, and the /api/search endpoint."""

import math
import uuid

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.retrieval.bm25 import BM25Index, analyze
from app.services.retrieval.ranking import maximal_marginal_relevance, reciprocal_rank_fusion
from app.vectorstore import VectorRecord
from tests.helpers import make_topic_pdf, upload, user_headers

STRATEGIES = ["dense", "dense_mmr", "bm25", "hybrid", "hybrid_rerank"]

# --- text analysis and BM25 ------------------------------------------------------------


def test_analyze_removes_stop_words_and_stems():
    assert analyze("The food chains of the ecosystem") == ["food", "chain", "ecosystem"]
    assert analyze("Decomposers decompose; decomposition") == ["decompos", "decompos", "decomposit"]
    assert analyze("CO2 levels in 1953") == ["co2", "level", "1953"]


def _index(texts: dict[str, list[str]]):
    """texts: document name → chunk texts. Returns (index, documents, loader, id_of)."""
    ids = {name: uuid.uuid4() for name in texts}
    chunk_ids = {(name, i): uuid.uuid4() for name, chunks in texts.items() for i in range(len(chunks))}
    calls: list[uuid.UUID] = []

    def load(doc_id):
        calls.append(doc_id)
        name = next(n for n, i in ids.items() if i == doc_id)
        return [(chunk_ids[(name, i)], t) for i, t in enumerate(texts[name])]

    return BM25Index(), [(ids[n], None) for n in texts], load, chunk_ids, calls


def test_bm25_ranks_rare_matching_terms_first():
    index, docs, load, cid, _ = _index(
        {
            "a": [
                "Energy flows through the ecosystem from producers.",
                "The detritus food chain starts with dead organic matter.",
                "Producers capture energy from sunlight.",
            ]
        }
    )
    hits = index.search("detritus food chain", docs, load, limit=3)
    assert hits[0].chunk_id == cid[("a", 1)]
    assert all(h.score > 0 for h in hits)


def test_bm25_scores_across_several_documents_and_ignores_non_matches():
    index, docs, load, cid, _ = _index({"a": ["Mitochondria make ATP."], "b": ["Chloroplasts capture light."]})
    hits = index.search("chloroplasts", docs, load, limit=5)
    assert [h.chunk_id for h in hits] == [cid[("b", 0)]]
    assert index.search("the of and", docs, load, limit=5) == []  # only stop words


def test_bm25_caches_documents_until_they_are_reprocessed():
    index, docs, load, _, calls = _index({"a": ["Rubisco fixes carbon."]})
    index.search("rubisco", docs, load, limit=1)
    index.search("carbon", docs, load, limit=1)
    assert len(calls) == 1  # tokenised once
    from datetime import UTC, datetime

    reprocessed = [(docs[0][0], datetime.now(UTC))]
    index.search("carbon", reprocessed, load, limit=1)
    assert len(calls) == 2  # new processed_at → reloaded


# --- fusion and diversification ------------------------------------------------------------


def test_rrf_rewards_agreement_between_lists():
    a, b, c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    fused = reciprocal_rank_fusion([[a, b], [c, b]], k=60)
    assert fused[0][0] == b  # 2nd in both beats 1st in one
    assert fused[0][1] == pytest.approx(2 / 62)
    assert {x for x, _ in fused} == {a, b, c}


def _unit(x: float, y: float) -> list[float]:
    length = math.hypot(x, y)
    return [x / length, y / length]


def test_mmr_avoids_near_duplicates():
    query = _unit(1, 0.3)
    best, near_duplicate, different = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    candidates = [(best, _unit(1, 0.27)), (near_duplicate, _unit(1, 0.25)), (different, _unit(1, 1))]
    # Balanced: after the best match, prefer the passage that adds something new.
    assert maximal_marginal_relevance(query, candidates, limit=2, lambda_=0.5) == [best, different]
    # Pure relevance (λ = 1) would take the near-duplicate.
    assert maximal_marginal_relevance(query, candidates, limit=2, lambda_=1.0) == [best, near_duplicate]


# --- the search endpoint ---------------------------------------------------------------


@pytest.fixture
def topic_doc(client, alice, worker):
    doc_id = upload(client, alice, make_topic_pdf(), filename="Biology notes.pdf").json()["id"]
    assert worker.process_next_job()
    return doc_id


def covers(result: dict, page: int) -> bool:
    return result["page_start"] <= page <= result["page_end"]


def search(client, headers, query, **kwargs):
    return client.post("/api/search", headers=headers, json={"query": query, **kwargs})


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_strategy_finds_the_right_page(client, alice, topic_doc, strategy):
    resp = search(client, alice, "Which enzyme fixes carbon dioxide in the Calvin cycle?", strategy=strategy, top_k=3)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["strategy"] == strategy
    top = body["results"][0]
    assert "Calvin cycle" in top["text"]
    assert covers(top, 1)
    assert top["document_title"] == "Biology notes"


def test_default_strategy_reports_every_stage(client, alice, topic_doc):
    body = search(client, alice, "detritus food chain decomposers").json()
    assert body["strategy"] == "hybrid_rerank"
    assert body["searched_documents"] == 1
    top = body["results"][0]
    assert covers(top, 3)
    assert top["fused_rank"] is not None and top["rerank_score"] is not None
    assert top["bm25_rank"] is not None or top["dense_rank"] is not None
    assert {"embed_query", "dense", "bm25", "fuse", "rerank", "total"} <= set(body["timings_ms"])


def test_results_are_limited_and_ordered(client, alice, topic_doc):
    results = search(client, alice, "energy", top_k=2, strategy="hybrid").json()["results"]
    assert len(results) <= 2
    assert results == sorted(results, key=lambda r: r["score"], reverse=True)


def test_keyword_search_catches_exact_terms(client, alice, topic_doc):
    results = search(client, alice, "sinoatrial", strategy="bm25").json()["results"]
    assert len(results) >= 1 and covers(results[0], 4)


def test_scope_can_be_limited_to_chosen_documents(client, alice, worker):
    heart = upload(client, alice, make_topic_pdf([TOPIC_HEART]), filename="heart.pdf").json()["id"]
    plants = upload(client, alice, make_topic_pdf([TOPIC_PLANTS]), filename="plants.pdf").json()["id"]
    worker.process_next_job()
    worker.process_next_job()
    body = search(client, alice, "heart ventricle", document_ids=[plants]).json()
    assert body["searched_documents"] == 1
    assert all(r["document_id"] == plants for r in body["results"])
    everywhere = search(client, alice, "heart ventricle").json()
    assert everywhere["results"][0]["document_id"] == heart


TOPIC_HEART = "The heart pumps blood. The left ventricle has the thickest wall of the four chambers."
TOPIC_PLANTS = "Plants absorb water through roots. Xylem carries water up the stem to the leaves."


def test_unprocessed_documents_are_not_searched(client, alice):
    upload(client, alice, make_topic_pdf())  # worker never runs
    body = search(client, alice, "Calvin cycle").json()
    assert body["searched_documents"] == 0 and body["results"] == []


def test_users_cannot_search_each_others_documents(client, alice, bob, topic_doc):
    assert search(client, bob, "Calvin cycle").json()["results"] == []
    assert search(client, bob, "Calvin cycle", document_ids=[topic_doc]).status_code == 404


def test_stale_vectors_without_chunks_are_ignored(client, alice, topic_doc, vector_store):
    owner = next(iter(vector_store.vectors.values()))[1]
    ghost = uuid.uuid4()
    some_embedding = next(iter(vector_store.vectors.values()))[2]
    vector_store.upsert([VectorRecord(ghost, uuid.UUID(topic_doc), owner, some_embedding)])
    for strategy in ("dense", "hybrid_rerank"):
        results = search(client, alice, "Calvin cycle", strategy=strategy, top_k=20).json()["results"]
        assert str(ghost) not in {r["chunk_id"] for r in results}


def test_deleted_documents_disappear_from_search(client, alice, topic_doc):
    client.delete(f"/api/documents/{topic_doc}", headers=alice)
    assert search(client, alice, "Calvin cycle").json()["results"] == []


def test_without_a_reranker_hybrid_rerank_falls_back_to_hybrid(settings, engine, storage, vector_store, worker):
    app = create_app(settings, storage=storage, vector_store=vector_store, reranker=None)
    with TestClient(app) as c:
        headers = user_headers(c, "norerank@example.com")
        upload(c, headers, make_topic_pdf())
        worker.process_next_job()
        body = c.post("/api/search", headers=headers, json={"query": "Calvin cycle"}).json()
        assert body["strategy"] == "hybrid"
        assert body["results"][0]["rerank_score"] is None


def test_search_validation(client, alice):
    assert search(client, alice, "   ").status_code == 422
    assert search(client, alice, "x", top_k=21).status_code == 422
    assert search(client, alice, "x", strategy="magic").status_code == 422
    assert client.post("/api/search", json={"query": "x"}).status_code == 401


def test_reranker_scores_are_stable_probabilities():
    from app.services.retrieval.reranker import sigmoid

    assert sigmoid(0) == 0.5
    assert sigmoid(1000) == 1.0 and sigmoid(-1000) == 0.0  # no overflow on extreme logits
    assert math.isnan(sigmoid(float("nan")))


def test_broken_reranker_falls_back_to_hybrid_order(settings, engine, storage, vector_store, worker):
    class NaNReranker:
        model_name = "broken"

        def score(self, query, passages):
            return [float("nan")] * len(passages)

    app = create_app(settings, storage=storage, vector_store=vector_store, reranker=NaNReranker())
    with TestClient(app) as c:
        headers = user_headers(c, "nan@example.com")
        upload(c, headers, make_topic_pdf())
        worker.process_next_job()
        body = c.post("/api/search", headers=headers, json={"query": "Calvin cycle carbon dioxide"}).json()
        assert body["strategy"] == "hybrid"  # honest about what actually ran
        assert body["results"] and "Calvin cycle" in body["results"][0]["text"]
        assert all(r["rerank_score"] is None for r in body["results"])


def test_reranker_exception_falls_back_instead_of_500(settings, engine, storage, vector_store, worker):
    class Exploding:
        model_name = "exploding"

        def score(self, query, passages):
            raise FileNotFoundError("onnx/model.onnx not found")

    app = create_app(settings, storage=storage, vector_store=vector_store, reranker=Exploding())
    with TestClient(app) as c:
        headers = user_headers(c, "explode@example.com")
        upload(c, headers, make_topic_pdf())
        worker.process_next_job()
        resp = c.post("/api/search", headers=headers, json={"query": "Calvin cycle"})
        assert resp.status_code == 200 and resp.json()["strategy"] == "hybrid"
