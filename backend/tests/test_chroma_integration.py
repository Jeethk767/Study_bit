"""Against a real ChromaDB server. Skipped when none is reachable.

docker compose up -d chroma        # then: CHROMA_TEST_PORT=8001 pytest tests/test_chroma_integration.py
"""

import os
import uuid

import chromadb
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.main import create_app
from app.models import Chunk
from app.vectorstore import VectorRecord
from app.vectorstore.chroma import ChromaVectorStore
from app.worker.runner import IngestionWorker
from tests.conftest import make_pipeline
from tests.helpers import make_pdf, upload, user_headers

HOST = os.environ.get("CHROMA_TEST_HOST", "localhost")
PORT = int(os.environ.get("CHROMA_TEST_PORT", "8001"))


def _reachable() -> bool:
    try:
        chromadb.HttpClient(host=HOST, port=PORT).heartbeat()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _reachable(), reason=f"no ChromaDB server at {HOST}:{PORT}")


@pytest.fixture
def chroma():
    name = f"test__{uuid.uuid4().hex[:12]}"  # a private collection per test
    store = ChromaVectorStore(host=HOST, port=PORT, collection_name=name)
    yield store
    chromadb.HttpClient(host=HOST, port=PORT).delete_collection(name)


def test_upsert_count_delete(chroma):
    doc_a, doc_b, owner = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    records = [VectorRecord(uuid.uuid4(), doc_a, owner, [1.0, 0.0, 0.0]) for _ in range(3)]
    records.append(VectorRecord(uuid.uuid4(), doc_b, owner, [0.0, 1.0, 0.0]))
    chroma.upsert(records)
    chroma.upsert(records[:2])  # upsert by ID: no duplicates
    assert chroma.count_document(doc_a) == 3
    chroma.delete_document(doc_a)
    assert chroma.count_document(doc_a) == 0
    assert chroma.count_document(doc_b) == 1  # other documents untouched
    chroma.delete_document(doc_a)  # idempotent


def test_vectors_hold_ids_and_filter_metadata_but_no_text(chroma):
    doc, owner, chunk = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    chroma.upsert([VectorRecord(chunk, doc, owner, [0.5, 0.5, 0.0])])
    stored = chroma._get_collection().get(ids=[str(chunk)], include=["metadatas", "documents"])
    assert stored["metadatas"] == [{"document_id": str(doc), "owner_id": str(owner)}]
    assert stored["documents"] == [None]


def test_unreachable_server_raises_vector_store_error():
    from app.vectorstore import VectorStoreError

    store = ChromaVectorStore(host="localhost", port=1, collection_name="nowhere")
    with pytest.raises(VectorStoreError):
        store.check_ready()


def test_full_flow_upload_process_delete(settings, engine, storage, session_factory, chroma):
    app = create_app(settings, storage=storage, vector_store=chroma)
    with TestClient(app) as client:
        headers = user_headers(client, "chroma@example.com")
        assert client.get("/api/health/ready").json()["checks"]["vector_store"] == "ok"
        doc_id = upload(client, headers, make_pdf(pages=3)).json()["id"]

        IngestionWorker(session_factory, storage, make_pipeline(settings, chroma), settings).process_next_job()
        with session_factory() as s:
            chunk_ids = {str(i) for i in s.scalars(select(Chunk.id).where(Chunk.document_id == uuid.UUID(doc_id)))}
        assert chunk_ids
        in_chroma = set(chroma._get_collection().get(where={"document_id": doc_id}, include=[])["ids"])
        assert in_chroma == chunk_ids

        assert client.delete(f"/api/documents/{doc_id}", headers=headers).status_code == 204
        assert chroma.count_document(uuid.UUID(doc_id)) == 0


def test_query_is_filtered_by_owner_and_documents(chroma):
    owner, other_owner = uuid.uuid4(), uuid.uuid4()
    doc_a, doc_b, doc_c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    a1, b1, c1 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    chroma.upsert(
        [
            VectorRecord(a1, doc_a, owner, [1.0, 0.0, 0.0]),
            VectorRecord(b1, doc_b, owner, [0.9, 0.1, 0.0]),
            VectorRecord(c1, doc_c, other_owner, [1.0, 0.0, 0.0]),  # identical vector, someone else's
        ]
    )
    hits = chroma.query([1.0, 0.0, 0.0], owner_id=owner, document_ids=[doc_a, doc_b, doc_c], limit=10)
    assert [h.chunk_id for h in hits] == [a1, b1]  # never the other owner's, even if its ID is passed
    assert hits[0].similarity == pytest.approx(1.0, abs=1e-6)

    only_b = chroma.query([1.0, 0.0, 0.0], owner_id=owner, document_ids=[doc_b], limit=10, include_embeddings=True)
    assert [h.chunk_id for h in only_b] == [b1] and len(only_b[0].embedding) == 3
    assert chroma.query([1.0, 0.0, 0.0], owner_id=owner, document_ids=[], limit=10) == []


def test_search_endpoint_with_real_chroma(settings, engine, storage, session_factory, chroma):
    from tests.helpers import make_topic_pdf

    app = create_app(settings, storage=storage, vector_store=chroma)
    with TestClient(app) as client:
        headers = user_headers(client, "search-chroma@example.com")
        upload(client, headers, make_topic_pdf())
        IngestionWorker(session_factory, storage, make_pipeline(settings, chroma), settings).process_next_job()
        for strategy in ("dense", "dense_mmr", "hybrid_rerank"):
            body = client.post(
                "/api/search", headers=headers, json={"query": "Calvin cycle carbon dioxide", "strategy": strategy}
            ).json()
            assert body["results"], strategy
            assert "Calvin cycle" in body["results"][0]["text"]
            assert body["results"][0]["dense_rank"] is not None

        intruder = user_headers(client, "intruder@example.com")
        assert client.post("/api/search", headers=intruder, json={"query": "Calvin cycle"}).json()["results"] == []
