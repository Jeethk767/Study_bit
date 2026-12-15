"""Phase 2: parsing, chunking and embedding, and how the worker stores the results."""

import re
import uuid
from pathlib import Path

import pytest
from sqlalchemy import select

from app.models import Chunk, Document
from app.services.ingestion.chunker import TokenChunker
from app.services.ingestion.embedder import HashingEmbedder
from app.services.ingestion.errors import IngestionError
from app.services.ingestion.parser import ParsedDocument, ParsedPage, PyMuPdfParser, strip_boilerplate
from app.worker.runner import IngestionWorker
from tests.conftest import make_pipeline
from tests.helpers import make_pdf, upload

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "class_12" / "biology"
counter = HashingEmbedder().count_tokens


def write_pdf(tmp_path: Path, **kwargs) -> Path:
    path = tmp_path / "doc.pdf"
    path.write_bytes(make_pdf(**kwargs))
    return path


# --- parser ---------------------------------------------------------------------


def test_parser_reads_pages_and_drops_running_headers_and_page_numbers(tmp_path):
    parsed = PyMuPdfParser().parse(write_pdf(tmp_path, pages=5, header="CHAPTER 6 EVOLUTION"))
    assert parsed.page_count == 5
    all_text = " ".join(p for page in parsed.pages for p in page.paragraphs)
    assert "CHAPTER 6 EVOLUTION" not in all_text
    assert not any(str(n) in all_text.split() for n in range(101, 106))  # footer page numbers
    assert "Page 3." in all_text  # body text kept


def test_parser_rejects_pdf_without_any_text(tmp_path):
    with pytest.raises(IngestionError, match="scanned"):
        PyMuPdfParser().parse(write_pdf(tmp_path, pages=2, text=False))


def test_parser_rejects_unreadable_file(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.7 not really")
    with pytest.raises(IngestionError):
        PyMuPdfParser().parse(path)


def test_strip_boilerplate_keeps_body_text_that_merely_looks_similar():
    body = "In experiment {} the cells were grown for a week, then stained, fixed and counted under the microscope at high power by two observers."
    pages = [["BIOLOGY", body.format(i), "Footer 2024", str(100 + i)] for i in range(6)]
    cleaned = strip_boilerplate(pages)
    # Short repeated lines and page numbers go; long paragraphs stay even when they differ only by a number.
    assert cleaned == [[body.format(i)] for i in range(6)]


def test_page_numbers_are_removed_even_mid_page():
    # Page 207 onwards; on two pages layout puts the number between body blocks.
    body = "Energy decreases at successive trophic levels, so food chains rarely exceed four links."
    pages = [
        [body, body, body, "207", "Figure 12.1 A pond ecosystem", body, body, body],
        [body, body, "Figure 12.2 Trophic levels", "208", body, body, body],
        [body, body, body, "209", body, body],
        [body, body, "210", body, body, body],
        [body, body, "Table 3 shows 4 values", "12", body, body, body],  # a number that isn't this page's stays
    ]
    cleaned = strip_boilerplate(pages)
    flat = [b for page in cleaned for b in page]
    assert not {"207", "208", "209", "210"} & set(flat)
    assert "12" in flat and "Figure 12.1 A pond ecosystem" in flat


@pytest.mark.skipif(not DATA_DIR.exists(), reason="sample PDFs not present")
def test_parser_on_real_textbook_chapter():
    parsed = PyMuPdfParser().parse(DATA_DIR / "12. Ecosystem.pdf")
    text = " ".join(p for page in parsed.pages for p in page.paragraphs)
    assert parsed.page_count == 11 and parsed.pages_without_text == 0
    assert "2024-25" not in text  # repeated footer removed
    assert "detritus food chain" in text
    page_texts = [" ".join(p.paragraphs) for p in parsed.pages]
    assert not any(
        re.search(rf"(^|\s){205 + i}(\s|$)", t) for i, t in enumerate(page_texts)
    )  # printed page numbers (205, 206, …) gone


# --- chunker ----------------------------------------------------------------------


def doc_of(*pages: list[str]) -> ParsedDocument:
    return ParsedDocument(pages=[ParsedPage(number=i + 1, paragraphs=p) for i, p in enumerate(pages)])


def test_chunks_respect_size_and_cover_all_text():
    sentences = [f"Sentence number {i} explains a separate idea in some detail." for i in range(60)]
    chunker = TokenChunker(counter, chunk_size=80, overlap=15)
    chunks = chunker.chunk(doc_of([" ".join(sentences[:30])], [" ".join(sentences[30:])]))
    assert len(chunks) > 3
    assert all(c.token_count <= 80 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert all(s in joined for s in sentences)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_consecutive_chunks_overlap():
    sentences = [f"Fact {i} is stated here clearly." for i in range(40)]
    chunks = TokenChunker(counter, chunk_size=60, overlap=15).chunk(doc_of([" ".join(sentences)]))
    for a, b in zip(chunks, chunks[1:], strict=False):
        last_sentence = a.text.split(". ")[-1].rstrip(".")
        assert last_sentence in b.text


def test_chunks_record_their_page_range():
    chunks = TokenChunker(counter, chunk_size=40, overlap=0).chunk(
        doc_of(["Alpha one. Alpha two."], ["Beta one. Beta two."], ["Gamma one."])
    )
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 3
    assert all(1 <= c.page_start <= c.page_end <= 3 for c in chunks)


def test_sentence_running_onto_next_page_is_not_split_as_a_paragraph():
    chunks = TokenChunker(counter, chunk_size=100, overlap=0).chunk(
        doc_of(["Primary production is the amount of"], ["biomass produced per unit area."])
    )
    assert chunks[0].text == "Primary production is the amount of biomass produced per unit area."
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)


def test_overlong_sentence_is_split_and_never_loops():
    giant = " ".join(["word"] * 500)  # one 'sentence' far bigger than a chunk
    chunks = TokenChunker(counter, chunk_size=50, overlap=10).chunk(doc_of([giant]))
    assert all(c.token_count <= 50 for c in chunks)
    assert sum(c.text.count("word") for c in chunks) >= 500


def test_chunker_rejects_bad_settings():
    with pytest.raises(ValueError):
        TokenChunker(counter, chunk_size=100, overlap=60)
    with pytest.raises(ValueError):
        TokenChunker(counter, chunk_size=10, overlap=0)


# --- pipeline and worker ------------------------------------------------------------------


def test_processing_stores_chunks_in_postgres_and_vectors_with_the_same_ids(
    client, alice, worker, session_factory, vector_store
):
    doc_id = upload(client, alice, make_pdf(pages=4)).json()["id"]
    worker.process_next_job()

    with session_factory() as s:
        chunks = list(s.scalars(select(Chunk).where(Chunk.document_id == uuid.UUID(doc_id)).order_by(Chunk.ordinal)))
        doc = s.get(Document, doc_id)
    assert len(chunks) > 1
    assert {c.id for c in chunks} == vector_store.ids_for(uuid.UUID(doc_id))  # shared keys, one vector per chunk
    assert all(1 <= c.page_start <= c.page_end <= 4 for c in chunks)
    assert doc.chunking_version == "tokens-v1:120/20"
    owner = next(iter(vector_store.vectors.values()))[1]
    assert owner == doc.owner_id  # vectors carry the owner for filtering


def test_chunks_endpoint_lists_passages_with_pages(client, alice, worker):
    doc_id = upload(client, alice, make_pdf(pages=3)).json()["id"]
    worker.process_next_job()
    page = client.get(f"/api/documents/{doc_id}/chunks", headers=alice, params={"limit": 2}).json()
    assert page["total"] == client.get(f"/api/documents/{doc_id}", headers=alice).json()["chunk_count"]
    assert [c["ordinal"] for c in page["items"]] == [0, 1]
    first = page["items"][0]
    assert first["page_start"] == 1 and "Page 1." in first["text"] and first["token_count"] > 0


def test_chunks_of_another_users_document_are_hidden(client, alice, bob, worker):
    doc_id = upload(client, alice, make_pdf()).json()["id"]
    worker.process_next_job()
    assert client.get(f"/api/documents/{doc_id}/chunks", headers=bob).status_code == 404


def test_scanned_pdf_fails_with_a_clear_message(client, alice, worker):
    doc_id = upload(client, alice, make_pdf(pages=2, text=False)).json()["id"]
    worker.process_next_job()
    worker.process_next_job()  # second and last attempt (test max_attempts=2)
    doc = client.get(f"/api/documents/{doc_id}", headers=alice).json()
    assert doc["status"] == "failed"
    assert "scanned" in doc["error_message"]


def test_reprocessing_replaces_rather_than_duplicates(client, alice, worker, session_factory, vector_store):
    doc_id = upload(client, alice, make_pdf(pages=2)).json()["id"]
    worker.process_next_job()
    with session_factory() as s:  # queue the same document again, as a retry or re-index would
        from app.models import IngestionJob, JobStatus

        job = s.scalar(select(IngestionJob).where(IngestionJob.document_id == uuid.UUID(doc_id)))
        job.status = JobStatus.QUEUED
        job.attempts = 0
        s.commit()
    worker.process_next_job()
    with session_factory() as s:
        rows = s.scalars(select(Chunk.id).where(Chunk.document_id == uuid.UUID(doc_id))).all()
    assert set(rows) == vector_store.ids_for(uuid.UUID(doc_id))
    assert len(rows) == client.get(f"/api/documents/{doc_id}", headers=alice).json()["chunk_count"]


def test_vector_store_outage_is_retried_then_reported(client, alice, worker, vector_store):
    doc_id = upload(client, alice, make_pdf()).json()["id"]
    vector_store.fail = True
    worker.process_next_job()
    doc = client.get(f"/api/documents/{doc_id}", headers=alice).json()
    assert doc["status"] == "pending" and "search index was unavailable" in doc["error_message"]

    vector_store.fail = False
    worker.process_next_job()  # the retry succeeds once the store is back
    assert client.get(f"/api/documents/{doc_id}", headers=alice).json()["status"] == "completed"


def test_vectors_are_removed_if_document_deleted_during_processing(
    client, alice, session_factory, storage, settings, vector_store
):
    real = make_pipeline(settings, vector_store)

    class DeleteMidway:
        def run(self, job):
            result = real.run(job)  # vectors written…
            client.delete(f"/api/documents/{job.document_id}", headers=alice)  # …then the owner deletes it
            return result

        def discard(self, document_id):
            real.discard(document_id)

    upload(client, alice, make_pdf(pages=2))
    IngestionWorker(session_factory, storage, DeleteMidway(), settings).process_next_job()
    assert vector_store.vectors == {}


def test_deleting_a_processed_document_removes_its_vectors(client, alice, worker, vector_store):
    doc_id = upload(client, alice, make_pdf(pages=2)).json()["id"]
    worker.process_next_job()
    assert vector_store.count_document(uuid.UUID(doc_id)) > 0
    client.delete(f"/api/documents/{doc_id}", headers=alice)
    assert vector_store.count_document(uuid.UUID(doc_id)) == 0


def test_chunk_size_larger_than_model_limit_is_refused(tmp_path, vector_store):
    from app.services.ingestion.pipeline import DocumentIngestionPipeline, IngestionInput

    embedder = HashingEmbedder(max_tokens=100)
    pipeline = DocumentIngestionPipeline(
        PyMuPdfParser(), TokenChunker(embedder.count_tokens, chunk_size=200, overlap=20), embedder, vector_store
    )
    with pytest.raises(RuntimeError, match="exceeds"):
        pipeline.run(IngestionInput(uuid.uuid4(), uuid.uuid4(), write_pdf(tmp_path)))
