from sqlalchemy import func, select

from app.models import Document, DocumentStatus, IngestionJob, JobStatus
from app.services.ingestion.errors import IngestionError
from app.worker.runner import IngestionWorker
from tests.helpers import make_pdf, upload


def test_upload_accepts_pdf_and_queues_ingestion(client, alice, session_factory, storage):
    resp = upload(client, alice, make_pdf(pages=3), filename="Chapter_1 Notes.pdf")
    assert resp.status_code == 202, resp.text
    doc = resp.json()
    assert doc["status"] == "pending"
    assert doc["page_count"] == 3
    assert doc["title"] == "Chapter 1 Notes"
    assert doc["original_filename"] == "Chapter_1 Notes.pdf"
    assert resp.headers["location"] == f"/api/documents/{doc['id']}"
    assert "storage_key" not in doc and "sha256" not in doc  # internal fields stay internal

    with session_factory() as s:
        row = s.get(Document, doc["id"])
        job = s.scalar(select(IngestionJob).where(IngestionJob.document_id == row.id))
    assert job.status == JobStatus.QUEUED
    assert storage.exists(row.storage_key)
    assert row.storage_key.endswith(f"{row.id}.pdf")  # server-generated, not the uploaded name


def test_upload_uses_custom_title(client, alice):
    resp = upload(client, alice, make_pdf(), title="  My title  ")
    assert resp.json()["title"] == "My title"


def test_upload_rejects_non_pdf_content_even_with_pdf_extension(client, alice):
    resp = upload(client, alice, b"PK\x03\x04 this is a zip file", filename="sneaky.pdf")
    assert resp.status_code == 415
    assert resp.json()["error"]["code"] == "unsupported_media_type"


def test_upload_rejects_wrong_extension(client, alice):
    resp = upload(client, alice, make_pdf(), filename="notes.docx")
    assert resp.status_code == 415


def test_upload_rejects_wrong_content_type(client, alice):
    resp = client.post("/api/documents/upload", headers=alice, files={"file": ("notes.pdf", make_pdf(), "image/png")})
    assert resp.status_code == 415


def test_upload_rejects_empty_file(client, alice):
    resp = upload(client, alice, b"")
    assert resp.status_code == 422


def test_upload_rejects_corrupt_pdf(client, alice):
    resp = upload(client, alice, b"%PDF-1.7\n this is not really a pdf \n%%EOF")
    assert resp.status_code == 422
    assert "damaged" in resp.json()["error"]["message"]


def test_upload_rejects_password_protected_pdf(client, alice):
    resp = upload(client, alice, make_pdf(password="hunter22"))
    assert resp.status_code == 422
    assert "Password-protected" in resp.json()["error"]["message"]


def test_upload_rejects_too_many_pages(client, alice):  # test limit is 50 pages
    resp = upload(client, alice, make_pdf(pages=51))
    assert resp.status_code == 422


def test_upload_rejects_oversized_file_before_reading_it(client, alice):  # test limit is 1 MB
    resp = upload(client, alice, b"%PDF-1.7\n" + b"0" * (2 * 1024 * 1024))
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "payload_too_large"


def test_upload_rejects_file_just_over_limit(client, alice):
    # Small enough to pass the early request-size check, so the exact per-file check catches it.
    resp = upload(client, alice, b"%PDF-1.7\n" + b"0" * (1024 * 1024 + 10))
    assert resp.status_code == 413


def test_rejected_uploads_leave_no_files_or_rows(client, alice, session_factory, storage):
    upload(client, alice, b"%PDF-1.7 broken")
    upload(client, alice, b"%PDF-1.7\n" + b"0" * (1024 * 1024 + 10))
    with session_factory() as s:
        assert s.scalar(select(func.count()).select_from(Document)) == 0
    leftovers = [p for p in storage.root.rglob("*") if p.is_file()]
    assert leftovers == []


def test_duplicate_upload_returns_409_with_existing_id(client, alice):
    pdf = make_pdf(marker="same")
    first = upload(client, alice, pdf).json()
    second = upload(client, alice, pdf, filename="copy.pdf")
    assert second.status_code == 409
    assert second.json()["error"]["details"]["document_id"] == first["id"]


def test_same_file_can_be_uploaded_by_different_users(client, alice, bob):
    pdf = make_pdf(marker="shared")
    assert upload(client, alice, pdf).status_code == 202
    assert upload(client, bob, pdf).status_code == 202


def test_list_and_get_documents(client, alice):
    ids = [upload(client, alice, make_pdf(marker=str(i))).json()["id"] for i in range(3)]
    listing = client.get("/api/documents", headers=alice, params={"limit": 2}).json()
    assert listing["total"] == 3
    assert len(listing["items"]) == 2
    assert listing["items"][0]["id"] == ids[-1]  # newest first

    page2 = client.get("/api/documents", headers=alice, params={"limit": 2, "offset": 2}).json()
    assert [d["id"] for d in page2["items"]] == [ids[0]]

    one = client.get(f"/api/documents/{ids[1]}", headers=alice)
    assert one.status_code == 200 and one.json()["id"] == ids[1]


def test_list_filters_by_status(client, alice, worker):
    upload(client, alice, make_pdf(marker="a"))
    upload(client, alice, make_pdf(marker="b"))
    worker.process_next_job()
    assert client.get("/api/documents", headers=alice, params={"status": "completed"}).json()["total"] == 1
    assert client.get("/api/documents", headers=alice, params={"status": "pending"}).json()["total"] == 1
    assert client.get("/api/documents", headers=alice, params={"status": "bogus"}).status_code == 422


def test_get_unknown_or_malformed_id(client, alice):
    assert client.get("/api/documents/00000000-0000-0000-0000-000000000000", headers=alice).status_code == 404
    assert client.get("/api/documents/not-a-uuid", headers=alice).status_code == 422


def test_worker_moves_document_to_completed(client, alice, worker, session_factory):
    doc_id = upload(client, alice, make_pdf(pages=2)).json()["id"]
    assert worker.process_next_job() is True
    assert worker.process_next_job() is False  # queue drained

    doc = client.get(f"/api/documents/{doc_id}", headers=alice).json()
    assert doc["status"] == "completed"
    assert doc["processed_at"] is not None
    assert doc["chunk_count"] > 0
    assert doc["embedding_model"] == "hashing-256"
    assert doc["pages_without_text"] == 0
    with session_factory() as s:
        job = s.scalar(select(IngestionJob).where(IngestionJob.document_id == doc_id))
    assert job.status == JobStatus.SUCCEEDED and job.attempts == 1


class FailingPipeline:
    def run(self, job):
        raise IngestionError("Text extraction failed")


def test_worker_retries_then_marks_failed(client, alice, session_factory, storage, settings):
    worker = IngestionWorker(session_factory, storage, FailingPipeline(), settings)  # max_attempts=2, no delay
    doc_id = upload(client, alice, make_pdf()).json()["id"]

    worker.process_next_job()
    doc = client.get(f"/api/documents/{doc_id}", headers=alice).json()
    assert doc["status"] == "pending"
    assert "Attempt 1 of 2 failed" in doc["error_message"]

    worker.process_next_job()
    doc = client.get(f"/api/documents/{doc_id}", headers=alice).json()
    assert doc["status"] == "failed"
    assert doc["error_message"] == "Text extraction failed"
    assert worker.process_next_job() is False


class CrashingPipeline:
    def run(self, job):
        raise RuntimeError("secret internal detail")


def test_unexpected_errors_are_not_shown_to_users(client, alice, session_factory, storage, settings):
    worker = IngestionWorker(session_factory, storage, CrashingPipeline(), settings)
    doc_id = upload(client, alice, make_pdf()).json()["id"]
    worker.process_next_job()
    worker.process_next_job()
    doc = client.get(f"/api/documents/{doc_id}", headers=alice).json()
    assert doc["status"] == "failed"
    assert "secret" not in doc["error_message"]


def test_stale_running_jobs_are_requeued(client, alice, worker, session_factory):
    from datetime import UTC, datetime, timedelta

    doc_id = upload(client, alice, make_pdf()).json()["id"]
    with session_factory() as s:  # simulate a worker that died mid-job an hour ago
        job = s.scalar(select(IngestionJob).where(IngestionJob.document_id == doc_id))
        job.status = JobStatus.RUNNING
        job.attempts = 1
        job.started_at = datetime.now(UTC) - timedelta(hours=1)
        s.get(Document, doc_id).status = DocumentStatus.PROCESSING
        s.commit()

    assert worker.requeue_stale_jobs() == 1
    assert client.get(f"/api/documents/{doc_id}", headers=alice).json()["status"] == "pending"
    assert worker.process_next_job() is True
    assert client.get(f"/api/documents/{doc_id}", headers=alice).json()["status"] == "completed"


def test_delete_removes_row_file_job_and_vectors(client, alice, session_factory, storage, vector_store):
    doc_id = upload(client, alice, make_pdf()).json()["id"]
    with session_factory() as s:
        key = s.get(Document, doc_id).storage_key

    resp = client.delete(f"/api/documents/{doc_id}", headers=alice)
    assert resp.status_code == 204 and resp.content == b""
    assert client.get(f"/api/documents/{doc_id}", headers=alice).status_code == 404
    assert not storage.exists(key)
    assert [str(d) for d in vector_store.deleted] == [doc_id]
    with session_factory() as s:
        assert s.scalar(select(func.count()).select_from(IngestionJob)) == 0


def test_delete_keeps_everything_if_vector_store_is_down(client, alice, session_factory, storage, vector_store):
    doc_id = upload(client, alice, make_pdf()).json()["id"]
    vector_store.fail = True
    resp = client.delete(f"/api/documents/{doc_id}", headers=alice)
    assert resp.status_code == 503
    assert client.get(f"/api/documents/{doc_id}", headers=alice).status_code == 200
    with session_factory() as s:
        assert storage.exists(s.get(Document, doc_id).storage_key)


def test_worker_discards_results_if_document_deleted_mid_processing(client, alice, session_factory, storage, settings):
    class DeletingPipeline:
        def run(self, job):
            client.delete(f"/api/documents/{job.document_id}", headers=alice)
            from app.services.ingestion.pipeline import IngestionResult

            return IngestionResult(page_count=1)

    worker = IngestionWorker(session_factory, storage, DeletingPipeline(), settings)
    upload(client, alice, make_pdf())
    assert worker.process_next_job() is True  # no crash
    with session_factory() as s:
        assert s.scalar(select(func.count()).select_from(Document)) == 0
