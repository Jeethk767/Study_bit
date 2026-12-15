from sqlalchemy import func, select

from app.models import Message
from app.services.answer_service import AnswerGenerationError
from tests.helpers import make_pdf, upload


def test_create_and_list_conversations(client, alice):
    doc_id = upload(client, alice, make_pdf()).json()["id"]
    resp = client.post("/api/conversations", headers=alice, json={"title": "Exam prep", "document_ids": [doc_id]})
    assert resp.status_code == 201
    conv = resp.json()
    assert conv["title"] == "Exam prep" and conv["document_ids"] == [doc_id]

    client.post("/api/conversations", headers=alice, json={})
    listing = client.get("/api/conversations", headers=alice).json()
    assert listing["total"] == 2
    assert listing["items"][0]["title"] == "New conversation"  # most recent first


def test_conversation_with_unknown_document_is_rejected(client, alice):
    resp = client.post(
        "/api/conversations", headers=alice, json={"document_ids": ["00000000-0000-0000-0000-000000000001"]}
    )
    assert resp.status_code == 404


def test_chat_starts_a_conversation(client, alice, worker):
    doc_id = upload(client, alice, make_pdf()).json()["id"]
    worker.process_next_job()
    resp = client.post(
        "/api/chat",
        headers=alice,
        json={"message": "  What is   natural selection?  ", "document_ids": [doc_id]},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["conversation"]["title"] == "What is natural selection?"
    assert body["conversation"]["document_ids"] == [doc_id]
    assert body["user_message"]["role"] == "user"
    assert body["user_message"]["content"] == "What is   natural selection?"  # stripped, not rewritten
    answer = body["assistant_message"]
    assert answer["role"] == "assistant"
    assert answer["status"] == "answered"
    assert "Natural selection" in answer["content"]
    assert answer["citations"] and answer["citations"][0]["document_id"] == doc_id


def test_chat_continues_a_conversation_and_history_is_ordered(client, alice):
    first = client.post("/api/chat", headers=alice, json={"message": "first question"}).json()
    conv_id = first["conversation"]["id"]
    for text in ["second question", "third question"]:
        resp = client.post("/api/chat", headers=alice, json={"message": text, "conversation_id": conv_id})
        assert resp.status_code == 200

    history = client.get(f"/api/chat/history/{conv_id}", headers=alice).json()
    assert history["total"] == 6
    assert [m["role"] for m in history["messages"]] == ["user", "assistant"] * 3
    assert [m["content"] for m in history["messages"][::2]] == ["first question", "second question", "third question"]

    page = client.get(f"/api/chat/history/{conv_id}", headers=alice, params={"limit": 2, "offset": 4}).json()
    assert [m["content"] for m in page["messages"]][0] == "third question"


def test_chat_bumps_conversation_to_top_of_list(client, alice):
    old = client.post("/api/chat", headers=alice, json={"message": "old"}).json()["conversation"]["id"]
    client.post("/api/chat", headers=alice, json={"message": "new"})
    client.post("/api/chat", headers=alice, json={"message": "again", "conversation_id": old})
    assert client.get("/api/conversations", headers=alice).json()["items"][0]["id"] == old


def test_chat_validation(client, alice):
    assert client.post("/api/chat", headers=alice, json={"message": "   "}).status_code == 422
    assert client.post("/api/chat", headers=alice, json={"message": "x" * 4001}).status_code == 422
    conv_id = client.post("/api/conversations", headers=alice, json={}).json()["id"]
    resp = client.post(
        "/api/chat", headers=alice, json={"message": "hi", "conversation_id": conv_id, "document_ids": []}
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "invalid_input"


def test_chat_with_unknown_conversation(client, alice):
    resp = client.post(
        "/api/chat", headers=alice, json={"message": "hi", "conversation_id": "00000000-0000-0000-0000-000000000002"}
    )
    assert resp.status_code == 404


def test_failed_answer_saves_nothing(settings, engine, storage, vector_store, session_factory):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.helpers import user_headers

    class BrokenAnswers:
        def generate(self, request):
            raise AnswerGenerationError("groq down")

    app = create_app(settings, storage=storage, vector_store=vector_store, answer_service=BrokenAnswers())
    with TestClient(app) as c:
        headers = user_headers(c, "carol@example.com")
        resp = c.post("/api/chat", headers=headers, json={"message": "hello"})
        assert resp.status_code == 503
        assert c.get("/api/conversations", headers=headers).json()["total"] == 0
    with session_factory() as s:
        assert s.scalar(select(func.count()).select_from(Message)) == 0


def test_delete_conversation_removes_messages(client, alice, session_factory):
    conv_id = client.post("/api/chat", headers=alice, json={"message": "hello"}).json()["conversation"]["id"]
    assert client.delete(f"/api/conversations/{conv_id}", headers=alice).status_code == 204
    assert client.get(f"/api/chat/history/{conv_id}", headers=alice).status_code == 404
    with session_factory() as s:
        assert s.scalar(select(func.count()).select_from(Message)) == 0


def test_deleting_a_document_removes_it_from_conversations(client, alice):
    doc_id = upload(client, alice, make_pdf()).json()["id"]
    conv = client.post("/api/chat", headers=alice, json={"message": "q", "document_ids": [doc_id]}).json()
    client.delete(f"/api/documents/{doc_id}", headers=alice)
    history = client.get(f"/api/chat/history/{conv['conversation']['id']}", headers=alice).json()
    assert history["conversation"]["document_ids"] == []
    assert history["total"] == 2  # messages are kept
