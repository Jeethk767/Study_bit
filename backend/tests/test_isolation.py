"""One user must never see, change or reference another user's data. Every case answers 404,
so a guessed ID reveals nothing about whether it exists."""

from tests.helpers import make_pdf, upload


def test_users_cannot_see_or_touch_each_others_documents(client, alice, bob, storage, session_factory):
    doc_id = upload(client, alice, make_pdf()).json()["id"]

    assert client.get("/api/documents", headers=bob).json()["total"] == 0
    assert client.get(f"/api/documents/{doc_id}", headers=bob).status_code == 404
    assert client.delete(f"/api/documents/{doc_id}", headers=bob).status_code == 404

    # Still intact for its owner.
    assert client.get(f"/api/documents/{doc_id}", headers=alice).status_code == 200


def test_users_cannot_scope_conversations_to_others_documents(client, alice, bob):
    doc_id = upload(client, alice, make_pdf()).json()["id"]
    assert client.post("/api/conversations", headers=bob, json={"document_ids": [doc_id]}).status_code == 404
    assert client.post("/api/chat", headers=bob, json={"message": "hi", "document_ids": [doc_id]}).status_code == 404


def test_users_cannot_read_write_or_delete_each_others_conversations(client, alice, bob):
    conv_id = client.post("/api/chat", headers=alice, json={"message": "private question"}).json()["conversation"]["id"]

    assert client.get("/api/conversations", headers=bob).json()["total"] == 0
    assert client.get(f"/api/chat/history/{conv_id}", headers=bob).status_code == 404
    assert (
        client.post("/api/chat", headers=bob, json={"message": "hijack", "conversation_id": conv_id}).status_code == 404
    )
    assert client.delete(f"/api/conversations/{conv_id}", headers=bob).status_code == 404

    history = client.get(f"/api/chat/history/{conv_id}", headers=alice).json()
    assert history["total"] == 2  # bob's attempts added nothing
