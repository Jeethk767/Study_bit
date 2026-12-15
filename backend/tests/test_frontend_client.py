"""The Streamlit frontend's API client, driven against the real backend app.

Catches any drift between what the frontend sends or expects and what the API actually does.
"""

import sys
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
sys.path.insert(0, str(FRONTEND))

from studypal_ui.api import ApiClient, ApiError, AuthExpired  # noqa: E402

from tests.helpers import make_topic_pdf  # noqa: E402


@pytest.fixture
def ui(client) -> ApiClient:
    return ApiClient(base_url="http://testserver", client=client)


def test_full_flow_through_the_frontend_client(ui, worker):
    assert ui.ready()["status"] == "ok"
    ui.register("frontend@example.com", "long-enough-pw", "Front End")
    ui.login("frontend@example.com", "long-enough-pw")
    assert ui.me()["full_name"] == "Front End"

    pdf = make_topic_pdf()
    doc = ui.upload("notes.pdf", pdf)
    assert doc["status"] == "pending"
    with pytest.raises(ApiError) as duplicate:
        ui.upload("again.pdf", pdf)
    assert duplicate.value.code == "conflict"  # the Library page shows this as "already uploaded"

    worker.process_next_job()
    [listed] = ui.list_documents()["items"]
    assert listed["status"] == "completed" and listed["chunk_count"] > 0
    assert ui.list_documents(status="completed")["total"] == 1
    assert ui.chunks(doc["id"], limit=2)["items"][0]["page_start"] == 1

    found = ui.search("Calvin cycle carbon dioxide", strategy="bm25", top_k=3)
    assert found["results"] and found["strategy"] == "bm25"

    turn = ui.chat("Which enzyme fixes carbon dioxide in the Calvin cycle?", document_ids=[doc["id"]])
    conversation_id = turn["conversation"]["id"]
    assert turn["assistant_message"]["status"] == "answered"
    follow_up = ui.chat("Where does it happen?", conversation_id=conversation_id, document_ids=[doc["id"]])
    assert follow_up["conversation"]["id"] == conversation_id  # document_ids ignored when continuing

    history = ui.history(conversation_id)
    assert history["total"] == 4 and history["messages"][1]["citations"]
    assert ui.videos(history["messages"][1]["id"])["enabled"] is False

    assert ui.list_conversations()["total"] == 1
    ui.delete_conversation(conversation_id)
    ui.delete_document(doc["id"])
    assert ui.list_documents()["total"] == 0


def test_errors_carry_the_apis_code_and_message(ui):
    with pytest.raises(AuthExpired):
        ui.me()
    with pytest.raises(ApiError) as bad:
        ui.register("not-an-email", "long-enough-pw")
    assert bad.value.status == 422 and bad.value.code == "validation_error"
    ui.register("x@example.com", "long-enough-pw")
    with pytest.raises(AuthExpired) as wrong:
        ui.login("x@example.com", "wrong-password")
    assert wrong.value.message == "Incorrect email or password"


def test_unreachable_api_raises_api_unavailable():
    from studypal_ui.api import ApiUnavailable

    with pytest.raises(ApiUnavailable, match="Can't reach"):
        ApiClient(base_url="http://127.0.0.1:1").ready()
