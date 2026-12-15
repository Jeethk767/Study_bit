"""Phase 4: grounded answers with citations, insufficient-context handling, question rewriting,
and the optional YouTube plugin."""

import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.main import create_app
from app.models import Message
from app.services.answer_service import NO_DOCUMENTS_MESSAGE, NOT_FOUND_MESSAGE
from app.services.generation.citations import validate_citations
from app.services.generation.llm import ExtractiveChatModel, LLMError, LLMResponse, build_chat_models
from app.services.generation.prompts import REWRITE_SYSTEM
from app.services.video_service import VideoData, VideoProviderError
from tests.helpers import make_topic_pdf, upload, user_headers

# --- citation validation ------------------------------------------------------------------------


def test_valid_citations_are_kept_and_collected():
    text, cited = validate_citations("Rubisco fixes CO2 [2]. Light splits water [1, 3].", 3)
    assert text == "Rubisco fixes CO2 [2]. Light splits water [1][3]."
    assert cited == [1, 2, 3]


def test_invented_citations_are_removed():
    text, cited = validate_citations("Fact one [1]. Made-up fact [7]. Mixed [2, 9].", 5)
    assert text == "Fact one [1]. Made-up fact. Mixed [2]."
    assert cited == [1, 2]


def test_no_citations():
    assert validate_citations("Plain answer.", 3) == ("Plain answer.", [])


# --- scripted model for precise scenarios -------------------------------------------------------


class ScriptedModel:
    """Returns queued replies; records every prompt it receives."""

    def __init__(self, answers: list[str] | None = None, rewrite: str | None = None, fail: bool = False):
        self.answers = list(answers or [])
        self.rewrite = rewrite
        self.fail = fail
        self.calls: list[list] = []

    @property
    def model_name(self) -> str:
        return "scripted"

    def complete(self, messages, *, max_tokens=None):
        self.calls.append(messages)
        if self.fail:
            raise LLMError("groq is down")
        if messages[0].content == REWRITE_SYSTEM:
            return LLMResponse(self.rewrite or messages[-1].content.rsplit(": ", 1)[-1], "scripted")
        return LLMResponse(self.answers.pop(0), "scripted", prompt_tokens=321, completion_tokens=45)

    def answer_calls(self):
        return [c for c in self.calls if c[0].content != REWRITE_SYSTEM]

    def rewrite_calls(self):
        return [c for c in self.calls if c[0].content == REWRITE_SYSTEM]


@pytest.fixture
def make_client(settings, engine, storage, vector_store, worker):
    """An app using the given chat model; yields (client, alice headers, uploaded document id)."""
    clients = []

    def build(model, *, video_provider=None, upload_doc=True):
        app = create_app(
            settings, storage=storage, vector_store=vector_store, chat_model=model, video_provider=video_provider
        )
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        headers = user_headers(client, f"user-{uuid.uuid4().hex[:6]}@example.com")
        doc_id = None
        if upload_doc:
            doc_id = upload(client, headers, make_topic_pdf(), filename="Biology notes.pdf").json()["id"]
            assert worker.process_next_job()
        return client, headers, doc_id

    yield build
    for c in clients:
        c.__exit__(None, None, None)


def ask(client, headers, message, **kwargs):
    return client.post("/api/chat", headers=headers, json={"message": message, **kwargs})


# --- answering --------------------------------------------------------------------------------------


def test_answer_cites_sources_with_pages_and_text(make_client):
    model = ScriptedModel(["Rubisco captures carbon dioxide in the Calvin cycle [1]. Made up [9]."])
    client, headers, doc_id = make_client(model)
    body = ask(client, headers, "Which enzyme fixes carbon dioxide in the Calvin cycle?").json()

    answer = body["assistant_message"]
    assert answer["status"] == "answered"
    assert answer["content"] == "Rubisco captures carbon dioxide in the Calvin cycle [1]. Made up."
    [citation] = answer["citations"]
    assert citation["marker"] == 1
    assert citation["document_id"] == doc_id and citation["document_title"] == "Biology notes"
    assert citation["page_start"] <= 1 <= citation["page_end"]
    assert "Calvin cycle" in citation["text"]

    # The model saw numbered sources with their pages.
    prompt = model.answer_calls()[0][-1].content
    assert "[1] (Biology notes, p" in prompt and "Question: Which enzyme" in prompt


def test_citations_and_status_come_back_in_history(make_client):
    client, headers, _ = make_client(ScriptedModel(["Decomposers break down detritus [1]."]))
    conv_id = ask(client, headers, "What breaks down dead organic matter in the detritus food chain?").json()[
        "conversation"
    ]["id"]
    history = client.get(f"/api/chat/history/{conv_id}", headers=headers).json()
    user_msg, answer = history["messages"]
    assert user_msg["status"] is None and user_msg["citations"] == []
    assert answer["status"] == "answered" and answer["citations"][0]["marker"] == 1


def test_unrelated_question_is_refused_without_calling_the_model(make_client):
    model = ScriptedModel()
    client, headers, _ = make_client(model)
    answer = ask(client, headers, "Who won the 1998 football world cup?").json()["assistant_message"]
    assert answer["status"] == "insufficient_context"
    assert answer["content"] == NOT_FOUND_MESSAGE
    assert answer["citations"] == []
    assert model.answer_calls() == []  # relevance check stopped it: no cost, nothing to invent


def test_model_saying_insufficient_context_is_honoured(make_client):
    client, headers, _ = make_client(ScriptedModel(["INSUFFICIENT_CONTEXT"]))
    answer = ask(client, headers, "What is the exact yield of the Calvin cycle per photon?").json()["assistant_message"]
    assert answer["status"] == "insufficient_context"
    assert answer["content"] == NOT_FOUND_MESSAGE


def test_without_processed_documents_the_reply_says_so(make_client):
    model = ScriptedModel()
    client, headers, _ = make_client(model, upload_doc=False)
    answer = ask(client, headers, "What is photosynthesis?").json()["assistant_message"]
    assert answer["status"] == "insufficient_context"
    assert answer["content"] == NO_DOCUMENTS_MESSAGE
    assert model.calls == []


def test_follow_up_questions_are_rewritten_before_searching(make_client, session_factory):
    model = ScriptedModel(
        ["Rubisco fixes carbon dioxide [1].", "It is part of the Calvin cycle [1]."],
        rewrite="In which cycle does rubisco fix carbon dioxide?",
    )
    client, headers, _ = make_client(model)
    conv = ask(client, headers, "What does rubisco do?").json()["conversation"]["id"]
    assert model.rewrite_calls() == []  # nothing to rewrite in a first question

    second = ask(client, headers, "Which cycle is it part of?", conversation_id=conv).json()
    assert len(model.rewrite_calls()) == 1
    assert "What does rubisco do?" in model.rewrite_calls()[0][-1].content  # history was given
    with session_factory() as s:
        stored = s.get(Message, uuid.UUID(second["assistant_message"]["id"]))
    assert stored.rewritten_query == "In which cycle does rubisco fix carbon dioxide?"
    assert stored.retrieval_trace["query"] == stored.rewritten_query  # search used the rewrite


def test_answer_records_model_usage_and_retrieval_trace(make_client, session_factory):
    client, headers, doc_id = make_client(ScriptedModel(["Energy flows to the next trophic level [2]."]))
    body = ask(client, headers, "How much energy passes to the next trophic level?").json()
    with session_factory() as s:
        stored = s.get(Message, uuid.UUID(body["assistant_message"]["id"]))
    assert stored.model == "scripted" and stored.prompt_tokens == 321 and stored.completion_tokens == 45
    assert stored.latency_ms is not None
    trace = stored.retrieval_trace
    assert trace["strategy"] == "hybrid_rerank"
    assert trace["results"] and all(r["document_id"] == doc_id for r in trace["results"])
    assert {"fused_rank", "rerank_score", "pages"} <= set(trace["results"][0])


def test_conversation_scope_limits_what_is_searched(make_client, worker):
    client, headers, notes_id = make_client(ExtractiveChatModel())
    heart = "The heart pumps blood. The left ventricle has the thickest wall of the four chambers."
    other_id = upload(client, headers, make_topic_pdf([heart]), filename="heart.pdf").json()["id"]
    worker.process_next_job()
    body = ask(client, headers, "Which chamber of the heart has the thickest wall?", document_ids=[notes_id]).json()
    cited_docs = {c["document_id"] for c in body["assistant_message"]["citations"]}
    assert other_id not in cited_docs


def test_answers_never_draw_on_another_users_documents(make_client):
    client, alice, _ = make_client(ExtractiveChatModel())
    bob = user_headers(client, "bob-answers@example.com")
    answer = ask(client, bob, "Which enzyme fixes carbon dioxide in the Calvin cycle?").json()["assistant_message"]
    assert answer["status"] == "insufficient_context" and answer["citations"] == []


def test_citations_survive_document_deletion(make_client):
    client, headers, doc_id = make_client(ScriptedModel(["Rubisco fixes carbon dioxide [1]."]))
    conv = ask(client, headers, "What does rubisco fix in the Calvin cycle?").json()["conversation"]["id"]
    client.delete(f"/api/documents/{doc_id}", headers=headers)
    citation = client.get(f"/api/chat/history/{conv}", headers=headers).json()["messages"][1]["citations"][0]
    assert citation["document_id"] is None and citation["chunk_id"] is None and citation["text"] is None
    assert citation["document_title"] == "Biology notes"  # what was cited is still shown
    assert citation["page_start"] >= 1


def test_model_outage_returns_503_and_saves_nothing(make_client, session_factory):
    client, headers, _ = make_client(ScriptedModel(fail=True))
    resp = ask(client, headers, "Which enzyme fixes carbon dioxide in the Calvin cycle?")
    assert resp.status_code == 503
    with session_factory() as s:
        assert s.scalars(select(Message)).all() == []


def test_rewrite_failure_falls_back_to_the_original_question(make_client):
    class RewriteBroken(ScriptedModel):
        def complete(self, messages, *, max_tokens=None):
            if messages[0].content == REWRITE_SYSTEM:
                raise LLMError("timeout")
            return super().complete(messages, max_tokens=max_tokens)

    client, headers, _ = make_client(RewriteBroken(["First [1].", "Second [1]."]))
    conv = ask(client, headers, "What does rubisco do in the Calvin cycle?").json()["conversation"]["id"]
    resp = ask(client, headers, "Where does the Calvin cycle happen?", conversation_id=conv)
    assert resp.status_code == 200 and resp.json()["assistant_message"]["status"] == "answered"


def test_missing_groq_key_gives_a_clear_503(make_client):
    client, headers, _ = make_client(None, upload_doc=False)
    resp = ask(client, headers, "anything")
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "service_unavailable"


def test_build_chat_models_without_and_with_a_key(settings):
    assert build_chat_models(settings.model_copy(update={"llm_provider": "groq", "groq_api_key": None})) == (None, None)
    from pydantic import SecretStr

    answer, rewrite = build_chat_models(
        settings.model_copy(update={"llm_provider": "groq", "groq_api_key": SecretStr("gsk_test")})
    )
    assert answer.model_name == "openai/gpt-oss-120b" and rewrite is answer  # no network at construction


def test_groq_errors_become_llm_errors(settings, monkeypatch):
    from pydantic import SecretStr

    model, _ = build_chat_models(settings.model_copy(update={"llm_provider": "groq", "groq_api_key": SecretStr("x")}))

    class Exploding:
        def invoke(self, *_):
            raise RuntimeError("401 invalid api key")

    monkeypatch.setattr(model, "_client", Exploding())
    with pytest.raises(LLMError, match="invalid api key"):
        model.complete([])


# --- YouTube plugin ------------------------------------------------------------------------------------


class FakeVideos:
    def __init__(self, fail=False):
        self.queries: list[str] = []
        self.fail = fail

    def search(self, query, max_results):
        self.queries.append(query)
        if self.fail:
            raise VideoProviderError("quota exceeded")
        return [VideoData(f"vid{i}", f"Video {i} about {query[:20]}", "Channel") for i in range(1, max_results + 1)]


def test_videos_are_off_by_default(make_client):
    client, headers, _ = make_client(ExtractiveChatModel())
    msg = ask(client, headers, "What does rubisco do in the Calvin cycle?").json()["assistant_message"]["id"]
    body = client.get(f"/api/chat/messages/{msg}/videos", headers=headers).json()
    assert body == {"enabled": False, "videos": []}


def test_videos_are_fetched_once_per_answer(make_client):
    videos = FakeVideos()
    client, headers, _ = make_client(ExtractiveChatModel(), video_provider=videos)
    msg = ask(client, headers, "What does rubisco do in the Calvin cycle?").json()["assistant_message"]["id"]
    first = client.get(f"/api/chat/messages/{msg}/videos", headers=headers).json()
    second = client.get(f"/api/chat/messages/{msg}/videos", headers=headers).json()
    assert first["enabled"] is True and len(first["videos"]) == 3
    assert first["videos"][0]["url"] == "https://www.youtube.com/watch?v=vid1"
    assert second == first and videos.queries == ["What does rubisco do in the Calvin cycle?"]  # stored, not re-fetched


def test_no_videos_for_refusals_or_questions(make_client):
    videos = FakeVideos()
    client, headers, _ = make_client(ExtractiveChatModel(), video_provider=videos)
    body = ask(client, headers, "Who won the 1998 football world cup?").json()
    for message in (body["assistant_message"]["id"], body["user_message"]["id"]):
        assert client.get(f"/api/chat/messages/{message}/videos", headers=headers).json()["videos"] == []
    assert videos.queries == []


def test_video_errors_and_access(make_client):
    client, headers, _ = make_client(ExtractiveChatModel(), video_provider=FakeVideos(fail=True))
    msg = ask(client, headers, "What does rubisco do in the Calvin cycle?").json()["assistant_message"]["id"]
    assert client.get(f"/api/chat/messages/{msg}/videos", headers=headers).status_code == 503
    other = user_headers(client, "nosy@example.com")
    assert client.get(f"/api/chat/messages/{msg}/videos", headers=other).status_code == 404


def test_broken_reranker_still_answers_and_saves(settings, engine, storage, vector_store, worker, session_factory):
    class NaNReranker:
        model_name = "broken"

        def score(self, query, passages):
            return [float("nan")] * len(passages)

    app = create_app(
        settings,
        storage=storage,
        vector_store=vector_store,
        reranker=NaNReranker(),
        chat_model=ScriptedModel(["The detritus food chain begins with dead organic matter [1]."]),
    )
    with TestClient(app) as client:
        headers = user_headers(client, "nan-answer@example.com")
        upload(client, headers, make_topic_pdf())
        worker.process_next_job()
        resp = ask(client, headers, "What does the detritus food chain begin with?")
        assert resp.status_code == 200, resp.text  # previously: 500, NaN rejected by Postgres JSON
        answer = resp.json()["assistant_message"]
        assert answer["status"] == "answered" and answer["citations"]
        with session_factory() as s:
            trace = s.get(Message, uuid.UUID(answer["id"])).retrieval_trace
        assert trace["strategy"] == "hybrid"


def test_trace_never_contains_nan():
    from app.services.answer_service import retrieval_trace
    from app.services.retrieval.retriever import RetrievalResult, RetrievedChunk, Strategy

    chunk = RetrievedChunk(uuid.uuid4(), uuid.uuid4(), "T", "x", 1, 1, float("nan"), rerank_score=float("inf"))
    trace = retrieval_trace(RetrievalResult("q", Strategy.HYBRID_RERANK, [chunk], {"rerank": float("nan")}), top_k=1)
    import json

    json.dumps(trace, allow_nan=False)  # raises if any NaN/inf slipped through
    assert trace["results"][0]["score"] is None and trace["timings_ms"]["rerank"] is None


def test_full_width_and_dagger_citations_are_understood():
    # Seen from openai/gpt-oss-120b on Groq: "…(detritus).【1】"
    text, cited = validate_citations("It starts with dead organic matter (detritus).【1】", 3)
    assert text == "It starts with dead organic matter (detritus).[1]" and cited == [1]
    text, cited = validate_citations("A【1†source】 and B【2, 3】 and C［4］ and D [1†L3-L5].", 4)
    assert text == "A[1] and B[2][3] and C[4] and D [1]." and cited == [1, 2, 3, 4]
    assert validate_citations("Bad【9】.", 3) == ("Bad.", [])


def test_wide_bracket_answer_gets_its_citations_saved(make_client):
    client, headers, doc_id = make_client(ScriptedModel(["Rubisco fixes carbon dioxide.【1】"]))
    answer = ask(client, headers, "What does rubisco fix in the Calvin cycle?").json()["assistant_message"]
    assert answer["content"] == "Rubisco fixes carbon dioxide.[1]"
    assert [c["marker"] for c in answer["citations"]] == [1] and answer["citations"][0]["document_id"] == doc_id
