"""Page tests with Streamlit's AppTest and an in-memory fake API (no backend needed)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from studypal_ui.api import ApiError
from tests.fake_api import FakeApi

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run(api: FakeApi, page: str | None = None, logged_in: bool = True, **state) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["api"] = api
    if logged_in:
        at.session_state["user"] = {"email": "student@example.com", "full_name": "Student"}
    for key, value in state.items():
        at.session_state[key] = value
    at.run()
    if page:
        at.switch_page(f"app_pages/{page}.py")
        at.run()
    assert not at.exception, at.exception
    return at


def text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [t.value for t in at.title]
    parts += [h.value for h in at.subheader]
    parts += [i.value for i in at.info] + [e.value for e in at.error] + [w.value for w in at.warning]
    return "\n".join(str(p) for p in parts)


# --- login --------------------------------------------------------------------------------------


def test_login_page_shown_when_logged_out():
    at = run(FakeApi(logged_in=False), logged_in=False)
    assert "StudyPal" in at.title[0].value
    assert len(at.text_input) >= 2 and at.tabs[0].label == "Log in"


def test_wrong_password_shows_error():
    at = run(FakeApi(logged_in=False), logged_in=False)
    at.text_input[0].input("student@example.com")
    at.text_input[1].input("nope")
    at.button[0].click().run()
    assert any("Incorrect email or password" in e.value for e in at.error)


def test_successful_login_opens_chat():
    at = run(FakeApi(logged_in=False), logged_in=False)
    at.text_input[0].input("student@example.com")
    at.text_input[1].input("long-enough-pw")
    at.button[0].click().run()
    assert not at.exception
    assert "Ask your documents" in text(at)


def test_expired_session_returns_to_login_with_a_message():
    api = FakeApi()
    api.expired = True
    at = run(api)  # the chat page's first API call gets a 401
    assert "session has expired" in text(at)
    assert "user" not in at.session_state and at.tabs[0].label == "Log in"


# --- chat ------------------------------------------------------------------------------------------


def test_chat_without_documents_points_to_library():
    at = run(FakeApi())
    assert "Upload a PDF in the **Library** first" in text(at)


def test_asking_shows_answer_with_sources():
    api = FakeApi()
    api.add_document()
    at = run(api)
    at.chat_input[0].set_value("Which enzyme fixes carbon dioxide?").run()
    assert not at.exception
    assert api.calls == ["chat:Which enzyme fixes carbon dioxide?"]
    page = text(at)
    assert "Rubisco fixes carbon dioxide [1]." in page
    assert "\\[1\\] Biology notes**, pp. 5–6" in page  # numbered source with its pages (markdown-escaped)
    assert "captures carbon dioxide" in page  # the cited passage
    assert at.sidebar.button  # the new conversation appears in the sidebar
    assert any(b.label == "Which enzyme fixes carbon dioxide?" for b in at.sidebar.button)


def test_insufficient_context_is_shown_as_a_notice():
    api = FakeApi()
    api.add_document()
    api.reply = {"status": "insufficient_context", "content": "I couldn't find this in your documents.", "cited": False}
    at = run(api)
    at.chat_input[0].set_value("Who won the 2011 cricket world cup?").run()
    assert any("couldn't find this" in i.value for i in at.info)
    assert not any("Sources" in e.label for e in at.expander)


def test_answer_service_outage_is_reported_and_nothing_breaks():
    api = FakeApi()
    api.add_document()
    api.chat_error = ApiError(
        503, "service_unavailable", "Answer generation isn't configured: set GROQ_API_KEY in .env"
    )
    at = run(api)
    at.chat_input[0].set_value("anything").run()
    assert any("GROQ_API_KEY" in e.value for e in at.error)


def test_documents_still_processing_block_asking():
    api = FakeApi()
    api.add_document(status="processing")
    at = run(api)
    assert "still being processed" in text(at)


def test_related_videos_on_request():
    api = FakeApi()
    api.add_document()
    at = run(api)
    at.chat_input[0].set_value("Which enzyme fixes carbon dioxide?").run()
    next(b for b in at.button if b.label == "Related videos").click().run()
    assert "Calvin cycle explained" in text(at)


# --- library -------------------------------------------------------------------------------------------


def test_titles_are_escaped_not_formatted():
    from studypal_ui.components import md

    assert md("12. Ecosystem") == "12\\. Ecosystem"  # not a numbered list
    assert md("a*b*") == "a\\*b\\*"


def test_library_lists_documents_with_status():
    api = FakeApi()
    api.add_document("Ecosystem")
    api.add_document("Evolution", status="failed", error_message="The PDF couldn't be read")
    at = run(api, "library")
    page = text(at)
    assert "Your documents (2)" in page
    assert "Ecosystem" in page and "8 passages" in page
    assert any("couldn't be read" in e.value for e in at.error)


class Uploaded:
    def __init__(self, name: str):
        self.name = name

    def getvalue(self) -> bytes:
        return b"%PDF-1.7"


def test_upload_results_are_reported():
    from studypal_ui.views.library import upload_all

    api = FakeApi()
    api.add_document()  # "Biology notes.pdf" already exists
    results = upload_all(api, [Uploaded("new.pdf"), Uploaded("Biology notes.pdf")])
    assert results == [
        ("success", "new.pdf: uploaded, processing now."),
        ("info", "Biology notes.pdf: you've already uploaded this file."),
    ]
    assert api.calls == ["upload:new.pdf", "upload:Biology notes.pdf"]


def test_upload_errors_are_reported():
    from studypal_ui.views.library import upload_all

    class Rejecting(FakeApi):
        def upload(self, filename, content, title=None):
            raise ApiError(415, "unsupported_media_type", "The file is not a PDF")

    assert upload_all(Rejecting(), [Uploaded("x.pdf")]) == [("error", "x.pdf: The file is not a PDF")]


def test_processing_documents_refresh_on_their_own():
    api = FakeApi()
    api.add_document("Fresh upload", status="processing")
    at = run(api, "library")
    assert "Processing" in text(at)


# --- search ------------------------------------------------------------------------------------------------


def test_search_shows_stage_ranks():
    api = FakeApi()
    api.add_document()
    at = run(api, "search")
    at.text_input[0].input("Calvin cycle")
    next(b for b in at.button if b.label == "Search").click().run()
    page = text(at)
    assert "meaning #2 · keywords #1 · fused #1 · reranker 0.970" in page
