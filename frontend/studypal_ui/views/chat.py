import streamlit as st

from studypal_ui.api import ApiError, ApiUnavailable, AuthExpired
from studypal_ui.components import md, render_message
from studypal_ui.session import api, call, log_out


def _select(conversation_id: str | None) -> None:
    st.session_state.conversation_id = conversation_id


def _sidebar(conversations: list[dict], current: str | None) -> None:
    with st.sidebar:
        st.button(
            "New conversation",
            icon=":material/add_comment:",
            use_container_width=True,
            type="primary" if current is None else "secondary",
            on_click=_select,
            args=(None,),
        )
        if conversations:
            st.caption("Conversations")
        for conv in conversations:
            selected = conv["id"] == current
            st.button(
                md(conv["title"]),
                key=f"conv-{conv['id']}",
                use_container_width=True,
                type="primary" if selected else "tertiary",
                on_click=_select,
                args=(conv["id"],),
            )


def _scope_picker(documents: list[dict]) -> list[str]:
    ready = [d for d in documents if d["status"] == "completed"]
    if not documents:
        st.info("Upload a PDF in the **Library** first, then ask about it here.", icon=":material/upload_file:")
        return []
    if not ready:
        st.info("Your documents are still being processed. You can ask once they show **Ready** in the Library.")
        return []
    titles = {d["id"]: d["title"] for d in ready}
    chosen = st.multiselect(
        "Ask about",
        options=list(titles),
        format_func=titles.get,
        placeholder="All your documents",
        help="Leave empty to search all your documents. The choice is fixed once the conversation starts.",
    )
    return chosen


def _header(conversation: dict | None, documents: list[dict]) -> None:
    if conversation is None:
        st.title("Ask your documents", anchor=False)
        return
    st.title(md(conversation["title"]), anchor=False)
    titles = {d["id"]: d["title"] for d in documents}
    scope = [titles.get(i, "a deleted document") for i in conversation.get("document_ids", [])]
    left, right = st.columns([5, 1], vertical_alignment="center")
    left.caption("About: " + (", ".join(md(t) for t in scope) if scope else "all your documents"))
    if right.button("Delete", icon=":material/delete:", type="tertiary", key="delete-conversation"):
        if call(lambda: api().delete_conversation(conversation["id"]) or True):
            _select(None)
            st.rerun()


def _ask(question: str, conversation_id: str | None, scope: list[str]) -> None:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Searching your documents and writing an answer…"):
        try:
            result = api().chat(question, conversation_id=conversation_id, document_ids=scope or None)
        except AuthExpired:
            log_out("Your session has expired. Please log in again.")
            st.rerun()
        except ApiUnavailable as exc:
            st.error(f"{exc}. Is the API running?")
            return
        except ApiError as exc:
            # 503: Groq unavailable or not configured. Nothing was saved, so the question can be re-sent.
            st.error(exc.message)
            return
    _select(result["conversation"]["id"])
    st.rerun()


def render() -> None:
    conversations = call(lambda: api().list_conversations(), fallback={"items": []})["items"]
    documents = call(lambda: api().list_documents(), fallback={"items": []})["items"]
    current = st.session_state.get("conversation_id")
    if current and current not in {c["id"] for c in conversations}:
        current = None  # deleted elsewhere
        _select(None)
    _sidebar(conversations, current)

    scope: list[str] = []
    if current is None:
        _header(None, documents)
        scope = _scope_picker(documents)
    else:
        history = call(lambda: api().history(current), fallback=None)
        if history is None:
            return
        _header(history["conversation"], documents)
        for message in history["messages"]:
            render_message(message)

    if question := st.chat_input("Ask a question about your documents"):
        _ask(question, current, scope)
