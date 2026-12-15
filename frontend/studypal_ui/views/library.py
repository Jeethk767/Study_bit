import streamlit as st

from studypal_ui.api import ApiError, ApiUnavailable
from studypal_ui.components import file_size, md, pages_label, status_badge, when
from studypal_ui.session import api, call

IN_PROGRESS = {"pending", "processing"}


def upload_all(client, files) -> list[tuple[str, str]]:
    """Upload each file; return (kind, message) pairs where kind is a Streamlit alert name."""
    results = []
    for f in files:
        try:
            client.upload(f.name, f.getvalue())
            results.append(("success", f"{f.name}: uploaded, processing now."))
        except ApiError as exc:
            if exc.code == "conflict":
                results.append(("info", f"{f.name}: you've already uploaded this file."))
            else:
                results.append(("error", f"{f.name}: {exc.message}"))
        except ApiUnavailable as exc:
            results.append(("error", f"{f.name}: {exc}"))
    return results


def _upload_files() -> None:
    files = st.session_state.get(f"uploader-{st.session_state.get('uploader_key', 0)}") or []
    if not files:
        return
    st.session_state.upload_results = upload_all(api(), files)
    st.session_state.uploader_key = st.session_state.get("uploader_key", 0) + 1  # clears the uploader


@st.dialog("Delete document?")
def _confirm_delete(document: dict) -> None:
    st.write(f"**{md(document['title'])}** will be removed, with its passages and search index.")
    st.caption("Conversations that used it keep their messages; their citations will show it as deleted.")
    left, right = st.columns(2)
    if left.button("Delete", type="primary", use_container_width=True):
        if call(lambda: api().delete_document(document["id"]) or True):
            st.session_state.pop(f"chunks-{document['id']}", None)
            st.rerun()
    if right.button("Cancel", use_container_width=True):
        st.rerun()


def _passages(document: dict) -> None:
    page = call(lambda: api().chunks(document["id"], limit=20), fallback={"items": [], "total": 0})
    st.caption(f"Showing {len(page['items'])} of {page['total']} passages, in reading order.")
    for chunk in page["items"]:
        st.markdown(f"**Passage {chunk['ordinal'] + 1}** · {pages_label(chunk['page_start'], chunk['page_end'])}")
        st.caption(chunk["text"])


def _document_row(document: dict) -> None:
    with st.container(border=True):
        title_col, status_col, action_col = st.columns([6, 2, 2], vertical_alignment="center")
        with title_col:
            st.markdown(f"**{md(document['title'])}**")
            details = [md(document["original_filename"]), file_size(document["size_bytes"])]
            if document.get("page_count"):
                details.append(f"{document['page_count']} pages")
            if document["status"] == "completed":
                details.append(f"{document.get('chunk_count', 0)} passages")
            details.append(f"uploaded {when(document['created_at'])}")
            st.caption(" · ".join(details))
        with status_col:
            status_badge(document["status"])
        with action_col:
            if st.button("Delete", key=f"delete-{document['id']}", icon=":material/delete:", type="tertiary"):
                _confirm_delete(document)
        if document.get("error_message"):
            (st.error if document["status"] == "failed" else st.caption)(document["error_message"])
        if document["status"] == "completed" and document.get("pages_without_text"):
            st.caption(
                f"{document['pages_without_text']} page(s) had no readable text (scanned images aren't supported)."
            )
        if document["status"] == "completed":
            with st.expander("View passages"):
                _passages(document)


def render() -> None:
    st.title("Library", anchor=False)
    st.caption("Upload PDFs here. Each is split into passages and indexed, then you can ask about it in Chat.")

    key = f"uploader-{st.session_state.get('uploader_key', 0)}"
    st.file_uploader("Add PDFs", type=["pdf"], accept_multiple_files=True, key=key)
    if st.session_state.get(key):
        st.button("Upload", type="primary", on_click=_upload_files, icon=":material/upload:")
    for kind, text in st.session_state.pop("upload_results", []):
        getattr(st, kind)(text)

    first = call(lambda: api().list_documents(), fallback={"items": [], "total": 0})
    busy = any(d["status"] in IN_PROGRESS for d in first["items"])

    # While anything is still processing, refresh the list every few seconds on its own.
    @st.fragment(run_every=3 if busy else None)
    def document_list() -> None:
        page = call(lambda: api().list_documents(), fallback=first, quiet=True)
        if not page["items"]:
            st.info("No documents yet. Upload a PDF to get started.", icon=":material/upload_file:")
            return
        still_busy = any(d["status"] in IN_PROGRESS for d in page["items"])
        if busy and not still_busy:
            st.rerun()  # processing finished: redraw the page without the auto-refresh
        st.subheader(f"Your documents ({page['total']})", anchor=False)
        for document in page["items"]:
            _document_row(document)

    document_list()
