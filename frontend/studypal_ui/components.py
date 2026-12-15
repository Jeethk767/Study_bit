"""Small display helpers shared by the pages."""

import re
from datetime import datetime

import streamlit as st

from studypal_ui.session import api, call

STATUS = {
    "pending": ("Queued", "gray"),
    "processing": ("Processing", "blue"),
    "completed": ("Ready", "green"),
    "failed": ("Failed", "red"),
}


def md(text: str) -> str:
    """Escape user-supplied text (titles, file names) for Streamlit markdown, so "12. Ecosystem"
    isn't read as a numbered list and "*", "_", "#" or "[" don't turn into formatting."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~])", r"\\\1", text)


def status_badge(status: str) -> None:
    label, color = STATUS.get(status, (status, "gray"))
    st.badge(label, color=color)


def pages_label(start: int, end: int) -> str:
    return f"p. {start}" if start == end else f"pp. {start}–{end}"


def file_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB"):
        if size < 1024 or unit == "MB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} MB"


def when(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%d %b %Y, %H:%M")
    except (TypeError, ValueError):
        return iso


def render_sources(citations: list[dict]) -> None:
    """The passages an answer cites, numbered as in its text."""
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})"):
        for c in citations:
            st.markdown(
                f"**\\[{c['marker']}\\] {md(c['document_title'])}**, {pages_label(c['page_start'], c['page_end'])}"
            )
            if c.get("text"):
                st.caption(c["text"])
            else:
                st.caption("_This document has since been deleted._")


def render_videos(message_id: str) -> None:
    """Related YouTube videos, fetched on request and remembered for the session."""
    cache = st.session_state.setdefault("videos", {})
    if message_id not in cache:
        if not st.button(
            "Related videos", key=f"videos-{message_id}", type="tertiary", icon=":material/smart_display:"
        ):
            return
        cache[message_id] = call(lambda: api().videos(message_id), fallback={"enabled": True, "videos": []})
    result = cache[message_id]
    if not result["enabled"]:
        st.caption("Video suggestions are switched off on this server.")
    elif not result["videos"]:
        st.caption("No related videos found.")
    else:
        for v in result["videos"]:
            st.markdown(f"- [{md(v['title'])}]({v['url']})" + (f" · {md(v['channel'])}" if v.get("channel") else ""))


def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and message.get("status") == "insufficient_context":
            st.info(message["content"], icon=":material/search_off:")
            return
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("citations", []))
            render_videos(message["id"])
