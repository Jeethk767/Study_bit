"""StudyPal frontend.

API_BASE_URL=http://localhost:8000 streamlit run frontend/app.py
"""

import streamlit as st

from studypal_ui.api import ApiUnavailable
from studypal_ui.session import api, is_logged_in, log_out

st.set_page_config(page_title="StudyPal", page_icon="📚", layout="centered")


def api_reachable() -> bool:
    try:
        api().ready()
        return True
    except ApiUnavailable as exc:
        st.title("📚 StudyPal")
        st.error(f"{exc}. Start it with `uvicorn app.main:create_app --factory --port 8000` in `backend/`.")
        st.button("Try again", on_click=lambda: None)
        return False
    except Exception:
        return True  # reachable but not fully ready: pages show specific errors


if not api_reachable():
    st.stop()

if not is_logged_in():
    st.navigation(
        [st.Page("app_pages/auth.py", title="Log in", icon=":material/login:", url_path="login")], position="hidden"
    ).run()
    st.stop()

with st.sidebar:
    user = st.session_state.user
    st.caption(f"Signed in as **{user.get('full_name') or user['email']}**")
    if st.button("Log out", icon=":material/logout:", type="tertiary"):
        log_out()
        st.rerun()

st.navigation(
    [
        st.Page("app_pages/chat.py", title="Chat", icon=":material/forum:", url_path="chat", default=True),
        st.Page("app_pages/library.py", title="Library", icon=":material/library_books:", url_path="library"),
        st.Page("app_pages/search.py", title="Search", icon=":material/search:", url_path="search"),
    ]
).run()
