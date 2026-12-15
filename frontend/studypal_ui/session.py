"""Per-browser-session state: the API client, the logged-in user, and small UI caches."""

from collections.abc import Callable

import streamlit as st

from studypal_ui.api import ApiClient, ApiError, ApiUnavailable, AuthExpired


def api() -> ApiClient:
    """This session's API client. Tests put a fake in st.session_state["api"] before running."""
    if "api" not in st.session_state:
        st.session_state.api = ApiClient()
    return st.session_state.api


def is_logged_in() -> bool:
    return bool(api().token) and "user" in st.session_state


def log_in(email: str, password: str) -> None:
    client = api()
    client.login(email, password)
    st.session_state.user = client.me()


def log_out(message: str | None = None) -> None:
    client = api()
    client.token = None
    for key in list(st.session_state.keys()):
        if key != "api":
            del st.session_state[key]
    if message:
        st.session_state.flash = message


def call[T](fn: Callable[[], T], *, fallback: T | None = None, quiet: bool = False) -> T | None:
    """Run an API call, turning failures into friendly messages.

    An expired login sends the user back to the login page. Other errors are shown (unless
    `quiet`) and `fallback` is returned so the page can keep rendering."""
    try:
        return fn()
    except AuthExpired:
        log_out("Your session has expired. Please log in again.")
        st.rerun()
    except ApiUnavailable as exc:
        if not quiet:
            st.error(f"{exc}. Is the API running?")
    except ApiError as exc:
        if not quiet:
            st.error(exc.message)
    return fallback
