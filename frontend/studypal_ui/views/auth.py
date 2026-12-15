import streamlit as st

from studypal_ui.api import ApiError, ApiUnavailable
from studypal_ui.session import api, log_in


def _validation_message(exc: ApiError) -> str:
    """Turn the API's field errors into one readable sentence."""
    if exc.code == "validation_error" and isinstance(exc.details, list):
        fields = {d["loc"][-1]: d["msg"] for d in exc.details if d.get("loc")}
        if "password" in fields:
            return "The password must be 8–128 characters."
        if "email" in fields:
            return "Please enter a valid email address."
    return exc.message


def render() -> None:
    st.title("📚 StudyPal", anchor=False)
    st.caption("Upload your study material and ask questions about it. Answers cite the pages they come from.")
    if message := st.session_state.pop("flash", None):
        st.info(message)

    log_in_tab, sign_up_tab = st.tabs(["Log in", "Create account"])

    with log_in_tab, st.form("login"):
        email = st.text_input("Email", autocomplete="email")
        password = st.text_input("Password", type="password", autocomplete="current-password")
        if st.form_submit_button("Log in", type="primary", use_container_width=True):
            if not email or not password:
                st.error("Enter your email and password.")
            else:
                try:
                    log_in(email, password)
                    st.rerun()
                except ApiUnavailable as exc:
                    st.error(f"{exc}. Is the API running?")
                except ApiError as exc:
                    st.error(exc.message)

    with sign_up_tab, st.form("register"):
        full_name = st.text_input("Name (optional)", autocomplete="name")
        new_email = st.text_input("Email", key="register_email", autocomplete="email")
        new_password = st.text_input(
            "Password",
            type="password",
            key="register_password",
            help="At least 8 characters",
            autocomplete="new-password",
        )
        if st.form_submit_button("Create account", type="primary", use_container_width=True):
            try:
                api().register(new_email, new_password, full_name or None)
                log_in(new_email, new_password)
                st.rerun()
            except ApiUnavailable as exc:
                st.error(f"{exc}. Is the API running?")
            except ApiError as exc:
                st.error(_validation_message(exc))
