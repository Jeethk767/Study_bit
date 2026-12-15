"""HTTP client for the StudyPal API. The only module that knows URLs and JSON shapes.

Streamlit calls the API from its own server process, not the browser, so the API needs no
CORS and can stay on a private network.
"""

import os
from typing import Any

import httpx

DEFAULT_API_URL = "http://localhost:8000"

# Answers search, rerank and call the LLM; the first request also loads the models.
CHAT_TIMEOUT = 180.0
UPLOAD_TIMEOUT = 300.0
DEFAULT_TIMEOUT = 30.0


class ApiError(Exception):
    """The API answered with an error. `code` and `message` come from its error envelope."""

    def __init__(self, status: int, code: str, message: str, details: Any = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details


class AuthExpired(ApiError):
    """401: the token is missing, expired or invalid; the user must log in again."""


class ApiUnavailable(Exception):
    """The API couldn't be reached at all (not running, wrong URL, network down)."""


def api_url() -> str:
    return os.environ.get("API_BASE_URL", DEFAULT_API_URL).rstrip("/")


class ApiClient:
    def __init__(self, base_url: str | None = None, token: str | None = None, client: httpx.Client | None = None):
        # `client` lets tests pass FastAPI's TestClient (an httpx.Client) to run against the real app.
        self.base_url = (base_url or api_url()).rstrip("/")
        self.token = token
        self._client = client or httpx.Client(base_url=self.base_url, timeout=DEFAULT_TIMEOUT)

    # --- plumbing ---------------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _request(self, method: str, path: str, *, timeout: float | None = None, **kwargs) -> Any:
        try:
            response = self._client.request(
                method, f"/api{path}", headers=self._headers(), timeout=timeout or DEFAULT_TIMEOUT, **kwargs
            )
        except httpx.TimeoutException as exc:
            raise ApiUnavailable("The StudyPal API took too long to respond") from exc
        except httpx.TransportError as exc:
            raise ApiUnavailable(f"Can't reach the StudyPal API at {self.base_url}") from exc

        if response.status_code == 204:
            return None
        if response.is_success:
            return response.json()
        try:
            error = response.json().get("error", {})
        except ValueError:
            error = {}
        cls = AuthExpired if response.status_code == 401 else ApiError
        raise cls(
            response.status_code,
            error.get("code", "http_error"),
            error.get("message") or f"Request failed ({response.status_code})",
            error.get("details"),
        )

    # --- health and auth ------------------------------------------------------------------------

    def ready(self) -> dict:
        return self._request("GET", "/health/ready")

    def register(self, email: str, password: str, full_name: str | None = None) -> dict:
        body = {"email": email, "password": password}
        if full_name:
            body["full_name"] = full_name
        return self._request("POST", "/auth/register", json=body)

    def login(self, email: str, password: str) -> str:
        token = self._request("POST", "/auth/login", data={"username": email, "password": password})["access_token"]
        self.token = token
        return token

    def me(self) -> dict:
        return self._request("GET", "/auth/me")

    # --- documents --------------------------------------------------------------------------------

    def list_documents(self, limit: int = 100, offset: int = 0, status: str | None = None) -> dict:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if status:
            params["status"] = status
        return self._request("GET", "/documents", params=params)

    def upload(self, filename: str, content: bytes, title: str | None = None) -> dict:
        data = {"title": title} if title else None
        files = {"file": (filename, content, "application/pdf")}
        return self._request("POST", "/documents/upload", files=files, data=data, timeout=UPLOAD_TIMEOUT)

    def delete_document(self, document_id: str) -> None:
        self._request("DELETE", f"/documents/{document_id}")

    def chunks(self, document_id: str, limit: int = 20, offset: int = 0) -> dict:
        return self._request("GET", f"/documents/{document_id}/chunks", params={"limit": limit, "offset": offset})

    # --- conversations and chat ---------------------------------------------------------------------

    def list_conversations(self, limit: int = 100) -> dict:
        return self._request("GET", "/conversations", params={"limit": limit})

    def delete_conversation(self, conversation_id: str) -> None:
        self._request("DELETE", f"/conversations/{conversation_id}")

    def history(self, conversation_id: str, limit: int = 500) -> dict:
        return self._request("GET", f"/chat/history/{conversation_id}", params={"limit": limit})

    def chat(self, message: str, conversation_id: str | None = None, document_ids: list[str] | None = None) -> dict:
        body: dict[str, Any] = {"message": message}
        if conversation_id:
            body["conversation_id"] = conversation_id
        elif document_ids:
            body["document_ids"] = document_ids
        return self._request("POST", "/chat", json=body, timeout=CHAT_TIMEOUT)

    def videos(self, message_id: str) -> dict:
        return self._request("GET", f"/chat/messages/{message_id}/videos")

    # --- search ----------------------------------------------------------------------------------------

    def search(
        self, query: str, strategy: str | None = None, top_k: int = 5, document_ids: list[str] | None = None
    ) -> dict:
        body: dict[str, Any] = {"query": query, "top_k": top_k}
        if strategy:
            body["strategy"] = strategy
        if document_ids:
            body["document_ids"] = document_ids
        return self._request("POST", "/search", json=body, timeout=CHAT_TIMEOUT)
