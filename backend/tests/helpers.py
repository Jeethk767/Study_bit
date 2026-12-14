"""Helpers shared by the tests."""

import io

from fastapi.testclient import TestClient
from pypdf import PdfWriter


def make_pdf(pages: int = 1, password: str | None = None, marker: str = "") -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    if marker:  # makes otherwise-identical PDFs hash differently
        writer.add_metadata({"/Subject": marker})
    if password:
        writer.encrypt(user_password=password, owner_password=password + "-owner")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def register(client: TestClient, email: str, password: str = "correct-horse-battery") -> dict:
    resp = client.post("/api/auth/register", json={"email": email, "password": password})
    assert resp.status_code == 201, resp.text
    return resp.json()


def login(client: TestClient, email: str, password: str = "correct-horse-battery") -> dict[str, str]:
    resp = client.post("/api/auth/login", data={"username": email, "password": password})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def user_headers(client: TestClient, email: str) -> dict[str, str]:
    register(client, email)
    return login(client, email)


def upload(client: TestClient, headers: dict, content: bytes, filename: str = "notes.pdf", **form):
    return client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": (filename, content, "application/pdf")},
        data=form,
    )
