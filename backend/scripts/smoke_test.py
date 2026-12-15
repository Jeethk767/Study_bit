"""End-to-end smoke test against a running API and worker.

    python scripts/smoke_test.py --base-url http://localhost:8000 --pdf "../data/class_12/biology/6. Evolution.pdf"

Creates two throwaway users, exercises every endpoint, and exits non-zero on the first failure.
"""

import argparse
import sys
import time
import uuid
from pathlib import Path

import httpx

PASSWORD = "smoke-test-password"


class Smoke:
    def __init__(self, base_url: str):
        self.http = httpx.Client(base_url=base_url, timeout=30)
        self.passed = 0

    def check(self, label: str, condition: bool, detail: object = "") -> None:
        if not condition:
            print(f"FAIL  {label}  {detail}")
            sys.exit(1)
        self.passed += 1
        print(f"ok    {label}")

    def expect(self, label: str, resp: httpx.Response, status: int) -> httpx.Response:
        self.check(f"{label} → {status}", resp.status_code == status, f"got {resp.status_code}: {resp.text[:300]}")
        return resp

    def new_user(self, name: str) -> dict[str, str]:
        email = f"{name}-{uuid.uuid4().hex[:8]}@example.com"
        self.expect(
            f"register {name}", self.http.post("/api/auth/register", json={"email": email, "password": PASSWORD}), 201
        )
        token = self.expect(
            f"login {name}", self.http.post("/api/auth/login", data={"username": email, "password": PASSWORD}), 200
        ).json()["access_token"]
        return {"Authorization": f"Bearer {token}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--query", help="Also search the uploaded document for this question")
    args = parser.parse_args()
    s = Smoke(args.base_url)
    pdf = args.pdf.read_bytes()

    s.expect("GET /api/health", s.http.get("/api/health"), 200)
    ready = s.expect("GET /api/health/ready", s.http.get("/api/health/ready"), 200).json()
    s.check("all dependencies ready", ready["status"] == "ok", ready)

    alice = s.new_user("alice")
    bob = s.new_user("bob")
    s.expect("GET /api/auth/me without token", s.http.get("/api/auth/me"), 401)
    me = s.expect("GET /api/auth/me", s.http.get("/api/auth/me", headers=alice), 200).json()
    s.check("me returns the logged-in user", me["email"].startswith("alice-"))

    # Documents
    s.expect(
        "upload a non-PDF",
        s.http.post("/api/documents/upload", headers=alice, files={"file": ("x.pdf", b"hello", "application/pdf")}),
        415,
    )
    up = s.expect(
        "POST /api/documents/upload",
        s.http.post("/api/documents/upload", headers=alice, files={"file": (args.pdf.name, pdf, "application/pdf")}),
        202,
    ).json()
    doc_id = up["id"]
    s.check("new document is pending", up["status"] == "pending", up)
    s.expect(
        "duplicate upload",
        s.http.post("/api/documents/upload", headers=alice, files={"file": (args.pdf.name, pdf, "application/pdf")}),
        409,
    )

    deadline = time.time() + 300  # the first run downloads the embedding model
    status = up["status"]
    while status not in ("completed", "failed") and time.time() < deadline:
        time.sleep(0.5)
        status = s.http.get(f"/api/documents/{doc_id}", headers=alice).json()["status"]
    s.check("worker processed the document", status == "completed", status)

    doc = s.http.get(f"/api/documents/{doc_id}", headers=alice).json()
    s.check("document was split into chunks", doc["chunk_count"] > 0, doc)
    chunks = s.expect(
        "GET /api/documents/{id}/chunks", s.http.get(f"/api/documents/{doc_id}/chunks", headers=alice), 200
    ).json()
    s.check("chunks have page numbers", all(c["page_start"] >= 1 for c in chunks["items"]), chunks["items"][:1])
    first = chunks["items"][0]
    print(
        f"      → {doc['chunk_count']} chunks; chunk 0 (p.{first['page_start']}-{first['page_end']}): {first['text'][:80]}…"
    )
    s.expect("bob reads alice's chunks", s.http.get(f"/api/documents/{doc_id}/chunks", headers=bob), 404)

    if args.query:
        found = s.expect(
            "POST /api/search",
            s.http.post("/api/search", headers=alice, json={"query": args.query, "document_ids": [doc_id]}),
            200,
        ).json()
        s.check("search found passages", len(found["results"]) > 0, found)
        hit = found["results"][0]
        print(f"      → [{found['strategy']}] p.{hit['page_start']}-{hit['page_end']}: {hit['text'][:90]}…")
        s.check(
            "bob's search can't see alice's document",
            s.http.post("/api/search", headers=bob, json={"query": args.query}).json()["results"] == [],
        )

    listing = s.expect("GET /api/documents", s.http.get("/api/documents", headers=alice), 200).json()
    s.check("listing contains the document", [d["id"] for d in listing["items"]] == [doc_id], listing)
    doc = s.expect("GET /api/documents/{id}", s.http.get(f"/api/documents/{doc_id}", headers=alice), 200).json()
    print(f"      → {doc['title']!r}: {doc['page_count']} pages, {doc['size_bytes']:,} bytes")
    s.expect("bob reads alice's document", s.http.get(f"/api/documents/{doc_id}", headers=bob), 404)

    # Conversations and chat
    conv = s.expect(
        "POST /api/conversations",
        s.http.post("/api/conversations", headers=alice, json={"title": "Smoke", "document_ids": [doc_id]}),
        201,
    ).json()
    s.expect("GET /api/conversations", s.http.get("/api/conversations", headers=alice), 200)
    turn = s.expect(
        "POST /api/chat (existing conversation)",
        s.http.post(
            "/api/chat", headers=alice, json={"message": "What is adaptive radiation?", "conversation_id": conv["id"]}
        ),
        200,
    ).json()
    reply = turn["assistant_message"]
    s.check("answer has a status", reply["status"] in ("answered", "insufficient_context"), reply)
    cites = ", ".join(f"[{c['marker']}] p.{c['page_start']}-{c['page_end']}" for c in reply["citations"])
    print(f"      → {reply['status']}: {reply['content'][:110]}… {cites}")
    new_turn = s.expect(
        "POST /api/chat (new conversation)",
        s.http.post("/api/chat", headers=alice, json={"message": "Explain Hardy-Weinberg", "document_ids": [doc_id]}),
        200,
    ).json()
    history = s.expect(
        "GET /api/chat/history/{id}", s.http.get(f"/api/chat/history/{conv['id']}", headers=alice), 200
    ).json()
    s.check("history has question then answer", [m["role"] for m in history["messages"]] == ["user", "assistant"])
    s.expect("bob reads alice's history", s.http.get(f"/api/chat/history/{conv['id']}", headers=bob), 404)
    s.expect(
        "bob posts into alice's conversation",
        s.http.post("/api/chat", headers=bob, json={"message": "hi", "conversation_id": conv["id"]}),
        404,
    )

    # Deletion
    s.expect("bob deletes alice's conversation", s.http.delete(f"/api/conversations/{conv['id']}", headers=bob), 404)
    s.expect("DELETE /api/conversations/{id}", s.http.delete(f"/api/conversations/{conv['id']}", headers=alice), 204)
    s.expect(
        "DELETE second conversation",
        s.http.delete(f"/api/conversations/{new_turn['conversation']['id']}", headers=alice),
        204,
    )
    s.expect("bob deletes alice's document", s.http.delete(f"/api/documents/{doc_id}", headers=bob), 404)
    s.expect("DELETE /api/documents/{id}", s.http.delete(f"/api/documents/{doc_id}", headers=alice), 204)
    s.expect("deleted document is gone", s.http.get(f"/api/documents/{doc_id}", headers=alice), 404)

    print(f"\nAll {s.passed} checks passed.")


if __name__ == "__main__":
    main()
