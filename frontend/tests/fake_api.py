"""An in-memory stand-in for the StudyPal API, for testing pages without a backend."""

import uuid

from studypal_ui.api import ApiError, AuthExpired


def _id() -> str:
    return str(uuid.uuid4())


class FakeApi:
    def __init__(self, logged_in: bool = True):
        self.token = "token" if logged_in else None
        self.documents: list[dict] = []
        self.conversations: dict[str, dict] = {}
        self.messages: dict[str, list[dict]] = {}
        self.chat_error: ApiError | None = None
        self.expired = False
        self.calls: list[str] = []
        self.reply = {"status": "answered", "content": "Rubisco fixes carbon dioxide [1].", "cited": True}

    def _check(self) -> None:
        if self.expired:
            raise AuthExpired(401, "not_authenticated", "Could not validate credentials")

    # auth
    def ready(self):
        return {"status": "ok"}

    def login(self, email, password):
        if password != "long-enough-pw":
            raise AuthExpired(401, "not_authenticated", "Incorrect email or password")
        self.token = "token"
        return self.token

    def register(self, email, password, full_name=None):
        if len(password) < 8:
            raise ApiError(
                422,
                "validation_error",
                "Request validation failed",
                [{"loc": ["body", "password"], "msg": "too short"}],
            )
        return {"email": email}

    def me(self):
        self._check()
        return {"id": _id(), "email": "student@example.com", "full_name": "Student"}

    # documents
    def add_document(self, title="Biology notes", status="completed", **extra):
        doc = {
            "id": _id(),
            "title": title,
            "original_filename": f"{title}.pdf",
            "content_type": "application/pdf",
            "size_bytes": 2_500_000,
            "page_count": 12,
            "status": status,
            "error_message": None,
            "created_at": "2026-12-15T10:00:00+00:00",
            "updated_at": "2026-12-15T10:00:00+00:00",
            "processed_at": None,
            "chunk_count": 8 if status == "completed" else 0,
            "pages_without_text": 0,
            "embedding_model": "all-mpnet-base-v2",
            **extra,
        }
        self.documents.append(doc)
        return doc

    def list_documents(self, limit=100, offset=0, status=None):
        self._check()
        items = [d for d in self.documents if status is None or d["status"] == status]
        return {"items": items, "total": len(items), "limit": limit, "offset": offset}

    def upload(self, filename, content, title=None):
        self.calls.append(f"upload:{filename}")
        if any(d["original_filename"] == filename for d in self.documents):
            raise ApiError(409, "conflict", "You have already uploaded this file")
        return self.add_document(title=filename.removesuffix(".pdf"), status="pending", original_filename=filename)

    def delete_document(self, document_id):
        self.calls.append(f"delete:{document_id}")
        self.documents = [d for d in self.documents if d["id"] != document_id]

    def chunks(self, document_id, limit=20, offset=0):
        items = [
            {
                "id": _id(),
                "ordinal": 0,
                "text": "The Calvin cycle fixes carbon dioxide.",
                "page_start": 1,
                "page_end": 2,
                "token_count": 9,
            }
        ]
        return {"items": items, "total": 1, "limit": limit, "offset": offset}

    # conversations and chat
    def list_conversations(self, limit=100):
        self._check()
        items = list(self.conversations.values())
        return {"items": items, "total": len(items), "limit": limit, "offset": 0}

    def delete_conversation(self, conversation_id):
        self.conversations.pop(conversation_id, None)
        self.messages.pop(conversation_id, None)

    def history(self, conversation_id, limit=500):
        msgs = self.messages[conversation_id]
        return {
            "conversation": self.conversations[conversation_id],
            "messages": msgs,
            "total": len(msgs),
            "limit": limit,
            "offset": 0,
        }

    def chat(self, message, conversation_id=None, document_ids=None):
        self.calls.append(f"chat:{message}")
        if self.chat_error:
            raise self.chat_error
        if conversation_id is None:
            conversation_id = _id()
            self.conversations[conversation_id] = {
                "id": conversation_id,
                "title": message[:80],
                "document_ids": document_ids or [],
                "created_at": "2026-12-15T10:00:00+00:00",
                "updated_at": "2026-12-15T10:00:00+00:00",
            }
            self.messages[conversation_id] = []
        user = {"id": _id(), "role": "user", "content": message, "created_at": "", "status": None, "citations": []}
        citations = []
        if self.reply["cited"] and self.documents:
            doc = self.documents[0]
            citations = [
                {
                    "marker": 1,
                    "document_id": doc["id"],
                    "document_title": doc["title"],
                    "page_start": 5,
                    "page_end": 6,
                    "chunk_id": _id(),
                    "text": "Rubisco is the enzyme that captures carbon dioxide.",
                }
            ]
        answer = {
            "id": _id(),
            "role": "assistant",
            "content": self.reply["content"],
            "created_at": "",
            "status": self.reply["status"],
            "citations": citations,
        }
        self.messages[conversation_id] += [user, answer]
        return {"conversation": self.conversations[conversation_id], "user_message": user, "assistant_message": answer}

    def videos(self, message_id):
        return {
            "enabled": True,
            "videos": [
                {
                    "rank": 1,
                    "video_id": "abc",
                    "title": "Calvin cycle explained",
                    "channel": "Bio",
                    "url": "https://www.youtube.com/watch?v=abc",
                }
            ],
        }

    def search(self, query, strategy=None, top_k=5, document_ids=None):
        hit = {
            "chunk_id": _id(),
            "document_id": self.documents[0]["id"],
            "document_title": self.documents[0]["title"],
            "text": "Rubisco is the enzyme that captures carbon dioxide.",
            "page_start": 1,
            "page_end": 1,
            "score": 0.97,
            "dense_rank": 2,
            "bm25_rank": 1,
            "fused_rank": 1,
            "rerank_score": 0.97,
        }
        return {
            "query": query,
            "strategy": strategy or "hybrid_rerank",
            "searched_documents": len(self.documents),
            "results": [hit],
            "timings_ms": {"total": 42.0},
        }
