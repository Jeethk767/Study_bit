"""The seam where retrieval-augmented generation plugs in.

ChatService depends only on the AnswerService protocol. In this phase PlaceholderAnswerService
answers; the retrieval phase adds an implementation that rewrites the question from the history,
runs hybrid search over `documents`, and calls Groq. Neither the API nor ChatService changes.
"""

from dataclasses import dataclass, field
from typing import Protocol

from app.models import Document, DocumentStatus, Message


class AnswerGenerationError(Exception):
    """The answer couldn't be produced (e.g. the LLM provider is down)."""


@dataclass(frozen=True)
class AnswerRequest:
    question: str
    history: list[Message]  # earlier turns, oldest first, excluding `question`
    documents: list[Document]  # the conversation's scope; may be empty


@dataclass(frozen=True)
class AnswerResult:
    content: str
    metadata: dict[str, object] = field(default_factory=dict)


class AnswerService(Protocol):
    def generate(self, request: AnswerRequest) -> AnswerResult: ...


class PlaceholderAnswerService:
    def generate(self, request: AnswerRequest) -> AnswerResult:
        ready = sum(1 for d in request.documents if d.status == DocumentStatus.COMPLETED)
        if request.documents:
            scope = f"This conversation covers {len(request.documents)} document(s), {ready} of them processed."
        else:
            scope = "No documents are attached to this conversation yet."
        return AnswerResult(
            content=(
                "Answer generation isn't connected yet: document search and the Groq model are added "
                f"in the next phase. Your question has been saved. {scope}"
            ),
            metadata={"placeholder": True},
        )
