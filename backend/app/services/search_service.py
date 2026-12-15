import dataclasses

from sqlalchemy.orm import Session

from app.models import DocumentStatus, User
from app.repositories import DocumentRepository
from app.schemas.search import SearchHit, SearchRequest, SearchResponse
from app.services.conversation_service import ConversationService
from app.services.retrieval.retriever import Retriever, Strategy


class SearchService:
    def __init__(self, session: Session, retriever: Retriever, default_strategy: Strategy):
        self.session = session
        self.retriever = retriever
        self.default_strategy = default_strategy
        self.documents = DocumentRepository(session)

    def search(self, owner: User, request: SearchRequest) -> SearchResponse:
        if request.document_ids is not None:
            # 404 if any listed document isn't the caller's; unprocessed ones are then skipped.
            documents = ConversationService(self.session).resolve_documents(owner, request.document_ids)
            documents = [d for d in documents if d.status == DocumentStatus.COMPLETED]
        else:
            documents = self.documents.list_completed_for_owner(owner.id)

        result = self.retriever.retrieve(
            owner_id=owner.id,
            documents=documents,
            query=request.query,
            top_k=request.top_k,
            strategy=request.strategy or self.default_strategy,
        )
        return SearchResponse(
            query=result.query,
            strategy=result.strategy,
            searched_documents=len(documents),
            results=[SearchHit(**dataclasses.asdict(c)) for c in result.chunks],
            timings_ms=result.timings_ms,
        )
