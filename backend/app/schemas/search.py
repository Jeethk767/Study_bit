import uuid
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

from app.schemas.conversation import DocumentIds
from app.services.retrieval.retriever import Strategy

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class SearchRequest(BaseModel):
    query: Query
    document_ids: DocumentIds | None = Field(
        None, description="Documents to search. Omit to search all your processed documents."
    )
    top_k: int = Field(5, ge=1, le=20, description="How many passages to return")
    strategy: Strategy | None = Field(
        None, description="Override the server's default strategy (useful for comparing them)"
    )


class SearchHit(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    text: str
    page_start: int
    page_end: int
    score: float = Field(description="Higher is better; its scale depends on the strategy")
    dense_rank: int | None = Field(None, description="Position in the embedding search, if found there")
    bm25_rank: int | None = Field(None, description="Position in the keyword search, if found there")
    fused_rank: int | None = Field(None, description="Position after Reciprocal Rank Fusion")
    rerank_score: float | None = Field(None, description="Cross-encoder relevance, 0 to 1")


class SearchResponse(BaseModel):
    query: str
    strategy: Strategy
    searched_documents: int
    results: list[SearchHit]
    timings_ms: dict[str, float]
