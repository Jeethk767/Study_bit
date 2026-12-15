from fastapi import APIRouter

from app.api.deps import CurrentUser, SearchServiceDep
from app.schemas.common import ErrorResponse
from app.schemas.search import SearchRequest, SearchResponse

router = APIRouter(prefix="/search", tags=["search"], responses={401: {"model": ErrorResponse}})


@router.post(
    "",
    response_model=SearchResponse,
    responses={
        404: {"model": ErrorResponse, "description": "A document_id isn't one of yours"},
        503: {"model": ErrorResponse, "description": "The vector store is unavailable"},
    },
)
def search(payload: SearchRequest, user: CurrentUser, service: SearchServiceDep) -> SearchResponse:
    """Find the passages in your documents that best match a query, with their pages.

    The default strategy combines embedding search and keyword (BM25) search with Reciprocal
    Rank Fusion, then re-orders the top candidates with a cross-encoder. Each result shows its
    position in every stage, so you can see what each step contributed."""
    return service.search(user, payload)
