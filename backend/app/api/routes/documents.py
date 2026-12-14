import uuid
from typing import Annotated

from fastapi import APIRouter, File, Form, Query, Response, UploadFile, status

from app.api.deps import CurrentUser, DocumentServiceDep
from app.models import DocumentStatus
from app.schemas.common import ErrorResponse, Page
from app.schemas.document import DocumentRead

router = APIRouter(prefix="/documents", tags=["documents"], responses={401: {"model": ErrorResponse}})


@router.post(
    "/upload",
    response_model=DocumentRead,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        409: {"model": ErrorResponse, "description": "Same file already uploaded"},
        413: {"model": ErrorResponse, "description": "File too large"},
        415: {"model": ErrorResponse, "description": "Not a PDF"},
        422: {"model": ErrorResponse, "description": "Damaged, empty or password-protected PDF"},
    },
)
def upload_document(
    response: Response,
    user: CurrentUser,
    service: DocumentServiceDep,
    file: Annotated[UploadFile, File(description="A PDF file")],
    title: Annotated[str | None, Form(max_length=255)] = None,
) -> DocumentRead:
    """Store the PDF and queue it for processing. Poll GET /api/documents/{id} until status is
    `completed` or `failed`."""
    document = service.upload(user, file, title)
    response.headers["Location"] = f"/api/documents/{document.id}"
    return DocumentRead.model_validate(document)


@router.get("", response_model=Page[DocumentRead])
def list_documents(
    user: CurrentUser,
    service: DocumentServiceDep,
    status_filter: Annotated[DocumentStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[DocumentRead]:
    items, total = service.list_documents(user, status=status_filter, limit=limit, offset=offset)
    return Page(items=[DocumentRead.model_validate(d) for d in items], total=total, limit=limit, offset=offset)


@router.get("/{document_id}", response_model=DocumentRead, responses={404: {"model": ErrorResponse}})
def get_document(document_id: uuid.UUID, user: CurrentUser, service: DocumentServiceDep) -> DocumentRead:
    return DocumentRead.model_validate(service.get(user, document_id))


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def delete_document(document_id: uuid.UUID, user: CurrentUser, service: DocumentServiceDep) -> Response:
    """Delete the document, its file, its chunks and its vectors. Conversations that referenced it
    keep their messages but no longer include it."""
    service.delete(user, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
