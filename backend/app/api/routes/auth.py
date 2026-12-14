from typing import Annotated

from fastapi import APIRouter, Depends, status
from fastapi.security import OAuth2PasswordRequestForm

from app.api.deps import AuthServiceDep, CurrentUser
from app.schemas.auth import TokenResponse, UserCreate, UserRead
from app.schemas.common import ErrorResponse

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/register",
    response_model=UserRead,
    status_code=status.HTTP_201_CREATED,
    responses={409: {"model": ErrorResponse, "description": "Email already registered"}},
)
def register(payload: UserCreate, auth: AuthServiceDep) -> UserRead:
    return UserRead.model_validate(auth.register(payload))


@router.post(
    "/login",
    response_model=TokenResponse,
    responses={401: {"model": ErrorResponse, "description": "Wrong email or password"}},
)
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], auth: AuthServiceDep) -> TokenResponse:
    """OAuth2 password flow: send `username` (your email) and `password` as form fields."""
    user = auth.authenticate(form.username, form.password)
    return auth.issue_token(user)


@router.get("/me", response_model=UserRead, responses={401: {"model": ErrorResponse}})
def me(user: CurrentUser) -> UserRead:
    return UserRead.model_validate(user)
