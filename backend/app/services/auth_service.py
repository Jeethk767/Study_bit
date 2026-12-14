import uuid

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AuthenticationError, ConflictError
from app.core.security import (
    InvalidTokenError,
    burn_password_check,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.models import User
from app.repositories import UserRepository
from app.schemas.auth import TokenResponse, UserCreate


class AuthService:
    def __init__(self, session: Session, settings: Settings):
        self.session = session
        self.settings = settings
        self.users = UserRepository(session)

    def register(self, data: UserCreate) -> User:
        if self.users.get_by_email(data.email):
            raise ConflictError("An account with this email already exists")
        user = User(email=data.email, hashed_password=hash_password(data.password), full_name=data.full_name)
        try:
            self.users.add(user)
            self.session.commit()
        except IntegrityError as exc:  # a concurrent registration won the race
            self.session.rollback()
            raise ConflictError("An account with this email already exists") from exc
        return user

    def authenticate(self, email: str, password: str) -> User:
        user = self.users.get_by_email(email.strip())
        if user is None:
            burn_password_check(password)
            raise AuthenticationError("Incorrect email or password")
        valid, upgraded_hash = verify_password(password, user.hashed_password)
        if not valid:
            raise AuthenticationError("Incorrect email or password")
        if not user.is_active:
            raise AuthenticationError("This account is disabled")
        if upgraded_hash:
            user.hashed_password = upgraded_hash
            self.session.commit()
        return user

    def issue_token(self, user: User) -> TokenResponse:
        token = create_access_token(user.id, self.settings)
        return TokenResponse(access_token=token.token, expires_in=token.expires_in)

    def user_from_token(self, token: str) -> User:
        try:
            user_id: uuid.UUID = decode_access_token(token, self.settings)
        except InvalidTokenError as exc:
            raise AuthenticationError() from exc
        user = self.users.get(user_id)
        if user is None or not user.is_active:
            raise AuthenticationError()
        return user
