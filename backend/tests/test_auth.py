from datetime import UTC, datetime, timedelta

import jwt

from tests.helpers import login, register


def test_register_returns_user_without_password(client):
    body = register(client, "Student@Example.com")
    assert body["email"] == "student@example.com"  # normalised
    assert body["is_active"] is True
    assert "password" not in body and "hashed_password" not in body


def test_password_is_stored_as_argon2_hash(client, session_factory):
    register(client, "hash@example.com", password="plaintext-password")
    from sqlalchemy import select

    from app.models import User

    with session_factory() as s:
        stored = s.scalar(select(User.hashed_password).where(User.email == "hash@example.com"))
    assert stored.startswith("$argon2id$")
    assert "plaintext-password" not in stored


def test_duplicate_email_is_rejected_case_insensitively(client):
    register(client, "dup@example.com")
    resp = client.post("/api/auth/register", json={"email": "DUP@example.com", "password": "another-password"})
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "conflict"


def test_register_validation(client):
    short = client.post("/api/auth/register", json={"email": "a@example.com", "password": "Zq7x!k"})
    assert short.status_code == 422
    assert short.json()["error"]["code"] == "validation_error"
    assert "Zq7x!k" not in short.text  # submitted values are never echoed back

    bad_email = client.post("/api/auth/register", json={"email": "not-an-email", "password": "long-enough-pw"})
    assert bad_email.status_code == 422


def test_login_and_me(client):
    register(client, "me@example.com")
    headers = login(client, "ME@example.com")
    resp = client.get("/api/auth/me", headers=headers)
    assert resp.status_code == 200
    assert resp.json()["email"] == "me@example.com"


def test_login_token_shape(client):
    register(client, "tok@example.com")
    resp = client.post("/api/auth/login", data={"username": "tok@example.com", "password": "correct-horse-battery"})
    body = resp.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 60 * 60


def test_login_wrong_password_and_unknown_user_look_the_same(client):
    register(client, "wrong@example.com")
    wrong_pw = client.post("/api/auth/login", data={"username": "wrong@example.com", "password": "nope-nope-nope"})
    unknown = client.post("/api/auth/login", data={"username": "ghost@example.com", "password": "nope-nope-nope"})
    assert wrong_pw.status_code == unknown.status_code == 401
    assert wrong_pw.json() == unknown.json()
    assert wrong_pw.headers["www-authenticate"] == "Bearer"


def test_protected_endpoints_require_a_token(client):
    for method, path in [
        ("get", "/api/auth/me"),
        ("get", "/api/documents"),
        ("get", "/api/conversations"),
        ("post", "/api/chat"),
    ]:
        resp = getattr(client, method)(path)
        assert resp.status_code == 401, path
        assert resp.json()["error"]["code"] == "not_authenticated"


def test_invalid_expired_and_forged_tokens_are_rejected(client, settings):
    user = register(client, "exp@example.com")
    secret = settings.jwt_secret_key.get_secret_value()
    past = datetime.now(UTC) - timedelta(hours=2)
    expired = jwt.encode({"sub": user["id"], "type": "access", "iat": past, "exp": past + timedelta(minutes=5)}, secret)
    forged = jwt.encode(
        {"sub": user["id"], "type": "access", "iat": datetime.now(UTC), "exp": datetime.now(UTC) + timedelta(hours=1)},
        "a-different-secret-that-is-long-enough-to-pass",
    )
    for token in ["garbage", expired, forged]:
        resp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 401


def test_token_for_deleted_user_is_rejected(client, session_factory):
    register(client, "gone@example.com")
    headers = login(client, "gone@example.com")
    from sqlalchemy import delete

    from app.models import User

    with session_factory() as s:
        s.execute(delete(User).where(User.email == "gone@example.com"))
        s.commit()
    assert client.get("/api/auth/me", headers=headers).status_code == 401
