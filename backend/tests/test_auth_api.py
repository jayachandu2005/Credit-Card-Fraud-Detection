
import pytest

from backend.app import create_app
from backend.app.database.extensions import db
from backend.app.models.user import User


@pytest.fixture()
def app():
    test_app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
        "JWT_SECRET_KEY": "test-only-jwt-secret-key-at-least-32-bytes",
        "SECRET_KEY": "test-only-secret",
    })

    with test_app.app_context():
        db.create_all()

    yield test_app

    with test_app.app_context():
        db.session.remove()
        db.drop_all()


@pytest.fixture()
def client(app):
    return app.test_client()


def register_user(client, email="demo@example.test"):
    return client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "full_name": "Demo User",
            "password": "DemoPassword123!",
        },
    )


def test_register_user_success(client):
    response = register_user(client)

    assert response.status_code == 201

    data = response.get_json()
    assert data["success"] is True
    assert data["user"]["role"] == "user"
    assert data["user"]["email"] == "demo@example.test"
    assert "password_hash" not in data["user"]


def test_register_duplicate_email(client):
    register_user(client)

    response = register_user(client)

    assert response.status_code == 409


def test_public_registration_cannot_create_admin(client):
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "admin@example.test",
            "full_name": "Fake Admin",
            "password": "DemoPassword123!",
            "role": "admin",
        },
    )

    assert response.status_code == 400


def test_register_rejects_short_password(client):
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "short@example.test",
            "full_name": "Short Password",
            "password": "short",
        },
    )

    assert response.status_code == 400


def test_register_rejects_invalid_email(client):
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "invalid-email",
            "full_name": "Invalid Email",
            "password": "DemoPassword123!",
        },
    )

    assert response.status_code == 400


def test_login_success_and_access_profile(client):
    register_user(client)

    login_response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "demo@example.test",
            "password": "DemoPassword123!",
        },
    )

    assert login_response.status_code == 200

    login_data = login_response.get_json()
    assert login_data["success"] is True
    assert login_data["token_type"] == "Bearer"

    token = login_data["access_token"]

    profile_response = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert profile_response.status_code == 200
    assert profile_response.get_json()["user"]["email"] == "demo@example.test"


def test_login_rejects_wrong_password(client):
    register_user(client)

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "demo@example.test",
            "password": "WrongPassword123!",
        },
    )

    assert response.status_code == 401


def test_profile_requires_jwt(client):
    response = client.get("/api/v1/auth/me")

    assert response.status_code == 401


def test_inactive_user_cannot_login(app, client):
    with app.app_context():
        user = User(
            email="inactive@example.test",
            full_name="Inactive User",
            role="user",
            is_active=False,
        )
        user.set_password("DemoPassword123!")
        db.session.add(user)
        db.session.commit()

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "inactive@example.test",
            "password": "DemoPassword123!",
        },
    )

    assert response.status_code == 403

def test_logout_revokes_access_token(client):
    register_user(client)

    login_response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "demo@example.test",
            "password": "DemoPassword123!",
        },
    )

    token = login_response.get_json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    profile_response = client.get(
        "/api/v1/auth/me",
        headers=headers,
    )
    assert profile_response.status_code == 200

    logout_response = client.post(
        "/api/v1/auth/logout",
        headers=headers,
    )
    assert logout_response.status_code == 200

    revoked_profile_response = client.get(
        "/api/v1/auth/me",
        headers=headers,
    )
    assert revoked_profile_response.status_code == 401


def test_logout_requires_authentication(client):
    response = client.post("/api/v1/auth/logout")

    assert response.status_code == 401
