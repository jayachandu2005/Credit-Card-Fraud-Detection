
import pytest

from backend.app import create_app
from backend.app.database.extensions import db


@pytest.fixture()
def app():
    test_app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
        "JWT_SECRET_KEY": "test-only-jwt-secret-key-at-least-32-bytes",
        "SECRET_KEY": "test-only-secret",
        "GEMINI_API_KEY": "",
        "GEMINI_MODEL": "test-model",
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


@pytest.fixture()
def auth_headers(client):
    register_response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "chatbot@example.test",
            "full_name": "Chatbot Demo User",
            "password": "DemoPassword123!",
        },
    )
    assert register_response.status_code == 201

    login_response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "chatbot@example.test",
            "password": "DemoPassword123!",
        },
    )
    assert login_response.status_code == 200

    token = login_response.get_json()["access_token"]

    return {"Authorization": f"Bearer {token}"}


def test_chatbot_requires_authentication(client):
    response = client.post(
        "/api/v1/chatbot/chat",
        json={"message": "Explain fraud detection."},
    )

    assert response.status_code == 401


def test_chatbot_rejects_invalid_json(client, auth_headers):
    response = client.post(
        "/api/v1/chatbot/chat",
        data="invalid-json",
        content_type="application/json",
        headers=auth_headers,
    )

    assert response.status_code == 400


@pytest.mark.parametrize(
    "message",
    [
        "",
        "   ",
        None,
        123,
        [],
    ],
)
def test_chatbot_rejects_invalid_messages(
    client,
    auth_headers,
    message,
):
    response = client.post(
        "/api/v1/chatbot/chat",
        json={"message": message},
        headers=auth_headers,
    )

    assert response.status_code == 400


def test_chatbot_rejects_extra_fields(client, auth_headers):
    response = client.post(
        "/api/v1/chatbot/chat",
        json={
            "message": "Explain fraud detection.",
            "context": "Fake platform data",
        },
        headers=auth_headers,
    )

    assert response.status_code == 400


def test_chatbot_rejects_message_over_4000_characters(
    client,
    auth_headers,
):
    response = client.post(
        "/api/v1/chatbot/chat",
        json={"message": "A" * 4001},
        headers=auth_headers,
    )

    assert response.status_code == 400


def test_chatbot_returns_503_when_api_key_is_missing(
    client,
    auth_headers,
):
    response = client.post(
        "/api/v1/chatbot/chat",
        json={"message": "Explain credit card fraud."},
        headers=auth_headers,
    )

    assert response.status_code == 503

    data = response.get_json()
    assert data["success"] is False
    assert "GEMINI_API_KEY" in data["message"]


def test_chatbot_returns_mocked_successful_response(
    client,
    auth_headers,
    monkeypatch,
):
    from backend.app.api.routes.chatbot import GeminiService

    def fake_generate_response(self, message, context=None):
        assert message == "Explain fraud detection."
        return "Fraud detection identifies suspicious transactions."

    monkeypatch.setattr(
        GeminiService,
        "generate_response",
        fake_generate_response,
    )

    response = client.post(
        "/api/v1/chatbot/chat",
        json={"message": "Explain fraud detection."},
        headers=auth_headers,
    )

    assert response.status_code == 200

    data = response.get_json()
    assert data["success"] is True
    assert data["data"]["question"] == "Explain fraud detection."
    assert data["data"]["answer"] == (
        "Fraud detection identifies suspicious transactions."
    )


def test_chatbot_handles_gemini_service_failure(
    client,
    auth_headers,
    monkeypatch,
):
    from backend.app.api.routes.chatbot import (
        GeminiService,
        GeminiServiceError,
    )

    def fake_generate_response(self, message, context=None):
        raise GeminiServiceError("Simulated Gemini failure.")

    monkeypatch.setattr(
        GeminiService,
        "generate_response",
        fake_generate_response,
    )

    response = client.post(
        "/api/v1/chatbot/chat",
        json={"message": "Explain fraud detection."},
        headers=auth_headers,
    )

    assert response.status_code == 503
    assert response.get_json()["success"] is False
    assert response.get_json()["message"] == (
        "Simulated Gemini failure."
    )


def test_chatbot_handles_unexpected_service_error(
    client,
    auth_headers,
    monkeypatch,
):
    from backend.app.api.routes.chatbot import GeminiService

    def fake_generate_response(self, message, context=None):
        raise RuntimeError("Simulated internal failure.")

    monkeypatch.setattr(
        GeminiService,
        "generate_response",
        fake_generate_response,
    )

    response = client.post(
        "/api/v1/chatbot/chat",
        json={"message": "Explain fraud detection."},
        headers=auth_headers,
    )

    assert response.status_code == 500
    assert response.get_json()["success"] is False
