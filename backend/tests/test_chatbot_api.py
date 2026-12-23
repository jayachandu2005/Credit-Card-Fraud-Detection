
import pytest

from backend.app import create_app
from backend.app.services.workspace_store import workspace_store
from backend.tests.workspace_helpers import workspace_headers


@pytest.fixture()
def app():
    return create_app({
        "TESTING": True,
        "GEMINI_API_KEY": "",
        "GEMINI_MODEL": "test-model",
    })


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def auth_headers(client):
    return workspace_headers()


def test_chatbot_requires_workspace_key(client):
    response = client.post(
        "/api/v1/chatbot/chat",
        json={"message": "Explain fraud detection."},
    )

    assert response.status_code == 400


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


def test_chatbot_sends_verified_dataset_and_model_context(
    client,
    auth_headers,
    app,
    monkeypatch,
):
    from backend.app.api.routes.chatbot import GeminiService

    workspace = workspace_store.get_or_create(
        auth_headers["X-Workspace-Key"],
    )
    dataset_id = 1
    model_id = 1
    workspace_store.put(workspace, "datasets", dataset_id, {
        "id": dataset_id,
        "analysis": {
            "summary": {
                "row_count": 100,
                "column_count": 3,
                "total_missing_values": 5,
                "quality_score": 92.5,
            },
            "insights": ["Five missing values were found."],
            "recommendations": ["Review and impute missing values."],
        },
    })
    workspace_store.put(workspace, "models", model_id, {
        "id": model_id,
        "model_name": "Verified Regressor",
        "algorithm": "Random Forest Regressor",
        "task_type": "regression",
        "target_column": "price",
        "metrics": {"test_metrics": {"mae": 12.5, "r2_score": 0.91}},
    })

    def fake_generate_response(self, message, context=None):
        assert "Verified dataset analysis" in context
        assert "Five missing values were found." in context
        assert "Review and impute missing values." in context
        assert "Verified AutoML model" in context
        assert "0.91" in context
        return "Verified findings and recommendations were used."

    monkeypatch.setattr(
        GeminiService,
        "generate_response",
        fake_generate_response,
    )

    response = client.post(
        "/api/v1/chatbot/chat",
        json={
            "message": "Explain this dataset and model.",
            "dataset_id": dataset_id,
            "model_id": model_id,
        },
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.get_json()["data"]["answer"] == (
        "Verified findings and recommendations were used."
    )
