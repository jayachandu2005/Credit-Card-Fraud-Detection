
import pytest

from backend.app import create_app
from backend.app.api.routes import fraud


@pytest.fixture
def app():
    return create_app({"TESTING": True})


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def valid_transaction():
    return {
        "Time": 1000.0,
        **{f"V{i}": 0.1 for i in range(1, 29)},
        "Amount": 100.0,
    }


class FakePredictionService:

    def predict(self, transaction):
        return {
            "prediction": 0,
            "fraud_probability": 0.05,
            "result": "Genuine Transaction",
        }


def test_valid_prediction(client, valid_transaction, monkeypatch):
    monkeypatch.setattr(
        fraud,
        "get_prediction_service",
        lambda: FakePredictionService(),
    )

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
    )

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "success"
    assert data["data"]["prediction"] == 0
    assert data["data"]["fraud_probability"] == 0.05
    assert data["data"]["result"] == "Genuine Transaction"


def test_missing_feature_rejected(client, valid_transaction):
    valid_transaction.pop("Amount")

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
    )

    assert response.status_code == 400
    assert "Amount" in response.get_json()["missing_features"]


def test_extra_feature_rejected(client, valid_transaction):
    valid_transaction["Class"] = 0

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
    )

    assert response.status_code == 400
    assert "Class" in response.get_json()["extra_features"]


def test_non_numeric_feature_rejected(client, valid_transaction):
    valid_transaction["Amount"] = "invalid"

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
    )

    assert response.status_code == 400
    assert "numeric" in response.get_json()["error"]


def test_boolean_feature_rejected(client, valid_transaction):
    valid_transaction["Amount"] = True

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
    )

    assert response.status_code == 400


def test_non_finite_feature_rejected(client, valid_transaction):
    valid_transaction["Amount"] = float("inf")

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
    )

    assert response.status_code == 400
    assert "finite" in response.get_json()["error"]


def test_non_json_request_rejected(client):
    response = client.post(
        "/api/v1/fraud/predict",
        data="not json",
        content_type="text/plain",
    )

    assert response.status_code == 415


def test_json_array_rejected(client):
    response = client.post(
        "/api/v1/fraud/predict",
        json=[1, 2, 3],
    )

    assert response.status_code == 400


def test_empty_json_rejected(client):
    response = client.post(
        "/api/v1/fraud/predict",
        json={},
    )

    assert response.status_code == 400


def test_prediction_service_failure_returns_500(
    client,
    valid_transaction,
    monkeypatch,
):
    def failing_service():
        raise RuntimeError("Internal model error")

    monkeypatch.setattr(
        fraud,
        "get_prediction_service",
        failing_service,
    )

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
    )

    assert response.status_code == 500
    assert response.get_json() == {
        "error": "Fraud prediction could not be completed."
    }


def test_health_endpoint_preserved(client):
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.get_json()["status"] == "healthy"
