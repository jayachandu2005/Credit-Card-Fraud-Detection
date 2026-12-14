
import pytest

from backend.app import create_app
from backend.app.api.routes import fraud
from backend.app.database.extensions import db
from backend.app.models.prediction import Prediction
from backend.app.models.user import User


@pytest.fixture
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


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def auth_headers(client):
    client.post(
        "/api/v1/auth/register",
        json={
            "email": "fraud@example.test",
            "full_name": "Fraud Test User",
            "password": "DemoPassword123!",
        },
    )

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": "fraud@example.test",
            "password": "DemoPassword123!",
        },
    )

    assert response.status_code == 200

    token = response.get_json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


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


def prediction_count(app):
    with app.app_context():
        return db.session.query(Prediction).count()


def test_prediction_requires_authentication(client, valid_transaction):
    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
    )

    assert response.status_code == 401


def test_valid_prediction_and_history_saved(
    app,
    client,
    auth_headers,
    valid_transaction,
    monkeypatch,
):
    monkeypatch.setattr(
        fraud,
        "get_prediction_service",
        lambda: FakePredictionService(),
    )

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
        headers=auth_headers,
    )

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "success"
    assert data["data"]["prediction"] == 0
    assert data["data"]["fraud_probability"] == 0.05
    assert data["data"]["result"] == "Genuine Transaction"
    assert data["history_id"] is not None

    with app.app_context():
        record = db.session.get(Prediction, data["history_id"])

        assert record is not None
        assert record.prediction_type == "supervised"
        assert record.model_name == "FraudShield Supervised Model"
        assert record.predicted_class == 0
        assert record.fraud_probability == 0.05
        assert record.input_metadata == valid_transaction
        assert record.result_metadata["result"] == "Genuine Transaction"


def test_missing_feature_rejected(
    client, auth_headers, valid_transaction
):
    valid_transaction.pop("Amount")

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
        headers=auth_headers,
    )

    assert response.status_code == 400
    assert "Amount" in response.get_json()["missing_features"]


def test_extra_feature_rejected(
    client, auth_headers, valid_transaction
):
    valid_transaction["Class"] = 0

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
        headers=auth_headers,
    )

    assert response.status_code == 400
    assert "Class" in response.get_json()["extra_features"]


def test_non_numeric_feature_rejected(
    client, auth_headers, valid_transaction
):
    valid_transaction["Amount"] = "invalid"

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
        headers=auth_headers,
    )

    assert response.status_code == 400
    assert "numeric" in response.get_json()["error"]


def test_boolean_feature_rejected(
    client, auth_headers, valid_transaction
):
    valid_transaction["Amount"] = True

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
        headers=auth_headers,
    )

    assert response.status_code == 400


def test_non_finite_feature_rejected(
    client, auth_headers, valid_transaction
):
    valid_transaction["Amount"] = float("inf")

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
        headers=auth_headers,
    )

    assert response.status_code == 400
    assert "finite" in response.get_json()["error"]


def test_non_json_request_rejected(client, auth_headers):
    response = client.post(
        "/api/v1/fraud/predict",
        data="not json",
        content_type="text/plain",
        headers=auth_headers,
    )

    assert response.status_code == 415


def test_json_array_rejected(client, auth_headers):
    response = client.post(
        "/api/v1/fraud/predict",
        json=[1, 2, 3],
        headers=auth_headers,
    )

    assert response.status_code == 400


def test_empty_json_rejected(client, auth_headers):
    response = client.post(
        "/api/v1/fraud/predict",
        json={},
        headers=auth_headers,
    )

    assert response.status_code == 400


def test_prediction_service_failure_returns_500(
    client, auth_headers, valid_transaction, monkeypatch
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
        headers=auth_headers,
    )

    assert response.status_code == 500


def test_health_endpoint_preserved(client):
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.get_json()["status"] == "healthy"


def test_inactive_user_rejected(
    app, client, auth_headers, valid_transaction, monkeypatch
):
    monkeypatch.setattr(
        fraud,
        "get_prediction_service",
        lambda: FakePredictionService(),
    )

    with app.app_context():
        user = User.query.filter_by(email="fraud@example.test").first()
        user.is_active = False
        db.session.commit()

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
        headers=auth_headers,
    )

    assert response.status_code == 401
    assert prediction_count(app) == 0


def test_invalid_model_result_is_not_saved(
    app, client, auth_headers, valid_transaction, monkeypatch
):
    class InvalidPredictionService:
        def predict(self, transaction):
            return {
                "prediction": 2,
                "fraud_probability": 0.05,
                "result": "Invalid",
            }

    monkeypatch.setattr(
        fraud,
        "get_prediction_service",
        lambda: InvalidPredictionService(),
    )

    response = client.post(
        "/api/v1/fraud/predict",
        json=valid_transaction,
        headers=auth_headers,
    )

    assert response.status_code == 500
    assert prediction_count(app) == 0


def test_batch_requires_authentication(client, valid_transaction):
    response = client.post(
        "/api/v1/fraud/predict/batch",
        json={"transactions": [valid_transaction]},
    )

    assert response.status_code == 401


def test_valid_batch_prediction_and_history_saved(
    app, client, auth_headers, valid_transaction, monkeypatch
):
    monkeypatch.setattr(
        fraud,
        "get_prediction_service",
        lambda: FakePredictionService(),
    )

    response = client.post(
        "/api/v1/fraud/predict/batch",
        json={
            "transactions": [
                valid_transaction,
                valid_transaction,
            ]
        },
        headers=auth_headers,
    )

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "success"
    assert data["count"] == 2
    assert len(data["data"]) == 2
    assert len(data["history_ids"]) == 2

    with app.app_context():
        records = Prediction.query.order_by(Prediction.id).all()

        assert len(records) == 2
        assert all(record.prediction_type == "supervised" for record in records)


def test_empty_batch_rejected(client, auth_headers):
    response = client.post(
        "/api/v1/fraud/predict/batch",
        json={"transactions": []},
        headers=auth_headers,
    )

    assert response.status_code == 400


def test_batch_missing_transactions_rejected(client, auth_headers):
    response = client.post(
        "/api/v1/fraud/predict/batch",
        json={},
        headers=auth_headers,
    )

    assert response.status_code == 400


def test_batch_invalid_transaction_rejected(
    client, auth_headers, valid_transaction
):
    invalid_transaction = valid_transaction.copy()
    invalid_transaction.pop("Amount")

    response = client.post(
        "/api/v1/fraud/predict/batch",
        json={
            "transactions": [
                valid_transaction,
                invalid_transaction,
            ]
        },
        headers=auth_headers,
    )

    assert response.status_code == 400


def test_batch_size_limit_enforced(
    client, auth_headers, valid_transaction
):
    response = client.post(
        "/api/v1/fraud/predict/batch",
        json={
            "transactions": [
                valid_transaction for _ in range(501)
            ]
        },
        headers=auth_headers,
    )

    assert response.status_code == 400


def test_batch_prediction_failure_saves_no_history(
    app, client, auth_headers, valid_transaction, monkeypatch
):
    class FailingBatchService:
        def __init__(self):
            self.calls = 0

        def predict(self, transaction):
            self.calls += 1

            if self.calls == 2:
                raise RuntimeError("Simulated model failure.")

            return {
                "prediction": 0,
                "fraud_probability": 0.05,
                "result": "Genuine Transaction",
            }

    monkeypatch.setattr(
        fraud,
        "get_prediction_service",
        lambda: FailingBatchService(),
    )

    response = client.post(
        "/api/v1/fraud/predict/batch",
        json={
            "transactions": [
                valid_transaction,
                valid_transaction,
            ]
        },
        headers=auth_headers,
    )

    assert response.status_code == 500
    assert prediction_count(app) == 0



def create_history_record(app, email, amount=100.0):
    with app.app_context():
        user = User.query.filter_by(email=email).first()
        assert user is not None

        record = Prediction(
            user_id=user.id,
            prediction_type="supervised",
            model_name="FraudShield Supervised Model",
            predicted_class=0,
            fraud_probability=0.05,
            input_metadata={"Amount": amount},
            result_metadata={"result": "Genuine Transaction"},
        )

        db.session.add(record)
        db.session.commit()
        return record.id


def register_and_login(client, email):
    client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "full_name": "Second Test User",
            "password": "DemoPassword123!",
        },
    )

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": email,
            "password": "DemoPassword123!",
        },
    )

    assert response.status_code == 200

    return {
        "Authorization": f"Bearer {response.get_json()['access_token']}"
    }


def test_history_requires_authentication(client):
    response = client.get("/api/v1/fraud/history")

    assert response.status_code == 401


def test_empty_prediction_history(client, auth_headers):
    response = client.get(
        "/api/v1/fraud/history",
        headers=auth_headers,
    )

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "success"
    assert data["data"] == []
    assert data["pagination"]["total_records"] == 0
    assert data["pagination"]["total_pages"] == 0


def test_prediction_history_returns_saved_records(
    app, client, auth_headers
):
    create_history_record(app, "fraud@example.test", 100.0)
    create_history_record(app, "fraud@example.test", 200.0)

    response = client.get(
        "/api/v1/fraud/history",
        headers=auth_headers,
    )

    assert response.status_code == 200

    data = response.get_json()

    assert len(data["data"]) == 2
    assert data["pagination"]["total_records"] == 2


def test_prediction_history_pagination(
    app, client, auth_headers
):
    create_history_record(app, "fraud@example.test", 100.0)
    create_history_record(app, "fraud@example.test", 200.0)
    create_history_record(app, "fraud@example.test", 300.0)

    response = client.get(
        "/api/v1/fraud/history?page=1&per_page=2",
        headers=auth_headers,
    )

    assert response.status_code == 200

    data = response.get_json()

    assert len(data["data"]) == 2
    assert data["pagination"]["page"] == 1
    assert data["pagination"]["per_page"] == 2
    assert data["pagination"]["total_records"] == 3
    assert data["pagination"]["total_pages"] == 2

    first_page_ids = [item["id"] for item in data["data"]]

    response = client.get(
        "/api/v1/fraud/history?page=2&per_page=2",
        headers=auth_headers,
    )

    assert response.status_code == 200

    second_page = response.get_json()

    assert len(second_page["data"]) == 1
    assert second_page["pagination"]["page"] == 2
    assert second_page["data"][0]["id"] not in first_page_ids


@pytest.mark.parametrize(
    "query",
    [
        "page=abc",
        "page=0",
        "per_page=abc",
        "per_page=0",
        "per_page=101",
    ],
)
def test_invalid_history_pagination_rejected(
    client, auth_headers, query
):
    response = client.get(
        f"/api/v1/fraud/history?{query}",
        headers=auth_headers,
    )

    assert response.status_code == 400


def test_prediction_history_is_isolated_between_users(
    app, client, auth_headers
):
    second_user_headers = register_and_login(
        client,
        "second@example.test",
    )

    create_history_record(app, "fraud@example.test", 100.0)
    create_history_record(app, "second@example.test", 200.0)

    first_response = client.get(
        "/api/v1/fraud/history",
        headers=auth_headers,
    )

    second_response = client.get(
        "/api/v1/fraud/history",
        headers=second_user_headers,
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 200

    first_data = first_response.get_json()["data"]
    second_data = second_response.get_json()["data"]

    assert len(first_data) == 1
    assert len(second_data) == 1
    assert first_data[0]["id"] != second_data[0]["id"]


def test_history_does_not_expose_internal_metadata(
    app, client, auth_headers
):
    create_history_record(app, "fraud@example.test")

    response = client.get(
        "/api/v1/fraud/history",
        headers=auth_headers,
    )

    assert response.status_code == 200

    record = response.get_json()["data"][0]

    assert "input_metadata" not in record
    assert "result_metadata" not in record


def test_inactive_user_cannot_access_history(
    app, client, auth_headers
):
    with app.app_context():
        user = User.query.filter_by(
            email="fraud@example.test"
        ).first()

        user.is_active = False
        db.session.commit()

    response = client.get(
        "/api/v1/fraud/history",
        headers=auth_headers,
    )

    assert response.status_code == 401
