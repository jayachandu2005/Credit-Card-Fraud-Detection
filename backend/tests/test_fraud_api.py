import io
import secrets

import pandas as pd
import pytest

from backend.app import create_app
from backend.app.core.config import Config


FEATURES = ["Time", "V1", "Amount"]


class FakePredictionService:
    feature_columns = FEATURES

    def predict_dataframe(self, frame):
        return [
            {
                "prediction": int(row["Amount"] > 100),
                "fraud_probability": 0.9 if row["Amount"] > 100 else 0.1,
                "anomaly_score": -0.25,
                "risk_category": "supervised_only",
                "recommendation": "Review if flagged.",
            }
            for _, row in frame.iterrows()
        ]


@pytest.fixture
def client():
    return create_app({"TESTING": True}).test_client()


def workspace_headers(key=None):
    return {"X-Workspace-Key": key or secrets.token_hex(32)}


def post_csv(client, headers, content, filename="transactions.csv"):
    return client.post(
        "/api/v1/fraud/predict/csv",
        headers=headers,
        data={"file": (io.BytesIO(content), filename)},
        content_type="multipart/form-data",
    )


def install_fake_service(monkeypatch, service=None):
    from backend.app.api.routes import fraud

    monkeypatch.setattr(
        fraud,
        "get_prediction_service",
        lambda: service or FakePredictionService(),
    )


def test_csv_prediction_requires_workspace_key(client):
    response = client.post(
        "/api/v1/fraud/predict/csv",
        data={},
    )

    assert response.status_code == 400
    assert "workspace key" in response.get_json()["message"].lower()


def test_valid_csv_prediction_is_saved_only_as_workspace_results(
    client,
    monkeypatch,
):
    install_fake_service(monkeypatch)
    headers = workspace_headers()
    response = post_csv(
        client,
        headers,
        b"TransactionID,Time,V1,Amount,Class\n"
        b"case-1,1,0.1,10,0\n"
        b"case-2,2,0.2,200,1\n",
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["summary"] == {
        "total_transactions": 2,
        "genuine_transactions": 1,
        "fraudulent_transactions": 1,
        "fraud_percentage": 50.0,
    }
    assert [item["transaction_number"] for item in payload["results"]] == [
        "case-1",
        "case-2",
    ]
    assert [item["prediction"] for item in payload["results"]] == [
        "Genuine",
        "Fraud",
    ]
    assert "Amount" not in str(payload["results"])
    history = client.get("/api/v1/fraud/history", headers=headers)
    other_history = client.get(
        "/api/v1/fraud/history",
        headers=workspace_headers(),
    )
    assert history.get_json()["pagination"]["total_records"] == 1
    assert other_history.get_json()["data"] == []


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"Time,V1\n1,0.1\n", "missing required features: Amount"),
        (b"Time,V1,Amount,Extra\n1,0.1,10,0\n", "unsupported columns: Extra"),
        (b"Time,V1,Amount\n1,not-a-number,10\n", "missing or non-numeric"),
        (b"Time,V1,Amount\n1,0.1,\n", "missing or non-numeric"),
        (b"Time,V1,Amount\n1,0.1,inf\n", "non-finite"),
        (b"Time,V1,Amount,Amount\n1,0.1,10,11\n", "duplicate"),
        (b'Time,V1,Amount\n1,0.1,"unterminated\n', "CSV"),
        (b"", "empty"),
    ],
)
def test_csv_validation_rejects_invalid_input_without_history(
    client,
    monkeypatch,
    content,
    message,
):
    install_fake_service(monkeypatch)
    headers = workspace_headers()

    response = post_csv(client, headers, content)

    assert response.status_code == 400
    assert message.lower() in response.get_json()["message"].lower()
    history = client.get("/api/v1/fraud/history", headers=headers)
    assert history.get_json()["data"] == []


def test_csv_prediction_rejects_non_csv_and_oversized_files(
    client,
    monkeypatch,
):
    install_fake_service(monkeypatch)
    headers = workspace_headers()
    wrong_extension = post_csv(
        client,
        headers,
        b"Time,V1,Amount\n1,0.1,10\n",
        filename="transactions.xlsx",
    )
    assert wrong_extension.status_code == 415

    from backend.app.api.routes import fraud

    monkeypatch.setattr(fraud, "MAX_CSV_BYTES", 8)
    oversized = post_csv(
        client,
        headers,
        b"Time,V1,Amount\n1,0.1,10\n",
    )
    assert oversized.status_code == 413


def test_model_failure_does_not_create_history(client, monkeypatch):
    class FailingPredictionService:
        feature_columns = FEATURES

        def predict_dataframe(self, frame):
            raise RuntimeError("model unavailable")

    install_fake_service(monkeypatch, FailingPredictionService())
    headers = workspace_headers()
    response = post_csv(
        client,
        headers,
        b"Time,V1,Amount\n1,0.1,10\n",
    )

    assert response.status_code == 500
    assert client.get(
        "/api/v1/fraud/history",
        headers=headers,
    ).get_json()["data"] == []


def test_sample_prediction_uses_a_real_original_dataset_row(
    client,
    monkeypatch,
    tmp_path,
):
    source = tmp_path / "original.csv"
    pd.DataFrame({
        "Time": [1, 2],
        "V1": [0.1, 0.2],
        "Amount": [10, 200],
        "Class": [0, 1],
    }).to_csv(source, index=False)
    monkeypatch.setattr(Config, "ORIGINAL_DATASET_PATH", source)
    install_fake_service(monkeypatch)

    response = client.post(
        "/api/v1/fraud/sample",
        headers=workspace_headers(),
        json={"class": 1},
    )

    assert response.status_code == 200
    assert response.get_json()["sample_actual_class"] == 1


@pytest.mark.parametrize(
    "path",
    ["/api/v1/fraud/predict", "/api/v1/fraud/predict/batch"],
)
def test_legacy_manual_prediction_routes_are_removed(client, path):
    response = client.post(path, headers=workspace_headers(), json={})

    assert response.status_code == 404


def test_health_endpoint_preserved(client):
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.get_json()["status"] == "healthy"
