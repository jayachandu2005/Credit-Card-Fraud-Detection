import io
import json
import secrets
from pathlib import Path

import pandas as pd
import pytest

from backend.app import create_app
from backend.app.core.config import Config
from backend.app.services.fraud_detection.prediction_service import (
    FraudPredictionService,
)
from backend.app.services.original_dataset import OriginalDatasetService
from backend.app.services.workspace_store import (
    WorkspaceLimitError,
    WorkspaceStore,
    workspace_store,
)


@pytest.fixture
def client():
    app = create_app({
        "TESTING": True,
        "CORS_ORIGINS": ["http://localhost:5173"],
        "RATE_LIMIT_REQUESTS": 1000,
    })
    return app.test_client()


def workspace_headers(key=None):
    return {"X-Workspace-Key": key or secrets.token_hex(32)}


def test_workspace_store_isolates_expires_and_limits_state():
    store = WorkspaceStore(
        ttl_seconds=10,
        max_lifetime_seconds=30,
        max_workspaces=1,
        max_workspace_bytes=16,
        max_total_bytes=16,
    )
    first_key = secrets.token_hex(32)
    first = store.get_or_create(first_key)
    store.put(first, "runs", "run-1", {"value": "one"}, size_bytes=8)

    with pytest.raises(WorkspaceLimitError, match="memory limit"):
        store.put(first, "runs", "run-2", {"value": "two"}, size_bytes=9)
    with pytest.raises(WorkspaceLimitError, match="capacity is full"):
        store.get_or_create(secrets.token_hex(32))

    first.last_used_at -= 11
    assert store.cleanup_expired() == 1
    assert store.get(first_key) is None

    bounded_store = WorkspaceStore(
        max_workspaces=2,
        max_workspace_bytes=16,
        max_total_bytes=10,
    )
    first = bounded_store.get_or_create(secrets.token_hex(32))
    second = bounded_store.get_or_create(secrets.token_hex(32))
    bounded_store.put(first, "runs", "run-1", {}, size_bytes=6)
    with pytest.raises(WorkspaceLimitError, match="processing capacity"):
        bounded_store.put(second, "runs", "run-2", {}, size_bytes=5)


def test_browser_workspaces_are_isolated_and_auth_endpoints_are_absent(client):
    first_key = secrets.token_hex(32)
    second_key = secrets.token_hex(32)
    first = workspace_store.get_or_create(first_key)
    workspace_store.put(first, "runs", "a" * 32, {
        "run_id": "a" * 32,
        "created_at": "2026-01-01T00:00:00+00:00",
        "summary": {
            "total_transactions": 1,
            "genuine_transactions": 1,
            "fraudulent_transactions": 0,
            "fraud_percentage": 0,
        },
        "results": [],
    })
    try:
        first_response = client.get(
            "/api/v1/fraud/history",
            headers={"X-Workspace-Key": first_key},
        )
        second_response = client.get(
            "/api/v1/fraud/history",
            headers={"X-Workspace-Key": second_key},
        )
        missing_key_response = client.get("/api/v1/fraud/history")
        old_login_response = client.post(
            "/api/v1/auth/login",
            headers={"X-Workspace-Key": first_key},
        )

        assert first_response.status_code == 200
        assert first_response.get_json()["pagination"]["total_records"] == 1
        assert second_response.status_code == 200
        assert second_response.get_json()["data"] == []
        assert missing_key_response.status_code == 400
        assert old_login_response.status_code == 404
    finally:
        workspace_store.close(first_key)
        workspace_store.close(second_key)


def test_pagehide_endpoint_closes_only_the_matching_workspace(client):
    key = secrets.token_hex(32)
    workspace_store.get_or_create(key)
    try:
        response = client.post(
            "/api/v1/workspace/end-session",
            data=json.dumps({"workspace_key": key}),
            content_type="text/plain",
        )
        assert response.status_code == 204
        assert workspace_store.get(key) is None
    finally:
        workspace_store.close(key)


def test_fraud_csv_predictions_are_temporary_and_report_is_workspace_scoped(
    client,
    monkeypatch,
):
    import backend.app.api.routes.fraud as fraud_routes

    class PredictionService:
        feature_columns = ["Time", "V1", "Amount"]

        def predict_dataframe(self, frame):
            assert frame.columns.tolist() == self.feature_columns
            return [{
                "prediction": 1,
                "fraud_probability": 0.91,
                "risk_category": "both_flagged",
                "anomaly_score": -0.8,
                "recommendation": "Review this transaction.",
            }]

    monkeypatch.setattr(
        fraud_routes,
        "get_prediction_service",
        lambda: PredictionService(),
    )
    first_key = secrets.token_hex(32)
    second_key = secrets.token_hex(32)
    upload = {
        "file": (
            io.BytesIO(b"TransactionID,Time,V1,Amount,Class\ncase-1,1,2.5,30,1\n"),
            "transactions.csv",
        ),
    }
    response = client.post(
        "/api/v1/fraud/predict/csv",
        data=upload,
        headers={"X-Workspace-Key": first_key},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()
    run_id = payload["run_id"]
    assert payload["results"][0]["transaction_number"] == "case-1"
    assert payload["summary"]["fraudulent_transactions"] == 1
    assert "30" not in json.dumps(payload["results"])
    csv_report = client.get(
        f"/api/v1/fraud/runs/{run_id}/download",
        headers={"X-Workspace-Key": first_key},
    )
    assert csv_report.status_code == 200
    assert b"case-1" in csv_report.data
    assert b"Amount" not in csv_report.data

    workspace = workspace_store.get(first_key)
    assert workspace is not None
    stored_run = workspace.data["runs"][run_id]
    assert "features" not in stored_run
    assert "Amount" not in json.dumps(stored_run)

    report_response = client.post(
        "/api/v1/reports/generate",
        json={"run_id": run_id},
        headers={"X-Workspace-Key": first_key},
    )
    report_id = report_response.get_json()["report"]["id"]
    download_response = client.get(
        f"/api/v1/reports/{report_id}/download",
        headers={"X-Workspace-Key": first_key},
    )
    other_workspace_response = client.get(
        f"/api/v1/reports/{report_id}/download",
        headers={"X-Workspace-Key": second_key},
    )
    assert report_response.status_code == 201
    assert download_response.status_code == 200
    assert download_response.data.startswith(b"%PDF")
    assert other_workspace_response.status_code == 404
    workspace_store.close(first_key)
    workspace_store.close(second_key)


def test_existing_models_predict_a_real_original_dataset_csv(client):
    prediction_service = FraudPredictionService()
    features = prediction_service.feature_columns
    original_row = pd.read_csv(
        Config.ORIGINAL_DATASET_PATH,
        usecols=features,
        nrows=1,
    )
    csv_bytes = original_row.to_csv(index=False).encode("utf-8")
    key = secrets.token_hex(32)

    response = client.post(
        "/api/v1/fraud/predict/csv",
        data={"file": (io.BytesIO(csv_bytes), "original-sample.csv")},
        headers={"X-Workspace-Key": key},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    result = response.get_json()["results"][0]
    assert result["prediction"] in {"Genuine", "Fraud"}
    assert 0 <= result["fraud_probability"] <= 1
    workspace_store.close(key)


def test_fraud_csv_rejects_missing_model_features_without_storing_a_run(
    client,
    monkeypatch,
):
    import backend.app.api.routes.fraud as fraud_routes

    class PredictionService:
        feature_columns = ["Time", "V1", "Amount"]

    monkeypatch.setattr(
        fraud_routes,
        "get_prediction_service",
        lambda: PredictionService(),
    )
    key = secrets.token_hex(32)
    response = client.post(
        "/api/v1/fraud/predict/csv",
        data={
            "file": (
                io.BytesIO(b"Time,V1\n1,2\n"),
                "incomplete.csv",
            ),
        },
        headers={"X-Workspace-Key": key},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "missing required features: Amount" in response.get_json()["message"]
    assert workspace_store.get(key).data["runs"] == {}
    workspace_store.close(key)


def test_dataset_upload_temporary_directory_is_removed_on_success_and_failure(
    client,
    monkeypatch,
):
    import backend.app.api.routes.datasets as dataset_routes

    original_temporary_directory = dataset_routes.tempfile.TemporaryDirectory
    temporary_paths = []

    def track_temporary_directory(*args, **kwargs):
        directory = original_temporary_directory(*args, **kwargs)
        temporary_paths.append(Path(directory.name))
        return directory

    monkeypatch.setattr(
        dataset_routes.tempfile,
        "TemporaryDirectory",
        track_temporary_directory,
    )
    monkeypatch.setattr(
        dataset_routes.DatasetAnalysisService,
        "analyze_csv",
        lambda path: {
            "summary": {
                "row_count": 1,
                "column_count": 2,
                "duplicate_rows": 0,
                "numeric_columns": 2,
                "categorical_columns": 0,
                "total_missing_values": 0,
                "quality_score": 100,
            },
            "columns": [],
            "insights": [],
        },
    )
    monkeypatch.setattr(
        dataset_routes.DatasetAnalysisService,
        "generate_chart_data",
        lambda path: {"numeric_distributions": []},
    )
    key = secrets.token_hex(32)
    success = client.post(
        "/api/v1/datasets/upload",
        data={"file": (io.BytesIO(b"Amount,Class\n10,0\n"), "data.csv")},
        headers={"X-Workspace-Key": key},
        content_type="multipart/form-data",
    )
    assert success.status_code == 201
    assert temporary_paths and all(not path.exists() for path in temporary_paths)
    assert "Amount" in success.get_json()["preview"]["columns"]

    def fail_analysis(path):
        raise ValueError("invalid fixture")

    monkeypatch.setattr(
        dataset_routes.DatasetAnalysisService,
        "analyze_csv",
        fail_analysis,
    )
    failure = client.post(
        "/api/v1/datasets/upload",
        data={"file": (io.BytesIO(b"Amount,Class\n10,0\n"), "bad.csv")},
        headers={"X-Workspace-Key": key},
        content_type="multipart/form-data",
    )
    assert failure.status_code == 400
    assert all(not path.exists() for path in temporary_paths)
    assert len(workspace_store.get(key).data["datasets"]) == 1
    workspace_store.close(key)


def test_overview_aggregates_only_the_original_dataset(client, monkeypatch, tmp_path):
    source = tmp_path / "original.csv"
    source.write_text(
        "Time,Amount,Class\n0,10,0\n100,20,0\n200,30,1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "backend.app.services.original_dataset.Config.ORIGINAL_DATASET_PATH",
        source,
    )
    monkeypatch.setattr(OriginalDatasetService, "_cached_summary", None)

    response = client.get("/api/v1/dashboard/overview")
    payload = response.get_json()["data"]

    assert response.status_code == 200
    assert payload["metrics"] == {
        "total_transactions": 3,
        "genuine_transactions": 2,
        "fraudulent_transactions": 1,
        "fraud_percentage": pytest.approx(100 / 3),
        "total_transaction_amount": 60.0,
    }
    assert sum(item["value"] for item in payload["class_distribution"]) == 3
    monkeypatch.setattr(OriginalDatasetService, "_cached_summary", None)
