import secrets

import pytest

from backend.app import create_app
from backend.app.services.workspace_store import workspace_store
from backend.tests.workspace_helpers import upload_csv


@pytest.fixture
def client(tmp_path):
    return create_app({
        "TESTING": True,
        "REPORT_FOLDER": str(tmp_path / "reports"),
    }).test_client()


def headers(key=None):
    return {"X-Workspace-Key": key or secrets.token_hex(32)}


def seed_model(workspace_headers, model_id=1):
    workspace = workspace_store.get_or_create(
        workspace_headers["X-Workspace-Key"],
    )
    workspace_store.put(workspace, "models", model_id, {
        "id": model_id,
        "dataset_id": 1,
        "model_name": "Temporary classifier",
        "algorithm": "Random Forest Classifier",
        "task_type": "classification",
        "target_column": "Class",
        "metrics": {
            "test_metrics": {"accuracy": 0.9},
            "comparison": [],
            "training_rows": 60,
            "validation_rows": 20,
            "testing_rows": 20,
            "feature_count": 3,
        },
    })
    return model_id


def seed_run(workspace_headers, run_id=None):
    run_id = run_id or secrets.token_hex(16)
    workspace = workspace_store.get_or_create(
        workspace_headers["X-Workspace-Key"],
    )
    workspace_store.put(workspace, "runs", run_id, {
        "run_id": run_id,
        "created_at": "2026-01-01T00:00:00+00:00",
        "summary": {
            "total_transactions": 1,
            "genuine_transactions": 0,
            "fraudulent_transactions": 1,
            "fraud_percentage": 100.0,
        },
        "results": [{
            "prediction": "Fraud",
            "fraud_probability": 0.93,
            "anomaly_score": 0.72,
            "risk_classification": "both_flagged",
            "recommendation": "Review this transaction.",
        }],
    })
    return run_id


def test_report_generation_requires_workspace_key(client):
    response = client.post(
        "/api/v1/reports/generate",
        json={"dataset_id": 1},
    )

    assert response.status_code == 400


def test_dataset_report_is_generated_and_downloaded_in_memory(client):
    workspace_headers = headers()
    upload = upload_csv(
        client,
        workspace_headers,
        content=(
            b"Age,Amount,Category\n"
            b"25,100,Food\n"
            b"30,200,Travel\n"
            b"35,300,Food\n"
        ),
        filename="report_test.csv",
    )
    dataset_id = upload.get_json()["dataset"]["id"]
    generated = client.post(
        "/api/v1/reports/generate",
        headers=workspace_headers,
        json={"dataset_id": dataset_id},
    )

    assert generated.status_code == 201
    report = generated.get_json()["report"]
    assert report["report_type"] == "dataset_analysis"
    assert report["status"] == "completed"
    assert "pdf_bytes" not in report
    download = client.get(
        f"/api/v1/reports/{report['id']}/download",
        headers=workspace_headers,
    )
    assert download.status_code == 200
    assert download.mimetype == "application/pdf"
    assert download.data.startswith(b"%PDF")


def test_automl_report_uses_current_workspace_model(client):
    workspace_headers = headers()
    model_id = seed_model(workspace_headers)
    response = client.post(
        "/api/v1/reports/generate",
        headers=workspace_headers,
        json={"automl_model_id": model_id},
    )

    assert response.status_code == 201
    assert response.get_json()["report"]["report_type"] == "automl_evaluation"


def test_prediction_report_uses_temporary_run(client):
    workspace_headers = headers()
    run_id = seed_run(workspace_headers)
    generated = client.post(
        "/api/v1/reports/generate",
        headers=workspace_headers,
        json={"run_id": run_id},
    )

    assert generated.status_code == 201
    report = generated.get_json()["report"]
    assert report["report_type"] == "fraud_prediction"
    assert report["prediction_id"] == run_id
    details = client.get(
        f"/api/v1/reports/{report['id']}",
        headers=workspace_headers,
    )
    download = client.get(
        f"/api/v1/reports/{report['id']}/download",
        headers=workspace_headers,
    )
    assert details.status_code == 200
    assert download.status_code == 200
    assert download.data.startswith(b"%PDF")


def test_report_source_must_be_unique_and_valid(client):
    workspace_headers = headers()
    empty = client.post(
        "/api/v1/reports/generate",
        headers=workspace_headers,
        json={},
    )
    multiple = client.post(
        "/api/v1/reports/generate",
        headers=workspace_headers,
        json={"dataset_id": 1, "automl_model_id": 2},
    )
    malformed = client.post(
        "/api/v1/reports/generate",
        headers=workspace_headers,
        json={"run_id": "not-a-run-id"},
    )

    assert empty.status_code == 400
    assert multiple.status_code == 400
    assert malformed.status_code == 400


def test_reports_are_isolated_between_workspaces(client):
    owner_headers = headers()
    upload = upload_csv(client, owner_headers)
    dataset_id = upload.get_json()["dataset"]["id"]
    generated = client.post(
        "/api/v1/reports/generate",
        headers=owner_headers,
        json={"dataset_id": dataset_id},
    )
    report_id = generated.get_json()["report"]["id"]
    other_headers = headers()

    assert client.post(
        "/api/v1/reports/generate",
        headers=other_headers,
        json={"dataset_id": dataset_id},
    ).status_code == 404
    assert client.get(
        f"/api/v1/reports/{report_id}",
        headers=other_headers,
    ).status_code == 404
    assert client.get(
        f"/api/v1/reports/{report_id}/download",
        headers=other_headers,
    ).status_code == 404


def test_report_listing_and_download_leave_no_report_file(client, tmp_path):
    workspace_headers = headers()
    upload = upload_csv(client, workspace_headers)
    dataset_id = upload.get_json()["dataset"]["id"]
    generated = client.post(
        "/api/v1/reports/generate",
        headers=workspace_headers,
        json={"dataset_id": dataset_id},
    )
    report_id = generated.get_json()["report"]["id"]
    listing = client.get("/api/v1/reports", headers=workspace_headers)
    details = client.get(
        f"/api/v1/reports/{report_id}",
        headers=workspace_headers,
    )
    download = client.get(
        f"/api/v1/reports/{report_id}/download",
        headers=workspace_headers,
    )

    assert listing.get_json()["count"] == 1
    assert details.status_code == 200
    assert download.status_code == 200
    assert not (tmp_path / "reports").exists()


def test_report_removed_from_workspace_returns_404(client):
    workspace_headers = headers()
    upload = upload_csv(client, workspace_headers)
    dataset_id = upload.get_json()["dataset"]["id"]
    generated = client.post(
        "/api/v1/reports/generate",
        headers=workspace_headers,
        json={"dataset_id": dataset_id},
    )
    report_id = generated.get_json()["report"]["id"]
    workspace = workspace_store.get(workspace_headers["X-Workspace-Key"])
    workspace_store.remove(workspace, "reports", report_id)

    response = client.get(
        f"/api/v1/reports/{report_id}/download",
        headers=workspace_headers,
    )

    assert response.status_code == 404
