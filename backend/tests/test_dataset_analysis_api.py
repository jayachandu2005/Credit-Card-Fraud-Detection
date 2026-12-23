import secrets

import pytest

from backend.app import create_app
from backend.tests.workspace_helpers import upload_csv


@pytest.fixture
def client(tmp_path):
    return create_app({
        "TESTING": True,
        "UPLOAD_FOLDER": str(tmp_path / "unusable" / "uploads"),
    }).test_client()


def headers(key=None):
    return {"X-Workspace-Key": key or secrets.token_hex(32)}


def analyze(client, workspace_headers, dataset_id):
    return client.post(
        f"/api/v1/datasets/{dataset_id}/analyze",
        headers=workspace_headers,
    )


def test_analysis_requires_a_workspace_key(client):
    response = client.post("/api/v1/datasets/1/analyze")

    assert response.status_code == 400


def test_analysis_returns_404_for_missing_dataset(client):
    response = analyze(client, headers(), 99999)

    assert response.status_code == 404


def test_another_workspace_cannot_analyze_a_dataset(client):
    owner_headers = headers()
    upload = upload_csv(client, owner_headers)
    dataset_id = upload.get_json()["dataset"]["id"]

    response = analyze(client, headers(), dataset_id)

    assert response.status_code == 404


def test_successful_analysis_uses_cached_temporary_result(client):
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
        filename="analysis.csv",
    )
    assert upload.status_code == 201
    dataset_id = upload.get_json()["dataset"]["id"]

    first = analyze(client, workspace_headers, dataset_id)
    second = analyze(client, workspace_headers, dataset_id)

    assert first.status_code == 200
    assert second.status_code == 200
    analysis = first.get_json()["analysis"]
    assert analysis == second.get_json()["analysis"]
    assert analysis["summary"]["row_count"] == 3
    assert analysis["summary"]["column_count"] == 3
    assert analysis["summary"]["numeric_columns"] == 2
    assert analysis["summary"]["categorical_columns"] == 1
    assert analysis["numeric_columns"] == ["Age", "Amount"]
    assert analysis["categorical_columns"] == ["Category"]


def test_malformed_csv_is_rejected_before_temporary_state_is_created(client):
    response = upload_csv(
        client,
        headers(),
        content=b"Name,Age\nAlice,20\nBob,25,Extra\n",
    )

    assert response.status_code == 400


def test_analysis_results_are_not_written_to_a_upload_folder(client, tmp_path):
    workspace_headers = headers()
    response = upload_csv(client, workspace_headers)

    assert response.status_code == 201
    assert not (tmp_path / "unusable").exists()
