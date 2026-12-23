import secrets
from pathlib import Path

import pytest

from backend.app import create_app
from backend.tests.workspace_helpers import upload_csv


@pytest.fixture
def client(tmp_path):
    return create_app({
        "TESTING": True,
        "UPLOAD_FOLDER": str(tmp_path / "not-used"),
    }).test_client()


def headers():
    return {"X-Workspace-Key": secrets.token_hex(32)}


def get_charts(client, workspace_headers, dataset_id):
    return client.get(
        f"/api/v1/datasets/{dataset_id}/charts",
        headers=workspace_headers,
    )


def test_chart_endpoint_requires_a_workspace_key(client):
    response = client.get("/api/v1/datasets/1/charts")

    assert response.status_code == 400


def test_chart_api_returns_404_for_missing_dataset(client):
    response = get_charts(client, headers(), 99999)

    assert response.status_code == 404


def test_another_workspace_cannot_access_dataset_charts(client):
    upload = upload_csv(client, headers())
    dataset_id = upload.get_json()["dataset"]["id"]

    response = get_charts(client, headers(), dataset_id)

    assert response.status_code == 404


def test_successful_chart_generation_uses_temporary_analysis(client):
    workspace_headers = headers()
    upload = upload_csv(client, workspace_headers)
    assert upload.status_code == 201
    dataset_id = upload.get_json()["dataset"]["id"]

    response = get_charts(client, workspace_headers, dataset_id)

    assert response.status_code == 200
    data = response.get_json()
    assert data["success"] is True
    assert data["dataset_id"] == dataset_id
    charts = data["charts"]
    assert "missing_values" in charts
    assert "numeric_distributions" in charts
    assert "categorical_distributions" in charts
    assert "correlation_matrix" in charts
    assert len(charts["numeric_distributions"]) == 2
    assert len(charts["categorical_distributions"]) == 1


def test_charts_are_independent_of_files_after_upload(client):
    workspace_headers = headers()
    upload = upload_csv(client, workspace_headers)
    dataset_id = upload.get_json()["dataset"]["id"]

    response = get_charts(client, workspace_headers, dataset_id)

    assert response.status_code == 200
    assert not Path(client.application.config["UPLOAD_FOLDER"]).exists()


def test_chart_api_supports_categorical_only_dataset(client):
    workspace_headers = headers()
    content = b"City,Category\nDelhi,A\nMumbai,B\nDelhi,A\n"
    upload = upload_csv(
        client,
        workspace_headers,
        content=content,
        filename="categorical.csv",
    )
    assert upload.status_code == 201

    response = get_charts(
        client,
        workspace_headers,
        upload.get_json()["dataset"]["id"],
    )

    assert response.status_code == 200
    charts = response.get_json()["charts"]
    assert charts["numeric_distributions"] == []
    assert charts["correlation_matrix"]["columns"] == []
    assert charts["correlation_matrix"]["values"] == []
    assert len(charts["categorical_distributions"]) == 2
