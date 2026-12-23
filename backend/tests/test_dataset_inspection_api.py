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


def workspace_headers(key=None):
    return {"X-Workspace-Key": key or secrets.token_hex(32)}


def test_inspect_own_temporary_dataset(client):
    headers = workspace_headers()
    upload = upload_csv(client, headers, filename="data.csv")
    assert upload.status_code == 201
    dataset_id = upload.get_json()["dataset"]["id"]

    response = client.get(
        f"/api/v1/datasets/{dataset_id}",
        headers=headers,
    )

    assert response.status_code == 200
    dataset = response.get_json()["dataset"]
    assert dataset["original_filename"] == "data.csv"
    assert dataset["row_count"] == 3
    assert dataset["column_count"] == 3
    assert "stored_filename" not in dataset
    assert "owner_id" not in dataset


def test_inspection_requires_a_workspace_key(client):
    response = client.get("/api/v1/datasets/1")

    assert response.status_code == 400


def test_another_workspace_cannot_inspect_dataset(client):
    upload = upload_csv(client, workspace_headers())
    dataset_id = upload.get_json()["dataset"]["id"]

    response = client.get(
        f"/api/v1/datasets/{dataset_id}",
        headers=workspace_headers(),
    )

    assert response.status_code == 404


def test_inspection_returns_404_for_missing_dataset(client):
    response = client.get(
        "/api/v1/datasets/99999",
        headers=workspace_headers(),
    )

    assert response.status_code == 404


def test_inspection_does_not_depend_on_a_saved_csv(client):
    headers = workspace_headers()
    upload = upload_csv(client, headers)
    dataset_id = upload.get_json()["dataset"]["id"]

    response = client.get(
        f"/api/v1/datasets/{dataset_id}",
        headers=headers,
    )

    assert response.status_code == 200
    assert not Path(client.application.config["UPLOAD_FOLDER"]).exists()
