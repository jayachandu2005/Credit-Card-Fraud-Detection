import secrets

import pytest

from backend.app import create_app
from backend.tests.workspace_helpers import upload_csv


@pytest.fixture
def client():
    return create_app({"TESTING": True}).test_client()


def workspace_headers(key=None):
    return {"X-Workspace-Key": key or secrets.token_hex(32)}


def history_request(client, headers, query=""):
    return client.get(
        f"/api/v1/datasets/history{query}",
        headers=headers,
    )


def test_dataset_history_requires_a_workspace_key(client):
    response = client.get("/api/v1/datasets/history")

    assert response.status_code == 400


def test_empty_dataset_history_is_workspace_local(client):
    response = history_request(client, workspace_headers())

    assert response.status_code == 200
    data = response.get_json()
    assert data["success"] is True
    assert data["datasets"] == []
    assert data["pagination"]["total_records"] == 0
    assert data["pagination"]["total_pages"] == 0


def test_dataset_history_contains_only_current_workspace_uploads(client):
    headers = workspace_headers()
    first = upload_csv(client, headers, filename="first.csv")
    second = upload_csv(client, headers, filename="second.csv")
    assert first.status_code == second.status_code == 201

    response = history_request(client, headers)

    assert response.status_code == 200
    data = response.get_json()
    assert len(data["datasets"]) == 2
    assert data["pagination"]["total_records"] == 2
    assert {
        dataset["original_filename"] for dataset in data["datasets"]
    } == {"first.csv", "second.csv"}


def test_dataset_history_isolated_between_workspace_keys(client):
    owner_headers = workspace_headers()
    upload = upload_csv(client, owner_headers)
    assert upload.status_code == 201

    response = history_request(client, workspace_headers())

    assert response.status_code == 200
    assert response.get_json()["datasets"] == []
    assert response.get_json()["pagination"]["total_records"] == 0


def test_history_is_unpaginated_and_does_not_persist_internal_fields(client):
    headers = workspace_headers()
    for index in range(3):
        assert upload_csv(
            client,
            headers,
            filename=f"dataset_{index}.csv",
        ).status_code == 201

    response = history_request(
        client,
        headers,
        "?page=1&per_page=2",
    )

    assert response.status_code == 200
    data = response.get_json()
    assert len(data["datasets"]) == 3
    assert data["pagination"]["total_records"] == 3
    for dataset in data["datasets"]:
        assert "stored_filename" not in dataset
        assert "analysis" not in dataset
        assert "owner_id" not in dataset
