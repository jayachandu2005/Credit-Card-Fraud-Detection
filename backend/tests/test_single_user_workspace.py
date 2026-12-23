import pytest

from backend.app import create_app
from backend.tests.workspace_helpers import (
    upload_csv,
    workspace_headers,
)


@pytest.fixture
def client():
    return create_app({"TESTING": True}).test_client()


def test_single_user_bootstrap_route_is_removed(client):
    response = client.post(
        "/api/v1/auth/single-user-session",
        headers=workspace_headers(),
    )

    assert response.status_code == 404


def test_bearer_token_cannot_replace_a_workspace_key(client):
    response = client.get(
        "/api/v1/datasets/history",
        headers={"Authorization": "Bearer legacy-token"},
    )

    assert response.status_code == 400
    assert "workspace key" in response.get_json()["message"].lower()


def test_anonymous_workspaces_are_independent(client):
    first_headers = workspace_headers()
    second_headers = workspace_headers()
    upload = upload_csv(client, first_headers)

    assert upload.status_code == 201
    first_history = client.get(
        "/api/v1/datasets/history",
        headers=first_headers,
    )
    second_history = client.get(
        "/api/v1/datasets/history",
        headers=second_headers,
    )

    assert len(first_history.get_json()["datasets"]) == 1
    assert second_history.get_json()["datasets"] == []
