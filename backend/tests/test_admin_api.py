import pytest

from backend.app import create_app
from backend.tests.workspace_helpers import workspace_headers


@pytest.fixture
def client():
    return create_app({"TESTING": True}).test_client()


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("GET", "/api/v1/admin/users", None),
        ("PATCH", "/api/v1/admin/users/1/status", {"is_active": False}),
    ],
)
def test_account_administration_routes_are_removed(
    client,
    method,
    path,
    payload,
):
    response = client.open(
        path,
        method=method,
        json=payload,
        headers=workspace_headers(),
    )

    assert response.status_code == 404
