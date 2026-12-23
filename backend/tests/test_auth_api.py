import pytest

from backend.app import create_app
from backend.tests.workspace_helpers import workspace_headers


@pytest.fixture
def client():
    return create_app({"TESTING": True}).test_client()


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("POST", "/api/v1/auth/register", {}),
        ("POST", "/api/v1/auth/login", {}),
        ("GET", "/api/v1/auth/me", None),
        ("GET", "/api/v1/auth/profile", None),
        ("POST", "/api/v1/auth/logout", {}),
    ],
)
def test_account_authentication_routes_are_removed(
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
