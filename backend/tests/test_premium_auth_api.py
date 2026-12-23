import pytest

from backend.app import create_app
from backend.tests.workspace_helpers import workspace_headers


@pytest.fixture
def client():
    return create_app({"TESTING": True}).test_client()


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/api/v1/auth/google"),
        ("POST", "/api/v1/auth/password-reset/request"),
        ("POST", "/api/v1/auth/password-reset/confirm"),
    ],
)
def test_external_and_password_recovery_auth_routes_are_removed(
    client,
    method,
    path,
):
    response = client.open(
        path,
        method=method,
        json={},
        headers=workspace_headers(),
    )

    assert response.status_code == 404
