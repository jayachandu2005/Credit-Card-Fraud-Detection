
import pytest

from backend.app import create_app
from backend.app.database.extensions import db
from backend.app.models.user import User


@pytest.fixture()
def app():
    test_app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
        "JWT_SECRET_KEY": "test-only-jwt-secret-key-at-least-32-bytes",
        "SECRET_KEY": "test-only-secret",
    })

    with test_app.app_context():
        db.create_all()

    yield test_app

    with test_app.app_context():
        db.session.remove()
        db.drop_all()


@pytest.fixture()
def client(app):
    return app.test_client()


def create_user(
    email="user@example.test",
    role="user",
    is_active=True,
):
    user = User(
        email=email,
        full_name="Test User",
        role=role,
        is_active=is_active,
    )
    user.set_password("TestPassword123!")
    db.session.add(user)
    db.session.commit()
    return user


def get_token(client, email):
    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": email,
            "password": "TestPassword123!",
        },
    )
    assert response.status_code == 200
    return response.get_json()["access_token"]


def auth_headers(token):
    return {"Authorization": f"Bearer {token}"}


def test_admin_users_requires_authentication(client):
    response = client.get("/api/v1/admin/users")

    assert response.status_code == 401


def test_normal_user_cannot_list_users(app, client):
    with app.app_context():
        create_user()

    token = get_token(client, "user@example.test")

    response = client.get(
        "/api/v1/admin/users",
        headers=auth_headers(token),
    )

    assert response.status_code == 403


def test_admin_can_deactivate_user(app, client):
    with app.app_context():
        create_user("admin@example.test", role="admin")
        target = create_user("target@example.test")
        target_id = target.id

    token = get_token(client, "admin@example.test")

    response = client.patch(
        f"/api/v1/admin/users/{target_id}/status",
        json={"is_active": False},
        headers=auth_headers(token),
    )

    assert response.status_code == 200
    assert response.get_json()["user"]["is_active"] is False


def test_admin_can_activate_user(app, client):
    with app.app_context():
        create_user("admin@example.test", role="admin")
        target = create_user(
            "inactive@example.test",
            is_active=False,
        )
        target_id = target.id

    token = get_token(client, "admin@example.test")

    response = client.patch(
        f"/api/v1/admin/users/{target_id}/status",
        json={"is_active": True},
        headers=auth_headers(token),
    )

    assert response.status_code == 200
    assert response.get_json()["user"]["is_active"] is True


def test_admin_status_update_rejects_missing_user(app, client):
    with app.app_context():
        create_user("admin@example.test", role="admin")

    token = get_token(client, "admin@example.test")

    response = client.patch(
        "/api/v1/admin/users/9999/status",
        json={"is_active": False},
        headers=auth_headers(token),
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {"active": False},
        {"is_active": "false"},
        {"is_active": 0},
        {"is_active": False, "role": "admin"},
    ],
)
def test_admin_status_update_rejects_invalid_payload(
    app,
    client,
    payload,
):
    with app.app_context():
        create_user("admin@example.test", role="admin")
        target = create_user("target@example.test")
        target_id = target.id

    token = get_token(client, "admin@example.test")

    if payload is None:
        response = client.patch(
            f"/api/v1/admin/users/{target_id}/status",
            data="invalid-json",
            content_type="application/json",
            headers=auth_headers(token),
        )
    else:
        response = client.patch(
            f"/api/v1/admin/users/{target_id}/status",
            json=payload,
            headers=auth_headers(token),
        )

    assert response.status_code == 400


def test_admin_cannot_deactivate_own_account(app, client):
    with app.app_context():
        admin = create_user("admin@example.test", role="admin")
        admin_id = admin.id

    token = get_token(client, "admin@example.test")

    response = client.patch(
        f"/api/v1/admin/users/{admin_id}/status",
        json={"is_active": False},
        headers=auth_headers(token),
    )

    assert response.status_code == 400


def test_admin_can_deactivate_one_of_two_active_admins(app, client):
    with app.app_context():
        create_user("admin1@example.test", role="admin")
        second_admin = create_user("admin2@example.test", role="admin")
        second_admin_id = second_admin.id

    token = get_token(client, "admin1@example.test")

    response = client.patch(
        f"/api/v1/admin/users/{second_admin_id}/status",
        json={"is_active": False},
        headers=auth_headers(token),
    )

    assert response.status_code == 200
    assert response.get_json()["user"]["is_active"] is False


def test_deactivated_admin_token_cannot_access_admin_api(app, client):
    with app.app_context():
        admin = create_user("admin@example.test", role="admin")
        admin_id = admin.id

    token = get_token(client, "admin@example.test")

    with app.app_context():
        admin = db.session.get(User, admin_id)
        admin.is_active = False
        db.session.commit()

    response = client.get(
        "/api/v1/admin/users",
        headers=auth_headers(token),
    )

    assert response.status_code == 401


def test_admin_can_list_users(app, client):
    with app.app_context():
        create_user("admin@example.test", role="admin")
        create_user("user1@example.test")
        create_user("user2@example.test")

    token = get_token(client, "admin@example.test")

    response = client.get(
        "/api/v1/admin/users",
        headers=auth_headers(token),
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["success"] is True
    assert len(data["users"]) == 3
    assert data["pagination"]["total_users"] == 3


def test_normal_user_cannot_change_account_status(app, client):
    with app.app_context():
        create_user()
        target = create_user("target@example.test")
        target_id = target.id

    token = get_token(client, "user@example.test")

    response = client.patch(
        f"/api/v1/admin/users/{target_id}/status",
        json={"is_active": False},
        headers=auth_headers(token),
    )

    assert response.status_code == 403
