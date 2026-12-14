
import io

import pytest

from backend.app import create_app
from backend.app.database.extensions import db
from backend.app.models import User, Dataset


@pytest.fixture
def app(tmp_path):
    test_app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
        "JWT_SECRET_KEY": "test-only-jwt-secret-key-at-least-32-bytes",
        "SECRET_KEY": "test-only-secret",
        "UPLOAD_FOLDER": str(tmp_path),
    })

    with test_app.app_context():
        db.create_all()
        yield test_app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


def create_user(client, email):
    client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "full_name": "Dataset Test User",
            "password": "StrongPassword123!",
        },
    )

    response = client.post(
        "/api/v1/auth/login",
        json={
            "email": email,
            "password": "StrongPassword123!",
        },
    )

    return response.get_json()["access_token"]


def upload_dataset(client, token, filename="data.csv"):
    return client.post(
        "/api/v1/datasets/upload",
        headers={"Authorization": f"Bearer {token}"},
        data={
            "file": (
                io.BytesIO(b"Time,Amount,Class\n1,100,0\n2,200,1\n"),
                filename,
            ),
        },
        content_type="multipart/form-data",
    )


def test_inspect_own_dataset(client):
    token = create_user(client, "owner@example.test")

    upload_response = upload_dataset(client, token)
    assert upload_response.status_code == 201

    dataset_id = upload_response.get_json()["dataset"]["id"]

    response = client.get(
        f"/api/v1/datasets/{dataset_id}",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200

    data = response.get_json()

    assert data["success"] is True
    assert data["dataset"]["original_filename"] == "data.csv"
    assert data["dataset"]["row_count"] == 2
    assert data["dataset"]["column_count"] == 3
    assert "stored_filename" not in data["dataset"]


def test_inspection_requires_authentication(client):
    response = client.get("/api/v1/datasets/1")

    assert response.status_code == 401


def test_user_cannot_inspect_another_users_dataset(client):
    owner_token = create_user(client, "owner@example.test")
    other_token = create_user(client, "other@example.test")

    upload_response = upload_dataset(client, owner_token)
    dataset_id = upload_response.get_json()["dataset"]["id"]

    response = client.get(
        f"/api/v1/datasets/{dataset_id}",
        headers={"Authorization": f"Bearer {other_token}"},
    )

    assert response.status_code == 404


def test_inspection_returns_404_for_missing_dataset(client):
    token = create_user(client, "missing@example.test")

    response = client.get(
        "/api/v1/datasets/99999",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 404


def test_inspection_returns_404_when_stored_file_missing(
    client,
    app,
    token=None,
):
    token = create_user(client, "missingfile@example.test")

    upload_response = upload_dataset(client, token)
    dataset_id = upload_response.get_json()["dataset"]["id"]

    with app.app_context():
        dataset = db.session.get(Dataset, dataset_id)

        from pathlib import Path
        stored_path = Path(app.config["UPLOAD_FOLDER"]) / dataset.stored_filename
        stored_path.unlink()

    response = client.get(
        f"/api/v1/datasets/{dataset_id}",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 404
