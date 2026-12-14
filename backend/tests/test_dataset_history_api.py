
import io

import pytest

from backend.app import create_app
from backend.app.database.extensions import db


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
            "full_name": "Dataset History User",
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

    assert response.status_code == 200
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


def history_request(client, token, query=""):
    return client.get(
        f"/api/v1/datasets/history{query}",
        headers={"Authorization": f"Bearer {token}"},
    )


def test_dataset_history_requires_authentication(client):
    response = client.get("/api/v1/datasets/history")

    assert response.status_code == 401


def test_empty_dataset_history(client):
    token = create_user(client, "empty@example.test")

    response = history_request(client, token)

    assert response.status_code == 200

    data = response.get_json()

    assert data["success"] is True
    assert data["datasets"] == []
    assert data["pagination"]["total_records"] == 0
    assert data["pagination"]["total_pages"] == 0


def test_dataset_history_returns_uploaded_datasets(client):
    token = create_user(client, "owner@example.test")

    first = upload_dataset(client, token, "first.csv")
    second = upload_dataset(client, token, "second.csv")

    assert first.status_code == 201
    assert second.status_code == 201

    response = history_request(client, token)

    assert response.status_code == 200

    data = response.get_json()

    assert data["success"] is True
    assert len(data["datasets"]) == 2
    assert data["pagination"]["total_records"] == 2

    filenames = [
        dataset["original_filename"]
        for dataset in data["datasets"]
    ]

    assert set(filenames) == {"first.csv", "second.csv"}


def test_dataset_history_is_isolated_between_users(client):
    owner_token = create_user(client, "owner@example.test")
    other_token = create_user(client, "other@example.test")

    upload_response = upload_dataset(client, owner_token)
    assert upload_response.status_code == 201

    response = history_request(client, other_token)

    assert response.status_code == 200
    assert response.get_json()["datasets"] == []
    assert response.get_json()["pagination"]["total_records"] == 0


def test_dataset_history_pagination(client):
    token = create_user(client, "pagination@example.test")

    for index in range(3):
        response = upload_dataset(
            client,
            token,
            f"dataset_{index}.csv",
        )
        assert response.status_code == 201

    response = history_request(
        client,
        token,
        "?page=1&per_page=2",
    )

    assert response.status_code == 200

    data = response.get_json()

    assert len(data["datasets"]) == 2
    assert data["pagination"]["page"] == 1
    assert data["pagination"]["per_page"] == 2
    assert data["pagination"]["total_records"] == 3
    assert data["pagination"]["total_pages"] == 2

    second_page = history_request(
        client,
        token,
        "?page=2&per_page=2",
    )

    assert second_page.status_code == 200
    assert len(second_page.get_json()["datasets"]) == 1


@pytest.mark.parametrize(
    "query",
    [
        "?page=abc",
        "?page=0",
        "?page=-1",
        "?per_page=abc",
        "?per_page=0",
        "?per_page=101",
        "?per_page=-1",
    ],
)
def test_invalid_dataset_history_pagination(client, query):
    token = create_user(client, "invalid@example.test")

    response = history_request(client, token, query)

    assert response.status_code == 400


def test_dataset_history_does_not_expose_internal_fields(client):
    token = create_user(client, "safe@example.test")

    upload_response = upload_dataset(client, token)
    assert upload_response.status_code == 201

    response = history_request(client, token)

    assert response.status_code == 200

    dataset = response.get_json()["datasets"][0]

    assert "stored_filename" not in dataset
    assert "analysis_metadata" not in dataset
