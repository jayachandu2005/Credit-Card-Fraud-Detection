
import io
from pathlib import Path

import pytest

from backend.app import create_app
from backend.app.database.extensions import db
from backend.app.models import Dataset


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
            "full_name": "Analysis Test User",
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


def upload_dataset(client, token, content=None, filename="analysis.csv"):
    if content is None:
        content = (
            b"Age,Amount,Category\n"
            b"25,100,Food\n"
            b"30,200,Travel\n"
            b"35,300,Food\n"
        )

    return client.post(
        "/api/v1/datasets/upload",
        headers={"Authorization": f"Bearer {token}"},
        data={
            "file": (io.BytesIO(content), filename),
        },
        content_type="multipart/form-data",
    )


def analyze(client, token, dataset_id):
    return client.post(
        f"/api/v1/datasets/{dataset_id}/analyze",
        headers={"Authorization": f"Bearer {token}"},
    )


def test_analysis_requires_authentication(client):
    response = client.post("/api/v1/datasets/1/analyze")

    assert response.status_code == 401


def test_analysis_returns_404_for_missing_dataset(client):
    token = create_user(client, "missing@example.test")

    response = analyze(client, token, 99999)

    assert response.status_code == 404


def test_user_cannot_analyze_another_users_dataset(client):
    owner_token = create_user(client, "owner@example.test")
    other_token = create_user(client, "other@example.test")

    upload_response = upload_dataset(client, owner_token)
    dataset_id = upload_response.get_json()["dataset"]["id"]

    response = analyze(client, other_token, dataset_id)

    assert response.status_code == 404


def test_successful_dataset_analysis(client, app):
    token = create_user(client, "success@example.test")

    upload_response = upload_dataset(client, token)
    assert upload_response.status_code == 201

    dataset_id = upload_response.get_json()["dataset"]["id"]

    response = analyze(client, token, dataset_id)

    assert response.status_code == 200

    data = response.get_json()

    assert data["success"] is True
    assert data["dataset_id"] == dataset_id

    summary = data["analysis"]["summary"]

    assert summary["row_count"] == 3
    assert summary["column_count"] == 3
    assert summary["numeric_columns"] == 2
    assert summary["categorical_columns"] == 1

    assert data["analysis"]["numeric_columns"] == [
        "Age",
        "Amount",
    ]

    assert data["analysis"]["categorical_columns"] == [
        "Category",
    ]

    with app.app_context():
        dataset = db.session.get(Dataset, dataset_id)

        assert dataset.status == "ready"
        assert dataset.analysis_metadata is not None
        assert dataset.analysis_metadata["summary"]["row_count"] == 3


def test_analysis_returns_404_when_stored_file_missing(client, app):
    token = create_user(client, "missingfile@example.test")

    upload_response = upload_dataset(client, token)
    dataset_id = upload_response.get_json()["dataset"]["id"]

    with app.app_context():
        dataset = db.session.get(Dataset, dataset_id)

        stored_path = (
            Path(app.config["UPLOAD_FOLDER"])
            / dataset.stored_filename
        )

        stored_path.unlink()

    response = analyze(client, token, dataset_id)

    assert response.status_code == 404


def test_analysis_rejects_malformed_csv(client, app):
    token = create_user(client, "malformed@example.test")

    upload_response = upload_dataset(
        client,
        token,
        content=b"Name,Age\nAlice,20\nBob,25,Extra\n",
    )

    assert upload_response.status_code == 400


def test_analysis_metadata_is_persisted(client, app):
    token = create_user(client, "persist@example.test")

    upload_response = upload_dataset(client, token)
    dataset_id = upload_response.get_json()["dataset"]["id"]

    response = analyze(client, token, dataset_id)

    assert response.status_code == 200

    with app.app_context():
        dataset = db.session.get(Dataset, dataset_id)

        assert dataset.analysis_metadata is not None
        assert dataset.analysis_metadata["columns"][0]["name"] == "Age"
        assert dataset.status == "ready"


def test_repeated_analysis_is_supported(client):
    token = create_user(client, "repeat@example.test")

    upload_response = upload_dataset(client, token)
    dataset_id = upload_response.get_json()["dataset"]["id"]

    first_response = analyze(client, token, dataset_id)
    second_response = analyze(client, token, dataset_id)

    assert first_response.status_code == 200
    assert second_response.status_code == 200

    assert (
        first_response.get_json()["analysis"]
        == second_response.get_json()["analysis"]
    )
