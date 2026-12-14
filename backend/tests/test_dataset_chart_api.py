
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
            "full_name": "Chart Test User",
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


def upload_dataset(client, token, content=None, filename="charts.csv"):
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


def get_charts(client, token, dataset_id):
    return client.get(
        f"/api/v1/datasets/{dataset_id}/charts",
        headers={"Authorization": f"Bearer {token}"},
    )


def test_chart_api_requires_authentication(client):
    response = client.get("/api/v1/datasets/1/charts")

    assert response.status_code == 401


def test_chart_api_returns_404_for_missing_dataset(client):
    token = create_user(client, "chartmissing@example.test")

    response = get_charts(client, token, 99999)

    assert response.status_code == 404


def test_user_cannot_access_another_users_charts(client):
    owner_token = create_user(client, "chartowner@example.test")
    other_token = create_user(client, "chartother@example.test")

    upload_response = upload_dataset(client, owner_token)
    dataset_id = upload_response.get_json()["dataset"]["id"]

    response = get_charts(client, other_token, dataset_id)

    assert response.status_code == 404


def test_successful_chart_generation(client):
    token = create_user(client, "chartsuccess@example.test")

    upload_response = upload_dataset(client, token)
    assert upload_response.status_code == 201

    dataset_id = upload_response.get_json()["dataset"]["id"]

    response = get_charts(client, token, dataset_id)

    assert response.status_code == 200

    data = response.get_json()

    assert data["success"] is True
    assert data["dataset_id"] == dataset_id

    charts = data["charts"]

    assert "missing_values" in charts
    assert "numeric_distributions" in charts
    assert "categorical_distributions" in charts
    assert "correlation_matrix" in charts

    assert len(charts["numeric_distributions"]) == 2
    assert len(charts["categorical_distributions"]) == 1


def test_chart_api_returns_404_when_stored_file_missing(client, app):
    token = create_user(client, "chartfilemissing@example.test")

    upload_response = upload_dataset(client, token)
    dataset_id = upload_response.get_json()["dataset"]["id"]

    with app.app_context():
        dataset = db.session.get(Dataset, dataset_id)

        stored_path = (
            Path(app.config["UPLOAD_FOLDER"])
            / dataset.stored_filename
        )

        stored_path.unlink()

    response = get_charts(client, token, dataset_id)

    assert response.status_code == 404


def test_chart_api_rejects_malformed_stored_csv(client, app):
    token = create_user(client, "chartmalformed@example.test")

    upload_response = upload_dataset(client, token)
    dataset_id = upload_response.get_json()["dataset"]["id"]

    with app.app_context():
        dataset = db.session.get(Dataset, dataset_id)

        stored_path = (
            Path(app.config["UPLOAD_FOLDER"])
            / dataset.stored_filename
        )

        stored_path.write_bytes(
            b"Name,Age\nAlice,20\nBob,25,Extra\n"
        )

    response = get_charts(client, token, dataset_id)

    assert response.status_code == 400


def test_chart_api_detects_dataset_metadata_mismatch(client, app):
    token = create_user(client, "chartmetadata@example.test")

    upload_response = upload_dataset(client, token)
    dataset_id = upload_response.get_json()["dataset"]["id"]

    with app.app_context():
        dataset = db.session.get(Dataset, dataset_id)

        stored_path = (
            Path(app.config["UPLOAD_FOLDER"])
            / dataset.stored_filename
        )

        stored_path.write_bytes(
            b"Age,Amount,Category\n"
            b"25,100,Food\n"
            b"30,200,Travel\n"
        )

    response = get_charts(client, token, dataset_id)

    assert response.status_code == 409


def test_chart_api_supports_categorical_only_dataset(client):
    token = create_user(client, "chartcategorical@example.test")

    content = (
        b"City,Category\n"
        b"Delhi,A\n"
        b"Mumbai,B\n"
        b"Delhi,A\n"
    )

    upload_response = upload_dataset(
        client,
        token,
        content=content,
        filename="categorical.csv",
    )

    assert upload_response.status_code == 201

    dataset_id = upload_response.get_json()["dataset"]["id"]

    response = get_charts(client, token, dataset_id)

    assert response.status_code == 200

    charts = response.get_json()["charts"]

    assert charts["numeric_distributions"] == []
    assert charts["correlation_matrix"]["columns"] == []
    assert charts["correlation_matrix"]["values"] == []
    assert len(charts["categorical_distributions"]) == 2
