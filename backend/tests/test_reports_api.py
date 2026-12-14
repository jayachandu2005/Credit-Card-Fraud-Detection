
import io
from pathlib import Path

import pytest

from backend.app import create_app
from backend.app.database.extensions import db
from backend.app.models import AutoMLModel, Dataset, Report


@pytest.fixture
def app(tmp_path):
    test_app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
        "JWT_SECRET_KEY": "test-only-jwt-secret-key-at-least-32-bytes",
        "SECRET_KEY": "test-only-secret",
        "UPLOAD_FOLDER": str(tmp_path / "uploads"),
        "REPORT_FOLDER": str(tmp_path / "reports"),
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
            "full_name": "Report Test User",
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


def auth(token):
    return {"Authorization": f"Bearer {token}"}


def upload_and_analyze(client, token):
    upload = client.post(
        "/api/v1/datasets/upload",
        headers=auth(token),
        data={
            "file": (
                io.BytesIO(
                    b"Age,Amount,Category\n"
                    b"25,100,Food\n"
                    b"30,200,Travel\n"
                    b"35,300,Food\n"
                ),
                "report_test.csv",
            )
        },
        content_type="multipart/form-data",
    )

    assert upload.status_code == 201

    dataset_id = upload.get_json()["dataset"]["id"]

    analysis = client.post(
        f"/api/v1/datasets/{dataset_id}/analyze",
        headers=auth(token),
    )

    assert analysis.status_code == 200
    return dataset_id


def create_automl_model(dataset_id, user_id):
    model = AutoMLModel(
        owner_id=user_id,
        dataset_id=dataset_id,
        model_name="Report Test Model",
        algorithm="RandomForest",
        task_type="classification",
        target_column="Class",
        artifact_filename=(
            f"automl_user_{user_id}_dataset_{dataset_id}_test.joblib"
        ),
        status="completed",
        metrics={
            "test_metrics": {
                "accuracy": 0.98,
                "precision": 0.95,
                "recall": 0.90,
                "f1_score": 0.92,
                "roc_auc": 0.97,
            },
            "comparison": [],
            "training_rows": 60,
            "validation_rows": 20,
            "testing_rows": 20,
            "feature_count": 3,
        },
    )

    db.session.add(model)
    db.session.commit()
    return model.id


def test_report_generation_requires_authentication(client):
    response = client.post(
        "/api/v1/reports/generate",
        json={"dataset_id": 1},
    )

    assert response.status_code == 401


def test_dataset_report_generation(client, app):
    token = create_user(client, "dataset_report@example.test")
    dataset_id = upload_and_analyze(client, token)

    response = client.post(
        "/api/v1/reports/generate",
        headers=auth(token),
        json={"dataset_id": dataset_id},
    )

    assert response.status_code == 201

    report_data = response.get_json()["report"]

    assert report_data["report_type"] == "dataset_analysis"
    assert report_data["status"] == "completed"

    with app.app_context():
        report = db.session.get(Report, report_data["id"])
        pdf_path = Path(app.config["REPORT_FOLDER"]) / report.filename

        assert pdf_path.is_file()
        assert pdf_path.read_bytes().startswith(b"%PDF")


def test_automl_report_generation(client, app):
    token = create_user(client, "automl_report@example.test")
    dataset_id = upload_and_analyze(client, token)

    with app.app_context():
        user_id = 1
        model_id = create_automl_model(dataset_id, user_id)

    response = client.post(
        "/api/v1/reports/generate",
        headers=auth(token),
        json={"automl_model_id": model_id},
    )

    assert response.status_code == 201

    report_data = response.get_json()["report"]

    assert report_data["report_type"] == "automl_evaluation"
    assert report_data["status"] == "completed"

    with app.app_context():
        report = db.session.get(Report, report_data["id"])
        pdf_path = Path(app.config["REPORT_FOLDER"]) / report.filename

        assert pdf_path.is_file()
        assert pdf_path.read_bytes().startswith(b"%PDF")


def test_report_requires_exactly_one_source(client):
    token = create_user(client, "source_validation@example.test")

    response = client.post(
        "/api/v1/reports/generate",
        headers=auth(token),
        json={},
    )

    assert response.status_code == 400

    response = client.post(
        "/api/v1/reports/generate",
        headers=auth(token),
        json={
            "dataset_id": 1,
            "automl_model_id": 1,
        },
    )

    assert response.status_code == 400


def test_user_cannot_generate_report_for_another_users_dataset(client):
    owner_token = create_user(client, "report_owner@example.test")
    other_token = create_user(client, "report_other@example.test")

    dataset_id = upload_and_analyze(client, owner_token)

    response = client.post(
        "/api/v1/reports/generate",
        headers=auth(other_token),
        json={"dataset_id": dataset_id},
    )

    assert response.status_code == 404


def test_user_cannot_access_another_users_report(client):
    owner_token = create_user(client, "report_access_owner@example.test")
    other_token = create_user(client, "report_access_other@example.test")

    dataset_id = upload_and_analyze(client, owner_token)

    generated = client.post(
        "/api/v1/reports/generate",
        headers=auth(owner_token),
        json={"dataset_id": dataset_id},
    )

    report_id = generated.get_json()["report"]["id"]

    response = client.get(
        f"/api/v1/reports/{report_id}",
        headers=auth(other_token),
    )

    assert response.status_code == 404


def test_report_list_and_details(client):
    token = create_user(client, "report_list@example.test")
    dataset_id = upload_and_analyze(client, token)

    generated = client.post(
        "/api/v1/reports/generate",
        headers=auth(token),
        json={"dataset_id": dataset_id},
    )

    report_id = generated.get_json()["report"]["id"]

    listing = client.get(
        "/api/v1/reports",
        headers=auth(token),
    )

    assert listing.status_code == 200
    assert listing.get_json()["count"] == 1

    details = client.get(
        f"/api/v1/reports/{report_id}",
        headers=auth(token),
    )

    assert details.status_code == 200
    assert details.get_json()["report"]["id"] == report_id


def test_report_pdf_download(client):
    token = create_user(client, "report_download@example.test")
    dataset_id = upload_and_analyze(client, token)

    generated = client.post(
        "/api/v1/reports/generate",
        headers=auth(token),
        json={"dataset_id": dataset_id},
    )

    report_id = generated.get_json()["report"]["id"]

    response = client.get(
        f"/api/v1/reports/{report_id}/download",
        headers=auth(token),
    )

    assert response.status_code == 200
    assert response.mimetype == "application/pdf"
    assert response.data.startswith(b"%PDF")


def test_report_download_returns_404_for_missing_file(client, app):
    token = create_user(client, "report_missing_file@example.test")
    dataset_id = upload_and_analyze(client, token)

    generated = client.post(
        "/api/v1/reports/generate",
        headers=auth(token),
        json={"dataset_id": dataset_id},
    )

    report_id = generated.get_json()["report"]["id"]

    with app.app_context():
        report = db.session.get(Report, report_id)
        (Path(app.config["REPORT_FOLDER"]) / report.filename).unlink()

    response = client.get(
        f"/api/v1/reports/{report_id}/download",
        headers=auth(token),
    )

    assert response.status_code == 404




def test_user_cannot_download_another_users_report(client):
    owner_token = create_user(client, "download_owner@example.test")
    other_token = create_user(client, "download_other@example.test")

    dataset_id = upload_and_analyze(client, owner_token)

    generated = client.post(
        "/api/v1/reports/generate",
        headers=auth(owner_token),
        json={"dataset_id": dataset_id},
    )

    assert generated.status_code == 201
    report_id = generated.get_json()["report"]["id"]

    response = client.get(
        f"/api/v1/reports/{report_id}/download",
        headers=auth(other_token),
    )

    assert response.status_code == 404