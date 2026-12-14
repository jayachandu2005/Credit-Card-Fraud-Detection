import csv
from pathlib import Path

import pytest
from flask_jwt_extended import create_access_token

from backend.app import create_app
from backend.app.database.extensions import db
from backend.app.models import AutoMLModel, Dataset, User


@pytest.fixture()
def app(tmp_path):
    test_app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
        "JWT_SECRET_KEY": "test-only-jwt-secret-key-at-least-32-bytes",
        "SECRET_KEY": "test-only-secret",
        "UPLOAD_FOLDER": str(tmp_path / "uploads"),
        "MODEL_FOLDER": str(tmp_path / "models"),
        "MAX_CONTENT_LENGTH": 1024 * 1024,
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


def create_user(email):
    user = User(
        email=email,
        full_name="AutoML Test User",
        role="user",
        is_active=True,
    )
    user.set_password("TestPassword123!")
    db.session.add(user)
    db.session.commit()
    return user


def get_token(app, user_id):
    with app.app_context():
        return create_access_token(identity=str(user_id))


def create_classification_csv(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["amount", "transaction_type", "fraud"])

        for index in range(200):
            fraud = 1 if index % 2 == 0 else 0
            amount = 900 + index if fraud else 10 + index
            transaction_type = "unusual" if fraud else "normal"

            writer.writerow([
                amount,
                transaction_type,
                fraud,
            ])

    return path


def create_dataset(app, user_id, filename="classification.csv"):
    upload_folder = Path(app.config["UPLOAD_FOLDER"])
    file_path = create_classification_csv(
        upload_folder / filename
    )

    dataset = Dataset(
        owner_id=user_id,
        original_filename=filename,
        stored_filename=filename,
        file_format="csv",
        file_size_bytes=file_path.stat().st_size,
        row_count=200,
        column_count=3,
        status="uploaded",
        dataset_type="general",
    )

    with app.app_context():
        db.session.add(dataset)
        db.session.commit()
        dataset_id = dataset.id

    return dataset_id, file_path


def auth_headers(app, user_id):
    token = get_token(app, user_id)
    return {"Authorization": f"Bearer {token}"}


def test_automl_training_requires_authentication(client):
    response = client.post(
        "/api/v1/automl/train",
        json={
            "dataset_id": 1,
            "target_column": "fraud",
            "task_type": "classification",
        },
    )

    assert response.status_code == 401


def test_automl_training_rejects_invalid_request(client, app):
    with app.app_context():
        user = create_user("invalid-request@example.test")
        user_id = user.id

    headers = auth_headers(app, user_id)

    response = client.post(
        "/api/v1/automl/train",
        headers=headers,
        json={
            "dataset_id": 1,
            "target_column": "fraud",
        },
    )

    assert response.status_code == 400


def test_automl_training_rejects_invalid_task_type(client, app):
    with app.app_context():
        user = create_user("invalid-task@example.test")
        user_id = user.id

    response = client.post(
        "/api/v1/automl/train",
        headers=auth_headers(app, user_id),
        json={
            "dataset_id": 1,
            "target_column": "fraud",
            "task_type": "clustering",
        },
    )

    assert response.status_code == 400


def test_automl_training_rejects_missing_dataset(client, app):
    with app.app_context():
        user = create_user("missing-dataset@example.test")
        user_id = user.id

    response = client.post(
        "/api/v1/automl/train",
        headers=auth_headers(app, user_id),
        json={
            "dataset_id": 999,
            "target_column": "fraud",
            "task_type": "classification",
        },
    )

    assert response.status_code == 404


def test_automl_training_enforces_dataset_ownership(client, app):
    with app.app_context():
        owner = create_user("dataset-owner@example.test")
        another_user = create_user("another-user@example.test")
        owner_id = owner.id
        another_user_id = another_user.id

    dataset_id, _ = create_dataset(app, owner_id)

    response = client.post(
        "/api/v1/automl/train",
        headers=auth_headers(app, another_user_id),
        json={
            "dataset_id": dataset_id,
            "target_column": "fraud",
            "task_type": "classification",
        },
    )

    assert response.status_code == 404


def test_automl_training_detects_missing_dataset_file(client, app):
    with app.app_context():
        user = create_user("missing-file@example.test")
        user_id = user.id

    dataset_id, file_path = create_dataset(app, user_id)
    file_path.unlink()

    response = client.post(
        "/api/v1/automl/train",
        headers=auth_headers(app, user_id),
        json={
            "dataset_id": dataset_id,
            "target_column": "fraud",
            "task_type": "classification",
        },
    )

    assert response.status_code == 404


def test_automl_training_detects_metadata_mismatch(client, app):
    with app.app_context():
        user = create_user("metadata@example.test")
        user_id = user.id

    dataset_id, _ = create_dataset(app, user_id)

    with app.app_context():
        dataset = db.session.get(Dataset, dataset_id)
        dataset.row_count = 500
        db.session.commit()

    response = client.post(
        "/api/v1/automl/train",
        headers=auth_headers(app, user_id),
        json={
            "dataset_id": dataset_id,
            "target_column": "fraud",
            "task_type": "classification",
        },
    )

    assert response.status_code == 409


def test_automl_training_and_model_endpoints(client, app):
    with app.app_context():
        user = create_user("training@example.test")
        user_id = user.id

    dataset_id, _ = create_dataset(app, user_id)

    headers = auth_headers(app, user_id)

    training_response = client.post(
        "/api/v1/automl/train",
        headers=headers,
        json={
            "dataset_id": dataset_id,
            "target_column": "fraud",
            "task_type": "classification",
        },
    )

    print("AUTOML TRAINING RESPONSE:", training_response.get_json())
    assert training_response.status_code == 201


    training_data = training_response.get_json()
    assert training_data["success"] is True

    model_data = training_data["model"]
    model_id = model_data["id"]

    assert model_data["dataset_id"] == dataset_id
    assert model_data["task_type"] == "classification"
    assert model_data["target_column"] == "fraud"
    assert model_data["status"] == "completed"

    assert "artifact_filename" not in model_data
    assert "test_metrics" in model_data["metrics"]
    assert "comparison" in model_data["metrics"]

    with app.app_context():
        model = db.session.get(AutoMLModel, model_id)
        assert model is not None
        assert model.owner_id == user_id

        artifact_path = (
            Path(app.config["MODEL_FOLDER"])
            / model.artifact_filename
        )
        assert artifact_path.is_file()

        dataset = db.session.get(Dataset, dataset_id)
        assert dataset.target_column == "fraud"
        assert dataset.task_type == "classification"

    list_response = client.get(
        "/api/v1/automl/models",
        headers=headers,
    )

    assert list_response.status_code == 200
    assert list_response.get_json()["count"] == 1
    assert list_response.get_json()["models"][0]["id"] == model_id

    evaluation_response = client.get(
        f"/api/v1/automl/models/{model_id}/evaluate",
        headers=headers,
    )

    assert evaluation_response.status_code == 200
    assert evaluation_response.get_json()["success"] is True
    assert "test_metrics" in evaluation_response.get_json()["evaluation"]

    download_response = client.get(
        f"/api/v1/automl/models/{model_id}/download",
        headers=headers,
    )

    assert download_response.status_code == 200
    assert len(download_response.data) > 0
    assert "attachment" in download_response.headers["Content-Disposition"]


def test_automl_models_are_private_to_each_user(client, app):
    with app.app_context():
        owner = create_user("private-owner@example.test")
        another_user = create_user("private-viewer@example.test")
        owner_id = owner.id
        another_user_id = another_user.id

    dataset_id, _ = create_dataset(app, owner_id)

    owner_headers = auth_headers(app, owner_id)

    training_response = client.post(
        "/api/v1/automl/train",
        headers=owner_headers,
        json={
            "dataset_id": dataset_id,
            "target_column": "fraud",
            "task_type": "classification",
        },
    )

    assert training_response.status_code == 201
    model_id = training_response.get_json()["model"]["id"]

    other_headers = auth_headers(app, another_user_id)

    list_response = client.get(
        "/api/v1/automl/models",
        headers=other_headers,
    )

    assert list_response.status_code == 200
    assert list_response.get_json()["count"] == 0

    evaluation_response = client.get(
        f"/api/v1/automl/models/{model_id}/evaluate",
        headers=other_headers,
    )

    assert evaluation_response.status_code == 404

    download_response = client.get(
        f"/api/v1/automl/models/{model_id}/download",
        headers=other_headers,
    )

    assert download_response.status_code == 404


def test_inactive_user_cannot_use_automl(client, app):
    with app.app_context():
        user = User(
            email="inactive-automl@example.test",
            full_name="Inactive User",
            role="user",
            is_active=False,
        )
        user.set_password("TestPassword123!")
        db.session.add(user)
        db.session.commit()
        user_id = user.id

    response = client.get(
        "/api/v1/automl/models",
        headers=auth_headers(app, user_id),
    )

    assert response.status_code == 401
