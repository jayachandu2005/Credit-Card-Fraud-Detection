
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
        "MAX_CONTENT_LENGTH": 1024 * 1024,
    })

    with test_app.app_context():
        db.create_all()

        yield test_app

        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def user_token(client):
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "upload@example.test",
            "full_name": "Upload User",
            "password": "StrongPassword123!",
        },
    )

    assert response.status_code == 201

    login = client.post(
        "/api/v1/auth/login",
        json={
            "email": "upload@example.test",
            "password": "StrongPassword123!",
        },
    )

    return login.get_json()["access_token"]


@pytest.fixture
def auth_headers(user_token):
    return {"Authorization": f"Bearer {user_token}"}


def upload(client, headers, filename="transactions.csv", content=None):
    if content is None:
        content = b"Time,Amount,Class\n1,100,0\n2,200,1\n"

    return client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        data={
            "file": (io.BytesIO(content), filename),
        },
        content_type="multipart/form-data",
    )


def test_upload_valid_csv(client, app, auth_headers):
    response = upload(client, auth_headers)

    assert response.status_code == 201

    data = response.get_json()
    dataset = data["dataset"]

    assert data["success"] is True
    assert dataset["original_filename"] == "transactions.csv"
    assert dataset["row_count"] == 2
    assert dataset["column_count"] == 3
    assert dataset["status"] == "uploaded"

    with app.app_context():
        saved = db.session.get(Dataset, dataset["id"])
        assert saved is not None
        assert saved.file_size_bytes > 0
        assert saved.stored_filename.endswith(".csv")


def test_upload_requires_authentication(client):
    response = upload(client, {})

    assert response.status_code == 401


def test_upload_rejects_non_csv(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        filename="transactions.xlsx",
    )

    assert response.status_code == 415


def test_upload_rejects_empty_file(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        content=b"",
    )

    assert response.status_code == 400


def test_upload_rejects_csv_without_data_rows(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        content=b"Time,Amount,Class\n",
    )

    assert response.status_code == 400


def test_upload_rejects_duplicate_headers(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        content=b"Time,Amount,Amount\n1,100,200\n",
    )

    assert response.status_code == 400


def test_upload_rejects_inconsistent_rows(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        content=b"Time,Amount,Class\n1,100\n",
    )

    assert response.status_code == 400


def test_upload_rejects_malformed_csv(client, auth_headers):
    response = upload(
        client,
        auth_headers,
        content=b'Time,Amount\n1,"unterminated\n',
    )

    assert response.status_code == 400


def test_upload_uses_unique_storage_names(client, app, auth_headers):
    first = upload(client, auth_headers, filename="same.csv")
    second = upload(client, auth_headers, filename="same.csv")

    assert first.status_code == 201
    assert second.status_code == 201

    first_name = first.get_json()["dataset"]["id"]
    second_name = second.get_json()["dataset"]["id"]

    assert first_name != second_name

    with app.app_context():
        datasets = Dataset.query.order_by(Dataset.id).all()

        assert len(datasets) == 2
        assert datasets[0].stored_filename != datasets[1].stored_filename


def test_upload_does_not_expose_storage_filename(client, auth_headers):
    response = upload(client, auth_headers)

    assert response.status_code == 201

    dataset = response.get_json()["dataset"]

    assert "stored_filename" not in dataset
    assert "owner_id" not in dataset


def test_upload_rejects_missing_file(client, auth_headers):
    response = client.post(
        "/api/v1/datasets/upload",
        headers=auth_headers,
        data={},
    )

    assert response.status_code == 400


def test_upload_rejects_oversized_request(client, auth_headers):
    content = b"Time,Amount\n" + b"1,100\n" * 200000

    response = client.post(
        "/api/v1/datasets/upload",
        headers=auth_headers,
        data={
            "file": (io.BytesIO(content), "large.csv"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 413


def test_upload_assigns_dataset_to_authenticated_user(app, client, auth_headers):
    response = upload(client, auth_headers)

    assert response.status_code == 201

    dataset_id = response.get_json()["dataset"]["id"]

    with app.app_context():
        dataset = db.session.get(Dataset, dataset_id)

        assert dataset is not None
        assert dataset.owner.email == "upload@example.test"


def test_invalid_utf8_csv_returns_400(client, auth_headers, app):
    response = client.post(
        "/api/v1/datasets/upload",
        headers=auth_headers,
        data={
            "file": (
                io.BytesIO(b"\xff\xfe\xfa"),
                "invalid.csv",
            )
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert response.get_json()["success"] is False


def test_upload_directory_creation_failure_returns_json_error(
    client, auth_headers, app, tmp_path, monkeypatch
):
    from pathlib import Path

    blocking_file = tmp_path / "not_a_directory"
    blocking_file.write_text("blocking file")

    app.config["UPLOAD_FOLDER"] = str(blocking_file / "uploads")

    response = client.post(
        "/api/v1/datasets/upload",
        headers=auth_headers,
        data={
            "file": (
                io.BytesIO(b"Time,Amount\n1,100\n"),
                "test.csv",
            )
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 500
    assert response.is_json
    assert response.get_json()["success"] is False
