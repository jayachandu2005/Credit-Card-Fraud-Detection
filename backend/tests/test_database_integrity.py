import io
import secrets

import pytest

from backend.app import create_app
from backend.app.database.extensions import db
from backend.app.models import Dataset, Prediction


@pytest.fixture
def app():
    app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
    })
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


def _upload_headers():
    return {"X-Workspace-Key": secrets.token_hex(32)}


def test_dataset_upload_is_not_written_to_the_database(app):
    client = app.test_client()
    response = client.post(
        "/api/v1/datasets/upload",
        headers=_upload_headers(),
        data={
            "file": (
                io.BytesIO(b"Amount,Class\n10,0\n20,1\n"),
                "temporary.csv",
            ),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 201
    with app.app_context():
        assert db.session.query(Dataset).count() == 0
        assert db.session.query(Prediction).count() == 0


def test_legacy_records_are_not_needed_to_access_workspace_data(app):
    client = app.test_client()
    key = secrets.token_hex(32)
    headers = {"X-Workspace-Key": key}
    upload = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        data={
            "file": (
                io.BytesIO(b"Amount,Class\n10,0\n20,1\n"),
                "temporary.csv",
            ),
        },
        content_type="multipart/form-data",
    )
    dataset_id = upload.get_json()["dataset"]["id"]

    response = client.get(
        f"/api/v1/datasets/{dataset_id}",
        headers=headers,
    )

    assert response.status_code == 200
    assert response.get_json()["dataset"]["original_filename"] == "temporary.csv"


def test_workspace_content_is_not_shared_between_keys(app):
    client = app.test_client()
    first_headers = _upload_headers()
    second_headers = _upload_headers()
    upload = client.post(
        "/api/v1/datasets/upload",
        headers=first_headers,
        data={
            "file": (
                io.BytesIO(b"Amount,Class\n10,0\n20,1\n"),
                "temporary.csv",
            ),
        },
        content_type="multipart/form-data",
    )
    dataset_id = upload.get_json()["dataset"]["id"]

    response = client.get(
        f"/api/v1/datasets/{dataset_id}",
        headers=second_headers,
    )

    assert response.status_code == 404
    with app.app_context():
        assert db.session.query(Dataset).count() == 0
