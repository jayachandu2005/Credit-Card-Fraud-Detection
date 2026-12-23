import io
import secrets

import pytest

from backend.app import create_app
from backend.app.database.extensions import db
from backend.app.models import Dataset, Prediction, Report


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


def test_migrated_database_is_not_required_for_anonymous_workspaces(app):
    key = secrets.token_hex(32)
    response = app.test_client().post(
        "/api/v1/datasets/upload",
        headers={"X-Workspace-Key": key},
        data={
            "file": (
                io.BytesIO(b"Amount,Class\n10,0\n20,1\n"),
                "session.csv",
            ),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 201


def test_temporary_processing_does_not_create_persistent_records(app):
    client = app.test_client()
    headers = {"X-Workspace-Key": secrets.token_hex(32)}
    response = client.post(
        "/api/v1/datasets/upload",
        headers=headers,
        data={
            "file": (
                io.BytesIO(b"Amount,Class\n10,0\n20,1\n"),
                "session.csv",
            ),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 201
    with app.app_context():
        assert db.session.query(Dataset).count() == 0
        assert db.session.query(Prediction).count() == 0
        assert db.session.query(Report).count() == 0


def test_another_workspace_cannot_read_temporary_dataset(app):
    client = app.test_client()
    first_key = secrets.token_hex(32)
    upload = client.post(
        "/api/v1/datasets/upload",
        headers={"X-Workspace-Key": first_key},
        data={
            "file": (
                io.BytesIO(b"Amount,Class\n10,0\n20,1\n"),
                "session.csv",
            ),
        },
        content_type="multipart/form-data",
    )
    dataset_id = upload.get_json()["dataset"]["id"]

    response = client.get(
        f"/api/v1/datasets/{dataset_id}",
        headers={"X-Workspace-Key": secrets.token_hex(32)},
    )

    assert response.status_code == 404
