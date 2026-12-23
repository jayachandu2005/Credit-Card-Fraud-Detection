import io
import secrets

import pytest

from backend.app import create_app
from backend.app.database.extensions import db
from backend.app.models import Dataset
from backend.tests.workspace_helpers import upload_csv


@pytest.fixture
def app(tmp_path):
    app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
        "UPLOAD_FOLDER": str(tmp_path),
        "MAX_CONTENT_LENGTH": 1024 * 1024,
    })
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def workspace_headers():
    return {"X-Workspace-Key": secrets.token_hex(32)}


def test_upload_analyzes_csv_in_temporary_workspace(app, client, workspace_headers):
    response = upload_csv(client, workspace_headers)

    assert response.status_code == 201
    payload = response.get_json()
    dataset = payload["dataset"]
    assert payload["success"] is True
    assert "deleted" in payload["message"]
    assert dataset["original_filename"] == "dataset.csv"
    assert dataset["row_count"] == 3
    assert dataset["column_count"] == 3
    assert dataset["status"] == "ready"
    assert "stored_filename" not in dataset
    with app.app_context():
        assert db.session.query(Dataset).count() == 0


def test_upload_requires_workspace_key(client):
    response = upload_csv(client, {})

    assert response.status_code == 400
    assert "workspace key" in response.get_json()["message"].lower()


def test_upload_rejects_non_csv(client, workspace_headers):
    response = upload_csv(client, workspace_headers, filename="transactions.xlsx")

    assert response.status_code == 415


def test_upload_rejects_empty_file(client, workspace_headers):
    response = upload_csv(client, workspace_headers, content=b"")

    assert response.status_code == 400


def test_upload_rejects_csv_without_data_rows(client, workspace_headers):
    response = upload_csv(
        client,
        workspace_headers,
        content=b"Time,Amount,Class\n",
    )

    assert response.status_code == 400


@pytest.mark.parametrize(
    "content",
    [
        b"Time,Amount,Amount\n1,100,200\n",
        b"Time,Amount,Class\n1,100\n",
        b'Time,Amount\n1,"unterminated\n',
        b"\xff\xfe\xfa",
    ],
)
def test_upload_rejects_invalid_csv(client, workspace_headers, content):
    response = upload_csv(client, workspace_headers, content=content)

    assert response.status_code == 400
    assert response.get_json()["success"] is False


def test_upload_ids_are_unique_and_history_is_workspace_scoped(
    client,
    workspace_headers,
):
    first = upload_csv(client, workspace_headers, filename="same.csv")
    second = upload_csv(client, workspace_headers, filename="same.csv")

    assert first.status_code == 201
    assert second.status_code == 201
    assert first.get_json()["dataset"]["id"] != second.get_json()["dataset"]["id"]
    history = client.get(
        "/api/v1/datasets/history",
        headers=workspace_headers,
    )
    assert len(history.get_json()["datasets"]) == 2

    another_workspace = {"X-Workspace-Key": secrets.token_hex(32)}
    isolated_history = client.get(
        "/api/v1/datasets/history",
        headers=another_workspace,
    )
    assert isolated_history.get_json()["datasets"] == []


def test_upload_rejects_missing_file(client, workspace_headers):
    response = client.post(
        "/api/v1/datasets/upload",
        headers=workspace_headers,
        data={},
    )

    assert response.status_code == 400


def test_upload_rejects_oversized_request(client, workspace_headers):
    content = b"Time,Amount\n" + b"1,100\n" * 200000
    response = client.post(
        "/api/v1/datasets/upload",
        headers=workspace_headers,
        data={"file": (io.BytesIO(content), "large.csv")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 413


def test_upload_does_not_depend_on_persistent_upload_directory(
    client,
    app,
    workspace_headers,
    tmp_path,
):
    blocking_file = tmp_path / "not_a_directory"
    blocking_file.write_text("blocker", encoding="utf-8")
    app.config["UPLOAD_FOLDER"] = str(blocking_file / "uploads")

    response = upload_csv(client, workspace_headers)

    assert response.status_code == 201
    assert blocking_file.read_text(encoding="utf-8") == "blocker"
