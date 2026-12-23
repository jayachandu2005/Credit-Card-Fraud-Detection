import io
import secrets

import joblib
import numpy as np
import pytest

from backend.app import create_app


def classification_csv(row_count=40):
    rows = ["amount,transaction_type,fraud"]
    for index in range(row_count):
        fraud = index % 2
        rows.append(
            f"{1000 + index if fraud else 10 + index},"
            f"{'unusual' if fraud else 'normal'},{fraud}"
        )
    return ("\n".join(rows) + "\n").encode("utf-8")


class FakeAutoMLPipeline:
    def predict(self, frame):
        return np.array(["fraud"])

    def predict_proba(self, frame):
        return np.array([[0.1, 0.9]])


@pytest.fixture
def client(tmp_path):
    return create_app({
        "TESTING": True,
        "MODEL_FOLDER": str(tmp_path / "models"),
        "MAX_CONTENT_LENGTH": 1024 * 1024,
    }).test_client()


def headers(key=None):
    return {"X-Workspace-Key": key or secrets.token_hex(32)}


def upload_dataset(client, workspace_headers, content=None):
    if content is None:
        content = classification_csv()
    return client.post(
        "/api/v1/datasets/upload",
        headers=workspace_headers,
        data={"file": (io.BytesIO(content), "classification.csv")},
        content_type="multipart/form-data",
    )


def train_model(client, workspace_headers, dataset_id, content=None, **fields):
    if content is None:
        content = classification_csv()
    form = {
        "dataset_id": str(dataset_id),
        "target_column": "fraud",
        "task_type": "classification",
        **fields,
    }
    return client.post(
        "/api/v1/automl/train",
        headers=workspace_headers,
        data={
            **form,
            "file": (io.BytesIO(content), "classification.csv"),
        },
        content_type="multipart/form-data",
    )


def patch_training_service(monkeypatch, *, error=None):
    from backend.app.api.routes import automl

    artifact = io.BytesIO()
    joblib.dump(FakeAutoMLPipeline(), artifact)

    def fake_train(**kwargs):
        if error:
            raise error
        assert kwargs["persist_artifact"] is False
        return {
            "artifact_bytes": artifact.getvalue(),
            "model_name": "Temporary model",
            "algorithm": "Fake classifier",
            "task_type": kwargs["task_type"],
            "target_column": kwargs["target_column"],
            "metrics": {"accuracy": 0.9},
            "comparison": [],
            "training_rows": 28,
            "validation_rows": 6,
            "testing_rows": 6,
            "feature_count": 2,
        }

    monkeypatch.setattr(
        automl.AutoMLTrainingService,
        "train",
        staticmethod(fake_train),
    )


def test_automl_requires_workspace_key(client):
    response = client.post("/api/v1/automl/train", data={})

    assert response.status_code == 400


def test_automl_rejects_invalid_request_and_task_type(client):
    workspace_headers = headers()
    missing_target = client.post(
        "/api/v1/automl/train",
        headers=workspace_headers,
        data={
            "dataset_id": "1",
            "task_type": "classification",
        },
    )
    invalid_task = client.post(
        "/api/v1/automl/train",
        headers=workspace_headers,
        data={
            "dataset_id": "1",
            "target_column": "fraud",
            "task_type": "clustering",
        },
    )

    assert missing_target.status_code == 400
    assert invalid_task.status_code == 400


def test_automl_rejects_missing_or_other_workspace_dataset(client):
    first_headers = headers()
    upload = upload_dataset(client, first_headers)
    dataset_id = upload.get_json()["dataset"]["id"]

    missing = train_model(client, first_headers, 999)
    other_workspace = train_model(client, headers(), dataset_id)

    assert missing.status_code == 404
    assert other_workspace.status_code == 404


def test_automl_rejects_csv_that_does_not_match_analyzed_schema(client):
    workspace_headers = headers()
    upload = upload_dataset(client, workspace_headers)
    dataset_id = upload.get_json()["dataset"]["id"]
    changed_schema = b"amount,fraud\n10,0\n20,1\n"

    response = train_model(
        client,
        workspace_headers,
        dataset_id,
        content=changed_schema,
    )

    assert response.status_code == 409


def test_automl_models_are_temporary_and_workspace_scoped(
    client,
    monkeypatch,
    tmp_path,
):
    patch_training_service(monkeypatch)
    workspace_headers = headers()
    upload = upload_dataset(client, workspace_headers)
    dataset_id = upload.get_json()["dataset"]["id"]

    training = train_model(client, workspace_headers, dataset_id)

    assert training.status_code == 201
    payload = training.get_json()
    model = payload["model"]
    model_id = model["id"]
    assert model["dataset_id"] == dataset_id
    assert model["task_type"] == "classification"
    assert model["target_column"] == "fraud"
    assert model["status"] == "completed"
    assert "artifact_bytes" not in model
    assert "artifact_filename" not in model

    listing = client.get("/api/v1/automl/models", headers=workspace_headers)
    evaluation = client.get(
        f"/api/v1/automl/models/{model_id}/evaluate",
        headers=workspace_headers,
    )
    prediction = client.post(
        f"/api/v1/automl/models/{model_id}/predict",
        headers=workspace_headers,
        json={"features": {"amount": 10, "transaction_type": "normal"}},
    )
    download = client.get(
        f"/api/v1/automl/models/{model_id}/download",
        headers=workspace_headers,
    )

    assert listing.status_code == 200
    assert listing.get_json()["count"] == 1
    assert evaluation.get_json()["evaluation"]["test_metrics"]["accuracy"] == 0.9
    assert prediction.status_code == 200
    assert prediction.get_json()["prediction"] == "fraud"
    assert download.status_code == 200
    assert download.data
    assert not (tmp_path / "models").exists()

    other_headers = headers()
    other_list = client.get("/api/v1/automl/models", headers=other_headers)
    other_model = client.get(
        f"/api/v1/automl/models/{model_id}/evaluate",
        headers=other_headers,
    )
    assert other_list.get_json()["count"] == 0
    assert other_model.status_code == 404


def test_automl_training_errors_are_reported(client, monkeypatch):
    patch_training_service(monkeypatch, error=ValueError("invalid target"))
    workspace_headers = headers()
    upload = upload_dataset(client, workspace_headers)

    response = train_model(
        client,
        workspace_headers,
        upload.get_json()["dataset"]["id"],
    )

    assert response.status_code == 400
    assert "invalid target" in response.get_json()["message"]
