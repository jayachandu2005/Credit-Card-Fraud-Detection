import io
import json
import logging
import secrets
from datetime import datetime, timezone

import joblib
import pandas as pd
from flask import Blueprint, g, jsonify, request, send_file

from backend.app.services.automl.training_service import AutoMLTrainingService
from backend.app.services.workspace_store import (
    WorkspaceLimitError,
    workspace_store,
)


logger = logging.getLogger(__name__)
automl_bp = Blueprint("automl", __name__)
MAX_DATASET_BYTES = 20 * 1024 * 1024


def error_response(message, status_code):
    return jsonify({"success": False, "message": message}), status_code


def _public_model(model):
    return {
        key: value
        for key, value in model.items()
        if key != "artifact_bytes"
    }


def _get_model(model_id):
    return g.workspace.data["models"].get(str(model_id))


@automl_bp.post("/automl/train")
def train_automl_model():
    dataset_id_value = request.form.get("dataset_id", "")
    target_column = request.form.get("target_column", "")
    task_type = request.form.get("task_type", "")
    uploaded_file = request.files.get("file")

    try:
        dataset_id = int(dataset_id_value)
    except (TypeError, ValueError):
        return error_response("A valid dataset_id is required.", 400)
    if dataset_id <= 0:
        return error_response("A valid dataset_id is required.", 400)
    if not target_column.strip():
        return error_response("A target column is required.", 400)
    if task_type not in {"classification", "regression"}:
        return error_response(
            "Task type must be classification or regression.",
            400,
        )
    if uploaded_file is None:
        return error_response(
            "Re-select the analyzed CSV to train a temporary model.",
            400,
        )

    dataset = g.workspace.data["datasets"].get(str(dataset_id))
    if not dataset:
        return error_response("Dataset not found in this temporary workspace.", 404)

    contents = uploaded_file.read(MAX_DATASET_BYTES + 1)
    if len(contents) > MAX_DATASET_BYTES:
        return error_response("CSV exceeds the 20 MB upload limit.", 413)
    try:
        dataframe = pd.read_csv(io.BytesIO(contents), encoding="utf-8-sig")
    except (
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        UnicodeDecodeError,
    ):
        return error_response("CSV is invalid or malformed.", 400)
    if (
        len(dataframe) != dataset["row_count"]
        or len(dataframe.columns) != dataset["column_count"]
        or list(map(str, dataframe.columns))
        != dataset["preview"]["columns"]
    ):
        return error_response(
            "The selected CSV does not match the analyzed dataset schema.",
            409,
        )

    try:
        result = AutoMLTrainingService.train(
            file_path=dataframe,
            target_column=target_column,
            task_type=task_type,
            dataset_id=dataset_id,
            persist_artifact=False,
        )
        artifact_bytes = result.pop("artifact_bytes")
        if not isinstance(artifact_bytes, bytes) or not artifact_bytes:
            raise ValueError("AutoML did not return an in-memory model artifact.")

        models = g.workspace.data["models"]
        model_id = max((int(value) for value in models), default=0) + 1
        model = {
            "id": model_id,
            "dataset_id": dataset_id,
            "model_name": result["model_name"],
            "algorithm": result["algorithm"],
            "task_type": result["task_type"],
            "target_column": result["target_column"],
            "status": "completed",
            "metrics": {
                "test_metrics": result["metrics"],
                "comparison": result["comparison"],
                "training_rows": result["training_rows"],
                "validation_rows": result["validation_rows"],
                "testing_rows": result["testing_rows"],
                "feature_count": result["feature_count"],
            },
            "created_at": datetime.now(timezone.utc).isoformat(),
            "artifact_bytes": artifact_bytes,
        }
        record_size = len(artifact_bytes) + len(json.dumps(
            _public_model(model),
            ensure_ascii=True,
        ).encode("utf-8"))
        workspace_store.put(
            g.workspace,
            "models",
            model_id,
            model,
            size_bytes=record_size,
        )

        dataset["target_column"] = target_column
        dataset["task_type"] = task_type
        workspace_store.put(
            g.workspace,
            "datasets",
            dataset_id,
            dataset,
        )
    except WorkspaceLimitError as exc:
        return error_response(str(exc), 413)
    except ValueError as exc:
        return error_response(str(exc), 400)
    except Exception:
        logger.exception("Temporary AutoML training failed.")
        return error_response("AutoML training failed.", 500)

    return jsonify({
        "success": True,
        "message": "Model trained in temporary memory; no model file was saved.",
        "model": _public_model(model),
    }), 201


@automl_bp.get("/automl/models")
def list_automl_models():
    models = sorted(
        g.workspace.data["models"].values(),
        key=lambda item: item["created_at"],
        reverse=True,
    )
    return jsonify({
        "success": True,
        "count": len(models),
        "models": [_public_model(model) for model in models],
    }), 200


@automl_bp.get("/automl/models/<int:model_id>/evaluate")
def evaluate_automl_model(model_id):
    model = _get_model(model_id)
    if not model:
        return error_response("Model not found in this temporary workspace.", 404)
    return jsonify({
        "success": True,
        "model_id": model_id,
        "algorithm": model["algorithm"],
        "task_type": model["task_type"],
        "target_column": model["target_column"],
        "evaluation": model["metrics"],
    }), 200


@automl_bp.post("/automl/models/<int:model_id>/predict")
def predict_automl_model(model_id):
    model = _get_model(model_id)
    if not model:
        return error_response("Model not found in this temporary workspace.", 404)
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or set(data) != {"features"}:
        return error_response("Provide exactly one features object.", 400)
    features = data["features"]
    if not isinstance(features, dict) or not features:
        return error_response("features must be a non-empty JSON object.", 400)

    try:
        pipeline = joblib.load(io.BytesIO(model["artifact_bytes"]))
        frame = pd.DataFrame([features])
        prediction = pipeline.predict(frame)
        response = {
            "success": True,
            "model_id": model_id,
            "prediction": prediction.tolist()[0],
        }
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(frame)
            response["probabilities"] = probabilities.tolist()[0]
        return jsonify(response), 200
    except (ValueError, TypeError, KeyError):
        return error_response("Feature values do not match the model schema.", 400)
    except Exception:
        logger.exception("Temporary AutoML prediction failed.")
        return error_response("Prediction could not be completed.", 500)


@automl_bp.get("/automl/models/<int:model_id>/download")
def download_automl_model(model_id):
    model = _get_model(model_id)
    if not model:
        return error_response("Model not found in this temporary workspace.", 404)
    return send_file(
        io.BytesIO(model["artifact_bytes"]),
        as_attachment=True,
        download_name=f"fraudshield_model_{model_id}.joblib",
        mimetype="application/octet-stream",
    )
