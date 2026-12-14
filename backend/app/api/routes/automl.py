
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request, send_file
from flask_jwt_extended import get_jwt_identity, jwt_required
from sqlalchemy.exc import IntegrityError

from backend.app.database.extensions import db
from backend.app.models import AutoMLModel, Dataset, User
from backend.app.services.automl.training_service import AutoMLTrainingService
from backend.app.api.routes.datasets import inspect_csv


automl_bp = Blueprint("automl", __name__)


def error_response(message, status_code):
    return jsonify({
        "success": False,
        "message": message,
    }), status_code


def get_active_user():
    identity = get_jwt_identity()

    try:
        user_id = int(identity)
    except (TypeError, ValueError):
        return None, error_response(
            "Invalid authentication identity.",
            401,
        )

    user = db.session.get(User, user_id)

    if not user or not user.is_active:
        return None, error_response(
            "User account is unavailable.",
            401,
        )

    return user, None


def get_owned_model(model_id, user_id):
    return AutoMLModel.query.filter_by(
        id=model_id,
        owner_id=user_id,
    ).first()


def get_artifact_path(model):
    filename = model.artifact_filename

    if (
        not isinstance(filename, str)
        or not filename.endswith(".joblib")
        or Path(filename).name != filename
    ):
        return None

    expected_prefix = (
        f"automl_user_{model.owner_id}_"
        f"dataset_{model.dataset_id}_"
    )

    if not filename.startswith(expected_prefix):
        return None

    return Path(current_app.config["MODEL_FOLDER"]) / filename


@automl_bp.post("/automl/train")
@jwt_required()
def train_automl_model():
    user, error = get_active_user()

    if error:
        return error

    if not request.is_json:
        return error_response("A JSON request body is required.", 400)

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return error_response("Invalid JSON request body.", 400)

    allowed_fields = {
        "dataset_id",
        "target_column",
        "task_type",
    }

    if set(data.keys()) != allowed_fields:
        return error_response(
            "Provide exactly dataset_id, target_column and task_type.",
            400,
        )

    dataset_id = data["dataset_id"]
    target_column = data["target_column"]
    task_type = data["task_type"]

    if (
        isinstance(dataset_id, bool)
        or not isinstance(dataset_id, int)
        or dataset_id <= 0
    ):
        return error_response("Invalid dataset_id.", 400)

    if (
        not isinstance(target_column, str)
        or not target_column.strip()
    ):
        return error_response("A valid target_column is required.", 400)

    if task_type not in {"classification", "regression"}:
        return error_response(
            "Task type must be classification or regression.",
            400,
        )

    dataset = Dataset.query.filter_by(
        id=dataset_id,
        owner_id=user.id,
    ).first()

    if not dataset:
        return error_response("Dataset not found.", 404)

    if dataset.file_format.lower() != "csv":
        return error_response("Only CSV datasets are supported.", 415)

    if dataset.status in {"deleted", "failed"}:
        return error_response(
            "This dataset is not available for training.",
            409,
        )

    stored_filename = dataset.stored_filename

    if (
        not isinstance(stored_filename, str)
        or Path(stored_filename).name != stored_filename
    ):
        return error_response("Dataset file is unavailable.", 404)

    stored_path = (
        Path(current_app.config["UPLOAD_FOLDER"])
        / stored_filename
    )

    if not stored_path.is_file():
        return error_response("Dataset file is unavailable.", 404)

    artifact_path = None

    try:
        actual_rows, actual_columns = inspect_csv(stored_path)

        if (
            actual_rows != dataset.row_count
            or actual_columns != dataset.column_count
        ):
            return error_response(
                "Dataset metadata does not match the stored file.",
                409,
            )

        result = AutoMLTrainingService.train(
            file_path=stored_path,
            target_column=target_column,
            task_type=task_type,
            owner_id=user.id,
            dataset_id=dataset.id,
        )

        artifact_filename = result["artifact_filename"]

        if (
            not isinstance(artifact_filename, str)
            or Path(artifact_filename).name != artifact_filename
            or not artifact_filename.endswith(".joblib")
            or not artifact_filename.startswith(
                f"automl_user_{user.id}_dataset_{dataset.id}_"
            )
        ):
            raise ValueError("Training service returned an invalid artifact name.")

        artifact_path = (
            Path(current_app.config["MODEL_FOLDER"])
            / artifact_filename
        )

        if not artifact_path.is_file():
            raise FileNotFoundError("Trained model artifact was not created.")

        stored_metrics = {
            "test_metrics": result["metrics"],
            "comparison": result["comparison"],
            "training_rows": result["training_rows"],
            "validation_rows": result["validation_rows"],
            "testing_rows": result["testing_rows"],
            "feature_count": result["feature_count"],
        }

        model = AutoMLModel(
            owner_id=user.id,
            dataset_id=dataset.id,
            model_name=result["model_name"],
            algorithm=result["algorithm"],
            task_type=result["task_type"],
            target_column=result["target_column"],
            artifact_filename=artifact_filename,
            status="completed",
            metrics=stored_metrics,
        )

        dataset.target_column = target_column
        dataset.task_type = task_type

        db.session.add(model)
        db.session.commit()

        return jsonify({
            "success": True,
            "message": "AutoML training completed successfully.",
            "model": model.to_dict(),
        }), 201

    except ValueError as exc:
        db.session.rollback()

        if artifact_path:
            artifact_path.unlink(missing_ok=True)

        return error_response(str(exc), 400)

    except FileNotFoundError:
        db.session.rollback()

        if artifact_path:
            artifact_path.unlink(missing_ok=True)

        return error_response("Required dataset or model file is unavailable.", 404)

    except IntegrityError:
        db.session.rollback()

        if artifact_path:
            artifact_path.unlink(missing_ok=True)

        return error_response(
            "Model could not be registered.",
            409,
        )

    except Exception:
        db.session.rollback()

        if artifact_path:
            artifact_path.unlink(missing_ok=True)

        current_app.logger.exception("AutoML training API failed.")

        return error_response(
            "AutoML training failed.",
            500,
        )


@automl_bp.get("/automl/models")
@jwt_required()
def list_automl_models():
    user, error = get_active_user()

    if error:
        return error

    models = (
        AutoMLModel.query
        .filter_by(owner_id=user.id)
        .order_by(AutoMLModel.created_at.desc())
        .all()
    )

    return jsonify({
        "success": True,
        "count": len(models),
        "models": [model.to_dict() for model in models],
    }), 200


@automl_bp.get("/automl/models/<int:model_id>/evaluate")
@jwt_required()
def evaluate_automl_model(model_id):
    user, error = get_active_user()

    if error:
        return error

    model = get_owned_model(model_id, user.id)

    if not model:
        return error_response("Model not found.", 404)

    if model.status != "completed" or not model.metrics:
        return error_response(
            "Model evaluation results are unavailable.",
            409,
        )

    return jsonify({
        "success": True,
        "model_id": model.id,
        "algorithm": model.algorithm,
        "task_type": model.task_type,
        "target_column": model.target_column,
        "evaluation": model.metrics,
    }), 200


@automl_bp.get("/automl/models/<int:model_id>/download")
@jwt_required()
def download_automl_model(model_id):
    user, error = get_active_user()

    if error:
        return error

    model = get_owned_model(model_id, user.id)

    if not model:
        return error_response("Model not found.", 404)

    if model.status != "completed":
        return error_response("Model is not ready for download.", 409)

    artifact_path = get_artifact_path(model)

    if not artifact_path or not artifact_path.is_file():
        return error_response("Model artifact is unavailable.", 404)

    return send_file(
        artifact_path,
        as_attachment=True,
        download_name=f"automl_model_{model.id}.joblib",
        mimetype="application/octet-stream",
    )
