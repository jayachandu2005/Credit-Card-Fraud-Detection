import csv
import logging
from pathlib import Path

from flask import Blueprint, jsonify

from backend.app.core.config import Config
from backend.app.api.routes.fraud import get_prediction_service


logger = logging.getLogger(__name__)
health_bp = Blueprint("health", __name__)


def _required_asset_paths():
    artifact_dir = Path(__file__).resolve().parents[4] / "artifacts"
    return (
        Path(Config.ORIGINAL_DATASET_PATH),
        artifact_dir / "model.pkl",
        artifact_dir / "isolation_forest.pkl",
        artifact_dir / "isolation_forest_metadata.json",
    )


def _original_dataset_is_usable(path, feature_columns):
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as dataset_file:
            headers = next(csv.reader(dataset_file, strict=True), None)
    except (OSError, UnicodeDecodeError, csv.Error):
        logger.exception("Original fraud dataset could not be read.")
        return False

    expected = set(feature_columns) | {"Class"}
    return (
        headers is not None
        and len(headers) == len(set(headers))
        and set(headers) == expected
    )


@health_bp.get("/health")
def health_check():
    return jsonify({
        "status": "healthy",
        "service": Config.APP_NAME,
    }), 200


@health_bp.get("/health/ready")
def readiness_check():
    unavailable = [
        path.name
        for path in _required_asset_paths()
        if not path.is_file()
    ]
    if not unavailable:
        try:
            prediction_service = get_prediction_service()
        except Exception:
            logger.exception("Required fraud models are not ready.")
            unavailable.append("models")
        else:
            dataset_path = _required_asset_paths()[0]
            if not _original_dataset_is_usable(
                dataset_path,
                prediction_service.feature_columns,
            ):
                unavailable.append(dataset_path.name)

    status = "healthy" if not unavailable else "degraded"
    return jsonify({
        "status": status,
        "service": Config.APP_NAME,
        "models": "available" if not unavailable else "unavailable",
        "unavailable_artifacts": unavailable,
    }), 200 if not unavailable else 503
