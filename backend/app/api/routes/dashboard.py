from flask import Blueprint, current_app, jsonify

from backend.app.services.original_dataset import OriginalDatasetService


dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.get("/dashboard/overview")
def get_overview():
    try:
        return jsonify({
            "success": True,
            "data": OriginalDatasetService.overview(),
        }), 200
    except (FileNotFoundError, ValueError):
        current_app.logger.exception("Original dataset overview is unavailable.")
        return jsonify({
            "success": False,
            "message": "Original dataset statistics could not be loaded.",
        }), 500


@dashboard_bp.get("/dashboard/health")
def dashboard_health():
    return jsonify({"success": True}), 200
