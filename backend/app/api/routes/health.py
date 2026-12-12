from flask import Blueprint, jsonify

from backend.app.core.config import Config


health_bp = Blueprint("health", __name__)


@health_bp.get("/health")
def health_check():
    return jsonify({
        "status": "healthy",
        "service": Config.APP_NAME,
    }), 200