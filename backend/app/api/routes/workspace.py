from flask import Blueprint, g, jsonify

from backend.app.services.workspace_store import workspace_store


workspace_bp = Blueprint("workspace", __name__)


@workspace_bp.delete("/workspace")
def close_workspace():
    workspace_store.close(g.workspace.key)
    return jsonify({
        "success": True,
        "message": "Temporary workspace cleared.",
    }), 200


@workspace_bp.post("/workspace/end-session")
def end_browser_session():
    workspace_store.close(g.workspace_key)
    return "", 204
