
import logging

from flask import Blueprint, jsonify, request
from flask_jwt_extended import get_jwt_identity, jwt_required

from backend.app.database.extensions import db
from backend.app.models.user import User
from backend.app.services.ai.gemini_service import (
    GeminiService,
    GeminiServiceError,
)


logger = logging.getLogger(__name__)

chatbot_bp = Blueprint("chatbot", __name__)

MAX_MESSAGE_LENGTH = 4000


def error_response(message, status_code):
    return jsonify({
        "success": False,
        "message": message,
    }), status_code


@chatbot_bp.route("/chatbot/chat", methods=["POST"])
@jwt_required()
def chat():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return error_response("A valid JSON object is required.", 400)

    if set(data) != {"message"}:
        return error_response(
            "Only the message field is accepted.",
            400,
        )

    message = data.get("message")

    if not isinstance(message, str) or not message.strip():
        return error_response("A non-empty message is required.", 400)

    message = message.strip()

    if len(message) > MAX_MESSAGE_LENGTH:
        return error_response(
            "Message cannot exceed 4000 characters.",
            400,
        )

    try:
        user_id = int(get_jwt_identity())
    except (TypeError, ValueError):
        return error_response("Invalid authentication identity.", 401)

    user = db.session.get(User, user_id)

    if not user or not user.is_active:
        return error_response("User account is unavailable.", 401)

    try:
        service = GeminiService()
        answer = service.generate_response(message)

        return jsonify({
            "success": True,
            "message": "AI response generated successfully.",
            "data": {
                "question": message,
                "answer": answer,
            },
        }), 200

    except GeminiServiceError as exc:
        return error_response(str(exc), 503)

    except Exception:
        logger.exception("Unexpected chatbot API error.")
        return error_response(
            "The chatbot service is temporarily unavailable.",
            500,
        )
