import logging
import re

from flask import Blueprint, g, jsonify, request

from backend.app.services.ai.gemini_service import (
    GeminiService,
    GeminiServiceError,
)


logger = logging.getLogger(__name__)
chatbot_bp = Blueprint("chatbot", __name__)
MAX_MESSAGE_LENGTH = 4000
RUN_ID_PATTERN = re.compile(r"^[A-Fa-f0-9]{32}$")


def error_response(message, status_code):
    return jsonify({"success": False, "message": message}), status_code


@chatbot_bp.post("/chatbot/chat")
def chat():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return error_response("A valid JSON object is required.", 400)
    if set(data) - {"message", "dataset_id", "prediction_id", "model_id"}:
        return error_response(
            "Only message, dataset_id, prediction_id and model_id are accepted.",
            400,
        )
    message = data.get("message")
    if not isinstance(message, str) or not message.strip():
        return error_response("A non-empty message is required.", 400)
    message = message.strip()
    if len(message) > MAX_MESSAGE_LENGTH:
        return error_response("Message cannot exceed 4000 characters.", 400)

    context_parts = []
    for field, collection, label in (
        ("dataset_id", "datasets", "Dataset"),
        ("model_id", "models", "AutoML model"),
    ):
        resource_id = data.get(field)
        if resource_id is None:
            continue
        if isinstance(resource_id, bool) or not isinstance(resource_id, int) or resource_id <= 0:
            return error_response(f"{field} must be a positive integer.", 400)
        resource = g.workspace.data[collection].get(str(resource_id))
        if not resource:
            return error_response(
                f"{label} not found in this temporary workspace.",
                404,
            )
        if field == "dataset_id":
            context_parts.append(
                "Verified dataset analysis summary: "
                + str(resource["analysis"].get("summary", {}))
                + "\nInsights: "
                + " ".join(resource["analysis"].get("insights", []))
                + "\nRecommendations: "
                + " ".join(resource["analysis"].get("recommendations", []))
            )
        else:
            context_parts.append(
                "Verified AutoML model summary: "
                + str({
                    "model_name": resource["model_name"],
                    "algorithm": resource["algorithm"],
                    "task_type": resource["task_type"],
                    "target_column": resource["target_column"],
                    "metrics": resource["metrics"],
                })
            )

    prediction_id = data.get("prediction_id")
    if prediction_id is not None:
        if not isinstance(prediction_id, str) or not RUN_ID_PATTERN.fullmatch(prediction_id):
            return error_response("prediction_id must be a valid temporary run ID.", 400)
        run = g.workspace.data["runs"].get(prediction_id)
        if not run:
            return error_response(
                "Prediction not found in this temporary workspace.",
                404,
            )
        context_parts.append(
            "Verified prediction summary: "
            + str({
                "total_transactions": run["summary"]["total_transactions"],
                "genuine_transactions": run["summary"]["genuine_transactions"],
                "fraudulent_transactions": run["summary"]["fraudulent_transactions"],
                "fraud_percentage": run["summary"]["fraud_percentage"],
            })
        )

    try:
        answer = GeminiService().generate_response(
            message,
            context="\n\n".join(context_parts) if context_parts else None,
        )
        return jsonify({
            "success": True,
            "message": "AI response generated successfully.",
            "data": {"question": message, "answer": answer},
        }), 200
    except GeminiServiceError as exc:
        return error_response(str(exc), 503)
    except Exception:
        logger.exception("Temporary AI assistant request failed.")
        return error_response(
            "The AI assistant is temporarily unavailable.",
            500,
        )
