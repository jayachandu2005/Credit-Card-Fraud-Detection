
import math

from flask import Blueprint, jsonify, request

from backend.app.services.fraud_detection.prediction_service import (
    FraudPredictionService,
)


fraud_bp = Blueprint("fraud", __name__)

FEATURES = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount",
]

prediction_service = None


def get_prediction_service():
    global prediction_service

    if prediction_service is None:
        prediction_service = FraudPredictionService()

    return prediction_service


@fraud_bp.post("/fraud/predict")
def predict_fraud():

    if not request.is_json:
        return jsonify({
            "error": "Content-Type must be application/json."
        }), 415

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Request body must be a JSON object."
        }), 400

    missing = [feature for feature in FEATURES if feature not in data]
    extra = [feature for feature in data if feature not in FEATURES]

    if missing or extra:
        return jsonify({
            "error": "Invalid transaction features.",
            "missing_features": missing,
            "extra_features": extra,
        }), 400

    transaction = {}

    for feature in FEATURES:
        value = data[feature]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return jsonify({
                "error": f"{feature} must be a numeric value."
            }), 400

        if not math.isfinite(value):
            return jsonify({
                "error": f"{feature} must be finite."
            }), 400

        transaction[feature] = float(value)

    try:
        result = get_prediction_service().predict(transaction)

        return jsonify({
            "status": "success",
            "data": result,
        }), 200

    except Exception:
        return jsonify({
            "error": "Fraud prediction could not be completed."
        }), 500
