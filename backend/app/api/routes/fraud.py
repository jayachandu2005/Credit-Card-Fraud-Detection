
import logging
import math

from flask import Blueprint, jsonify, request
from flask_jwt_extended import get_jwt_identity, jwt_required

from backend.app.database.extensions import db
from backend.app.models.prediction import Prediction
from backend.app.models.user import User
from backend.app.services.fraud_detection.prediction_service import (
    FraudPredictionService,
)


logger = logging.getLogger(__name__)

fraud_bp = Blueprint("fraud", __name__)

FEATURES = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount",
]

MAX_BATCH_SIZE = 500
MAX_HISTORY_PER_PAGE = 100
MODEL_NAME = "FraudShield Supervised Model"

prediction_service = None


def get_prediction_service():
    global prediction_service

    if prediction_service is None:
        prediction_service = FraudPredictionService()

    return prediction_service


def get_active_user():
    try:
        user_id = int(get_jwt_identity())
    except (TypeError, ValueError):
        return None, (
            jsonify({"error": "Invalid authentication identity."}),
            401,
        )

    user = db.session.get(User, user_id)

    if not user or not user.is_active:
        return None, (
            jsonify({"error": "User account is unavailable."}),
            401,
        )

    return user, None


def validate_transaction(data, index=None):
    if not isinstance(data, dict):
        return None, {
            "error": "Each transaction must be a JSON object."
        }

    missing = [feature for feature in FEATURES if feature not in data]
    extra = [feature for feature in data if feature not in FEATURES]

    if missing or extra:
        error = {
            "error": "Invalid transaction features.",
            "missing_features": missing,
            "extra_features": extra,
        }

        if index is not None:
            error["transaction_index"] = index

        return None, error

    transaction = {}

    for feature in FEATURES:
        value = data[feature]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            error = {
                "error": f"{feature} must be a numeric value."
            }

            if index is not None:
                error["transaction_index"] = index

            return None, error

        if not math.isfinite(value):
            error = {
                "error": f"{feature} must be finite."
            }

            if index is not None:
                error["transaction_index"] = index

            return None, error

        transaction[feature] = float(value)

    return transaction, None


def check_json_request():
    if not request.is_json:
        return jsonify({
            "error": "Content-Type must be application/json."
        }), 415

    return None


def create_prediction_record(user_id, transaction, result):
    predicted_class = result.get("prediction")
    probability = result.get("fraud_probability")

    if (
        isinstance(predicted_class, bool)
        or predicted_class not in (0, 1)
    ):
        raise ValueError("Invalid prediction class returned by model.")

    if (
        isinstance(probability, bool)
        or not isinstance(probability, (int, float))
        or not math.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise ValueError("Invalid fraud probability returned by model.")

    return Prediction(
        user_id=user_id,
        prediction_type="supervised",
        model_name=MODEL_NAME,
        predicted_class=int(predicted_class),
        fraud_probability=float(probability),
        input_metadata=transaction,
        result_metadata={
            "result": result.get("result")
        },
    )


@fraud_bp.get("/fraud/history")
@jwt_required()
def get_prediction_history():
    user, auth_error = get_active_user()

    if auth_error:
        return auth_error

    page_value = request.args.get("page", "1")
    per_page_value = request.args.get("per_page", "10")

    try:
        page = int(page_value)
        per_page = int(per_page_value)
    except (TypeError, ValueError):
        return jsonify({
            "error": "Page and per_page must be integers."
        }), 400

    if page < 1:
        return jsonify({
            "error": "Page must be at least 1."
        }), 400

    if not 1 <= per_page <= MAX_HISTORY_PER_PAGE:
        return jsonify({
            "error": (
                f"per_page must be between 1 and "
                f"{MAX_HISTORY_PER_PAGE}."
            )
        }), 400

    try:
        query = Prediction.query.filter_by(user_id=user.id)

        total = query.count()

        records = (
            query
            .order_by(
                Prediction.created_at.desc(),
                Prediction.id.desc(),
            )
            .offset((page - 1) * per_page)
            .limit(per_page)
            .all()
        )

        return jsonify({
            "status": "success",
            "data": [record.to_dict() for record in records],
            "pagination": {
                "page": page,
                "per_page": per_page,
                "total_records": total,
                "total_pages": (
                    math.ceil(total / per_page) if total else 0
                ),
            },
        }), 200

    except Exception:
        logger.exception("Prediction history retrieval failed.")

        return jsonify({
            "error": "Prediction history could not be retrieved."
        }), 500


@fraud_bp.post("/fraud/predict")
@jwt_required()
def predict_fraud():

    json_error = check_json_request()

    if json_error:
        return json_error

    data = request.get_json(silent=True)

    transaction, error = validate_transaction(data)

    if error:
        return jsonify(error), 400

    user, auth_error = get_active_user()

    if auth_error:
        return auth_error

    try:
        result = get_prediction_service().predict(transaction)

        prediction = create_prediction_record(
            user.id,
            transaction,
            result,
        )

        db.session.add(prediction)
        db.session.commit()

        return jsonify({
            "status": "success",
            "data": result,
            "history_id": prediction.id,
        }), 200

    except Exception:
        db.session.rollback()
        logger.exception("Fraud prediction or history saving failed.")

        return jsonify({
            "error": "Fraud prediction could not be completed."
        }), 500


@fraud_bp.post("/fraud/predict/batch")
@jwt_required()
def predict_fraud_batch():

    json_error = check_json_request()

    if json_error:
        return json_error

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Request body must be a JSON object."
        }), 400

    if set(data.keys()) != {"transactions"}:
        return jsonify({
            "error": "Request must contain only the transactions field."
        }), 400

    transactions = data["transactions"]

    if not isinstance(transactions, list):
        return jsonify({
            "error": "Transactions must be a list."
        }), 400

    if not transactions:
        return jsonify({
            "error": "At least one transaction is required."
        }), 400

    if len(transactions) > MAX_BATCH_SIZE:
        return jsonify({
            "error": (
                f"Batch size cannot exceed {MAX_BATCH_SIZE} transactions."
            )
        }), 400

    validated_transactions = []

    for index, item in enumerate(transactions):
        transaction, error = validate_transaction(item, index)

        if error:
            return jsonify(error), 400

        validated_transactions.append(transaction)

    user, auth_error = get_active_user()

    if auth_error:
        return auth_error

    try:
        service = get_prediction_service()

        results = []
        records = []

        for transaction in validated_transactions:
            result = service.predict(transaction)

            record = create_prediction_record(
                user.id,
                transaction,
                result,
            )

            results.append(result)
            records.append(record)

        db.session.add_all(records)
        db.session.commit()

        return jsonify({
            "status": "success",
            "count": len(results),
            "data": results,
            "history_ids": [record.id for record in records],
        }), 200

    except Exception:
        db.session.rollback()
        logger.exception("Batch fraud prediction or history saving failed.")

        return jsonify({
            "error": "Fraud prediction could not be completed."
        }), 500
