import csv
import io
import logging
import secrets
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Blueprint, current_app, g, jsonify, request, send_file

from backend.app.core.config import Config
from backend.app.services.fraud_detection.prediction_service import (
    FraudPredictionService,
)
from backend.app.services.workspace_store import (
    WorkspaceLimitError,
    workspace_store,
)


logger = logging.getLogger(__name__)
fraud_bp = Blueprint("fraud", __name__)
IDENTIFIER_NAMES = {
    "id",
    "transactionid",
    "transaction_id",
    "transaction id",
}
MAX_CSV_BYTES = 20 * 1024 * 1024
MAX_CSV_ROWS = 50_000
_service = None
_service_lock = threading.Lock()


def get_prediction_service():
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = FraudPredictionService()
    return _service


def error_response(message, status_code):
    return jsonify({"success": False, "message": message}), status_code


def _validate_headers(contents, features):
    try:
        text = contents.decode("utf-8-sig")
        header = next(csv.reader(io.StringIO(text), strict=True), None)
    except (UnicodeDecodeError, csv.Error):
        raise ValueError("CSV must be valid UTF-8 with a readable header.")
    if not header:
        raise ValueError("CSV file is empty.")

    headers = [value.strip() for value in header]
    if any(not value for value in headers):
        raise ValueError("CSV contains an empty column name.")
    if len(headers) != len(set(headers)):
        raise ValueError("CSV contains duplicate column names.")

    identifiers = [
        value for value in headers
        if value.strip().lower() in IDENTIFIER_NAMES
    ]
    allowed = set(features) | {"Class"} | set(identifiers)
    missing = [feature for feature in features if feature not in headers]
    extra = [header for header in headers if header not in allowed]
    if len(identifiers) > 1:
        extra.extend(identifiers[1:])
    if missing or extra:
        parts = []
        if missing:
            parts.append("missing required features: " + ", ".join(missing))
        if extra:
            parts.append("unsupported columns: " + ", ".join(extra))
        raise ValueError("; ".join(parts))
    return identifiers[0] if identifiers else None


def _parse_csv(contents):
    features_schema = get_prediction_service().feature_columns
    identifier_column = _validate_headers(contents, features_schema)
    try:
        dataframe = pd.read_csv(io.BytesIO(contents), encoding="utf-8-sig")
    except (
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        UnicodeDecodeError,
    ) as exc:
        raise ValueError("CSV is invalid or malformed.") from exc

    dataframe.columns = [str(column).strip() for column in dataframe.columns]
    if dataframe.empty:
        raise ValueError("CSV must contain at least one transaction.")
    if len(dataframe) > MAX_CSV_ROWS:
        raise ValueError(
            f"CSV exceeds the {MAX_CSV_ROWS:,}-transaction limit."
        )

    identifiers = dataframe[identifier_column].tolist() if identifier_column else None
    features = dataframe[features_schema].copy()
    for column in features_schema:
        numeric = pd.to_numeric(features[column], errors="coerce")
        invalid = numeric.isna() | ~np.isfinite(numeric.to_numpy(dtype=float))
        if invalid.any():
            row_numbers = (np.flatnonzero(invalid.to_numpy())[:5] + 2).tolist()
            reason = "missing or non-numeric" if numeric.isna().any() else "non-finite"
            raise ValueError(
                f"{column} contains {reason} values at CSV row(s): "
                + ", ".join(str(row) for row in row_numbers)
            )
        features[column] = numeric.astype(float)

    return features, identifiers


def _record_run(results, identifiers=None, sample_actual_class=None):
    stored = []
    for index, result in enumerate(results, start=1):
        transaction_id = None
        if identifiers is not None:
            candidate = identifiers[index - 1]
            if candidate is not None and not pd.isna(candidate):
                transaction_id = str(candidate)[:200]
        stored.append({
            "transaction_number": transaction_id or index,
            "prediction": "Fraud" if result["prediction"] == 1 else "Genuine",
            "fraud_probability": float(result["fraud_probability"]),
            "risk_classification": result.get("risk_category"),
            "anomaly_score": float(result["anomaly_score"]),
            "recommendation": result.get("recommendation"),
        })

    total = len(stored)
    fraud_count = sum(item["prediction"] == "Fraud" for item in stored)
    run_id = secrets.token_hex(16)
    run = {
        "run_id": run_id,
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "summary": {
            "total_transactions": total,
            "genuine_transactions": total - fraud_count,
            "fraudulent_transactions": fraud_count,
            "fraud_percentage": fraud_count / total * 100 if total else 0.0,
        },
        "results": stored,
    }
    if sample_actual_class is not None:
        run["sample_actual_class"] = int(sample_actual_class)
    workspace_store.put(g.workspace, "runs", run_id, run)
    return run


@fraud_bp.post("/fraud/predict/csv")
def predict_fraud_csv():
    uploaded_file = request.files.get("file")
    if uploaded_file is None:
        return error_response("Choose a CSV file to analyze.", 400)
    if not uploaded_file.filename:
        return error_response("The uploaded CSV must have a filename.", 400)
    if Path(uploaded_file.filename).suffix.lower() != ".csv":
        return error_response("Only CSV files are supported.", 415)

    contents = uploaded_file.read(MAX_CSV_BYTES + 1)
    if len(contents) > MAX_CSV_BYTES:
        return error_response("CSV exceeds the 20 MB upload limit.", 413)
    if not contents:
        return error_response("Uploaded CSV is empty.", 400)

    try:
        features, identifiers = _parse_csv(contents)
    except ValueError as exc:
        return error_response(str(exc), 400)

    try:
        results = get_prediction_service().predict_dataframe(features)
        run = _record_run(results, identifiers)
    except WorkspaceLimitError as exc:
        return error_response(str(exc), 413)
    except Exception:
        logger.exception("Temporary fraud prediction failed.")
        return error_response("Fraud prediction could not be completed.", 500)

    return jsonify({
        "success": True,
        "run_id": run["run_id"],
        "summary": run["summary"],
        "results": run["results"],
        "message": (
            "Predictions completed. Uploaded transaction data was processed "
            "in memory and discarded."
        ),
    }), 200


@fraud_bp.post("/fraud/sample")
def predict_original_sample():
    data = request.get_json(silent=True) or {}
    sample_class = data.get("class", 1)
    if isinstance(sample_class, bool) or sample_class not in (0, 1):
        return error_response("Sample class must be 0 or 1.", 400)

    path = Path(Config.ORIGINAL_DATASET_PATH)
    try:
        sample = None
        features_schema = get_prediction_service().feature_columns
        for frame in pd.read_csv(
            path,
            usecols=[*features_schema, "Class"],
            chunksize=5000,
        ):
            matches = frame[frame["Class"] == sample_class]
            if not matches.empty:
                sample = matches.iloc[0]
                break
        if sample is None:
            return error_response("No matching sample exists in the original dataset.", 404)

        features = pd.DataFrame([sample[features_schema].to_dict()])
        results = get_prediction_service().predict_dataframe(features)
        run = _record_run(results, sample_actual_class=int(sample["Class"]))
    except (FileNotFoundError, pd.errors.ParserError, ValueError):
        logger.exception("Original dataset sample could not be loaded.")
        return error_response("A sample from the original dataset is unavailable.", 500)
    except WorkspaceLimitError as exc:
        return error_response(str(exc), 413)
    except Exception:
        logger.exception("Original dataset sample prediction failed.")
        return error_response("Sample prediction could not be completed.", 500)

    return jsonify({
        "success": True,
        "run_id": run["run_id"],
        "summary": run["summary"],
        "results": run["results"],
        "sample_actual_class": run["sample_actual_class"],
        "message": "A real transaction from the original dataset was evaluated.",
    }), 200


@fraud_bp.get("/fraud/history")
def get_prediction_history():
    runs = list(g.workspace.data["runs"].values())
    results = [
        {
            "id": run["run_id"],
            "prediction_type": "temporary_batch",
            "predicted_class": (
                1 if run["summary"]["fraudulent_transactions"] else 0
            ),
            "fraud_probability": (
                run["summary"]["fraud_percentage"] / 100
            ),
            "risk_category": "temporary_run",
            "created_at": run["created_at"],
        }
        for run in runs
    ]
    return jsonify({
        "success": True,
        "data": results[-100:][::-1],
        "pagination": {"page": 1, "per_page": 100, "total_records": len(results)},
    }), 200


@fraud_bp.get("/fraud/history/export")
def export_prediction_history():
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "transaction_number",
        "prediction",
        "fraud_probability",
        "risk_classification",
        "anomaly_score",
    ])
    for run in g.workspace.data["runs"].values():
        for item in run["results"]:
            writer.writerow([
                item["transaction_number"],
                item["prediction"],
                item["fraud_probability"],
                item["risk_classification"],
                item["anomaly_score"],
            ])
    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="fraudshield_session_predictions.csv",
    )


@fraud_bp.get("/fraud/runs/<run_id>/download")
def download_prediction_report(run_id):
    run = g.workspace.data["runs"].get(run_id)
    if not run:
        return error_response("Prediction report not found in this workspace.", 404)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "transaction_number",
        "prediction",
        "fraud_probability",
        "risk_classification",
        "anomaly_score",
        "recommendation",
    ])
    for item in run["results"]:
        writer.writerow([
            item["transaction_number"],
            item["prediction"],
            item["fraud_probability"],
            item["risk_classification"],
            item["anomaly_score"],
            item["recommendation"],
        ])
    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name="fraudshield_prediction_report.csv",
    )
