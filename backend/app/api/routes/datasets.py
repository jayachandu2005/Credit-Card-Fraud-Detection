import csv
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Blueprint, current_app, g, jsonify, request
from werkzeug.utils import secure_filename

from backend.app.services.dataset_analysis.analysis_service import (
    DatasetAnalysisService,
)
from backend.app.services.workspace_store import (
    WorkspaceLimitError,
    workspace_store,
)


logger = logging.getLogger(__name__)
datasets_bp = Blueprint("datasets", __name__)

MAX_DATASET_ROWS = 100_000
MAX_DATASET_COLUMNS = 500
MAX_DATASET_BYTES = 20 * 1024 * 1024
PREVIEW_ROWS = 20


def error_response(message, status_code):
    return jsonify({"success": False, "message": message}), status_code


def inspect_csv(file_path):
    with open(file_path, "r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.reader(csv_file, strict=True)
        try:
            headers = next(reader, None)
            if not headers:
                raise ValueError("CSV file is empty.")

            headers = [header.strip() for header in headers]
            if any(not header for header in headers):
                raise ValueError("CSV contains an empty column name.")
            if len(headers) != len(set(headers)):
                raise ValueError("CSV contains duplicate column names.")
            if len(headers) > MAX_DATASET_COLUMNS:
                raise ValueError(
                    f"CSV exceeds the {MAX_DATASET_COLUMNS}-column limit."
                )

            row_count = 0
            for row in reader:
                if not row or all(not value.strip() for value in row):
                    continue
                if len(row) != len(headers):
                    raise ValueError(
                        "CSV contains rows with inconsistent column counts."
                    )
                row_count += 1
                if row_count > MAX_DATASET_ROWS:
                    raise ValueError(
                        f"CSV exceeds the {MAX_DATASET_ROWS:,}-row limit."
                    )

            if not row_count:
                raise ValueError("CSV must contain at least one data row.")
            return row_count, len(headers)
        except csv.Error as exc:
            raise ValueError("CSV file is malformed.") from exc


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def _public_dataset(dataset):
    return {
        key: dataset[key]
        for key in (
            "id",
            "original_filename",
            "row_count",
            "column_count",
            "status",
            "dataset_type",
            "target_column",
            "task_type",
            "created_at",
        )
    }


def _get_dataset(dataset_id):
    return g.workspace.data["datasets"].get(str(dataset_id))


@datasets_bp.post("/datasets/upload")
def upload_dataset():
    uploaded_file = request.files.get("file")
    if uploaded_file is None:
        return error_response("A CSV file is required.", 400)
    if not uploaded_file.filename:
        return error_response("A filename is required.", 400)

    original_filename = secure_filename(uploaded_file.filename)
    if not original_filename or Path(original_filename).suffix.lower() != ".csv":
        return error_response("Only CSV files with a valid filename are supported.", 415)

    content = uploaded_file.read(MAX_DATASET_BYTES + 1)
    if len(content) > MAX_DATASET_BYTES:
        return error_response("CSV exceeds the 20 MB upload limit.", 413)
    if not content:
        return error_response("Uploaded file is empty.", 400)

    try:
        with tempfile.TemporaryDirectory(prefix="fraudshield-analysis-") as folder:
            path = Path(folder) / "upload.csv"
            path.write_bytes(content)
            row_count, column_count = inspect_csv(path)
            analysis = DatasetAnalysisService.analyze_csv(path)
            charts = DatasetAnalysisService.generate_chart_data(path)
            preview_frame = pd.read_csv(path, nrows=PREVIEW_ROWS)
            preview_frame = preview_frame.replace([np.inf, -np.inf], np.nan)
            preview_frame = preview_frame.astype(object).where(
                pd.notna(preview_frame),
                None,
            )
            preview = {
                "columns": [str(column) for column in preview_frame.columns],
                "rows": _json_safe(preview_frame.to_dict(orient="records")),
                "preview_row_count": len(preview_frame),
            }
    except ValueError as exc:
        return error_response(str(exc), 400)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        return error_response("CSV is invalid or malformed.", 400)
    except Exception:
        logger.exception("Temporary dataset analysis failed.")
        return error_response("Dataset could not be analyzed.", 500)

    datasets = g.workspace.data["datasets"]
    dataset_id = max((int(value) for value in datasets), default=0) + 1
    dataset = {
        "id": dataset_id,
        "original_filename": original_filename,
        "row_count": row_count,
        "column_count": column_count,
        "status": "ready",
        "dataset_type": (
            "credit_card_fraud" if "Class" in preview["columns"] else "general"
        ),
        "target_column": "Class" if "Class" in preview["columns"] else None,
        "task_type": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "analysis": _json_safe(analysis),
        "charts": _json_safe(charts),
        "preview": preview,
    }
    try:
        workspace_store.put(g.workspace, "datasets", dataset_id, dataset)
    except WorkspaceLimitError as exc:
        return error_response(str(exc), 413)

    return jsonify({
        "success": True,
        "message": "Dataset analyzed in temporary memory; the uploaded file was deleted.",
        "dataset": _public_dataset(dataset),
        "analysis": dataset["analysis"],
        "charts": dataset["charts"],
        "preview": dataset["preview"],
    }), 201


@datasets_bp.get("/datasets/history")
def get_dataset_history():
    datasets = sorted(
        g.workspace.data["datasets"].values(),
        key=lambda item: (item["created_at"], item["id"]),
        reverse=True,
    )
    return jsonify({
        "success": True,
        "datasets": [_public_dataset(dataset) for dataset in datasets],
        "pagination": {
            "page": 1,
            "per_page": len(datasets),
            "total_records": len(datasets),
            "total_pages": 1 if datasets else 0,
        },
    }), 200


@datasets_bp.get("/datasets/<int:dataset_id>")
def inspect_dataset(dataset_id):
    dataset = _get_dataset(dataset_id)
    if not dataset:
        return error_response("Dataset not found in this temporary workspace.", 404)
    return jsonify({"success": True, "dataset": _public_dataset(dataset)}), 200


@datasets_bp.post("/datasets/<int:dataset_id>/analyze")
def analyze_dataset(dataset_id):
    dataset = _get_dataset(dataset_id)
    if not dataset:
        return error_response("Dataset not found in this temporary workspace.", 404)
    return jsonify({
        "success": True,
        "dataset_id": dataset_id,
        "analysis": dataset["analysis"],
    }), 200


@datasets_bp.get("/datasets/<int:dataset_id>/charts")
def get_dataset_charts(dataset_id):
    dataset = _get_dataset(dataset_id)
    if not dataset:
        return error_response("Dataset not found in this temporary workspace.", 404)
    return jsonify({
        "success": True,
        "dataset_id": dataset_id,
        "charts": dataset["charts"],
    }), 200


@datasets_bp.get("/datasets/<int:dataset_id>/preview")
def preview_dataset(dataset_id):
    dataset = _get_dataset(dataset_id)
    if not dataset:
        return error_response("Dataset not found in this temporary workspace.", 404)
    return jsonify({
        "success": True,
        "dataset_id": dataset_id,
        **dataset["preview"],
    }), 200
