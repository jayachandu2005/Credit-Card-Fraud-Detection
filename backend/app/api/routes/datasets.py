
import csv
import uuid
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request
from flask_jwt_extended import get_jwt_identity, jwt_required
from sqlalchemy.exc import IntegrityError
from werkzeug.utils import secure_filename
from backend.app.services.dataset_analysis.analysis_service import (
    DatasetAnalysisService,
)

from backend.app.database.extensions import db
from backend.app.models import Dataset, User


datasets_bp = Blueprint("datasets", __name__)


def error_response(message, status_code):
    return jsonify({
        "success": False,
        "message": message,
    }), status_code


def inspect_csv(file_path):
    """Validate CSV structure and return its row and column counts."""

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:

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

            row_count = 0

            for row in reader:
                if not row or all(not value.strip() for value in row):
                    continue

                if len(row) != len(headers):
                    raise ValueError(
                        "CSV contains rows with inconsistent column counts."
                    )

                row_count += 1

            if row_count == 0:
                raise ValueError("CSV must contain at least one data row.")

            return row_count, len(headers)

        except csv.Error as exc:
            raise ValueError("CSV file is malformed.") from exc


@datasets_bp.post("/datasets/upload")
@jwt_required()
def upload_dataset():

    if "file" not in request.files:
        return error_response("A CSV file is required.", 400)

    uploaded_file = request.files["file"]

    if not uploaded_file.filename:
        return error_response("A filename is required.", 400)

    original_filename = secure_filename(uploaded_file.filename)

    if not original_filename:
        return error_response("Invalid filename.", 400)

    if Path(original_filename).suffix.lower() != ".csv":
        return error_response("Only CSV files are supported.", 415)

    identity = get_jwt_identity()

    try:
        user_id = int(identity)
    except (TypeError, ValueError):
        return error_response("Invalid authentication identity.", 401)

    user = db.session.get(User, user_id)

    if not user or not user.is_active:
        return error_response("User account is unavailable.", 401)


    upload_folder = Path(current_app.config["UPLOAD_FOLDER"])

    stored_filename = f"{uuid.uuid4().hex}.csv"
    stored_path = upload_folder / stored_filename

    try:
        upload_folder.mkdir(parents=True, exist_ok=True)

        uploaded_file.save(stored_path)

        file_size = stored_path.stat().st_size

        if file_size == 0:
            stored_path.unlink(missing_ok=True)
            return error_response("Uploaded file is empty.", 400)

        row_count, column_count = inspect_csv(stored_path)

        dataset = Dataset(
            owner_id=user.id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            file_format="csv",
            file_size_bytes=file_size,
            row_count=row_count,
            column_count=column_count,
            status="uploaded",
            dataset_type="general",
        )

        db.session.add(dataset)
        db.session.commit()

        return jsonify({
            "success": True,
            "message": "Dataset uploaded successfully.",
            "dataset": dataset.to_dict(),
        }), 201

    except ValueError as exc:
        db.session.rollback()
        stored_path.unlink(missing_ok=True)
        return error_response(str(exc), 400)

    except IntegrityError:
        db.session.rollback()
        stored_path.unlink(missing_ok=True)
        return error_response("Dataset could not be registered.", 409)

    except Exception:
        db.session.rollback()
        stored_path.unlink(missing_ok=True)
        current_app.logger.exception("Dataset upload failed.")
        return error_response("Dataset upload failed.", 500)


@datasets_bp.get("/datasets/<int:dataset_id>")
@jwt_required()
def inspect_dataset(dataset_id):

    identity = get_jwt_identity()

    try:
        user_id = int(identity)
    except (TypeError, ValueError):
        return error_response("Invalid authentication identity.", 401)

    user = db.session.get(User, user_id)

    if not user or not user.is_active:
        return error_response("User account is unavailable.", 401)

    dataset = Dataset.query.filter_by(
        id=dataset_id,
        owner_id=user_id,
    ).first()

    if not dataset:
        return error_response("Dataset not found.", 404)

    stored_path = (
        Path(current_app.config["UPLOAD_FOLDER"])
        / dataset.stored_filename
    )

    if not stored_path.is_file():
        return error_response("Dataset file is unavailable.", 404)

    return jsonify({
        "success": True,
        "dataset": dataset.to_dict(),
    }), 200


@datasets_bp.post("/datasets/<int:dataset_id>/analyze")
@jwt_required()
def analyze_dataset(dataset_id):

    identity = get_jwt_identity()

    try:
        user_id = int(identity)
    except (TypeError, ValueError):
        return error_response("Invalid authentication identity.", 401)

    user = db.session.get(User, user_id)

    if not user or not user.is_active:
        return error_response("User account is unavailable.", 401)

    dataset = Dataset.query.filter_by(
        id=dataset_id,
        owner_id=user_id,
    ).first()

    if not dataset:
        return error_response("Dataset not found.", 404)

    stored_path = (
        Path(current_app.config["UPLOAD_FOLDER"])
        / dataset.stored_filename
    )

    if not stored_path.is_file():
        return error_response("Dataset file is unavailable.", 404)

    try:
        analysis = DatasetAnalysisService.analyze_csv(stored_path)

        if (
            analysis["summary"]["row_count"] != dataset.row_count
            or analysis["summary"]["column_count"] != dataset.column_count
        ):
            return error_response(
                "Dataset metadata does not match the stored file.",
                409,
            )

        dataset.analysis_metadata = analysis
        dataset.status = "ready"

        db.session.commit()

        return jsonify({
            "success": True,
            "message": "Dataset analysis completed successfully.",
            "dataset_id": dataset.id,
            "analysis": analysis,
        }), 200

    except ValueError as exc:
        db.session.rollback()
        return error_response(str(exc), 400)

    except Exception:
        db.session.rollback()
        current_app.logger.exception("Dataset analysis failed.")
        return error_response("Dataset analysis failed.", 500)

@datasets_bp.get("/datasets/<int:dataset_id>/charts")
@jwt_required()
def get_dataset_charts(dataset_id):

    identity = get_jwt_identity()

    try:
        user_id = int(identity)
    except (TypeError, ValueError):
        return error_response("Invalid authentication identity.", 401)

    user = db.session.get(User, user_id)

    if not user or not user.is_active:
        return error_response("User account is unavailable.", 401)

    dataset = Dataset.query.filter_by(
        id=dataset_id,
        owner_id=user_id,
    ).first()

    if not dataset:
        return error_response("Dataset not found.", 404)

    stored_path = (
        Path(current_app.config["UPLOAD_FOLDER"])
        / dataset.stored_filename
    )

    if not stored_path.is_file():
        return error_response("Dataset file is unavailable.", 404)

    try:
        actual_rows, actual_columns = inspect_csv(stored_path)

        if (
            actual_rows != dataset.row_count
            or actual_columns != dataset.column_count
        ):
            return error_response(
                "Dataset metadata does not match the stored file.",
                409,
            )

        chart_data = DatasetAnalysisService.generate_chart_data(
            stored_path
        )

        return jsonify({
            "success": True,
            "dataset_id": dataset.id,
            "charts": chart_data,
        }), 200

    except ValueError as exc:
        return error_response(str(exc), 400)

    except Exception:
        current_app.logger.exception("Dataset chart generation failed.")
        return error_response("Dataset chart generation failed.", 500)


@datasets_bp.get("/datasets/history")
@jwt_required()
def get_dataset_history():

    identity = get_jwt_identity()

    try:
        user_id = int(identity)
    except (TypeError, ValueError):
        return error_response("Invalid authentication identity.", 401)

    user = db.session.get(User, user_id)

    if not user or not user.is_active:
        return error_response("User account is unavailable.", 401)

    try:
        page = request.args.get("page", default="1")
        per_page = request.args.get("per_page", default="10")

        if not page.isdigit() or not per_page.isdigit():
            return error_response("Invalid pagination parameters.", 400)

        page = int(page)
        per_page = int(per_page)

        if page < 1 or per_page < 1 or per_page > 100:
            return error_response(
                "Page must be positive and per_page must be between 1 and 100.",
                400,
            )

        pagination = (
            Dataset.query
            .filter_by(owner_id=user_id)
            .order_by(
                Dataset.created_at.desc(),
                Dataset.id.desc(),
            )
            .paginate(
                page=page,
                per_page=per_page,
                error_out=False,
            )
        )

        return jsonify({
            "success": True,
            "datasets": [
                dataset.to_dict()
                for dataset in pagination.items
            ],
            "pagination": {
                "page": pagination.page,
                "per_page": pagination.per_page,
                "total_records": pagination.total,
                "total_pages": pagination.pages,
            },
        }), 200

    except Exception:
        current_app.logger.exception("Dataset history retrieval failed.")
        return error_response("Could not retrieve dataset history.", 500)
