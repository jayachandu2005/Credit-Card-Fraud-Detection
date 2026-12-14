
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request, send_file
from flask_jwt_extended import get_jwt_identity, jwt_required

from backend.app.database.extensions import db
from backend.app.models import AutoMLModel, Dataset, Report, User
from backend.app.services.reports.report_service import ReportService


reports_bp = Blueprint("reports", __name__)


def error_response(message, status_code):
    return jsonify({
        "success": False,
        "message": message,
    }), status_code


def get_active_user():
    identity = get_jwt_identity()

    try:
        user_id = int(identity)
    except (TypeError, ValueError):
        return None, error_response(
            "Invalid authentication identity.",
            401,
        )

    user = db.session.get(User, user_id)

    if not user or not user.is_active:
        return None, error_response(
            "User account is unavailable.",
            401,
        )

    return user, None


def get_owned_report(report_id, user_id):
    return Report.query.filter_by(
        id=report_id,
        owner_id=user_id,
    ).first()


def get_safe_report_path(report):
    filename = report.filename

    if (
        not isinstance(filename, str)
        or not filename.endswith(".pdf")
        or Path(filename).name != filename
    ):
        return None

    report_folder = Path(
        current_app.config["REPORT_FOLDER"]
    ).resolve()

    file_path = (report_folder / filename).resolve()

    if file_path.parent != report_folder:
        return None

    return file_path


@reports_bp.post("/reports/generate")
@jwt_required()
def generate_report():
    user, error = get_active_user()

    if error:
        return error

    if not request.is_json:
        return error_response(
            "A JSON request body is required.",
            400,
        )

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return error_response(
            "Invalid JSON request body.",
            400,
        )

    allowed_fields = {
        "dataset_id",
        "automl_model_id",
        "include_ai_explanation",
    }

    if not set(data).issubset(allowed_fields):
        return error_response(
            "Request contains unsupported fields.",
            400,
        )

    dataset_id = data.get("dataset_id")
    model_id = data.get("automl_model_id")
    include_ai = data.get("include_ai_explanation", False)

    if not isinstance(include_ai, bool):
        return error_response(
            "include_ai_explanation must be a boolean.",
            400,
        )

    if (dataset_id is None) == (model_id is None):
        return error_response(
            "Provide exactly one of dataset_id or automl_model_id.",
            400,
        )

    if dataset_id is not None:
        if (
            isinstance(dataset_id, bool)
            or not isinstance(dataset_id, int)
            or dataset_id <= 0
        ):
            return error_response("Invalid dataset_id.", 400)

        dataset = Dataset.query.filter_by(
            id=dataset_id,
            owner_id=user.id,
        ).first()

        if not dataset:
            return error_response("Dataset not found.", 404)

        if dataset.status != "ready":
            return error_response(
                "Dataset analysis is not ready.",
                409,
            )

        try:
            filename, _ = ReportService.generate_dataset_report(
                dataset,
                include_ai_explanation=include_ai,
            )
        except ValueError as exc:
            return error_response(str(exc), 409)
        except Exception:
            current_app.logger.exception(
                "Dataset report generation failed."
            )
            return error_response(
                "Dataset report generation failed.",
                500,
            )

        report_type = "dataset_analysis"
        title = f"Dataset Analysis - {dataset.original_filename}"
        source_dataset_id = dataset.id
        source_model_id = None

    else:
        if (
            isinstance(model_id, bool)
            or not isinstance(model_id, int)
            or model_id <= 0
        ):
            return error_response("Invalid automl_model_id.", 400)

        model = AutoMLModel.query.filter_by(
            id=model_id,
            owner_id=user.id,
        ).first()

        if not model:
            return error_response("AutoML model not found.", 404)

        if model.status != "completed":
            return error_response(
                "AutoML evaluation is not ready.",
                409,
            )

        try:
            filename, _ = ReportService.generate_automl_report(
                model,
                include_ai_explanation=include_ai,
            )
        except ValueError as exc:
            return error_response(str(exc), 409)
        except Exception:
            current_app.logger.exception(
                "AutoML report generation failed."
            )
            return error_response(
                "AutoML report generation failed.",
                500,
            )

        report_type = "automl_evaluation"
        title = f"AutoML Evaluation - {model.model_name}"
        source_dataset_id = None
        source_model_id = model.id

    report = Report(
        owner_id=user.id,
        dataset_id=source_dataset_id,
        automl_model_id=source_model_id,
        title=title[:200],
        report_type=report_type,
        status="completed",
        summary="PDF report generated successfully.",
        filename=filename,
    )

    try:
        db.session.add(report)
        db.session.commit()
    except Exception:
        db.session.rollback()

        report_path = (
            Path(current_app.config["REPORT_FOLDER"]) / filename
        )
        report_path.unlink(missing_ok=True)

        current_app.logger.exception(
            "Generated report could not be registered."
        )

        return error_response(
            "Report could not be saved.",
            500,
        )

    return jsonify({
        "success": True,
        "message": "Report generated successfully.",
        "report": report.to_dict(),
    }), 201


@reports_bp.get("/reports")
@jwt_required()
def list_reports():
    user, error = get_active_user()

    if error:
        return error

    reports = (
        Report.query
        .filter_by(owner_id=user.id)
        .order_by(Report.created_at.desc())
        .all()
    )

    return jsonify({
        "success": True,
        "count": len(reports),
        "reports": [report.to_dict() for report in reports],
    }), 200


@reports_bp.get("/reports/<int:report_id>")
@jwt_required()
def get_report(report_id):
    user, error = get_active_user()

    if error:
        return error

    report = get_owned_report(report_id, user.id)

    if not report:
        return error_response("Report not found.", 404)

    return jsonify({
        "success": True,
        "report": report.to_dict(),
    }), 200


@reports_bp.get("/reports/<int:report_id>/download")
@jwt_required()
def download_report(report_id):
    user, error = get_active_user()

    if error:
        return error

    report = get_owned_report(report_id, user.id)

    if not report:
        return error_response("Report not found.", 404)

    if report.status != "completed":
        return error_response(
            "Report is not ready for download.",
            409,
        )

    report_path = get_safe_report_path(report)

    if not report_path or not report_path.is_file():
        return error_response(
            "Report PDF is unavailable.",
            404,
        )

    return send_file(
        report_path,
        as_attachment=True,
        download_name=f"fraudshield_report_{report.id}.pdf",
        mimetype="application/pdf",
    )
