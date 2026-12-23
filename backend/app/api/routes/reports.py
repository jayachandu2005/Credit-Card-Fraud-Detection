import io
import json
import logging
import re
from datetime import datetime, timezone
from types import SimpleNamespace

from flask import Blueprint, g, jsonify, request, send_file

from backend.app.services.reports.report_service import ReportService
from backend.app.services.workspace_store import (
    WorkspaceLimitError,
    workspace_store,
)


logger = logging.getLogger(__name__)
reports_bp = Blueprint("reports", __name__)
RUN_ID_PATTERN = re.compile(r"^[A-Fa-f0-9]{32}$")


def error_response(message, status_code):
    return jsonify({"success": False, "message": message}), status_code


def _public_report(report):
    return {
        key: value
        for key, value in report.items()
        if key != "pdf_bytes"
    }


@reports_bp.post("/reports/generate")
def generate_report():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return error_response("A JSON request body is required.", 400)
    allowed = {
        "dataset_id",
        "automl_model_id",
        "prediction_id",
        "run_id",
        "include_ai_explanation",
    }
    if set(data) - allowed:
        return error_response("Request contains unsupported fields.", 400)
    include_ai = data.get("include_ai_explanation", False)
    if not isinstance(include_ai, bool):
        return error_response("include_ai_explanation must be a boolean.", 400)

    source_fields = [
        (name, data.get(name))
        for name in (
            "dataset_id",
            "automl_model_id",
            "prediction_id",
            "run_id",
        )
        if data.get(name) is not None
    ]
    if len(source_fields) != 1:
        return error_response(
            "Provide exactly one dataset_id, automl_model_id, or prediction_id.",
            400,
        )
    source_name, source_id = source_fields[0]
    if source_name in {"dataset_id", "automl_model_id"}:
        if (
            isinstance(source_id, bool)
            or not isinstance(source_id, int)
            or source_id <= 0
        ):
            return error_response(
                "Report source ID must be a positive integer.",
                400,
            )
    elif (
        not isinstance(source_id, str)
        or not RUN_ID_PATTERN.fullmatch(source_id)
    ):
        return error_response("A valid temporary run ID is required.", 400)

    try:
        if source_name == "dataset_id":
            source = g.workspace.data["datasets"].get(str(source_id))
            if not source:
                return error_response(
                    "Dataset not found in this temporary workspace.",
                    404,
                )
            report_type = "dataset_analysis"
            title = f"Dataset Analysis - {source['original_filename']}"
            filename, pdf_bytes = ReportService.generate_dataset_report(
                SimpleNamespace(
                    original_filename=source["original_filename"],
                    analysis_metadata=source["analysis"],
                ),
                include_ai_explanation=include_ai,
                in_memory=True,
            )
            dataset_id = source_id
            model_id = prediction_id = None
        elif source_name == "automl_model_id":
            source = g.workspace.data["models"].get(str(source_id))
            if not source:
                return error_response(
                    "AutoML model not found in this temporary workspace.",
                    404,
                )
            report_type = "automl_evaluation"
            title = f"AutoML Evaluation - {source['model_name']}"
            filename, pdf_bytes = ReportService.generate_automl_report(
                SimpleNamespace(
                    dataset_id=source["dataset_id"],
                    model_name=source["model_name"],
                    algorithm=source["algorithm"],
                    task_type=source["task_type"],
                    target_column=source["target_column"],
                    metrics=source["metrics"],
                ),
                include_ai_explanation=include_ai,
                in_memory=True,
            )
            dataset_id = prediction_id = None
            model_id = source_id
        else:
            source = g.workspace.data["runs"].get(source_id)
            if not source:
                return error_response(
                    "Prediction not found in this temporary workspace.",
                    404,
                )
            result = source["results"][0]
            prediction = SimpleNamespace(
                id=source_id,
                prediction_type="supervised",
                model_name="FraudShield Supervised Model",
                predicted_class=1 if result["prediction"] == "Fraud" else 0,
                fraud_probability=result["fraud_probability"],
                anomaly_score=result["anomaly_score"],
                risk_category=result["risk_classification"],
                created_at=datetime.fromisoformat(source["created_at"]),
                result_metadata={
                    "recommendation": result["recommendation"],
                },
            )
            report_type = "fraud_prediction"
            title = f"Fraud Prediction - {source['run_id'][:8]}"
            filename, pdf_bytes = ReportService.generate_fraud_prediction_report(
                prediction,
                in_memory=True,
            )
            dataset_id = model_id = None
            prediction_id = source_id

        if not isinstance(pdf_bytes, bytes) or not pdf_bytes:
            raise ValueError("Report generator did not return a PDF.")
        reports = g.workspace.data["reports"]
        report_id = max((int(value) for value in reports), default=0) + 1
        report = {
            "id": report_id,
            "title": title[:200],
            "report_type": report_type,
            "dataset_id": dataset_id,
            "automl_model_id": model_id,
            "prediction_id": prediction_id,
            "status": "completed",
            "summary": "PDF report generated in temporary memory.",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "filename": filename,
            "pdf_bytes": pdf_bytes,
        }
        size = len(pdf_bytes) + len(json.dumps(
            _public_report(report),
            ensure_ascii=True,
        ).encode("utf-8"))
        workspace_store.put(
            g.workspace,
            "reports",
            report_id,
            report,
            size_bytes=size,
        )
    except WorkspaceLimitError as exc:
        return error_response(str(exc), 413)
    except ValueError as exc:
        return error_response(str(exc), 409)
    except Exception:
        logger.exception("Temporary report generation failed.")
        return error_response("Report generation failed.", 500)

    return jsonify({
        "success": True,
        "message": "Report generated in temporary memory.",
        "report": _public_report(report),
    }), 201


@reports_bp.get("/reports")
def list_reports():
    reports = sorted(
        g.workspace.data["reports"].values(),
        key=lambda item: item["created_at"],
        reverse=True,
    )
    return jsonify({
        "success": True,
        "count": len(reports),
        "reports": [_public_report(report) for report in reports],
    }), 200


@reports_bp.get("/reports/<int:report_id>")
def get_report(report_id):
    report = g.workspace.data["reports"].get(str(report_id))
    if not report:
        return error_response("Report not found in this temporary workspace.", 404)
    return jsonify({
        "success": True,
        "report": _public_report(report),
    }), 200


@reports_bp.get("/reports/<int:report_id>/download")
def download_report(report_id):
    report = g.workspace.data["reports"].get(str(report_id))
    if not report:
        return error_response("Report not found in this temporary workspace.", 404)
    return send_file(
        io.BytesIO(report["pdf_bytes"]),
        as_attachment=True,
        download_name=f"fraudshield_report_{report_id}.pdf",
        mimetype="application/pdf",
    )
