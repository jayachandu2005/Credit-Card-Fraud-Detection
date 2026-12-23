
import logging
import math
import uuid
from datetime import datetime, timezone
from html import escape
from io import BytesIO
from pathlib import Path

from flask import current_app

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)

logger = logging.getLogger(__name__)


class ReportService:
    """Generate factual PDF reports for dataset analysis and AutoML."""

    @staticmethod
    def _safe_text(value):
        if value is None:
            return "Not available"
        return escape(str(value))

    @staticmethod
    def _valid_number(value):
        if isinstance(value, bool):
            return False
        return (
            isinstance(value, (int, float))
            and math.isfinite(value)
        )

    @staticmethod
    def _styles():
        styles = getSampleStyleSheet()

        styles.add(ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontSize=20,
            leading=25,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#17365D"),
            spaceAfter=12,
        ))

        styles.add(ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontSize=13,
            leading=17,
            textColor=colors.HexColor("#17365D"),
            spaceBefore=12,
            spaceAfter=7,
        ))

        styles.add(ParagraphStyle(
            name="SmallCell",
            parent=styles["BodyText"],
            fontSize=8,
            leading=10,
            wordWrap="CJK",
        ))

        return styles

    @staticmethod
    def _table(rows, widths=None):
        table = Table(
            rows,
            colWidths=widths,
            repeatRows=1,
            hAlign="LEFT",
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                colors.white,
                colors.HexColor("#F1F5F9"),
            ]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))

        return table

    @staticmethod
    def _create_document(title, filename, story, in_memory=False):
        styles = ReportService._styles()

        story.insert(0, Spacer(1, 8))
        story.insert(0, Paragraph(
            ReportService._safe_text(title),
            styles["ReportTitle"],
        ))

        story.append(Spacer(1, 15))
        story.append(Paragraph(
            "Generated: " + datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            ),
            styles["BodyText"],
        ))

        output = BytesIO() if in_memory else None
        if not in_memory:
            report_folder = Path(current_app.config["REPORT_FOLDER"])
            report_folder.mkdir(parents=True, exist_ok=True)
            output = report_folder / filename

        document = SimpleDocTemplate(
            output,
            pagesize=A4,
            rightMargin=18 * mm,
            leftMargin=18 * mm,
            topMargin=18 * mm,
            bottomMargin=18 * mm,
            title=title,
            author="FraudShield AI",
        )

        document.build(story)
        return output.getvalue() if in_memory else filename

    @staticmethod
    def _add_ai_explanation(story, context, include_ai_explanation):
        if not include_ai_explanation:
            return

        if not current_app.config.get("GEMINI_API_KEY", "").strip():
            return

        try:
            from backend.app.services.ai.gemini_service import (
                GeminiService,
                GeminiServiceError,
            )

            prompt = (
                "Explain the following verified FraudShield AI report "
                "facts in beginner-friendly language. Do not invent "
                "metrics or data. Clearly distinguish interpretation "
                "from measured results."
            )

            explanation = GeminiService().generate_response(
                prompt,
                context=context,
            )

            styles = ReportService._styles()
            story.append(Paragraph(
                "AI-generated interpretation (not a measured metric)",
                styles["SectionHeading"],
            ))
            story.append(Paragraph(
                ReportService._safe_text(explanation).replace("\n", "<br/>"),
                styles["BodyText"],
            ))

        except Exception as exc:
            logger.warning(
                "Optional AI report explanation was unavailable: %s",
                type(exc).__name__,
            )

    @staticmethod
    def generate_dataset_report(
        dataset,
        include_ai_explanation=False,
        in_memory=False,
    ):
        analysis = dataset.analysis_metadata

        if not isinstance(analysis, dict):
            raise ValueError("Dataset analysis results are unavailable.")

        summary = analysis.get("summary")
        columns = analysis.get("columns")

        if not isinstance(summary, dict) or not isinstance(columns, list):
            raise ValueError("Dataset analysis results are invalid.")

        styles = ReportService._styles()
        story = []

        story.append(Paragraph("Dataset Information", styles["SectionHeading"]))

        info_rows = [["Property", "Value"]]
        for label, value in [
            ("Dataset", dataset.original_filename),
            ("Rows", summary.get("row_count")),
            ("Columns", summary.get("column_count")),
            ("Duplicate rows", summary.get("duplicate_rows")),
            ("Numeric columns", summary.get("numeric_columns")),
            ("Categorical columns", summary.get("categorical_columns")),
            ("Missing values", summary.get("total_missing_values")),
        ]:
            info_rows.append([
                ReportService._safe_text(label),
                ReportService._safe_text(value),
            ])

        story.append(ReportService._table(info_rows, [65 * mm, 95 * mm]))

        story.append(Paragraph("Column Analysis", styles["SectionHeading"]))

        column_rows = [[
            "Column",
            "Data type",
            "Missing",
            "Missing %",
            "Unique",
        ]]

        for column in columns:
            if not isinstance(column, dict):
                continue

            missing_percentage = column.get("missing_percentage")
            if ReportService._valid_number(missing_percentage):
                missing_percentage = f"{missing_percentage:.2f}%"
            else:
                missing_percentage = "Not available"

            column_rows.append([
                ReportService._safe_text(column.get("name")),
                ReportService._safe_text(column.get("data_type")),
                ReportService._safe_text(column.get("missing_values")),
                missing_percentage,
                ReportService._safe_text(column.get("unique_values")),
            ])

        if len(column_rows) > 1:
            story.append(ReportService._table(
                column_rows,
                [42 * mm, 35 * mm, 25 * mm, 28 * mm, 25 * mm],
            ))
        else:
            story.append(Paragraph(
                "No column details are available.",
                styles["BodyText"],
            ))

        numeric_details = []

        for column in columns:
            if not isinstance(column, dict):
                continue

            statistics = column.get("statistics")
            if not isinstance(statistics, dict):
                continue

            numeric_details.append([
                ReportService._safe_text(column.get("name")),
                ReportService._safe_text(statistics.get("mean")),
                ReportService._safe_text(statistics.get("median")),
                ReportService._safe_text(statistics.get("minimum")),
                ReportService._safe_text(statistics.get("maximum")),
            ])

        if numeric_details:
            story.append(Paragraph(
                "Numeric Column Statistics",
                styles["SectionHeading"],
            ))

            story.append(ReportService._table(
                [[
                    "Column", "Mean", "Median", "Minimum", "Maximum"
                ]] + numeric_details,
                [40 * mm, 30 * mm, 30 * mm, 30 * mm, 30 * mm],
            ))

        context = (
            f"Dataset: {dataset.original_filename}\n"
            f"Analysis summary: {summary}\n"
        )

        ReportService._add_ai_explanation(
            story,
            context,
            include_ai_explanation,
        )

        filename = f"report_{uuid.uuid4().hex}.pdf"

        report = ReportService._create_document(
            f"Dataset Analysis Report - {dataset.original_filename}",
            filename,
            story,
            in_memory=in_memory,
        )
        return filename, report

    @staticmethod
    def generate_automl_report(
        model,
        include_ai_explanation=False,
        in_memory=False,
    ):
        metrics_data = model.metrics

        if not isinstance(metrics_data, dict):
            raise ValueError("AutoML evaluation results are unavailable.")

        test_metrics = metrics_data.get("test_metrics")

        if not isinstance(test_metrics, dict) or not test_metrics:
            raise ValueError("AutoML test metrics are unavailable.")

        styles = ReportService._styles()
        story = []

        story.append(Paragraph(
            "Model Information",
            styles["SectionHeading"],
        ))

        info_rows = [
            ["Property", "Value"],
            ["Model", model.model_name],
            ["Algorithm", model.algorithm],
            ["Task type", model.task_type],
            ["Target column", model.target_column],
            ["Dataset ID", model.dataset_id],
            ["Training rows", metrics_data.get("training_rows")],
            ["Validation rows", metrics_data.get("validation_rows")],
            ["Testing rows", metrics_data.get("testing_rows")],
            ["Feature count", metrics_data.get("feature_count")],
        ]

        story.append(ReportService._table(
            [[
                ReportService._safe_text(value)
                for value in row
            ] for row in info_rows],
            [65 * mm, 95 * mm],
        ))

        story.append(Paragraph(
            "Test Evaluation Metrics",
            styles["SectionHeading"],
        ))

        metric_rows = [["Metric", "Measured value"]]

        for name, value in test_metrics.items():
            if ReportService._valid_number(value):
                formatted = f"{value:.6f}"
            else:
                formatted = "Not available"

            metric_rows.append([
                ReportService._safe_text(name),
                formatted,
            ])

        story.append(ReportService._table(
            metric_rows,
            [80 * mm, 80 * mm],
        ))

        comparison = metrics_data.get("comparison")

        if isinstance(comparison, list) and comparison:
            comparison_rows = [["Algorithm", "Validation score"]]

            for item in comparison:
                if not isinstance(item, dict):
                    continue

                score = item.get("validation_score")
                if ReportService._valid_number(score):
                    score = f"{score:.6f}"
                elif item.get("error"):
                    score = "Training/evaluation error"
                else:
                    score = "Not available"

                comparison_rows.append([
                    ReportService._safe_text(item.get("algorithm")),
                    score,
                ])

            if len(comparison_rows) > 1:
                story.append(Paragraph(
                    "Algorithm Comparison",
                    styles["SectionHeading"],
                ))
                story.append(ReportService._table(
                    comparison_rows,
                    [80 * mm, 80 * mm],
                ))

        context = (
            f"Algorithm: {model.algorithm}\n"
            f"Task type: {model.task_type}\n"
            f"Target: {model.target_column}\n"
            f"Test metrics: {test_metrics}\n"
            f"Training rows: {metrics_data.get('training_rows')}\n"
            f"Validation rows: {metrics_data.get('validation_rows')}\n"
            f"Testing rows: {metrics_data.get('testing_rows')}\n"
        )

        ReportService._add_ai_explanation(
            story,
            context,
            include_ai_explanation,
        )

        filename = f"report_{uuid.uuid4().hex}.pdf"

        report = ReportService._create_document(
            f"AutoML Evaluation Report - {model.model_name}",
            filename,
            story,
            in_memory=in_memory,
        )
        return filename, report

    @staticmethod
    def generate_fraud_prediction_report(prediction, in_memory=False):
        styles = ReportService._styles()
        story = [
            Paragraph("Prediction Information", styles["SectionHeading"]),
        ]

        probability = prediction.fraud_probability
        if ReportService._valid_number(probability):
            probability = f"{probability:.6f}"
        else:
            probability = "Not available"

        anomaly_score = prediction.anomaly_score
        if ReportService._valid_number(anomaly_score):
            anomaly_score = f"{anomaly_score:.6f}"
        else:
            anomaly_score = "Not available"

        prediction_rows = [
            ["Property", "Recorded value"],
            ["Prediction ID", prediction.id],
            ["Prediction type", prediction.prediction_type],
            ["Model", prediction.model_name],
            ["Predicted class", prediction.predicted_class],
            ["Fraud probability", probability],
            ["Anomaly score", anomaly_score],
            ["Risk category", prediction.risk_category],
            [
                "Created",
                prediction.created_at.isoformat()
                if prediction.created_at else None,
            ],
        ]
        story.append(ReportService._table(
            [
                [
                    ReportService._safe_text(value)
                    for value in row
                ]
                for row in prediction_rows
            ],
            [65 * mm, 95 * mm],
        ))

        metadata = prediction.result_metadata
        recommendation = (
            metadata.get("recommendation")
            if isinstance(metadata, dict)
            else None
        )
        if recommendation:
            story.append(Paragraph(
                "Model recommendation",
                styles["SectionHeading"],
            ))
            story.append(Paragraph(
                ReportService._safe_text(recommendation),
                styles["BodyText"],
            ))

        filename = f"report_{uuid.uuid4().hex}.pdf"
        report = ReportService._create_document(
            f"Fraud Prediction Report - {prediction.id}",
            filename,
            story,
            in_memory=in_memory,
        )
        return filename, report
