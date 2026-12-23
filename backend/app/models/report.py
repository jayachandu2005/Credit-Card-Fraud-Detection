
from datetime import datetime, timezone

from backend.app.database.extensions import db


class Report(db.Model):
    __tablename__ = "reports"

    id = db.Column(db.Integer, primary_key=True)

    owner_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    dataset_id = db.Column(
        db.Integer,
        db.ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    automl_model_id = db.Column(
        db.Integer,
        db.ForeignKey("automl_models.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    prediction_id = db.Column(
        db.Integer,
        db.ForeignKey("predictions.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    title = db.Column(
        db.String(200),
        nullable=False,
    )

    report_type = db.Column(
        db.String(30),
        nullable=False,
    )

    status = db.Column(
        db.String(20),
        nullable=False,
        default="generating",
        index=True,
    )

    summary = db.Column(
        db.Text,
        nullable=True,
    )

    filename = db.Column(
        db.String(255),
        unique=True,
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )

    owner = db.relationship("User")
    dataset = db.relationship("Dataset")
    automl_model = db.relationship("AutoMLModel")
    prediction = db.relationship("Prediction")

    __table_args__ = (
        db.CheckConstraint(
            "report_type IN "
            "('dataset_analysis', 'automl_evaluation', 'fraud_prediction')",
            name="ck_reports_type",
        ),
        db.CheckConstraint(
            "status IN ('generating', 'completed', 'failed')",
            name="ck_reports_status",
        ),
        db.CheckConstraint(
            """
            (
                report_type = 'dataset_analysis'
                AND dataset_id IS NOT NULL
                AND automl_model_id IS NULL
                AND prediction_id IS NULL
            )
            OR
            (
                report_type = 'automl_evaluation'
                AND automl_model_id IS NOT NULL
                AND dataset_id IS NULL
                AND prediction_id IS NULL
            )
            OR
            (
                report_type = 'fraud_prediction'
                AND prediction_id IS NOT NULL
                AND dataset_id IS NULL
                AND automl_model_id IS NULL
            )
            """,
            name="ck_reports_source",
        ),
    )

    def to_dict(self):
        return {
            "id": self.id,
            "title": self.title,
            "report_type": self.report_type,
            "dataset_id": self.dataset_id,
            "automl_model_id": self.automl_model_id,
            "prediction_id": self.prediction_id,
            "status": self.status,
            "summary": self.summary,
            "created_at": (
                self.created_at.isoformat()
                if self.created_at else None
            ),
        }
