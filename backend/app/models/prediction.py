from datetime import datetime, timezone

from backend.app.database.extensions import db


class Prediction(db.Model):
    __tablename__ = "predictions"

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    dataset_id = db.Column(
        db.Integer,
        db.ForeignKey("datasets.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    prediction_type = db.Column(
        db.String(30),
        nullable=False,
    )

    model_name = db.Column(
        db.String(100),
        nullable=False,
    )

    model_version = db.Column(
        db.String(50),
        nullable=True,
    )

    predicted_class = db.Column(
        db.Integer,
        nullable=True,
    )

    fraud_probability = db.Column(
        db.Float,
        nullable=True,
    )

    anomaly_score = db.Column(
        db.Float,
        nullable=True,
    )

    risk_category = db.Column(
        db.String(40),
        nullable=True,
    )

    input_metadata = db.Column(
        db.JSON,
        nullable=True,
    )

    result_metadata = db.Column(
        db.JSON,
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )

    __table_args__ = (
        db.CheckConstraint(
            "prediction_type IN ('supervised', 'anomaly')",
            name="ck_predictions_valid_type",
        ),
        db.CheckConstraint(
            "predicted_class IS NULL OR predicted_class IN (0, 1)",
            name="ck_predictions_valid_class",
        ),
        db.CheckConstraint(
            "fraud_probability IS NULL OR "
            "(fraud_probability >= 0 AND fraud_probability <= 1)",
            name="ck_predictions_valid_probability",
        ),
        db.CheckConstraint(
            "risk_category IS NULL OR risk_category IN "
            "('both_flagged', 'supervised_only', 'anomaly_only', "
            "'neither_flagged', 'unclassified')",
            name="ck_predictions_valid_risk",
        ),
    )

    user = db.relationship("User", back_populates="predictions")
    dataset = db.relationship("Dataset", back_populates="predictions")

    def to_dict(self):
        return {
            "id": self.id,
            "dataset_id": self.dataset_id,
            "prediction_type": self.prediction_type,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "predicted_class": self.predicted_class,
            "fraud_probability": self.fraud_probability,
            "anomaly_score": self.anomaly_score,
            "risk_category": self.risk_category,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }