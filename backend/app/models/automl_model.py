
from datetime import datetime, timezone

from backend.app.database.extensions import db


class AutoMLModel(db.Model):
    __tablename__ = "automl_models"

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
        nullable=False,
        index=True,
    )

    model_name = db.Column(db.String(150), nullable=False)
    algorithm = db.Column(db.String(100), nullable=False)
    task_type = db.Column(db.String(20), nullable=False)
    target_column = db.Column(db.String(255), nullable=False)

    artifact_filename = db.Column(
        db.String(255),
        unique=True,
        nullable=False,
    )

    status = db.Column(
        db.String(20),
        nullable=False,
        default="completed",
    )

    metrics = db.Column(db.JSON, nullable=True)

    created_at = db.Column(
        db.DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    owner = db.relationship("User")
    dataset = db.relationship("Dataset")

    __table_args__ = (
        db.CheckConstraint(
            "task_type IN ('classification', 'regression')",
            name="ck_automl_models_task_type",
        ),
        db.CheckConstraint(
            "status IN ('pending', 'training', 'completed', 'failed')",
            name="ck_automl_models_status",
        ),
    )

    def to_dict(self):
        return {
            "id": self.id,
            "dataset_id": self.dataset_id,
            "model_name": self.model_name,
            "algorithm": self.algorithm,
            "task_type": self.task_type,
            "target_column": self.target_column,
            "status": self.status,
            "metrics": self.metrics,
            "created_at": (
                self.created_at.isoformat()
                if self.created_at else None
            ),
        }
