from datetime import datetime, timezone

from backend.app.database.extensions import db


class Dataset(db.Model):
    __tablename__ = "datasets"

    id = db.Column(db.Integer, primary_key=True)

    owner_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        )

    original_filename = db.Column(
        db.String(255),
        nullable=False,
    )

    stored_filename = db.Column(
        db.String(255),
        nullable=False,
        unique=True,
    )

    file_format = db.Column(
        db.String(20),
        nullable=False,
        default="csv",
    )

    file_size_bytes = db.Column(
        db.BigInteger,
        nullable=False,
    )

    row_count = db.Column(db.BigInteger, nullable=True)
    column_count = db.Column(db.Integer, nullable=True)

    status = db.Column(
        db.String(30),
        nullable=False,
        default="uploaded",
    )

    dataset_type = db.Column(
        db.String(30),
        nullable=False,
        default="general",
    )

    target_column = db.Column(
        db.String(255),
        nullable=True,
    )

    task_type = db.Column(
        db.String(30),
        nullable=True,
    )

    analysis_metadata = db.Column(
        db.JSON,
        nullable=True,
    )

    created_at = db.Column(
        db.DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    updated_at = db.Column(
        db.DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

        # Relationships
    owner = db.relationship(
        "User",
        back_populates="datasets",
    )

    predictions = db.relationship(
        "Prediction",
        back_populates="dataset",
        passive_deletes=True,
    )


    __table_args__ = (
        db.CheckConstraint(
            "file_size_bytes >= 0",
            name="ck_datasets_nonnegative_file_size",
        ),
        db.CheckConstraint(
            "row_count IS NULL OR row_count >= 0",
            name="ck_datasets_nonnegative_rows",
        ),
        db.CheckConstraint(
            "column_count IS NULL OR column_count >= 0",
            name="ck_datasets_nonnegative_columns",
        ),
        db.CheckConstraint(
            "status IN ('uploaded', 'processing', 'ready', 'failed', 'deleted')",
            name="ck_datasets_valid_status",
        ),
        db.CheckConstraint(
            "dataset_type IN ('general', 'credit_card_fraud')",
            name="ck_datasets_valid_type",
        ),
        db.CheckConstraint(
            "task_type IS NULL OR task_type IN ('classification', 'regression')",
            name="ck_datasets_valid_task",
        ),
    )

    def to_dict(self):
        return {
            "id": self.id,
            "original_filename": self.original_filename,
            "file_format": self.file_format,
            "file_size_bytes": self.file_size_bytes,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "status": self.status,
            "dataset_type": self.dataset_type,
            "target_column": self.target_column,
            "task_type": self.task_type,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }