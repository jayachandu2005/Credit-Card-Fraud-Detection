"""Support PDF reports for saved fraud predictions.

Revision ID: c38f4d0b12ae
Revises: b7c2d9e31a44
"""

from alembic import op
import sqlalchemy as sa


revision = "c38f4d0b12ae"
down_revision = "b7c2d9e31a44"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("reports", schema=None) as batch_op:
        batch_op.drop_constraint("ck_reports_source", type_="check")
        batch_op.drop_constraint("ck_reports_type", type_="check")
        batch_op.add_column(sa.Column("prediction_id", sa.Integer(), nullable=True))
        batch_op.create_foreign_key(
            "fk_reports_prediction_id_predictions",
            "predictions",
            ["prediction_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch_op.create_index(
            "ix_reports_prediction_id",
            ["prediction_id"],
            unique=False,
        )
        batch_op.create_check_constraint(
            "ck_reports_type",
            "report_type IN "
            "('dataset_analysis', 'automl_evaluation', 'fraud_prediction')",
        )
        batch_op.create_check_constraint(
            "ck_reports_source",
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
        )


def downgrade():
    with op.batch_alter_table("reports", schema=None) as batch_op:
        batch_op.drop_constraint("ck_reports_source", type_="check")
        batch_op.drop_constraint("ck_reports_type", type_="check")
        batch_op.drop_index("ix_reports_prediction_id")
        batch_op.drop_constraint(
            "fk_reports_prediction_id_predictions",
            type_="foreignkey",
        )
        batch_op.drop_column("prediction_id")
        batch_op.create_check_constraint(
            "ck_reports_type",
            "report_type IN ('dataset_analysis', 'automl_evaluation')",
        )
        batch_op.create_check_constraint(
            "ck_reports_source",
            """
            (
                report_type = 'dataset_analysis'
                AND dataset_id IS NOT NULL
                AND automl_model_id IS NULL
            )
            OR
            (
                report_type = 'automl_evaluation'
                AND automl_model_id IS NOT NULL
                AND dataset_id IS NULL
            )
            """,
        )
