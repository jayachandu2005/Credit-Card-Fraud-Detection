"""Add Google identity and password reset support.

Revision ID: b7c2d9e31a44
Revises: f1ea0b10f639
"""

from alembic import op
import sqlalchemy as sa


revision = "b7c2d9e31a44"
down_revision = "f1ea0b10f639"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.alter_column("password_hash", existing_type=sa.String(length=255), nullable=True)
        batch_op.add_column(sa.Column("google_sub", sa.String(length=255), nullable=True))
        batch_op.add_column(sa.Column("auth_provider", sa.String(length=30), nullable=False, server_default="password"))
        batch_op.create_index(batch_op.f("ix_users_google_sub"), ["google_sub"], unique=True)
        batch_op.create_check_constraint(
            "ck_users_valid_auth_provider",
            "auth_provider IN ('password', 'google', 'linked')",
        )

    op.create_table(
        "password_reset_tokens",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("token_hash"),
    )
    with op.batch_alter_table("password_reset_tokens", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_password_reset_tokens_token_hash"), ["token_hash"], unique=True)
        batch_op.create_index(batch_op.f("ix_password_reset_tokens_user_id"), ["user_id"], unique=False)


def downgrade():
    with op.batch_alter_table("password_reset_tokens", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_password_reset_tokens_user_id"))
        batch_op.drop_index(batch_op.f("ix_password_reset_tokens_token_hash"))
    op.drop_table("password_reset_tokens")

    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.drop_constraint("ck_users_valid_auth_provider", type_="check")
        batch_op.drop_index(batch_op.f("ix_users_google_sub"))
        batch_op.drop_column("auth_provider")
        batch_op.drop_column("google_sub")
        batch_op.alter_column("password_hash", existing_type=sa.String(length=255), nullable=False)
