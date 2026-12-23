
"""Replace analyst role with admin and user roles.

Revision ID: a056f2a88a0d
Revises: df4aece8d946
"""

from alembic import op
import sqlalchemy as sa

revision = "a056f2a88a0d"
down_revision = "df4aece8d946"
branch_labels = None
depends_on = None


def _replace_role_constraint(allowed_roles):
    with op.batch_alter_table("users", recreate="always") as batch_op:
        batch_op.drop_constraint("ck_users_valid_role", type_="check")
        batch_op.create_check_constraint(
            "ck_users_valid_role",
            f"role IN ({allowed_roles})"
        )


def upgrade():
    bind = op.get_bind()

    if bind.dialect.name == "postgresql":
        op.drop_constraint(
            "ck_users_valid_role",
            "users",
            type_="check",
        )
        op.create_check_constraint(
            "ck_users_valid_role",
            "users",
            "role IN ('admin', 'analyst', 'user')",
        )
        op.execute(
            sa.text(
                "UPDATE users SET role = 'user' WHERE role = 'analyst'"
            )
        )
        op.drop_constraint(
            "ck_users_valid_role",
            "users",
            type_="check",
        )
        op.create_check_constraint(
            "ck_users_valid_role",
            "users",
            "role IN ('admin', 'user')",
        )
        return

    # Temporarily allow old and new roles.
    _replace_role_constraint("'admin', 'analyst', 'user'")

    # Convert existing analyst accounts to normal users.
    op.execute(
        sa.text(
            "UPDATE users SET role = 'user' WHERE role = 'analyst'"
        )
    )

    # Enforce only admin and user roles.
    _replace_role_constraint("'admin', 'user'")


def downgrade():
    raise RuntimeError(
        "This migration cannot be safely downgraded because "
        "the previous role system is incompatible with the "
        "current admin/user roles. Restore a database backup "
        "if rollback is required."
    )