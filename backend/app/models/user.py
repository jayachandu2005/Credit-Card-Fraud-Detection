
from datetime import datetime, timezone

from werkzeug.security import check_password_hash, generate_password_hash

from backend.app.database.extensions import db


class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)

    email = db.Column(
        db.String(255),
        unique=True,
        nullable=False,
        index=True,
    )

    password_hash = db.Column(
        db.String(255),
        nullable=True,
    )

    full_name = db.Column(
        db.String(150),
        nullable=False,
    )

    role = db.Column(
        db.String(30),
        nullable=False,
        default="user",
    )

    is_active = db.Column(
        db.Boolean,
        nullable=False,
        default=True,
    )

    google_sub = db.Column(
        db.String(255),
        unique=True,
        nullable=True,
        index=True,
    )

    auth_provider = db.Column(
        db.String(30),
        nullable=False,
        default="password",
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

    datasets = db.relationship(
        "Dataset",
        back_populates="owner",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    predictions = db.relationship(
        "Prediction",
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    __table_args__ = (
        db.CheckConstraint(
            "role IN ('admin', 'user')",
            name="ck_users_valid_role",
        ),
        db.CheckConstraint(
            "auth_provider IN ('password', 'google', 'linked')",
            name="ck_users_valid_auth_provider",
        ),
    )

    def set_password(self, password):
        if not isinstance(password, str) or len(password) < 12:
            raise ValueError("Password must contain at least 12 characters.")

        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        if not self.password_hash or not isinstance(password, str):
            return False

        return check_password_hash(self.password_hash, password)

    def to_dict(self):
        return {
            "id": self.id,
            "email": self.email,
            "full_name": self.full_name,
            "role": self.role,
            "is_active": self.is_active,
            "auth_provider": self.auth_provider,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
