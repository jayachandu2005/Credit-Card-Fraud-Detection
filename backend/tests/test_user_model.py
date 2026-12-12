import pytest

from backend.app import create_app
from backend.app.database.extensions import db
from backend.app.models import User


@pytest.fixture
def app():
    test_app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": "sqlite:///:memory:",
    })

    with test_app.app_context():
        db.create_all()
        yield test_app
        db.session.remove()
        db.drop_all()


def test_user_creation(app):
    with app.app_context():
        user = User(
            email="analyst@example.com",
            full_name="Test Analyst",
            role="analyst",
        )
        user.set_password("StrongPassword123!")

        db.session.add(user)
        db.session.commit()

        saved_user = db.session.get(User, user.id)

        assert saved_user is not None
        assert saved_user.email == "analyst@example.com"
        assert saved_user.role == "analyst"


def test_password_is_hashed(app):
    with app.app_context():
        user = User(
            email="hash@example.com",
            full_name="Hash Test",
        )
        user.set_password("StrongPassword123!")

        assert user.password_hash != "StrongPassword123!"
        assert user.check_password("StrongPassword123!") is True
        assert user.check_password("WrongPassword123!") is False


def test_password_minimum_length(app):
    with app.app_context():
        user = User(
            email="short@example.com",
            full_name="Short Password Test",
        )

        with pytest.raises(ValueError):
            user.set_password("short")


def test_user_serialization_excludes_password(app):
    with app.app_context():
        user = User(
            email="safe@example.com",
            full_name="Safe User",
            role="student",
        )
        user.set_password("StrongPassword123!")

        db.session.add(user)
        db.session.commit()

        data = user.to_dict()

        assert "password_hash" not in data
        assert "password" not in data
        assert data["email"] == "safe@example.com"


def test_duplicate_email_rejected(app):
    with app.app_context():
        first = User(
            email="duplicate@example.com",
            full_name="First User",
        )
        first.set_password("StrongPassword123!")

        db.session.add(first)
        db.session.commit()

        second = User(
            email="duplicate@example.com",
            full_name="Second User",
        )
        second.set_password("AnotherPassword123!")

        db.session.add(second)

        with pytest.raises(Exception):
            db.session.commit()

        db.session.rollback()

        users = User.query.filter_by(
            email="duplicate@example.com"
        ).all()

        assert len(users) == 1