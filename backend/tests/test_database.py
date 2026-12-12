import pytest

from backend.app import create_app
from backend.app.database.extensions import db


class DatabaseTestRecord(db.Model):
    __tablename__ = "database_test_records"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False, unique=True)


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


def test_database_connection(app):
    with app.app_context():
        result = db.session.execute(db.text("SELECT 1")).scalar()

        assert result == 1


def test_database_table_creation(app):
    with app.app_context():
        inspector = db.inspect(db.engine)
        tables = inspector.get_table_names()

        assert "database_test_records" in tables


def test_database_insert_and_read(app):
    with app.app_context():
        record = DatabaseTestRecord(name="FraudShield Test")
        db.session.add(record)
        db.session.commit()

        saved_record = db.session.get(
            DatabaseTestRecord,
            record.id,
        )

        assert saved_record is not None
        assert saved_record.name == "FraudShield Test"


def test_database_transaction_rollback(app):
    with app.app_context():
        record = DatabaseTestRecord(name="Rollback Test")
        db.session.add(record)
        db.session.flush()

        db.session.rollback()

        saved_record = DatabaseTestRecord.query.filter_by(
            name="Rollback Test"
        ).first()

        assert saved_record is None


def test_database_rejects_duplicate_unique_value(app):
    with app.app_context():
        first = DatabaseTestRecord(name="Unique Test")
        db.session.add(first)
        db.session.commit()

        second = DatabaseTestRecord(name="Unique Test")
        db.session.add(second)

        with pytest.raises(Exception):
            db.session.commit()

        db.session.rollback()

        records = DatabaseTestRecord.query.filter_by(
            name="Unique Test"
        ).all()

        assert len(records) == 1