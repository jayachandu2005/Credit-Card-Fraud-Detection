from uuid import uuid4
import pytest
from sqlalchemy.exc import IntegrityError

from backend.app import create_app
from backend.app.database.extensions import db
from backend.app.models import User, Dataset, Prediction


@pytest.fixture
def migrated_app():
    app = create_app({
        "TESTING": True,
        "SQLALCHEMY_DATABASE_URI": (
            "sqlite:///D:/credit-card-fraud-detection/"
            "credit-card-fraud-detection/backend/storage/"
            "fraudshield_migration_test.db"
        ),
    })

    with app.app_context():
        yield app
        db.session.rollback()
        db.session.remove()


def create_records():
    unique_id = uuid4().hex

    user = User(
        email=f"migration-{unique_id}@example.com",
        full_name="Migration Test",
        role="analyst",
    )
    user.set_password("MigrationTest@2026")

    db.session.add(user)
    db.session.flush()

    dataset = Dataset(
        owner_id=user.id,
        original_filename="migration_test.csv",
        stored_filename=f"migration_test_{unique_id}.csv",
        file_format="csv",
        file_size_bytes=1024,
        row_count=10,
        column_count=3,
        status="ready",
        dataset_type="general",
    )

    # Keep the remaining prediction creation and commit code unchanged.

    db.session.add(dataset)
    db.session.flush()

    prediction = Prediction(
        user_id=user.id,
        dataset_id=dataset.id,
        prediction_type="supervised",
        model_name="MigrationTestModel",
        predicted_class=0,
        fraud_probability=0.05,
        risk_category="neither_flagged",
    )

    db.session.add(prediction)
    db.session.commit()

    return user.id, dataset.id, prediction.id


def test_migrated_tables_accept_valid_records(migrated_app):
    with migrated_app.app_context():
        user_id, dataset_id, prediction_id = create_records()

        assert db.session.get(User, user_id) is not None
        assert db.session.get(Dataset, dataset_id) is not None
        assert db.session.get(Prediction, prediction_id) is not None


def test_dataset_deletion_sets_prediction_dataset_null(migrated_app):
    with migrated_app.app_context():
        user_id, dataset_id, prediction_id = create_records()

        dataset = db.session.get(Dataset, dataset_id)
        db.session.delete(dataset)
        db.session.commit()

        prediction = db.session.get(Prediction, prediction_id)

        assert prediction is not None
        assert prediction.dataset_id is None
        assert db.session.get(User, user_id) is not None


def test_user_deletion_cascades_related_records(migrated_app):
    with migrated_app.app_context():
        user_id, dataset_id, prediction_id = create_records()

        user = db.session.get(User, user_id)
        db.session.delete(user)
        db.session.commit()

        assert db.session.get(User, user_id) is None
        assert db.session.get(Dataset, dataset_id) is None
        assert db.session.get(Prediction, prediction_id) is None


def test_invalid_user_foreign_key_is_rejected(migrated_app):
    with migrated_app.app_context():
        prediction = Prediction(
            user_id=999999999,
            prediction_type="supervised",
            model_name="InvalidReferenceTest",
        )

        db.session.add(prediction)

        with pytest.raises(IntegrityError):
            db.session.commit()

        db.session.rollback()
