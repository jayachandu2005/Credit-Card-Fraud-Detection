
import pytest
from sqlalchemy.exc import IntegrityError

from backend.app import create_app
from backend.app.database.extensions import db
from backend.app.models import User, Dataset, Prediction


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


@pytest.fixture
def records(app):
    with app.app_context():
        user = User(
            email="integrity@example.com",
            full_name="Integrity Test User",
        )
        user.set_password("StrongPassword123!")

        db.session.add(user)
        db.session.flush()

        dataset = Dataset(
            owner_id=user.id,
            original_filename="integrity.csv",
            stored_filename="integrity-test.csv",
            file_size_bytes=1024,
        )

        db.session.add(dataset)
        db.session.flush()

        prediction = Prediction(
            user_id=user.id,
            dataset_id=dataset.id,
            prediction_type="supervised",
            model_name="LogisticRegression",
            predicted_class=1,
            fraud_probability=0.95,
        )

        db.session.add(prediction)
        db.session.commit()

        return user.id, dataset.id, prediction.id


def test_sqlite_foreign_keys_are_enabled(app):
    with app.app_context():
        enabled = db.session.execute(
            db.text("PRAGMA foreign_keys")
        ).scalar()

        assert enabled == 1


def test_dataset_deletion_sets_prediction_dataset_id_null(app, records):
    with app.app_context():
        user_id, dataset_id, prediction_id = records

        dataset = db.session.get(Dataset, dataset_id)
        db.session.delete(dataset)
        db.session.commit()

        prediction = db.session.get(Prediction, prediction_id)

        assert prediction is not None
        assert prediction.user_id == user_id
        assert prediction.dataset_id is None


def test_user_deletion_cascades_related_records(app, records):
    with app.app_context():
        user_id, dataset_id, prediction_id = records

        user = db.session.get(User, user_id)
        db.session.delete(user)
        db.session.commit()

        assert db.session.get(User, user_id) is None
        assert db.session.get(Dataset, dataset_id) is None
        assert db.session.get(Prediction, prediction_id) is None


def test_database_rejects_invalid_user_reference(app):
    with app.app_context():
        prediction = Prediction(
            user_id=999999,
            dataset_id=None,
            prediction_type="supervised",
            model_name="LogisticRegression",
            predicted_class=0,
        )

        db.session.add(prediction)

        with pytest.raises(IntegrityError):
            db.session.commit()

        db.session.rollback()
