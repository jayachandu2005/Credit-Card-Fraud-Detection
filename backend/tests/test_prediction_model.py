import pytest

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
            email="prediction@example.com",
            full_name="Prediction User",
        )
        user.set_password("StrongPassword123!")

        db.session.add(user)
        db.session.flush()

        dataset = Dataset(
            owner_id=user.id,
            original_filename="transactions.csv",
            stored_filename="prediction-transactions.csv",
            file_size_bytes=1000,
        )

        db.session.add(dataset)
        db.session.commit()

        return user.id, dataset.id


def test_supervised_prediction(app, records):
    with app.app_context():
        user_id, dataset_id = records

        prediction = Prediction(
            user_id=user_id,
            dataset_id=dataset_id,
            prediction_type="supervised",
            model_name="LogisticRegression",
            predicted_class=1,
            fraud_probability=0.92,
            risk_category="supervised_only",
        )

        db.session.add(prediction)
        db.session.commit()

        saved = db.session.get(Prediction, prediction.id)

        assert saved.predicted_class == 1
        assert saved.fraud_probability == 0.92


def test_anomaly_prediction_keeps_score_separate(app, records):
    with app.app_context():
        user_id, dataset_id = records

        prediction = Prediction(
            user_id=user_id,
            dataset_id=dataset_id,
            prediction_type="anomaly",
            model_name="IsolationForest",
            anomaly_score=-0.35,
            risk_category="anomaly_only",
        )

        db.session.add(prediction)
        db.session.commit()

        assert prediction.anomaly_score == -0.35
        assert prediction.fraud_probability is None


def test_prediction_rejects_invalid_probability(app, records):
    with app.app_context():
        user_id, dataset_id = records

        prediction = Prediction(
            user_id=user_id,
            dataset_id=dataset_id,
            prediction_type="supervised",
            model_name="LogisticRegression",
            fraud_probability=1.5,
        )

        db.session.add(prediction)

        with pytest.raises(Exception):
            db.session.commit()

        db.session.rollback()


def test_prediction_rejects_invalid_class(app, records):
    with app.app_context():
        user_id, dataset_id = records

        prediction = Prediction(
            user_id=user_id,
            dataset_id=dataset_id,
            prediction_type="supervised",
            model_name="LogisticRegression",
            predicted_class=2,
        )

        db.session.add(prediction)

        with pytest.raises(Exception):
            db.session.commit()

        db.session.rollback()


def test_prediction_serialization(app, records):
    with app.app_context():
        user_id, dataset_id = records

        prediction = Prediction(
            user_id=user_id,
            dataset_id=dataset_id,
            prediction_type="supervised",
            model_name="LogisticRegression",
            predicted_class=0,
            fraud_probability=0.01,
        )

        db.session.add(prediction)
        db.session.commit()

        data = prediction.to_dict()

        assert data["model_name"] == "LogisticRegression"
        assert data["fraud_probability"] == 0.01
        assert "input_metadata" not in data
        assert "user_id" not in data