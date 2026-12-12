import pytest

from backend.app import create_app
from backend.app.database.extensions import db
from backend.app.models import User, Dataset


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
def test_user(app):
    with app.app_context():
        user = User(
            email="dataset@example.com",
            full_name="Dataset Owner",
        )
        user.set_password("StrongPassword123!")

        db.session.add(user)
        db.session.commit()

        return user.id


def test_dataset_creation(app, test_user):
    with app.app_context():
        dataset = Dataset(
            owner_id=test_user,
            original_filename="transactions.csv",
            stored_filename="unique-transactions.csv",
            file_size_bytes=1024,
            row_count=100,
            column_count=31,
        )

        db.session.add(dataset)
        db.session.commit()

        saved = db.session.get(Dataset, dataset.id)

        assert saved is not None
        assert saved.row_count == 100
        assert saved.status == "uploaded"


def test_dataset_belongs_to_correct_user(app, test_user):
    with app.app_context():
        dataset = Dataset(
            owner_id=test_user,
            original_filename="data.csv",
            stored_filename="owned-data.csv",
            file_size_bytes=2048,
        )

        db.session.add(dataset)
        db.session.commit()

        assert dataset.owner.id == test_user
        assert dataset in dataset.owner.datasets


def test_dataset_serialization_excludes_storage_path(app, test_user):
    with app.app_context():
        dataset = Dataset(
            owner_id=test_user,
            original_filename="private.csv",
            stored_filename="private-unique.csv",
            file_size_bytes=512,
        )

        db.session.add(dataset)
        db.session.commit()

        data = dataset.to_dict()

        assert data["original_filename"] == "private.csv"
        assert "stored_filename" not in data
        assert "owner_id" not in data


def test_dataset_rejects_negative_file_size(app, test_user):
    with app.app_context():
        dataset = Dataset(
            owner_id=test_user,
            original_filename="invalid.csv",
            stored_filename="invalid-unique.csv",
            file_size_bytes=-100,
        )

        db.session.add(dataset)

        with pytest.raises(Exception):
            db.session.commit()

        db.session.rollback()


def test_dataset_relationship(app, test_user):
    with app.app_context():
        dataset = Dataset(
            owner_id=test_user,
            original_filename="relationship.csv",
            stored_filename="relationship-unique.csv",
            file_size_bytes=100,
        )

        db.session.add(dataset)
        db.session.commit()

        user = db.session.get(User, test_user)

        assert len(user.datasets) == 1
        assert user.datasets[0].original_filename == "relationship.csv"