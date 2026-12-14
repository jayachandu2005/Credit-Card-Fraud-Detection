
import numpy as np
import pandas as pd
import pytest
import joblib

from backend.app.services.automl.training_service import AutoMLTrainingService


@pytest.fixture
def model_folder(tmp_path, monkeypatch):
    folder = tmp_path / "models"

    monkeypatch.setattr(
        "backend.app.services.automl.training_service.Config.MODEL_FOLDER",
        folder,
    )

    return folder


def test_classification_training(model_folder):
    rng = np.random.default_rng(42)
    rows = 200

    dataframe = pd.DataFrame({
        "amount": rng.uniform(1, 1000, rows),
        "transaction_count": rng.integers(1, 20, rows),
        "category": rng.choice(["online", "store", "mobile"], rows),
    })

    dataframe["target"] = (
        (dataframe["amount"] > 500) |
        (dataframe["transaction_count"] > 12)
    ).astype(int)

    csv_path = model_folder.parent / "classification.csv"
    dataframe.to_csv(csv_path, index=False)

    result = AutoMLTrainingService.train(
        file_path=csv_path,
        target_column="target",
        task_type="classification",
        owner_id=1,
        dataset_id=1,
    )

    assert result["task_type"] == "classification"
    assert result["algorithm"] in {
        "Logistic Regression",
        "Random Forest Classifier",
    }

    assert (
        result["training_rows"]
        + result["validation_rows"]
        + result["testing_rows"]
        == rows
    )

    assert 0 <= result["metrics"]["accuracy"] <= 1
    assert 0 <= result["metrics"]["f1_score"] <= 1

    artifact_path = model_folder / result["artifact_filename"]
    assert artifact_path.is_file()

    # Verify that the saved model can be reloaded and used.
    loaded_model = joblib.load(artifact_path)

    sample = pd.DataFrame({
        "amount": [750.0],
        "transaction_count": [15],
        "category": ["online"],
    })

    prediction = loaded_model.predict(sample)

    assert len(prediction) == 1
    assert prediction[0] in {"0", "1"}


def test_regression_training(model_folder):
    rng = np.random.default_rng(43)
    rows = 200

    amount = rng.uniform(1, 1000, rows)
    quantity = rng.uniform(1, 50, rows)

    dataframe = pd.DataFrame({
        "amount": amount,
        "quantity": quantity,
        "category": rng.choice(["A", "B", "C"], rows),
        "target": 2.5 * amount + 4.2 * quantity,
    })

    csv_path = model_folder.parent / "regression.csv"
    dataframe.to_csv(csv_path, index=False)

    result = AutoMLTrainingService.train(
        file_path=csv_path,
        target_column="target",
        task_type="regression",
        owner_id=2,
        dataset_id=2,
    )

    assert result["task_type"] == "regression"
    assert result["algorithm"] in {
        "Linear Regression",
        "Random Forest Regressor",
    }

    assert (
        result["training_rows"]
        + result["validation_rows"]
        + result["testing_rows"]
        == rows
    )

    assert result["metrics"]["mae"] >= 0
    assert result["metrics"]["rmse"] >= 0
    assert np.isfinite(result["metrics"]["r2_score"])

    artifact_path = model_folder / result["artifact_filename"]
    assert artifact_path.is_file()

    # Verify that the saved model can be reloaded and used.
    loaded_model = joblib.load(artifact_path)

    sample = pd.DataFrame({
        "amount": [500.0],
        "quantity": [10.0],
        "category": ["A"],
    })

    prediction = loaded_model.predict(sample)

    assert len(prediction) == 1
    assert np.isfinite(prediction[0])


def test_training_rejects_missing_target(model_folder):
    dataframe = pd.DataFrame({
        "feature": range(30),
        "target": range(30),
    })

    csv_path = model_folder.parent / "missing_target.csv"
    dataframe.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="target column"):
        AutoMLTrainingService.train(
            csv_path, "unknown", "regression", 1, 1
        )


def test_training_rejects_invalid_task_type(model_folder):
    dataframe = pd.DataFrame({
        "feature": range(30),
        "target": range(30),
    })

    csv_path = model_folder.parent / "invalid_task.csv"
    dataframe.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="Task type"):
        AutoMLTrainingService.train(
            csv_path, "target", "clustering", 1, 1
        )


def test_training_rejects_missing_target_values(model_folder):
    dataframe = pd.DataFrame({
        "feature": range(30),
        "target": [0] * 29 + [None],
    })

    csv_path = model_folder.parent / "missing_values.csv"
    dataframe.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="missing values"):
        AutoMLTrainingService.train(
            csv_path, "target", "classification", 1, 1
        )


def test_training_rejects_small_dataset(model_folder):
    dataframe = pd.DataFrame({
        "feature": range(10),
        "target": range(10),
    })

    csv_path = model_folder.parent / "small.csv"
    dataframe.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="At least 20 rows"):
        AutoMLTrainingService.train(
            csv_path, "target", "regression", 1, 1
        )
