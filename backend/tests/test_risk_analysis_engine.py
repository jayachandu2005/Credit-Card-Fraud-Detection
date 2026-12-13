
import numpy as np
import pandas as pd
import pytest

from unittest.mock import MagicMock

from src.pipeline.risk_analysis_engine import RiskAnalysisEngine


@pytest.fixture
def engine():
    """Create an engine with controlled mock models."""

    obj = RiskAnalysisEngine.__new__(RiskAnalysisEngine)

    obj.feature_columns = ["Time", "V1", "Amount"]
    obj.threshold = 0.10

    obj.supervised_model = MagicMock()
    obj.anomaly_model = MagicMock()

    return obj


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "Time": [100, 200, 300, 400],
        "V1": [0.1, 0.2, 0.3, 0.4],
        "Amount": [10.0, 20.0, 30.0, 40.0]
    })


def test_all_four_risk_categories(engine, sample_data):

    engine.supervised_model.predict.return_value = np.array(
        [1, 1, 0, 0]
    )

    engine.supervised_model.predict_proba.return_value = np.array([
        [0.1, 0.9],
        [0.2, 0.8],
        [0.8, 0.2],
        [0.9, 0.1]
    ])

    engine.anomaly_model.decision_function.return_value = np.array([
        -0.20,
        -0.05,
        -0.20,
        -0.05
    ])

    result = engine.analyze(sample_data)

    expected = [
        "BOTH_MODELS_FLAGGED",
        "SUPERVISED_MODEL_ONLY",
        "ANOMALY_MODEL_ONLY",
        "NEITHER_MODEL_FLAGGED"
    ]

    assert result["Risk_Category"].tolist() == expected

    assert result["Supervised_Prediction"].tolist() == [1, 1, 0, 0]

    assert result["Isolation_Forest_Flag"].tolist() == [1, 0, 1, 0]


def test_feature_order_is_corrected(engine, sample_data):

    shuffled = sample_data[["Amount", "Time", "V1"]]

    result = engine.validate_input(shuffled)

    assert result.columns.tolist() == engine.feature_columns


def test_missing_feature_rejected(engine, sample_data):

    invalid = sample_data.drop(columns=["V1"])

    with pytest.raises(ValueError, match="Feature mismatch"):
        engine.validate_input(invalid)


def test_extra_feature_rejected(engine, sample_data):

    invalid = sample_data.copy()
    invalid["Extra"] = 1

    with pytest.raises(ValueError, match="Feature mismatch"):
        engine.validate_input(invalid)


def test_duplicate_columns_rejected(engine, sample_data):

    invalid = sample_data.copy()
    invalid.columns = ["Time", "V1", "V1"]

    with pytest.raises(ValueError, match="Duplicate"):
        engine.validate_input(invalid)


def test_empty_input_rejected(engine):

    invalid = pd.DataFrame(columns=engine.feature_columns)

    with pytest.raises(ValueError, match="empty"):
        engine.validate_input(invalid)


def test_non_dataframe_input_rejected(engine):

    with pytest.raises(TypeError, match="DataFrame"):
        engine.validate_input([[1, 2, 3]])


def test_non_numeric_input_rejected(engine, sample_data):

    invalid = sample_data.copy()
    invalid["Amount"] = invalid["Amount"].astype(object)
    invalid.loc[0, "Amount"] = "invalid"

    with pytest.raises((ValueError, TypeError)):
        engine.validate_input(invalid)


def test_infinite_values_rejected(engine, sample_data):

    invalid = sample_data.copy()
    invalid.loc[0, "Amount"] = np.inf

    with pytest.raises(ValueError, match="non-finite"):
        engine.validate_input(invalid)


def test_nan_values_rejected(engine, sample_data):

    invalid = sample_data.copy()
    invalid.loc[0, "Amount"] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        engine.validate_input(invalid)


def test_no_combined_probability_generated(engine, sample_data):

    engine.supervised_model.predict.return_value = np.array([1, 0, 1, 0])

    engine.supervised_model.predict_proba.return_value = np.array([
        [0.1, 0.9],
        [0.8, 0.2],
        [0.2, 0.8],
        [0.9, 0.1]
    ])

    engine.anomaly_model.decision_function.return_value = np.array([
        -0.2, -0.05, -0.2, -0.05
    ])

    result = engine.analyze(sample_data)

    assert "Fraud_Probability" in result.columns
    assert "Anomaly_Score" in result.columns

    assert "Combined_Probability" not in result.columns


def test_output_does_not_contain_target_column(engine, sample_data):

    engine.supervised_model.predict.return_value = np.array([0, 0, 0, 0])

    engine.supervised_model.predict_proba.return_value = np.array([
        [0.9, 0.1]
    ] * 4)

    engine.anomaly_model.decision_function.return_value = np.array([
        -0.05, -0.05, -0.05, -0.05
    ])

    result = engine.analyze(sample_data)

    assert "Class" not in result.columns
    assert len(result) == len(sample_data)


def test_missing_csv_rejected(engine, tmp_path):

    missing_file = tmp_path / "missing.csv"

    with pytest.raises(Exception):
        engine.analyze_csv(missing_file)
