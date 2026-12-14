
import pandas as pd
import pytest

from backend.app.services.dataset_analysis.analysis_service import (
    DatasetAnalysisService,
)


def test_analyze_numeric_and_categorical_columns(tmp_path):
    file_path = tmp_path / "sample.csv"

    pd.DataFrame({
        "Age": [20, 30, 40],
        "Amount": [100.0, 200.0, 300.0],
        "Category": ["A", "B", "A"],
    }).to_csv(file_path, index=False)

    result = DatasetAnalysisService.analyze_csv(file_path)

    assert result["summary"]["row_count"] == 3
    assert result["summary"]["column_count"] == 3
    assert result["summary"]["numeric_columns"] == 2
    assert result["summary"]["categorical_columns"] == 1

    age = next(
        col for col in result["columns"] if col["name"] == "Age"
    )

    assert age["statistics"]["mean"] == 30.0
    assert age["statistics"]["minimum"] == 20.0
    assert age["statistics"]["maximum"] == 40.0


def test_missing_values_are_counted(tmp_path):
    file_path = tmp_path / "missing.csv"

    pd.DataFrame({
        "Age": [20, None, 40],
        "Category": ["A", None, "B"],
    }).to_csv(file_path, index=False)

    result = DatasetAnalysisService.analyze_csv(file_path)

    assert result["summary"]["total_missing_values"] == 2

    age = next(
        col for col in result["columns"] if col["name"] == "Age"
    )

    assert age["missing_values"] == 1
    assert age["missing_percentage"] == pytest.approx(33.33)


def test_duplicate_rows_are_counted(tmp_path):
    file_path = tmp_path / "duplicates.csv"

    pd.DataFrame({
        "A": [1, 1, 2],
        "B": ["X", "X", "Y"],
    }).to_csv(file_path, index=False)

    result = DatasetAnalysisService.analyze_csv(file_path)

    assert result["summary"]["duplicate_rows"] == 1


def test_categorical_top_values(tmp_path):
    file_path = tmp_path / "categories.csv"

    pd.DataFrame({
        "Category": ["A", "A", "A", "B", "B", "C"],
    }).to_csv(file_path, index=False)

    result = DatasetAnalysisService.analyze_csv(file_path)

    category = result["columns"][0]

    assert category["top_values"]["A"] == 3
    assert category["top_values"]["B"] == 2


def test_empty_dataset_rejected(tmp_path):
    file_path = tmp_path / "empty.csv"
    file_path.write_text("")

    with pytest.raises(ValueError, match="empty"):
        DatasetAnalysisService.analyze_csv(file_path)


def test_missing_file_rejected(tmp_path):
    file_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        DatasetAnalysisService.analyze_csv(file_path)


def test_malformed_csv_rejected(tmp_path):
    file_path = tmp_path / "malformed.csv"
    file_path.write_text(
        'Name,Age\n"John,20\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid or malformed"):
        DatasetAnalysisService.analyze_csv(file_path)


def test_constant_numeric_column(tmp_path):
    file_path = tmp_path / "constant.csv"

    pd.DataFrame({
        "Value": [5, 5, 5],
    }).to_csv(file_path, index=False)

    result = DatasetAnalysisService.analyze_csv(file_path)

    statistics = result["columns"][0]["statistics"]

    assert statistics["mean"] == 5.0
    assert statistics["standard_deviation"] == 0.0

def test_duplicate_csv_headers_are_rejected(tmp_path):
    file_path = tmp_path / "duplicate_headers.csv"
    file_path.write_text(
        "Age,Age\n20,25\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate column names"):
        DatasetAnalysisService.analyze_csv(file_path)


def test_whitespace_duplicate_csv_headers_are_rejected(tmp_path):
    file_path = tmp_path / "whitespace_headers.csv"
    file_path.write_text(
        "Age, Age \n20,25\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate column names"):
        DatasetAnalysisService.analyze_csv(file_path)

def test_chart_data_contains_all_four_chart_types(tmp_path):
    file_path = tmp_path / "charts.csv"

    pd.DataFrame({
        "Age": [20, 30, 40, 50],
        "Amount": [100, 200, 300, 400],
        "Category": ["A", "B", "A", "C"],
    }).to_csv(file_path, index=False)

    result = DatasetAnalysisService.generate_chart_data(file_path)

    assert "missing_values" in result
    assert "numeric_distributions" in result
    assert "categorical_distributions" in result
    assert "correlation_matrix" in result


def test_chart_missing_values_are_correct(tmp_path):
    file_path = tmp_path / "missing_charts.csv"

    pd.DataFrame({
        "Age": [20, None, 40],
        "Category": ["A", None, "B"],
    }).to_csv(file_path, index=False)

    result = DatasetAnalysisService.generate_chart_data(file_path)

    missing = {
        item["column"]: item["count"]
        for item in result["missing_values"]
    }

    assert missing["Age"] == 1
    assert missing["Category"] == 1


def test_numeric_histogram_counts_match_valid_rows(tmp_path):
    file_path = tmp_path / "numeric_charts.csv"

    pd.DataFrame({
        "Amount": [10, 20, 30, 40, 50],
    }).to_csv(file_path, index=False)

    result = DatasetAnalysisService.generate_chart_data(file_path)

    histogram = result["numeric_distributions"][0]

    assert histogram["column"] == "Amount"
    assert sum(item["count"] for item in histogram["bins"]) == 5


def test_categorical_chart_returns_top_ten_values(tmp_path):
    file_path = tmp_path / "category_charts.csv"

    pd.DataFrame({
        "Category": [
            "A", "A", "A", "B", "B",
            "C", "D", "E", "F", "G",
            "H", "I", "J", "K",
        ],
    }).to_csv(file_path, index=False)

    result = DatasetAnalysisService.generate_chart_data(file_path)

    categories = result["categorical_distributions"][0]["categories"]

    assert len(categories) == 10
    assert categories[0]["label"] == "A"
    assert categories[0]["count"] == 3


def test_correlation_matrix_values_are_correct(tmp_path):
    file_path = tmp_path / "correlation.csv"

    pd.DataFrame({
        "A": [1, 2, 3, 4],
        "B": [2, 4, 6, 8],
    }).to_csv(file_path, index=False)

    result = DatasetAnalysisService.generate_chart_data(file_path)

    matrix = result["correlation_matrix"]

    assert matrix["columns"] == ["A", "B"]
    assert matrix["values"][0][0] == pytest.approx(1.0)
    assert matrix["values"][0][1] == pytest.approx(1.0)
    assert matrix["values"][1][0] == pytest.approx(1.0)
    assert matrix["values"][1][1] == pytest.approx(1.0)


def test_chart_generation_with_only_categorical_columns(tmp_path):
    file_path = tmp_path / "categorical_only.csv"

    pd.DataFrame({
        "City": ["Delhi", "Mumbai", "Delhi"],
        "Category": ["A", "B", "A"],
    }).to_csv(file_path, index=False)

    result = DatasetAnalysisService.generate_chart_data(file_path)

    assert result["numeric_distributions"] == []
    assert result["correlation_matrix"]["columns"] == []
    assert result["correlation_matrix"]["values"] == []
    assert len(result["categorical_distributions"]) == 2
