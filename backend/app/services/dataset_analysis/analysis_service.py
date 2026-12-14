
from pathlib import Path

import numpy as np
import pandas as pd
import csv


class DatasetAnalysisService:
    """Analyze uploaded tabular datasets and generate statistical summaries."""

    @staticmethod
    def analyze_csv(file_path):
        file_path = Path(file_path)

        if not file_path.is_file():
            raise FileNotFoundError("Dataset file was not found.")


        try:
            with file_path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as csv_file:
                reader = csv.reader(csv_file, strict=True)
                headers = next(reader, None)

        except (csv.Error, UnicodeDecodeError) as exc:
            raise ValueError(
                "Dataset CSV is invalid or malformed."
            ) from exc

        if not headers:
            raise ValueError("Dataset CSV is empty.")

        normalized_headers = [header.strip() for header in headers]

        if any(not header for header in normalized_headers):
            raise ValueError("Dataset contains an empty column name.")

        if len(normalized_headers) != len(set(normalized_headers)):
            raise ValueError("Dataset contains duplicate column names.")

        try:
            dataframe = pd.read_csv(file_path)
        except pd.errors.EmptyDataError as exc:
            raise ValueError("Dataset CSV is empty.") from exc
        except (pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise ValueError("Dataset CSV is invalid or malformed.") from exc

        if dataframe.empty:
            raise ValueError("Dataset contains no data rows.")

        if len(dataframe.columns) == 0:
            raise ValueError("Dataset contains no columns.")

        if not dataframe.columns.is_unique:
            raise ValueError("Dataset contains duplicate column names.")

        numeric_columns = dataframe.select_dtypes(
            include=[np.number]
        ).columns.tolist()

        categorical_columns = dataframe.select_dtypes(
            exclude=[np.number]
        ).columns.tolist()

        column_details = []

        for column in dataframe.columns:
            series = dataframe[column]

            details = {
                "name": str(column),
                "data_type": str(series.dtype),
                "missing_values": int(series.isna().sum()),
                "missing_percentage": round(
                    float(series.isna().mean() * 100), 2
                ),
                "unique_values": int(series.nunique(dropna=True)),
            }

            if pd.api.types.is_numeric_dtype(series):
                numeric_series = series.replace(
                    [np.inf, -np.inf], np.nan
                ).dropna()

                details["statistics"] = {
                    "mean": (
                        float(numeric_series.mean())
                        if not numeric_series.empty else None
                    ),
                    "median": (
                        float(numeric_series.median())
                        if not numeric_series.empty else None
                    ),
                    "minimum": (
                        float(numeric_series.min())
                        if not numeric_series.empty else None
                    ),
                    "maximum": (
                        float(numeric_series.max())
                        if not numeric_series.empty else None
                    ),
                    "standard_deviation": (
                        float(numeric_series.std())
                        if len(numeric_series) > 1 else None
                    ),
                }

            else:
                details["top_values"] = {
                    str(key): int(value)
                    for key, value in series.value_counts(
                        dropna=True
                    ).head(5).items()
                }

            column_details.append(details)

        duplicate_rows = int(dataframe.duplicated().sum())

        return {
            "summary": {
                "row_count": int(len(dataframe)),
                "column_count": int(len(dataframe.columns)),
                "duplicate_rows": duplicate_rows,
                "numeric_columns": len(numeric_columns),
                "categorical_columns": len(categorical_columns),
                "total_missing_values": int(
                    dataframe.isna().sum().sum()
                ),
                "memory_usage_bytes": int(
                    dataframe.memory_usage(deep=True).sum()
                ),
            },
            "columns": column_details,
            "numeric_columns": [str(col) for col in numeric_columns],
            "categorical_columns": [
                str(col) for col in categorical_columns
            ],
        }

    @staticmethod
    def generate_chart_data(file_path):
        """Generate frontend-ready chart data from a CSV dataset."""

        file_path = Path(file_path)

        if not file_path.is_file():
            raise FileNotFoundError("Dataset file was not found.")

        try:
            with file_path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as csv_file:
                reader = csv.reader(csv_file, strict=True)
                headers = next(reader, None)

        except (csv.Error, UnicodeDecodeError) as exc:
            raise ValueError(
                "Dataset CSV is invalid or malformed."
            ) from exc

        if not headers:
            raise ValueError("Dataset CSV is empty.")

        normalized_headers = [header.strip() for header in headers]

        if (
            any(not header for header in normalized_headers)
            or len(normalized_headers) != len(set(normalized_headers))
        ):
            raise ValueError("Dataset contains invalid or duplicate column names.")

        try:
            dataframe = pd.read_csv(file_path)
        except pd.errors.EmptyDataError as exc:
            raise ValueError("Dataset CSV is empty.") from exc
        except (pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise ValueError("Dataset CSV is invalid or malformed.") from exc

        if dataframe.empty:
            raise ValueError("Dataset contains no data rows.")

        if not dataframe.columns.is_unique:
            raise ValueError("Dataset contains duplicate column names.")

        numeric_columns = dataframe.select_dtypes(
            include=[np.number]
        ).columns.tolist()

        categorical_columns = dataframe.select_dtypes(
            exclude=[np.number]
        ).columns.tolist()

        missing_values = [
            {
                "column": str(column),
                "count": int(dataframe[column].isna().sum()),
            }
            for column in dataframe.columns
        ]

        numeric_distributions = []

        for column in numeric_columns[:10]:
            values = (
                dataframe[column]
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
                .to_numpy()
            )

            if len(values) == 0:
                continue

            counts, edges = np.histogram(
                values,
                bins=min(10, max(1, len(np.unique(values)))),
            )

            numeric_distributions.append({
                "column": str(column),
                "bins": [
                    {
                        "start": float(edges[index]),
                        "end": float(edges[index + 1]),
                        "count": int(counts[index]),
                    }
                    for index in range(len(counts))
                ],
            })

        categorical_distributions = []

        for column in categorical_columns[:10]:
            counts = dataframe[column].value_counts(
                dropna=True
            ).head(10)

            categorical_distributions.append({
                "column": str(column),
                "categories": [
                    {
                        "label": str(category),
                        "count": int(count),
                    }
                    for category, count in counts.items()
                ],
            })

        correlation_data = dataframe[
            numeric_columns[:10]
        ].replace([np.inf, -np.inf], np.nan)

        correlation = correlation_data.corr()

        correlation_matrix = {
            "columns": [str(column) for column in correlation.columns],
            "values": [
                [
                    float(value) if pd.notna(value) else None
                    for value in row
                ]
                for row in correlation.to_numpy()
            ],
        }

        return {
            "missing_values": missing_values,
            "numeric_distributions": numeric_distributions,
            "categorical_distributions": categorical_distributions,
            "correlation_matrix": correlation_matrix,
        }
