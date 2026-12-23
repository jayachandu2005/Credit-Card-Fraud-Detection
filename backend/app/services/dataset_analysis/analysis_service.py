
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
            inferred_type = "categorical"

            if pd.api.types.is_bool_dtype(series):
                inferred_type = "boolean"
            elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                inferred_type = "numeric"
            else:
                sample = series.dropna().astype(str).head(100)
                if len(sample) > 0:
                    parsed_dates = pd.to_datetime(sample, errors="coerce")
                    if parsed_dates.notna().mean() >= 0.8:
                        inferred_type = "date"

            details = {
                "name": str(column),
                "data_type": str(series.dtype),
                "inferred_type": inferred_type,
                "missing_values": int(series.isna().sum()),
                "missing_percentage": round(
                    float(series.isna().mean() * 100), 2
                ),
                "unique_values": int(series.nunique(dropna=True)),
                "is_constant": bool(
                    len(series.dropna()) > 0
                    and series.nunique(dropna=True) <= 1
                ),
                "is_identifier": bool(
                    len(series.dropna()) > 1
                    and series.nunique(dropna=True) == len(series.dropna())
                ),
            }

            if (
                pd.api.types.is_numeric_dtype(series)
                and not pd.api.types.is_bool_dtype(series)
            ):
                numeric_series = series.replace(
                    [np.inf, -np.inf], np.nan
                ).dropna()
                q1 = float(numeric_series.quantile(0.25)) if not numeric_series.empty else None
                q3 = float(numeric_series.quantile(0.75)) if not numeric_series.empty else None
                iqr = q3 - q1 if q1 is not None and q3 is not None else None
                outlier_count = 0
                if iqr is not None:
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr
                    outlier_count = int(
                        ((numeric_series < lower) | (numeric_series > upper)).sum()
                    )

                details["statistics"] = {
                    "mean": (
                        float(numeric_series.mean())
                        if not numeric_series.empty else None
                    ),
                    "mode": (
                        float(numeric_series.mode().iloc[0])
                        if not numeric_series.empty else None
                    ),
                    "median": (
                        float(numeric_series.median())
                        if not numeric_series.empty else None
                    ),
                    "variance": (
                        float(numeric_series.var())
                        if len(numeric_series) > 1 else None
                    ),
                    "minimum": (
                        float(numeric_series.min())
                        if not numeric_series.empty else None
                    ),
                    "maximum": (
                        float(numeric_series.max())
                        if not numeric_series.empty else None
                    ),
                    "quartile_1": q1,
                    "quartile_3": q3,
                    "standard_deviation": (
                        float(numeric_series.std())
                        if len(numeric_series) > 1 else None
                    ),
                    "outlier_count": outlier_count,
                    "invalid_value_count": int(
                        series.replace([np.inf, -np.inf], np.nan).isna().sum()
                        - int(series.isna().sum())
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
        total_missing = int(dataframe.isna().sum().sum())
        total_cells = int(dataframe.shape[0] * dataframe.shape[1])
        missing_penalty = (
            (total_missing / total_cells) * 100 if total_cells else 0
        )
        duplicate_penalty = (
            (duplicate_rows / len(dataframe)) * 100 if len(dataframe) else 0
        )
        quality_score = round(
            max(0.0, 100.0 - missing_penalty - duplicate_penalty),
            2,
        )

        insights = []
        recommendations = []
        if total_missing:
            insights.append(
                f"{total_missing} missing values were found across the dataset."
            )
            recommendations.append(
                "Review missing values; impute numeric features, add missing indicators, or exclude columns with unsuitable coverage."
            )
        if duplicate_rows:
            insights.append(
                f"{duplicate_rows} duplicate rows were detected."
            )
            recommendations.append(
                "Inspect duplicate rows and remove exact duplicates when they are unintended."
            )
        constant_columns = [
            item["name"] for item in column_details if item["is_constant"]
        ]
        if constant_columns:
            insights.append(
                "Constant columns: " + ", ".join(constant_columns[:10]) + "."
            )
        identifier_columns = [
            item["name"] for item in column_details if item["is_identifier"]
        ]
        if identifier_columns:
            insights.append(
                "Potential identifier columns: "
                + ", ".join(identifier_columns[:10])
                + "."
            )
            recommendations.append(
                "Exclude identifier columns from ML features because they usually do not generalize."
            )
        if numeric_columns:
            recommendations.append(
                "Scale numeric features when using distance-, margin-, or gradient-based algorithms."
            )
        if categorical_columns:
            recommendations.append(
                "Encode categorical features with one-hot or ordinal encoding based on their cardinality and meaning."
            )
        if not insights:
            insights.append(
                "No major missing-value, duplicate, constant, or identifier issues were detected."
            )
            recommendations.append(
                "Review the target distribution and validate data quality before model selection."
            )

        return {
            "summary": {
                "row_count": int(len(dataframe)),
                "column_count": int(len(dataframe.columns)),
                "duplicate_rows": duplicate_rows,
                "numeric_columns": len(numeric_columns),
                "categorical_columns": len(categorical_columns),
                "total_missing_values": int(
                    total_missing
                ),
                "quality_score": quality_score,
                "memory_usage_bytes": int(
                    dataframe.memory_usage(deep=True).sum()
                ),
            },
            "columns": column_details,
            "insights": insights,
            "recommendations": recommendations,
            "numeric_columns": [str(col) for col in numeric_columns],
            "categorical_columns": [
                str(col) for col in categorical_columns
            ],
        }

    @staticmethod
    def generate_chart_data(file_path, target_column=None, task_type=None):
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

        detected_target_column = None
        target_names = {
            "class", "target", "label", "fraud", "is_fraud",
            "fraudulent", "outcome", "y",
        }
        if task_type != "regression":
            if target_column in dataframe.columns:
                non_null = dataframe[target_column].dropna()
                if 1 < int(non_null.nunique()) <= 50:
                    detected_target_column = str(target_column)
            else:
                for column in dataframe.columns:
                    normalized = str(column).strip().lower()
                    if normalized in target_names:
                        non_null = dataframe[column].dropna()
                        if 1 < int(non_null.nunique()) <= 50:
                            detected_target_column = str(column)
                            break

        target_distribution = None
        if detected_target_column is not None:
            counts = dataframe[detected_target_column].value_counts(
                dropna=True
            ).head(20)
            target_distribution = {
                "column": detected_target_column,
                "categories": [
                    {
                        "label": str(category),
                        "count": int(count),
                    }
                    for category, count in counts.items()
                ],
            }

        return {
            "missing_values": missing_values,
            "numeric_distributions": numeric_distributions,
            "categorical_distributions": categorical_distributions,
            "correlation_matrix": correlation_matrix,
            "target_distribution": target_distribution,
        }
