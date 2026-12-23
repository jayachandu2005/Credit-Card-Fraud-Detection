from io import BytesIO
from pathlib import Path
import uuid

import joblib
import numpy as np
import pandas as pd

from flask import current_app, has_app_context

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.app.core.config import Config


class AutoMLTrainingService:
    """Train and compare machine learning models on uploaded CSV datasets."""

    MAX_ROWS = 50_000
    MAX_FEATURES = 100
    MIN_ROWS = 20
    RANDOM_STATE = 42

    @staticmethod
    def _load_dataset(file_path):
        if isinstance(file_path, pd.DataFrame):
            dataframe = file_path.copy()
            if dataframe.empty:
                raise ValueError("Dataset contains no data rows.")
            if not dataframe.columns.is_unique:
                raise ValueError("Dataset contains duplicate columns.")
            if any(
                not isinstance(column, str) or not column.strip()
                for column in dataframe.columns
            ):
                raise ValueError("Dataset contains invalid column names.")
            if len(dataframe) > AutoMLTrainingService.MAX_ROWS:
                raise ValueError(
                    "Dataset exceeds the 50,000-row training limit."
                )
            return dataframe

        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError("Dataset file was not found.")

        try:
            dataframe = pd.read_csv(path)
        except (
            pd.errors.ParserError,
            UnicodeDecodeError,
            pd.errors.EmptyDataError,
        ) as exc:
            raise ValueError(
                "Dataset CSV is invalid or malformed."
            ) from exc

        if dataframe.empty:
            raise ValueError("Dataset contains no data rows.")

        if not dataframe.columns.is_unique:
            raise ValueError("Dataset contains duplicate columns.")

        if any(
            not isinstance(column, str) or not column.strip()
            for column in dataframe.columns
        ):
            raise ValueError("Dataset contains invalid column names.")

        if len(dataframe) > AutoMLTrainingService.MAX_ROWS:
            raise ValueError(
                "Dataset exceeds the 50,000-row training limit."
            )

        return dataframe

    @staticmethod
    def _prepare_data(dataframe, target_column, task_type):
        if (
            not isinstance(target_column, str)
            or target_column not in dataframe.columns
        ):
            raise ValueError("Selected target column does not exist.")

        if task_type not in {"classification", "regression"}:
            raise ValueError(
                "Task type must be classification or regression."
            )

        if len(dataframe) < AutoMLTrainingService.MIN_ROWS:
            raise ValueError("At least 20 rows are required for training.")

        features = dataframe.drop(columns=[target_column]).copy()
        target = dataframe[target_column].copy()

        if features.empty:
            raise ValueError(
                "Dataset must contain at least one feature column."
            )

        if len(features.columns) > AutoMLTrainingService.MAX_FEATURES:
            raise ValueError(
                "Dataset exceeds the 100-feature training limit."
            )

        if target.isna().any():
            raise ValueError("Target column contains missing values.")

        if target.nunique() < 2:
            raise ValueError(
                "Target column must contain at least two unique values."
            )

        if task_type == "classification":
            if target.nunique() > 50:
                raise ValueError(
                    "Classification supports at most 50 target classes."
                )

            if target.value_counts().min() < 2:
                raise ValueError(
                    "Each classification class must contain at least two rows."
                )

            target = target.astype(str)

        else:
            target = pd.to_numeric(target, errors="coerce")

            if target.isna().any() or not np.isfinite(target).all():
                raise ValueError(
                    "Regression target must contain finite numeric values."
                )

            if target.nunique() < 2:
                raise ValueError(
                    "Regression target must contain at least two distinct values."
                )

        features = features.replace([np.inf, -np.inf], np.nan)

        valid_features = [
            column
            for column in features.columns
            if not features[column].isna().all()
        ]

        features = features[valid_features]

        if features.empty:
            raise ValueError(
                "No usable feature columns remain after validation."
            )

        if features.select_dtypes(
            include=["datetime", "datetimetz"]
        ).columns.size:
            raise ValueError(
                "Datetime features must be converted before AutoML training."
            )

        return features, target

    @staticmethod
    def _build_preprocessor(features):
        numeric_columns = features.select_dtypes(
            include=["number", "bool"]
        ).columns.tolist()

        categorical_columns = [
            column
            for column in features.columns
            if column not in numeric_columns
        ]

        transformers = []

        if numeric_columns:
            numeric_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])

            transformers.append((
                "numeric",
                numeric_pipeline,
                numeric_columns,
            ))

        if categorical_columns:
            categorical_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                )),
            ])

            transformers.append((
                "categorical",
                categorical_pipeline,
                categorical_columns,
            ))

        if not transformers:
            raise ValueError(
                "No supported feature columns were found."
            )

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

    @staticmethod
    def _get_candidates(task_type):
        if task_type == "classification":
            return {
                "Logistic Regression": LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
                "Random Forest Classifier": RandomForestClassifier(
                    n_estimators=100,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    n_jobs=1,
                    random_state=42,
                ),
            }

        return {
            "Linear Regression": LinearRegression(n_jobs=1),
            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=100,
                min_samples_leaf=2,
                n_jobs=1,
                random_state=42,
            ),
        }

    @staticmethod
    def _calculate_metrics(model, X_test, y_test, task_type):
        predictions = model.predict(X_test)

        if task_type == "classification":
            metrics = {
                "accuracy": float(
                    accuracy_score(y_test, predictions)
                ),
                "precision": float(
                    precision_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0,
                    )
                ),
                "recall": float(
                    recall_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0,
                    )
                ),
                "f1_score": float(
                    f1_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0,
                    )
                ),
            }

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(X_test)

                try:
                    if len(model.classes_) == 2:
                        metrics["roc_auc"] = float(
                            roc_auc_score(
                                y_test,
                                probabilities[:, 1],
                            )
                        )
                    else:
                        metrics["roc_auc"] = float(
                            roc_auc_score(
                                y_test,
                                probabilities,
                                multi_class="ovr",
                                average="weighted",
                                labels=model.classes_,
                            )
                        )

                except ValueError:
                    metrics["roc_auc"] = None

            return metrics

        mse = mean_squared_error(y_test, predictions)

        return {
            "mae": float(
                mean_absolute_error(y_test, predictions)
            ),
            "mse": float(mse),
            "rmse": float(np.sqrt(mse)),
            "r2_score": float(
                r2_score(y_test, predictions)
            ),
        }

    @classmethod
    def train(
        cls,
        file_path,
        target_column,
        task_type,
        owner_id=None,
        dataset_id=None,
        persist_artifact=True,
    ):
        """Train candidates, select on validation data and evaluate on test data."""

        dataframe = cls._load_dataset(file_path)

        features, target = cls._prepare_data(
            dataframe,
            target_column,
            task_type,
        )

        stratify = target if task_type == "classification" else None

        try:
            X_train_val, X_test, y_train_val, y_test = train_test_split(
                features,
                target,
                test_size=0.20,
                random_state=cls.RANDOM_STATE,
                stratify=stratify,
            )

            stratify_train = (
                y_train_val if task_type == "classification" else None
            )

            X_train, X_validation, y_train, y_validation = train_test_split(
                X_train_val,
                y_train_val,
                test_size=0.25,
                random_state=cls.RANDOM_STATE,
                stratify=stratify_train,
            )

        except ValueError as exc:
            raise ValueError(
                "Dataset does not have enough samples for a safe "
                "training, validation and test split."
            ) from exc

        candidates = cls._get_candidates(task_type)
        results = []

        best_model = None
        best_name = None
        best_score = None

        for name, estimator in candidates.items():
            pipeline = Pipeline([
                ("preprocessor", cls._build_preprocessor(X_train)),
                ("model", estimator),
            ])

            try:
                pipeline.fit(X_train, y_train)
                validation_predictions = pipeline.predict(X_validation)

                if task_type == "classification":
                    score = f1_score(
                        y_validation,
                        validation_predictions,
                        average="weighted",
                        zero_division=0,
                    )
                else:
                    score = r2_score(
                        y_validation,
                        validation_predictions,
                    )

                results.append({
                    "algorithm": name,
                    "validation_score": float(score),
                })

                if best_score is None or score > best_score:
                    best_score = score
                    best_model = pipeline
                    best_name = name

            except (ValueError, TypeError, MemoryError) as exc:
                results.append({
                    "algorithm": name,
                    "error": str(exc)[:300],
                })

        if best_model is None:
            raise ValueError(
                "All candidate models failed during training."
            )

        # Evaluate the selected model on untouched test data.
        metrics = cls._calculate_metrics(
            best_model,
            X_test,
            y_test,
            task_type,
        )

        # Refit the selected pipeline on all available rows.
        best_model.fit(features, target)

        artifact_filename = None
        artifact_bytes = None
        if persist_artifact:
            if owner_id is None or dataset_id is None:
                raise ValueError(
                    "Persistent model artifacts require owner and dataset identifiers."
                )
            if has_app_context():
                model_folder = Path(current_app.config["MODEL_FOLDER"])
            else:
                model_folder = Path(Config.MODEL_FOLDER)

            model_folder.mkdir(parents=True, exist_ok=True)
            artifact_filename = (
                f"automl_user_{int(owner_id)}_"
                f"dataset_{int(dataset_id)}_"
                f"{uuid.uuid4().hex}.joblib"
            )
            joblib.dump(best_model, model_folder / artifact_filename)
        else:
            artifact_buffer = BytesIO()
            joblib.dump(best_model, artifact_buffer)
            artifact_bytes = artifact_buffer.getvalue()

        return {
            "model_name": best_name,
            "algorithm": best_name,
            "task_type": task_type,
            "target_column": target_column,
            "artifact_filename": artifact_filename,
            "artifact_bytes": artifact_bytes,
            "metrics": metrics,
            "comparison": results,
            "training_rows": int(len(X_train)),
            "validation_rows": int(len(X_validation)),
            "testing_rows": int(len(X_test)),
            "feature_count": int(features.shape[1]),
        }