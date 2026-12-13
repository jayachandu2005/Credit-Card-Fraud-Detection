
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.logger import logging as project_logging
from src.exception import CustomException


class IsolationForestTrainer:

    def __init__(self):
        self.project_root = Path(__file__).resolve().parents[2]
        self.artifact_dir = self.project_root / "artifacts"

        self.train_path = self.artifact_dir / "train.csv"
        self.test_path = self.artifact_dir / "test.csv"

        self.model_path = (
            self.artifact_dir / "isolation_forest.pkl"
        )

        self.metadata_path = (
            self.artifact_dir / "isolation_forest_metadata.json"
        )

    @staticmethod
    def get_groups(X):
        return pd.util.hash_pandas_object(
            X, index=False
        ).to_numpy()

    @staticmethod
    def create_pipeline():
        return Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            ),
            (
                "model",
                IsolationForest(
                    n_estimators=200,
                    max_samples="auto",
                    contamination="auto",
                    random_state=42,
                    n_jobs=1
                )
            )
        ])

    @staticmethod
    def select_threshold(y_true, anomaly_scores):

        """
        Select the anomaly threshold using validation data.

        Higher anomaly scores indicate more unusual transactions.
        The selected threshold maximizes validation F1.
        """

        candidates = np.unique(
            np.quantile(
                anomaly_scores,
                np.linspace(0.50, 0.999, 300)
            )
        )

        best_threshold = None
        best_f1 = -1

        for threshold in candidates:

            predictions = (
                anomaly_scores >= threshold
            ).astype(int)

            score = f1_score(
                y_true,
                predictions,
                zero_division=0
            )

            if score > best_f1:
                best_f1 = score
                best_threshold = float(threshold)

        if best_threshold is None:
            raise ValueError(
                "Unable to select validation threshold"
            )

        return best_threshold, float(best_f1)

    @staticmethod
    def evaluate(y_true, scores, threshold):

        predictions = (
            scores >= threshold
        ).astype(int)

        results = {
            "precision": float(
                precision_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),
            "f1": float(
                f1_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),
            "pr_auc": float(
                average_precision_score(
                    y_true,
                    scores
                )
            ),
            "roc_auc": float(
                roc_auc_score(
                    y_true,
                    scores
                )
            )
        }

        print("\nEvaluation results:")

        for metric, value in results.items():
            print(f"{metric}: {value:.4f}")

        print("\nConfusion matrix:")
        print(
            confusion_matrix(
                y_true,
                predictions
            )
        )

        print("\nClassification report:")
        print(
            classification_report(
                y_true,
                predictions,
                zero_division=0
            )
        )

        return results

    def initiate_training(self):

        try:
            project_logging.info(
                "Starting Isolation Forest training"
            )

            if not self.train_path.is_file():
                raise FileNotFoundError(
                    f"Training data not found: {self.train_path}"
                )

            if not self.test_path.is_file():
                raise FileNotFoundError(
                    f"Testing data not found: {self.test_path}"
                )

            train_df = pd.read_csv(self.train_path)
            test_df = pd.read_csv(self.test_path)

            if "Class" not in train_df.columns:
                raise ValueError(
                    "Training target Class missing"
                )

            if "Class" not in test_df.columns:
                raise ValueError(
                    "Testing target Class missing"
                )

            feature_columns = [
                column
                for column in train_df.columns
                if column != "Class"
            ]

            test_feature_columns = [
                column
                for column in test_df.columns
                if column != "Class"
            ]

            if feature_columns != test_feature_columns:
                raise ValueError(
                    "Train/test feature schema mismatch"
                )

            if not feature_columns:
                raise ValueError(
                    "No feature columns found"
                )

            X_train = train_df[feature_columns]
            y_train = train_df["Class"].astype(int).to_numpy()

            X_test = test_df[feature_columns]
            y_test = test_df["Class"].astype(int).to_numpy()

            if set(np.unique(y_train)) != {0, 1}:
                raise ValueError(
                    "Training data must contain both classes"
                )

            if set(np.unique(y_test)) != {0, 1}:
                raise ValueError(
                    "Testing data must contain both classes"
                )

            if not np.isfinite(
                X_train.to_numpy(dtype=float)
            ).all():
                raise ValueError(
                    "Training features contain non-finite values"
                )

            if not np.isfinite(
                X_test.to_numpy(dtype=float)
            ).all():
                raise ValueError(
                    "Testing features contain non-finite values"
                )

            # Group-aware train/validation split
            groups = self.get_groups(X_train)

            splitter = StratifiedGroupKFold(
                n_splits=5,
                shuffle=True,
                random_state=44
            )

            subtrain_idx, val_idx = next(
                splitter.split(
                    X_train,
                    y_train,
                    groups
                )
            )

            X_subtrain = X_train.iloc[subtrain_idx]
            y_subtrain = y_train[subtrain_idx]

            X_val = X_train.iloc[val_idx]
            y_val = y_train[val_idx]

            train_groups = set(groups[subtrain_idx])
            val_groups = set(groups[val_idx])

            if train_groups.intersection(val_groups):
                raise ValueError(
                    "Duplicate leakage in validation split"
                )

            print("\nValidation split:")
            print(
                "Subtraining rows:",
                len(X_subtrain)
            )
            print(
                "Validation rows:",
                len(X_val)
            )
            print(
                "Validation fraud cases:",
                int(y_val.sum())
            )
            print("Duplicate group overlap: 0")

            # Train only on genuine transactions
            genuine_X = X_subtrain.loc[
                y_subtrain == 0
            ]

            if genuine_X.empty:
                raise ValueError(
                    "No genuine training transactions"
                )

            pipeline = self.create_pipeline()
            pipeline.fit(genuine_X)

            # Higher score means more anomalous
            val_scores = -pipeline.decision_function(
                X_val
            )

            # Select threshold using validation labels
            threshold, validation_f1 = (
                self.select_threshold(
                    y_val,
                    val_scores
                )
            )

            print(
                "\nSelected validation threshold:",
                threshold
            )

            print(
                "Validation F1:",
                round(validation_f1, 4)
            )

            # IMPORTANT:
            # Keep the same fitted model used for threshold
            # calibration. Do not refit on additional data,
            # because that can change its score distribution.
            final_pipeline = pipeline

            # Evaluate once on untouched test data
            test_scores = -final_pipeline.decision_function(
                X_test
            )

            test_results = self.evaluate(
                y_test,
                test_scores,
                threshold
            )

            self.artifact_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # Save the calibrated model
            joblib.dump(
                final_pipeline,
                self.model_path
            )

            metadata = {
                "model": "IsolationForest",
                "feature_columns": feature_columns,
                "threshold": float(threshold),
                "validation_f1": float(validation_f1),
                "training_genuine_count": int(
                    len(genuine_X)
                ),
                "validation_genuine_count": int(
                    (y_val == 0).sum()
                ),
                "validation_fraud_count": int(
                    (y_val == 1).sum()
                ),
                "test_results": test_results,
                "score_definition": (
                    "Negative sklearn decision_function; "
                    "higher values indicate more anomalous. "
                    "Not a probability."
                ),
                "threshold_calibration": (
                    "Threshold selected using validation scores "
                    "from the same fitted model saved as the "
                    "final model."
                )
            }

            with open(
                self.metadata_path,
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(
                    metadata,
                    file,
                    indent=4
                )

            print(
                "\nIsolation Forest model saved:",
                self.model_path
            )

            print(
                "Metadata saved:",
                self.metadata_path
            )

            project_logging.info(
                "Isolation Forest training completed successfully"
            )

            return metadata

        except Exception as error:

            project_logging.error(
                f"Isolation Forest training failed: {error}"
            )

            raise CustomException(error, sys)


if __name__ == "__main__":

    trainer = IsolationForestTrainer()
    trainer.initiate_training()
