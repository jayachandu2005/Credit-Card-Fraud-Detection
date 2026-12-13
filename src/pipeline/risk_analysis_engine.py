
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.logger import logging
from src.exception import CustomException


class RiskAnalysisEngine:

    def __init__(self):

        self.project_root = Path(__file__).resolve().parents[2]
        self.artifact_dir = self.project_root / "artifacts"

        self.supervised_model_path = (
            self.artifact_dir / "model.pkl"
        )

        self.anomaly_model_path = (
            self.artifact_dir / "isolation_forest.pkl"
        )

        self.metadata_path = (
            self.artifact_dir / "isolation_forest_metadata.json"
        )

        self.supervised_model = None
        self.anomaly_model = None
        self.metadata = None

        self.feature_columns = None
        self.threshold = None

        self.load_models()

    def load_models(self):

        try:
            required_files = [
                self.supervised_model_path,
                self.anomaly_model_path,
                self.metadata_path
            ]

            for file_path in required_files:
                if not file_path.is_file():
                    raise FileNotFoundError(
                        f"Required artifact missing: {file_path}"
                    )

            self.supervised_model = joblib.load(
                self.supervised_model_path
            )

            self.anomaly_model = joblib.load(
                self.anomaly_model_path
            )

            with open(
                self.metadata_path,
                "r",
                encoding="utf-8"
            ) as file:
                self.metadata = json.load(file)

            self.feature_columns = self.metadata.get(
                "feature_columns"
            )

            self.threshold = self.metadata.get(
                "threshold"
            )

            if not self.feature_columns:
                raise ValueError(
                    "Feature schema missing from metadata"
                )

            if not isinstance(self.threshold, (int, float)):
                raise ValueError(
                    "Invalid anomaly threshold"
                )

            supervised_columns = list(
                self.supervised_model.named_steps[
                    "preprocessor"
                ].feature_names_in_
            )

            if supervised_columns != self.feature_columns:
                raise ValueError(
                    "Supervised model feature schema mismatch"
                )

            logging.info(
                "Both fraud detection models loaded successfully"
            )

        except Exception as error:
            logging.error(
                f"Model loading failed: {error}"
            )
            raise CustomException(error, sys)

    def validate_input(self, input_data):

        if not isinstance(input_data, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame"
            )

        if input_data.empty:
            raise ValueError(
                "Input data cannot be empty"
            )

        if not input_data.columns.is_unique:
            raise ValueError(
                "Duplicate feature columns are not allowed"
            )

        missing_columns = [
            column for column in self.feature_columns
            if column not in input_data.columns
        ]

        extra_columns = [
            column for column in input_data.columns
            if column not in self.feature_columns
        ]

        if missing_columns or extra_columns:
            raise ValueError(
                f"Feature mismatch. Missing: {missing_columns}; "
                f"Extra: {extra_columns}"
            )

        input_data = input_data[self.feature_columns].copy()

        for column in self.feature_columns:

            input_data[column] = pd.to_numeric(
                input_data[column],
                errors="raise"
            )

        if not np.isfinite(
            input_data.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                "Input contains non-finite values"
            )

        return input_data

    def analyze(self, input_data):

        try:
            logging.info(
                "Starting dual-model risk analysis"
            )

            input_data = self.validate_input(input_data)

            # Supervised model prediction
            supervised_predictions = (
                self.supervised_model.predict(input_data)
            )

            fraud_probabilities = (
                self.supervised_model.predict_proba(
                    input_data
                )[:, 1]
            )

            # Isolation Forest anomaly score
            anomaly_scores = -self.anomaly_model.decision_function(
                input_data
            )

            anomaly_flags = (
                anomaly_scores >= self.threshold
            ).astype(int)

            results = []

            for index in range(len(input_data)):

                supervised_flag = int(
                    supervised_predictions[index]
                )

                anomaly_flag = int(
                    anomaly_flags[index]
                )

                fraud_probability = float(
                    fraud_probabilities[index]
                )

                anomaly_score = float(
                    anomaly_scores[index]
                )

                if supervised_flag == 1 and anomaly_flag == 1:

                    category = "BOTH_MODELS_FLAGGED"

                    recommendation = (
                        "High priority: Review this transaction "
                        "because both models flagged it."
                    )

                elif supervised_flag == 1:

                    category = "SUPERVISED_MODEL_ONLY"

                    recommendation = (
                        "Review recommended: The supervised "
                        "fraud model flagged this transaction."
                    )

                elif anomaly_flag == 1:

                    category = "ANOMALY_MODEL_ONLY"

                    recommendation = (
                        "Investigate unusual behavior: Isolation "
                        "Forest flagged this transaction."
                    )

                else:

                    category = "NEITHER_MODEL_FLAGGED"

                    recommendation = (
                        "No model flagged this transaction. "
                        "Continue normal monitoring."
                    )

                results.append({

                    "Supervised_Prediction": supervised_flag,

                    "Fraud_Probability": fraud_probability,

                    "Isolation_Forest_Flag": anomaly_flag,

                    "Anomaly_Score": anomaly_score,

                    "Anomaly_Threshold": float(
                        self.threshold
                    ),

                    "Risk_Category": category,

                    "Recommendation": recommendation

                })

            output = pd.DataFrame(results)

            logging.info(
                "Dual-model risk analysis completed successfully"
            )

            return output

        except Exception as error:

            logging.error(
                f"Risk analysis failed: {error}"
            )

            raise CustomException(error, sys)

    def analyze_csv(self, csv_path):

        try:

            csv_path = Path(csv_path)

            if not csv_path.is_file():
                raise FileNotFoundError(
                    f"CSV file not found: {csv_path}"
                )

            dataframe = pd.read_csv(csv_path)

            if "Class" in dataframe.columns:
                dataframe = dataframe.drop(
                    columns=["Class"]
                )

            return self.analyze(dataframe)

        except Exception as error:

            logging.error(
                f"CSV risk analysis failed: {error}"
            )

            raise CustomException(error, sys)


if __name__ == "__main__":

    try:

        project_root = Path(__file__).resolve().parents[2]

        test_path = project_root / "artifacts" / "test.csv"

        test_df = pd.read_csv(test_path)

        actual_class = test_df["Class"].to_numpy()

        X_test = test_df.drop(
            columns=["Class"]
        )

        engine = RiskAnalysisEngine()

        results = engine.analyze(X_test)

        print("\nRisk Analysis Sample:")
        print(results.head(10).to_string(index=False))

        print("\nRisk Category Distribution:")
        print(
            results["Risk_Category"].value_counts()
        )

        print("\nActual Fraud Cases:", int(actual_class.sum()))

        print(
            "\nBoth Models Flagged:",
            int(
                (
                    (results["Supervised_Prediction"] == 1)
                    &
                    (results["Isolation_Forest_Flag"] == 1)
                ).sum()
            )
        )

        print(
            "\nRisk analysis completed successfully."
        )

    except Exception as error:

        print("\nRisk analysis failed:", error)
        raise
