
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.logger import logging
from src.exception import CustomException


class PredictionPipeline:

    def __init__(self):
        project_root = Path(__file__).resolve().parents[2]

        self.model_path = (
            project_root / "artifacts" / "model.pkl"
        )

        if not self.model_path.is_file():
            raise FileNotFoundError(
                "Trained fraud detection model was not found."
            )

    def predict(self, input_data):

        try:
            logging.info("Starting prediction pipeline")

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
                    "Input contains duplicate column names"
                )

            model_pipeline = joblib.load(self.model_path)

            expected_columns = list(
                model_pipeline.named_steps[
                    "preprocessor"
                ].feature_names_in_
            )

            missing_columns = [
                col for col in expected_columns
                if col not in input_data.columns
            ]

            extra_columns = [
                col for col in input_data.columns
                if col not in expected_columns
            ]

            if missing_columns or extra_columns:
                raise ValueError(
                    f"Feature mismatch. Missing: {missing_columns}; "
                    f"Extra: {extra_columns}"
                )

            input_data = input_data[expected_columns]

            predictions = model_pipeline.predict(input_data)

            probabilities = model_pipeline.predict_proba(
                input_data
            )[:, 1]

            results = pd.DataFrame({
                "Prediction": predictions,
                "Fraud_Probability": probabilities
            })

            results["Result"] = results["Prediction"].map({
                0: "Genuine Transaction",
                1: "Fraud Transaction"
            })

            logging.info("Prediction completed successfully")

            return results

        except Exception as e:
            logging.error(
                f"Prediction pipeline failed: {e}"
            )
            raise CustomException(e, sys)


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]
    test_file = project_root / "artifacts" / "test.csv"

    test_df = pd.read_csv(test_file)

    actual_class = test_df["Class"].iloc[0]

    sample_transaction = test_df.drop(
        columns=["Class"]
    ).iloc[[0]]

    pipeline = PredictionPipeline()

    result = pipeline.predict(sample_transaction)

    print("Actual Class:", actual_class)
    print("\nPrediction Result:")
    print(result.to_string(index=False))
