# Prediction pipeline will be implemented in the next module.

import os
import sys
import pickle
import pandas as pd

from src.logger import logging
from src.exception import CustomException


class PredictionPipeline:

    def __init__(self):
        self.preprocessor_path = os.path.join(
            "artifacts", "preprocessor.pkl"
        )
        self.model_path = os.path.join(
            "artifacts", "model.pkl"
        )

    def predict(self, input_data):

        try:
            logging.info("Starting prediction pipeline")

            # Validate input
            if not isinstance(input_data, pd.DataFrame):
                raise TypeError("Input must be a pandas DataFrame")

            # Load preprocessor
            with open(self.preprocessor_path, "rb") as file:
                preprocessor = pickle.load(file)

            # Load trained model
            with open(self.model_path, "rb") as file:
                model = pickle.load(file)

            # Transform new input using fitted preprocessor
            transformed_data = preprocessor.transform(input_data)

            # Predict class and fraud probability
            predictions = model.predict(transformed_data)
            probabilities = model.predict_proba(
                transformed_data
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
            logging.error(f"Prediction pipeline failed: {e}")
            raise CustomException(e, sys)


if __name__ == "__main__":

    # Demonstration using one transaction from test data
    test_df = pd.read_csv("artifacts/test.csv")

    actual_class = test_df["Class"].iloc[0]

    sample_transaction = test_df.drop(
        columns=["Class"]
    ).iloc[[0]]

    pipeline = PredictionPipeline()

    result = pipeline.predict(sample_transaction)

    print("Actual Class:", actual_class)
    print("\nPrediction Result:")
    print(result.to_string(index=False))
