
from pathlib import Path
import sys

import pandas as pd

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[4]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.predict_pipeline import PredictionPipeline


class FraudPredictionService:

    def __init__(self):
        self.pipeline = PredictionPipeline()

    def predict(self, transaction):
        if not isinstance(transaction, dict):
            raise ValueError("Transaction must be a JSON object.")

        if not transaction:
            raise ValueError("Transaction cannot be empty.")

        input_data = pd.DataFrame([transaction])

        result = self.pipeline.predict(input_data)

        prediction = int(result.iloc[0]["Prediction"])
        probability = float(result.iloc[0]["Fraud_Probability"])

        return {
            "prediction": prediction,
            "fraud_probability": probability,
            "result": (
                "Fraud Transaction"
                if prediction == 1
                else "Genuine Transaction"
            ),
        }
