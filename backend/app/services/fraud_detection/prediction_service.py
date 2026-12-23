
from pathlib import Path
import sys

import pandas as pd

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[4]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.predict_pipeline import PredictionPipeline
from src.pipeline.risk_analysis_engine import RiskAnalysisEngine


class FraudPredictionService:

    def __init__(self):
        self.pipeline = PredictionPipeline()
        self.risk_engine = RiskAnalysisEngine()

    @property
    def feature_columns(self):
        return list(self.risk_engine.feature_columns)

    def predict(self, transaction):
        if not isinstance(transaction, dict):
            raise ValueError("Transaction must be a JSON object.")

        if not transaction:
            raise ValueError("Transaction cannot be empty.")

        input_data = pd.DataFrame([transaction])
        return self.predict_dataframe(input_data)[0]

    def predict_dataframe(self, input_data):
        if not isinstance(input_data, pd.DataFrame):
            raise ValueError("Transactions must be tabular data.")
        if input_data.empty:
            raise ValueError("At least one transaction is required.")
        risk_result = self.risk_engine.analyze(input_data)
        risk_category_map = {
            "both_models_flagged": "both_flagged",
            "supervised_model_only": "supervised_only",
            "anomaly_model_only": "anomaly_only",
            "neither_model_flagged": "neither_flagged",
        }
        results = []
        for _, row in risk_result.iterrows():
            prediction = int(row["Supervised_Prediction"])
            risk_category = str(row["Risk_Category"]).lower()
            results.append({
                "prediction": prediction,
                "fraud_probability": float(row["Fraud_Probability"]),
                "anomaly_score": float(row["Anomaly_Score"]),
                "anomaly_flag": int(row["Isolation_Forest_Flag"]),
                "risk_category": risk_category_map.get(
                    risk_category,
                    "unclassified",
                ),
                "recommendation": str(row["Recommendation"]),
                "result": (
                    "Fraud Transaction"
                    if prediction == 1
                    else "Genuine Transaction"
                ),
            })
        return results
