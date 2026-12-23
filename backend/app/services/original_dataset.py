from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd

from backend.app.core.config import Config


class OriginalDatasetService:
    """Compute Overview data exclusively from the repository's original CSV."""

    _lock = Lock()
    _cached_summary = None

    @classmethod
    def overview(cls):
        if cls._cached_summary is not None:
            return cls._cached_summary

        with cls._lock:
            if cls._cached_summary is None:
                cls._cached_summary = cls._load_overview()
            return cls._cached_summary

    @staticmethod
    def _load_overview():
        path = Path(Config.ORIGINAL_DATASET_PATH)
        if not path.is_file():
            raise FileNotFoundError("The original credit-card dataset is unavailable.")

        try:
            frame = pd.read_csv(path, usecols=["Time", "Amount", "Class"])
        except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
            raise ValueError("The original credit-card dataset is invalid.") from exc

        if frame.empty:
            raise ValueError("The original credit-card dataset is empty.")

        for column in ("Time", "Amount", "Class"):
            frame[column] = pd.to_numeric(frame[column], errors="raise")

        values = frame[["Time", "Amount", "Class"]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or not set(frame["Class"].unique()).issubset({0, 1}):
            raise ValueError("The original credit-card dataset contains invalid values.")

        genuine = frame[frame["Class"] == 0]
        fraud = frame[frame["Class"] == 1]
        total = len(frame)
        fraud_percentage = len(fraud) / total * 100
        amount_counts, amount_edges = np.histogram(
            frame["Amount"].to_numpy(dtype=float),
            bins=min(12, max(1, frame["Amount"].nunique())),
        )
        amount_bins = []
        for index, count in enumerate(amount_counts):
            section = frame[
                (frame["Amount"] >= amount_edges[index])
                & (
                    frame["Amount"] <= amount_edges[index + 1]
                    if index == len(amount_counts) - 1
                    else frame["Amount"] < amount_edges[index + 1]
                )
            ]
            amount_bins.append({
                "range": f"{amount_edges[index]:.2f}–{amount_edges[index + 1]:.2f}",
                "genuine": int((section["Class"] == 0).sum()),
                "fraud": int((section["Class"] == 1).sum()),
                "total": int(count),
            })

        time_bin_seconds = 4 * 60 * 60
        frame = frame.assign(
            period=(frame["Time"] // time_bin_seconds).astype(int),
        )
        trend = []
        for period, group in frame.groupby("period", sort=True):
            start_hours = int(period) * 4
            trend.append({
                "period": f"{start_hours}–{start_hours + 4} h",
                "genuine": int((group["Class"] == 0).sum()),
                "fraud": int((group["Class"] == 1).sum()),
                "total": int(len(group)),
            })

        return {
            "metrics": {
                "total_transactions": int(total),
                "genuine_transactions": int(len(genuine)),
                "fraudulent_transactions": int(len(fraud)),
                "fraud_percentage": float(fraud_percentage),
                "total_transaction_amount": float(frame["Amount"].sum()),
            },
            "class_distribution": [
                {"name": "Genuine", "value": int(len(genuine))},
                {"name": "Fraud", "value": int(len(fraud))},
            ],
            "fraud_percentage": [
                {"name": "Fraud", "value": float(fraud_percentage)},
                {"name": "Genuine", "value": float(100 - fraud_percentage)},
            ],
            "amount_distribution": amount_bins,
            "time_trends": trend,
            "amount_comparison": [
                {
                    "name": "Genuine",
                    "mean": float(genuine["Amount"].mean()),
                    "median": float(genuine["Amount"].median()),
                },
                {
                    "name": "Fraud",
                    "mean": float(fraud["Amount"].mean()),
                    "median": float(fraud["Amount"].median()),
                },
            ],
        }
