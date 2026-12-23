
import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    GridSearchCV
)

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.logger import logging
from src.exception import CustomException


class Unit5ModelTrainer:

    def __init__(self):
        self.model_path = os.path.join("artifacts", "model.pkl")
        self.cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )

    def initiate_model_training(self, X_train, y_train, X_test, y_test):

        try:
            logging.info("Starting Unit 5 model comparison")

            y_train = np.asarray(y_train).ravel()
            y_test = np.asarray(y_test).ravel()

            candidates = {
                "Logistic Regression": LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42
                ),

                "Random Forest": RandomForestClassifier(
                    n_estimators=100,
                    class_weight="balanced_subsample",
                    min_samples_leaf=2,
                    n_jobs=-1,
                    random_state=42
                ),

                "XGBoost": XGBClassifier(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.1,
                    eval_metric="logloss",
                    scale_pos_weight=(
                        np.sum(y_train == 0) /
                        np.sum(y_train == 1)
                    ),
                    random_state=42,
                    n_jobs=-1
                )
            }

            # Step 1: Compare all three models using 5-fold CV
            comparison = {}

            for name, model in candidates.items():

                logging.info(f"Cross-validation: {name}")
                print(f"\nEvaluating {name}...")

                scores = cross_val_score(
                    model,
                    X_train,
                    y_train,
                    cv=self.cv,
                    scoring="roc_auc",
                    n_jobs=1
                )

                comparison[name] = {
                    "CV AUC Mean": float(scores.mean()),
                    "CV AUC Std": float(scores.std())
                }

                print("Fold scores:", np.round(scores, 4))
                print(f"Mean CV ROC-AUC: {scores.mean():.4f}")
                print(f"Standard Deviation: {scores.std():.4f}")

            # Step 2: Select the best model
            best_name = max(
                comparison,
                key=lambda name: comparison[name]["CV AUC Mean"]
            )

            print("\nBest candidate:", best_name)
            logging.info(f"Best candidate: {best_name}")

            # Step 3: Hyperparameter tuning
            param_grids = {
                "Logistic Regression": {
                    "C": [0.01, 0.1, 1, 10]
                },

                "Random Forest": {
                    "n_estimators": [100, 200],
                    "max_depth": [5, 10, None]
                },

                "XGBoost": {
                    "n_estimators": [100, 200],
                    "max_depth": [3, 5],
                    "learning_rate": [0.01, 0.1]
                }
            }

            search = GridSearchCV(
                estimator=candidates[best_name],
                param_grid=param_grids[best_name],
                cv=self.cv,
                scoring="roc_auc",
                n_jobs=1,
                verbose=1,
                refit=True
            )

            print("\nStarting GridSearchCV...")
            search.fit(X_train, y_train)

            best_model = search.best_estimator_

            print("\nBest Parameters:", search.best_params_)
            print(f"Best CV ROC-AUC: {search.best_score_:.4f}")

            logging.info(f"Best parameters: {search.best_params_}")

            # Step 4: Final evaluation on untouched test data
            test_prob = best_model.predict_proba(X_test)[:, 1]
            test_pred = best_model.predict(X_test)

            test_results = {
                "Test ROC-AUC": float(
                    roc_auc_score(y_test, test_prob)
                ),
                "Test PR-AUC": float(
                    average_precision_score(y_test, test_prob)
                ),
                "Test Precision": float(
                    precision_score(y_test, test_pred, zero_division=0)
                ),
                "Test Recall": float(
                    recall_score(y_test, test_pred, zero_division=0)
                ),
                "Test F1-score": float(
                    f1_score(y_test, test_pred, zero_division=0)
                )
            }

            print("\nFinal Test Results:")
            for metric, value in test_results.items():
                print(f"{metric}: {value:.4f}")

            print("\nConfusion Matrix:")
            print(confusion_matrix(y_test, test_pred))

            print("\nClassification Report:")
            print(classification_report(
                y_test,
                test_pred,
                zero_division=0
            ))

            # Step 5: Save tuned winner
            os.makedirs("artifacts", exist_ok=True)
            preprocessor = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
            saved_pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", best_model),
            ])
            saved_pipeline.fit(X_train, y_train)
            joblib.dump(saved_pipeline, self.model_path)

            print(f"\nTuned model saved to: {self.model_path}")
            logging.info("Unit 5 tuned model saved successfully")

            comparison_df = pd.DataFrame(comparison).T
            os.makedirs("reports", exist_ok=True)
            comparison_df.to_csv(
                "reports/unit5_model_comparison.csv"
            )

            results = {
                "Model Comparison": comparison,
                "Selected Model": best_name,
                "Best Parameters": search.best_params_,
                "Best CV ROC-AUC": float(search.best_score_),
                "Final Test Results": test_results
            }

            return best_model, results

        except Exception as e:
            logging.error(f"Unit 5 training failed: {e}")
            raise CustomException(e, sys)


if __name__ == "__main__":
    print("Run Unit 5 through the training pipeline.")