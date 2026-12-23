
import os
import sys
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from src.logger import logging
from src.exception import CustomException


class ModelTrainer:

    def __init__(self):
        self.model_path = os.path.join("artifacts", "model.pkl")

    def initiate_model_training(self, X_train, y_train, X_test, y_test):

        try:
            logging.info("Starting model training")

            y_train = np.asarray(y_train).ravel()
            y_test = np.asarray(y_test).ravel()

            # Split training data into training and validation sets
            X_subtrain, X_val, y_subtrain, y_val = train_test_split(
                X_train,
                y_train,
                test_size=0.2,
                stratify=y_train,
                random_state=42
            )

            models = {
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
                )
            }

            best_model = None
            best_model_name = None
            best_score = -1

            model_results = {}

            # Model selection using validation data only
            for model_name, model in models.items():

                logging.info(f"Training {model_name}")

                model.fit(X_subtrain, y_subtrain)

                val_prob = model.predict_proba(X_val)[:, 1]
                val_pred = model.predict(X_val)

                pr_auc = average_precision_score(y_val, val_prob)
                precision = precision_score(
                    y_val, val_pred, zero_division=0
                )
                recall = recall_score(
                    y_val, val_pred, zero_division=0
                )
                f1 = f1_score(
                    y_val, val_pred, zero_division=0
                )

                model_results[model_name] = {
                    "Validation PR-AUC": pr_auc,
                    "Validation Precision": precision,
                    "Validation Recall": recall,
                    "Validation F1-score": f1
                }

                print(f"\nModel: {model_name}")
                print(f"Validation PR-AUC: {pr_auc:.4f}")
                print(f"Validation Precision: {precision:.4f}")
                print(f"Validation Recall: {recall:.4f}")
                print(f"Validation F1-score: {f1:.4f}")

                if pr_auc > best_score:
                    best_score = pr_auc
                    best_model = model
                    best_model_name = model_name

            # Retrain selected model using the complete training dataset
            logging.info(f"Selected model: {best_model_name}")

            best_model.fit(X_train, y_train)

            # Evaluate only once on untouched test data
            test_prob = best_model.predict_proba(X_test)[:, 1]
            test_pred = best_model.predict(X_test)

            test_results = {
                "Test PR-AUC": average_precision_score(y_test, test_prob),
                "Test ROC-AUC": roc_auc_score(y_test, test_prob),
                "Test Precision": precision_score(
                    y_test, test_pred, zero_division=0
                ),
                "Test Recall": recall_score(
                    y_test, test_pred, zero_division=0
                ),
                "Test F1-score": f1_score(
                    y_test, test_pred, zero_division=0
                )
            }

            # Save final trained model
            os.makedirs("artifacts", exist_ok=True)
            saved_pipeline = Pipeline([
                ("preprocessor", Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ])),
                ("model", best_model),
            ])
            saved_pipeline.fit(X_train, y_train)
            joblib.dump(saved_pipeline, self.model_path)

            print("\nBest Model:", best_model_name)
            print("\nFinal Test Results:")

            for metric, value in test_results.items():
                print(f"{metric}: {value:.4f}")

            print("\nConfusion Matrix:")
            print(confusion_matrix(y_test, test_pred))

            print("\nClassification Report:")
            print(classification_report(
                y_test, test_pred, zero_division=0
            ))

            logging.info("Final model saved successfully")

            model_results["Final Test Results"] = test_results

            return best_model, model_results

        except Exception as e:
            logging.error(f"Error during model training: {e}")
            raise CustomException(e, sys)


if __name__ == "__main__":
    print("Run the complete workflow using train_pipeline.py")
