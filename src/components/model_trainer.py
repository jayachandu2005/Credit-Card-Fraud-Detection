
import os
import sys
import joblib
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
import pandas as pd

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
        self.preprocessor_path = os.path.join(
            "artifacts", "preprocessor.pkl"
        )

    def create_preprocessor(self, X):

        numerical_columns = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_columns = X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        transformers = []

        if numerical_columns:
            numerical_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ])

            transformers.append(
                ("num", numerical_pipeline, numerical_columns)
            )

        if categorical_columns:
            categorical_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ])

            transformers.append(
                ("cat", categorical_pipeline, categorical_columns)
            )

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop"
        )

    def initiate_model_training(self, X_train, y_train, X_test, y_test):

        try:
            logging.info("Starting leakage-resistant model training")

            y_train = np.asarray(y_train).ravel()
            y_test = np.asarray(y_test).ravel()

            if len(np.unique(y_train)) != 2:
                raise ValueError("Training data must contain two classes")

            if len(np.unique(y_test)) != 2:
                raise ValueError("Testing data must contain two classes")

                      # Create duplicate groups using feature columns only
            groups = pd.util.hash_pandas_object(
                X_train,
                index=False
            ).to_numpy()

            # Keep identical feature groups together during validation
            splitter = StratifiedGroupKFold(
                n_splits=5,
                shuffle=True,
                random_state=43
            )

            subtrain_idx, val_idx = next(
                splitter.split(X_train, y_train, groups=groups)
            )

            X_subtrain = X_train.iloc[subtrain_idx]
            X_val = X_train.iloc[val_idx]

            y_subtrain = y_train[subtrain_idx]
            y_val = y_train[val_idx]

            # Verify there is no duplicate-group overlap
            subtrain_groups = set(groups[subtrain_idx])
            val_groups = set(groups[val_idx])

            if subtrain_groups.intersection(val_groups):
                raise ValueError(
                    "Duplicate groups detected across training and validation"
                )

            print("\nGroup-aware validation split verified")
            print("Subtraining rows:", len(X_subtrain))
            print("Validation rows:", len(X_val))
            print("Duplicate group overlap:", len(
                subtrain_groups.intersection(val_groups)
            ))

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
                    n_jobs=1,
                    random_state=42
                )
            }

            best_pipeline = None
            best_model_name = None
            best_score = -1

            model_results = {}

            # Each model gets its own preprocessing pipeline.
            # Preprocessor is fitted only on subtraining data.
            for model_name, model in models.items():

                logging.info(f"Training {model_name}")

                pipeline = Pipeline([
                    ("preprocessor", self.create_preprocessor(X_subtrain)),
                    ("model", model)
                ])

                pipeline.fit(X_subtrain, y_subtrain)

                val_prob = pipeline.predict_proba(X_val)[:, 1]
                val_pred = pipeline.predict(X_val)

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
                    best_pipeline = pipeline
                    best_model_name = model_name

            # Refit the selected pipeline on the complete training set
            logging.info(f"Selected model: {best_model_name}")

            best_pipeline.fit(X_train, y_train)

            test_prob = best_pipeline.predict_proba(X_test)[:, 1]
            test_pred = best_pipeline.predict(X_test)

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

            # Save the complete pipeline
            os.makedirs("artifacts", exist_ok=True)

            joblib.dump(best_pipeline, self.model_path)

            # Save the fitted preprocessor separately for compatibility
            joblib.dump(
                best_pipeline.named_steps["preprocessor"],
                self.preprocessor_path
            )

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

            logging.info("Model and preprocessor saved successfully")

            model_results["Final Test Results"] = test_results

            return best_pipeline, model_results

        except Exception as e:
            logging.error(f"Error during model training: {e}")
            raise CustomException(e, sys)


if __name__ == "__main__":
    print("Run the complete workflow using train_pipeline.py")
