# Data transformation will be implemented in the next module.

import os
import sys
import pickle
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.logger import logging
from src.exception import CustomException


class DataTransformation:

    def __init__(self):
        self.preprocessor_path = os.path.join(
            "artifacts", "preprocessor.pkl"
        )

    def get_data_transformer(self, numerical_columns, categorical_columns):

        try:
            transformers = []

            # Numerical pipeline
            numerical_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            transformers.append(
                ("num", numerical_pipeline, numerical_columns)
            )

            # Categorical pipeline (only if columns exist)
            if categorical_columns:
                categorical_pipeline = Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore"))
                    ]
                )

                transformers.append(
                    ("cat", categorical_pipeline, categorical_columns)
                )

            preprocessor = ColumnTransformer(
                transformers=transformers,
                remainder="drop"
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):

        try:
            logging.info("Starting data transformation")

            # Load train and test datasets
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            target_column = "Class"

            if target_column not in train_df.columns:
                raise ValueError("Target column 'Class' not found")

            # Separate features and target
            X_train = train_df.drop(columns=[target_column])
            y_train = train_df[target_column]

            X_test = test_df.drop(columns=[target_column])
            y_test = test_df[target_column]

            # Identify numerical and categorical columns
            numerical_columns = X_train.select_dtypes(
                include=["number"]
            ).columns.tolist()

            categorical_columns = X_train.select_dtypes(
                include=["object", "category"]
            ).columns.tolist()

            logging.info(f"Numerical columns: {numerical_columns}")
            logging.info(f"Categorical columns: {categorical_columns}")

            # Create preprocessing pipeline
            preprocessor = self.get_data_transformer(
                numerical_columns,
                categorical_columns
            )

            # Fit only on training data
            X_train_transformed = preprocessor.fit_transform(X_train)

            # Transform test data without fitting again
            X_test_transformed = preprocessor.transform(X_test)

            # Save preprocessor
            os.makedirs("artifacts", exist_ok=True)

            with open(self.preprocessor_path, "wb") as file:
                pickle.dump(preprocessor, file)

            logging.info("Preprocessor saved successfully")
            logging.info(
                f"Training transformed shape: {X_train_transformed.shape}"
            )
            logging.info(
                f"Testing transformed shape: {X_test_transformed.shape}"
            )

            return (
                X_train_transformed,
                y_train,
                X_test_transformed,
                y_test
            )

        except Exception as e:
            logging.error(f"Error during data transformation: {e}")
            raise CustomException(e, sys)


if __name__ == "__main__":

    from src.components.data_ingestion import DataIngestion

    train_path, test_path = DataIngestion().initiate_data_ingestion()

    transformation = DataTransformation()

    X_train, y_train, X_test, y_test = (
        transformation.initiate_data_transformation(
            train_path, test_path
        )
    )

    print("Data transformation completed successfully!")
    print("Training features:", X_train.shape)
    print("Training target:", y_train.shape)
    print("Testing features:", X_test.shape)
    print("Testing target:", y_test.shape)
    print("Preprocessor saved:", transformation.preprocessor_path)
