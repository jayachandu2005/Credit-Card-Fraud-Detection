
import os
import sys
import pandas as pd

from src.logger import logging
from src.exception import CustomException


class DataTransformation:

    def __init__(self):
        self.preprocessor_path = os.path.join(
            "artifacts", "preprocessor.pkl"
        )

    def initiate_data_transformation(self, train_path, test_path):

        try:
            logging.info("Loading train and test datasets")

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            target_column = "Class"

            if target_column not in train_df.columns:
                raise ValueError("Target column 'Class' not found")

            if target_column not in test_df.columns:
                raise ValueError("Target column 'Class' not found")

            X_train = train_df.drop(columns=[target_column])
            y_train = train_df[target_column]

            X_test = test_df.drop(columns=[target_column])
            y_test = test_df[target_column]

            if list(X_train.columns) != list(X_test.columns):
                raise ValueError(
                    "Training and testing feature columns do not match"
                )

            if X_train.isnull().all().any():
                raise ValueError(
                    "Training data contains an entirely missing feature column"
                )

            logging.info(
                f"Training feature shape: {X_train.shape}"
            )
            logging.info(
                f"Testing feature shape: {X_test.shape}"
            )

            logging.info(
                "Preprocessing will be fitted inside model pipelines"
            )

            # Return raw features.
            # Imputation and scaling will happen inside each model pipeline.
            return (
                X_train,
                y_train,
                X_test,
                y_test
            )

        except Exception as e:
            logging.error(f"Error during data transformation: {e}")
            raise CustomException(e, sys)


if __name__ == "__main__":

    from src.components.data_ingestion import DataIngestion

    train_path, test_path = (
        DataIngestion().initiate_data_ingestion()
    )

    transformation = DataTransformation()

    X_train, y_train, X_test, y_test = (
        transformation.initiate_data_transformation(
            train_path,
            test_path
        )
    )

    print("\nData loading completed successfully!")
    print("Training features:", X_train.shape)
    print("Training target:", y_train.shape)
    print("Testing features:", X_test.shape)
    print("Testing target:", y_test.shape)
