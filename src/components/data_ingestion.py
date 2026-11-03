
import os
import sys
import pandas as pd

from sklearn.model_selection import train_test_split

from src.logger import logging
from src.exception import CustomException


class DataIngestion:

    def __init__(self):
        self.raw_data_path = os.path.join("artifacts", "raw.csv")
        self.train_data_path = os.path.join("artifacts", "train.csv")
        self.test_data_path = os.path.join("artifacts", "test.csv")

    def initiate_data_ingestion(self):

        try:
            logging.info("Starting data ingestion")

            # Load dataset
            df = pd.read_csv("data/creditcard.csv")

            logging.info(f"Dataset shape: {df.shape}")

            # Validate target column
            if "Class" not in df.columns:
                raise ValueError("Target column 'Class' not found")

            # Handle missing values in target
            df = df.dropna(subset=["Class"])

            # Save raw dataset
            os.makedirs("artifacts", exist_ok=True)

            df.to_csv(
                self.raw_data_path,
                index=False
            )

            logging.info("Raw dataset saved successfully")

            # Split features and target for stratification
            train_set, test_set = train_test_split(
                df,
                test_size=0.2,
                random_state=42,
                stratify=df["Class"]
            )

            # Save train and test datasets
            train_set.to_csv(
                self.train_data_path,
                index=False
            )

            test_set.to_csv(
                self.test_data_path,
                index=False
            )

            logging.info("Train and test datasets saved successfully")
            logging.info(f"Training shape: {train_set.shape}")
            logging.info(f"Testing shape: {test_set.shape}")

            return self.train_data_path, self.test_data_path

        except Exception as e:
            logging.error(f"Error during data ingestion: {e}")
            raise CustomException(e, sys)


if __name__ == "__main__":

    ingestion = DataIngestion()

    train_path, test_path = ingestion.initiate_data_ingestion()

    print("Data ingestion completed successfully!")
    print("Training dataset:", train_path)
    print("Testing dataset:", test_path)
