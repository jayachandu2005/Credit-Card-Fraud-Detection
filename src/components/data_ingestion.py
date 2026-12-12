
import os
import sys
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

from src.logger import logging
from src.exception import CustomException


class DataIngestion:

    def __init__(self):
        self.raw_data_path = os.path.join("artifacts", "raw.csv")
        self.train_data_path = os.path.join("artifacts", "train.csv")
        self.test_data_path = os.path.join("artifacts", "test.csv")

    def initiate_data_ingestion(self):

        try:
            logging.info("Starting duplicate-safe data ingestion")

            # Load original dataset without modifying it
            df = pd.read_csv("data/creditcard.csv")

            logging.info(f"Original dataset shape: {df.shape}")

            if "Class" not in df.columns:
                raise ValueError("Target column 'Class' not found")

            # Remove rows with missing target values only
            df = df.dropna(subset=["Class"]).reset_index(drop=True)

            if df.empty:
                raise ValueError("Dataset is empty after target validation")

            if df["Class"].nunique() != 2:
                raise ValueError("Class column must contain two classes")

            os.makedirs("artifacts", exist_ok=True)

            # Preserve the complete cleaned dataset
            df.to_csv(self.raw_data_path, index=False)

            # Separate features and target
            X = df.drop(columns=["Class"])
            y = df["Class"]

            # Identical feature rows receive the same group identifier
            groups = pd.util.hash_pandas_object(
                X,
                index=False
            ).to_numpy()

            # Keep identical transactions in the same partition
            splitter = StratifiedGroupKFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            )

            train_idx, test_idx = next(
                splitter.split(X, y, groups=groups)
            )

            train_set = df.iloc[train_idx].copy()
            test_set = df.iloc[test_idx].copy()

            # Verify no duplicate feature groups cross partitions
            train_groups = set(groups[train_idx])
            test_groups = set(groups[test_idx])

            overlap = train_groups.intersection(test_groups)

            if overlap:
                raise ValueError(
                    "Duplicate leakage detected between train and test"
                )

            # Save the new split
            train_set.to_csv(self.train_data_path, index=False)
            test_set.to_csv(self.test_data_path, index=False)

            logging.info("Duplicate-safe split completed")
            logging.info(f"Training shape: {train_set.shape}")
            logging.info(f"Testing shape: {test_set.shape}")
            logging.info(f"Training fraud count: {int(train_set['Class'].sum())}")
            logging.info(f"Testing fraud count: {int(test_set['Class'].sum())}")

            print("\nDuplicate-safe data ingestion completed!")
            print("Training shape:", train_set.shape)
            print("Testing shape:", test_set.shape)
            print("Training fraud records:", int(train_set["Class"].sum()))
            print("Testing fraud records:", int(test_set["Class"].sum()))
            print("Duplicate group overlap:", len(overlap))

            return self.train_data_path, self.test_data_path

        except Exception as e:
            logging.error(f"Error during data ingestion: {e}")
            raise CustomException(e, sys)


if __name__ == "__main__":

    ingestion = DataIngestion()

    train_path, test_path = ingestion.initiate_data_ingestion()

    print("\nTraining dataset:", train_path)
    print("Testing dataset:", test_path)
