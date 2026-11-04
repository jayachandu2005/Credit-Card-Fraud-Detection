
import sys

from src.logger import logging
from src.exception import CustomException

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


class TrainPipeline:

    def start_training(self):

        try:
            logging.info("Training pipeline started")

            # Step 1: Data Ingestion
            logging.info("Starting data ingestion")

            ingestion = DataIngestion()

            train_path, test_path = (
                ingestion.initiate_data_ingestion()
            )

            # Step 2: Data Transformation
            logging.info("Starting data transformation")

            transformation = DataTransformation()

            (
                X_train,
                y_train,
                X_test,
                y_test
            ) = transformation.initiate_data_transformation(
                train_path,
                test_path
            )

            # Step 3: Model Training
            logging.info("Starting model training")

            trainer = ModelTrainer()

            best_model, model_results = (
                trainer.initiate_model_training(
                    X_train,
                    y_train,
                    X_test,
                    y_test
                )
            )

            logging.info("Training pipeline completed successfully")

            return best_model, model_results

        except Exception as e:
            logging.error(f"Training pipeline failed: {e}")
            raise CustomException(e, sys)


if __name__ == "__main__":

    pipeline = TrainPipeline()

    best_model, results = pipeline.start_training()

    print("\nTraining Pipeline Completed Successfully!")

    print("\nModel Comparison:")

    for model_name, metrics in results.items():
        print(f"\n{model_name}")

        for metric_name, value in metrics.items():
            print(f"{metric_name}: {value:.4f}")

    print("\nBest model saved at: artifacts/model.pkl")
# Training pipeline will be implemented in the next module.
