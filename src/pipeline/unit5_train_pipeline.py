
import sys

from src.logger import logging
from src.exception import CustomException

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.unit5_model_trainer import Unit5ModelTrainer


class Unit5TrainPipeline:

    def start_training(self):

        try:
            logging.info("Unit 5 training pipeline started")

            # Step 1: Data Ingestion
            print("\nSTEP 1: DATA INGESTION")

            ingestion = DataIngestion()
            train_path, test_path = (
                ingestion.initiate_data_ingestion()
            )

            # Step 2: Data Transformation
            print("\nSTEP 2: DATA TRANSFORMATION")

            transformation = DataTransformation()

            X_train, y_train, X_test, y_test = (
                transformation.initiate_data_transformation(
                    train_path,
                    test_path
                )
            )

            # Step 3: Model Comparison and Hyperparameter Tuning
            print("\nSTEP 3: MODEL COMPARISON AND TUNING")

            trainer = Unit5ModelTrainer()

            best_model, results = (
                trainer.initiate_model_training(
                    X_train,
                    y_train,
                    X_test,
                    y_test
                )
            )

            logging.info("Unit 5 pipeline completed successfully")

            return best_model, results

        except Exception as e:
            logging.error(f"Unit 5 pipeline failed: {e}")
            raise CustomException(e, sys)


if __name__ == "__main__":

    pipeline = Unit5TrainPipeline()

    best_model, results = pipeline.start_training()

    print("\n========== UNIT 5 COMPLETED ==========")

    print("\nMODEL COMPARISON")

    for name, metrics in results["Model Comparison"].items():
        print(f"\n{name}")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    print("\nSelected Model:", results["Selected Model"])
    print("Best Parameters:", results["Best Parameters"])
    print(f"Best CV ROC-AUC: {results['Best CV ROC-AUC']:.4f}")

    print("\nFINAL TEST RESULTS")

    for metric, value in results["Final Test Results"].items():
        print(f"{metric}: {value:.4f}")

    print("\nComparison report: reports/unit5_model_comparison.csv")
    print("Tuned model: artifacts/model.pkl")
