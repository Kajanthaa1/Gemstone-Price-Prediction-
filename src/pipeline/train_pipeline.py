import os
import sys
from src.logger import logging
from src.exception import CustomException
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

class TrainPipeline:
    def __init__(self):
        pass

    def run_pipeline(self):
        logging.info("Starting the training pipeline...")
        try:
            # Step 1: Data Ingestion
            data_ingestion = DataIngestion()
            train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()
            logging.info("Data Ingestion completed successfully.")

            # Step 2: Data Transformation
            data_transformation = DataTransformation()
            train_arr, test_arr = data_transformation.initiate_data_transformation(train_data_path, test_data_path)
            logging.info("Data Transformation completed successfully.")

            # Step 3: Model Training
            model_trainer = ModelTrainer()
            model_trainer.initiate_model_training(train_arr, test_arr)
            logging.info("Model Training completed successfully.")

            return True

        except Exception as e:
            logging.info("Exception occurred in the training pipeline")
            raise CustomException(e, sys)

if __name__ == "__main__":
    pipeline = TrainPipeline()
    pipeline.run_pipeline()
    print("Training Pipeline Execution Complete. Model artifacts have been updated.")
