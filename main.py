import os
import logging
from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.model import ModelTrainer
from src.evaluation import ModelEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def main():
    print("="*60)
    print(" CAR PRICE PREDICTION PIPELINE ".center(60, '='))
    print("="*60)
    
    # 1. Load Data
    loader = DataLoader(filepath="dataset/car_price.csv")
    try:
        df, target_col = loader.load_data()
    except Exception as e:
        print(f"\n[ERROR] Pipeline stopped: {e}")
        return

    # Basic Exploration
    loader.explore_data(df)

    # 2. Data Cleaning
    preprocessor = DataPreprocessor(target_col=target_col)
    df_clean = preprocessor.clean_data(df)

    # 3. Exploratory Data Analysis & Evaluator setup
    evaluator = ModelEvaluator(output_dir="outputs/")
    evaluator.generate_eda_plots(df_clean, target_col)

    # 4. Feature Engineering
    engineer = FeatureEngineer(target_col=target_col)
    df_engineered = engineer.engineer_features(df_clean, training=True)
    engineer.save_transformers(directory="saved_model/")

    # 5. Model Training
    trainer = ModelTrainer(target_col=target_col)
    X_train, X_test, y_train, y_test = trainer.prepare_data(df_engineered)
    
    results_df, best_model, best_model_name = trainer.train_and_compare(X_train, X_test, y_train, y_test)

    # (Optional) Hyperparameter tuning on best model
    trainer.tune_hyperparameters(X_train, y_train)

    # 6. Evaluation
    r2, mae, mse, rmse = evaluator.evaluate_model(trainer.best_model, X_test, y_test, trainer.best_model_name)
    
    # 7. Feature Importance
    if hasattr(trainer.best_model, "feature_names_in_"):
        feature_names = trainer.best_model.feature_names_in_
    else:
        feature_names = X_train.columns
    evaluator.plot_feature_importance(trainer.best_model, feature_names)

    # 8. Save Best Model
    trainer.save_model(filepath="saved_model/car_price_model.pkl")

    print("="*60)
    print(" PIPELINE COMPLETED SUCCESSFULLY ".center(60, '='))
    print("="*60)
    print("Check the 'outputs/' folder for visualization plots.")
    print("Check the 'saved_model/' folder for the trained model pipeline.")

if __name__ == "__main__":
    main()
