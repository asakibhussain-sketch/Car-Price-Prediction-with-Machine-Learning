import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import r2_score
import joblib
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class ModelTrainer:
    def __init__(self, target_col):
        self.target_col = target_col
        self.models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Random Forest": RandomForestRegressor(random_state=42),
            "Gradient Boosting": GradientBoostingRegressor(random_state=42),
            "Extra Trees": ExtraTreesRegressor(random_state=42)
        }
        self.best_model = None
        self.best_model_name = ""

    def prepare_data(self, df):
        """Splits the dataset into training and testing sets."""
        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]
        return train_test_split(X, y, test_size=0.2, random_state=42)

    def train_and_compare(self, X_train, X_test, y_train, y_test):
        """Trains multiple models and compares their performance."""
        results = []
        best_r2 = -float("inf")

        logging.info("Training and comparing models...")
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            r2 = r2_score(y_test, y_pred)
            results.append({"Model": name, "R2_Score": r2})
            logging.info(f"{name} R2 Score: {r2:.4f}")

            if r2 > best_r2:
                best_r2 = r2
                self.best_model = model
                self.best_model_name = name

        results_df = pd.DataFrame(results).sort_values(by="R2_Score", ascending=False)
        print("\n--- Model Comparison ---")
        print(results_df.to_string(index=False))
        logging.info(f"Best Model: {self.best_model_name} with R2 Score: {best_r2:.4f}")
        
        return results_df, self.best_model, self.best_model_name

    def tune_hyperparameters(self, X_train, y_train):
        """Optional: Perform GridSearchCV on the best model type (Example with RF)."""
        if "Random Forest" in self.best_model_name:
            logging.info("Tuning hyperparameters for Random Forest...")
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5]
            }
            grid_search = GridSearchCV(RandomForestRegressor(random_state=42), param_grid, cv=3, scoring='r2', n_jobs=-1)
            grid_search.fit(X_train, y_train)
            self.best_model = grid_search.best_estimator_
            logging.info(f"Best parameters: {grid_search.best_params_}")

    def save_model(self, filepath="saved_model/car_price_model.pkl"):
        """Saves the best trained model."""
        import os
        directory = os.path.dirname(filepath)
        if not os.path.exists(directory):
            os.makedirs(directory)
            
        joblib.dump(self.best_model, filepath)
        logging.info(f"Model successfully saved to {filepath}")
        
    def load_model(self, filepath="saved_model/car_price_model.pkl"):
        """Loads a saved model."""
        self.best_model = joblib.load(filepath)
        logging.info("Model loaded successfully.")
        return self.best_model
