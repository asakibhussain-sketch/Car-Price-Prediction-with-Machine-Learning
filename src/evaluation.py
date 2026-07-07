import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import os
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class ModelEvaluator:
    def __init__(self, output_dir="outputs/"):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def evaluate_model(self, model, X_test, y_test, model_name):
        """Calculates evaluation metrics and displays them."""
        y_pred = model.predict(X_test)
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)

        print(f"\n--- Evaluation Metrics for {model_name} ---")
        print(f"R² Score : {r2:.4f} (Higher is better, max 1.0)")
        print(f"MAE      : {mae:.2f} (Average absolute error in prediction)")
        print(f"MSE      : {mse:.2f} (Average squared error)")
        print(f"RMSE     : {rmse:.2f} (Root Mean Squared Error, in same units as target)")
        
        self.plot_predicted_vs_actual(y_test, y_pred)
        self.plot_residuals(y_test, y_pred)
        
        return r2, mae, mse, rmse

    def plot_predicted_vs_actual(self, y_test, y_pred):
        """Plots Predicted vs Actual values."""
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=y_test, y=y_pred, alpha=0.6, color='b')
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        plt.xlabel('Actual Prices')
        plt.ylabel('Predicted Prices')
        plt.title('Predicted vs Actual Prices')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'predicted_vs_actual.png'))
        plt.close()
        logging.info("Saved predicted_vs_actual.png")

    def plot_residuals(self, y_test, y_pred):
        """Plots the residual errors."""
        residuals = y_test - y_pred
        plt.figure(figsize=(8, 6))
        sns.histplot(residuals, kde=True, bins=30, color='purple')
        plt.xlabel('Residuals (Actual - Predicted)')
        plt.title('Residuals Distribution')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'residual_plot.png'))
        plt.close()
        logging.info("Saved residual_plot.png")

    def plot_feature_importance(self, model, feature_names):
        """Plots feature importance if the model supports it."""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_imp_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values(by='Importance', ascending=False)

            plt.figure(figsize=(10, 8))
            sns.barplot(x='Importance', y='Feature', data=feature_imp_df.head(15), palette='viridis')
            plt.title('Top 15 Feature Importances')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'feature_importance.png'))
            plt.close()
            logging.info("Saved feature_importance.png")
            
            print("\n--- Feature Importance ---")
            print(feature_imp_df.head(10).to_string(index=False))
            print("Explanation: Features at the top contribute the most to predicting the car's price.")
        else:
            logging.warning("Model does not support feature_importances_ attribute.")
            
    def generate_eda_plots(self, df, target_col):
        """Generates some basic EDA plots."""
        # Correlation Heatmap
        plt.figure(figsize=(12, 8))
        num_cols = df.select_dtypes(include=['number'])
        sns.heatmap(num_cols.corr(), annot=True, cmap='coolwarm', fmt=".2f")
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'correlation_heatmap.png'))
        plt.close()
        logging.info("Saved correlation_heatmap.png")
