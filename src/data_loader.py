import os
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class DataLoader:
    def __init__(self, filepath="dataset/car_price.csv"):
        self.filepath = filepath
        self.target_col = None

    def load_data(self):
        """Loads dataset and performs initial checks."""
        if not os.path.exists(self.filepath):
            logging.error(f"Dataset not found at {self.filepath}")
            raise FileNotFoundError(
                f"Error: Could not find dataset at {self.filepath}. "
                "Please ensure the file exists and is named correctly."
            )
        
        logging.info(f"Loading data from {self.filepath}...")
        df = pd.read_csv(self.filepath)
        
        # Clean column names
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
        
        logging.info(f"Dataset loaded successfully with shape {df.shape}")
        
        self.detect_target_column(df)
        return df, self.target_col

    def detect_target_column(self, df):
        """Automatically detect the target column based on common naming conventions."""
        possible_targets = ['price', 'selling_price', 'msrp', 'cost']
        for col in possible_targets:
            if col in df.columns:
                self.target_col = col
                logging.info(f"Automatically detected target column: '{col}'")
                return
        
        # If not found, assume the last numerical column might be the target
        num_cols = df.select_dtypes(include=['number']).columns
        if len(num_cols) > 0:
            self.target_col = num_cols[-1]
            logging.warning(f"Could not explicitly detect target column. Assuming last numeric column: '{self.target_col}'")
        else:
            raise ValueError("Could not detect a suitable target column for regression.")

    def explore_data(self, df):
        """Prints a statistical summary and basic info of the dataset."""
        print("-" * 50)
        print("DATASET OVERVIEW")
        print("-" * 50)
        print("\n--- First 10 Rows ---")
        print(df.head(10))
        print("\n--- Last 10 Rows ---")
        print(df.tail(10))
        print("\n--- Dataset Shape ---")
        print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
        print("\n--- Columns ---")
        print(df.columns.tolist())
        print("\n--- Data Types ---")
        print(df.dtypes)
        print("\n--- Missing Values ---")
        print(df.isnull().sum())
        print("\n--- Duplicate Rows ---")
        print(df.duplicated().sum())
        print("\n--- Statistical Summary ---")
        print(df.describe(include="all"))
        print("-" * 50)

if __name__ == "__main__":
    # Test script standalone
    loader = DataLoader()
    try:
        data, target = loader.load_data()
        loader.explore_data(data)
    except Exception as e:
        print(e)
