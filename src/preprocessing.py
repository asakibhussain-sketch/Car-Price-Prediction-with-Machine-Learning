import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class DataPreprocessor:
    def __init__(self, target_col):
        self.target_col = target_col

    def clean_data(self, df):
        """Cleans the dataset by handling missing values, duplicates, types, and outliers."""
        logging.info("Starting data cleaning...")
        
        # 1. Handle Missing Values
        logging.info("Handling missing values...")
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if df[col].dtype == 'object':
                    # Fill categorical with mode
                    df[col] = df[col].fillna(df[col].mode()[0])
                else:
                    # Fill numerical with median
                    df[col] = df[col].fillna(df[col].median())
        
        # 2. Drop Duplicate Rows
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            logging.info(f"Removing {duplicates} duplicate rows...")
            df = df.drop_duplicates()
            
        # 3. Clean string columns (whitespace, lowercase)
        logging.info("Cleaning whitespace from string columns...")
        for col in df.select_dtypes(include=['object']).columns:
            df[col] = df[col].astype(str).str.strip().str.lower()
            
        # 4. Handle Year/Date columns (Basic heuristic)
        for col in df.columns:
            if 'year' in col.lower() and df[col].dtype == 'object':
                try:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                    df[col] = df[col].fillna(df[col].median())
                    logging.info(f"Converted column '{col}' to numeric year.")
                except Exception as e:
                    logging.warning(f"Failed to convert '{col}' to year: {e}")

        # 5. Handle Outliers in numerical features (using IQR method)
        logging.info("Handling outliers in numerical columns...")
        num_cols = df.select_dtypes(include=['number']).columns
        for col in num_cols:
            if col != self.target_col and 'year' not in col.lower():
                # Cast integer columns to float to avoid LossySetitemError when capping
                df[col] = df[col].astype(float)
                
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Cap the outliers rather than removing them
                df.loc[df[col] < lower_bound, col] = lower_bound
                df.loc[df[col] > upper_bound, col] = upper_bound
        
        logging.info("Data cleaning completed.")
        return df

if __name__ == "__main__":
    pass
