import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class FeatureEngineer:
    def __init__(self, target_col):
        self.target_col = target_col
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.numerical_cols = []
        self.categorical_cols = []

    def engineer_features(self, df, training=True):
        """Encodes categorical features and scales numerical features."""
        logging.info("Starting feature engineering...")
        df_engineered = df.copy()
        
        # Identify column types
        if training:
            self.categorical_cols = df_engineered.select_dtypes(include=['object']).columns.tolist()
            self.numerical_cols = df_engineered.select_dtypes(include=['number']).columns.tolist()
            if self.target_col in self.numerical_cols:
                self.numerical_cols.remove(self.target_col)
                
        # Handle categorical encoding
        for col in self.categorical_cols:
            if col in df_engineered.columns:
                if training:
                    le = LabelEncoder()
                    # Add a default 'Unknown' category to handle unseen data during prediction
                    classes = df_engineered[col].unique().tolist()
                    classes.append('Unknown')
                    le.fit(classes)
                    self.label_encoders[col] = le
                    
                # Replace unseen categories with 'Unknown'
                if not training:
                    known_classes = set(self.label_encoders[col].classes_)
                    df_engineered[col] = df_engineered[col].apply(lambda x: x if x in known_classes else 'Unknown')
                
                df_engineered[col] = self.label_encoders[col].transform(df_engineered[col])

        # Feature Scaling
        if len(self.numerical_cols) > 0:
            if training:
                df_engineered[self.numerical_cols] = self.scaler.fit_transform(df_engineered[self.numerical_cols])
            else:
                df_engineered[self.numerical_cols] = self.scaler.transform(df_engineered[self.numerical_cols])
                
        # Drop unnecessary columns if any (e.g. ID columns)
        cols_to_drop = [col for col in df_engineered.columns if 'id' in col.lower() or 'unnamed' in col.lower()]
        if cols_to_drop:
            logging.info(f"Dropping unnecessary columns: {cols_to_drop}")
            df_engineered = df_engineered.drop(columns=cols_to_drop)

        logging.info("Feature engineering completed.")
        return df_engineered

    def save_transformers(self, directory="saved_model/"):
        """Save encoders and scalers for prediction."""
        import os
        if not os.path.exists(directory):
            os.makedirs(directory)
        
        joblib.dump(self.label_encoders, os.path.join(directory, 'label_encoders.pkl'))
        joblib.dump(self.scaler, os.path.join(directory, 'scaler.pkl'))
        joblib.dump({'num': self.numerical_cols, 'cat': self.categorical_cols}, os.path.join(directory, 'features_info.pkl'))
        logging.info("Transformers saved successfully.")
        
    def load_transformers(self, directory="saved_model/"):
        """Load encoders and scalers for prediction."""
        import os
        self.label_encoders = joblib.load(os.path.join(directory, 'label_encoders.pkl'))
        self.scaler = joblib.load(os.path.join(directory, 'scaler.pkl'))
        feat_info = joblib.load(os.path.join(directory, 'features_info.pkl'))
        self.numerical_cols = feat_info['num']
        self.categorical_cols = feat_info['cat']
        logging.info("Transformers loaded successfully.")
