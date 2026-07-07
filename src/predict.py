import pandas as pd
import joblib
import logging
import argparse
from src.feature_engineering import FeatureEngineer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def load_pipeline():
    """Loads the model and transformers."""
    try:
        model = joblib.load("saved_model/car_price_model.pkl")
        fe = FeatureEngineer(target_col=None)
        fe.load_transformers()
        return model, fe
    except Exception as e:
        logging.error(f"Failed to load the model or transformers. Ensure you have trained the model first. Error: {e}")
        return None, None

def predict_price(input_data: dict, model, fe):
    """
    Predicts the price of a car given its features.
    input_data should be a dictionary with feature names as keys.
    """
    try:
        df_input = pd.DataFrame([input_data])
        
        # We process the input data exactly like the training data
        # Note: input_data must have columns matching training data
        df_engineered = fe.engineer_features(df_input, training=False)
        
        # Reorder columns to match the model's expected order
        expected_cols = fe.categorical_cols + fe.numerical_cols
        # This basic reordering assumes order matches. A more robust way is to use model.feature_names_in_ if available.
        if hasattr(model, "feature_names_in_"):
            df_engineered = df_engineered[model.feature_names_in_]
            
        prediction = model.predict(df_engineered)[0]
        return prediction
    except Exception as e:
        logging.error(f"Prediction failed: {e}")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Car Price based on features.")
    parser.add_argument("--features", type=str, help="Comma separated key=value pairs, e.g., 'brand=toyota,year=2015,mileage=50000'")
    args = parser.parse_args()

    if args.features:
        # Parse features
        try:
            pairs = args.features.split(',')
            input_data = {}
            for pair in pairs:
                k, v = pair.split('=')
                # Try to convert to float if numeric
                try:
                    v = float(v)
                except ValueError:
                    pass
                input_data[k.strip()] = v
                
            model, fe = load_pipeline()
            if model and fe:
                price = predict_price(input_data, model, fe)
                if price is not None:
                    print(f"\nPredicted Car Price: ${price:,.2f}")
        except Exception as e:
            print(f"Error parsing features: {e}. Please use format 'key1=val1,key2=val2'")
    else:
        print("Please provide features using --features flag.")
