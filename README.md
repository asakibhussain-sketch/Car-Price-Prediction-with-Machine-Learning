# CodeAlpha Task 3: Car Price Prediction with Machine Learning

## Project Overview
This project is an internship-level machine learning application developed for CodeAlpha Task 3. The objective is to predict the selling price of a car based on various features such as brand, year, fuel type, transmission, mileage, engine size, horsepower, and other available attributes. 

The project is beginner-friendly yet follows professional software engineering and machine learning best practices. It features a complete offline machine learning pipeline and a professional Streamlit dashboard.

## Objectives
- Implement a complete end-to-end machine learning pipeline offline.
- Handle data cleaning, exploratory data analysis, and feature engineering automatically.
- Train and compare multiple regression models (Linear Regression, Decision Tree, Random Forest, Gradient Boosting, Extra Trees).
- Select the best model and save it for future predictions.
- Provide a user-friendly and professional web dashboard using Streamlit to interact with the model and view insights.

## Dataset
The dataset should be provided as `car_price.csv` and placed in the `dataset/` directory. 
The pipeline expects standard car attributes and will automatically detect the target column (e.g., `price`, `selling_price`) and handle column names gracefully.

## Features
- **Automated Preprocessing**: Handles missing values (mode for categorical, median for numerical), drops duplicates, cleans strings, and caps outliers.
- **Robust Feature Engineering**: Encodes categorical variables (handling unseen categories safely) and scales numerical data using StandardScaler.
- **Model Comparison**: Automatically trains multiple models and selects the best one based on the R² score.
- **Visual Insights**: Generates correlation heatmaps, feature importance charts, and residual plots.
- **Interactive Dashboard**: A Streamlit app for predicting prices with a dark, professional theme.

## Technologies Used
- **Python 3.11+**
- **Pandas & NumPy** (Data Manipulation)
- **Scikit-Learn** (Machine Learning Pipeline)
- **Matplotlib & Seaborn** (Static Visualizations)
- **Plotly** (Interactive Visualizations)
- **Joblib** (Model Saving/Loading)
- **Streamlit** (Web Dashboard)

## Installation

1. **Clone or Download the Repository**
2. **Navigate to the Project Directory**
   ```bash
   cd CodeAlpha_Car_Price_Prediction
   ```
3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Project Workflow & How to Run

### Step 1: Provide the Dataset
Upload your dataset file and save it exactly as:
`dataset/car_price.csv`

### Step 2: Run the ML Pipeline
Run the main script to start the pipeline. This script will load the data, clean it, train the models, generate evaluation plots, and save the best model.
```bash
python main.py
```
After running, check the `outputs/` folder for generated charts and the `saved_model/` folder for `car_price_model.pkl`.

### Step 3: Run the Streamlit Application
Launch the interactive dashboard to make predictions and view EDA charts.
```bash
streamlit run app.py
```

### Step 4: Command-Line Predictions (Optional)
You can also use the CLI script to predict car prices.
```bash
python src/predict.py --features "brand=toyota,year=2015,mileage=50000"
```

## Results
The pipeline evaluates models using R², MAE, MSE, and RMSE. The best model is automatically saved. You can find detailed metric comparisons printed in the console during the pipeline execution, and visual results in the `outputs/` directory.

### Screenshots Placeholder
*(Add screenshots of your Streamlit app and EDA charts here)*
- Dashboard View
- Feature Importance Chart
- Predicted vs Actual Plot

## Future Improvements
- Implement Cross-Validation and GridSearchCV for deeper hyperparameter tuning.
- Add advanced NLP handling if text-heavy columns (like car descriptions) are present.
- Deploy the Streamlit app to a cloud platform (e.g., Streamlit Community Cloud, Heroku) when internet access is permitted.

## License
This project is created for the CodeAlpha Internship Program.
