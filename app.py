import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from src.feature_engineering import FeatureEngineer
from src.data_loader import DataLoader

# Configure Streamlit page - MUST BE THE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="AutoPrice AI | Premium Predictor",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a premium dark glassmorphism theme
st.markdown("""
<style>
    /* Hide Streamlit Default UI Elements */
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}

    /* Global Background */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.6) !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255,255,255,0.1);
    }
    
    /* Headers & Text */
    h1, h2, h3 {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
    }
    
    /* Input Fields */
    .stSelectbox div[data-baseweb="select"], .stNumberInput input {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: white !important;
        border-radius: 8px !important;
        transition: all 0.3s ease;
    }
    .stSelectbox div[data-baseweb="select"]:hover, .stNumberInput input:hover {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 1px #6366f1;
    }
    
    /* Button Styling */
    .stButton>button {
        background: linear-gradient(90deg, #4f46e5 0%, #7c3aed 100%);
        color: white;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        border: none;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px 0 rgba(99, 102, 241, 0.39);
        width: 100%;
        margin-top: 1rem;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.5);
    }
    .stButton>button:active {
        transform: translateY(0);
    }
    
    /* Prediction Result Box */
    .prediction-box {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        backdrop-filter: blur(10px);
        animation: fadeIn 0.5s ease-out;
        margin-top: 2rem;
    }
    
    .prediction-value {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(to right, #a855f7, #6366f1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0.5rem 0;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Cards for plots */
    .plot-container {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_transformers():
    try:
        model = joblib.load("saved_model/car_price_model.pkl")
        fe = FeatureEngineer(target_col=None)
        fe.load_transformers()
        return model, fe
    except Exception as e:
        return None, None

def load_data():
    try:
        loader = DataLoader("dataset/car_price.csv")
        df, target_col = loader.load_data()
        return df, target_col
    except Exception:
        return None, None

def main():
    # Sidebar
    st.sidebar.markdown("## 🚘 AutoPrice AI")
    st.sidebar.markdown("Premium vehicle valuation engine powered by Machine Learning.")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio("Navigation", ["🔍 Price Predictor", "📊 Market Analysis", "🧠 Model Intelligence"])
    
    model, fe = load_model_and_transformers()
    df, target_col = load_data()

    if page == "🔍 Price Predictor":
        st.markdown("<h1 style='text-align: center; margin-bottom: 0;'>Vehicle Valuation Engine</h1>", unsafe_allow_html=True)
        st.markdown("<p style='text-align: center; color: #94a3b8; font-size: 1.1rem; margin-bottom: 3rem;'>Enter vehicle specifications below to receive an AI-driven price estimate.</p>", unsafe_allow_html=True)
        
        if model is None or fe is None:
            st.error("Model engine is currently offline. Please run the training pipeline first.")
            return
        
        if df is not None:
            input_data = {}
            
            # Using containers and columns for layout
            with st.container():
                col1, col2 = st.columns(2)
                
                features = fe.categorical_cols + fe.numerical_cols
                half = len(features) // 2
                
                for i, feature in enumerate(features):
                    label = feature.replace('_', ' ').title()
                    
                    if feature in fe.categorical_cols:
                        unique_vals = df[feature].dropna().unique().tolist()
                        if i < half:
                            input_data[feature] = col1.selectbox(f"{label}", unique_vals)
                        else:
                            input_data[feature] = col2.selectbox(f"{label}", unique_vals)
                    else:
                        min_val = float(df[feature].min())
                        max_val = float(df[feature].max())
                        mean_val = float(df[feature].mean())
                        if i < half:
                            input_data[feature] = col1.number_input(f"{label}", min_value=min_val, max_value=max_val, value=mean_val)
                        else:
                            input_data[feature] = col2.number_input(f"{label}", min_value=min_val, max_value=max_val, value=mean_val)

            # Center the predict button
            _, btn_col, _ = st.columns([1, 2, 1])
            with btn_col:
                if st.button("Generate Valuation"):
                    with st.spinner("Analyzing market data..."):
                        try:
                            df_input = pd.DataFrame([input_data])
                            df_engineered = fe.engineer_features(df_input, training=False)
                            
                            if hasattr(model, "feature_names_in_"):
                                df_engineered = df_engineered[model.feature_names_in_]
                            
                            prediction = model.predict(df_engineered)[0]
                            
                            st.markdown(f"""
                            <div class="prediction-box">
                                <p style="color: #cbd5e1; font-size: 1.2rem; margin: 0; text-transform: uppercase; letter-spacing: 2px;">Estimated Market Value</p>
                                <div class="prediction-value">${prediction:,.2f}</div>
                                <p style="color: #64748b; font-size: 0.9rem; margin: 0;">Based on real-time Extra Trees Regressor analysis</p>
                            </div>
                            """, unsafe_allow_html=True)
                        except Exception as e:
                            st.error(f"Valuation failed: {e}")
        else:
            st.error("Database unavailable. Please upload `car_price.csv`.")

    elif page == "📊 Market Analysis":
        st.markdown("<h1>Market Data Analysis</h1>", unsafe_allow_html=True)
        st.markdown("<p style='color: #94a3b8; margin-bottom: 2rem;'>Explore the underlying data trends driving our valuation model.</p>", unsafe_allow_html=True)
        
        if df is None:
            st.error("Database unavailable.")
            return
            
        with st.expander("View Raw Dataset", expanded=False):
            st.dataframe(df.head(100), use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown('<div class="plot-container">', unsafe_allow_html=True)
            st.subheader(f"Price Distribution")
            fig, ax = plt.subplots(figsize=(8, 5))
            fig.patch.set_facecolor('none')
            ax.set_facecolor('none')
            ax.tick_params(colors='white')
            ax.xaxis.label.set_color('white')
            ax.yaxis.label.set_color('white')
            ax.title.set_color('white')
            for spine in ax.spines.values():
                spine.set_color((1.0, 1.0, 1.0, 0.2))
                
            sns.histplot(df[target_col], kde=True, ax=ax, color='#8b5cf6')
            st.pyplot(fig)
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="plot-container">', unsafe_allow_html=True)
            st.subheader("Categorical Trends")
            cat_cols = df.select_dtypes(include=['object']).columns
            if len(cat_cols) > 0:
                selected_cat = st.selectbox("Select Feature", cat_cols, key='cat')
                fig2, ax2 = plt.subplots(figsize=(8, 5))
                fig2.patch.set_facecolor('none')
                ax2.set_facecolor('none')
                ax2.tick_params(colors='white')
                ax2.xaxis.label.set_color('white')
                ax2.yaxis.label.set_color('white')
                for spine in ax2.spines.values():
                    spine.set_color((1.0, 1.0, 1.0, 0.2))
                    
                sns.countplot(y=selected_cat, data=df, order=df[selected_cat].value_counts().index[:10], ax=ax2, palette='cool')
                st.pyplot(fig2)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col2:
            st.markdown('<div class="plot-container">', unsafe_allow_html=True)
            st.subheader("Numeric Relationships")
            num_cols = df.select_dtypes(include=['number']).columns.drop(target_col)
            if len(num_cols) > 0:
                selected_num = st.selectbox("Select Feature", num_cols, key='num')
                fig3, ax3 = plt.subplots(figsize=(8, 5))
                fig3.patch.set_facecolor('none')
                ax3.set_facecolor('none')
                ax3.tick_params(colors='white')
                ax3.xaxis.label.set_color('white')
                ax3.yaxis.label.set_color('white')
                for spine in ax3.spines.values():
                    spine.set_color((1.0, 1.0, 1.0, 0.2))
                    
                sns.scatterplot(x=selected_num, y=target_col, data=df, ax=ax3, color='#0ea5e9', alpha=0.7, s=60)
                st.pyplot(fig3)
            st.markdown('</div>', unsafe_allow_html=True)
            
            if os.path.exists("outputs/correlation_heatmap.png"):
                st.markdown('<div class="plot-container">', unsafe_allow_html=True)
                st.subheader("Feature Correlation")
                st.image("outputs/correlation_heatmap.png", use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

    elif page == "🧠 Model Intelligence":
        st.markdown("<h1>Model Intelligence</h1>", unsafe_allow_html=True)
        st.markdown("<p style='color: #94a3b8; margin-bottom: 2rem;'>Deep dive into the predictive engine's performance metrics and feature importance.</p>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown('<div class="plot-container">', unsafe_allow_html=True)
            st.subheader("Feature Importance")
            st.markdown("Discover which variables carry the most weight in determining a vehicle's value.")
            if os.path.exists("outputs/feature_importance.png"):
                st.image("outputs/feature_importance.png", use_container_width=True)
            else:
                st.info("Feature importance data is generating...")
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="plot-container">', unsafe_allow_html=True)
            st.subheader("Residual Distribution")
            st.markdown("Analyzing the variance between predicted and actual market values.")
            if os.path.exists("outputs/residual_plot.png"):
                st.image("outputs/residual_plot.png", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
                
        with col2:
            st.markdown('<div class="plot-container">', unsafe_allow_html=True)
            st.subheader("Prediction Accuracy")
            st.markdown("Visualizing the model's performance: Predicted vs Actual Prices.")
            if os.path.exists("outputs/predicted_vs_actual.png"):
                st.image("outputs/predicted_vs_actual.png", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
if __name__ == "__main__":
    main()
