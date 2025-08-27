# app.py
import streamlit as st
import joblib
import numpy as np
import pandas as pd
# Removed matplotlib and seaborn imports
import os

# Load the trained model
rf = joblib.load('ev_range_rf.joblib')

# Set page configuration
st.set_page_config(
    page_title="EV Range Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Prediction", "EDA & Insights", "Feature Importance", "About"])

# Load data for EDA
@st.cache_data
def load_data():
    return pd.read_csv('ev_data.csv')

df = load_data()

if page == "Prediction":
    st.title("🚗 EV Range Predictor")
    
    st.markdown("""
    This app predicts the remaining range of an electric vehicle based on current driving conditions.
    Adjust the sliders and select options to see how different factors affect your EV's range.
    """)
    
    # Create input widgets in two columns
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Vehicle Parameters")
        battery = st.slider("Battery %", 0, 100, 60, help="Current battery state of charge")
        speed = st.slider("Speed (km/h)", 0, 160, 60, help="Current driving speed")
        mode = st.selectbox("Driving mode", ["City", "Highway"], help="City or highway driving conditions")
    
    with col2:
        st.subheader("Environmental Factors")
        temp = st.slider("Outside Temp (°C)", -10, 50, 25, help="Ambient temperature")
        elev = st.number_input("Elevation change (m/km average)", value=0.0, 
                              help="Positive for uphill, negative for downhill")
        acc = st.slider("Accessory load (0 none - 1 heavy)", 0.0, 1.0, 0.2,
                       help="AC, heating, lights, etc.")
        regen = st.selectbox("Regenerative braking active?", ["No", "Yes"], help="Energy recovery system")
    
    # Convert inputs to model format
    mode_bin = 0 if mode == "City" else 1
    regen_bin = 1 if regen == "Yes" else 0
    
    if st.button("🚀 Predict Range", type="primary", use_container_width=True):
        # Prepare input for prediction
        x = np.array([[battery, speed, temp, mode_bin, elev, acc, regen_bin]])
        pred = rf.predict(x)[0]
        
        # Display prediction with styling
        st.success(f"""
        ## 📊 Prediction Result
        **Predicted remaining range:** {pred:.1f} km
        
        **Input Parameters:**
        - Battery: {battery}%
        - Speed: {speed} km/h
        - Temperature: {temp}°C
        - Driving Mode: {mode}
        - Elevation Change: {elev} m/km
        - Accessory Load: {acc}
        - Regenerative Braking: {regen}
        """)
        
        # Show feature importance insights
        st.markdown("### 💡 Range Optimization Tips")
        
        tips = []
        if speed > 80:
            speed_improvement = (speed - 60) * 0.6
            tips.append(f"**Speed Tip:** Reducing speed from {speed} km/h to 60 km/h could increase range by approximately {speed_improvement:.1f} km")
        
        if acc > 0.5:
            acc_improvement = (acc - 0.2) * 15
            tips.append(f"**Accessory Tip:** Reducing accessory load from {acc:.1f} to 0.2 could increase range by approximately {acc_improvement:.1f} km")
        
        if temp < 10:
            tips.append(f"**Temperature Tip:** Cold weather ({temp}°C) reduces efficiency. Pre-conditioning the battery while plugged in could help.")
        
        if regen == "No":
            tips.append("**Regen Tip:** Enabling regenerative braking could increase range by approximately 10 km")
        
        if mode == "Highway":
            tips.append("**Driving Mode Tip:** City driving with more stop-and-go traffic (and regen braking) typically provides better range than highway driving")
        
        for tip in tips:
            st.info(tip)

elif page == "EDA & Insights":
    st.title("📊 Exploratory Data Analysis")
    
    st.markdown("""
    Explore the synthetic EV dataset used to train the prediction model.
    This data includes 5,000 samples with various driving and environmental factors.
    """)
    
    # Dataset overview
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Samples", len(df))
    with col2:
        st.metric("Features", len(df.columns) - 1)
    with col3:
        st.metric("Average Range", f"{df['range_km'].mean():.1f} km")
    
    # Basic statistics
    st.subheader("Dataset Statistics")
    st.dataframe(df.describe(), use_container_width=True)
    
    # Correlation heatmap
    st.subheader("Feature Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 8))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
    plt.title('Feature Correlation Heatmap')
    st.pyplot(fig)
    
    # Range distribution
    st.subheader("Range Distribution")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(df['range_km'], bins=30, kde=True, ax=ax)
    plt.title('Distribution of Predicted Range')
    plt.xlabel('Range (km)')
    plt.ylabel('Frequency')
    st.pyplot(fig)
    
    # Battery vs Range scatter
    st.subheader("Battery Percentage vs Range")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(x='battery_pct', y='range_km', data=df, alpha=0.3, ax=ax)
    plt.title('Battery % vs Predicted Range')
    plt.xlabel('Battery Percentage (%)')
    plt.ylabel('Range (km)')
    st.pyplot(fig)

elif page == "Feature Importance":
    st.title("🔍 Feature Importance Analysis")
    
    st.markdown("""
    Understand which factors most significantly impact the predicted EV range.
    The Random Forest model provides insights into feature importance.
    """)
    
    # Get feature importance
    feature_names = ['battery_pct', 'speed_kmh', 'temp_c', 'driving_mode', 'elevation_change', 'accessory_load', 'regen']
    importance = rf.feature_importances_
    
    # Create importance dataframe
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values('Importance', ascending=False)
    
    # Display importance table
    st.subheader("Feature Importance Scores")
    st.dataframe(importance_df, use_container_width=True)
    
    # Bar chart
    st.subheader("Feature Importance Visualization")
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=importance_df, ax=ax, palette='viridis')
    plt.title('Feature Importance in EV Range Prediction')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    st.pyplot(fig)
    
    # Insights
    st.subheader("Key Insights")
    st.info("""
    - **Battery Percentage** is the dominant predictor (98.13%) - this makes sense as it's the primary energy source
    - **Speed** is the second most important factor (1.17%) - higher speeds significantly reduce range
    - **Accessory Load** (0.24%) and environmental factors have smaller but measurable impacts
    - Driving mode and regenerative braking have minimal individual impact but contribute to overall accuracy
    """)

else:  # About page
    st.title("ℹ️ About This Project")
    
    st.markdown("""
    ## EV Range Predictor - Machine Learning Project
    
    This project demonstrates a complete machine learning pipeline for predicting electric vehicle range:
    
    ### 📊 Project Overview
    - **Synthetic Data Generation**: Created realistic EV driving data with 5,000 samples
    - **Machine Learning**: Trained Random Forest and Linear Regression models
    - **Web Application**: Interactive Streamlit app for real-time predictions
    - **Performance**: Achieved MAE of 7.67 km and R² of 0.992
    
    ### 🚀 Features
    - Real-time range predictions based on driving conditions
    - Feature importance analysis and optimization tips
    - Comprehensive exploratory data analysis
    - User-friendly interface with actionable insights
    
    ### 🛠️ Technical Stack
    - Python, Scikit-learn, Pandas, NumPy
    - Streamlit for web interface
    - Matplotlib and Seaborn for visualizations
    - Joblib for model persistence
    
    ### 📈 Model Performance
    **Random Forest Model:**
    - Mean Absolute Error: 7.67 km
    - R² Score: 0.992
    - Top Feature: Battery Percentage (98.13% importance)
    
    **Note:** Predictions are based on synthetic data. Actual range may vary depending on specific vehicle models and real-world conditions.
    """)
    
    st.markdown("---")
    st.markdown("""
    ### 🎯 Getting Started
    1. Use the **Prediction** page to get real-time range estimates
    2. Explore the **EDA & Insights** page to understand the data
    3. Check **Feature Importance** to see what factors matter most
    
    ### 📚 Next Steps
    - Integrate real-world EV telemetry data
    - Add per-vehicle calibration
    - Implement time-series predictions
    - Deploy as a production web service
    """)

# Footer
st.markdown("---")
st.caption("Built with ❤️ using Python, Scikit-learn, and Streamlit | EV Range Predictor Demo")
