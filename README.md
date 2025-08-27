# EV Range Predictor

A machine learning project that predicts the remaining range of electric vehicles based on driving conditions, battery state, and environmental factors.

## 📊 Project Overview

This project demonstrates:
- Synthetic EV data generation
- Exploratory data analysis (EDA)
- Machine learning model training (Random Forest & Linear Regression)
- Feature importance analysis
- Interactive Streamlit web application
- Range optimization tips

## 🚀 Features

- **Data Generation**: Synthetic EV dataset with realistic range calculations
- **Model Training**: Random Forest and Linear Regression models
- **Performance Metrics**: MAE: 7.67 km, R²: 0.992
- **Interactive Demo**: Streamlit web app for real-time predictions
- **Feature Analysis**: Battery percentage is the most important predictor (98.13%)

## 📈 Model Performance

### Metrics:
- **Linear Regression**: MAE=6.84 km, RMSE=8.96 km, R²=0.993
- **Random Forest**: MAE=7.67 km, RMSE=9.79 km, R²=0.992

### Feature Importance:
1. **battery_pct**: 98.13%
2. **speed_kmh**: 1.17%
3. **accessory_load**: 0.24%
4. **elevation_change**: 0.15%
5. **temp_c**: 0.13%
6. **regen**: 0.12%
7. **driving_mode**: 0.06%

## 🛠️ Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ev-range-predictor
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## 📁 Project Structure

```
ev-range-predictor/
├── generate_ev_data.py    # Synthetic data generation
├── train_ev_model.py      # Model training script
├── feature_importance.py  # Feature analysis
├── simple_eda.py          # Exploratory data analysis
├── app.py                 # Streamlit web application
├── ev_data.csv            # Generated dataset
├── ev_range_rf.joblib     # Trained Random Forest model
├── ev_range_lr.joblib     # Trained Linear Regression model
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## 🎯 Usage

### 1. Generate Data:
```bash
python generate_ev_data.py
```

### 2. Train Models:
```bash
python train_ev_model.py
```

### 3. Run EDA:
```bash
python simple_eda.py
```

### 4. Check Feature Importance:
```bash
python feature_importance.py
```

### 5. Launch Web App:
```bash
streamlit run app.py
```

## 📊 Dataset Details

The synthetic dataset contains 5,000 samples with the following features:
- `battery_pct`: Battery percentage (5-100%)
- `speed_kmh`: Driving speed (0-180 km/h)
- `temp_c`: Outside temperature (-10 to 50°C)
- `driving_mode`: City (0) or Highway (1)
- `elevation_change`: Elevation change per km (-115 to 118 m/km)
- `accessory_load`: Accessory usage (0-1)
- `regen`: Regenerative braking (0=off, 1=on)
- `range_km`: Predicted remaining range (target variable)

## 🤖 Model Insights

The Random Forest model shows excellent performance with:
- High accuracy (R² = 0.992)
- Low error (MAE = 7.67 km)
- Strong correlation with battery percentage (0.989)
- Realistic range predictions from 2-399 km

## 💡 Range Optimization Tips

The app provides actionable insights:
- **Speed Control**: Reducing highway speeds significantly increases range
- **Accessory Management**: Minimizing AC/heating usage preserves battery
- **Regen Braking**: Enabling regenerative braking recovers energy
- **Temperature Awareness**: Cold weather reduces efficiency
- **Driving Mode**: City driving often provides better range than highway

## 🎓 CV Project Description

**EV Range Predictor — Python, Scikit-learn, Streamlit**
Built an ML model to predict EV remaining range from battery %, speed, temperature and driving conditions; achieved MAE 7.67 km and provided actionable driving tips via an interactive demo.

## 📝 Next Steps

Potential improvements:
- Real-world EV telemetry data integration
- Per-vehicle calibration
- Time-series LSTM models for trip predictions
- OBD-II/CAN bus data integration
- Edge deployment for real-time use
- SHAP explainability for model interpretability

## 📄 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
