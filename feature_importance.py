# feature_importance.py
import joblib
import pandas as pd
import numpy as np

rf = joblib.load('ev_range_rf.joblib')
X = pd.read_csv('ev_data.csv')[['battery_pct','speed_kmh','temp_c','driving_mode','elevation_change','accessory_load','regen']]
imp = rf.feature_importances_
feat = X.columns
for f,i in sorted(zip(feat,imp), key=lambda x: x[1], reverse=True):
    print(f, i)
