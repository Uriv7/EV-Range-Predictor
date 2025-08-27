# train_ev_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import numpy as np

df = pd.read_csv('ev_data.csv')
X = df[['battery_pct','speed_kmh','temp_c','driving_mode','elevation_change','accessory_load','regen']]
y = df['range_km']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Baseline linear model
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# Random Forest (strong baseline)
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

def metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

print("LinearRegression:", metrics(y_test, y_pred_lr))
print("RandomForest:", metrics(y_test, y_pred_rf))

# save model
joblib.dump(rf, 'ev_range_rf.joblib')
joblib.dump(lr, 'ev_range_lr.joblib')
