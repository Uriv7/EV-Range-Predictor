# generate_ev_data.py
import numpy as np
import pandas as pd

np.random.seed(42)
n = 5000
battery_pct = np.random.uniform(5, 100, n)               # %
speed_kmh = np.clip(np.random.normal(60, 20, n), 0, 180) # km/h
temp_c = np.random.normal(25, 8, n)                      # °C
driving_mode = np.random.choice([0, 1], size=n, p=[0.6, 0.4]) # 0=city,1=highway
elevation_change = np.random.normal(0, 30, n)            # meters per km (avg slope measure)
accessory_load = np.random.uniform(0, 1, n)              # fraction for AC/lights etc
regen = np.random.choice([0,1], size=n, p=[0.7,0.3])     # regen braking on/off

# Nominal full-range at 100% battery (choose realistic value, say 400 km)
capacity_km = 400

# A synthetic but plausible formula + noise
base_range = (battery_pct / 100) * capacity_km
speed_penalty = 0.6 * speed_kmh            # higher speed reduces range
temp_penalty = 0.5 * (np.maximum(0, 20 - temp_c))  # cold reduces efficiency
elev_penalty = 0.08 * elevation_change
accessory_penalty = accessory_load * 15    # accessories drain range
regen_bonus = regen * 10
mode_bonus = (1 - driving_mode) * 8        # city driving recovers some via regen, highway loses

noise = np.random.normal(0, 8, n)

range_km = base_range - speed_penalty - temp_penalty - elev_penalty - accessory_penalty + regen_bonus + mode_bonus + noise
range_km = np.maximum(range_km, 2)         # minimum

df = pd.DataFrame({
    'battery_pct': battery_pct,
    'speed_kmh': speed_kmh,
    'temp_c': temp_c,
    'driving_mode': driving_mode,
    'elevation_change': elevation_change,
    'accessory_load': accessory_load,
    'regen': regen,
    'range_km': range_km
})

df.to_csv('ev_data.csv', index=False)
print("Saved ev_data.csv with", len(df), "rows")
