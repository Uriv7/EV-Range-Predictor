# simple_eda.py
import pandas as pd
import numpy as np

df = pd.read_csv('ev_data.csv')
print("Dataset shape:", df.shape)
print("\nDataset info:")
print(df.info())
print("\nDataset description:")
print(df.describe())

# correlation with target
print("\nCorrelation with target (range_km):")
correlation_with_target = df.corr()['range_km'].sort_values(ascending=False)
print(correlation_with_target)

# Basic statistics for each feature
print("\n=== Feature Analysis ===")
for column in df.columns:
    if column != 'range_km':
        print(f"\n{column}:")
        print(f"  Mean: {df[column].mean():.2f}")
        print(f"  Std: {df[column].std():.2f}")
        print(f"  Min: {df[column].min():.2f}")
        print(f"  Max: {df[column].max():.2f}")
        print(f"  Correlation with range_km: {df[column].corr(df['range_km']):.4f}")

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Target variable analysis
print(f"\nTarget variable (range_km) analysis:")
print(f"Mean range: {df['range_km'].mean():.2f} km")
print(f"Std range: {df['range_km'].std():.2f} km")
print(f"Min range: {df['range_km'].min():.2f} km")
print(f"Max range: {df['range_km'].max():.2f} km")
