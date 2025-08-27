# eda_ev.py
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('ev_data.csv')
print("Dataset shape:", df.shape)
print("\nDataset info:")
print(df.info())
print("\nDataset description:")
print(df.describe())

# correlation with target
print("\nCorrelation with target (range_km):")
print(df.corr()['range_km'].sort_values(ascending=False))

# scatter: battery vs range
plt.figure(figsize=(8,6))
sns.scatterplot(x='battery_pct', y='range_km', data=df, alpha=0.3)
plt.title('Battery % vs Predicted Range')
plt.xlabel('Battery Percentage (%)')
plt.ylabel('Range (km)')
plt.savefig('battery_vs_range.png')
plt.show()

# correlation heatmap
plt.figure(figsize=(10,8))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.show()

# distribution of range
plt.figure(figsize=(8,6))
sns.histplot(df['range_km'], bins=30, kde=True)
plt.title('Distribution of Predicted Range')
plt.xlabel('Range (km)')
plt.ylabel('Frequency')
plt.savefig('range_distribution.png')
plt.show()
