import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load advertising & sales dataset
df = pd.read_csv("Advertising.csv")

# Drop unnecessary index column if present
if 'Unnamed: 0' in df.columns:
    df.drop('Unnamed: 0', axis=1, inplace=True)

print("Dataset Summary:\n", df.describe())

# Check correlation between ad channels (TV, Radio, Newspaper) and Sales
plt.figure(figsize=(6, 4))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Advertising Spend vs Sales Correlation")
plt.tight_layout()
plt.savefig("sales_correlation.png")
plt.close()

# Features and target
X = df.drop('Sales', axis=1)
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Compare Linear Regression and Random Forest
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

print(f"\nLinear Regression R2: {r2_score(y_test, lr_preds):.4f} | RMSE: {np.sqrt(mean_squared_error(y_test, lr_preds)):.3f}")
print(f"Random Forest R2:     {r2_score(y_test, rf_preds):.4f} | RMSE: {np.sqrt(mean_squared_error(y_test, rf_preds)):.3f}")

# Feature importance for business marketing insights
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nMarketing Channel Impact (Feature Importance):")
print(importances)

importances.plot(kind='bar', color=['#2b5c8f', '#4a90e2', '#8bb8e8'])
plt.title("Impact of Advertising Channels on Sales")
plt.ylabel("Importance Score")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("channel_importance.png")
plt.close()
