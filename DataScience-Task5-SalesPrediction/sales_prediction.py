
# Sales Prediction Using Python
# OIBSIP - Data Science Task 5

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load Dataset

df = pd.read_csv("Advertising.csv")

print("Original Dataset Shape:", df.shape)

# Remove unnecessary index column
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

# 2. Data Cleaning

df.columns = df.columns.str.strip()

# Convert columns to numeric values
for column in df.columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows with missing values
df = df.dropna()

# Remove records containing negative values
df = df[(df >= 0).all(axis=1)]

print("\nCleaned Dataset Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())
print("\nDataset Description:\n", df.describe())

# Check Newspaper outliers using IQR
Q1 = df["Newspaper"].quantile(0.25)
Q3 = df["Newspaper"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[
    (df["Newspaper"] < lower) |
    (df["Newspaper"] > upper)
]

print("\nNewspaper Outliers:\n", outliers)

# Keep valid outliers; do not remove them


# Create folder for plots
os.makedirs("screenshots", exist_ok=True)


# 3. Exploratory Data Analysis

# Pairplot
pair = sns.pairplot(df)
pair.fig.suptitle("Advertising Dataset Pairplot", y=1.02)
pair.savefig("screenshots/pairplot.png")
plt.show()

# Individual Scatter Plots
plt.figure(figsize=(15, 4))

for i, column in enumerate(["TV", "Radio", "Newspaper"], 1):
    plt.subplot(1, 3, i)
    sns.scatterplot(x=df[column], y=df["Sales"])
    plt.title(f"{column} vs Sales")
    plt.xlabel(column)
    plt.ylabel("Sales")

plt.tight_layout()
plt.savefig("screenshots/scatter_plots.png")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8, 5))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig("screenshots/correlation_heatmap.png")
plt.show()

# Boxplots
plt.figure(figsize=(10, 6))

for i, column in enumerate(df.columns, 1):
    plt.subplot(2, 2, i)
    sns.boxplot(y=df[column])
    plt.title(column)

plt.tight_layout()
plt.savefig("screenshots/boxplots.png")
plt.show()


# 4. Feature and Target Separation

X = df.drop("Sales", axis=1)
y = df["Sales"]


# 5. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 6. Linear Regression

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)


# 7. Random Forest Regression

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)


# 8. Model Evaluation

def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    print(f"\n{name} Results")
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    return mae, rmse, r2


lr_results = evaluate_model(
    "Linear Regression", y_test, y_pred_lr
)

rf_results = evaluate_model(
    "Random Forest", y_test, y_pred_rf
)


# 9. Model Comparison

results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [lr_results[0], rf_results[0]],
    "RMSE": [lr_results[1], rf_results[1]],
    "R2 Score": [lr_results[2], rf_results[2]]
})

print("\nModel Comparison:\n")
print(results)

best_model = (
    "Random Forest"
    if rf_results[2] > lr_results[2]
    else "Linear Regression"
)

print("\nBest Performing Model:", best_model)


# 10. Residual Plot - Random Forest

residuals = y_test - y_pred_rf

plt.figure(figsize=(8, 5))
sns.scatterplot(x=y_pred_rf, y=residuals)
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted Sales")
plt.ylabel("Residuals")
plt.title("Residual Plot - Random Forest")
plt.tight_layout()
plt.savefig("screenshots/residual_plot.png")
plt.show()


# 11. Feature Importance

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance", ascending=False
)

print("\nAdvertising Channel Importance:\n")
print(importance)

plt.figure(figsize=(8, 5))
sns.barplot(data=importance, x="Importance", y="Feature")
plt.title("Advertising Channel Importance")
plt.tight_layout()
plt.savefig("screenshots/feature_importance.png")
plt.show()


# 12. Final Prediction Comparison

comparison = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred_rf
})

print("\nActual vs Predicted Sales:\n")
print(comparison.head(10))

print("\nSales Prediction Project Completed!")
