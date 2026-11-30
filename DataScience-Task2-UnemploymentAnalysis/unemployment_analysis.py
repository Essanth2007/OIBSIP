
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load and clean dataset

df = pd.read_csv("Unemployment in India.csv")
df.columns = df.columns.str.strip()
df = df.dropna()

df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)
df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")

print("Dataset Shape:", df.shape)
print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())


# 2. Exploratory Data Analysis

plt.figure(figsize=(9, 5))
sns.histplot(df["Estimated Unemployment Rate (%)"], bins=30, kde=True)
plt.title("Distribution of Unemployment Rate")
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Area", y="Estimated Unemployment Rate (%)")
plt.title("Rural vs Urban Unemployment")
plt.show()

region_data = df.groupby("Region")["Estimated Unemployment Rate (%)"].mean().sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=region_data.values, y=region_data.index)
plt.title("Average Unemployment Rate by Region")
plt.show()

monthly_data = df.groupby("Date")["Estimated Unemployment Rate (%)"].mean()

plt.figure(figsize=(10, 5))
plt.plot(monthly_data.index, monthly_data.values, marker="o")
plt.title("Monthly Unemployment Rate")
plt.xticks(rotation=45)
plt.grid()
plt.show()

# COVID comparison

df["Period"] = df["Date"].apply(
    lambda date: "Pre-COVID" if date < pd.Timestamp("2020-03-01") else "COVID Period"
)

covid_comparison = df.groupby("Period")["Estimated Unemployment Rate (%)"].mean()
print("\nCOVID Comparison:")
print(covid_comparison)

# Top 10 regions

top_regions = region_data.head(10)

plt.figure(figsize=(9, 5))
sns.barplot(x=top_regions.values, y=top_regions.index)
plt.title("Top 10 Regions by Unemployment Rate")
plt.show()

# Correlation

plt.figure(figsize=(9, 5))
sns.heatmap(df.select_dtypes(include="number").corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

# Rural vs Urban by region

area_data = df.groupby(["Region", "Area"])["Estimated Unemployment Rate (%)"].mean().reset_index()

plt.figure(figsize=(12, 6))
sns.barplot(data=area_data, x="Region", y="Estimated Unemployment Rate (%)", hue="Area")
plt.title("Rural vs Urban Unemployment by Region")
plt.xticks(rotation=90)
plt.show()

# Labour participation trend

participation = df.groupby("Date")["Estimated Labour Participation Rate (%)"].mean()

plt.figure(figsize=(10, 5))
plt.plot(participation.index, participation.values, marker="o")
plt.title("Monthly Labour Participation Rate")
plt.xticks(rotation=45)
plt.grid()
plt.show()

# Rural vs Urban monthly trends

plt.figure(figsize=(10, 5))
sns.lineplot(data=df, x="Date", y="Estimated Unemployment Rate (%)", hue="Area", marker="o")
plt.title("Monthly Rural vs Urban Unemployment")
plt.xticks(rotation=45)
plt.show()


# 3. Data Preprocessing for Machine Learning

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month

X = df.drop(
    ["Estimated Unemployment Rate (%)", "Date", "Frequency", "Period"],
    axis=1
)

y = df["Estimated Unemployment Rate (%)"]

X = pd.get_dummies(X, columns=["Region", "Area"], drop_first=True, dtype=int)

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 4. Linear Regression

lmodel = LinearRegression()
lmodel.fit(x_train, y_train)

lpredictions = lmodel.predict(x_test)


# 5. Random Forest Regression

rmodel = RandomForestRegressor(n_estimators=100, random_state=42)
rmodel.fit(x_train, y_train)

rpredictions = rmodel.predict(x_test)


# 6. Model Evaluation

results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [
        mean_absolute_error(y_test, lpredictions),
        mean_absolute_error(y_test, rpredictions)
    ],
    "MSE": [
        mean_squared_error(y_test, lpredictions),
        mean_squared_error(y_test, rpredictions)
    ],
    "R2 Score": [
        r2_score(y_test, lpredictions),
        r2_score(y_test, rpredictions)
    ]
})

print("\nModel Comparison:")
print(results)


# 7. Actual vs Predicted

plt.figure(figsize=(8, 5))
plt.scatter(y_test, rpredictions, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red")
plt.xlabel("Actual Unemployment Rate")
plt.ylabel("Predicted Unemployment Rate")
plt.title("Actual vs Predicted - Random Forest")
plt.show()


# 8. Feature Importance

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rmodel.feature_importances_
}).sort_values("Importance", ascending=False)

print("\nFeature Importance:")
print(importance)

plt.figure(figsize=(10, 6))
sns.barplot(data=importance, x="Importance", y="Feature")
plt.title("Random Forest Feature Importance")
plt.show()


# 9. Final Summary

print("\nProject Summary")
print("Average Unemployment Rate:", df["Estimated Unemployment Rate (%)"].mean())
print("Random Forest R2 Score:", r2_score(y_test, rpredictions))
print("\nProject Completed Successfully!")
