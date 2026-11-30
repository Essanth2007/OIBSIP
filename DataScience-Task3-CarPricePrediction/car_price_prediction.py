import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


df = pd.read_csv("car data.csv")

print(df.head())
print(df.shape)
df.info()
print(df.isnull().sum())
print(df.describe())
print(df.nunique())


# Exploratory Data Analysis

sns.histplot(df["Selling_Price"], kde=True)
plt.title("Distribution of Car Selling Prices")
plt.xlabel("Selling Price")
plt.show()

sns.boxplot(x=df["Selling_Price"])
plt.title("Boxplot of Car Selling Prices")
plt.xlabel("Selling Price")
plt.show()

sns.countplot(x="Fuel_Type", data=df)
plt.title("Number of Cars by Fuel Type")
plt.show()

sns.countplot(x="Transmission", data=df)
plt.title("Number of Cars by Transmission Type")
plt.show()

sns.scatterplot(x="Present_Price", y="Selling_Price", data=df)
plt.title("Present Price vs Selling Price")
plt.show()

sns.scatterplot(x="Year", y="Selling_Price", data=df)
plt.title("Manufacturing Year vs Selling Price")
plt.show()

sns.scatterplot(x="Kms_Driven", y="Selling_Price", data=df)
plt.title("Kilometres Driven vs Selling Price")
plt.show()

sns.boxplot(x="Fuel_Type", y="Selling_Price", data=df)
plt.title("Fuel Type vs Selling Price")
plt.show()

sns.boxplot(x="Seller_Type", y="Selling_Price", data=df)
plt.title("Seller Type vs Selling Price")
plt.show()

sns.boxplot(x="Transmission", y="Selling_Price", data=df)
plt.title("Transmission vs Selling Price")
plt.show()

sns.heatmap(df.select_dtypes(include="number").corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()


# Data Preprocessing

X = df.drop(["Selling_Price", "Car_Name"], axis=1)
y = df["Selling_Price"]

X = pd.get_dummies(
    X,
    columns=["Fuel_Type", "Seller_Type", "Transmission"],
    drop_first=True,
    dtype=int
)

print(X.head())

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Linear Regression

lmodel = LinearRegression()

lmodel.fit(x_train, y_train)

lpredictions = lmodel.predict(x_test)

lmae = mean_absolute_error(y_test, lpredictions)
lmse = mean_squared_error(y_test, lpredictions)
lr2 = r2_score(y_test, lpredictions)


# Random Forest Regression

rmodel = RandomForestRegressor(n_estimators=100, random_state=42)

rmodel.fit(x_train, y_train)

rpredictions = rmodel.predict(x_test)

rmae = mean_absolute_error(y_test, rpredictions)
rmse = mean_squared_error(y_test, rpredictions)
rr2 = r2_score(y_test, rpredictions)


# Model Comparison

print("Linear Regression MAE:", lmae)
print("Linear Regression MSE:", lmse)
print("Linear Regression R2 Score:", lr2)

print("Random Forest MAE:", rmae)
print("Random Forest MSE:", rmse)
print("Random Forest R2 Score:", rr2)

results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [lmae, rmae],
    "MSE": [lmse, rmse],
    "R2 Score": [lr2, rr2]
})

print(results)


# Actual vs Predicted Prices

compare = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": rpredictions
})

print(compare)

plt.scatter(y_test, rpredictions, label="Random Forest Predictions")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red",
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Actual vs Predicted Car Prices")
plt.legend()
plt.show()
