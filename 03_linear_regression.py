import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import numpy as np


# ============================================
# LOAD DATA
# ============================================

whales = pd.read_csv(
    "data/processed/whales_clean.csv"
)

print("========== DATA LOADED ==========")

print("Dataset shape:")
print(whales.shape)


# ============================================
# SELECT FEATURES AND TARGET
# ============================================

features = [
    "longitude",
    "month",
    "year"
]

target = "latitude"


# Remove missing values
data = whales[
    features + [target]
].dropna()


X = data[features]

y = data[target]


print("\n========== FEATURES AND TARGET ==========")

print("Features:")
print(features)

print("Target:")
print(target)

print("\nData used for ML:")
print(data.shape)


# ============================================
# TRAIN-TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


print("\n========== TRAIN TEST SPLIT ==========")

print("Training samples:", len(X_train))

print("Testing samples:", len(X_test))


# ============================================
# CREATE LINEAR REGRESSION MODEL
# ============================================

model = LinearRegression()


# Train the model
model.fit(
    X_train,
    y_train
)


print("\n========== MODEL TRAINED ==========")

print("Intercept:")
print(model.intercept_)

print("\nCoefficients:")

for feature, coefficient in zip(
    features,
    model.coef_
):
    print(
        feature,
        ":",
        coefficient
    )


# ============================================
# MAKE PREDICTIONS
# ============================================

y_pred = model.predict(
    X_test
)


print("\n========== PREDICTIONS ==========")

print("First 10 actual values:")
print(y_test.head(10).values)

print("\nFirst 10 predicted values:")
print(y_pred[:10])


# ============================================
# MODEL EVALUATION
# ============================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

mse = mean_squared_error(
    y_test,
    y_pred
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test,
    y_pred
)


print("\n========== MODEL EVALUATION ==========")

print("Mean Absolute Error (MAE):")
print(mae)

print("\nMean Squared Error (MSE):")
print(mse)

print("\nRoot Mean Squared Error (RMSE):")
print(rmse)

print("\nR-squared (R²):")
print(r2)


# ============================================
# ACTUAL VS PREDICTED PLOT
# ============================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred
)

plt.xlabel("Actual Latitude")

plt.ylabel("Predicted Latitude")

plt.title(
    "Actual vs Predicted Latitude - Linear Regression"
)

plt.tight_layout()

plt.show()


# ============================================
# REGRESSION LINE COMPARISON
# ============================================

plt.figure(figsize=(8, 6))

plt.plot(
    y_test.values,
    label="Actual"
)

plt.plot(
    y_pred,
    label="Predicted"
)

plt.xlabel("Test Sample")

plt.ylabel("Latitude")

plt.title(
    "Actual vs Predicted Latitude"
)

plt.legend()

plt.tight_layout()

plt.show()


# ============================================
# FINAL SUMMARY
# ============================================

print("\n============================================")
print("LINEAR REGRESSION COMPLETED")
print("============================================")

print("Target:", target)

print("Features:", features)

print("MAE:", mae)

print("MSE:", mse)

print("RMSE:", rmse)

print("R²:", r2)