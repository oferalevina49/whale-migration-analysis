import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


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
    "latitude",
    "longitude",
    "month",
    "year"
]
target = "species"

data = whales[features + [target]].dropna()


X = data[features]

y = data[target]


print("\n========== FEATURES AND TARGET ==========")

print("Features:")
print(features)

print("\nTarget:")
print(target)

print("\nData used for ML:")
print(data.shape)

print("\nSpecies distribution:")
print(y.value_counts())


# ============================================
# ENCODE TARGET
# ============================================

y = y.map({
    "Humpback Whale": 0,
    "Sperm Whale": 1
})


print("\n========== TARGET ENCODING ==========")

print("Humpback Whale = 0")
print("Sperm Whale = 1")

# ============================================
# TEMPORAL TRAIN-TEST SPLIT
# ============================================

# Sort the unique years
unique_years = sorted(data["year"].unique())

# Use the first 80% of years for training
split_index = int(len(unique_years) * 0.80)

cutoff_year = unique_years[split_index - 1]

# Training: observations up to the cutoff year
train_mask = data["year"] <= cutoff_year

# Testing: observations after the cutoff year
test_mask = data["year"] > cutoff_year

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\n========== TEMPORAL TRAIN TEST SPLIT ==========")

print("Training years:", X_train["year"].min(), "to", X_train["year"].max())

print("Testing years:", X_test["year"].min(), "to", X_test["year"].max())

print("Training samples:", len(X_train))

print("Testing samples:", len(X_test))

print("\nTraining species distribution:")
print(y_train.value_counts())

print("\nTesting species distribution:")
print(y_test.value_counts())


# ============================================
# FEATURE SCALING
# ============================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nFeatures have been standardized.")




# ============================================
# FEATURE SCALING
# ============================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_test_scaled = scaler.transform(
    X_test
)


print("\n========== FEATURE SCALING ==========")

print("Features have been standardized.")


# ============================================
# CREATE LOGISTIC REGRESSION MODEL
# ============================================

model = LogisticRegression(
    max_iter=1000
)


# Train model
model.fit(
    X_train_scaled,
    y_train
)


print("\n========== MODEL TRAINED ==========")

print("Logistic Regression model trained successfully.")


# ============================================
# MAKE PREDICTIONS
# ============================================

y_pred = model.predict(
    X_test_scaled
)


print("\n========== PREDICTIONS ==========")

print("First 20 actual values:")
print(y_test.values[:20])

print("\nFirst 20 predicted values:")
print(y_pred[:20])


# ============================================
# MODEL EVALUATION
# ============================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)


print("\n========== MODEL EVALUATION ==========")

print("Accuracy:")
print(accuracy)

print("\nPrecision:")
print(precision)

print("\nRecall:")
print(recall)

print("\nF1-score:")
print(f1)


# ============================================
# CONFUSION MATRIX
# ============================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\n========== CONFUSION MATRIX ==========")

print(cm)


# ============================================
# CONFUSION MATRIX PLOT
# ============================================

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Humpback Whale",
        "Sperm Whale"
    ]
)

display.plot()

plt.title(
    "Confusion Matrix - Logistic Regression"
)

plt.tight_layout()

plt.show()


# ============================================
# FINAL SUMMARY
# ============================================

print("\n============================================")
print("LOGISTIC REGRESSION COMPLETED")
print("============================================")

print("Target:", target)

print("Features:", features)

print("Accuracy:", accuracy)

print("Precision:", precision)

print("Recall:", recall)

print("F1-score:", f1)