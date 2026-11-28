import pandas as pd

# Enter the evaluation results from your models
results = {
    "Model": [
        "Linear Regression",
        "Logistic Regression (Random Split)",
        "Logistic Regression (Temporal Split)",
        "KNN"
    ],
    "Metric": [
        "R2 Score",
        "Accuracy",
        "Accuracy",
        "Accuracy"
    ],
    "Score": [
        0.4050754611681362,  # Replace with your Linear Regression R2 score
        0.8982204183577895,  # Replace with your original Logistic Regression accuracy
        0.7227217383160064,  # Replace with your temporal Logistic Regression accuracy
        0.9847018420231033  # Replace with your KNN accuracy
    ]
}

df = pd.DataFrame(results)

print("========== MODEL COMPARISON ==========")
print(df)

# Save the comparison table
df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nModel comparison saved!")