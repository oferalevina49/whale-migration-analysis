import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score    

# Load dataset
whales = pd.read_csv("data/processed/whales_clean.csv")

print("========== DATA LOADED ==========")
print("Dataset shape:")
print(whales.shape)

# Select features
features = [
    "latitude",
    "longitude",
    "month",
    "year"
]

data = whales[features].dropna()

X = data[features]

print("\n========== FEATURES ==========")
print("Features:")
print(features)

print("\nData used for clustering:")
print(data.shape)

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n========== FEATURE SCALING ==========")
print("Features have been standardized.")

# Elbow Method
inertia = []
k_values = range(1, 11)

for k in k_values:
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    
    model.fit(X_scaled)
    inertia.append(model.inertia_)

print("\n========== ELBOW METHOD ==========")

for k, value in zip(k_values, inertia):
    print("K =", k, "Inertia =", value)

# Plot Elbow Method
plt.figure(figsize=(8, 5))

plt.plot(k_values, inertia, marker="o")

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for K-Means Clustering")

plt.xticks(k_values)
plt.grid(True)
plt.tight_layout()
plt.show()

# Choose number of clusters
k = 4

print("\n========== K-MEANS MODEL ==========")
print("Selected number of clusters:", k)

model = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

clusters = model.fit_predict(X_scaled)

# silhouette score

score = silhouette_score(
    X_scaled,
    clusters
)

print("Silhouette Score:", score)

# Add cluster labels
data = data.copy()
data["cluster"] = clusters

print("\n========== CLUSTERING COMPLETED ==========")

print("Cluster counts:")
print(data["cluster"].value_counts().sort_index())

# Cluster centers
print("\n========== CLUSTER CENTERS ==========")

centers_scaled = model.cluster_centers_

centers_original = scaler.inverse_transform(centers_scaled)

cluster_centers = pd.DataFrame(
    centers_original,
    columns=features
)

cluster_centers.index.name = "Cluster"

print(cluster_centers)

# Geographic cluster visualization
plt.figure(figsize=(8, 6))

plt.scatter(
    data["longitude"],
    data["latitude"],
    c=data["cluster"],
    s=10
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("K-Means Clusters of Whale Observations")

plt.tight_layout()
plt.show()

print("\n============================================")
print("K-MEANS CLUSTERING COMPLETED")
print("============================================")

print("Features:", features)
print("Number of clusters:", k)