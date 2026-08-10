import pandas as pd

humpback = pd.read_excel(
    "data/raw/humpback_whale_csv.xlsx"
)

sperm = pd.read_excel(
    "data/raw/sperm_whale_csv.xlsx"
)

print("Humpback shape:", humpback.shape)
print("Sperm shape:", sperm.shape)

print("\nHumpback columns:")
print(humpback.columns.tolist())

print("\nSperm columns:")
print(sperm.columns.tolist())

print("\nFirst 5 Humpback records:")
print(humpback.head())

print("\nFirst 5 Sperm records:")
print(sperm.head())

print("\nMissing values in Humpback:")
print(humpback.isnull().sum())

print("\nMissing values in Sperm:")
print(sperm.isnull().sum())

print("\nHumpback species:")
print(humpback["common"].value_counts())

print("\nSperm species:")
print(sperm["common"].value_counts())

humpback["obs_date"] = pd.to_datetime(
    humpback["obs_date"],
    errors="coerce"
)

sperm["obs_date"] = pd.to_datetime(
    sperm["obs_date"],
    errors="coerce"
)

print("\nHumpback date range:")
print(humpback["obs_date"].min())
print(humpback["obs_date"].max())

print("\nSperm date range:")
print(sperm["obs_date"].min())
print(sperm["obs_date"].max())

print("\nHumpback latitude range:")
print(humpback["latitude"].min(), "to", humpback["latitude"].max())

print("Humpback longitude range:")
print(humpback["longitude"].min(), "to", humpback["longitude"].max())

print("\nSperm latitude range:")
print(sperm["latitude"].min(), "to", sperm["latitude"].max())

print("Sperm longitude range:")
print(sperm["longitude"].min(), "to", sperm["longitude"].max())

print("\n========== SERIES ID ==========")

print("Humpback unique series:")
print(humpback["series_id"].nunique())

print("Humpback total records:")
print(len(humpback))

print("\nSperm unique series:")
print(sperm["series_id"].nunique())

print("Sperm total records:")
print(len(sperm))

print("\nHumpback records per series:")
print(humpback["series_id"].value_counts().head(10))

print("\nSperm records per series:")
print(sperm["series_id"].value_counts().head(10))

