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

print("\n========== DUPLICATE RECORDS ==========")

print("Humpback duplicate rows:")
print(humpback.duplicated().sum())

print("\nSperm duplicate rows:")
print(sperm.duplicated().sum())

print("\n========== DUPLICATE RECORDS ==========")

print("Humpback duplicate rows:")
print(humpback.duplicated().sum())

print("\nSperm duplicate rows:")
print(sperm.duplicated().sum())

print("\n========== ESSENTIAL COLUMN CHECK ==========")

print("Humpback:")
print(
    humpback[
        ["obs_date", "latitude", "longitude", "common"]
    ].isnull().sum()
)

print("\nSperm:")
print(
    sperm[
        ["obs_date", "latitude", "longitude", "common"]
    ].isnull().sum()
)

humpback = humpback.dropna(
    subset=["obs_date", "latitude", "longitude"]
)

sperm = sperm.dropna(
    subset=["obs_date", "latitude", "longitude"]
)

print("\nAfter removing missing essential values:")

print("Humpback shape:", humpback.shape)
print("Sperm shape:", sperm.shape)

print("\n========== INVALID COORDINATES ==========")

humpback_invalid = (
    (humpback["latitude"] < -90) |
    (humpback["latitude"] > 90) |
    (humpback["longitude"] < -180) |
    (humpback["longitude"] > 180)
)

sperm_invalid = (
    (sperm["latitude"] < -90) |
    (sperm["latitude"] > 90) |
    (sperm["longitude"] < -180) |
    (sperm["longitude"] > 180)
)

print("Invalid Humpback coordinates:",
      humpback_invalid.sum())

print("Invalid Sperm coordinates:",
      sperm_invalid.sum())

humpback = humpback[~humpback_invalid]
sperm = sperm[~sperm_invalid]

humpback["species"] = "Humpback Whale"
sperm["species"] = "Sperm Whale"

humpback["source"] = "OBIS-SEAMAP"
sperm["source"] = "OBIS-SEAMAP"

whales = pd.concat(
    [humpback, sperm],
    ignore_index=True
)

print("\n========== COMBINED DATASET ==========")

print("Combined shape:", whales.shape)

print("\nSpecies:")
print(whales["species"].value_counts())

whales["year"] = whales["obs_date"].dt.year

whales["month"] = whales["obs_date"].dt.month

whales["month_name"] = whales["obs_date"].dt.month_name()

def get_season(month):

    if month in [12, 1, 2]:
        return "Winter"

    elif month in [3, 4, 5]:
        return "Spring"

    elif month in [6, 7, 8]:
        return "Summer"

    else:
        return "Autumn"


whales["season"] = whales["month"].apply(get_season)

print("\nSeason distribution:")
print(whales["season"].value_counts())

whales.to_csv(
    "data/processed/whales_clean.csv",
    index=False
)

print("\nCleaned dataset saved successfully.")

print("\n========== FINAL CLEANED DATASET ==========")

print("Shape:")
print(whales.shape)

print("\nColumns:")
print(whales.columns.tolist())

print("\nMissing values:")
print(
    whales[
        [
            "species",
            "obs_date",
            "latitude",
            "longitude",
            "year",
            "month",
            "season"
        ]
    ].isnull().sum()
)

print("\nSpecies:")
print(whales["species"].value_counts())

print("\nYear range:")
print(whales["year"].min(), "to", whales["year"].max())

print("\nSeason distribution:")
print(whales["season"].value_counts())

