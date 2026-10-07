import pandas as pd
import matplotlib.pyplot as plt

whales = pd.read_csv(
    "data/processed/whales_clean.csv"
)

print("Dataset shape:")
print(whales.shape)

print("\nColumns:")
print(whales.columns.tolist())

print("\nFirst 5 records:")
print(whales.head())

print("\n========== SPECIES DISTRIBUTION ==========")

species_counts = whales["species"].value_counts()

print(species_counts)

print("\nSpecies percentage:")
species_percentage = (
    whales["species"]
    .value_counts(normalize=True)
    * 100
)

print(species_percentage)

print("\n========== MONTHLY ANALYSIS ==========")

monthly_counts = (
    whales
    .groupby(["month", "month_name"])
    .size()
    .reset_index(name="observations")
    .sort_values("month")
)

print(monthly_counts)

print("\nMonths with highest observations:")

print(
    monthly_counts
    .sort_values("observations", ascending=False)
    .head()
)

print("\n========== MONTHLY ANALYSIS BY SPECIES ==========")

monthly_species = (
    whales
    .groupby(["month", "month_name", "species"])
    .size()
    .reset_index(name="observations")
    .sort_values(["month", "species"])
)

print(monthly_species)

print("\n========== SEASONAL ANALYSIS ==========")

season_order = [
    "Winter",
    "Spring",
    "Summer",
    "Autumn"
]

seasonal_counts = (
    whales
    .groupby("season")
    .size()
    .reindex(season_order)
)

print(seasonal_counts)

print("\nSeasonal observations by species:")

seasonal_species = (
    whales
    .groupby(["season", "species"])
    .size()
    .reset_index(name="observations")
)

print(seasonal_species)

print("\n========== YEARLY ANALYSIS ==========")

yearly_counts = (
    whales
    .groupby("year")
    .size()
    .reset_index(name="observations")
)

print(yearly_counts)

print("\nYearly observations by species:")

yearly_species = (
    whales
    .groupby(["year", "species"])
    .size()
    .reset_index(name="observations")
)

print(yearly_species)

print("\n========== GEOGRAPHIC ANALYSIS ==========")

print("Latitude statistics:")
print(whales["latitude"].describe())

print("\nLongitude statistics:")
print(whales["longitude"].describe())

print("\nGeographic summary by species:")

geographic_summary = (
    whales
    .groupby("species")[["latitude", "longitude"]]
    .agg(["mean", "min", "max"])
)

print(geographic_summary)

plt.figure(figsize=(8, 5))

species_counts.plot(kind="bar")

plt.xlabel("Whale Species")
plt.ylabel("Number of Observations")
plt.title("Whale Observations by Species")
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))

plt.bar(
    monthly_counts["month_name"],
    monthly_counts["observations"]
)

plt.xlabel("Month")
plt.ylabel("Number of Observations")
plt.title("Monthly Whale Observations")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))

plt.bar(
    seasonal_counts.index,
    seasonal_counts.values
)

plt.xlabel("Season")
plt.ylabel("Number of Observations")
plt.title("Seasonal Whale Observations")

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))

plt.plot(
    yearly_counts["year"],
    yearly_counts["observations"],
    marker="o"
)

plt.xlabel("Year")
plt.ylabel("Number of Observations")
plt.title("Yearly Whale Observations")

plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

for species in whales["species"].unique():

    data = whales[whales["species"] == species]

    plt.scatter(
        data["longitude"],
        data["latitude"],
        label=species,
        alpha=0.5
    )

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Geographical Distribution of Whale Observations")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))

for species in whales["species"].unique():

    data = whales[whales["species"] == species]

    plt.scatter(
        data["longitude"],
        data["latitude"],
        label=species,
        alpha=0.5
    )

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Geographical Distribution of Whale Observations")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

print("\n========== MONTHLY OBSERVATIONS BY SPECIES ==========")

monthly_species = (
    whales
    .groupby(["month", "month_name", "species"])
    .size()
    .reset_index(name="observations")
    .sort_values(["month", "species"])
)

print(monthly_species)

plt.figure(figsize=(10, 6))

for species in whales["species"].unique():

    data = monthly_species[
        monthly_species["species"] == species
    ]

    plt.plot(
        data["month_name"],
        data["observations"],
        marker="o",
        label=species
    )

plt.xlabel("Month")
plt.ylabel("Number of Observations")
plt.title("Monthly Whale Observations by Species")
plt.legend()
plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()
plt.show()

print("\n========== SEASONAL OBSERVATIONS BY SPECIES ==========")

season_order = [
    "Winter",
    "Spring",
    "Summer",
    "Autumn"
]

seasonal_species = (
    whales
    .groupby(["season", "species"])
    .size()
    .reset_index(name="observations")
)

print(seasonal_species)

plt.figure(figsize=(9, 6))

for species in whales["species"].unique():

    data = seasonal_species[
        seasonal_species["species"] == species
    ]

    data = (
        data.set_index("season")
        .reindex(season_order)
    )

    plt.plot(
        data.index,
        data["observations"],
        marker="o",
        label=species
    )

plt.xlabel("Season")
plt.ylabel("Number of Observations")
plt.title("Seasonal Whale Observations by Species")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

print("\n========== PEAK SEASON BY SPECIES ==========")

for species in whales["species"].unique():

    data = seasonal_species[
        seasonal_species["species"] == species
    ]

    peak = data.loc[
        data["observations"].idxmax()
    ]

    print(
        species,
        "->",
        peak["season"],
        "with",
        peak["observations"],
        "observations"
    )

print("\n========== GEOGRAPHIC RANGE BY SPECIES ==========")

geographic_summary = (
    whales
    .groupby("species")
    [["latitude", "longitude"]]
    .agg(["min", "max", "mean"])
)

print(geographic_summary)

plt.figure(figsize=(12, 7))

for species in whales["species"].unique():

    data = whales[
        whales["species"] == species
    ]

    plt.scatter(
        data["longitude"],
        data["latitude"],
        label=species,
        alpha=0.5
    )

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Geographical Distribution of Whale Observations")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

print("\n GEOGRAPHIC RANGE BY SEASON ")
season_geography = (
    whales
    .groupby(["season", "species"])
    [["latitude", "longitude"]]
    .agg(["min", "max", "mean"])
)

print(season_geography)

print("\n========== DESCRIPTIVE STATISTICS ==========")

print("\nLatitude statistics:")
print(whales["latitude"].describe())

print("\nLongitude statistics:")
print(whales["longitude"].describe())

print("\nObservation count statistics:")
print(whales.groupby("species").size())


# ============================================================
# STATISTICAL MEASURES
# ============================================================

print("\n========== STATISTICAL MEASURES ==========")

print("\nLatitude:")
print("Mean:", whales["latitude"].mean())
print("Median:", whales["latitude"].median())
print("Mode:", whales["latitude"].mode().tolist())
print("Variance:", whales["latitude"].var())
print("Standard deviation:", whales["latitude"].std())

print("\nLongitude:")
print("Mean:", whales["longitude"].mean())
print("Median:", whales["longitude"].median())
print("Mode:", whales["longitude"].mode().tolist())
print("Variance:", whales["longitude"].var())
print("Standard deviation:", whales["longitude"].std())


# ============================================================
# STATISTICS BY SPECIES
# ============================================================

print("\n========== STATISTICS BY SPECIES ==========")

species_statistics = (
    whales
    .groupby("species")[["latitude", "longitude"]]
    .agg([
        "mean",
        "median",
        "min",
        "max",
        "std"
    ])
)

print(species_statistics)


# ============================================================
# SKEWNESS
# ============================================================

print("\n========== SKEWNESS ==========")

print(
    "Latitude skewness:",
    whales["latitude"].skew()
)

print(
    "Longitude skewness:",
    whales["longitude"].skew()
)


# ============================================================
# SEASONAL PERCENTAGE BY SPECIES
# ============================================================

print("\n========== SEASONAL PERCENTAGE BY SPECIES ==========")

season_species_percentage = (
    pd.crosstab(
        whales["species"],
        whales["season"],
        normalize="index"
    ) * 100
)

season_species_percentage = season_species_percentage[
    ["Winter", "Spring", "Summer", "Autumn"]
]

print(season_species_percentage)


# ============================================================
# SAVE SEASONAL PERCENTAGE TABLE
# ============================================================

season_species_percentage.to_csv(
    "data/processed/seasonal_species_percentage.csv"
)

print("\nSeasonal percentage table saved.")


# ============================================================
# LATITUDE HISTOGRAM
# ============================================================

plt.figure(figsize=(8, 5))

plt.hist(
    whales["latitude"],
    bins=30
)

plt.xlabel("Latitude")
plt.ylabel("Frequency")
plt.title("Distribution of Whale Observation Latitudes")

plt.tight_layout()
plt.show()


# ============================================================
# LONGITUDE HISTOGRAM
# ============================================================

plt.figure(figsize=(8, 5))

plt.hist(
    whales["longitude"],
    bins=30
)

plt.xlabel("Longitude")
plt.ylabel("Frequency")
plt.title("Distribution of Whale Observation Longitudes")

plt.tight_layout()
plt.show()


# ============================================================
# SEASONAL PERCENTAGE VISUALIZATION
# ============================================================

season_species_percentage.plot(
    kind="bar",
    figsize=(9, 6)
)

plt.xlabel("Whale Species")
plt.ylabel("Percentage of Observations")
plt.title("Seasonal Distribution of Whale Observations by Species")
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n============================================")
print("DESCRIPTIVE STATISTICAL ANALYSIS COMPLETED")
print("============================================")

print("\nProcessed dataset shape:")
print(whales.shape)

print("\nSpecies:")
print(whales["species"].value_counts())

print("\nEDA statistical analysis completed successfully.")