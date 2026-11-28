import pandas as pd
import matplotlib.pyplot as plt

# Load the cleaned dataset
whales = pd.read_csv("data/processed/whales_clean.csv")

# Count observations for each species in each season
season_counts = pd.crosstab(
    whales["season"],
    whales["species"]
)

print("Observation counts by season:")
print(season_counts)

# Plot the seasonal observation counts
season_counts.plot(kind="bar")

plt.title("Whale Observations by Season")
plt.xlabel("Season")
plt.ylabel("Number of Observations")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("outputs/figures/seasonal_observations.png")
plt.show()

# Calculate average latitude by species and season
season_latitude = whales.groupby(
    ["season", "species"]
)["latitude"].mean().unstack()

print("\nAverage latitude by season:")
print(season_latitude)

# Plot average latitude
season_latitude.plot(kind="line", marker="o")

plt.title("Average Whale Observation Latitude by Season")
plt.xlabel("Season")
plt.ylabel("Average Latitude")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("outputs/figures/seasonal_average_latitude.png")
plt.show()

# Calculate average longitude by species and season
season_longitude = whales.groupby(
    ["season", "species"]
)["longitude"].mean().unstack()

print("\nAverage longitude by season:")
print(season_longitude)

# Plot average longitude
season_longitude.plot(kind="line", marker="o")

plt.title("Average Whale Observation Longitude by Season")
plt.xlabel("Season")
plt.ylabel("Average Longitude")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("outputs/figures/seasonal_average_longitude.png")
plt.show()