import pandas as pd
import folium
from folium.plugins import HeatMap

# Load the cleaned dataset
whales = pd.read_csv("data/processed/whales_clean.csv")

# Create the map
whale_map = folium.Map(
    location=[
        whales["latitude"].mean(),
        whales["longitude"].mean()
    ],
    zoom_start=4,
    tiles=None
)

folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
    attr="Tiles © Esri",
    name="Esri World Street Map"
).add_to(whale_map)

# Add species layers
for species, color in [
    ("Humpback Whale", "blue"),
    ("Sperm Whale", "red")
]:
    layer = folium.FeatureGroup(name=species)

    data = whales[whales["species"] == species]

    for _, row in data.iterrows():
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=2,
            color=color,
            fill=True,
            fill_opacity=0.5
        ).add_to(layer)

    layer.add_to(whale_map)

# Add observation heatmap
heat_data = whales[["latitude", "longitude"]].dropna().values.tolist()

HeatMap(heat_data, radius=10).add_to(whale_map)

# Add layer control
folium.LayerControl().add_to(whale_map)

# Save the map
whale_map.save("outputs/maps/whale_distribution_map.html")

print("Interactive whale map created!")