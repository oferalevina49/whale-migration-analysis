import pandas as pd
import folium

# Load the cleaned dataset
whales = pd.read_csv("data/processed/whales_clean.csv")

# Create a map for each season
seasons = ["Winter", "Spring", "Summer", "Autumn"]

for season in seasons:

    seasonal_data = whales[whales["season"] == season]

    # Create map
    whale_map = folium.Map(
        location=[
            seasonal_data["latitude"].mean(),
            seasonal_data["longitude"].mean()
        ],
        zoom_start=4,
        tiles=None
    )

    # Add Esri map background
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles © Esri",
        name="Esri World Street Map"
    ).add_to(whale_map)

    # Add species observations
    for species, color in [
        ("Humpback Whale", "blue"),
        ("Sperm Whale", "red")
    ]:

        layer = folium.FeatureGroup(name=species)

        data = seasonal_data[
            seasonal_data["species"] == species
        ]

        for _, row in data.iterrows():

            folium.CircleMarker(
                location=[
                    row["latitude"],
                    row["longitude"]
                ],
                radius=2,
                color=color,
                fill=True,
                fill_opacity=0.5
            ).add_to(layer)

        layer.add_to(whale_map)

    # Add layer control
    folium.LayerControl().add_to(whale_map)

    # Save seasonal map
    filename = f"outputs/maps/{season.lower()}_whale_map.html"

    whale_map.save(filename)

    print(f"{season} map created!")