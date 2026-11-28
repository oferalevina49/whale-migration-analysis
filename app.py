import streamlit as st
import pandas as pd
import streamlit.components.v1 as components
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Whale Biodiversity Dashboard",
    page_icon="🐋",
    layout="wide"
)

# Load dataset
whales = pd.read_csv(
    "data/processed/whales_clean.csv"
)

# Dashboard title
st.title("🐋 Whale Migration & Marine Biodiversity")
st.write(
    "Explore whale observation patterns, "
    "seasonal distribution, and biodiversity."
)

# Overview metrics
st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Observations",
    f"{len(whales):,}"
)

col2.metric(
    "Whale Species",
    whales["species"].nunique()
)

col3.metric(
    "Observation Years",
    whales["year"].nunique()
)

# Species distribution
st.subheader("Observations by Species")

species_counts = whales["species"].value_counts()

st.bar_chart(species_counts)

# Show dataset
st.subheader("Dataset Preview")

# Species filter
st.subheader("Explore Whale Observations")

species_list = whales["species"].unique()

selected_species = st.selectbox(
    "Select Whale Species",
    ["All Species"] + list(species_list)
)

if selected_species != "All Species":
    filtered_data = whales[
        whales["species"] == selected_species
    ]
else:
    filtered_data = whales

# Seasonal observation counts
st.subheader("Seasonal Observation Analysis")

season_counts = pd.crosstab(
    filtered_data["season"],
    filtered_data["species"]
)

st.bar_chart(season_counts)

# Dataset preview
st.subheader("Filtered Dataset")

st.dataframe(
    filtered_data.head(10),
    use_container_width=True
)

# Interactive whale distribution map
st.subheader("Geographic Distribution of Whale Observations")

map_options = {
    "All Seasons": "outputs/maps/whale_distribution_map.html",
    "Winter": "outputs/maps/winter_whale_map.html",
    "Spring": "outputs/maps/spring_whale_map.html",
    "Summer": "outputs/maps/summer_whale_map.html",
    "Autumn": "outputs/maps/autumn_whale_map.html"
}

selected_map = st.selectbox(
    "Select Map",
    list(map_options.keys())
)

map_path = Path(map_options[selected_map])

if map_path.exists():

    map_html = map_path.read_text(encoding="utf-8")

    components.html(
        map_html,
        height=600,
        scrolling=True
    )

else:
    st.warning("Map file not found. Please generate the map first.")

# Machine Learning Results
st.subheader("Machine Learning Results")

ml_results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Logistic Regression",
        "KNN",
        "K-Means"
    ],
    "Purpose": [
        "Predict whale observation latitude",
        "Classify whale species",
        "Classify whale species",
        "Group similar whale observations"
    ]
})

st.dataframe(
    ml_results,
    use_container_width=True
)

# K-Means evaluation
st.subheader("K-Means Clustering Evaluation")

st.metric(
    "Silhouette Score",
    "0.402"
)

st.write(
    "The Silhouette Score indicates moderate separation "
    "between the four clusters."
)