# Whale Migration & Marine Biodiversity

## Project Development

This project was originally undertaken as an academic group project. I independently developed the implementation from scratch, including data preprocessing, exploratory data analysis, statistical inference, machine learning models, geospatial and seasonal analysis, and the interactive Streamlit dashboard.

I continued improving the project independently out of personal interest, extending it beyond the original academic requirements.

## Project Overview
This project analyzes whale observation data to explore the geographical distribution, seasonal patterns, and biodiversity of Humpback and Sperm Whales.

The project uses data analysis, statistical methods, machine learning, and geospatial visualization to study patterns in whale observations.

## Objectives
- Analyze whale observation data.
- Explore geographical distribution using maps.
- Study seasonal and temporal patterns.
- Apply machine learning algorithms.
- Build an interactive dashboard to visualize the results.

## Dataset
The dataset was obtained from OBIS-SEAMAP.

It contains observation records of:
- Humpback Whales
- Sperm Whales

The dataset includes geographical coordinates, observation dates, and species information.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Folium
- Streamlit

## Analysis Performed
- Data inspection and cleaning
- Exploratory Data Analysis (EDA)
- Statistical inference
- Geospatial visualization
- Seasonal analysis
- Seasonal distribution maps

## Machine Learning
The following algorithms were explored:

1. Linear Regression
2. Logistic Regression
3. K-Nearest Neighbors (KNN)
4. K-Means Clustering

A temporal train-test split was also explored for Logistic Regression.

## Interactive Dashboard
The project includes a Streamlit dashboard that displays:
- Dataset summary
- Species-wise observations
- Seasonal analysis
- Dataset preview
- Geographical distribution maps
- Machine learning overview

## How to Run the Project

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder
```bash
cd DS-Cat1-Project
```

### 3. Activate the virtual environment

Windows:
```bash
.venv\Scripts\activate
```

### 4. Install the required libraries
```bash
pip install pandas numpy matplotlib seaborn scikit-learn folium streamlit
```

### 5. Run the dashboard
```bash
streamlit run app.py
```

### Dashboard Preview

![Whale Migration Dashboard](outputs/figures/dashboard_screenshot.png)

## Important Note
The dataset contains observation records. Observation counts and heatmaps represent recorded observations and may be influenced by survey effort.

The visualizations show observation patterns and should not be interpreted as confirmed individual whale migration tracks or actual population density.
