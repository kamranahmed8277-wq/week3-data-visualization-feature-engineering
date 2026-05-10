# #  STEP 5 — Seaborn Statistical Visualization
#
# ---
#
# #  Objective
#
# In this step we created:
#
# 1. Boxplot
# 2. Correlation Heatmap
#
# using Seaborn statistical visualization techniques.
#
# ---
#
# #  Concepts Learned
#
# | Concept | Purpose |
# |---|---|
# | sns.boxplot() | Distribution analysis |
# | sns.heatmap() | Correlation visualization |
# | median() | Central tendency |
# | correlation matrix | Feature relationships |
# | annot=True | Display values |
# | colormap | Visual intensity |
#
# ---
#
# #  Chart 5 — Boxplot
#
# ## Goal
#
# Visualize SalePrice distribution across:
# - Top 8 neighborhoods
# - Sorted by median SalePrice
#
# ---
#
# #  Median Price Calculation
#
# ```python id="1gysxk"
# df.groupby('Neighborhood')['SalePrice'].median()

# =========================================================
# HOUSE PRICE PREDICTION PROJECT
# STEP 5 — SEABORN STATISTICAL VISUALIZATION
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# PROFESSIONAL STYLE SETTINGS
# =========================

plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.facecolor'] = '#f5f5f5'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

# Seaborn theme
sns.set_style("whitegrid")

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(
    r"C:\Users\J J LAPTOP\Desktop\Data Visualization  & Feature Engineering\DataSet\train.csv"
)

# =========================================================
# CHART 5 — BOXPLOT
# SalePrice Distribution Across Top 8 Neighborhoods
# =========================================================

# =========================
# FIND TOP 8 NEIGHBORHOODS
# BASED ON MEDIAN SALE PRICE
# =========================

top_neighborhoods = (
    df.groupby('Neighborhood')['SalePrice']
    .median()
    .sort_values(ascending=False)
    .head(8)
)

# Get neighborhood names
top_neighborhood_names = top_neighborhoods.index

# Filter dataframe
filtered_df = df[
    df['Neighborhood'].isin(top_neighborhood_names)
]

# =========================
# CREATE FIGURE
# =========================

plt.figure(figsize=(16, 8))

# =========================
# CREATE BOXPLOT
# =========================

ax = sns.boxplot(
    data=filtered_df,
    x='Neighborhood',
    y='SalePrice',
    order=top_neighborhood_names,
    palette='husl'
)

# =========================
# ADD MEAN LINE
# =========================

mean_price = filtered_df['SalePrice'].mean()

ax.axhline(
    mean_price,
    color='red',
    linestyle='--',
    linewidth=2,
    label=f'Mean Price = {mean_price:,.0f}'
)

# =========================
# TITLES & LABELS
# =========================

plt.title(
    "SalePrice Distribution Across Top 8 Neighborhoods",
    fontsize=16,
    fontweight='bold'
)

plt.xlabel("Neighborhood")
plt.ylabel("SalePrice")

# Rotate labels
plt.xticks(rotation=45)

# Show legend
plt.legend()

# Tight layout
plt.tight_layout()

# =========================
# SAVE CHART 5
# =========================

plt.savefig(
    "Step5-Chart.png",
    dpi=300,
    bbox_inches='tight'
)

# Show chart
plt.show()

# =========================================================
# CHART 6 — HEATMAP
# Correlation Matrix of Top 15 Numerical Features
# =========================================================

# =========================
# SELECT NUMERICAL COLUMNS
# =========================

numerical_df = df.select_dtypes(
    include=['int64', 'float64']
)

# =========================
# TOP 15 FEATURES
# BASED ON CORRELATION
# =========================

top_features = (
    numerical_df.corr()['SalePrice']
    .abs()
    .sort_values(ascending=False)
    .head(15)
    .index
)

# =========================
# CREATE CORRELATION MATRIX
# =========================

corr_matrix = numerical_df[
    top_features
].corr()

# =========================
# CREATE FIGURE
# =========================

plt.figure(figsize=(14, 12))

# =========================
# CREATE HEATMAP
# =========================

sns.heatmap(
    corr_matrix,
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5
)

# =========================
# TITLE
# =========================

plt.title(
    "Correlation Heatmap — Top 15 Features",
    fontsize=16,
    fontweight='bold'
)

# Tight layout
plt.tight_layout()

# =========================
# SAVE CHART 6
# =========================

plt.savefig(
    "Step5-Chart.png",
    dpi=300,
    bbox_inches='tight'
)

# Show chart
plt.show()

# =========================================================
# END OF STEP 5
# =========================================================