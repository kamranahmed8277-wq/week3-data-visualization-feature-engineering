# #  STEP 6 — Seaborn Advanced Visualization
#
# ---
#
# #  Objective
#
# In this step we created:
#
# 1. Pair Plot
# 2. FacetGrid
#
# using advanced Seaborn visualization techniques.
#
# ---
#
# #  Concepts Learned
#
# | Concept | Purpose |
# |---|---|
# | sns.pairplot() | Relationship analysis |
# | sns.FacetGrid() | Multi-panel visualization |
# | diag_kind='kde' | Density estimation |
# | hue | Color grouping |
# | histogram | Distribution analysis |
# | annotation | Add text info |
# | mean line | Statistical reference |
#
# ---
#
# #  Chart 7 — Pair Plot
#
# ## Goal
#
# Visualize relationships among:
# - SalePrice
# - GrLivArea
# - TotalBsmtSF
# - OverallQual
# - YearBuilt
#
# ---
#
# #  Quality Binning
#
# We converted OverallQual into:
#
# | Score | Category |
# |---|---|
# | 1–4 | Low |
# | 5–7 | Medium |
# | 8–10 | High |
#
# ---
#
# #  Hue Coloring
#
# ```python id="m6f98f"
# hue='QualityLevel'





# =========================================================
# HOUSE PRICE PREDICTION PROJECT
# STEP 6 — SEABORN ADVANCED VISUALIZATION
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

plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.facecolor'] = '#f5f5f5'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

sns.set_style("whitegrid")

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(
    r"C:\Users\J J LAPTOP\Desktop\Data Visualization  & Feature Engineering\DataSet\train.csv"
)

# =========================================================
# CHART 7 — PAIRPLOT
# =========================================================

# =========================
# SELECT REQUIRED COLUMNS
# =========================

pairplot_df = df[
    [
        'SalePrice',
        'GrLivArea',
        'TotalBsmtSF',
        'OverallQual',
        'YearBuilt'
    ]
].copy()

# =========================
# CREATE QUALITY CATEGORY
# =========================

# Function for binning OverallQual
def quality_category(value):

    if value >= 1 and value <= 4:
        return "Low"

    elif value >= 5 and value <= 7:
        return "Medium"

    else:
        return "High"

# Apply function
pairplot_df['QualityLevel'] = (
    pairplot_df['OverallQual']
    .apply(quality_category)
)

# =========================
# CREATE PAIRPLOT
# =========================

pair_plot = sns.pairplot(
    pairplot_df,
    hue='QualityLevel',
    diag_kind='kde',
    plot_kws=dict(alpha=0.4)
)

# =========================
# ADD SUPTITLE
# =========================

pair_plot.fig.suptitle(
    "Pair Plot of Important Housing Features",
    fontsize=18,
    fontweight='bold',
    y=1.02
)

# =========================
# SAVE PAIRPLOT
# =========================

pair_plot.savefig(
    "Step6-Chart.png",
    dpi=300,
    bbox_inches='tight'
)

# Show plot
plt.show()

# =========================================================
# CHART 8 — FACETGRID
# =========================================================

# =========================
# FILTER REQUIRED VALUES
# =========================

facet_df = df[
    df['KitchenQual'].notnull()
]

# =========================
# CREATE FACETGRID
# =========================

grid = sns.FacetGrid(
    facet_df,
    col='KitchenQual',
    col_wrap=2,
    height=5
)

# =========================
# MAP HISTOGRAM
# =========================

grid.map(
    sns.histplot,
    'SalePrice',
    bins=20
)

# =========================================================
# ADD MEAN LINE & COUNT
# =========================================================

# Loop through axes
for ax, quality in zip(
    grid.axes.flat,
    facet_df['KitchenQual'].unique()
):

    # Filter data
    subset = facet_df[
        facet_df['KitchenQual'] == quality
    ]

    # Mean value
    mean_price = subset['SalePrice'].mean()

    # Count
    count = len(subset)

    # Mean line
    ax.axvline(
        mean_price,
        color='red',
        linestyle='--',
        linewidth=2
    )

    # Count annotation
    ax.text(
        0.95,
        0.90,
        f'Count: {count}',
        transform=ax.transAxes,
        ha='right',
        fontsize=11,
        fontweight='bold'
    )

# =========================
# TITLES
# =========================

grid.fig.suptitle(
    "SalePrice Distribution by Kitchen Quality",
    fontsize=18,
    fontweight='bold'
)

# Adjust title spacing
grid.fig.subplots_adjust(top=0.88)

# =========================
# SAVE FACETGRID
# =========================

grid.savefig(
    "Step6-Chart.png",
    dpi=300,
    bbox_inches='tight'
)

# Show plot
plt.show()

# =========================================================
# END OF STEP 6
# =========================================================