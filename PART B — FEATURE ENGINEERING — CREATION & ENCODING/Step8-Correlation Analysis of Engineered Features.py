# #  PART B — FEATURE ENGINEERING
#
# # STEP 8 — Correlation Analysis of Engineered Features
#
# ---
#
# # Objective
#
# In this step we analyzed:
# - Correlation between features and SalePrice
# - Importance of engineered features
# - Positive and negative relationships
#
# ---
#
# #  Concepts Learned
#
# | Concept | Purpose |
# |---|---|
# | Correlation analysis | Relationship measurement |
# | Feature importance | Identify useful predictors |
# | Absolute correlation | Measure strength |
# | Horizontal bar chart | Visual comparison |
# | Color encoding | Positive vs negative |
#
# ---
#
# #  Correlation Formula
#
# ```python id="9jpjbc"
# df.corr()['SalePrice']

# =========================================================
# HOUSE PRICE PREDICTION PROJECT
# PART B — FEATURE ENGINEERING
# STEP 8 — CORRELATION ANALYSIS
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# PROFESSIONAL STYLE
# =========================

plt.rcParams['figure.figsize'] = (14, 10)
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
# STEP 7 — ENGINEERED FEATURES
# =========================================================

# Total property area
df['TotalSF'] = (
    df['TotalBsmtSF']
    + df['1stFlrSF']
    + df['2ndFlrSF']
)

# Weighted bathroom count
df['TotalBaths'] = (
    df['FullBath']
    + (0.5 * df['HalfBath'])
    + df['BsmtFullBath']
    + (0.5 * df['BsmtHalfBath'])
)

# House age at sale
df['HouseAge'] = (
    df['YrSold']
    - df['YearBuilt']
)

# Years since remodel
df['RemodelAge'] = (
    df['YrSold']
    - df['YearRemodAdd']
)

# Remodel flag
df['HasRemodeled'] = (
    (df['YearBuilt'] != df['YearRemodAdd'])
    .astype(int)
)

# Quality-condition interaction
df['QualCond'] = (
    df['OverallQual']
    * df['OverallCond']
)

# Price density metric
df['PricePerSF'] = np.where(
    df['TotalBsmtSF'] > 0,
    df['SalePrice'] / df['TotalSF'],
    0
)

# Binary new-house indicator
df['IsNewHouse'] = (
    (df['YearBuilt'] >= (df['YrSold'] - 5))
    .astype(int)
)

# =========================================================
# CORRELATION ANALYSIS
# =========================================================

# Select numerical columns only
numerical_df = df.select_dtypes(
    include=['int64', 'float64']
)

# Correlation with SalePrice
saleprice_corr = (
    numerical_df.corr()['SalePrice']
    .sort_values(ascending=False)
)

# =========================================================
# TOP 20 CORRELATIONS
# =========================================================

print("\n================ TOP 20 CORRELATIONS ================\n")

print(saleprice_corr.head(20))

# =========================================================
# BOTTOM 10 CORRELATIONS
# =========================================================

print("\n================ BOTTOM 10 CORRELATIONS ================\n")

print(saleprice_corr.tail(10))

# =========================================================
# TOP 20 FEATURES BY ABSOLUTE CORRELATION
# =========================================================

top20_abs_corr = (
    saleprice_corr.abs()
    .sort_values(ascending=False)
    .head(20)
)

# Get actual signed correlations
top20_features = saleprice_corr[
    top20_abs_corr.index
]

# =========================================================
# COLORS
# =========================================================

colors = [
    'green' if value > 0 else 'red'
    for value in top20_features.values
]

# =========================================================
# CREATE HORIZONTAL BAR CHART
# =========================================================

plt.figure(figsize=(14, 10))

bars = plt.barh(
    top20_features.index,
    top20_features.values,
    color=colors
)

# =========================================================
# TITLES & LABELS
# =========================================================

plt.title(
    "Top 20 Features by Correlation with SalePrice",
    fontsize=18,
    fontweight='bold'
)

plt.xlabel("Correlation with SalePrice")
plt.ylabel("Features")

# Invert axis so highest correlation appears on top
plt.gca().invert_yaxis()

# =========================================================
# VALUE LABELS
# =========================================================

for bar in bars:

    width = bar.get_width()

    plt.text(
        width,
        bar.get_y() + bar.get_height() / 2,
        f'{width:.2f}',
        va='center',
        fontsize=10
    )

# Tight layout
plt.tight_layout()

# =========================================================
# SAVE FIGURE
# =========================================================

plt.savefig(
    "Step8-Chart.png",
    dpi=300,
    bbox_inches='tight'
)

# Show plot
plt.show()

# =========================================================
# END OF STEP 8
# =========================================================