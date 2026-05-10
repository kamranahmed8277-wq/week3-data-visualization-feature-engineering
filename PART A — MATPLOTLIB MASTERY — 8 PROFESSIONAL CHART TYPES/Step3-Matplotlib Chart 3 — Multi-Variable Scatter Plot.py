# #  STEP 3 — Multi-Variable Scatter Plot
#
# ---
#
# #  Objective
#
# In this step we created a professional scatter plot that visualizes multiple variables simultaneously.
#
# ---
#
# #  Variables Used
#
# | Variable | Role in Chart |
# |---|---|
# | GrLivArea | X-axis |
# | SalePrice | Y-axis |
# | OverallQual | Point Color |
# | GarageCars | Point Size |
#
# ---
#
# #  Why This Chart Is Powerful
#
# This single visualization encodes 4 variables simultaneously:
#
# 1. Position on X-axis → Living Area
# 2. Position on Y-axis → SalePrice
# 3. Color → Overall Quality
# 4. Point Size → Garage Capacity
#
# This allows analysts to identify:
# - Trends
# - Relationships
# - Clusters
# - Outliers
# - Feature importance
#
# ---
#
# # 📊 Scatter Plot
#
# ```python
# ax.scatter()


# =========================================================
# HOUSE PRICE PREDICTION PROJECT
# STEP 3 — MULTI-VARIABLE SCATTER PLOT
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import pearsonr

import os

# =========================
# PROFESSIONAL STYLE SETTINGS
# =========================

plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['axes.facecolor'] = '#f8f9fa'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

sns.set_style("whitegrid")

# =========================
# CREATE OUTPUT FOLDER
# =========================

os.makedirs("outputs", exist_ok=True)

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(
    r"C:\Users\J J LAPTOP\Desktop\Data Visualization  & Feature Engineering\DataSet\train.csv"
)

# =========================
# SELECT VARIABLES
# =========================

x = df['GrLivArea']

y = df['SalePrice']

quality = df['OverallQual']

garage = df['GarageCars']

# =========================
# CREATE FIGURE
# =========================

fig, ax = plt.subplots(figsize=(12, 8))

# =========================
# SCATTER PLOT
# =========================

scatter = ax.scatter(
    x,
    y,

    # Color points by Overall Quality
    c=quality,

    # Colormap
    cmap=plt.cm.RdYlGn,

    # Point sizes based on GarageCars
    s=garage * 20 + 20,

    # Transparency
    alpha=0.7,

    # Border color
    edgecolor='black'
)

# =========================
# COLORBAR
# =========================

cbar = plt.colorbar(scatter)

cbar.set_label(
    'Overall Quality',
    fontsize=12,
    fontweight='bold'
)

# =========================
# POLYNOMIAL REGRESSION LINE
# =========================

# Degree 2 polynomial fit
z = np.polyfit(x, y, 2)

# Polynomial equation
p = np.poly1d(z)

# Sort x values for smooth curve
x_sorted = np.sort(x)

# Plot regression curve
ax.plot(
    x_sorted,
    p(x_sorted),
    color='red',
    linewidth=3,
    label='Polynomial Regression (Degree 2)'
)

# =========================
# PEARSON CORRELATION
# =========================

corr, _ = pearsonr(x, y)

# Add annotation
ax.text(
    0.05,
    0.95,
    f'Pearson Correlation: {corr:.2f}',
    transform=ax.transAxes,
    fontsize=12,
    verticalalignment='top',
    bbox=dict(
        facecolor='white',
        alpha=0.8
    )
)

# =========================
# TITLES AND LABELS
# =========================

ax.set_title(
    'GrLivArea vs SalePrice',
    fontsize=16,
    fontweight='bold'
)

ax.set_xlabel(
    'Above Ground Living Area (GrLivArea)',
    fontsize=12
)

ax.set_ylabel(
    'SalePrice',
    fontsize=12
)

# =========================
# LEGEND
# =========================

ax.legend()

# =========================
# CLEAN SPINES
# =========================

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# =========================
# SAVE FIGURE
# =========================

plt.tight_layout()

plt.savefig(
    "outputs/multivariable_scatterplot.png",
    dpi=300,
    bbox_inches='tight'
)

# =========================
# SHOW PLOT
# =========================

plt.show()

# =========================
# SUCCESS MESSAGE
# =========================

print("\n======================================")
print(" STEP 3 COMPLETED SUCCESSFULLY ")
print(" Scatter plot saved successfully ")
print("======================================")