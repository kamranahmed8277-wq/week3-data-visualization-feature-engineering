
 #  STEP 4 — Time-Based Trend Analysis
#
# ---
#
# #  Objective
#
# In this step we created:
#
# 1. Line Chart
# 2. Gradient Bar Chart
#
# to analyze housing trends over time.
#
# ---
#
# #  Concepts Learned
#
# | Concept | Purpose |
# |---|---|
# | plt.subplots() | Create multiple charts |
# | sharex=True | Shared x-axis |
# | groupby() | Aggregate data |
# | value_counts() | Count occurrences |
# | colormap | Gradient colors |
# | value labels | Show values on bars |
# | tight_layout() | Prevent overlap |
#
# ---
#
#  Decade Feature Engineering
#
# We converted years into decades.
#
# Example:
#
# | YearBuilt | DecadeBuilt |
# |---|---|
# | 2003 | 2000 |
# | 1997 | 1990 |
# | 1985 | 1980 |
#
# ---
#
# #  Decade Conversion Formula
#
# ```python
# df['DecadeBuilt'] = (df['YearBuilt'] // 10) * 10


# =========================================================
# HOUSE PRICE PREDICTION PROJECT
# STEP 4 — TIME-BASED TREND ANALYSIS
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# PROFESSIONAL MATPLOTLIB STYLE
# =========================

plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.facecolor'] = '#f5f5f5'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(
    r"C:\Users\J J LAPTOP\Desktop\Data Visualization  & Feature Engineering\DataSet\train.csv"
)

# =========================
# CREATE DECADE COLUMN
# =========================

# Convert YearBuilt into decades
df['DecadeBuilt'] = (df['YearBuilt'] // 10) * 10

# Example:
# 2003 → 2000
# 1997 → 1990

# =========================
# COUNT HOUSES PER DECADE
# =========================

houses_per_decade = (
    df['DecadeBuilt']
    .value_counts()
    .sort_index()
)

# =========================
# AVERAGE SALE PRICE PER DECADE
# =========================

avg_price_per_decade = (
    df.groupby('DecadeBuilt')['SalePrice']
    .mean()
)

# =========================
# CREATE FIGURE & SUBPLOTS
# =========================

fig, axes = plt.subplots(
    nrows=2,
    ncols=1,
    figsize=(14, 12),
    sharex=True
)

# =========================================================
# TOP SUBPLOT — LINE CHART
# =========================================================

axes[0].plot(
    houses_per_decade.index,
    houses_per_decade.values,
    marker='o',
    linewidth=3
)

axes[0].set_title(
    "Number of Houses Built Per Decade",
    fontsize=16,
    fontweight='bold'
)

axes[0].set_ylabel("House Count")

# =========================================================
# BOTTOM SUBPLOT — BAR CHART
# =========================================================

# Normalize values for color mapping
norm = plt.Normalize(
    avg_price_per_decade.min(),
    avg_price_per_decade.max()
)

# Colormap
colors = plt.cm.viridis(
    norm(avg_price_per_decade.values)
)

bars = axes[1].bar(
    avg_price_per_decade.index.astype(str),
    avg_price_per_decade.values,
    color=colors
)

axes[1].set_title(
    "Average SalePrice by Decade",
    fontsize=16,
    fontweight='bold'
)

axes[1].set_ylabel("Average SalePrice")

# =========================================================
# VALUE LABELS ON BARS
# =========================================================

for bar in bars:

    height = bar.get_height()

    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f'{height:,.0f}',
        ha='center',
        va='bottom',
        fontsize=10
    )

# =========================================================
# SHARED X-AXIS LABEL
# =========================================================

fig.supxlabel(
    "Decade of Construction",
    fontsize=14,
    fontweight='bold'
)

# =========================================================
# ADJUST LAYOUT
# =========================================================

plt.tight_layout()

# Alternative:
# plt.subplots_adjust(hspace=0.4)

# =========================================================
# SAVE FIGURE
# =========================================================

plt.savefig(
    "Step4-Chart.png",
    dpi=300,
    bbox_inches='tight'
)

# =========================
# SHOW PLOT
# =========================

plt.show()

# =========================================================
# END OF STEP 4
# =========================================================