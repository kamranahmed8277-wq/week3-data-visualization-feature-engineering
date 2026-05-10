# =========================================================
# HOUSE PRICE PREDICTION PROJECT
# STEP 2 — DISTRIBUTION ANALYSIS
# MATPLOTLIB CHART 1 & 2
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

# Pandas for data handling
import pandas as pd

# NumPy for numerical operations
import numpy as np

# Matplotlib for visualization
import matplotlib.pyplot as plt

# Seaborn for advanced charts
import seaborn as sns

# Statistical function for skewness
from scipy.stats import skew

# OS module for folder creation
import os

# =========================
# PROFESSIONAL STYLE SETTINGS
# =========================

# Global figure size
plt.rcParams['figure.figsize'] = (12, 6)

# Chart background color
plt.rcParams['axes.facecolor'] = '#f8f9fa'

# Font size
plt.rcParams['font.size'] = 11

# Enable grid
plt.rcParams['axes.grid'] = True

# Grid transparency
plt.rcParams['grid.alpha'] = 0.3

# Seaborn professional style
sns.set_style("whitegrid")

# =========================
# CREATE OUTPUT FOLDER
# =========================

# Automatically create outputs folder
os.makedirs("outputs", exist_ok=True)

# =========================
# LOAD DATASET
# =========================

# Read dataset
df = pd.read_csv(
    r"C:\Users\J J LAPTOP\Desktop\Data Visualization  & Feature Engineering\DataSet\train.csv"
)

# =========================================================
# CHART 1 — SALEPRICE DISTRIBUTION
# =========================================================

# Create figure with 2 subplots
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# ---------------------------------------------------------
# LEFT PLOT — ORIGINAL SALEPRICE DISTRIBUTION
# ---------------------------------------------------------

# Calculate mean
saleprice_mean = df['SalePrice'].mean()

# Calculate skewness
saleprice_skew = skew(df['SalePrice'])

# Create histogram
axes[0].hist(
    df['SalePrice'],
    bins=40,
    color='steelblue',
    edgecolor='white'
)

# Add vertical mean line
axes[0].axvline(
    saleprice_mean,
    color='red',
    linestyle='--',
    linewidth=2,
    label='Mean'
)

# Add title
axes[0].set_title(
    'SalePrice Distribution',
    fontsize=14,
    fontweight='bold'
)

# Axis labels
axes[0].set_xlabel('SalePrice')
axes[0].set_ylabel('Frequency')

# Add annotation box
axes[0].text(
    0.95,
    0.95,
    f"Mean: {saleprice_mean:,.0f}\nSkewness: {saleprice_skew:.2f}",
    transform=axes[0].transAxes,
    ha='right',
    va='top',
    bbox=dict(
        facecolor='white',
        alpha=0.8
    )
)

# Show legend
axes[0].legend()

# ---------------------------------------------------------
# RIGHT PLOT — LOG TRANSFORMED SALEPRICE
# ---------------------------------------------------------

# Apply log transformation
log_saleprice = np.log1p(df['SalePrice'])

# Calculate mean
log_mean = log_saleprice.mean()

# Calculate skewness
log_skew = skew(log_saleprice)

# Create histogram
axes[1].hist(
    log_saleprice,
    bins=40,
    color='darkorange',
    edgecolor='white'
)

# Add mean line
axes[1].axvline(
    log_mean,
    color='red',
    linestyle='--',
    linewidth=2,
    label='Mean'
)

# Add title
axes[1].set_title(
    'Log Transformed SalePrice',
    fontsize=14,
    fontweight='bold'
)

# Axis labels
axes[1].set_xlabel('Log(SalePrice)')
axes[1].set_ylabel('Frequency')

# Add annotation
axes[1].text(
    0.95,
    0.95,
    f"Mean: {log_mean:.2f}\nSkewness: {log_skew:.2f}",
    transform=axes[1].transAxes,
    ha='right',
    va='top',
    bbox=dict(
        facecolor='white',
        alpha=0.8
    )
)

# Show legend
axes[1].legend()

# Adjust spacing
plt.tight_layout()

# Save figure
plt.savefig(
    "outputs/saleprice_distribution.png",
    dpi=300,
    bbox_inches='tight'
)

# Show figure
plt.show()

# =========================================================
# CHART 2 — GRLIVAREA DISTRIBUTION
# =========================================================

# Create figure with 2 subplots
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# ---------------------------------------------------------
# LEFT PLOT — BOX PLOT
# ---------------------------------------------------------

# Create box plot
sns.boxplot(
    y=df['GrLivArea'],
    ax=axes[0],
    color='skyblue'
)

# Add title
axes[0].set_title(
    'GrLivArea Box Plot',
    fontsize=14,
    fontweight='bold'
)

# Y-axis label
axes[0].set_ylabel('Above Ground Living Area')

# Remove unnecessary borders
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

# ---------------------------------------------------------
# RIGHT PLOT — VIOLIN PLOT
# ---------------------------------------------------------

# Create violin plot
sns.violinplot(
    y=df['GrLivArea'],
    ax=axes[1],
    color='lightgreen'
)

# Add title
axes[1].set_title(
    'GrLivArea Violin Plot',
    fontsize=14,
    fontweight='bold'
)

# Y-axis label
axes[1].set_ylabel('Above Ground Living Area')

# Remove unnecessary borders
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

# Adjust spacing
plt.tight_layout()

# Save figure
plt.savefig(
    "outputs/grlivarea_distribution.png",
    dpi=300,
    bbox_inches='tight'
)

# Show figure
plt.show()

# =========================================================
# SUCCESS MESSAGE
# =========================================================

print("\n========================================")
print(" STEP 2 COMPLETED SUCCESSFULLY ")
print(" Charts saved inside outputs folder ")
print("========================================")