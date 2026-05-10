# =========================================================
# PART D — PROFESSIONAL DASHBOARD & WRITTEN REPORT
# STEP 16 — FINAL PROFESSIONAL DASHBOARD (FIXED VERSION)
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import skew
from sklearn.preprocessing import StandardScaler

# =========================
# PROFESSIONAL STYLE
# =========================

plt.style.use('seaborn-v0_8-whitegrid')

plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = '#f8f9fa'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 15
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['grid.alpha'] = 0.3

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(
    r"C:\Users\J J LAPTOP\Desktop\Data Visualization  & Feature Engineering\DataSet\w10_encoded_dataset.csv"
)

# =========================================================
# FIX PERFORMANCE WARNING
# =========================================================

# Create TotalSF safely
df = df.copy()

df.loc[:, 'TotalSF'] = (
    df['TotalBsmtSF'] +
    df['1stFlrSF'] +
    df['2ndFlrSF']
)

# =========================================================
# TRANSFORMATIONS
# =========================================================

saleprice_log = np.log1p(df['SalePrice'])

# =========================================================
# SCALING
# =========================================================

scaler = StandardScaler()

scaled_grlivarea = scaler.fit_transform(
    df[['GrLivArea']]
).flatten()

# =========================================================
# CORRELATION ANALYSIS
# =========================================================

numerical_df = df.select_dtypes(include='number')

corr_with_target = numerical_df.corr()['SalePrice']

# Top 15 features
feature_importance = (
    corr_with_target
    .drop('SalePrice')
    .sort_values(key=abs, ascending=False)
    .head(15)
)

# Top 10 for heatmap
heatmap_features = (
    corr_with_target
    .drop('SalePrice')
    .sort_values(key=abs, ascending=False)
    .head(10)
    .index
    .tolist()
)

heatmap_features.append('SalePrice')

# =========================================================
# CREATE LARGE PROFESSIONAL DASHBOARD
# =========================================================

fig, axes = plt.subplots(
    3,
    2,
    figsize=(20, 22)
)

# Add spacing
fig.subplots_adjust(
    hspace=0.35,
    wspace=0.25
)

# Main title
fig.suptitle(
    'Professional House Price Dashboard',
    fontsize=28,
    fontweight='bold',
    y=0.995
)

# =========================================================
# CHART 1
# SALEPRICE BEFORE & AFTER LOG TRANSFORMATION
# =========================================================

ax1 = axes[0, 0]

# Original
sns.histplot(
    df['SalePrice'],
    bins=40,
    kde=True,
    color='royalblue',
    alpha=0.5,
    label='Original SalePrice',
    ax=ax1
)

# Log transformed
sns.histplot(
    saleprice_log,
    bins=40,
    kde=True,
    color='darkorange',
    alpha=0.5,
    label='Log Transformed',
    ax=ax1
)

# Mean lines
ax1.axvline(
    df['SalePrice'].mean(),
    color='blue',
    linestyle='--',
    linewidth=2
)

ax1.axvline(
    saleprice_log.mean(),
    color='red',
    linestyle='--',
    linewidth=2
)

# Skewness
original_skew = skew(df['SalePrice'])
log_skew = skew(saleprice_log)

ax1.text(
    0.97,
    0.95,
    f'Original Skew = {original_skew:.2f}\nLog Skew = {log_skew:.2f}',
    transform=ax1.transAxes,
    ha='right',
    va='top',
    fontsize=11,
    bbox=dict(
        facecolor='white',
        edgecolor='black',
        alpha=0.9
    )
)

ax1.set_title(
    'SalePrice Distribution Before vs After Log Transformation',
    pad=15
)

ax1.set_xlabel('SalePrice Values')
ax1.set_ylabel('Frequency')

ax1.legend(fontsize=10)

# =========================================================
# CHART 2
# TOTALSF VS SALEPRICE
# =========================================================

ax2 = axes[0, 1]

sns.scatterplot(
    data=df,
    x='TotalSF',
    y='SalePrice',
    hue='OverallQual',
    palette='viridis',
    alpha=0.75,
    s=60,
    edgecolor='black',
    linewidth=0.3,
    ax=ax2
)

# Regression line
sns.regplot(
    data=df,
    x='TotalSF',
    y='SalePrice',
    scatter=False,
    color='red',
    line_kws={'linewidth': 3},
    ax=ax2
)

# Correlation
r_value = df['TotalSF'].corr(df['SalePrice'])

ax2.text(
    0.05,
    0.92,
    f'Correlation (r) = {r_value:.2f}',
    transform=ax2.transAxes,
    fontsize=12,
    bbox=dict(
        facecolor='white',
        edgecolor='black'
    )
)

ax2.set_title(
    'Total Square Footage vs SalePrice',
    pad=15
)

ax2.set_xlabel('Total Square Footage')
ax2.set_ylabel('SalePrice')

# =========================================================
# CHART 3
# FEATURE IMPORTANCE
# =========================================================

ax3 = axes[1, 0]

colors = [
    'green' if val > 0 else 'red'
    for val in feature_importance.values
]

bars = ax3.barh(
    feature_importance.index,
    feature_importance.values,
    color=colors,
    edgecolor='black'
)

ax3.invert_yaxis()

# Value labels
for bar in bars:

    width = bar.get_width()

    ax3.text(
        width + 0.01,
        bar.get_y() + bar.get_height()/2,
        f'{width:.2f}',
        va='center',
        fontsize=10
    )

ax3.set_title(
    'Top 15 Feature Importances',
    pad=15
)

ax3.set_xlabel('Absolute Correlation')

# =========================================================
# CHART 4
# BOXPLOT
# =========================================================

ax4 = axes[1, 1]

palette = sns.color_palette(
    'viridis',
    len(df['OverallQual'].unique())
)

# FIXED FUTURE WARNING
sns.boxplot(
    data=df,
    x='OverallQual',
    y='SalePrice',
    hue='OverallQual',
    palette=palette,
    legend=False,
    ax=ax4
)

# Median labels
medians = (
    df.groupby('OverallQual')['SalePrice']
    .median()
)

for i, median in enumerate(medians):

    ax4.text(
        i,
        median,
        f'{median:.0f}',
        ha='center',
        va='bottom',
        fontsize=8,
        color='black',
        fontweight='bold'
    )

ax4.set_title(
    'SalePrice Distribution by Overall Quality',
    pad=15
)

ax4.set_xlabel('Overall Quality')
ax4.set_ylabel('SalePrice')

# =========================================================
# CHART 5
# HEATMAP
# =========================================================

ax5 = axes[2, 0]

corr_matrix = df[heatmap_features].corr()

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=1,
    square=True,
    cbar_kws={'shrink': 0.8},
    annot_kws={'size': 9},
    ax=ax5
)

ax5.set_title(
    'Correlation Heatmap (Top Features)',
    pad=15
)

# Rotate labels
ax5.tick_params(
    axis='x',
    rotation=45
)

ax5.tick_params(
    axis='y',
    rotation=0
)

# =========================================================
# CHART 6
# BEFORE & AFTER SCALING
# =========================================================

ax6 = axes[2, 1]

# Original
sns.kdeplot(
    df['GrLivArea'],
    fill=True,
    linewidth=2,
    color='blue',
    label='Original',
    ax=ax6
)

# Scaled
sns.kdeplot(
    scaled_grlivarea,
    fill=True,
    linewidth=2,
    color='red',
    label='Scaled',
    ax=ax6
)

ax6.set_title(
    'Before vs After Scaling (GrLivArea)',
    pad=15
)

ax6.set_xlabel('Values')
ax6.set_ylabel('Density')

ax6.legend(fontsize=11)

# =========================================================
# FINAL LAYOUT FIX
# =========================================================

plt.tight_layout(
    rect=[0, 0, 1, 0.98]
)

# =========================================================
# SAVE FIGURE
# =========================================================

plt.savefig(
    'professional_dashboard_fixed.png',
    dpi=300,
    bbox_inches='tight'
)

# =========================================================
# SHOW FIGURE
# =========================================================

plt.show()

# =========================================================
# CONSOLE SUMMARY
# =========================================================

print('\n================ DASHBOARD SUMMARY ================\n')

print(f'Original SalePrice Skewness : {original_skew:.2f}')

print(f'Log Transformed Skewness    : {log_skew:.2f}')

print(f'TotalSF vs SalePrice r-value: {r_value:.2f}')

print('\nTop 5 Most Important Features:\n')

print(feature_importance.head())

print('\nDashboard saved as: professional_dashboard_fixed.png')

# =========================================================
# END OF STEP 16
# =========================================================