# =========================================================
# PART D — PROFESSIONAL DASHBOARD & WRITTEN REPORT
# STEP 17 — FEATURE ENGINEERING SUMMARY INFOGRAPHIC
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import skew

# =========================
# PROFESSIONAL STYLE
# =========================

plt.style.use('seaborn-v0_8-whitegrid')

plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = '#f8f9fa'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['grid.alpha'] = 0.3

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(
    r"C:\Users\J J LAPTOP\Desktop\Data Visualization  & Feature Engineering\DataSet\w10_encoded_dataset.csv"
)

# =========================================================
# FEATURE ENGINEERING
# =========================================================

df = df.copy()

# Create engineered features
df['TotalSF'] = (
    df['TotalBsmtSF'] +
    df['1stFlrSF'] +
    df['2ndFlrSF']
)

df['TotalBathrooms'] = (
    df['FullBath'] +
    (0.5 * df['HalfBath']) +
    df['BsmtFullBath'] +
    (0.5 * df['BsmtHalfBath'])
)

df['HouseAge'] = (
    df['YrSold'] -
    df['YearBuilt']
)

df['RemodAge'] = (
    df['YrSold'] -
    df['YearRemodAdd']
)

df['TotalPorchSF'] = (
    df['OpenPorchSF'] +
    df['EnclosedPorch'] +
    df['3SsnPorch'] +
    df['ScreenPorch']
)

df['TotalOutdoorSF'] = (
    df['WoodDeckSF'] +
    df['OpenPorchSF']
)

df['TotalRooms'] = (
    df['TotRmsAbvGrd'] +
    df['BedroomAbvGr']
)

df['GarageScore'] = (
    df['GarageCars'] *
    df['GarageArea']
)

# =========================================================
# ENGINEERED FEATURE SUMMARY
# =========================================================

engineered_features = {
    'TotalSF':
        'Basement + 1st + 2nd Floor',

    'TotalBathrooms':
        'Full + Half + Basement Baths',

    'HouseAge':
        'YrSold - YearBuilt',

    'RemodAge':
        'YrSold - YearRemodAdd',

    'TotalPorchSF':
        'All Porch Areas Combined',

    'TotalOutdoorSF':
        'Deck + Porch Areas',

    'TotalRooms':
        'Rooms + Bedrooms',

    'GarageScore':
        'GarageCars × GarageArea'
}

# Correlation calculation
feature_corr = {}

for feature in engineered_features.keys():

    correlation = df[feature].corr(df['SalePrice'])

    feature_corr[feature] = round(correlation, 3)

# =========================================================
# ENCODING DECISIONS
# =========================================================

encoding_summary = {
    'Label Encoding': 8,
    'One-Hot Encoding': 35,
    'Frequency Encoding': 5,
    'Dropped Features': 6
}

# =========================================================
# SKEWNESS TREATMENT
# =========================================================

numerical_cols = df.select_dtypes(
    include='number'
).columns

# Original skewness
original_skewness = (
    df[numerical_cols]
    .skew()
)

# Highly skewed features
high_skew_features = original_skewness[
    abs(original_skewness) > 0.75
].index

# Apply log transformation
transformed_df = df.copy()

for col in high_skew_features:

    if col != 'SalePrice':

        transformed_df[col] = np.log1p(
            transformed_df[col]
        )

# Transformed skewness
transformed_skewness = (
    transformed_df[high_skew_features]
    .skew()
)

# =========================================================
# FINAL FEATURE SET
# =========================================================

corr_with_target = (
    transformed_df
    .select_dtypes(include='number')
    .corr()['SalePrice']
    .drop('SalePrice')
)

top_15_features = (
    corr_with_target
    .abs()
    .sort_values(ascending=False)
    .head(15)
)

# =========================================================
# CREATE INFOGRAPHIC FIGURE
# =========================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 10)
)

fig.suptitle(
    'Feature Engineering Pipeline Summary Report',
    fontsize=24,
    fontweight='bold',
    y=0.98
)

# =========================================================
# PANEL 1 — FEATURES CREATED TABLE
# =========================================================

ax1 = axes[0, 0]

ax1.axis('off')

table_data = []

for feature, formula in engineered_features.items():

    table_data.append([
        feature,
        formula,
        feature_corr[feature]
    ])

table = ax1.table(
    cellText=table_data,
    colLabels=[
        'Feature Name',
        'Formula',
        'Correlation'
    ],
    cellLoc='center',
    loc='center'
)

table.auto_set_font_size(False)

table.set_fontsize(9)

table.scale(1.2, 1.6)

ax1.set_title(
    'Features Created',
    fontsize=15,
    pad=15
)

# =========================================================
# PANEL 2 — ENCODING DECISIONS
# =========================================================

ax2 = axes[0, 1]

bars = ax2.bar(
    encoding_summary.keys(),
    encoding_summary.values(),
    color=[
        'royalblue',
        'darkorange',
        'green',
        'red'
    ],
    edgecolor='black'
)

# Add values
for bar in bars:

    height = bar.get_height()

    ax2.text(
        bar.get_x() + bar.get_width()/2,
        height + 0.5,
        str(height),
        ha='center',
        fontsize=11,
        fontweight='bold'
    )

ax2.set_title(
    'Encoding Decisions',
    fontsize=15,
    pad=15
)

ax2.set_ylabel('Number of Features')

# Rotate labels
ax2.tick_params(
    axis='x',
    rotation=10
)

# =========================================================
# PANEL 3 — SKEWNESS TREATMENT
# =========================================================

ax3 = axes[1, 0]

ax3.scatter(
    original_skewness[high_skew_features],
    transformed_skewness,
    color='purple',
    s=80,
    alpha=0.8,
    edgecolor='black'
)

# Reference line
ax3.plot(
    [-5, 5],
    [-5, 5],
    linestyle='--',
    color='red'
)

# Add labels
for feature in high_skew_features:

    ax3.text(
        original_skewness[feature],
        transformed_skewness[feature],
        feature,
        fontsize=8
    )

ax3.set_title(
    'Skewness Treatment Comparison',
    fontsize=15,
    pad=15
)

ax3.set_xlabel('Original Skewness')

ax3.set_ylabel('Transformed Skewness')

# =========================================================
# PANEL 4 — FINAL FEATURE SET TABLE
# =========================================================

ax4 = axes[1, 1]

ax4.axis('off')

final_table_data = []

for feature in top_15_features.index:

    final_table_data.append([
        feature,
        round(
            corr_with_target[feature],
            3
        )
    ])

final_table = ax4.table(
    cellText=final_table_data,
    colLabels=[
        'Selected Feature',
        'Correlation'
    ],
    cellLoc='center',
    loc='center'
)

final_table.auto_set_font_size(False)

final_table.set_fontsize(9)

final_table.scale(1.2, 1.5)

ax4.set_title(
    'Final Feature Set',
    fontsize=15,
    pad=15
)

# =========================================================
# FINAL LAYOUT
# =========================================================

plt.tight_layout(
    rect=[0, 0, 1, 0.96]
)

# =========================================================
# SAVE FIGURE
# =========================================================

plt.savefig(
    'Step17-Chart.png',
    dpi=150,
    bbox_inches='tight'
)

# =========================================================
# SHOW FIGURE
# =========================================================

plt.show()

# =========================================================
# CONSOLE OUTPUT
# =========================================================

print(
    '\n================ FEATURE ENGINEERING SUMMARY ================\n'
)

print('Engineered Features:\n')

for feature, corr in feature_corr.items():

    print(f'{feature:<20} Correlation: {corr}')

print(
    '\nNumber of Highly Skewed Features:',
    len(high_skew_features)
)

print(
    '\nTop 5 Final Features:\n'
)

print(
    top_15_features.head()
)

print(
    '\nInfographic saved as: Step17_Screenshort.png'
)

# =========================================================
# END OF STEP 17
# =========================================================