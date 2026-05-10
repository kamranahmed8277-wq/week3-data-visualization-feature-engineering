# #  STEP 13 — Apply Skewness Transformations
#
# ---
#
# #  Objective
#
# In this step we learned:
#
# - How to reduce skewness
# - How to apply log transformations
# - How to compare transformation techniques
# - How to visualize before/after distributions
# - How to select the best transformation
#
# ---
#
# #  Why Transform Skewed Data?
#
# Highly skewed data can:
# - Hurt ML model performance
# - Break statistical assumptions
# - Create unstable predictions
#
# Transformations help normalize distributions.
#
# ---
#
# #  Transformations Used
#
# | Transformation | Formula |
# |---|---|
# | Log1p | log(1 + x) |
# | Square Root | √x |
# | Box-Cox | Statistical normalization |
#
# ---
#
# #  Log1p Transformation
#
# ```python
# np.log1p(x)


# =========================================================
# PART C — SKEWNESS TREATMENT & FEATURE SELECTION
# STEP 13 — APPLY SKEWNESS TRANSFORMATIONS
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Statistical tools
from scipy.stats import boxcox
from scipy.stats import skew

# =========================
# PROFESSIONAL PLOT SETTINGS
# =========================

plt.rcParams['figure.figsize'] = (14, 18)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.facecolor'] = '#f5f5f5'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(
    r"C:\Users\J J LAPTOP\Desktop\Data Visualization  & Feature Engineering\DataSet\w10_encoded_dataset.csv"
)

# =========================
# SELECT NUMERICAL FEATURES
# =========================

numerical_df = df.select_dtypes(include='number')

# =========================
# CALCULATE SKEWNESS
# =========================

skewness = numerical_df.skew()

# =========================
# HIGHLY SKEWED FEATURES
# =========================

high_skew_features = skewness[
    skewness.abs() > 0.75
].index.tolist()

# Remove target variable
if 'SalePrice' in high_skew_features:
    high_skew_features.remove('SalePrice')

print("\n================ HIGHLY SKEWED FEATURES ================\n")

print(high_skew_features)

# =========================
# APPLY LOG1P TRANSFORMATION
# =========================

for feature in high_skew_features:

    # Apply transformation
    df[feature + '_log1p'] = np.log1p(df[feature])

print("\n================ LOG1P TRANSFORMATION APPLIED ================\n")

print(f"Total transformed features: {len(high_skew_features)}")

# =========================================================
# SALEPRICE TRANSFORMATIONS
# =========================================================

# Original target
saleprice_original = df['SalePrice']

# -------------------------
# LOG1P TRANSFORMATION
# -------------------------

saleprice_log = np.log1p(saleprice_original)

# -------------------------
# SQRT TRANSFORMATION
# -------------------------

saleprice_sqrt = np.sqrt(saleprice_original)

# -------------------------
# BOX-COX TRANSFORMATION
# -------------------------

saleprice_boxcox, lambda_value = boxcox(saleprice_original)

# =========================
# CALCULATE SKEWNESS VALUES
# =========================

original_skew = skew(saleprice_original)

log_skew = skew(saleprice_log)

sqrt_skew = skew(saleprice_sqrt)

boxcox_skew = skew(saleprice_boxcox)

# =========================
# PRINT RESULTS
# =========================

print("\n================ SALEPRICE TRANSFORMATION RESULTS ================\n")

print(f"Original Skewness : {original_skew:.4f}")

print(f"Log1p Skewness    : {log_skew:.4f}")

print(f"Sqrt Skewness     : {sqrt_skew:.4f}")

print(f"Box-Cox Skewness  : {boxcox_skew:.4f}")

# =========================
# FIND BEST TRANSFORMATION
# =========================

transformations = {
    'Log1p': abs(log_skew),
    'Sqrt': abs(sqrt_skew),
    'Box-Cox': abs(boxcox_skew)
}

best_transform = min(
    transformations,
    key=transformations.get
)

print("\n================ BEST TRANSFORMATION ================\n")

print(f"Best Transformation: {best_transform}")

# =========================
# APPLY BEST TRANSFORMATION
# =========================

if best_transform == 'Log1p':

    df['SalePrice_transformed'] = saleprice_log

elif best_transform == 'Sqrt':

    df['SalePrice_transformed'] = saleprice_sqrt

else:

    df['SalePrice_transformed'] = saleprice_boxcox

# =========================================================
# VISUALIZATION SECTION
# =========================================================

# Select 3 highly skewed features
selected_features = high_skew_features[:3]

# Add SalePrice at beginning
plot_features = ['SalePrice'] + selected_features

# =========================
# CREATE 4x2 FIGURE
# =========================

fig, axes = plt.subplots(4, 2, figsize=(16, 22))

fig.suptitle(
    "Before & After Skewness Transformations",
    fontsize=20,
    fontweight='bold'
)

# =========================================================
# PLOT SALEPRICE
# =========================================================

# Original SalePrice
sns.histplot(
    saleprice_original,
    kde=True,
    ax=axes[0, 0],
    color='steelblue'
)

axes[0, 0].set_title(
    f"SalePrice (Original)\nSkewness = {original_skew:.2f}"
)

# Transformed SalePrice
sns.histplot(
    df['SalePrice_transformed'],
    kde=True,
    ax=axes[0, 1],
    color='green'
)

axes[0, 1].set_title(
    f"SalePrice (Best Transformation)\nSkewness = {min(transformations.values()):.2f}"
)

# =========================================================
# PLOT OTHER FEATURES
# =========================================================

for i, feature in enumerate(selected_features, start=1):

    # Original feature
    sns.histplot(
        df[feature],
        kde=True,
        ax=axes[i, 0],
        color='orange'
    )

    original_feature_skew = skew(df[feature].dropna())

    axes[i, 0].set_title(
        f"{feature} (Original)\nSkewness = {original_feature_skew:.2f}"
    )

    # Transformed feature
    transformed_feature = np.log1p(df[feature])

    sns.histplot(
        transformed_feature,
        kde=True,
        ax=axes[i, 1],
        color='purple'
    )

    transformed_skew = skew(transformed_feature.dropna())

    axes[i, 1].set_title(
        f"{feature} (Log1p Transformed)\nSkewness = {transformed_skew:.2f}"
    )

# =========================
# LAYOUT ADJUSTMENT
# =========================

plt.tight_layout(rect=[0, 0, 1, 0.97])

# =========================
# SHOW PLOTS
# =========================

plt.show()

# =========================
# SAVE TRANSFORMED DATASET
# =========================

df.to_csv("train_transformed.csv", index=False)

print("\n================ DATASET SAVED ================\n")

print("Transformed dataset saved as: train_transformed.csv")

# =========================
# END OF STEP 13
# =========================











