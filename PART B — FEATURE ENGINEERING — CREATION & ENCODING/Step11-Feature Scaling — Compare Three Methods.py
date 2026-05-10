# #  PART B — FEATURE ENGINEERING
#
# # STEP 11 — Feature Scaling
#
# ---
#
# #  Objective
#
# In this step we compared three feature scaling methods:
#
# 1. StandardScaler
# 2. MinMaxScaler
# 3. RobustScaler
#
# ---
#
# #  Concepts Learned
#
# | Concept | Purpose |
# |---|---|
# | Feature Scaling | Normalize feature ranges |
# | Standardization | Mean = 0, Std = 1 |
# | Normalization | Scale between 0 and 1 |
# | Robust Scaling | Outlier-resistant scaling |
# | Train-test split | Prevent data leakage |
#
# ---
#
# #  Why Feature Scaling?
#
# Machine learning algorithms perform better when:
# - Features are on similar scales
# - Large values do not dominate
#
# ---
#
# #  Train-Test Split
#
# ```python id="7f3r0j"
# train_test_split()



# =========================================================
# HOUSE PRICE PREDICTION PROJECT
# PART B — FEATURE ENGINEERING
# STEP 11 — FEATURE SCALING
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)

# =========================
# PROFESSIONAL STYLE
# =========================

plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.facecolor'] = '#f5f5f5'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

sns.set_style("whitegrid")

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv(
    r"C:\Users\J J LAPTOP\Desktop\Data Visualization  & Feature Engineering\DataSet\w10_encoded_dataset.csv"
)

# =========================================================
# SPLIT FEATURES & TARGET
# =========================================================

X = df.drop('SalePrice', axis=1)

y = df['SalePrice']

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# SELECT FEATURES FOR COMPARISON
# =========================================================

selected_features = [

    'GrLivArea',
    'TotalBsmtSF',
    'GarageArea'
]

# =========================================================
# FUNCTION TO PRINT STATS
# =========================================================

def print_stats_table(title, data):

    print(f"\n================ {title} ================\n")

    stats_df = pd.DataFrame({

        'Mean': data.mean(),
        'Std': data.std()
    })

    print(stats_df)

# =========================================================
# ORIGINAL DATA STATS
# =========================================================

print_stats_table(

    "ORIGINAL FEATURES",
    X_train[selected_features]
)

# =========================================================
# STANDARD SCALER
# =========================================================

standard_scaler = StandardScaler()

X_train_standard = standard_scaler.fit_transform(X_train)

X_test_standard = standard_scaler.transform(X_test)

# Convert back to DataFrame
X_train_standard = pd.DataFrame(

    X_train_standard,
    columns=X.columns
)

# =========================================================
# MINMAX SCALER
# =========================================================

minmax_scaler = MinMaxScaler()

X_train_minmax = minmax_scaler.fit_transform(X_train)

X_test_minmax = minmax_scaler.transform(X_test)

# Convert back to DataFrame
X_train_minmax = pd.DataFrame(

    X_train_minmax,
    columns=X.columns
)

# =========================================================
# ROBUST SCALER
# =========================================================

robust_scaler = RobustScaler()

X_train_robust = robust_scaler.fit_transform(X_train)

X_test_robust = robust_scaler.transform(X_test)

# Convert back to DataFrame
X_train_robust = pd.DataFrame(

    X_train_robust,
    columns=X.columns
)

# =========================================================
# PRINT SCALED STATS
# =========================================================

print_stats_table(

    "STANDARD SCALER",
    X_train_standard[selected_features]
)

print_stats_table(

    "MINMAX SCALER",
    X_train_minmax[selected_features]
)

print_stats_table(

    "ROBUST SCALER",
    X_train_robust[selected_features]
)

# =========================================================
# VISUALIZATION
# =========================================================

fig, axes = plt.subplots(

    3,
    2,
    figsize=(14, 15)
)

# =========================================================
# STANDARD SCALER
# =========================================================

# Before scaling
axes[0, 0].hist(

    X_train['GrLivArea'],
    bins=30
)

axes[0, 0].set_title(

    "Before Scaling"
)

# After scaling
axes[0, 1].hist(

    X_train_standard['GrLivArea'],
    bins=30
)

axes[0, 1].set_title(

    "After StandardScaler"
)

# =========================================================
# MINMAX SCALER
# =========================================================

# Before scaling
axes[1, 0].hist(

    X_train['GrLivArea'],
    bins=30
)

axes[1, 0].set_title(

    "Before Scaling"
)

# After scaling
axes[1, 1].hist(

    X_train_minmax['GrLivArea'],
    bins=30
)

axes[1, 1].set_title(

    "After MinMaxScaler"
)

# =========================================================
# ROBUST SCALER
# =========================================================

# Before scaling
axes[2, 0].hist(

    X_train['GrLivArea'],
    bins=30
)

axes[2, 0].set_title(

    "Before Scaling"
)

# After scaling
axes[2, 1].hist(

    X_train_robust['GrLivArea'],
    bins=30
)

axes[2, 1].set_title(

    "After RobustScaler"
)

# =========================================================
# MAIN TITLE
# =========================================================

fig.suptitle(

    "Feature Scaling Comparison — GrLivArea",
    fontsize=18,
    fontweight='bold'
)

# =========================================================
# LAYOUT
# =========================================================

plt.tight_layout()

# =========================================================
# SAVE FIGURE
# =========================================================

plt.savefig(

    "Step11-Chart.png",
    dpi=300,
    bbox_inches='tight'
)

# =========================================================
# SHOW PLOT
# =========================================================

plt.show()

# =========================================================
# END OF STEP 11
# =========================================================


