# # PART B — FEATURE ENGINEERING
#
# # STEP 7 — Feature Creation
#
# ---
#
# # Objective
#
# In this step we created 8 engineered features to improve machine learning performance and data understanding.
#
# ---
#
# #  What is Feature Engineering?
#
# Feature Engineering means:
# - Creating new useful features
# - Transforming existing data
# - Improving model performance
#
# It is one of the most important skills in Data Science.
#
# ---
#
# #  Engineered Features
#
# | Feature | Purpose |
# |---|---|
# | TotalSF | Total property area |
# | TotalBaths | Weighted bathroom count |
# | HouseAge | Age at sale time |
# | RemodelAge | Years since remodel |
# | HasRemodeled | Remodel flag |
# | QualCond | Quality-condition interaction |
# | PricePerSF | Price density metric |
# | IsNewHouse | Recently built indicator |
#
# ---
#
# #  Feature 1 — TotalSF
#
# ```python id="xfht1d"
# df['TotalSF']

# =========================================================
# HOUSE PRICE PREDICTION PROJECT
# PART B — FEATURE ENGINEERING
# STEP 7 — FEATURE CREATION
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(
    r"C:\Users\J J LAPTOP\Desktop\Data Visualization  & Feature Engineering\DataSet\train.csv"
)

# =========================================================
# FEATURE ENGINEERING
# =========================================================

# ---------------------------------------------------------
# (a) TotalSF
# Combines basement and floor areas to represent
# the total usable property space.
# ---------------------------------------------------------

df['TotalSF'] = (
    df['TotalBsmtSF']
    + df['1stFlrSF']
    + df['2ndFlrSF']
)

# ---------------------------------------------------------
# (b) TotalBaths
# Creates a weighted bathroom count where half-baths
# contribute less than full bathrooms.
# ---------------------------------------------------------

df['TotalBaths'] = (
    df['FullBath']
    + (0.5 * df['HalfBath'])
    + df['BsmtFullBath']
    + (0.5 * df['BsmtHalfBath'])
)

# ---------------------------------------------------------
# (c) HouseAge
# Measures how old the property was when sold.
# ---------------------------------------------------------

df['HouseAge'] = (
    df['YrSold']
    - df['YearBuilt']
)

# ---------------------------------------------------------
# (d) RemodelAge
# Measures years passed since the last remodeling.
# ---------------------------------------------------------

df['RemodelAge'] = (
    df['YrSold']
    - df['YearRemodAdd']
)

# ---------------------------------------------------------
# (e) HasRemodeled
# Binary feature showing whether the house
# was remodeled after construction.
# ---------------------------------------------------------

df['HasRemodeled'] = (
    (df['YearBuilt'] != df['YearRemodAdd'])
    .astype(int)
)

# ---------------------------------------------------------
# (f) QualCond
# Interaction feature combining overall quality
# and overall condition.
# ---------------------------------------------------------

df['QualCond'] = (
    df['OverallQual']
    * df['OverallCond']
)

# ---------------------------------------------------------
# (g) PricePerSF
# Measures property price density per square foot.
# Avoid division by zero using np.where().
# ---------------------------------------------------------

df['PricePerSF'] = np.where(
    df['TotalSF'] > 0,
    df['SalePrice'] / df['TotalSF'],
    0
)

# ---------------------------------------------------------
# (h) IsNewHouse
# Binary feature indicating whether the house
# is relatively new (built within 5 years of sale).
# ---------------------------------------------------------

df['IsNewHouse'] = (
    (df['YearBuilt'] >= (df['YrSold'] - 5))
    .astype(int)
)

# =========================================================
# LIST OF NEW FEATURES
# =========================================================

new_features = [
    'TotalSF',
    'TotalBaths',
    'HouseAge',
    'RemodelAge',
    'HasRemodeled',
    'QualCond',
    'PricePerSF',
    'IsNewHouse'
]

# =========================================================
# DESCRIPTIVE STATISTICS
# =========================================================

print("\n================ NEW FEATURES STATISTICS ================\n")

print(df[new_features].describe())

# =========================================================
# FIRST 10 ROWS
# =========================================================

print("\n================ FIRST 10 ROWS ================\n")

print(df[new_features].head(10))

# =========================================================
# END OF STEP 7
# =========================================================