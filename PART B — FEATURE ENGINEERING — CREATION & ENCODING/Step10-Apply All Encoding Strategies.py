# # 🏷 PART B — FEATURE ENGINEERING
#
# # STEP 10 — Apply Encoding Strategies
#
# ---
#
# #  Objective
#
# In this step we applied:
#
# 1. Label Encoding
# 2. One-Hot Encoding
# 3. Frequency Encoding
#
# to convert categorical variables into numerical features for machine learning.
#
# ---
#
# #  Concepts Learned
#
# | Concept | Purpose |
# |---|---|
# | Label Encoding | Ordered categories |
# | One-Hot Encoding | Nominal variables |
# | Frequency Encoding | High-cardinality variables |
# | Dummy variables | Binary category representation |
# | Feature transformation | ML preprocessing |
#
# ---
#
# #  Step A — Label Encoding
#
# Used for:
# - Ordered quality columns
#
# ---
#
# #  Quality Mapping
#
# ```python id="e8d7n9"
# {
# 'Ex':5,
# 'Gd':4,
# 'TA':3,
# 'Fa':2,
# 'Po':1,
# 'NA':0
# }

# =========================================================
# HOUSE PRICE PREDICTION PROJECT
# PART B — FEATURE ENGINEERING
# STEP 10 — APPLY ENCODING STRATEGIES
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
# SHAPE BEFORE ENCODING
# =========================================================

print("\n================ SHAPE BEFORE ENCODING ================\n")

print(df.shape)

# =========================================================
# STEP A — LABEL ENCODING
# =========================================================

# ---------------------------------------------------------
# QUALITY MAP
# ---------------------------------------------------------

quality_map = {

    'Ex': 5,
    'Gd': 4,
    'TA': 3,
    'Fa': 2,
    'Po': 1,
    'NA': 0
}

# =========================================================
# QUALITY COLUMNS
# =========================================================

quality_columns = [

    'ExterQual',
    'KitchenQual',
    'BsmtQual',
    'GarageQual',
    'FireplaceQu'
]

# =========================================================
# APPLY LABEL ENCODING
# =========================================================

for col in quality_columns:

    # Fill missing values
    df[col] = df[col].fillna('NA')

    # Apply mapping
    df[col] = df[col].map(quality_map)

# =========================================================
# STEP B — ONE-HOT ENCODING
# =========================================================

# ---------------------------------------------------------
# IDENTIFY REMAINING CATEGORICAL COLUMNS
# ---------------------------------------------------------

categorical_cols = df.select_dtypes(
    include=['object', 'string']
).columns

# =========================================================
# FIND ONE-HOT ENCODING COLUMNS
# =========================================================

onehot_columns = []

for col in categorical_cols:

    unique_count = df[col].nunique()

    missing_percent = (
        df[col].isnull().mean() * 100
    )

    dominant_percent = (
        df[col]
        .value_counts(normalize=True, dropna=False)
        .iloc[0] * 100
    )

    # -----------------------------------------------------
    # SKIP DROPPED COLUMNS
    # -----------------------------------------------------

    if (
        missing_percent > 50
        or dominant_percent > 95
    ):

        continue

    # -----------------------------------------------------
    # SKIP FREQUENCY ENCODING COLUMN
    # -----------------------------------------------------

    elif col == 'Neighborhood':

        continue

    # -----------------------------------------------------
    # ONE-HOT ENCODING
    # -----------------------------------------------------

    elif unique_count <= 10:

        onehot_columns.append(col)

# =========================================================
# APPLY ONE-HOT ENCODING
# =========================================================

df = pd.get_dummies(

    df,
    columns=onehot_columns,
    drop_first=True
)

# =========================================================
# STEP C — FREQUENCY ENCODING
# =========================================================

# ---------------------------------------------------------
# NEIGHBORHOOD FREQUENCY MAP
# ---------------------------------------------------------

freq_map = (
    df['Neighborhood']
    .value_counts(normalize=True)
)

# =========================================================
# APPLY FREQUENCY ENCODING
# =========================================================

df['Neighborhood'] = (
    df['Neighborhood']
    .map(freq_map)
)

# =========================================================
# REMOVE REMAINING OBJECT COLUMNS
# =========================================================

remaining_object_cols = df.select_dtypes(
    include=['object', 'string']
).columns

# Drop remaining object columns
df = df.drop(
    columns=remaining_object_cols
)

# =========================================================
# SHAPE AFTER ENCODING
# =========================================================

print("\n================ SHAPE AFTER ENCODING ================\n")

print(df.shape)

# =========================================================
# VERIFY OBJECT COLUMNS
# =========================================================

print("\n================ REMAINING OBJECT COLUMNS ================\n")

print(
    df.select_dtypes(
        include=['object', 'string']
    ).columns
)

# =========================================================
# PREVIEW ENCODED DATA
# =========================================================

print("\n================ ENCODED DATA PREVIEW ================\n")

print(df.head())

# =========================================================
# SAVE ENCODED DATASET
# =========================================================

df.to_csv(
    "w10_encoded_dataset.csv",
    index=False
)

# =========================================================
# END OF STEP 10
# =========================================================