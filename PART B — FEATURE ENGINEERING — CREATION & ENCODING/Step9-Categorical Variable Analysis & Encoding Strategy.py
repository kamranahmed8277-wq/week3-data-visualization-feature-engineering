# # 🏷 PART B — FEATURE ENGINEERING
#
# # STEP 9 — Categorical Variable Analysis & Encoding Strategy
#
# ---
#
# #  Objective
#
# In this step we analyzed all categorical variables and selected the best encoding strategy for each column.
#
# ---
#
# #  Concepts Learned
#
# | Concept | Purpose |
# |---|---|
# | Categorical variables | Text-based features |
# | Encoding | Convert categories into numbers |
# | Label Encoding | Ordered categories |
# | One-Hot Encoding | Small nominal categories |
# | Frequency Encoding | High-cardinality categories |
# | Missing value analysis | Data quality assessment |
#
# ---
#
# #  Categorical Column Detection
#
# ```python id="n8gc6o"
# df.select_dtypes(include='object')



# =========================================================
# HOUSE PRICE PREDICTION PROJECT
# PART B — FEATURE ENGINEERING
# STEP 9 — CATEGORICAL VARIABLE ANALYSIS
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
# IDENTIFY CATEGORICAL COLUMNS
# =========================================================

categorical_cols = df.select_dtypes(
    include=['object', 'string']
).columns

# =========================================================
# ORDINAL QUALITY COLUMNS
# =========================================================

ordinal_quality_cols = [
    'ExterQual',
    'ExterCond',
    'BsmtQual',
    'BsmtCond',
    'HeatingQC',
    'KitchenQual',
    'FireplaceQu',
    'GarageQual',
    'GarageCond',
    'PoolQC'
]

# =========================================================
# STORE CLASSIFICATION RESULTS
# =========================================================

decision_table = []

# =========================================================
# ANALYZE EACH CATEGORICAL COLUMN
# =========================================================

for col in categorical_cols:

    print("\n================================================")
    print(f"COLUMN: {col}")
    print("================================================\n")

    # =====================================================
    # NUMBER OF UNIQUE CATEGORIES
    # =====================================================

    unique_count = df[col].nunique()

    print(f"Number of Unique Categories: {unique_count}\n")

    # =====================================================
    # VALUE COUNTS
    # =====================================================

    print("VALUE COUNTS:\n")

    print(df[col].value_counts(dropna=False))

    # =====================================================
    # MEAN SALE PRICE PER CATEGORY
    # =====================================================

    print("\nMEAN SALEPRICE PER CATEGORY:\n")

    mean_saleprice = (
        df.groupby(col)['SalePrice']
        .mean()
        .sort_values(ascending=False)
    )

    print(mean_saleprice)

    # =====================================================
    # MISSING VALUE %
    # =====================================================

    missing_percent = (
        df[col].isnull().mean() * 100
    )

    # =====================================================
    # DOMINANT CATEGORY %
    # =====================================================

    dominant_percent = (
        df[col]
        .value_counts(normalize=True, dropna=False)
        .iloc[0] * 100
    )

    # =====================================================
    # ENCODING STRATEGY
    # =====================================================

    # DROP
    if (
        missing_percent > 50
        or dominant_percent > 95
    ):

        strategy = 'drop'

        reason = (
            'More than 50% missing values '
            'or one dominant category above 95%'
        )

    # LABEL ENCODING
    elif col in ordinal_quality_cols:

        strategy = 'label_encode'

        reason = (
            'Ordinal quality scale exists '
            '(ordered categories)'
        )

    # ONE-HOT ENCODING
    elif unique_count <= 10:

        strategy = 'onehot_encode'

        reason = (
            'Nominal variable with <=10 categories'
        )

    # FREQUENCY ENCODING
    else:

        strategy = 'frequency_encode'

        reason = (
            'Nominal variable with >10 categories'
        )

    # =====================================================
    # PRINT STRATEGY
    # =====================================================

    print("\nENCODING STRATEGY:\n")

    print(strategy)

    print("\nREASON:\n")

    print(reason)

    # =====================================================
    # STORE RESULTS
    # =====================================================

    decision_table.append({

        'Column': col,
        'UniqueCategories': unique_count,
        'MissingPercent': round(missing_percent, 2),
        'DominantPercent': round(dominant_percent, 2),
        'Strategy': strategy,
        'Reason': reason
    })

# =========================================================
# CREATE DECISION TABLE DATAFRAME
# =========================================================

decision_df = pd.DataFrame(decision_table)

# =========================================================
# PRINT FINAL DECISION TABLE
# =========================================================

print("\n================================================")
print("FINAL ENCODING DECISION TABLE")
print("================================================\n")

print(decision_df)

# =========================================================
# SAVE DECISION TABLE
# =========================================================

decision_df.to_csv(
    "w9_encoding_decision_table.csv",
    index=False
)

# =========================================================
# END OF STEP 9
# =========================================================