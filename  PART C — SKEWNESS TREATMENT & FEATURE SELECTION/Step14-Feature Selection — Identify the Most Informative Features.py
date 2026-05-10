# #
# ---
#
#
# In this step we learned:
#
# - Correlation-based feature selection
# - Variance threshold filtering
# - Multicollinearity removal
# - Final feature optimization
#
# ---
#
# #  Why Feature Selection Matters
#
# Feature selection helps:
#
# - Improve model accuracy
# - Reduce overfitting
# - Increase training speed
# - Simplify models
#
# ---
#
# #  Step 1 — Correlation Selection
#
# We ranked features using:
#
# ```python
# corr()['SalePrice']



# =========================================================
# PART C — SKEWNESS TREATMENT & FEATURE SELECTION
# STEP 14 — FEATURE SELECTION
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np

# Feature scaling
from sklearn.preprocessing import StandardScaler

# Variance threshold
from sklearn.feature_selection import VarianceThreshold

# =========================
# DISPLAY SETTINGS
# =========================

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# =========================
# LOAD DATASET
# =========================


df = pd.read_csv(
    r"C:\Users\J J LAPTOP\Desktop\Data Visualization  & Feature Engineering\DataSet\w10_encoded_dataset.csv"
)

# =========================================================
# STEP 1 — HANDLE CATEGORICAL FEATURES
# =========================================================

# One-hot encoding
df_encoded = pd.get_dummies(
    df,
    drop_first=True
)

# =========================================================
# STEP 2 — HANDLE MISSING VALUES
# =========================================================

# Fill missing values
df_encoded = df_encoded.fillna(0)

# =========================================================
# STEP 3 — SEPARATE FEATURES & TARGET
# =========================================================

X = df_encoded.drop(columns=['SalePrice'])

y = df_encoded['SalePrice']

# Store original feature count
original_feature_count = X.shape[1]

print("\n================ ORIGINAL FEATURE COUNT ================\n")

print(f"Total Features Before Selection : {original_feature_count}")

# =========================================================
# STEP 4 — FEATURE SCALING
# =========================================================

scaler = StandardScaler()

X_scaled = pd.DataFrame(
    scaler.fit_transform(X),
    columns=X.columns
)

# =========================================================
# STEP 5 — CORRELATION-BASED SELECTION
# =========================================================

# Add target back temporarily
corr_df = X_scaled.copy()

corr_df['SalePrice'] = y.values

# Correlation with target
correlations = corr_df.corr()['SalePrice'].abs()

# Remove target itself
correlations = correlations.drop('SalePrice')

# Top 30 features
top_30_features = correlations.sort_values(
    ascending=False
).head(30)

print("\n================ TOP 30 FEATURES BY CORRELATION ================\n")

print(top_30_features)

# Keep only top 30
X_top30 = X_scaled[top_30_features.index]

# =========================================================
# STEP 6 — VARIANCE THRESHOLD
# =========================================================

selector = VarianceThreshold(threshold=0.01)

X_variance = selector.fit_transform(X_top30)

# Selected columns
variance_columns = X_top30.columns[
    selector.get_support()
]

# Convert back to DataFrame
X_variance = pd.DataFrame(
    X_variance,
    columns=variance_columns
)

print("\n================ AFTER VARIANCE THRESHOLD ================\n")

print(f"Remaining Features : {X_variance.shape[1]}")

# =========================================================
# STEP 7 — MULTICOLLINEARITY REMOVAL
# =========================================================

# Correlation matrix
corr_matrix = X_variance.corr().abs()

# Upper triangle
upper_triangle = corr_matrix.where(
    np.triu(
        np.ones(corr_matrix.shape),
        k=1
    ).astype(bool)
)

# Features to drop
drop_features = []

# Loop through columns
for column in upper_triangle.columns:

    # Highly correlated features
    high_corr = upper_triangle[column][
        upper_triangle[column] > 0.95
    ]

    for feature in high_corr.index:

        # Compare correlation with target
        corr_feature = correlations[feature]

        corr_column = correlations[column]

        # Drop weaker feature
        if corr_feature > corr_column:

            drop_features.append(column)

        else:

            drop_features.append(feature)

# Remove duplicates
drop_features = list(set(drop_features))

print("\n================ MULTICOLLINEAR FEATURES REMOVED ================\n")

print(drop_features)

# Drop multicollinear features
X_final = X_variance.drop(
    columns=drop_features,
    errors='ignore'
)

# =========================================================
# STEP 8 — FINAL FEATURE SET
# =========================================================

final_features = X_final.columns

final_correlations = correlations[final_features]

final_dtypes = X_final.dtypes

# Create summary DataFrame
final_summary = pd.DataFrame({
    'Feature': final_features,
    'Correlation_with_SalePrice': final_correlations.values,
    'Data_Type': final_dtypes.values
})

# Sort by correlation
final_summary = final_summary.sort_values(
    by='Correlation_with_SalePrice',
    ascending=False
)

# =========================================================
# STEP 9 — FINAL RESULTS
# =========================================================

print("\n================ FINAL SELECTED FEATURES ================\n")

print(final_summary.to_string(index=False))

# =========================================================
# STEP 10 — SUMMARY STATISTICS
# =========================================================

final_feature_count = X_final.shape[1]

eliminated_features = (
    original_feature_count - final_feature_count
)

elimination_percentage = (
    eliminated_features / original_feature_count
) * 100

print("\n================ FEATURE SELECTION SUMMARY ================\n")

print(f"Original Features           : {original_feature_count}")

print(f"Final Selected Features     : {final_feature_count}")

print(f"Eliminated Features         : {eliminated_features}")

print(f"Percentage Eliminated       : {elimination_percentage:.2f}%")

# =========================================================
# STEP 11 — SAVE FINAL DATASET
# =========================================================

# Final dataset
final_dataset = X_final.copy()

final_dataset['SalePrice'] = y.values

# Save CSV
final_dataset.to_csv(
    "final_selected_features.csv",
    index=False
)

print("\n================ DATASET SAVED ================\n")

print("Saved as: final_selected_features.csv")

# =========================================================
# END OF STEP 14
# =========================================================