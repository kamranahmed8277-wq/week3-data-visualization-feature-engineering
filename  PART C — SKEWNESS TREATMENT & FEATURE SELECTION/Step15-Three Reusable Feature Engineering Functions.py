# #  STEP 15 — Reusable Feature Engineering Functions
#
# ---
#
# #  Objective
#
# In this step we built 3 reusable production-quality functions:
#
# 1. visualize_distributions()
# 2. encode_quality_column()
# 3. full_scaling_pipeline()
#
# ---
#
# #  Why Reusable Functions Matter
#
# Reusable functions:
# - Reduce duplicate code
# - Improve project structure
# - Increase code readability
# - Help production deployment
#
# ---
#
# #  Function 1 — visualize_distributions()
#
# Creates:
# - Histogram grids
# - KDE curves
# - Automatic skewness calculation
#
# Used for:
# - Exploratory Data Analysis (EDA)
#
# ---
#
# #  Function 2 — encode_quality_column()
#
# Encodes quality categories:
#
# | Category | Encoded |
# |---|---|
# | Ex | 5 |
# | Gd | 4 |
# | TA | 3 |
# | Fa | 2 |
# | Po | 1 |
#
# Used for:
# - Ordinal categorical encoding
#
# ---
#
# #  Function 3 — full_scaling_pipeline()
#
# Supports:
# - StandardScaler
# - MinMaxScaler
# - RobustScaler
#
# Automatically:
# - Fits scaler on training data
# - Transforms train & test sets
#
# ---
#
# #  Type Hints Used
#
# Examples:
#
# ```python
# df: pd.DataFrame
# cols: List[str]





# =========================================================
# PART C — FEATURE ENGINEERING FUNCTIONS
# STEP 15 — REUSABLE PRODUCTION-QUALITY FUNCTIONS
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Type hints
from typing import List, Tuple, Dict, Optional

# Statistics
from scipy.stats import skew

# Machine Learning
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)

from sklearn.model_selection import train_test_split

# =========================
# PROFESSIONAL PLOT SETTINGS
# =========================

plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.facecolor'] = '#f5f5f5'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

# =========================================================
# FUNCTION 1
# visualize_distributions()
# =========================================================

def visualize_distributions(
    df: pd.DataFrame,
    cols: List[str],
    n_cols: int = 3
) -> None:
    """
    Creates a multi-panel histogram grid for selected columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing features.

    cols : List[str]
        List of numerical columns to visualize.

    n_cols : int, default=3
        Number of subplot columns.

    Returns
    -------
    None
        Displays histogram grid with skewness values.
    """

    # Number of rows needed
    n_rows = int(np.ceil(len(cols) / n_cols))

    # Create figure
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 4 * n_rows)
    )

    # Flatten axes
    axes = np.array(axes).reshape(-1)

    # Loop through columns
    for i, col in enumerate(cols):

        # Calculate skewness
        skew_value = skew(df[col].dropna())

        # Plot histogram
        sns.histplot(
            df[col],
            kde=True,
            ax=axes[i],
            color='steelblue'
        )

        # Title with skewness
        axes[i].set_title(
            f"{col}\nSkewness = {skew_value:.2f}",
            fontsize=11,
            fontweight='bold'
        )

    # Remove empty subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    # Layout
    plt.tight_layout()

    # Show plots
    plt.show()

# =========================================================
# FUNCTION 2
# encode_quality_column()
# =========================================================

def encode_quality_column(
    series: pd.Series,
    quality_map: Optional[Dict[str, int]] = None
) -> Tuple[pd.Series, Dict[str, int]]:
    """
    Encodes quality-based categorical columns.

    Parameters
    ----------
    series : pd.Series
        Input categorical quality column.

    quality_map : dict, optional
        Custom mapping dictionary.

    Returns
    -------
    encoded_series : pd.Series
        Encoded numerical series.

    used_mapping : dict
        Mapping used for encoding.
    """

    # Default quality scale
    default_map = {
        'Ex': 5,
        'Gd': 4,
        'TA': 3,
        'Fa': 2,
        'Po': 1
    }

    # Use provided map
    if quality_map is not None:

        used_mapping = quality_map

    else:

        used_mapping = default_map

    # Encode values
    encoded_series = series.map(used_mapping)

    return encoded_series, used_mapping

# =========================================================
# FUNCTION 3
# full_scaling_pipeline()
# =========================================================

def full_scaling_pipeline(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    method: str = 'standard'
) -> Tuple[np.ndarray, np.ndarray, object]:
    """
    Fits scaler on training data and transforms both datasets.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature set.

    X_test : pd.DataFrame
        Testing feature set.

    method : str, default='standard'
        Scaling method:
        - 'standard'
        - 'minmax'
        - 'robust'

    Returns
    -------
    X_train_scaled : np.ndarray
        Scaled training data.

    X_test_scaled : np.ndarray
        Scaled testing data.

    scaler : object
        Fitted scaler object.
    """

    # Select scaler
    if method == 'standard':

        scaler = StandardScaler()

    elif method == 'minmax':

        scaler = MinMaxScaler()

    elif method == 'robust':

        scaler = RobustScaler()

    else:

        raise ValueError(
            "Method must be: standard, minmax, or robust"
        )

    # Fit on training data
    scaler.fit(X_train)

    # Transform datasets
    X_train_scaled = scaler.transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv(
    r"C:\Users\J J LAPTOP\Desktop\Data Visualization  & Feature Engineering\DataSet\w10_encoded_dataset.csv"
)

# =========================================================
# CALL FUNCTION 1
# VISUALIZE DISTRIBUTIONS
# =========================================================

print("\n================ VISUALIZATION FUNCTION ================\n")

distribution_columns = [
    'SalePrice',
    'GrLivArea',
    'LotArea',
    'TotalBsmtSF',
    'GarageArea',
    '1stFlrSF'
]

visualize_distributions(
    df,
    distribution_columns,
    n_cols=3
)

# =========================================================
# CALL FUNCTION 2
# ENCODE QUALITY COLUMN
# =========================================================

print("\n================ QUALITY ENCODING FUNCTION ================\n")

encoded_series, mapping_used = encode_quality_column(
    df['ExterQual']
)

print("Mapping Used:\n")

print(mapping_used)

print("\nEncoded Values:\n")

print(encoded_series.head())

# =========================================================
# CALL FUNCTION 3
# SCALING PIPELINE
# =========================================================

print("\n================ SCALING PIPELINE FUNCTION ================\n")

# Select numerical features
numerical_features = df.select_dtypes(
    include='number'
)

# Remove target
X = numerical_features.drop(
    columns=['SalePrice']
)

y = numerical_features['SalePrice']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Apply scaling
X_train_scaled, X_test_scaled, scaler = (
    full_scaling_pipeline(
        X_train,
        X_test,
        method='standard'
    )
)

# Print outputs
print("Training Shape Before Scaling : ", X_train.shape)

print("Testing Shape Before Scaling  : ", X_test.shape)

print("\nTraining Shape After Scaling : ", X_train_scaled.shape)

print("Testing Shape After Scaling  : ", X_test_scaled.shape)

print("\nScaler Used:\n")

print(scaler)

# =========================================================
# END OF STEP 15
# =========================================================