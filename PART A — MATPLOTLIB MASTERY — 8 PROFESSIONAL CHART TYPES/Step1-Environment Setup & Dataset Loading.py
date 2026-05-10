#  House Price Prediction Project

# STEP 1 — Environment Setup & Dataset Loading

#---

#  Objective

#In this step we learned:

#- How to import important libraries
# - How to load datasets using Pandas
# - How to inspect datasets
# - How to identify numerical and categorical columns
# - How to find correlations with SalePrice
#
# # ---
#
# #  Libraries Used
#
# | Library | Purpose |
#
# | pandas | Data analysis |
# | numpy | Numerical operations |
# | matplotlib | Data visualization |
# | seaborn | Advanced plotting |
# | scipy.stats | Statistical analysis |
# | sklearn.preprocessing | Data preprocessing |
#
# ---

#  Matplotlib Professional Styling

# We used:
#
# ```python
# plt.rcParams['figure.figsize'] = (10, 6)
# plt.rcParams['axes.facecolor'] = '#f5f5f5'
# plt.rcParams['font.size'] = 12
# plt.rcParams['grid.alpha'] = 0.3
# plt.rcParams['axes.grid'] = True


# =========================================================
# HOUSE PRICE PREDICTION PROJECT
# STEP 1 — ENVIRONMENT SETUP & DATASET LOADING
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler

# =========================
# PROFESSIONAL MATPLOTLIB SETTINGS
# =========================

# Default figure size
plt.rcParams['figure.figsize'] = (10, 6)

# Background color
plt.rcParams['axes.facecolor'] = '#f5f5f5'

# Font size
plt.rcParams['font.size'] = 12

# Grid transparency
plt.rcParams['grid.alpha'] = 0.3

# Enable grid
plt.rcParams['axes.grid'] = True

# =========================
# LOAD DATASET
# =========================

# Read CSV file
df = pd.read_csv(r"C:\Users\J J LAPTOP\Desktop\Data Visualization  & Feature Engineering\DataSet\train.csv")
# =========================
# PRINT DATASET SHAPE
# =========================

print("\n================ DATASET SHAPE ================\n")

print(df.shape)

# =========================
# PRINT DATASET INFORMATION
# =========================

print("\n================ DATASET INFO ================\n")

print(df.info())

# =========================
# DESCRIPTIVE STATISTICS
# =========================

print("\n================ DESCRIPTIVE STATISTICS ================\n")

print(df.describe())

# =========================
# IDENTIFY NUMERICAL COLUMNS
# =========================

numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

print("\n================ NUMERICAL COLUMNS ================\n")

print(numerical_cols)

print("\nTotal Numerical Columns:", len(numerical_cols))

# =========================
# IDENTIFY CATEGORICAL COLUMNS
# =========================

categorical_cols = df.select_dtypes(include=['object', 'string', 'str']).columns

print("\n================ CATEGORICAL COLUMNS ================\n")

print(categorical_cols)

print("\nTotal Categorical Columns:", len(categorical_cols))

# =========================
# CORRELATION WITH SALEPRICE
# =========================

print("\n================ TOP 10 CORRELATED FEATURES ================\n")

top_corr = (
    df.corr(numeric_only=True)['SalePrice']
    .abs()
    .sort_values(ascending=False)
    .head(10)
)

print(top_corr)

# =========================
# END OF STEP 1
# =========================