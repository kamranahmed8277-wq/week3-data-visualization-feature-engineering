
# #  STEP 12 — Skewness Detection & Visualization
#
# ---
#
# #  Objective
#
# In this step we learned:
#
# - What skewness means
# - How to calculate skewness
# - How to classify skewness severity
# - How to detect highly skewed features
# - How to visualize skewness using bar charts
#
# ---
#
# #  What is Skewness?
#
# Skewness measures asymmetry in data distribution.
#
# | Skewness Value | Meaning |
# |---|---|
# | 0 | Perfectly symmetric |
# | Positive | Right-skewed |
# | Negative | Left-skewed |
#
# ---
#
# #  Severity Levels
#
# | Range | Severity |
# |---|---|
# | \|skew\| < 0.5 | Normal |
# | 0.5–1 | Moderate |
# | 1–2 | High |
# | >2 | Very High |
#
# ---
#
# #  Why Skewness Matters
#
# Highly skewed data can:
# - Reduce model performance
# - Affect regression assumptions
# - Distort statistical analysis
#
# ---
#
# #  Numerical Column Selection
#
# ```python
# numerical_df = df.select_dtypes(include='number')



# =========================================================
# PART C — SKEWNESS TREATMENT & FEATURE SELECTION
# STEP 12 — SKEWNESS DETECTION & VISUALIZATION
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# PROFESSIONAL PLOT SETTINGS
# =========================

plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 12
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
# SELECT NUMERICAL COLUMNS
# =========================

numerical_df = df.select_dtypes(include='number')

# =========================
# CALCULATE SKEWNESS
# =========================

skewness_values = numerical_df.skew()

# Convert into DataFrame
skew_df = pd.DataFrame({
    'Feature': skewness_values.index,
    'Skewness': skewness_values.values
})

# Absolute skewness
skew_df['Abs_Skewness'] = skew_df['Skewness'].abs()

# =========================
# SKEWNESS SEVERITY FUNCTION
# =========================

def skew_severity(value):

    abs_value = abs(value)

    if abs_value < 0.5:
        return 'Normal'

    elif abs_value < 1:
        return 'Moderate'

    elif abs_value < 2:
        return 'High'

    else:
        return 'Very High'

# Apply severity labels
skew_df['Severity'] = skew_df['Skewness'].apply(skew_severity)

# =========================
# SORT BY ABSOLUTE SKEWNESS
# =========================

skew_df = skew_df.sort_values(
    by='Abs_Skewness',
    ascending=False
)

# =========================
# PRINT SKEWNESS TABLE
# =========================

print("\n================ SKEWNESS TABLE ================\n")

print(
    skew_df[['Feature', 'Skewness', 'Severity']]
    .to_string(index=False)
)

# =========================
# HIGHLY SKEWED FEATURES
# =========================

high_skew_count = (skew_df['Abs_Skewness'] > 1).sum()

total_numerical = len(skew_df)

high_skew_percentage = (
    high_skew_count / total_numerical
) * 100

print("\n================ SKEWNESS SUMMARY ================\n")

print(f"Total Numerical Features : {total_numerical}")

print(f"Highly Skewed Features (|skew| > 1) : {high_skew_count}")

print(f"Percentage Highly Skewed : {high_skew_percentage:.2f}%")

# =========================
# TOP 15 MOST SKEWED FEATURES
# =========================

top_15_skewed = skew_df.head(15)

# =========================
# COLOR MAPPING
# =========================

severity_colors = {
    'Normal': 'green',
    'Moderate': 'orange',
    'High': 'red',
    'Very High': 'darkred'
}

colors = top_15_skewed['Severity'].map(severity_colors)

# =========================
# HORIZONTAL BAR CHART
# =========================

plt.figure(figsize=(14, 8))

bars = plt.barh(
    top_15_skewed['Feature'],
    top_15_skewed['Abs_Skewness'],
    color=colors
)

# Reverse order
plt.gca().invert_yaxis()

# Labels
plt.xlabel("Absolute Skewness")
plt.ylabel("Features")

# Title
plt.title(
    "Top 15 Most Skewed Numerical Features",
    fontsize=16,
    fontweight='bold'
)

# Add values on bars
for bar in bars:

    width = bar.get_width()

    plt.text(
        width + 0.1,
        bar.get_y() + bar.get_height()/2,
        f"{width:.2f}",
        va='center'
    )

# Legend
from matplotlib.patches import Patch

legend_elements = [
    Patch(facecolor='green', label='Normal'),
    Patch(facecolor='orange', label='Moderate'),
    Patch(facecolor='red', label='High'),
    Patch(facecolor='darkred', label='Very High')
]

plt.legend(handles=legend_elements)

# Layout adjustment
plt.tight_layout()

# Show plot
plt.show()

# =========================
# END OF STEP 12
# =========================