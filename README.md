
#  AI/ML Internship — Week 3
# Data Visualization & Feature Engineering

---

#  Project Overview

This project focuses on:

- Data Visualization
- Feature Engineering
- Skewness Treatment
- Feature Scaling
- Feature Selection
- Professional Dashboard Creation

using the Ames Housing Dataset.

---

#  Project Structure

```text
Data Visualization & Feature Engineering/
│
├── DataSet/
│   └── w10_encoded_dataset.csv
│
├── outputs/
│   ├── professional_dashboard_fixed.png
│   └── week3_fe_pipeline.png
│
├── Step1-Environment Setup.py
├── Step12-Skewness Detection.py
├── Step13-Skewness Transformation.py
├── Step14-Feature Selection.py
├── Step15-Reusable Functions.py
├── Step16-Professional Dashboard.py
├── Step17-Feature Engineering Summary.py
│
├── README.md
└── .env
````

---

#  Technologies Used

| Library      | Purpose                   |
| ------------ | ------------------------- |
| Pandas       | Data handling             |
| NumPy        | Numerical operations      |
| Matplotlib   | Data visualization        |
| Seaborn      | Statistical visualization |
| Scikit-Learn | Scaling & preprocessing   |
| SciPy        | Statistical analysis      |

---

#  Main Tasks Completed

##  Data Cleaning

* Missing value handling
* Data type inspection
* Correlation analysis

##  Feature Engineering

Created:

* TotalSF
* TotalBathrooms
* HouseAge
* RemodAge
* TotalPorchSF
* TotalOutdoorSF
* TotalRooms
* GarageScore

##  Skewness Treatment

Applied:

* Log Transformation
* Box-Cox Transformation
* Square Root Transformation

##  Feature Scaling

Compared:

* StandardScaler
* MinMaxScaler
* RobustScaler

##  Feature Selection

Performed:

* Correlation selection
* Variance threshold
* Multicollinearity removal

##  Dashboard Creation

Built:

* Professional 6-chart dashboard
* Feature engineering infographic

---

#  Key Insights

* OverallQual had the strongest correlation with SalePrice.
* Log transformation significantly reduced skewness.
* Engineered features improved predictive relationships.
* TotalSF strongly impacted SalePrice.

---

#  How to Run Project

## Step 1 — Activate Virtual Environment

```bash
.venv\Scripts\activate
```

## Step 2 — Install Libraries

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
```

## Step 3 — Run Python Files

Example:

```bash
python Step16-Professional Dashboard.py
```

---

# 📷 Output Files

| File                             | Description                     |
| -------------------------------- | ------------------------------- |
| professional_dashboard_fixed.png | Main dashboard                  |
| week3_fe_pipeline.png            | Feature engineering infographic |

---

#  Learning Outcomes

After completing this project, the following skills were learned:

* Professional visualization design
* Feature engineering techniques
* Data preprocessing pipelines
* Skewness analysis
* Feature selection strategies
* Dashboard reporting

---

#  Author

Kamran Ahmed
AI/ML Internship — Week 3

---

```
```
